"""Phase 1 persistence, lease fencing, deep-first lock order & graph hygiene regressions."""
from __future__ import annotations

import json
import time

import pytest

from power_loop.agent.runtime_store import ChildSpec, RuntimeInputStore
from power_loop.agent.runtime_types import (
    InputRef,
    RuntimeDescriptor,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    canonical,
    sha256_canonical,
)
from power_loop.contracts.errors import SessionLeaseLost
from power_loop.runtime.message_ref import MessageRef
from power_loop.runtime.session_ownership import _CURRENT, SessionOwnership
from power_loop.runtime.store.closing import delete_sessions
from power_loop.runtime.store.store import SessionStore

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _desc(ref: str = "agent@215", *, kind: str = "agent", config: dict | None = None) -> RuntimeDescriptor:
    return RuntimeDescriptor(
        schema_version=2,
        kind=kind,
        definition_ref=ref,
        model_profile_ref=None,
        tool_profile_ref="tools@215",
        hook_profile_ref="hooks@215",
        resource_profile_ref="res@215",
        config=config or {},
        host_context={},
    )


async def _open(tmp_path, name: str = "p1.db") -> tuple[SessionStore, RuntimeInputStore]:
    store = await SessionStore.open(str(tmp_path / name))
    return store, RuntimeInputStore(store)


async def test_accept_slow_path_duplicate_key_rolls_back_cleanly(tmp_path):
    """F-PY-P0-04: duplicate item_id on deep-ancestor slow path never deadlocks SQLite or inflates counters."""
    store, port = await _open(tmp_path, "dup.db")
    try:
        root_actor = TrustedActor("t1", "u1", None)
        root = await port.create_session(_desc("root@215", config={"max_agent_depth": 4}), actor=root_actor)
        child_ref = MessageRef(store.store_id, root.session_id, 1, 1, "assistant", "tc_c", 1, 0)
        child, _, _ = await port.create_child(
            _desc("child@215", config={"max_agent_depth": 4}),
            parent=root,
            actor=TrustedActor("t1", "u1", root.session_id),
            call_ref=child_ref,
            tool_call_id="tc_c",
            body="c",
            require_assistant_call=False,
        )
        grand_ref = MessageRef(store.store_id, child.session_id, 1, 1, "assistant", "tc_g", 1, 0)
        grand, _, _ = await port.create_child(
            _desc("grand@215", config={"agent_depth": 2}),
            parent=child,
            actor=TrustedActor("t1", "u1", child.session_id),
            call_ref=grand_ref,
            tool_call_id="tc_g",
            body="g",
            require_assistant_call=False,
        )
        # Claim & finish grandchild's start input so pending_count == 0
        gb = await port.claim(grand, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert gb is not None
        await port.final(gb, status="completed", final_text="ok", deliver_to_parent=False)

        # Deep ancestor (root -> grandchild, depth diff = 2) triggers _accept_slow_path!
        deep_actor = TrustedActor("t1", "u1", root.session_id)
        r1 = await port.accept(grand, "hello_deep", message_id="dup_deep_1", actor=deep_actor)
        assert r1.newly_accepted is True
        # Duplicate with same body must succeed idempotently (no deadlock, pending_count stays 1)
        r2 = await port.accept(grand, "hello_deep", message_id="dup_deep_1", actor=deep_actor)
        assert r2.newly_accepted is False
        row = await store._db.fetchone(
            f"SELECT pending_count FROM {store.t.sessions} WHERE session_id=?", (grand.session_id,)
        )
        assert int(row["pending_count"]) == 1
        # Duplicate with conflicting body must raise request_conflict and keep pending_count == 1
        with pytest.raises(RuntimeRequestError) as ei:
            await port.accept(grand, "different_body", message_id="dup_deep_1", actor=deep_actor)
        assert ei.value.code == "request_conflict"
        row2 = await store._db.fetchone(
            f"SELECT pending_count FROM {store.t.sessions} WHERE session_id=?", (grand.session_id,)
        )
        assert int(row2["pending_count"]) == 1
    finally:
        await store.close()


async def test_fenced_fast_next_seq_recovery_and_waiting_continuation(tmp_path):
    """F-PY-P0-05 + recover() waiting_continuation: never collide on uq_messages_session_seq."""
    store, port = await _open(tmp_path, "fenced_fast.db")
    try:
        actor = TrustedActor("t1", "u1", None)
        target = await port.create_session(_desc(), actor=actor)
        r1 = await port.accept(target, "turn1", message_id="m1", actor=actor)
        assert r1.newly_accepted is True
        b1 = await port.claim(target, node_id="n1", boot_id="b1", ttl_s=0.05)
        assert b1 is not None and b1.message_seq == 1

        # Simulate fenced_fast writing seq=2, seq=3 WITHOUT advancing sessions.next_seq (still 2)
        now_ms = int(time.time() * 1000)
        await store._db.execute(
            f"INSERT INTO {store.t.messages} (session_id,seq,role,content,tool_calls_json,"
            "round_index,state,meta_json,send_index,created_at) VALUES (?,2,'assistant','',?,0,'active','{}',1,?)",
            (target.session_id, json.dumps([{"id": "tc_1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]), now_ms),
        )
        await store._db.execute(
            f"INSERT INTO {store.t.messages} (session_id,seq,role,name,content,tool_call_id,"
            "round_index,state,meta_json,send_index,created_at) VALUES (?,3,'tool','x','done','tc_1',0,'active','{}',1,?)",
            (target.session_id, now_ms),
        )
        # Also test get_state() does not rewind holding.next_seq behind fenced_fast writes
        holding = store._holding(target.session_id)
        holding.next_seq = 4
        st = await store.get_state(target.session_id)
        assert st is not None and st.next_seq == 4
        assert holding.next_seq == 4

        # Insert an earlier waiting_continuation row to verify recover() settles it too
        h64 = "a" * 64
        await store._db.execute(
            f"INSERT INTO {store.t.follow_up_queue} (session_id,item_id,inbox_version,kind,priority,wake,"
            "status,content_json,content_bytes,meta_json,request_hash,created_at,delivered_at,delivered_send_index) "
            "VALUES (?,'wc_prev',0,'user','normal',1,'waiting_continuation','\"w\"',3,'{}',?,?,?,1)",
            (target.session_id, h64, now_ms, now_ms),
        )
        # Expire lease and run recover()
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET owner_lease_until_ms=1 WHERE session_id=?",
            (target.session_id,),
        )
        rec = await port.recover(target, node_id="n2", boot_id="b2", ttl_s=30.0)
        assert rec is not None
        # sessions.next_seq MUST have advanced to 4 (MAX(seq)+1), NOT stayed at 2!
        srow = await store._db.fetchone(
            f"SELECT next_seq FROM {store.t.sessions} WHERE session_id=?", (target.session_id,)
        )
        assert int(srow["next_seq"]) == 4
        wc_row = await store._db.fetchone(
            f"SELECT status,terminal_status FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND item_id='wc_prev'",
            (target.session_id,),
        )
        assert wc_row["status"] == "delivered" and wc_row["terminal_status"] == "interrupted"

        # Next accept + claim MUST succeed at seq=4 without hitting UNIQUE constraint!
        await port.accept(target, "turn2", message_id="m2", actor=actor)
        b2 = await port.claim(target, node_id="n2", boot_id="b2", ttl_s=30.0)
        assert b2 is not None and b2.message_seq == 4
    finally:
        await store.close()


async def test_recover_workflow_non_primary_ancestor_check_constraint(tmp_path):
    """F-PY-P0-06: _recover_workflow_tx never sets result_send_index=NULL on delivered cancelled ancestors."""
    store, port = await _open(tmp_path, "wf_rec.db")
    try:
        actor = TrustedActor("t1", "u1", None)
        root = await port.create_session(_desc("root@215"), actor=actor)
        wf_target = TargetRef(store.store_id, "wf_drv_1")
        wf_start = InputRef(store.store_id, "wf_drv_1", "wf_start_1")
        await port.create_workflow_session(
            _desc("wf@215", kind="workflow_driver", config={"workflow": {"spec": {"name": "demo"}}}),
            parent=root,
            actor=TrustedActor("t1", "u1", root.session_id),
            target=wf_target,
            start=wf_start,
            body={"workflow_start": True},
            result_kind="workflow_result",
        )
        b1 = await port.claim(wf_target, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert b1 is not None
        now_ms = int(time.time() * 1000)
        # Seed a waiting_continuation ancestor + co-claimed secondary continuation item in send_index=1
        h64 = "b" * 64
        await store._db.execute(
            f"INSERT INTO {store.t.follow_up_queue} (session_id,item_id,inbox_version,kind,priority,wake,"
            "status,content_json,content_bytes,meta_json,request_hash,created_at,delivered_at,delivered_send_index) "
            "VALUES (?,'anc_1',2,'user','normal',1,'waiting_continuation','\"a\"',3,'{}',?,?,?,1)",
            (wf_target.session_id, h64, now_ms, now_ms),
        )
        await store._db.execute(
            f"INSERT INTO {store.t.follow_up_queue} (session_id,item_id,inbox_version,kind,priority,wake,"
            "status,continuation_of,continuation_index,content_json,content_bytes,meta_json,request_hash,created_at,delivered_at,delivered_send_index) "
            "VALUES (?,'sec_cont',3,'workflow_continue','normal',1,'delivered','anc_1',1,'\"c\"',3,'{}',?,?,?,1)",
            (wf_target.session_id, h64, now_ms, now_ms),
        )
        # Mark driver cancelled and lease expired, then recover()
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET cancel_by='user',cancel_reason='stop',owner_lease_until_ms=1 "
            "WHERE session_id=?",
            (wf_target.session_id,),
        )
        fb = await port.recover(wf_target, node_id="n2", boot_id="b2", ttl_s=30.0)
        assert fb is not None
        anc = await store._db.fetchone(
            f"SELECT status,terminal_status,result_send_index FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND item_id='anc_1'",
            (wf_target.session_id,),
        )
        assert anc["terminal_status"] == "cancelled"
        assert anc["result_send_index"] == 1
    finally:
        await store.close()


async def test_python_owner_epoch_write_fences(tmp_path):
    """All 9 previously unfenced Python write paths reject stale owner_epoch with SessionLeaseLost."""
    store, port = await _open(tmp_path, "fences.db")
    try:
        actor = TrustedActor("t1", "u1", None)
        target = await port.create_session(_desc(), actor=actor)
        await port.accept(target, "hi", message_id="m1", actor=actor)
        batch = await port.claim(target, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert batch is not None

        # Pre-create valid timer & note while unowned/valid so cancel/update/delete can be tested
        t_ok = await store.create_timer(target.session_id, due_at=int(time.time() * 1000) + 60_000, note="ok")
        n_ok = await store.add_note(target.session_id, "ok", key="k1")

        # Bind stale DB-fenced SessionOwnership (wrong epoch 999)
        stale_lease = SessionOwnership(
            key=(store.store_id, target.session_id),
            owner_id="stale",
            expires_at=time.monotonic() + 60.0,
            on_lost=lambda: None,
            epoch=batch.owner_epoch + 99,
            installs_fence=True,
        )
        tok = _CURRENT.set(stale_lease)
        try:
            with pytest.raises(SessionLeaseLost):
                await store.deactivate_messages(target.session_id, [1])
            with pytest.raises(SessionLeaseLost):
                await store.create_timer(target.session_id, due_at=int(time.time() * 1000) + 60_000, note="x")
            with pytest.raises(SessionLeaseLost):
                await store.transition_timer(
                    target.session_id, t_ok.timer_id, from_status="armed", to_status="cancelled"
                )
            with pytest.raises(SessionLeaseLost):
                await store.add_note(target.session_id, "stale")
            with pytest.raises(SessionLeaseLost):
                await store.update_note(target.session_id, n_ok.note_id, content="stale")
            with pytest.raises(SessionLeaseLost):
                await store.delete_note(target.session_id, n_ok.note_id)
            with pytest.raises(SessionLeaseLost):
                await store.delete_note_by_key(target.session_id, "k1")
            with pytest.raises(SessionLeaseLost):
                await store.record_usage(
                    target.session_id, round_index=0, prompt_tokens=1, completion_tokens=1, total_tokens=2
                )
            with pytest.raises(SessionLeaseLost):
                await store.bump_session_stats(target.session_id, {"total_tokens": 1})
            with pytest.raises(SessionLeaseLost):
                await store.prune_usage_rounds(target.session_id, keep_last=0)
            with pytest.raises(SessionLeaseLost):
                await port.create_child(
                    _desc("child@215"),
                    parent=target,
                    actor=TrustedActor("t1", "u1", target.session_id),
                    call_ref=MessageRef(store.store_id, target.session_id, 1, 1, "assistant", "tc_1", 1, 0),
                    tool_call_id="tc_1",
                    body="go",
                    require_assistant_call=False,
                )
            with pytest.raises(SessionLeaseLost):
                await port.create_workflow_session(
                    _desc("wf@215", kind="workflow_driver"),
                    parent=target,
                    actor=TrustedActor("t1", "u1", target.session_id),
                    target=TargetRef(store.store_id, "wf_stale_1"),
                    start=InputRef(store.store_id, "wf_stale_1", "wfs_1"),
                    body={"wf": True},
                    result_kind="workflow_result",
                )
        finally:
            _CURRENT.reset(tok)
    finally:
        await store.close()


async def test_rebind_children_and_delete_sessions_hygiene(tmp_path):
    """F-PY-P0-10 + closing.py: strip stale subscriptions, shift agent_depth, update waiting_continuation & re-root."""
    store, port = await _open(tmp_path, "rebind_del.db")
    try:
        root_actor = TrustedActor("t1", "u1", None)
        p1 = await port.create_session(_desc("p1@215", config={"max_agent_depth": 4}), actor=root_actor)
        p2 = await port.create_session(_desc("p2@215", config={"max_agent_depth": 4}), actor=root_actor)
        sub_rule = {
            "sub_id": "s1",
            "subscriber_session_id": p1.session_id,
            "subscriber_is_root": True,
            "origin_depth": 0,
            "min_depth": 1,
            "max_depth": None,
            "scope": "descendants",
            "events": ["completed"],
            "tools": [],
            "wake_mode": "immediate",
            "passive_events": [],
            "coalesce_seconds": 0,
            "delivery": "follow_up",
        }
        # Give p2 a child p2_mid so rebinding p1's child under p2_mid shifts depth by +1 and sets has_async_waits!
        p2_mid, _, _ = await port.create_child(
            _desc("p2mid@215", config={"max_agent_depth": 4}),
            parent=p2,
            actor=TrustedActor("t1", "u1", p2.session_id),
            call_ref=MessageRef(store.store_id, p2.session_id, 1, 1, "assistant", "tc_m", 1, 0),
            tool_call_id="tc_m",
            body="m",
            require_assistant_call=False,
        )
        c1, _, _ = await port.create_child(
            _desc("c1@215", config={"agent_depth": 1, "event_subscriptions": [sub_rule], "max_agent_depth": 4}),
            parent=p1,
            actor=TrustedActor("t1", "u1", p1.session_id),
            call_ref=MessageRef(store.store_id, p1.session_id, 1, 1, "assistant", "tc_c1", 1, 0),
            tool_call_id="tc_c1",
            body="c1",
            cancel_propagation="independent",
            require_assistant_call=False,
        )
        # Stage next_descriptor_json with the same stale subscription & agent_depth=1
        staged_c1 = _desc("c1@215", config={"agent_depth": 1, "event_subscriptions": [sub_rule], "next": True})
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET next_descriptor_json=?,next_descriptor_hash=? WHERE session_id=?",
            (canonical(staged_c1), sha256_canonical(staged_c1), c1.session_id),
        )
        # Add a waiting_continuation inbox row pointing reply_to_session_id = p1
        now_ms = int(time.time() * 1000)
        h64 = "c" * 64
        await store._db.execute(
            f"INSERT INTO {store.t.follow_up_queue} (session_id,item_id,inbox_version,kind,priority,wake,"
            "status,reply_to_session_id,reply_result_kind,content_json,content_bytes,meta_json,"
            "request_hash,created_at,delivered_at,delivered_send_index) "
            "VALUES (?,'wc_rebind',2,'user','normal',1,'waiting_continuation',?,'agent_result','\"x\"',3,'{}',?,?,?,1)",
            (c1.session_id, p1.session_id, h64, now_ms, now_ms),
        )

        # Rebind c1 from p1 -> p2_mid (depth 1 -> depth 2, delta = +1)
        await port.rebind_children(p1, p2_mid, actor=root_actor)
        c1_row = await store._db.fetchone(
            f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (c1.session_id,)
        )
        assert int(c1_row["depth"]) == 2
        assert c1_row["root_session_id"] == p2.session_id
        c1_desc = json.loads(c1_row["descriptor_json"])
        c1_ndesc = json.loads(c1_row["next_descriptor_json"])
        assert c1_desc["config"].get("event_subscriptions") is None
        assert c1_ndesc["config"].get("event_subscriptions") is None
        assert c1_desc["config"]["agent_depth"] == 2
        assert c1_ndesc["config"]["agent_depth"] == 2
        wc_after = await store._db.fetchone(
            f"SELECT reply_to_session_id FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND item_id='wc_rebind'",
            (c1.session_id,),
        )
        assert wc_after["reply_to_session_id"] == p2_mid.session_id
        p2_mid_row = await store._db.fetchone(
            f"SELECT result_route_json FROM {store.t.sessions} WHERE session_id=?", (p2_mid.session_id,)
        )
        assert json.loads(p2_mid_row["result_route_json"]).get("has_async_waits") is True

        # Now test delete_sessions(p2_mid, cascade=False): c1 becomes root (depth=0), route cleared, subs cleaned!
        # First finish p2_mid's initial inbox so p2_mid is idle and deletable
        mb = await port.claim(p2_mid, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert mb is not None
        await port.final(mb, status="completed", final_text="ok", deliver_to_parent=False)
        # Add subscription from p2_mid onto c1 (both descriptor_json and next_descriptor_json)
        p2_sub = {**sub_rule, "sub_id": "s_mid", "subscriber_session_id": p2_mid.session_id}
        c1_desc["config"]["event_subscriptions"] = [p2_sub]
        c1_ndesc["config"]["event_subscriptions"] = [p2_sub]
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET descriptor_json=?,next_descriptor_json=? WHERE session_id=?",
            (json.dumps(c1_desc), json.dumps(c1_ndesc), c1.session_id),
        )
        deleted = await delete_sessions(store, p2_mid.session_id, cascade=False)
        assert deleted == [p2_mid.session_id]
        c1_after_del = await store._db.fetchone(
            f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (c1.session_id,)
        )
        assert c1_after_del["parent_session_id"] is None
        assert c1_after_del["root_session_id"] == c1.session_id
        assert int(c1_after_del["depth"]) == 0
        assert c1_after_del["result_route_json"] is None
        assert json.loads(c1_after_del["descriptor_json"])["config"].get("event_subscriptions") is None
        assert json.loads(c1_after_del["next_descriptor_json"])["config"].get("event_subscriptions") is None
        assert json.loads(c1_after_del["descriptor_json"])["config"]["agent_depth"] == 0
    finally:
        await store.close()


async def test_misc_phase1_quarantine_driver_status_prestaged_seq1_and_lock_order(tmp_path):
    """Verify quarantine pending-only, workflow_driver _result_state, create_many orphan seq=1, and PG/MySQL SQL."""
    store, port = await _open(tmp_path, "misc.db")
    try:
        actor = TrustedActor("t1", "u1", None)
        root = await port.create_session(_desc("root@215"), actor=actor)
        # 1. quarantine_corrupt_sub_evt_tx MUST NOT void already-delivered rows
        await port.accept(root, "ok", message_id="sub_evt:delivered1", actor=actor)
        b_root = await port.claim(root, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert b_root is not None
        qrow = await store._db.fetchone(
            f"SELECT id FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id='sub_evt:delivered1'",
            (root.session_id,),
        )
        voided = await port.quarantine_corrupt_sub_evt_tx(root, [int(qrow["id"])])
        assert voided == 0
        await port.final(b_root, status="completed", final_text="ok")

        # 2. create_many sets descriptor_hash on preclaimed AND cleans orphan seq=1 on extra-input claim
        res = await port.create_many(
            parent=root,
            actor=TrustedActor("t1", "u1", root.session_id),
            specs=[
                ChildSpec(session_id="cm_pre", message_id="m_pre", body="p", descriptor=_desc("c@215")),
                ChildSpec(session_id="cm_q", message_id="m_q", body="q", descriptor=_desc("c@215")),
            ],
            node_id="n1",
            boot_id="b1",
            free_slots=1,
        )
        assert len(res.preclaimed) == 1
        assert res.preclaimed[0].descriptor_hash == sha256_canonical(_desc("c@215"))
        # Send extra input to pre-staged queued child cm_q BEFORE first claim
        cm_q = res.queued_targets[0]
        await port.accept(cm_q, "extra_before_claim", message_id="m_extra", actor=actor)
        b_q = await port.claim(cm_q, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert b_q is not None
        msgs_q = await store._db.fetchall(
            f"SELECT seq,role FROM {store.t.messages} WHERE session_id=? ORDER BY seq ASC",
            (cm_q.session_id,),
        )
        # Orphan seq=1 MUST be cleaned so only ONE merged user row exists!
        assert len(msgs_q) == 1 and int(msgs_q[0]["seq"]) == b_q.message_seq

        # 3. _result_state MUST NOT prematurely derive 'completed' for a non-start user input on workflow_driver
        wf_t = TargetRef(store.store_id, "wf_drv_res")
        wf_s = InputRef(store.store_id, "wf_drv_res", "wf_s0")
        await port.create_workflow_session(
            _desc("wf@215", kind="workflow_driver"),
            parent=root,
            actor=TrustedActor("t1", "u1", root.session_id),
            target=wf_t,
            start=wf_s,
            body={"wf": True},
            result_kind="workflow_result",
        )
        now_ms = int(time.time() * 1000)
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET execution_state='idle',send_index=2 WHERE session_id=?",
            (wf_t.session_id,),
        )
        h64 = "d" * 64
        await store._db.execute(
            f"INSERT INTO {store.t.follow_up_queue} (session_id,item_id,inbox_version,kind,priority,wake,"
            "status,content_json,content_bytes,meta_json,request_hash,created_at,delivered_at,delivered_send_index) "
            "VALUES (?,'resume_inp',2,'user','normal',1,'delivered','{\"workflow_resume\":true}',25,'{}',?,?,?,2)",
            (wf_t.session_id, h64, now_ms, now_ms),
        )
        rr = await port.get_result(InputRef(store.store_id, wf_t.session_id, "resume_inp"), actor=actor)
        assert rr is None

        # 4. Verify PG & MySQL batch_renew / graceful_release deep-first SQL shapes & deadlock retry
        class _FakeDb:
            def __init__(self, dialect_name: str):
                self.dialect = type("D", (), {"name": dialect_name})()
                self.queries: list[str] = []
                self.fail_once = True

            async def fetchall(self, sql: str, params=()):
                self.queries.append(sql)
                if self.dialect.name == "postgres" and self.fail_once:
                    self.fail_once = False
                    err = RuntimeError("deadlock detected (40P01)")
                    err.sqlstate = "40P01"  # type: ignore[attr-defined]
                    raise err
                if self.dialect.name == "mysql" and sql.startswith("SELECT"):
                    return [
                        {"session_id": "s_child", "owner_epoch": 1, "depth": 1, "cancel_seq": 0, "cancel_by": None, "cancel_reason": None, "lifecycle": "open"},
                        {"session_id": "s_root", "owner_epoch": 1, "depth": 0, "cancel_seq": 0, "cancel_by": None, "cancel_reason": None, "lifecycle": "open"},
                    ]
                return [{"session_id": "s1", "owner_epoch": 1, "cancel_seq": 0, "cancel_by": None, "cancel_reason": None, "lifecycle": "open"}]

            async def execute(self, sql: str, params=()):
                self.queries.append(sql)
                return 1

        pg_store = object.__new__(SessionStore)
        pg_store._db = _FakeDb("postgres")  # type: ignore[assignment]
        pg_store.t = store.t
        pg_port = RuntimeInputStore(pg_store)
        pg_res = await pg_port.batch_renew(node_id="n1", boot_id="b1", ttl_s=30.0)
        assert len(pg_res) == 1
        assert len(pg_store._db.queries) == 2  # retried once after 40P01!
        assert "ORDER BY depth DESC, session_id ASC FOR UPDATE" in pg_store._db.queries[0]
        await pg_port.graceful_release(node_id="n1", boot_id="b1")
        assert "ORDER BY depth DESC, session_id ASC FOR UPDATE" in pg_store._db.queries[-1]

        my_store = object.__new__(SessionStore)
        my_store._db = _FakeDb("mysql")  # type: ignore[assignment]
        my_store.t = store.t
        my_port = RuntimeInputStore(my_store)
        my_res = await my_port.batch_renew(node_id="n1", boot_id="b1", ttl_s=30.0)
        assert len(my_res) == 2
        assert "ORDER BY depth DESC, session_id ASC" in my_store._db.queries[0]
        assert sum("FORCE INDEX (PRIMARY)" in q for q in my_store._db.queries) == 2
        await my_port.graceful_release(node_id="n1", boot_id="b1")
        assert "FORCE INDEX (PRIMARY)" in my_store._db.queries[-1]
    finally:
        await store.close()


async def test_b2_claim_pending_tool_seq_zero_repairs_preserves_next_seq_and_b4_middle_delete(tmp_path):
    """B2: claim() with stale pending_tool_seq & repaired==0 never rewinds next_seq; B4: middle-node delete strips non-deleted root subs."""
    store, port = await _open(tmp_path, "b2_b4.db")
    try:
        actor = TrustedActor("t1", "u1", None)
        s = await port.create_session(_desc("s@215"), actor=actor)
        await port.accept(s, "turn1", message_id="m1", actor=actor)
        b1 = await port.claim(s, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert b1 is not None and b1.message_seq == 1
        now_ms = int(time.time() * 1000)
        # Write assistant(tool_calls) at seq=2 and answered tool at seq=3, finish turn with stale pending_tool_seq=2
        await store._db.execute(
            f"INSERT INTO {store.t.messages} (session_id,seq,role,content,tool_calls_json,"
            "round_index,state,meta_json,send_index,created_at) VALUES (?,2,'assistant','',?,0,'active','{}',1,?)",
            (s.session_id, json.dumps([{"id": "tc1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]), now_ms),
        )
        await store._db.execute(
            f"INSERT INTO {store.t.messages} (session_id,seq,role,name,content,tool_call_id,"
            "round_index,state,meta_json,send_index,created_at) VALUES (?,3,'tool','t','ok','tc1',0,'active','{}',1,?)",
            (s.session_id, now_ms),
        )
        await port.final(b1, status="completed", final_text="done1", next_seq=4)
        # Now set stale pending_tool_seq=2 (all tools already answered -> repaired == 0!)
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET pending_tool_seq=2 WHERE session_id=?",
            (s.session_id,),
        )
        await port.accept(s, "turn2", message_id="m2", actor=actor)
        b2 = await port.claim(s, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert b2 is not None
        # User message for turn 2 is seq=5 (done1 was seq=4); sessions.next_seq MUST be 6, NOT rewound to 5!
        srow = await store._db.fetchone(
            f"SELECT next_seq,pending_tool_seq FROM {store.t.sessions} WHERE session_id=?", (s.session_id,)
        )
        assert srow["pending_tool_seq"] is None
        assert int(srow["next_seq"]) == b2.message_seq + 1
        # Appending assistant message at final() must NOT collide with user message!
        await port.final(b2, status="completed", final_text="done2")

        # B4: middle-node delete in root -> mid -> child (independent) -> grand (linked)
        root = await port.create_session(_desc("root@215", config={"max_agent_depth": 3}), actor=actor)
        root_sub = {
            "sub_id": "s_root",
            "subscriber_session_id": root.session_id,
            "subscriber_is_root": True,
            "origin_depth": 0,
            "min_depth": 1,
            "max_depth": None,
            "scope": "descendants",
            "events": ["completed"],
            "tools": [],
            "wake_mode": "immediate",
            "passive_events": [],
            "coalesce_seconds": 0,
            "delivery": "follow_up",
        }
        mid, _, _ = await port.create_child(
            _desc("mid@215", config={"agent_depth": 1, "max_agent_depth": 3}),
            parent=root,
            actor=TrustedActor("t1", "u1", root.session_id),
            call_ref=MessageRef(store.store_id, root.session_id, 1, 1, "assistant", "tc_mid", 1, 0),
            tool_call_id="tc_mid",
            body="mid",
            cancel_propagation="independent",
            extra_subscriptions=[root_sub],
            require_assistant_call=False,
        )
        mb = await port.claim(mid, node_id="n1", boot_id="b1", ttl_s=30.0)
        await port.final(mb, status="completed", final_text="ok", deliver_to_parent=False)
        child, _, _ = await port.create_child(
            _desc("child@215", config={"agent_depth": 2, "max_agent_depth": 3}),
            parent=mid,
            actor=TrustedActor("t1", "u1", mid.session_id),
            call_ref=MessageRef(store.store_id, mid.session_id, 1, 1, "assistant", "tc_ch", 1, 0),
            tool_call_id="tc_ch",
            body="ch",
            cancel_propagation="independent",
            require_assistant_call=False,
        )
        child_sub = {
            **root_sub,
            "sub_id": "s_ch",
            "subscriber_session_id": child.session_id,
            "subscriber_is_root": False,
            "origin_depth": 2,
            "min_depth": 3,
        }
        grand, _, _ = await port.create_child(
            _desc("grand@215", config={"agent_depth": 3}),
            parent=child,
            actor=TrustedActor("t1", "u1", child.session_id),
            call_ref=MessageRef(store.store_id, child.session_id, 1, 1, "assistant", "tc_gr", 1, 0),
            tool_call_id="tc_gr",
            body="gr",
            cancel_propagation="linked",
            extra_subscriptions=[child_sub],
            require_assistant_call=False,
        )
        deleted = await delete_sessions(store, mid.session_id, cascade=False)
        assert deleted == [mid.session_id]
        ch_row = await store._db.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (child.session_id,))
        gr_row = await store._db.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (grand.session_id,))
        assert ch_row["parent_session_id"] is None and ch_row["root_session_id"] == child.session_id and int(ch_row["depth"]) == 0
        assert ch_row["result_route_json"] is None
        assert json.loads(ch_row["descriptor_json"])["config"].get("event_subscriptions") is None
        assert json.loads(ch_row["descriptor_json"])["config"]["agent_depth"] == 0
        assert gr_row["root_session_id"] == child.session_id and int(gr_row["depth"]) == 1
        gr_cfg = json.loads(gr_row["descriptor_json"])["config"]
        assert gr_cfg["agent_depth"] == 1
        assert len(gr_cfg["event_subscriptions"]) == 1
        assert gr_cfg["event_subscriptions"][0]["subscriber_session_id"] == child.session_id
    finally:
        await store.close()
