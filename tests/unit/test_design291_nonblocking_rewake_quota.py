"""Design 291 verification matrix tests (Python SDK):
Non-blocking ``message_agent`` & unified ``auto_close`` rewake quota (0 / 1 / infinity).
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any

import pytest

from power_loop import (
    AgentLoopConfig,
    ExecutionEnvironment,
    InputRef,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeRequestError,
    TrustedActor,
    create_default_tool_registry,
    register_message_agent,
    register_spawn_agent,
)
from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.agent.runtime_store import (
    _NOTICE_UNCLOSED_AUTO_CLOSED,
    _NOTICE_UNCLOSED_DEFERRED,
    _NOTICE_UNCLOSED_OPEN,
    RuntimeInputStore,
    now_ms,
)
from power_loop.cli import (
    _extract_session_summary,
    _format_session_line,
    inspect_store_instance,
)
from power_loop.runtime.event_subscriptions import subscribe_subtree, unsubscribe_subtree

from .session_native_fixture import ACTOR, DESCRIPTOR


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _registry():
    reg = create_default_tool_registry(preset="core", bind=False)
    register_spawn_agent(reg, overwrite=True)
    register_message_agent(reg, overwrite=True)
    return reg


async def _stamp_outbound(store, sid: str, *, msg_seq: int, message_id: str) -> None:
    row = await store._db.fetchone(
        f"SELECT result_route_json FROM {store.t.sessions} WHERE session_id=?",
        (sid,),
    )
    route = json.loads(row["result_route_json"]) if row and row["result_route_json"] else {}
    route["last_outbound_msg_seq"] = msg_seq
    route["last_outbound_msg_id"] = message_id
    await store._db.execute(
        f"UPDATE {store.t.sessions} SET result_route_json=? WHERE session_id=?",
        (json.dumps(route, separators=(",", ":"), sort_keys=True), sid),
    )


async def _wait_for_session(store, sid: str, predicate, *, timeout_s: float = 8.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        row = await store._db.fetchone(
            f"SELECT * FROM {store.t.sessions} WHERE session_id=?",
            (sid,),
        )
        if row is not None and predicate(row):
            return row
        await asyncio.sleep(0.03)
    raise AssertionError(f"session {sid} did not satisfy predicate in {timeout_s}s")


@pytest.mark.asyncio
async def test_d291_scenario1_and_5_persistent_unclosed_notice_and_normal_auto_close_zero_quota(
    registry_store,
):
    """Scenario 1 (auto_close=False unclosed notice) & Scenario 5 (normal auto_close=True 0 quota)."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await port.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "d291-s15-p"})

    # Persistent child (auto_close=False) sends outbound message -> unclosed_message_agent=True,
    # auto_closed=False, persistent notice delivered, stays open with no rewake_quota key.
    p_in = InputRef(store.store_id, "d291-persist", "in-p1")
    persist = await port.create_session(
        replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 1}),
        actor=ACTOR,
        parent=parent,
        result_route={"target": parent, "input_ref": p_in, "result_kind": "agent_result"},
        options={"session_id": "d291-persist", "start_input": p_in},
    )
    await port.accept(persist, "go", message_id="in-p1", actor=ACTOR)
    bp = await port.claim(persist, node_id="n1", boot_id="b1")
    seq = await store.append_message("d291-persist", role="assistant", content="asking parent")
    await _stamp_outbound(store, "d291-persist", msg_seq=seq, message_id="msg_out_1")
    fin_p = await port.final(bp, status="completed", final_text="persist-done")
    assert fin_p.auto_closed is False
    assert fin_p.unclosed_message_agent is True
    assert fin_p.rewake_remaining == "unlimited"
    q_p = await store._db.fetchone(
        f"SELECT content_json FROM {store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1",
        ("d291-s15-p",),
    )
    payload_p = json.loads(str(q_p["content_json"]))
    assert payload_p.get("unclosed_message_agent") is True
    assert payload_p.get("rewake_remaining") == "unlimited"
    assert _NOTICE_UNCLOSED_OPEN in str(payload_p.get("notice") or "")

    # Normal auto_close=True child without outbound message -> closed, rewake_quota absent,
    # AGENT_RESULT omits unclosed_message_agent, parent follow-up rejected with session_closed.
    ac_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "child_spec": {"name": "ac0", "auto_close": True}},
    )
    ac_in = InputRef(store.store_id, "d291-ac0", "in-ac0")
    ac = await port.create_session(
        ac_desc,
        actor=ACTOR,
        parent=parent,
        result_route={"target": parent, "input_ref": ac_in, "result_kind": "agent_result"},
        options={"session_id": "d291-ac0", "start_input": ac_in},
    )
    await port.accept(ac, "go", message_id="in-ac0", actor=ACTOR)
    bac = await port.claim(ac, node_id="n1", boot_id="b1")
    fin_ac = await port.final(bac, status="completed", final_text="ac0-done")
    assert fin_ac.auto_closed is True
    assert fin_ac.unclosed_message_agent is False
    assert fin_ac.rewake_remaining is None
    q_ac = await store._db.fetchone(
        f"SELECT content_json FROM {store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1",
        ("d291-s15-p",),
    )
    assert "unclosed_message_agent" not in str(q_ac["content_json"])
    parent_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "d291-s15-p")
    with pytest.raises(RuntimeRequestError) as exc_info:
        await port.accept(ac, "too late", message_id="msg_late", actor=parent_actor, kind="user")
    assert exc_info.value.code == "session_closed"

    # Auto-close child blocked by wake=0 pending item with unclosed outbound message -> Branch 2 notice!
    ac_blk_in = InputRef(store.store_id, "d291-acblk", "in-acblk")
    ac_blk = await port.create_session(
        ac_desc,
        actor=ACTOR,
        parent=parent,
        result_route={"target": parent, "input_ref": ac_blk_in, "result_kind": "agent_result"},
        options={"session_id": "d291-acblk", "start_input": ac_blk_in},
    )
    await port.accept(ac_blk, "go", message_id="in-acblk", actor=ACTOR)
    bblk = await port.claim(ac_blk, node_id="n1", boot_id="b1")
    bseq = await store.append_message("d291-acblk", role="assistant", content="asking")
    await _stamp_outbound(store, "d291-acblk", msg_seq=bseq, message_id="msg_blk_1")
    await port.accept(ac_blk, "silent", message_id="silent-1", actor=ACTOR, kind="system_notice", wake=False)
    fin_blk = await port.final(bblk, status="completed", final_text="blk-done")
    assert fin_blk.auto_closed is False
    assert fin_blk.unclosed_message_agent is True
    assert fin_blk.rewake_remaining == 1
    q_blk = await store._db.fetchone(
        f"SELECT content_json FROM {store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1",
        ("d291-s15-p",),
    )
    assert _NOTICE_UNCLOSED_DEFERRED in str(q_blk["content_json"])


@pytest.mark.asyncio
async def test_d291_scenario6_queued_reply_and_steer_and_fused_accept_and_claim_closure(
    registry_store,
):
    """Scenario 6: parent reply closes unclosed_message_agent via:
    (a) claim_follow_up mid-turn absorption,
    (b) queued parent reply in follow_up_queue (next_state='queued'),
    (c) fused accept_and_claim fast path."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await port.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "d291-s6-p"})
    parent_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "d291-s6-p")
    ac_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "child_spec": {"name": "ac", "auto_close": True}},
    )

    # (a) Mid-turn steer absorbed via claim_follow_up -> closed!
    c1_in = InputRef(store.store_id, "d291-s6-c1", "in-1")
    c1 = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c1_in, "result_kind": "agent_result"},
        options={"session_id": "d291-s6-c1", "start_input": c1_in},
    )
    await port.accept(c1, "go", message_id="in-1", actor=ACTOR)
    b1 = await port.claim(c1, node_id="n1", boot_id="b1")
    seq1 = await store.append_message("d291-s6-c1", role="assistant", content="ask")
    await _stamp_outbound(store, "d291-s6-c1", msg_seq=seq1, message_id="msg_out_s6a")
    await port.accept(c1, "reply", message_id="msg_in_s6a", actor=parent_actor, kind="user", priority="urgent")
    fu_res = await port.claim_follow_up(b1)
    assert fu_res and fu_res[0] and fu_res[0][0].message_id == "msg_in_s6a"
    fin1 = await port.final(b1, status="completed", final_text="c1-done")
    assert fin1.auto_closed is True and fin1.unclosed_message_agent is False and fin1.rewake_remaining is None

    # (b) Parent reply queued in follow_up_queue (not yet absorbed) when turn finishes -> closed!
    c2_in = InputRef(store.store_id, "d291-s6-c2", "in-2")
    c2 = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c2_in, "result_kind": "agent_result"},
        options={"session_id": "d291-s6-c2", "start_input": c2_in},
    )
    await port.accept(c2, "go", message_id="in-2", actor=ACTOR)
    b2 = await port.claim(c2, node_id="n1", boot_id="b1")
    seq2 = await store.append_message("d291-s6-c2", role="assistant", content="ask2")
    await _stamp_outbound(store, "d291-s6-c2", msg_seq=seq2, message_id="msg_out_s6b")
    await port.accept(c2, "queued reply", message_id="ma_in_s6b", actor=parent_actor, kind="user")
    fin2 = await port.final(b2, status="completed", final_text="c2-done")
    assert fin2.unclosed_message_agent is False and fin2.execution_state == "queued"

    # (c) Fused accept_and_claim path records absorbed_parent_msg_seq!
    c3_in = InputRef(store.store_id, "d291-s6-c3", "in-3")
    c3 = await port.create_session(
        replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 1}),
        actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c3_in, "result_kind": "agent_result"},
        options={"session_id": "d291-s6-c3", "start_input": c3_in},
    )
    await port.accept(c3, "go", message_id="in-3", actor=ACTOR)
    b3 = await port.claim(c3, node_id="n1", boot_id="b1")
    seq3 = await store.append_message("d291-s6-c3", role="assistant", content="ask3")
    await _stamp_outbound(store, "d291-s6-c3", msg_seq=seq3, message_id="msg_out_s6c")
    # Pause in waiting_continuation (via an active timer) so last_outbound_msg_seq persists across sends
    await store.create_timer("d291-s6-c3", due_at=now_ms() + 60_000, note="hold")
    async with store._db.transaction() as tx:
        srow_c3 = await tx.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", ("d291-s6-c3",))
        await port._mark_session_has_async_waits_tx(tx, srow_c3, mark_timers=True)
    fin3_wait = await port.final(b3, status="completed", final_text="", turn_passed=True)
    assert fin3_wait.awaiting_continuation is True
    ac_res = await port.accept_and_claim(
        c3, "fused parent reply", message_id="msg_fused_reply", actor=parent_actor,
        node_id="n1", boot_id="b1", kind="user",
    )
    b3_fused = ac_res[1]
    assert b3_fused is not None and b3_fused.absorbed_parent_msg_seq is not None
    async with store._db.transaction() as tx:
        await store.cancel_session_timers_tx(tx, ("d291-s6-c3",), keep_after_delivery=False)
    fin3 = await port.final(b3_fused, status="completed", final_text="c3-done")
    assert fin3.unclosed_message_agent is False


@pytest.mark.asyncio
async def test_d291_scenario7_grandchild_l2_to_l1_does_not_falsely_close_and_sweep_preserves_l1_quota(
    registry_store,
):
    """Scenario 7 (E2E):
    L1(auto_close=True) sends message_agent(L0), then spawns L2(auto_close=False) and waits.
    L2 sends message_agent(L1) (kind='system_notice') and completes.
    When L1 resumes on send #2 and completes:
    - L2's child->parent system_notice MUST NOT falsely close L1's outbound message to L0!
    - runtime_worker's post-final auto_close descendant sweep MUST close L2 while PRESERVING
      L1's own rewake_quota=1 (via preserve_target_rewake_quota=True)!
    - L0 receives AGENT_RESULT with unclosed_message_agent=true & rewake_remaining=1 and can
      still reopen L1 once!"""
    store, _ = registry_store
    l1_sid_box: list[str] = []
    l2_sid_box: list[str] = []
    l0_results: list[str] = []
    reopened_done = asyncio.Event()

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            last_user = next(
                (str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"),
                "",
            )
            by_cid = {
                str(m.get("tool_call_id") or ""): str(m.get("content") or "")
                for m in msgs
                if m.get("role") == "tool"
            }

            if sid == "s7-l0":
                if "L1_REOPENED_FINAL" in user_texts:
                    reopened_done.set()
                    return LLMResponse(raw_text="L0_ALL_DONE")
                if "L1_DONE_AFTER_L2" in user_texts:
                    if not l0_results:
                        l0_results.append(last_user)
                    if "l0-reply" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("l0-reply", "message_agent", {
                                "target_session_id": l1_sid_box[0],
                                "kind": "reply",
                                "message": "L0_REOPEN_NOW",
                            })],
                        )
                    return LLMResponse(raw_text="L0_REPLIED")
                if not l1_sid_box and "sp-l1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-l1", "spawn_agent", {
                            "action": "create", "name": "l1", "task": "ask l0 then run l2",
                            "system_prompt": "ROLE:S7_L1", "auto_close": True,
                        })],
                    )
                if not l1_sid_box and "sp-l1" in by_cid:
                    l1_sid_box.append(json.loads(by_cid["sp-l1"])["session_id"])
                return LLMResponse(raw_text="L0_WAIT")

            if "ROLE:S7_L1" in sys_prompt:
                if "L0_REOPEN_NOW" in user_texts:
                    return LLMResponse(raw_text="L1_REOPENED_FINAL")
                if "L2_FINISHED" in user_texts:
                    return LLMResponse(raw_text="L1_DONE_AFTER_L2")
                if not l2_sid_box and "l1-msg" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("l1-msg", "message_agent", {
                                "target_session_id": "parent", "kind": "question", "message": "L1_QUESTION_TO_L0",
                            }),
                            _tc("sp-l2", "spawn_agent", {
                                "action": "create", "name": "l2", "task": "ping l1 and finish",
                                "system_prompt": "ROLE:S7_L2", "auto_close": False,
                            }),
                        ],
                    )
                if not l2_sid_box and "sp-l2" in by_cid:
                    l2_sid_box.append(json.loads(by_cid["sp-l2"])["session_id"])
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("l1-pt", "pass_turn", {"reason": "wait l2"})],
                )

            if "ROLE:S7_L2" in sys_prompt:
                if "l2-msg" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l2-msg", "message_agent", {
                            "target_session_id": "parent", "kind": "heads_up", "message": "L2_PING_TO_L1",
                        })],
                    )
                return LLMResponse(raw_text="L2_FINISHED")
            return LLMResponse(raw_text="ok")

        async def close(self):
            pass

    factory = RegistryRuntimeFactory()
    model = _Model()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _registry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="s7-n", boot_id="s7-b",
        capacity=6, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        l0 = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "s7-l0"})
        r0 = await rt.client.send(l0, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(reopened_done.wait(), timeout=10.0)

        assert l0_results and '"unclosed_message_agent": true' in l0_results[0]
        assert '"rewake_remaining": 1' in l0_results[0]
        assert _NOTICE_UNCLOSED_AUTO_CLOSED in l0_results[0]
        # L2 was swept closed before L0 woke, and L1 reopened & ran send #3 cleanly!
        r_l2 = await store._db.fetchone(
            f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", (l2_sid_box[0],),
        )
        assert r_l2["lifecycle"] == "closed"
        r_l1 = await store._db.fetchone(
            f"SELECT lifecycle,send_index FROM {store.t.sessions} WHERE session_id=?", (l1_sid_box[0],),
        )
        assert r_l1["lifecycle"] == "closed" and int(r_l1["send_index"]) >= 3
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_d291_scenario8_idempotency_concurrency_wake_false_and_target_validation(
    registry_store,
):
    """Scenario 8:
    - Idempotent retry of msg_retry after child reopens & re-closes (quota=0) returns existing Receipt!
    - Concurrent double message to closed(quota=1) only decrements quota once and never overwrites running.
    - accept(..., wake=False) on closed(quota=1) raises session_closed without burning quota.
    - target_session_id vs target alias conflict raises invalid_options."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await port.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "s8-p"})
    parent_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "s8-p")
    ac_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "child_spec": {"name": "ac", "auto_close": True}},
    )

    async def _make_revivable_child(sid: str):
        in_ref = InputRef(store.store_id, sid, f"{sid}-in1")
        ch = await port.create_session(
            ac_desc, actor=ACTOR, parent=parent,
            result_route={"target": parent, "input_ref": in_ref, "result_kind": "agent_result"},
            options={"session_id": sid, "start_input": in_ref},
        )
        await port.accept(ch, "go", message_id=f"{sid}-in1", actor=ACTOR)
        b = await port.claim(ch, node_id="n1", boot_id="b1")
        seq = await store.append_message(sid, role="assistant", content="q")
        await _stamp_outbound(store, sid, msg_seq=seq, message_id=f"msg_{sid}_out")
        fin = await port.final(b, status="completed", final_text="done1")
        assert fin.auto_closed is True and fin.rewake_remaining == 1
        return ch

    # 8a) wake=False rejected without burning quota, then idempotent retry after re-close succeeds!
    c1 = await _make_revivable_child("s8-c1")
    with pytest.raises(RuntimeRequestError) as e_w0:
        await port.accept(c1, "silent", message_id="msg_silent", actor=parent_actor, kind="user", wake=False)
    assert e_w0.value.code == "session_closed"
    # Quota still 1 -> wake=True reopens!
    r_open = await port.accept(c1, "reply 1", message_id="msg_retry", actor=parent_actor, kind="user")
    assert r_open.newly_accepted is True
    b2 = await port.claim(c1, node_id="n1", boot_id="b1")
    fin2 = await port.final(b2, status="completed", final_text="done2")
    assert fin2.auto_closed is True and fin2.rewake_remaining is None
    # Child is now closed with quota=0, yet retrying (msg_retry, same body) returns existing Receipt!
    r_dup = await port.accept(c1, "reply 1", message_id="msg_retry", actor=parent_actor, kind="user")
    assert r_dup.newly_accepted is False and r_dup.input_ref == r_open.input_ref

    # 8b) Concurrent double message to closed(quota=1)
    c2 = await _make_revivable_child("s8-c2")
    r_a, r_b = await asyncio.gather(
        port.accept(c2, "msg A", message_id="msg_conc_a", actor=parent_actor, kind="user"),
        port.accept(c2, "msg B", message_id="msg_conc_b", actor=parent_actor, kind="user"),
    )
    assert r_a.newly_accepted is True and r_b.newly_accepted is True
    row_c2 = await store._db.fetchone(
        f"SELECT lifecycle,pending_count,result_route_json FROM {store.t.sessions} WHERE session_id=?",
        ("s8-c2",),
    )
    assert row_c2["lifecycle"] == "open" and int(row_c2["pending_count"]) == 2
    assert "rewake_quota" not in json.loads(row_c2["result_route_json"])

    # 8c) target_session_id / target validation (invalid_options)
    from power_loop.runtime.agent_messaging import _resolve_target_arg
    assert _resolve_target_arg(target_session_id="parent", target=None) == "parent"
    assert _resolve_target_arg(target_session_id=None, target="parent") == "parent"
    assert _resolve_target_arg(target_session_id="s1", target="s1") == "s1"
    with pytest.raises(RuntimeRequestError) as e_miss:
        _resolve_target_arg(target_session_id=None, target=None)
    assert e_miss.value.code == "invalid_options"
    with pytest.raises(RuntimeRequestError) as e_conf:
        _resolve_target_arg(target_session_id="s1", target="s2")
    assert e_conf.value.code == "invalid_options"


@pytest.mark.asyncio
async def test_d291_scenario9_subscriptions_terminal_cleanup_explicit_close_cancel_and_cli(
    registry_store, monkeypatch,
):
    """Scenario 9 + Observability:
    - Design 290 unsubscribe (single-child & all) and subscribe(all, future:on) propagate to
      closed(rewake_quota=1) child without resurrecting unsubscribed rules on reopen.
    - failed / cancelled / recover() clears last_outbound_msg_seq (no leakage to later sends).
    - port.close(), set_lifecycle('closed'), cancel('self'), cancel('subtree') clear rewake_quota.
    - cli.py _extract_session_summary & _format_session_line expose rewake_remaining."""
    from types import SimpleNamespace

    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct

    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
    parent = await port.create_session(parent_desc, actor=ACTOR, options={"session_id": "s9-p"})
    parent_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "s9-p")
    ac_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "child_spec": {"name": "ac", "auto_close": True}},
    )

    async def _make_revivable(sid: str):
        in_ref = InputRef(store.store_id, sid, f"{sid}-in1")
        ch = await port.create_session(
            ac_desc, actor=ACTOR, parent=parent,
            result_route={"target": parent, "input_ref": in_ref, "result_kind": "agent_result"},
            options={"session_id": sid, "start_input": in_ref},
        )
        await port.accept(ch, "go", message_id=f"{sid}-in1", actor=ACTOR)
        b = await port.claim(ch, node_id="n1", boot_id="b1")
        seq = await store.append_message(sid, role="assistant", content="q")
        await _stamp_outbound(store, sid, msg_seq=seq, message_id=f"msg_{sid}_out")
        fin = await port.final(b, status="completed", final_text="done1")
        assert fin.auto_closed is True and fin.rewake_remaining == 1
        return ch

    # 9a) Design 290 subscribe / unsubscribe on closed(rewake_quota=1) child
    c_sub = await _make_revivable("s9-sub")
    await port.accept(parent, "active", message_id="s9-p-m0", actor=ACTOR)
    bp = await port.claim(parent, node_id="n1", boot_id="b1")
    fake_worker = SimpleNamespace(
        inputs=port,
        _active={"s9-p": SimpleNamespace(batch=bp, descriptor=parent_desc)},
        _event_coalesce_tasks={},
    )
    fake_ctx = SimpleNamespace(
        session_id="s9-p",
        parent_session_id=None,
        descriptor=parent_desc,
        actor=ACTOR,
        batch=bp,
    )

    async def _ensure_store():
        return store

    fake_loop = SimpleNamespace(
        _runtime_worker=fake_worker,
        _runtime_worker_context=fake_ctx,
        _active_send_context=SimpleNamespace(session_id="s9-p", store=store, batch=bp),
        _ensure_store=_ensure_store,
        store=store,
        session_id="s9-p",
        descriptor=parent_desc,
    )

    async def _fake_tool_actor(_loop):
        return SimpleNamespace(session_id="s9-p", store=store), parent_actor

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("s9-p")
    try:
        # Subscribe all with future:on -> propagates into closed revivable child!
        res_all1 = await subscribe_subtree(fake_loop, "all", "L1+ on:completed future:on")
        assert res_all1["updated_sessions"] >= 2
        res_all2 = await subscribe_subtree(fake_loop, "all", "L1+ on:failed future:on")
        sub2_id = res_all2["sub_ids"][0]
        # Single-child unsubscribe on closed revivable child removes sub2_id!
        u_res = await unsubscribe_subtree(fake_loop, "s9-sub", sub_id=sub2_id)
        assert u_res["updated_sessions"] >= 1
        # Direct subscribe to closed child MUST still fail with session_closed!
        with pytest.raises(RuntimeRequestError) as e_dir_sub:
            await subscribe_subtree(fake_loop, "s9-sub", "L1 on:tool_failed")
        assert e_dir_sub.value.code == "session_closed"
    finally:
        _current_session_id.reset(tok)
    await port.final(bp, status="completed", final_text="p-done")

    # Reopen child -> 'completed' rule is active, unsubscribed 'failed' rule MUST NOT resurrect!
    await port.accept(c_sub, "wake", message_id="msg_s9_wake", actor=parent_actor, kind="user")
    row_sub = await store._db.fetchone(
        f"SELECT lifecycle,descriptor_json,next_descriptor_json FROM {store.t.sessions} WHERE session_id=?",
        ("s9-sub",),
    )
    assert row_sub["lifecycle"] == "open"
    eff_desc = json.loads(row_sub["descriptor_json"])
    subs = eff_desc.get("config", {}).get("event_subscriptions") or []
    rule_events = {ev for r in subs for ev in (r.get("events") or [])}
    assert "completed" in rule_events
    assert "failed" not in rule_events

    # 9b) Explicit close, set_lifecycle('closed'), cancel('self'), cancel('subtree') all clear quota!
    c_cl = await _make_revivable("s9-cl")
    # CLI observability check (both summary helper AND overview-mode inspect_store_instance!)
    row_cl_before = await store._db.fetchone(
        f"SELECT * FROM {store.t.sessions} WHERE session_id=?", ("s9-cl",),
    )
    summary_cl = _extract_session_summary(dict(row_cl_before), now_ms=now_ms())
    assert summary_cl["rewake_remaining"] == 1
    assert "rewake=1" in _format_session_line(summary_cl)
    overview_data = await inspect_store_instance(store, session_id=None, include_closed=True)
    ov_cl = next(s for s in overview_data["sessions"] if s["session_id"] == "s9-cl")
    assert ov_cl["rewake_remaining"] == 1

    # Fast parent reopen racing with post-final auto_close descendant sweep (preserve_target_rewake_quota=True)
    # MUST abort cleanly without clobbering the reopened session or voiding its pending message!
    c_race = await _make_revivable("s9-race")
    await port.accept(c_race, "fast reopen", message_id="msg_fast_reopen", actor=parent_actor, kind="user")
    sweep_st = await port.set_lifecycle(
        c_race, "closed", actor=ACTOR, inflight="drain", subtree="all",
        close_descendants=True, reason="auto_close", preserve_target_rewake_quota=True,
    )
    assert sweep_st.lifecycle == "open"
    r_race = await store._db.fetchone(
        f"SELECT lifecycle,execution_state,pending_count FROM {store.t.sessions} WHERE session_id=?",
        ("s9-race",),
    )
    assert r_race["lifecycle"] == "open" and r_race["execution_state"] == "queued" and int(r_race["pending_count"]) == 1

    await port.close(c_cl, actor=ACTOR)
    with pytest.raises(RuntimeRequestError) as e_cl:
        await port.accept(c_cl, "after close", message_id="msg_after_cl", actor=parent_actor, kind="user")
    assert e_cl.value.code == "session_closed"

    c_sl = await _make_revivable("s9-sl")
    await port.set_lifecycle(c_sl, "closed", actor=ACTOR)
    with pytest.raises(RuntimeRequestError) as e_sl:
        await port.accept(c_sl, "after set_lc", message_id="msg_after_sl", actor=parent_actor, kind="user")
    assert e_sl.value.code == "session_closed"

    c_cs = await _make_revivable("s9-cs")
    await port.cancel(c_cs, actor=ACTOR, scope="self")
    with pytest.raises(RuntimeRequestError) as e_cs:
        await port.accept(c_cs, "after cancel self", message_id="msg_after_cs", actor=parent_actor, kind="user")
    assert e_cs.value.code == "session_closed"

    c_sub_cancel = await _make_revivable("s9-subc")
    await port.cancel(parent, actor=ACTOR, scope="subtree")
    with pytest.raises(RuntimeRequestError) as e_subc:
        await port.accept(
            c_sub_cancel, "after cancel subtree", message_id="msg_after_subc", actor=parent_actor, kind="user",
        )
    assert e_subc.value.code == "session_closed"

    # 9c) failed & recover() clear last_outbound_msg_seq so it never leaks to later sends
    c_fail_in = InputRef(store.store_id, "s9-fail", "s9-f1")
    c_fail = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_fail_in, "result_kind": "agent_result"},
        options={"session_id": "s9-fail", "start_input": c_fail_in},
    )
    await port.accept(c_fail, "go", message_id="s9-f1", actor=ACTOR)
    bf = await port.claim(c_fail, node_id="n1", boot_id="b1")
    fseq = await store.append_message("s9-fail", role="assistant", content="q")
    await _stamp_outbound(store, "s9-fail", msg_seq=fseq, message_id="msg_fail_out")
    await port.final(bf, status="failed", final_text="", error="err", error_code="err")
    rf = await store._db.fetchone(
        f"SELECT result_route_json FROM {store.t.sessions} WHERE session_id=?", ("s9-fail",),
    )
    assert "last_outbound_msg_seq" not in json.loads(rf["result_route_json"])

    # recover() clears stale last_outbound_msg_seq after crashed lease
    c_rec_in = InputRef(store.store_id, "s9-rec", "s9-r1")
    c_rec = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_rec_in, "result_kind": "agent_result"},
        options={"session_id": "s9-rec", "start_input": c_rec_in},
    )
    await port.accept(c_rec, "go", message_id="s9-r1", actor=ACTOR)
    await port.claim(c_rec, node_id="dead-n", boot_id="dead-b", ttl_s=0.001)
    rseq = await store.append_message("s9-rec", role="assistant", content="q")
    await _stamp_outbound(store, "s9-rec", msg_seq=rseq, message_id="msg_rec_out")
    await asyncio.sleep(0.02)
    await port.recover(c_rec, node_id="rec-n", boot_id="rec-b")
    rrec = await store._db.fetchone(
        f"SELECT result_route_json FROM {store.t.sessions} WHERE session_id=?", ("s9-rec",),
    )
    assert "last_outbound_msg_seq" not in json.loads(rrec["result_route_json"])
