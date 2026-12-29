"""Comprehensive Design 277 tests: cascading subtree event subscriptions,
10s coalesced wakes, filtered tool events, dynamic subscribe/unsubscribe,
exception isolation, and corrupt-data self-healing across restarts.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any

import pytest

from power_loop import (
    SPAWN_AGENT_DEFINITION,
    AgentLoopConfig,
    ExecutionEnvironment,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    create_default_tool_registry,
    register_message_agent,
    register_spawn_agent,
)
from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.agent.runtime_store import now_ms
from power_loop.contracts.event_payloads import ToolCallCompletedPayload, ToolCallFailedPayload
from power_loop.contracts.events import AgentEvent, AgentEventType
from power_loop.runtime.event_subscriptions import (
    MAX_TOOL_EVENTS_PER_SEND,
    EventWakeHookContext,
    aggregate_matching_rules,
    merge_inherited_subscriptions,
    parse_persisted_subscriptions,
    parse_subscribe_input,
    subtree_event_message_id,
)
from power_loop.runtime.spec import AgentSpec
from power_loop.tools.registry import ToolRegistry

from .session_native_fixture import ACTOR, DESCRIPTOR


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _reg() -> ToolRegistry:
    reg = create_default_tool_registry(preset="core", bind=False)
    register_spawn_agent(reg, overwrite=True)
    register_message_agent(reg, overwrite=True)
    return reg


async def _wait_for(predicate, *, timeout_s: float = 8.0, msg: str = "predicate"):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        val = await predicate()
        if val:
            return val
        await asyncio.sleep(0.03)
    raise AssertionError(f"Timed out waiting for {msg} ({timeout_s}s)")


def test_spawn_agent_definition_9_actions_and_description_budget():
    assert len(SPAWN_AGENT_DEFINITION.description) <= 700, len(SPAWN_AGENT_DEFINITION.description)
    props = SPAWN_AGENT_DEFINITION.input_schema["properties"]
    assert props["action"]["enum"] == [
        "create", "list", "tree", "status", "messages", "subscribe", "unsubscribe", "cancel", "close",
    ]
    assert "subscribe" in props
    assert "sub_id" in props
    assert "[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]" in SPAWN_AGENT_DEFINITION.description


def test_parse_subscribe_spec_validation_and_kinship_math():
    gc_list = parse_subscribe_input(
        "L2+", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )
    assert len(gc_list) == 1
    gc = gc_list[0]
    assert (gc.origin_depth, gc.min_depth, gc.max_depth) == (0, 2, None)
    assert gc.wake_mode == "coalesced" and gc.coalesce_seconds == 10
    assert gc.delivery == "follow_up"

    assert parse_subscribe_input(
        "none", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    ) == []

    with pytest.raises(RuntimeRequestError):
        parse_subscribe_input(
            "L1", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=2, action="subscribe",
        )

    with pytest.raises(RuntimeRequestError):
        parse_subscribe_input(
            {"depth": {"min": 2}, "events": ["tool_completed"]},
            caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )

    with pytest.raises(RuntimeRequestError):
        parse_subscribe_input(
            {"depth": {"min": 2}, "events": ["tool_completed"], "tools": ["*"]},
            caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )

    # passive_events auto-includes valid event into events (Design 290 §2.3); invalid event still raises.
    with pytest.raises(RuntimeRequestError):
        parse_subscribe_input(
            {"depth": {"min": 2}, "events": ["completed"], "passive_events": ["bogus_event"]},
            caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )

    zero_delay = parse_subscribe_input(
        {"depth": {"min": 2}, "events": ["completed"], "coalesce_seconds": 0},
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    assert zero_delay.coalesce_seconds == 0 and zero_delay.wake_mode == "immediate"

    to = parse_subscribe_input(
        {"depth": 0, "events": ["tool_failed"], "tools": ["bash"]},
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=2, action="subscribe",
    )[0]
    assert (to.min_depth, to.max_depth) == (2, 2) and to.include_future is False


def test_aggregate_matching_rules_dedup_and_strongest_wins():
    r_passive = parse_subscribe_input(
        {"depth": {"min": 1}, "events": ["completed", "waiting", "tool_completed"],
         "tools": ["app"], "wake_mode": "passive"},
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    r_coal = parse_subscribe_input(
        {"depth": {"min": 2}, "events": ["completed", "failed"],
         "wake_mode": "coalesced", "coalesce_seconds": 12},
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    r_steer = parse_subscribe_input(
        {"depth": {"min": 2}, "events": ["completed"], "delivery": "steer",
         "coalesce_seconds": 5},
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    subs = [r_passive.to_dict(), r_coal.to_dict(), r_steer.to_dict()]

    # Direct child (L1): completed skipped by direct-child dedup; tool_completed allowed.
    assert aggregate_matching_rules(
        subs, source_depth=1, source_parent_sid="l0", event_type="completed",
    ) == {}
    assert "l0" in aggregate_matching_rules(
        subs, source_depth=1, source_parent_sid="l0", event_type="tool_completed", tool_name="app",
    )
    # Waiting dedup when child already messaged subscriber this send.
    assert aggregate_matching_rules(
        subs, source_depth=1, source_parent_sid="l0", event_type="waiting", messaged_targets={"l0"},
    ) == {}

    # Grandchild (L2): strongest-wins merges passive + coalesced + steer -> immediate + steer.
    agg = aggregate_matching_rules(
        subs, source_depth=2, source_parent_sid="l1", event_type="completed",
    )
    assert agg["l0"].wake_mode == "immediate"
    assert agg["l0"].delivery == "steer"
    assert len(agg["l0"].sub_ids) == 3

    # Failed event always uses 0s fast-lane even under coalesced rule.
    agg_fail = aggregate_matching_rules(
        [r_coal.to_dict()], source_depth=2, source_parent_sid="l1", event_type="failed",
    )
    assert agg_fail["l0"].wake_mode == "immediate" and agg_fail["l0"].coalesce_seconds == 0


def test_parse_persisted_subscriptions_tolerant_and_merge():
    dirty = [
        "not-a-dict",
        {"subscriber_session_id": "", "events": ["completed"]},
        {"subscriber_session_id": "l0", "events": ["tool_completed"], "tools": ["*"]},
        {
            "subscriber_session_id": "l0", "subscriber_is_root": True, "origin_depth": 0,
            "min_depth": 2, "max_depth": None, "scope": "grandchildren",
            "events": ["completed", "future_unknown_event"], "tools": [],
            "wake_mode": "bogus", "coalesce_seconds": 999, "delivery": "bogus",
        },
    ]
    parsed = parse_persisted_subscriptions(dirty)
    assert len(parsed) == 1
    assert parsed[0].events == ("completed",)
    assert parsed[0].wake_mode == "coalesced"
    assert parsed[0].coalesce_seconds == 10
    assert parsed[0].delivery == "follow_up"
    assert parsed[0].include_future is True and parsed[0].expires_at_ms is None

    healed = merge_inherited_subscriptions(dirty, None, child_depth=2)
    assert len(healed) == 1 and healed[0]["subscriber_session_id"] == "l0"


@pytest.mark.asyncio
async def test_three_level_cascade_coalesced_burst_and_dedup(registry_store):
    """L0 spawns L1 with subscribe='grandchildren' (coalesce_seconds=0.2 via direct spec / 1s fast test).
    L1 spawns 3 L2s rapidly -> L0 gets ZERO sub_evt for L1, L2 inherits L0's rule,
    L0 gets coalesced spawned+completed events (including auto_close=True on one L2),
    and background child of L1 does NOT inherit event_subscriptions."""
    store, _ = registry_store
    l1_sid_box: list[str] = []
    l2_sids: list[str] = []
    l0_sub_events_seen: list[str] = []
    l2_done = asyncio.Event()

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            by_cid = {
                str(m.get("tool_call_id") or ""): str(m.get("content") or "")
                for m in msgs if m.get("role") == "tool"
            }

            if sid == "ev-l0":
                if "SUBTREE_EVENT" in user_texts:
                    l0_sub_events_seen.append(user_texts)
                    if "L2_DONE_3" in user_texts and "L2_DONE_2" in user_texts and "L2_DONE_1" in user_texts:
                        l2_done.set()
                    return LLMResponse(raw_text="L0_NOTED")
                if "sp-l1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-l1", "spawn_agent", {
                            "action": "create",
                            "name": "maker-l1",
                            "task": "spawn 3 specialists",
                            "system_prompt": "ROLE:L1",
                            "subscribe": {
                                "depth": {"min": 2},
                                "events": ["spawned", "completed", "failed", "waiting"],
                                "wake_mode": "coalesced",
                                "coalesce_seconds": 1,
                            },
                        })],
                    )
                l1_sid_box.append(json.loads(by_cid["sp-l1"])["session_id"])
                return LLMResponse(raw_text="L0_WAITING")

            if "ROLE:L1" in sys_prompt:
                if "sp-l2-1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("sp-l2-1", "spawn_agent", {
                                "action": "create", "name": "spec-1", "task": "t1",
                                "system_prompt": "ROLE:L2_1", "auto_close": True,
                            }),
                            _tc("sp-l2-2", "spawn_agent", {
                                "action": "create", "name": "spec-2", "task": "t2",
                                "system_prompt": "ROLE:L2_2",
                            }),
                            _tc("sp-l2-3", "spawn_agent", {
                                "action": "create", "name": "spec-3", "task": "t3",
                                "system_prompt": "ROLE:L2_3",
                            }),
                        ],
                    )
                if not l2_sids:
                    for cid in ("sp-l2-1", "sp-l2-2", "sp-l2-3"):
                        l2_sids.append(json.loads(by_cid[cid])["session_id"])
                return LLMResponse(raw_text="L1_DONE")

            if "ROLE:L2_1" in sys_prompt:
                return LLMResponse(raw_text="L2_DONE_1")
            if "ROLE:L2_2" in sys_prompt:
                return LLMResponse(raw_text="L2_DONE_2")
            return LLMResponse(raw_text="L2_DONE_3")

        async def close(self):
            pass

    model = _Model()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        sp = str((_d.config.get("child_spec") or {}).get("system_prompt") or "")
        return ExecutionEnvironment(
            model, _reg(), AgentLoopConfig(context_budget_tokens=10**9, system_prompt=sp),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="ev-n", boot_id="ev-b",
        capacity=8, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 3})
        l0 = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "ev-l0"})
        await rt.client.send(l0, "build app", message_id="ev-m0", actor=ACTOR)
        await asyncio.wait_for(l2_done.wait(), timeout=10.0)

        assert len(l2_sids) == 3
        # Verify L2 #1 auto-closed yet still emitted completed event to L0!
        r_l2_1 = await store._db.fetchone(
            f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", (l2_sids[0],),
        )
        assert r_l2_1["lifecycle"] == "closed"

        # Verify NO sub_evt was sent to L0 for direct child L1.
        l0_evts = await store._db.fetchall(
            f"SELECT content_json FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND item_id LIKE 'sub_evt:%'",
            ("ev-l0",),
        )
        assert l0_evts
        for row in l0_evts:
            assert l1_sid_box[0] not in row["content_json"] or f"parent_session_id: {l1_sid_box[0]}" in row["content_json"]

        # Verify background child created under L1 does NOT inherit event_subscriptions (P1-4).
        l1_row = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (l1_sid_box[0],),
        )
        l1_desc = json.loads(l1_row["descriptor_json"])
        assert len(l1_desc["config"].get("event_subscriptions", [])) == 1
        bg_desc = replace(DESCRIPTOR, kind="background", config={"job": "noop"})
        bg_call_ref = type("Ref", (), {
            "seq": 1,
            "to_dict": lambda self: {
                "store_id": store.store_id, "session_id": l1_sid_box[0], "seq": 1,
            },
        })()
        bg_target, _, _ = await rt.worker.inputs.create_child(
            bg_desc,
            parent=TargetRef(store.store_id, l1_sid_box[0]),
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, l1_sid_box[0]),
            call_ref=bg_call_ref,
            tool_call_id="bg-tc-1",
            body="bg job",
            result_kind="background_result",
            require_assistant_call=False,
        )
        bg_row = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (bg_target.session_id,),
        )
        assert "event_subscriptions" not in json.loads(bg_row["descriptor_json"]).get("config", {})
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_create_child_idempotent_retry_with_inherited_subscriptions(registry_store):
    """Design 277 P0-6: retrying create_child with the same raw descriptor succeeds even when
    the stored child descriptor_hash evolved from inherited/dynamic subscriptions."""
    store, _ = registry_store
    inputs = RuntimeInputStore_from(store)
    gc_rule = parse_subscribe_input(
        "L2+", caller_sid="rc-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l0_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 3})
    l1_desc = replace(
        DESCRIPTOR,
        config={
            **dict(DESCRIPTOR.config),
            "agent_depth": 1,
            "max_agent_depth": 3,
            "event_subscriptions": [gc_rule.to_dict()],
        },
    )
    await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "rc-l0"})
    await inputs.create_session(l1_desc, actor=ACTOR, options={"session_id": "rc-l1"})

    call_ref = type("Ref", (), {
        "seq": 1,
        "to_dict": lambda self: {"store_id": store.store_id, "session_id": "rc-l1", "seq": 1},
    })()
    raw_child_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 2, "max_agent_depth": 3})
    actor_l1 = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "rc-l1")

    t1, s1, r1 = await inputs.create_child(
        raw_child_desc, parent=TargetRef(store.store_id, "rc-l1"), actor=actor_l1,
        call_ref=call_ref, tool_call_id="tc-retry-1", body="work", require_assistant_call=False,
    )
    assert r1.newly_accepted is True

    # Retry with exact raw_child_desc (without inherited event_subscriptions): must NOT raise creation_conflict!
    t2, s2, r2 = await inputs.create_child(
        raw_child_desc, parent=TargetRef(store.store_id, "rc-l1"), actor=actor_l1,
        call_ref=call_ref, tool_call_id="tc-retry-1", body="work", require_assistant_call=False,
    )
    assert t2 == t1 and s2 == s1 and r2.newly_accepted is False


def RuntimeInputStore_from(store):
    from power_loop.agent.runtime_store import RuntimeInputStore
    return RuntimeInputStore(store)


@pytest.mark.asyncio
async def test_passive_piggyback_and_poison_quarantine_and_claim_guard(registry_store):
    """Design 277 §4.2 & §4.3.3:
    1. Pure passive sub_evt: is never promoted by promote_pending_wake or _recover_coalesced_sub_evts.
    2. User message piggybacks passive sub_evt: so promote_pending_wake finds nothing.
    3. Corrupt sub_evt: row is quarantined to status='void', terminal_status='failed',
       resetting queued -> idle when last wake=1 row is quarantined.
    4. claim() mixed batch voids poison sub_evt: and delivers healthy user message.
    5. claim() all-poison batch rolls back + quarantines to idle without bricking session.
    6. claim_follow_up() voids poison inline while keeping session running."""
    store, _ = registry_store
    inputs = RuntimeInputStore_from(store)
    target = TargetRef(store.store_id, "heal-s1")
    await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "heal-s1"})

    # 1) Pure passive sub_evt (no coalesce_due_ms) must NOT promote.
    passive_id = subtree_event_message_id(store.store_id, "heal-s1", "src-1", event_type="spawned")
    await inputs.accept(
        target, "passive body", message_id=passive_id, actor=ACTOR,
        kind="system_notice", wake=False, public=False,
        meta={"sub_evt": {"event_type": "spawned", "source_session_id": "src-1", "source_send_index": None, "tool_call_id": None, "planned_delay_s": 0, "host_managed_wake": False, "sub_ids": ["sub_1"]}},
    )
    should_act, promoted, has_wake, sample = await inputs.promote_pending_wake(target)
    assert (should_act, promoted, has_wake, sample) == (False, 0, False, None)

    # 2) Poison wake=1 sub_evt alone on its own clean session -> claim() returns None,
    #    quarantines row to 'void', resets queued -> idle!
    all_bad_target = TargetRef(store.store_id, "heal-s2")
    await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "heal-s2"})
    bad_id = "sub_evt:" + "a" * 48
    await inputs.accept(
        all_bad_target, "will corrupt", message_id=bad_id, actor=ACTOR,
        kind="system_notice", wake=True, public=False,
    )
    await store._db.execute(
        f"UPDATE {store.t.follow_up_queue} SET content_json='{{broken' WHERE session_id=? AND item_id=?",
        ("heal-s2", bad_id),
    )
    claimed = await inputs.claim(all_bad_target, node_id="n1", boot_id="b1", ttl_s=30)
    assert claimed is None
    bad_row = await store._db.fetchone(
        f"SELECT status,terminal_status,error_code FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id=?",
        ("heal-s2", bad_id),
    )
    assert (bad_row["status"], bad_row["terminal_status"], bad_row["error_code"]) == ("void", "failed", "corrupt_sub_evt")
    srow = await store._db.fetchone(
        f"SELECT execution_state,wake_pending_count FROM {store.t.sessions} WHERE session_id=?",
        ("heal-s2",),
    )
    assert (srow["execution_state"], int(srow["wake_pending_count"])) == ("idle", 0)

    # 3) Mixed batch (1 poison sub_evt + 1 healthy user message) -> voids poison, delivers healthy user message + passive!
    bad_id2 = "sub_evt:" + "b" * 48
    await inputs.accept(
        target, "will corrupt 2", message_id=bad_id2, actor=ACTOR,
        kind="system_notice", wake=False, public=False,
    )
    await store._db.execute(
        f"UPDATE {store.t.follow_up_queue} SET content_json='{{bad2' WHERE session_id=? AND item_id=?",
        ("heal-s1", bad_id2),
    )
    await inputs.accept(target, "hello healthy", message_id="usr-healthy-1", actor=ACTOR, wake=True)
    batch = await inputs.claim(target, node_id="n1", boot_id="b1", ttl_s=30)
    assert batch is not None
    assert "hello healthy" in batch.user_row.content
    assert "passive body" in batch.user_row.content
    assert "bad2" not in batch.user_row.content

    # 4) claim_follow_up() poison row while running -> voids inline, returns None, keeps running!
    bad_id3 = "sub_evt:" + "c" * 48
    await inputs.accept(
        target, "will corrupt 3", message_id=bad_id3, actor=ACTOR,
        kind="system_notice", wake=True, public=False,
    )
    await store._db.execute(
        f"UPDATE {store.t.follow_up_queue} SET meta_json='not-json' WHERE session_id=? AND item_id=?",
        ("heal-s1", bad_id3),
    )
    assert await inputs.claim_follow_up(batch) is None
    srow2 = await store._db.fetchone(
        f"SELECT execution_state FROM {store.t.sessions} WHERE session_id=?", ("heal-s1",),
    )
    assert srow2["execution_state"] == "running"


@pytest.mark.asyncio
async def test_unsubscribe_partial_sub_id_pruning_and_void_remnants(registry_store, monkeypatch):
    """Partial unsubscribe(sub_id='sub_a') writes back pruned sub_ids=['sub_b'] while keeping
    row pending; unsubscribing 'sub_b' voids the wake=0 row (status='void', terminal_status='cancelled')."""
    store, _ = registry_store
    inputs = RuntimeInputStore_from(store)
    from power_loop.runtime.event_subscriptions import subscribe_subtree, unsubscribe_subtree

    sub_a = parse_subscribe_input(
        {"depth": {"min": 1}, "events": ["completed"], "coalesce_seconds": 60},
        caller_sid="u-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    sub_b = parse_subscribe_input(
        {"depth": {"min": 1}, "events": ["completed", "failed"], "coalesce_seconds": 60},
        caller_sid="u-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l0_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 3})
    l1_desc = replace(
        DESCRIPTOR,
        config={
            **dict(DESCRIPTOR.config),
            "agent_depth": 1, "max_agent_depth": 3,
            "event_subscriptions": [sub_a.to_dict(), sub_b.to_dict()],
        },
    )
    await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "u-l0"})
    await inputs.create_session(
        l1_desc, actor=ACTOR, parent=TargetRef(store.store_id, "u-l0"),
        options={"session_id": "u-l1"},
    )

    msg_id = subtree_event_message_id(store.store_id, "u-l0", "u-l1", event_type="completed", send_index=1)
    await inputs.accept(
        TargetRef(store.store_id, "u-l0"), "evt body", message_id=msg_id, actor=ACTOR,
        kind="system_notice", wake=False, public=False,
        meta={
            "sub_evt": {
                "event_type": "completed", "source_session_id": "u-l1",
                "source_send_index": 1, "tool_call_id": None,
                "planned_delay_s": 60, "host_managed_wake": False,
                "sub_ids": [sub_a.sub_id, sub_b.sub_id],
            },
            "coalesce_due_ms": now_ms() + 60_000,
        },
    )

    class _FakeCtx:
        session_id = "u-l0"
        parent_session_id = None
        descriptor = l0_desc
        actor = ACTOR
        batch = type("B", (), {"tenant_id": ACTOR.tenant_id, "principal_id": ACTOR.principal_id})()

    _inputs = inputs

    class _FakeWorker:
        inputs = _inputs
        _active = {}
        _event_coalesce_tasks = {}

    _store = store

    class _FakeLoop:
        store = _store
        _runtime_worker_context = _FakeCtx()
        _runtime_worker = _FakeWorker()
        tool_registry = _reg()

    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct

    async def _fake_tool_actor(_loop):
        return (
            type("Send", (), {"session_id": "u-l0", "store": _store})(),
            TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "u-l0"),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("u-l0")
    try:
        # Partial unsubscribe of sub_a -> row stays pending with sub_ids=[sub_b]
        res1 = await unsubscribe_subtree(_FakeLoop(), "u-l1", sub_id=sub_a.sub_id)
        assert res1["removed_rules"] == 1 and res1["pruned_pending_events"] == 1 and res1["voided_pending_events"] == 0
        row1 = await store._db.fetchone(
            f"SELECT status,meta_json FROM {store.t.follow_up_queue} WHERE session_id='u-l0' AND item_id=?", (msg_id,),
        )
        assert row1["status"] == "pending"
        assert json.loads(row1["meta_json"])["sub_evt"]["sub_ids"] == [sub_b.sub_id]

        # Unsubscribe remaining sub_b -> row is voided (status='void', terminal_status='cancelled', error_code='unsubscribed')
        res2 = await unsubscribe_subtree(_FakeLoop(), "u-l1", sub_id=sub_b.sub_id)
        assert res2["removed_rules"] == 1 and res2["voided_pending_events"] == 1
        row2 = await store._db.fetchone(
            f"SELECT status,terminal_status,error_code FROM {store.t.follow_up_queue} WHERE session_id='u-l0' AND item_id=?", (msg_id,),
        )
        assert (row2["status"], row2["terminal_status"], row2["error_code"]) == ("void", "cancelled", "unsubscribed")

        # Verify subscribe_subtree re-attaches cleanly
        sub_res = await subscribe_subtree(_FakeLoop(), "u-l1", {"depth": {"min": 1}, "events": ["failed"]})
        assert sub_res["updated_sessions"] == 1 and sub_res["active_count"] == 1
    finally:
        _current_session_id.reset(tok)


@pytest.mark.asyncio
async def test_tool_events_no_double_fire_cap_and_hook_isolation(registry_store):
    """TOOL_CALL_FAILED followed by TOOL_CALL_COMPLETED(failed=True) emits ONLY tool_failed,
    caps at MAX_TOOL_EVENTS_PER_SEND, and event_wake_hook exceptions never disrupt execution."""
    store, _ = registry_store
    hook_calls: list[EventWakeHookContext] = []

    async def _flaky_hook(hctx: EventWakeHookContext) -> bool:
        hook_calls.append(hctx)
        raise RuntimeError("simulated api outage")

    factory = RegistryRuntimeFactory()
    rt = Runtime(
        store=store, factory=factory, node_id="te-n", boot_id="te-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
        event_wake_hook=_flaky_hook,
    )
    inputs = rt.worker.inputs
    sub = parse_subscribe_input(
        {"depth": {"min": 1}, "events": ["tool_completed", "tool_failed"], "tools": ["app"]},
        caller_sid="te-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l0_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0})
    l1_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "event_subscriptions": [sub.to_dict()]},
    )
    await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "te-l0"})
    await inputs.create_session(l1_desc, actor=ACTOR, options={"session_id": "te-l1"})

    from power_loop.agent.runtime_worker import _SessionExecution
    from power_loop.core.events import AgentEventBus
    batch = type("B", (), {
        "tenant_id": ACTOR.tenant_id, "principal_id": ACTOR.principal_id,
        "send_index": 1, "start_input_message_id": "start-1", "owner_epoch": 1,
        "cancel_by": None, "input_refs": (type("R", (), {"session_id": "te-l1", "message_id": "m1"})(),),
        "max_rounds_override": None,
    })()
    ctx = _SessionExecution(rt.runtime if hasattr(rt, "runtime") else rt, "te-l1", l1_desc, batch, ACTOR, "te-l0")
    ctx.event_bus = AgentEventBus()
    rt.worker.ensure_tool_event_listener(ctx)
    assert ctx.tool_evt_listener_mounted is True

    # Pipeline emits FAILED followed by COMPLETED(failed=True) -> MUST emit ONLY tool_failed!
    ctx.event_bus.publish(AgentEvent(
        type=AgentEventType.TOOL_CALL_FAILED,
        data=ToolCallFailedPayload(name="app", output="boom detail", tool_call_id="call-fail-1"),
        session_id="te-l1",
    ))
    ctx.event_bus.publish(AgentEvent(
        type=AgentEventType.TOOL_CALL_COMPLETED,
        data=ToolCallCompletedPayload(name="app", output="boom detail", tool_call_id="call-fail-1", failed=True),
        session_id="te-l1",
    ))
    # Ignored tool (not in whitelist)
    ctx.event_bus.publish(AgentEvent(
        type=AgentEventType.TOOL_CALL_COMPLETED,
        data=ToolCallCompletedPayload(name="bash", output="ok", tool_call_id="call-ign-1", failed=False),
        session_id="te-l1",
    ))
    # Emit MAX_TOOL_EVENTS_PER_SEND + 3 more healthy calls to verify cap + 1 truncation notice
    for i in range(MAX_TOOL_EVENTS_PER_SEND + 3):
        ctx.event_bus.publish(AgentEvent(
            type=AgentEventType.TOOL_CALL_COMPLETED,
            data=ToolCallCompletedPayload(name="app", output=f"ok-{i}", tool_call_id=f"call-ok-{i}", failed=False),
            session_id="te-l1",
        ))
    await asyncio.gather(*list(ctx.tool_evt_tasks), return_exceptions=True)

    rows = await store._db.fetchall(
        f"SELECT content_json FROM {store.t.follow_up_queue} WHERE session_id='te-l0' AND item_id LIKE 'sub_evt:%' ORDER BY id ASC",
    )
    texts = [json.loads(r["content_json"]) for r in rows]
    assert len(texts) == MAX_TOOL_EVENTS_PER_SEND + 1
    assert sum("event: tool_failed" in t and "boom detail" in t for t in texts) == 1
    assert sum("call-fail-1" in t for t in texts) == 1
    assert not any("call-ign-1" in t for t in texts)
    assert any("truncated" in t for t in texts)
    assert len(hook_calls) >= 1  # hook raised RuntimeError, never broke emission
    await rt.worker.shutdown(timeout_s=3, cancel_running=True)
    await rt.client.aclose()
    await rt.transport.aclose()


def test_agentspec_accepts_subscriptions_field():
    s = AgentSpec(name="x", system_prompt="p", subscriptions=[{"subscriber_session_id": "l0"}])
    assert s.subscriptions == [{"subscriber_session_id": "l0"}]
    with pytest.raises(Exception):
        AgentSpec(name="x", system_prompt="p", subscriptions="bad")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_recover_crash_lease_emits_failed_event(registry_store):
    """RuntimeInputStore.recover() populates event_subscriptions & source_meta so
    crash-lease recovery emits 'failed' through _notify_results."""
    store, _ = registry_store
    factory = RegistryRuntimeFactory()
    rt = Runtime(
        store=store, factory=factory, node_id="rec-n", boot_id="rec-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
    )
    inputs = rt.worker.inputs
    sub = parse_subscribe_input(
        "L2+", caller_sid="rec-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l0_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 3})
    l1_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "max_agent_depth": 3, "event_subscriptions": [sub.to_dict()]},
    )
    l2_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 2, "max_agent_depth": 3, "event_subscriptions": [sub.to_dict()]},
    )
    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "rec-l0"})
    l1 = await inputs.create_session(l1_desc, actor=ACTOR, parent=l0, options={"session_id": "rec-l1"})
    l2 = await inputs.create_session(l2_desc, actor=ACTOR, parent=l1, options={"session_id": "rec-l2"})
    await inputs.accept(l2, "boom work", message_id="rec-m1", actor=ACTOR, wake=True)
    claimed = await inputs.claim(l2, node_id="dead-n", boot_id="dead-b", ttl_s=1)
    assert claimed is not None
    # Force lease expiration so recover() terminates the crashed run.
    await store._db.execute(
        f"UPDATE {store.t.sessions} SET owner_lease_until_ms=? WHERE session_id=?",
        (now_ms() - 5000, "rec-l2"),
    )
    final_batch = await inputs.recover(l2, node_id="rec-n", boot_id="rec-b", ttl_s=30)
    assert final_batch is not None
    assert final_batch.event_subscriptions
    assert final_batch.source_meta is not None
    assert final_batch.source_meta["status"] in ("failed", "interrupted")

    await rt.worker._notify_results(final_batch)
    evts = await store._db.fetchall(
        f"SELECT wake,content_json,meta_json FROM {store.t.follow_up_queue} "
        "WHERE session_id=? AND item_id LIKE 'sub_evt:%'",
        (l0.session_id,),
    )
    assert len(evts) == 1
    assert int(evts[0]["wake"]) == 1  # failed uses 0s fast-lane even when coalesce_seconds=60
    assert "event: failed" in json.loads(evts[0]["content_json"])
    await rt.worker.shutdown(timeout_s=3, cancel_running=True)
    await rt.client.aclose()
    await rt.transport.aclose()


@pytest.mark.asyncio
async def test_recover_coalesced_sub_evts_min_due_quarantine_and_host_skip(registry_store):
    """_recover_coalesced_sub_evts():
    - groups by session_id taking min(coalesce_due_ms);
    - promotes due sessions once;
    - arms local timer for future sessions without promoting;
    - quarantines corrupt sub_evt rows without raising;
    - skips host_managed_wake=True entries and pure passive entries."""
    store, _ = registry_store
    factory = RegistryRuntimeFactory()
    rt = Runtime(
        store=store, factory=factory, node_id="rcov-n", boot_id="rcov-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
    )
    inputs = rt.worker.inputs
    s_due = await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "rcov-due"})
    s_fut = await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "rcov-fut"})
    s_host = await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "rcov-host"})
    s_bad = await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "rcov-bad"})
    now_val = now_ms()

    # Due session has 1 past-due + 1 future item -> min_due <= now -> promote once!
    id_due1 = subtree_event_message_id(store.store_id, "rcov-due", "src-1", event_type="completed", send_index=1)
    id_due2 = subtree_event_message_id(store.store_id, "rcov-due", "src-2", event_type="completed", send_index=1)
    await inputs.accept(
        s_due, "due 1", message_id=id_due1, actor=ACTOR, kind="system_notice", wake=False, public=False,
        meta={"sub_evt": {"event_type": "completed", "source_session_id": "src-1", "source_send_index": 1, "tool_call_id": None, "planned_delay_s": 10, "host_managed_wake": False, "sub_ids": ["sub_1"]}, "coalesce_due_ms": now_val - 2000},
    )
    await inputs.accept(
        s_due, "due 2", message_id=id_due2, actor=ACTOR, kind="system_notice", wake=False, public=False,
        meta={"sub_evt": {"event_type": "completed", "source_session_id": "src-2", "source_send_index": 1, "tool_call_id": None, "planned_delay_s": 10, "host_managed_wake": False, "sub_ids": ["sub_1"]}, "coalesce_due_ms": now_val + 60_000},
    )
    # Pure passive row on s_due must NOT be promoted.
    id_pas = subtree_event_message_id(store.store_id, "rcov-due", "src-p", event_type="spawned")
    await inputs.accept(
        s_due, "passive", message_id=id_pas, actor=ACTOR, kind="system_notice", wake=False, public=False,
        meta={"sub_evt": {"event_type": "spawned", "source_session_id": "src-p", "source_send_index": None, "tool_call_id": None, "planned_delay_s": 0, "host_managed_wake": False, "sub_ids": ["sub_1"]}},
    )
    # Future session -> timer armed, wake remains 0.
    id_fut = subtree_event_message_id(store.store_id, "rcov-fut", "src-f", event_type="completed", send_index=1)
    await inputs.accept(
        s_fut, "fut 1", message_id=id_fut, actor=ACTOR, kind="system_notice", wake=False, public=False,
        meta={"sub_evt": {"event_type": "completed", "source_session_id": "src-f", "source_send_index": 1, "tool_call_id": None, "planned_delay_s": 30, "host_managed_wake": False, "sub_ids": ["sub_1"]}, "coalesce_due_ms": now_val + 30_000},
    )
    # host_managed_wake=True due row -> MUST be skipped by SDK worker.
    id_host = subtree_event_message_id(store.store_id, "rcov-host", "src-h", event_type="completed", send_index=1)
    await inputs.accept(
        s_host, "host 1", message_id=id_host, actor=ACTOR, kind="system_notice", wake=False, public=False,
        meta={"sub_evt": {"event_type": "completed", "source_session_id": "src-h", "source_send_index": 1, "tool_call_id": None, "planned_delay_s": 10, "host_managed_wake": True, "sub_ids": ["sub_1"]}, "coalesce_due_ms": now_val - 2000},
    )
    # Corrupt row -> quarantined to status='void', terminal_status='failed', error_code='corrupt_sub_evt'.
    id_bad = "sub_evt:" + "d" * 48
    await inputs.accept(
        s_bad, "bad 1", message_id=id_bad, actor=ACTOR, kind="system_notice", wake=False, public=False,
    )
    await store._db.execute(
        f"UPDATE {store.t.follow_up_queue} SET meta_json='{{broken' WHERE session_id=? AND item_id=?",
        ("rcov-bad", id_bad),
    )

    await rt.worker._recover_coalesced_sub_evts()

    due_rows = {
        r["item_id"]: int(r["wake"])
        for r in await store._db.fetchall(
            f"SELECT item_id,wake FROM {store.t.follow_up_queue} WHERE session_id='rcov-due'",
        )
    }
    assert due_rows[id_due1] == 1 and due_rows[id_due2] == 1 and due_rows[id_pas] == 0

    fut_row = await store._db.fetchone(
        f"SELECT wake FROM {store.t.follow_up_queue} WHERE session_id='rcov-fut' AND item_id=?", (id_fut,),
    )
    assert int(fut_row["wake"]) == 0
    assert "rcov-fut" in rt.worker._event_coalesce_tasks

    host_row = await store._db.fetchone(
        f"SELECT wake FROM {store.t.follow_up_queue} WHERE session_id='rcov-host' AND item_id=?", (id_host,),
    )
    assert int(host_row["wake"]) == 0

    bad_row = await store._db.fetchone(
        f"SELECT status,terminal_status,error_code FROM {store.t.follow_up_queue} WHERE session_id='rcov-bad' AND item_id=?",
        (id_bad,),
    )
    assert (bad_row["status"], bad_row["terminal_status"], bad_row["error_code"]) == ("void", "failed", "corrupt_sub_evt")

    for t in list(rt.worker._event_coalesce_tasks.values()):
        t.cancel()
    if rt.worker._event_coalesce_tasks:
        await asyncio.gather(*rt.worker._event_coalesce_tasks.values(), return_exceptions=True)
    rt.worker._event_coalesce_tasks.clear()
    await rt.worker.shutdown(timeout_s=3, cancel_running=True)
    await rt.client.aclose()
    await rt.transport.aclose()


@pytest.mark.asyncio
async def test_failed_event_zero_second_fast_lane_under_coalesced_rule(registry_store):
    """A 'failed' event emits with wake=1 and planned_delay_s=0 even when the rule has coalesce_seconds=60."""
    store, _ = registry_store
    factory = RegistryRuntimeFactory()
    rt = Runtime(
        store=store, factory=factory, node_id="fl-n", boot_id="fl-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
    )
    inputs = rt.worker.inputs
    sub = parse_subscribe_input(
        {"depth": {"min": 1}, "events": ["completed", "failed"], "coalesce_seconds": 60},
        caller_sid="fl-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l0 = await inputs.create_session(
        replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0}),
        actor=ACTOR, options={"session_id": "fl-l0"},
    )
    from power_loop.runtime.event_subscriptions import emit_subtree_event

    delivered = await emit_subtree_event(
        rt.worker,
        store_id=store.store_id,
        tenant_id=ACTOR.tenant_id,
        principal_id=ACTOR.principal_id,
        source_sid="fl-l2",
        source_parent_sid="fl-l1",
        source_depth=2,
        source_name="spec-fail",
        subscriptions=[sub.to_dict()],
        event_type="failed",
        send_index=1,
        error_code="boom",
        error="kaboom",
    )
    assert delivered == 1
    row = await store._db.fetchone(
        f"SELECT wake,meta_json,content_json FROM {store.t.follow_up_queue} WHERE session_id=?",
        (l0.session_id,),
    )
    assert int(row["wake"]) == 1
    meta = json.loads(row["meta_json"])
    assert meta["sub_evt"]["planned_delay_s"] == 0
    assert "coalesce_due_ms" not in meta
    assert "kaboom" in json.loads(row["content_json"])
    await rt.worker.shutdown(timeout_s=3, cancel_running=True)
    await rt.client.aclose()
    await rt.transport.aclose()


def test_gate1_fixes_l2_mapping_depth_and_empty_live_config():
    """Gate-1 P1-1 & P1/P2-3 regressions:
    - spawn_agent resolves caller_depth from MappingProxyType config (L2 -> min_depth=4);
    - _build_event_snapshot does NOT fall back to stale descriptor when live config is {}."""
    from power_loop.agent.runtime_store import RuntimeInputStore
    from power_loop.runtime.execution_roles import agent_depth_from_facts

    l2_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 2, "max_agent_depth": 5})
    from collections.abc import Mapping
    assert isinstance(l2_desc.config, Mapping) and not isinstance(l2_desc.config, dict)
    assert agent_depth_from_facts("l1-parent", l2_desc.config) == 2
    rec = parse_subscribe_input(
        "L2+", caller_sid="l2-caller", caller_is_root=False,
        caller_depth=agent_depth_from_facts("l1-parent", l2_desc.config),
        target_depth=3, action="create",
    )[0]
    assert rec is not None and (rec.origin_depth, rec.min_depth, rec.max_depth) == (2, 4, None)

    stale_sub = rec.to_dict()
    stale_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "event_subscriptions": [stale_sub]})
    subs, meta = RuntimeInputStore._build_event_snapshot(
        store_id="s", tenant_id="t", principal_id="p", session_id="x",
        parent_session_id="p1", root_session_id="r1", depth=4, session_kind="agent",
        live_descriptor_json=json.dumps({"config": {}, "host_context": {}}),
        fallback_descriptor=stale_desc,
        start_input_message_id="m1", send_index=1, rounds=1,
        status="completed", final_text="ok", error_code=None, error=None, cancel_reason=None,
    )
    assert subs == () and meta is None
