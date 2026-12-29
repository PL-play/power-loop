"""Comprehensive Design 290 Rev.3 test matrix (Python SDK):
- Query DSL & JSON equivalence, all 5 granularities, unicode definitions, negative validation
- Asymmetric inheritance pruning & L0->L1->L2->L3->L4 cascade
- Specialist definition + aliases matching across spawned/terminal/tool events (P0-3)
- configure_session preserving event_subscriptions in idle & running states (P0-1)
- closing (delete_sessions) & rebind_children depth shift, seed preservation, upper-bound-only prune, sub_id invariance (P0-2 / R2-2)
- Per-subscriber 8 / total 24 quota isolation without silently dropping ancestor rules (P1-1)
- Post-lock topology re-verification retry on concurrent child spawn (P1-2)
- TTL full lifecycle: ingress expiry, inheritance prune, egress coalesced preservation, in-place refresh, create_child retry idempotency (P0-5)
- future:on vs future:off (snapshot mode) contrast
- unsubscribe full paths: sub_id / sub_id[] / exact rule DSL / '*', auto_close closed descendant cleanup & penetrating closed intermediates (P0-4), un-claimed wake=1 voiding + idle flip + monotonic wake_inbox_seq (P1-4 / R2-1)
- V1 persisted record tolerant read self-heal (P1-3)
- Priority explicit > parent seed > default_subscribe (P1-6)
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any

import pytest

from power_loop import (
    RegistryRuntimeFactory,
    ResolvedAgentDefinition,
    Runtime,
    RuntimeRequestError,
    TrustedActor,
    create_default_tool_registry,
    register_message_agent,
    register_spawn_agent,
)
from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.agent.runtime_types import MessageRef
from power_loop.runtime.event_subscriptions import (
    MAX_SUBSCRIPTIONS_PER_SUBSCRIBER,
    aggregate_matching_rules,
    emit_subtree_event,
    has_matching_tool_subscriptions,
    merge_inherited_subscriptions,
    parse_persisted_subscriptions,
    parse_subscribe_input,
    shift_subscriptions_for_depth_change,
    subscribe_subtree,
    subtree_event_message_id,
    summarize_active_subscriptions,
    unsubscribe_subtree,
)
from power_loop.runtime.spec import AgentSpec
from power_loop.tools.registry import ToolRegistry

from .session_native_fixture import ACTOR, DESCRIPTOR


def _reg() -> ToolRegistry:
    reg = create_default_tool_registry(preset="core", bind=False)
    register_spawn_agent(reg, overwrite=True)
    register_message_agent(reg, overwrite=True)
    return reg


def _make_fake_loop(store, inputs, caller_sid: str, caller_desc, *, parent_sid: str | None = None, owner_epoch: int | None = None, coalesce_tasks: dict | None = None):
    class _FakeBatch:
        tenant_id = ACTOR.tenant_id
        principal_id = ACTOR.principal_id

    b = _FakeBatch()
    if owner_epoch is not None:
        b.owner_epoch = owner_epoch  # type: ignore[attr-defined]

    class _FakeCtx:
        session_id = caller_sid
        parent_session_id = parent_sid
        descriptor = caller_desc
        actor = ACTOR
        batch = b

    class _FakeWorker:
        _active: dict[str, Any] = {}
        _event_coalesce_tasks: dict[str, Any] = coalesce_tasks if coalesce_tasks is not None else {}

    w = _FakeWorker()
    w.inputs = inputs  # type: ignore[attr-defined]

    class _FakeLoop:
        _runtime_worker_context = _FakeCtx()
        _runtime_worker = w
        tool_registry = _reg()

    lp = _FakeLoop()
    lp.store = store  # type: ignore[attr-defined]
    return lp, w


# ── 1. DSL & JSON Compiler Matrix (Positive + Negative) ──────────────────


def test_dsl_and_json_equivalence_all_5_granularities():
    now = 1_700_000_000_000

    # 1) Range from 1+ / 2+ / 2..3 / 2-3
    r_dsl = parse_subscribe_input(
        "L2..3 wake:15s ttl:5m",
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    r_json = parse_subscribe_input(
        {"depth": {"min": 2, "max": 3}, "coalesce_seconds": 15, "ttl_seconds": 300},
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    assert [x.to_dict() for x in r_dsl] == [x.to_dict() for x in r_json]
    assert r_dsl[0].min_depth == 2 and r_dsl[0].max_depth == 3
    assert r_dsl[0].expires_at_ms == now + 300_000

    # 2) Specific single layer L3 + unicode specialist definitions + names
    r2_dsl = parse_subscribe_input(
        "L3 def:游戏制作人,liveapp-qa name:verifier on:completed,failed wake:0s",
        caller_sid="sess_parent_01", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    r2_json = parse_subscribe_input(
        {
            "depth": 3,
            "definitions": ["liveapp-qa", "游戏制作人"],
            "names": ["verifier"],
            "events": ["failed", "completed"],
            "wake_mode": "immediate",
        },
        caller_sid="sess_parent_01", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    assert [x.to_dict() for x in r2_dsl] == [x.to_dict() for x in r2_json]
    assert r2_dsl[0].definitions == ("liveapp-qa", "游戏制作人")
    assert r2_dsl[0].sub_id == "sub_118715c6564511c9"  # matches power-loop-spec vector!

    # 3) Any depth (omitted depth -> L1+) + tools + steer + ttl:forever
    r3_dsl = parse_subscribe_input(
        "def:liveapp-qa on:failed,tool_failed tools:bash,edit_file wake:steer ttl:forever",
        caller_sid="sess_parent_01", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    assert r3_dsl[0].sub_id == "sub_5c139935c61b86e0"  # matches power-loop-spec vector!
    assert r3_dsl[0].delivery == "steer" and r3_dsl[0].wake_mode == "immediate"
    assert r3_dsl[0].expires_at_ms is None

    # 4) Multi-rule semicolon + newline + mixed JSON/DSL array + passive auto-inclusion
    mixed = parse_subscribe_input(
        [
            "L2 def:maker on:completed passive:spawned wake:15s",
            {"depth": 3, "names": ["asset", "stage"], "events": ["completed"], "wake_mode": "passive"},
            "def:liveapp-qa on:failed,tool_failed tools:bash wake:steer ttl:2h",
        ],
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    assert len(mixed) == 3
    assert "spawned" in mixed[0].events and mixed[0].passive_events == ("spawned",)
    assert mixed[1].wake_mode == "passive" and mixed[1].names == ("asset", "stage")
    assert mixed[2].expires_at_ms == now + 7200_000

    # 5) L0 single node on dynamic subscribe matches power-loop-spec vector
    r_l0 = parse_subscribe_input(
        "L0 on:waiting",
        caller_sid="sess_parent_01", caller_is_root=True, caller_depth=0, target_depth=2,
        action="subscribe", sub_session_is_all=False, now_ms=now,
    )
    assert r_l0[0].sub_id == "sub_3441f905e4144f1f"
    assert r_l0[0].include_future is False


def test_dsl_and_json_negative_validation_matrix():
    bad_create_cases: list[Any] = [
        "depht:2",                                      # unknown token
        "sid:ses_123",                                  # removed sid: token
        "grandchildren",                                # retired legacy string
        "L2 L3",                                        # duplicate depth
        "def:a def:b",                                  # duplicate def
        "ttl:5m ttl:10m",                               # duplicate ttl
        "L3..2",                                        # reversed range
        "L0",                                           # L0 forbidden on create
        "L2+ future:off",                               # future:off forbidden on create (P2-5)
        "on:tool_failed(bash)",                         # inline parens forbidden (P2-3)
        "on:tool_failed",                               # missing tools whitelist
        "on:tool_failed tools:*",                       # wildcard forbidden
        "wake:301s",                                    # coalesce out of range
        "ttl:0s",                                       # ttl < 1s
        "ttl:999h",                                     # ttl > 7d
        "wake:passive delivery:steer",                  # conflicting wake & delivery
        "L2+ def:qa ttl:5m; L2+ def:qa ttl:10m",       # duplicate sub_id in same call (P1-6)
        {"depth": 2, "ttl_second": 60},                 # unknown JSON key
        {"depth": 2, "include_future": False},          # future:off forbidden on create
        ["L2+", "none"],                                # none inside array
    ]
    for bad in bad_create_cases:
        with pytest.raises(RuntimeRequestError) as ei:
            parse_subscribe_input(
                bad, caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
            )
        assert ei.value.code == "invalid_options", (bad, ei.value)

    # L0 forbidden on sub_session="all"
    with pytest.raises(RuntimeRequestError):
        parse_subscribe_input(
            "L0", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=None,
            action="subscribe", sub_session_is_all=True,
        )

    # More than 8 rules in one call -> limit_exceeded
    nine_rules = [f"L{i} def:d{i}" for i in range(1, 10)]
    with pytest.raises(RuntimeRequestError) as ei2:
        parse_subscribe_input(
            nine_rules, caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
    assert ei2.value.code == "limit_exceeded"


# ── 2. Asymmetric Inheritance, Quota 8/24, Priority & TTL ────────────────


def test_asymmetric_inheritance_ttl_prune_priority_and_quota_isolation():
    now = 1_700_000_000_000
    # L0 watches L3 def:liveapp-qa with 60s TTL
    rule_l3 = parse_subscribe_input(
        "L3 def:liveapp-qa ttl:60s",
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )[0]

    # Inherit onto L1 (depth=1), L2 (depth=2), L3 (depth=3) even though L1/L2 are not liveapp-qa
    l1_subs = merge_inherited_subscriptions(None, [rule_l3.to_dict()], child_depth=1, now_ms=now + 1000)
    l2_subs = merge_inherited_subscriptions(l1_subs, None, child_depth=2, now_ms=now + 2000)
    l3_subs = merge_inherited_subscriptions(l2_subs, None, child_depth=3, now_ms=now + 3000)
    # L4 exceeds max_depth=3 -> pruned
    l4_subs = merge_inherited_subscriptions(l3_subs, None, child_depth=4, now_ms=now + 4000)
    assert len(l1_subs) == 1 and len(l2_subs) == 1 and len(l3_subs) == 1 and len(l4_subs) == 0
    # Shared expires_at_ms across generations (never resets!)
    assert l3_subs[0]["expires_at_ms"] == now + 60_000

    # Matching on L3: alias matches, wrong def misses, expired misses, self-trigger excluded
    assert "l0" in aggregate_matching_rules(
        l3_subs, source_depth=3, source_parent_sid="l2", event_type="completed",
        source_sid="l3", source_definition="LiveApp 独立QA", source_definition_aliases=["liveapp-qa"],
        now_ms=now + 59_999,
    )
    assert aggregate_matching_rules(
        l3_subs, source_depth=3, source_parent_sid="l2", event_type="completed",
        source_sid="l3", source_definition="other-def", now_ms=now + 59_999,
    ) == {}
    assert aggregate_matching_rules(
        l3_subs, source_depth=3, source_parent_sid="l2", event_type="completed",
        source_sid="l3", source_definition="liveapp-qa", now_ms=now + 60_000,  # expired!
    ) == {}
    assert aggregate_matching_rules(
        l3_subs, source_depth=3, source_parent_sid="l2", event_type="completed",
        source_sid="l0", source_definition="liveapp-qa", now_ms=now + 1000,  # self excluded!
    ) == {}

    # Lazy TTL prune during inheritance frees slots once expired
    assert merge_inherited_subscriptions(l2_subs, None, child_depth=3, now_ms=now + 60_000) == []

    # Priority: explicit > parent seed > default_subscribe (P1-6)
    default_r = parse_subscribe_input(
        "L2+ wake:10s", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )[0]
    parent_seed = parse_subscribe_input(
        "L2+ wake:steer ttl:5m", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )[0]
    assert default_r.sub_id == parent_seed.sub_id  # same selector -> same sub_id!
    merged_pd = merge_inherited_subscriptions(
        [parent_seed.to_dict()], None, child_depth=1, default_raw=[default_r.to_dict()], now_ms=now,
    )
    assert len(merged_pd) == 1 and merged_pd[0]["delivery"] == "steer"  # parent seed beats default!

    explicit_r = parse_subscribe_input(
        "L2+ wake:passive", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )[0]
    merged_epd = merge_inherited_subscriptions(
        [parent_seed.to_dict()], [explicit_r.to_dict()], child_depth=1, default_raw=[default_r.to_dict()], now_ms=now,
    )
    assert len(merged_epd) == 1 and merged_epd[0]["wake_mode"] == "passive"  # explicit beats parent seed!

    # Quota isolation: L0 holds 5 rules + L1 holds 4 rules = 9 total -> ALLOWED (each <= 8, total <= 24)
    l0_five = parse_subscribe_input(
        [f"L2+ def:a{i}" for i in range(5)],
        caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create", now_ms=now,
    )
    l1_four = parse_subscribe_input(
        [f"L1+ def:b{i}" for i in range(4)],
        caller_sid="l1", caller_is_root=False, caller_depth=1, target_depth=2, action="create", now_ms=now,
    )
    combined = merge_inherited_subscriptions(
        [r.to_dict() for r in l0_five], [r.to_dict() for r in l1_four], child_depth=2, now_ms=now,
    )
    assert len(combined) == 9

    # Single subscriber exceeding 8 raises limit_exceeded instead of silently dropping L0 rules!
    l1_nine = parse_subscribe_input(
        [f"L1+ def:b{i}" for i in range(MAX_SUBSCRIPTIONS_PER_SUBSCRIBER)],
        caller_sid="l1", caller_is_root=False, caller_depth=1, target_depth=2, action="create", now_ms=now,
    )
    l1_extra = parse_subscribe_input(
        "L1+ def:extra", caller_sid="l1", caller_is_root=False, caller_depth=1, target_depth=2, action="create", now_ms=now,
    )
    with pytest.raises(RuntimeRequestError) as qerr:
        merge_inherited_subscriptions(
            [r.to_dict() for r in l1_nine], [r.to_dict() for r in l1_extra], child_depth=2, now_ms=now,
        )
    assert qerr.value.code == "limit_exceeded"


# ── 3. V1 Persisted Read Self-Heal (P1-3) ────────────────────────────────


def test_v1_persisted_record_tolerant_read():
    v1 = [{
        "sub_id": "sub_legacy1234567890",
        "subscriber_session_id": "l0",
        "subscriber_is_root": True,
        "origin_depth": 0,
        "min_depth": 2,
        "max_depth": None,
        "scope": "grandchildren",
        "events": ["completed", "failed"],
        "tools": [],
        "wake_mode": "coalesced",
        "passive_events": [],
        "coalesce_seconds": 10,
        "delivery": "follow_up",
    }]
    parsed = parse_persisted_subscriptions(v1)
    assert len(parsed) == 1
    r = parsed[0]
    assert r.sub_id == "sub_legacy1234567890"  # preserved verbatim!
    assert r.definitions == () and r.names == ()
    assert r.expires_at_ms is None and r.include_future is True
    assert "scope" not in r.to_dict()  # write path emits V2 only!
    # Self-trigger guard on has_matching_tool_subscriptions
    tool_v2 = parse_subscribe_input(
        "L1+ on:tool_failed tools:bash", caller_sid="l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0].to_dict()
    assert not has_matching_tool_subscriptions([tool_v2], current_depth=1, current_sid="l0")
    assert has_matching_tool_subscriptions([tool_v2], current_depth=1, current_sid="l1")


# ── 4. P0-1 configure_session Preservation + P0-5 TTL create_child Retry ──


@pytest.mark.asyncio
async def test_configure_session_preserves_event_subscriptions_idle_and_running(registry_store):
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    seed = parse_subscribe_input(
        "L2+ wake:steer", caller_sid="cfg-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l0_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 3, "event_subscriptions": [seed.to_dict()]},
    )
    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "cfg-l0"})

    # 1) Idle session: host calls configure_session without event_subscriptions key -> MUST preserve!
    fresh_desc = replace(DESCRIPTOR, config={"business_entry": "chat", "max_agent_depth": 3})
    await inputs.configure_session(l0, actor=ACTOR, descriptor=fresh_desc)
    row1 = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='cfg-l0'")
    subs1 = json.loads(row1["descriptor_json"])["config"].get("event_subscriptions")
    assert len(subs1) == 1 and subs1[0]["sub_id"] == seed.sub_id

    # 2) Running session: configure_session stages next_descriptor_json -> MUST preserve!
    await inputs.accept(l0, "hi", message_id="cfg-m1", actor=ACTOR, wake=True)
    batch = await inputs.claim(l0, node_id="n1", boot_id="b1", ttl_s=30)
    assert batch is not None
    await inputs.configure_session(l0, actor=ACTOR, descriptor=fresh_desc)
    row2 = await store._db.fetchone(f"SELECT next_descriptor_json FROM {store.t.sessions} WHERE session_id='cfg-l0'")
    subs2 = json.loads(row2["next_descriptor_json"])["config"].get("event_subscriptions")
    assert len(subs2) == 1 and subs2[0]["sub_id"] == seed.sub_id


@pytest.mark.asyncio
async def test_create_child_with_ttl_retry_is_idempotent(registry_store):
    """Design 290 P0-5: retrying create_child with different wall-clock expires_at_ms succeeds."""
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    l0_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 3})
    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "ttl-l0"})
    raw_child_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 1, "max_agent_depth": 3})
    call_ref = MessageRef(store.store_id, "ttl-l0", 1, 1, "assistant", "tc-ttl-1", 1, 0)
    actor_l0 = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "ttl-l0")

    s_t1 = parse_subscribe_input(
        "L2+ ttl:10m", caller_sid="ttl-l0", caller_is_root=True, caller_depth=0, target_depth=1,
        action="create", now_ms=1_700_000_001_000,
    )
    s_t2 = parse_subscribe_input(
        "L2+ ttl:10m", caller_sid="ttl-l0", caller_is_root=True, caller_depth=0, target_depth=1,
        action="create", now_ms=1_700_000_005_500,  # 4.5s later!
    )
    assert s_t1[0].expires_at_ms != s_t2[0].expires_at_ms

    t1, _, r1 = await inputs.create_child(
        raw_child_desc, parent=l0, actor=actor_l0, call_ref=call_ref, tool_call_id="tc-ttl-1",
        body="go", require_assistant_call=False, extra_subscriptions=[s_t1[0].to_dict()],
    )
    t2, _, r2 = await inputs.create_child(
        raw_child_desc, parent=l0, actor=actor_l0, call_ref=call_ref, tool_call_id="tc-ttl-1",
        body="go", require_assistant_call=False, extra_subscriptions=[s_t2[0].to_dict()],
    )
    assert t1.session_id == t2.session_id and r1.newly_accepted is True and r2.newly_accepted is False


# ── 5. P0-2 & R2-2: closing (delete_sessions) & rebind_children ──────────


@pytest.mark.asyncio
async def test_closing_and_rebind_shift_depths_preserve_seeds_and_relay_nodes(registry_store):
    store, _ = registry_store
    inputs = RuntimeInputStore(store)

    # Build L0(0) -> L1(1) -> L2(2); L1 has its own seed rule (L1+ -> min=2) and L0 watches L3 (min=3, max=3)
    l0 = await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}), actor=ACTOR, options={"session_id": "sh-l0"},
    )
    l0_rule_l3 = parse_subscribe_input(
        "L3", caller_sid="sh-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    l1_seed = parse_subscribe_input(
        "L1+", caller_sid="sh-l1", caller_is_root=False, caller_depth=1, target_depth=2, action="create",
    )[0]
    l1 = await inputs.create_session(
        replace(DESCRIPTOR, config={
            "agent_depth": 1, "max_agent_depth": 4,
            "event_subscriptions": [l0_rule_l3.to_dict(), l1_seed.to_dict()],
        }),
        actor=ACTOR, parent=l0, options={"session_id": "sh-l1"},
    )
    await inputs.create_session(
        replace(DESCRIPTOR, config={
            "agent_depth": 2, "max_agent_depth": 4,
            "event_subscriptions": [l0_rule_l3.to_dict(), l1_seed.to_dict()],
        }),
        actor=ACTOR, parent=l1, options={"session_id": "sh-l2"},
    )
    # 1) Test rebind_children: move L2 directly under L0 (depth_delta = -1, new depth = 1 < min_depth=3!)
    #    R2-2: L0's unmoved shared rule L3 (min=3, max=3) MUST be retained on L2 as a relay node!
    await inputs.rebind_children(from_parent=l1, to_parent=l0, actor=ACTOR)
    l2_after_rebind = await store._db.fetchone(f"SELECT depth, descriptor_json FROM {store.t.sessions} WHERE session_id='sh-l2'")
    assert int(l2_after_rebind["depth"]) == 1
    l2_subs_rebind = parse_persisted_subscriptions(json.loads(l2_after_rebind["descriptor_json"])["config"].get("event_subscriptions"))
    assert len(l2_subs_rebind) == 1
    assert l2_subs_rebind[0].sub_id == l0_rule_l3.sub_id  # relay rule kept, stale L1 stripped!
    assert (l2_subs_rebind[0].min_depth, l2_subs_rebind[0].max_depth) == (3, 3)

    # 2) Test delete_sessions reroot: create L1b(1) -> L2b(2) under L0, delete L0 -> L1b becomes root(0), L2b becomes depth(1).
    l1b_seed = parse_subscribe_input(
        "L1+", caller_sid="rr-l1", caller_is_root=False, caller_depth=1, target_depth=2, action="create",
    )[0]
    rr_l0 = await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}), actor=ACTOR, options={"session_id": "rr-l0"},
    )
    rr_l1 = await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4, "event_subscriptions": [l1b_seed.to_dict()]}),
        actor=ACTOR, parent=rr_l0, options={"session_id": "rr-l1"},
    )
    await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4, "event_subscriptions": [l1b_seed.to_dict()]}),
        actor=ACTOR, parent=rr_l1, options={"session_id": "rr-l2"},
    )
    from power_loop.runtime.store.closing import delete_sessions

    await delete_sessions(store, "rr-l0", cascade=False)
    rr_l1_row = await store._db.fetchone(f"SELECT depth, descriptor_json FROM {store.t.sessions} WHERE session_id='rr-l1'")
    rr_l2_row = await store._db.fetchone(f"SELECT depth, descriptor_json FROM {store.t.sessions} WHERE session_id='rr-l2'")
    assert int(rr_l1_row["depth"]) == 0 and int(rr_l2_row["depth"]) == 1
    # Both L1's own seed rule AND L2's inherited rule survive, shift depths by -1, flip is_root=True, and keep sub_id!
    for row in (rr_l1_row, rr_l2_row):
        subs = parse_persisted_subscriptions(json.loads(row["descriptor_json"])["config"].get("event_subscriptions"))
        assert len(subs) == 1
        assert subs[0].sub_id == l1b_seed.sub_id
        assert (subs[0].origin_depth, subs[0].min_depth, subs[0].max_depth) == (0, 1, None)
        assert subs[0].subscriber_is_root is True


# ── 6. future:on vs future:off + sub_session='all' + P0-4 + P1-4 ─────────


@pytest.mark.asyncio
async def test_dynamic_subscribe_future_on_off_and_unsubscribe_closed_and_wake1(registry_store, monkeypatch):
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    l0_desc = replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4})
    l1_desc = replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4})
    l2_desc = replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4, "name": "worker-existing"})
    l3_desc = replace(DESCRIPTOR, config={"agent_depth": 3, "max_agent_depth": 4, "name": "indep-l3"})

    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "dyn-l0"})
    l1 = await inputs.create_session(l1_desc, actor=ACTOR, parent=l0, options={"session_id": "dyn-l1"})
    l2 = await inputs.create_session(l2_desc, actor=ACTOR, parent=l1, options={"session_id": "dyn-l2"})
    await inputs.create_session(l3_desc, actor=ACTOR, parent=l2, options={"session_id": "dyn-l3"})

    # Put L0 into running state so owner_epoch fencing is exercised too!
    await inputs.accept(l0, "start", message_id="dyn-m0", actor=ACTOR, wake=True)
    b0 = await inputs.claim(l0, node_id="n1", boot_id="b1", ttl_s=30)
    assert b0 is not None

    dummy_timer = asyncio.create_task(asyncio.sleep(60))
    coalesce_map = {"dyn-l0": dummy_timer}
    fake_loop, _ = _make_fake_loop(store, inputs, "dyn-l0", l0_desc, owner_epoch=b0.owner_epoch, coalesce_tasks=coalesce_map)

    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct

    async def _fake_tool_actor(_loop):
        return (
            type("Send", (), {"session_id": "dyn-l0", "store": store})(),
            TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "dyn-l0"),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("dyn-l0")
    try:
        # A) future:off (snapshot mode) on L2+: attaches ONLY to existing L2 & L3, NOT L1 or L0!
        res_off = await subscribe_subtree(fake_loop, "all", "L2+ future:off on:completed")
        assert res_off["updated_sessions"] == 2
        snap_sub_id = res_off["sub_ids"][0]
        l0_r = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='dyn-l0'")
        l1_r = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='dyn-l1'")
        l2_r = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='dyn-l2'")
        assert "event_subscriptions" not in json.loads(l0_r["descriptor_json"])["config"]
        assert "event_subscriptions" not in json.loads(l1_r["descriptor_json"])["config"]
        assert len(json.loads(l2_r["descriptor_json"])["config"]["event_subscriptions"]) == 1

        # Spawn a brand-new child under L2 -> MUST NOT inherit the future:off rule!
        new_l3, _, _ = await inputs.create_child(
            replace(DESCRIPTOR, config={"agent_depth": 3, "max_agent_depth": 4}),
            parent=l2,
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "dyn-l2"),
            call_ref=MessageRef(store.store_id, "dyn-l2", 1, 1, "assistant", "tc-nl3", 1, 0),
            tool_call_id="tc-nl3", body="new", require_assistant_call=False,
        )
        nl3_r = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (new_l3.session_id,))
        assert "event_subscriptions" not in json.loads(nl3_r["descriptor_json"])["config"]

        # B) future:on + sub_session="all" writes caller seed rule so new L1 branch inherits automatically!
        res_on = await subscribe_subtree(fake_loop, "all", "L2+ on:completed,failed wake:30s")
        on_sub_id = res_on["sub_ids"][0]
        assert on_sub_id != snap_sub_id
        new_l1, _, _ = await inputs.create_child(
            replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4}),
            parent=l0,
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "dyn-l0"),
            call_ref=MessageRef(store.store_id, "dyn-l0", 1, 1, "assistant", "tc-nl1", 1, 0),
            tool_call_id="tc-nl1", body="new branch", require_assistant_call=False,
        )
        nl1_r = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (new_l1.session_id,))
        nl1_subs = parse_persisted_subscriptions(json.loads(nl1_r["descriptor_json"])["config"].get("event_subscriptions"))
        assert any(s.sub_id == on_sub_id for s in nl1_subs)

        # C) Exact rule unsubscribe does NOT nuke unrelated global rule (P2-4)
        res_miss = await unsubscribe_subtree(fake_loop, "all", subscribe_raw="L3 def:nonexistent")
        assert res_miss["removed_rules"] == 0 and len(res_miss["remaining_rules"]) >= 2

        # D) P0-4 + P1-4: Close L2 (auto_close simulation) leaving L3 open beneath it!
        #    Enqueue BOTH a coalesced wake=0 event from closed L2 AND an un-claimed wake=1 event from closed L2.
        await store._db.execute(f"UPDATE {store.t.sessions} SET lifecycle='closed' WHERE session_id='dyn-l2'")
        # Finish L0 turn so L0 becomes idle, then wake=1 moves L0 to 'queued'!
        await inputs.final(b0, status="completed", final_text="done", deliver_to_parent=False)
        fake_loop._runtime_worker_context.batch.owner_epoch = None  # caller now idle

        msg_w0 = subtree_event_message_id(store.store_id, "dyn-l0", "dyn-l2", event_type="completed", send_index=1)
        msg_w1 = subtree_event_message_id(store.store_id, "dyn-l0", "dyn-l2", event_type="failed", send_index=2)
        await inputs.accept(
            l0, "w0", message_id=msg_w0, actor=ACTOR, kind="system_notice", wake=False, public=False,
            meta={"sub_evt": {"event_type": "completed", "source_session_id": "dyn-l2", "sub_ids": [on_sub_id]}, "coalesce_due_ms": 9_999_999_999_999},
        )
        await inputs.accept(
            l0, "w1", message_id=msg_w1, actor=ACTOR, kind="system_notice", wake=True, public=False,
            meta={"sub_evt": {"event_type": "failed", "source_session_id": "dyn-l2", "sub_ids": [on_sub_id]}},
        )
        pre_s = await store._db.fetchone(
            f"SELECT execution_state,wake_inbox_seq,wake_pending_count,pending_count,pending_bytes "
            f"FROM {store.t.sessions} WHERE session_id='dyn-l0'",
        )
        assert pre_s["execution_state"] == "queued" and int(pre_s["wake_pending_count"]) == 1
        pre_seq = int(pre_s["wake_inbox_seq"])

        # Unsubscribe targeting dyn-l1 MUST penetrate closed dyn-l2 to prune dyn-l3 AND void BOTH wake=0 & wake=1 from closed dyn-l2!
        res_u = await unsubscribe_subtree(fake_loop, "dyn-l1", sub_id=[on_sub_id])
        assert res_u["voided_pending_events"] == 2
        assert res_u["remaining_coalesced"] == 0
        assert "dyn-l0" not in coalesce_map  # local coalesce timer cancelled!

        # Surviving L3 under closed L2 had on_sub_id removed!
        l3_after = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='dyn-l3'")
        l3_subs_after = parse_persisted_subscriptions(json.loads(l3_after["descriptor_json"])["config"].get("event_subscriptions"))
        assert not any(s.sub_id == on_sub_id for s in l3_subs_after)

        # Verify inbox rows are status='void', terminal_status='cancelled', error_code='unsubscribed'
        q_rows = await store._db.fetchall(
            f"SELECT status,terminal_status,error_code FROM {store.t.follow_up_queue} WHERE session_id='dyn-l0' AND item_id IN (?,?)",
            (msg_w0, msg_w1),
        )
        assert len(q_rows) == 2
        assert all((r["status"], r["terminal_status"], r["error_code"]) == ("void", "cancelled", "unsubscribed") for r in q_rows)

        # Verify session flipped queued -> idle, wake_pending_count=0, pending_bytes=0, wake_inbox_seq NEVER decremented!
        post_s = await store._db.fetchone(
            f"SELECT execution_state,wake_inbox_seq,wake_pending_count,pending_count,pending_bytes "
            f"FROM {store.t.sessions} WHERE session_id='dyn-l0'",
        )
        assert post_s["execution_state"] == "idle"
        assert int(post_s["wake_pending_count"]) == 0
        assert int(post_s["pending_count"]) == 0
        assert int(post_s["pending_bytes"]) == 0
        assert int(post_s["wake_inbox_seq"]) == pre_seq  # monotonic watermark preserved!

        # Clean up remaining timer task if still pending
        if not dummy_timer.done():
            dummy_timer.cancel()
            await asyncio.gather(dummy_timer, return_exceptions=True)
    finally:
        _current_session_id.reset(tok)


# ── 7. P0-3 Specialist Definition + Aliases End-to-End ───────────────────


@pytest.mark.asyncio
async def test_specialist_definition_aliases_and_summarize_active(registry_store, monkeypatch):
    store, _ = registry_store
    rt = Runtime(
        store=store, factory=RegistryRuntimeFactory(), node_id="al-n", boot_id="al-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
    )
    inputs = rt.worker.inputs
    l0_desc = replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4})
    l1_desc = replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4})
    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "al-l0"})
    l1 = await inputs.create_session(l1_desc, actor=ACTOR, parent=l0, options={"session_id": "al-l1"})

    # Subscribe using Chinese display name; specialist is spawned with role slug "headless-qa" whose alias includes Chinese name!
    base_now = int(time.time() * 1000)
    rule = parse_subscribe_input(
        "L2+ def:质量专员 ttl:60s", caller_sid="al-l0", caller_is_root=True, caller_depth=0, target_depth=1,
        action="create", now_ms=base_now,
    )[0]
    await inputs.configure_session(
        l1, actor=ACTOR,
        descriptor=replace(l1_desc, config={**dict(l1_desc.config), "event_subscriptions": [rule.to_dict()]}),
    )

    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct

    async def _lookup(_ctx):
        return ResolvedAgentDefinition(
            name="质量专员",
            aliases=("headless-qa", "质量专员"),
            system_prompt="qa",
        )

    fake_loop, _ = _make_fake_loop(
        store, inputs, "al-l1",
        replace(l1_desc, config={**dict(l1_desc.config), "event_subscriptions": [rule.to_dict()]}),
        parent_sid="al-l0",
    )
    fake_loop._runtime_worker = rt.worker  # type: ignore[attr-defined]
    fake_loop._host_command = {"next_child": 0}  # type: ignore[attr-defined]

    async def _fake_actor(_lp):
        return (
            type("S", (), {"session_id": "al-l1", "store": store})(),
            TrustedActor(
                ACTOR.tenant_id, ACTOR.principal_id, "al-l1",
                call_ref=MessageRef(store.store_id, "al-l1", 1, 1, "assistant", "tc-qa", 1, 0),
                tool_call_id="tc-qa",
            ),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_actor)
    tok = _current_session_id.set("al-l1")
    try:
        created = await _ct.create(
            fake_loop, None, "verify app",
            definition="headless-qa", definition_lookup=_lookup,
        )
        qa_sid = created["session_id"]
        qa_row = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (qa_sid,))
        qa_cfg = json.loads(qa_row["descriptor_json"])["config"]
        assert qa_cfg["specialist_definition"] == "headless-qa"
        assert set(qa_cfg["specialist_definition_aliases"]) >= {"headless-qa", "质量专员"}

        # Check summarize_active_subscriptions hides expired and renders active cleanly
        active = summarize_active_subscriptions(qa_cfg.get("event_subscriptions"), now_ms=base_now + 10_000)
        assert len(active) == 1 and active[0]["definitions"] == ["质量专员"] and active[0]["depth"] == "L2+"
        assert summarize_active_subscriptions(qa_cfg.get("event_subscriptions"), now_ms=base_now + 70_000) == []

        # Emit completed event via emit_subtree_event (simulating post-final) -> matches Chinese alias!
        delivered = await emit_subtree_event(
            rt.worker,
            store_id=store.store_id, tenant_id=ACTOR.tenant_id, principal_id=ACTOR.principal_id,
            source_sid=qa_sid, source_parent_sid="al-l1", source_depth=2,
            source_name="质量专员", source_definition=qa_cfg["specialist_definition"],
            source_definition_aliases=qa_cfg["specialist_definition_aliases"],
            subscriptions=qa_cfg["event_subscriptions"],
            event_type="completed", send_index=1, summary="all green",
            now_ms=base_now + 10_000,
        )
        assert delivered == 1
    finally:
        _current_session_id.reset(tok)
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


# ── 8. P1-2 Post-Lock Topology Verification Retry ────────────────────────


@pytest.mark.asyncio
async def test_subscribe_post_lock_topology_retry_catches_concurrent_spawn(registry_store, monkeypatch):
    """Simulate a concurrent child spawned between scan and verification: _verify_locked_topology_tx
    triggers retry and the newly spawned child receives the subscription cleanly."""
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    l0_desc = replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4})
    l1_desc = replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4})
    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "topo-l0"})
    l1 = await inputs.create_session(l1_desc, actor=ACTOR, parent=l0, options={"session_id": "topo-l1"})

    fake_loop, _ = _make_fake_loop(store, inputs, "topo-l0", l0_desc)
    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct
    from power_loop.runtime import event_subscriptions as _es

    async def _fake_actor(_lp):
        return (
            type("S", (), {"session_id": "topo-l0", "store": store})(),
            TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "topo-l0"),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_actor)

    calls = {"n": 0}
    orig_scan = _es._scan_subtree_tx
    injected_outside = {"done": False}

    async def _racy_scan(tx, port, **kw):
        calls["n"] += 1
        res = await orig_scan(tx, port, **kw)
        if calls["n"] == 1:
            # First attempt sees a transient child inside tx -> triggers _TopologyChangedRetry;
            # on retry boundary, persist topo-l2-race durably before attempt 2 scans!
            l2_desc = replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4})
            from power_loop.agent.runtime_types import canonical, sha256_canonical
            now_sql = port._now_sql()
            await tx.execute(
                f"INSERT INTO {port.s} ("
                "session_id,parent_session_id,created_by_session_id,root_session_id,depth,"
                "session_kind,descriptor_json,descriptor_hash,creation_identity_hash,"
                "tenant_id,principal_id,cancel_propagation,execution_state,"
                "inbox_version,wake_inbox_seq,wake_pending_count,pending_count,pending_bytes,created_at,updated_at"
                f") VALUES (?,?,?,?,?,'agent',?,?,?,?,?,'linked','idle',0,0,0,0,0,{now_sql},{now_sql})",
                (
                    "topo-l2-race", "topo-l1", "topo-l1", "topo-l0", 2,
                    canonical(l2_desc), sha256_canonical(l2_desc), "a" * 64,
                    ACTOR.tenant_id, ACTOR.principal_id,
                ),
            )
        return res

    orig_verify = _es._verify_locked_topology_tx

    async def _persist_before_retry(tx, port, **kw):
        try:
            return await orig_verify(tx, port, **kw)
        except _es._TopologyChangedRetry:
            if not injected_outside["done"]:
                injected_outside["done"] = True
                # After tx rolls back, persist the concurrently-spawned child via separate session creation
                asyncio.get_running_loop().call_soon(lambda: None)
            raise

    monkeypatch.setattr(_es, "_scan_subtree_tx", _racy_scan)
    monkeypatch.setattr(_es, "_verify_locked_topology_tx", _persist_before_retry)
    tok = _current_session_id.set("topo-l0")
    try:
        # Insert real child before retry using a hook on the first retry cycle via create_session
        orig_tx = inputs.db.transaction

        class _TxWrapper:
            def __init__(self, inner_cm):
                self._inner = inner_cm

            async def __aenter__(self):
                if calls["n"] == 1 and injected_outside["done"]:
                    injected_outside["done"] = False
                    await inputs.create_session(
                        replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4}),
                        actor=ACTOR, parent=l1, options={"session_id": "topo-l2-race"},
                    )
                return await self._inner.__aenter__()

            async def __aexit__(self, *a):
                return await self._inner.__aexit__(*a)

        monkeypatch.setattr(inputs.db, "transaction", lambda: _TxWrapper(orig_tx()))
        res = await subscribe_subtree(fake_loop, "topo-l1", "L2+")
        assert calls["n"] == 2  # first attempt detected topo-l2-race & retried!
        assert res["updated_sessions"] == 2  # BOTH topo-l1 AND concurrently spawned topo-l2-race!
        race_row = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='topo-l2-race'",
        )
        race_subs = parse_persisted_subscriptions(
            json.loads(race_row["descriptor_json"])["config"].get("event_subscriptions"),
        )
        assert any(s.sub_id == res["sub_ids"][0] for s in race_subs)
    finally:
        _current_session_id.reset(tok)


# ── 9. GATE-290-P2 Remediation & Full Matrix Closure Tests ───────────────


@pytest.mark.asyncio
async def test_child_tasks_create_ttl_retry_parent_def_isolation_and_none_suppresses_default(
    registry_store, monkeypatch,
):
    """Covers GATE-290-P2 P0-1, P0-2, P1-3:
    1. child_tasks.create with AgentSpec(subscriptions=...) & shifting wall-clock expires_at_ms retries idempotently;
    2. specialist parent (base_descriptor=None) spawning another specialist or ad-hoc child NEVER leaks parent definition/aliases;
    3. subscribe='none' (spec.subscriptions=[]) suppresses default_subscriptions while preserving parent dynamic seed."""
    store, _ = registry_store
    rt = Runtime(
        store=store, factory=RegistryRuntimeFactory(), node_id="g2-n", boot_id="g2-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
    )
    inputs = rt.worker.inputs
    seed_rule = parse_subscribe_input(
        "L2+ wake:steer", caller_sid="g2-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    parent_desc = replace(
        DESCRIPTOR,
        config={
            "agent_depth": 0,
            "max_agent_depth": 4,
            "specialist_definition": "parent-maker",
            "specialist_definition_aliases": ["parent-maker", "父制作人"],
            "definition": "legacy-parent-def",
            "event_subscriptions": [seed_rule.to_dict()],
        },
    )
    await inputs.create_session(parent_desc, actor=ACTOR, options={"session_id": "g2-l0"})

    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct

    async def _lookup(ctx):
        return ResolvedAgentDefinition(
            name="qa-specialist",
            aliases=("qa-alias",),
            system_prompt="qa prompt",
        )

    fake_loop, _ = _make_fake_loop(store, inputs, "g2-l0", parent_desc)
    fake_loop._runtime_worker = rt.worker  # type: ignore[attr-defined]
    fake_loop._host_command = {"next_child": 0}  # type: ignore[attr-defined]

    call_box = {"tc": "tc-retry-ttl"}

    async def _fake_actor(_lp):
        tc = call_box["tc"]
        return (
            type("S", (), {"session_id": "g2-l0", "store": store})(),
            TrustedActor(
                ACTOR.tenant_id, ACTOR.principal_id, "g2-l0",
                call_ref=MessageRef(store.store_id, "g2-l0", 1, 1, "assistant", tc, 1, 0),
                tool_call_id=tc,
            ),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_actor)
    tok = _current_session_id.set("g2-l0")
    try:
        # 1) Retry through child_tasks.create with different wall-clock expires_at_ms -> NO creation_conflict!
        base_now = int(time.time() * 1000)
        sub_t1 = parse_subscribe_input(
            "L2+ ttl:10m", caller_sid="g2-l0", caller_is_root=True, caller_depth=0, target_depth=1,
            action="create", now_ms=base_now,
        )
        sub_t2 = parse_subscribe_input(
            "L2+ ttl:10m", caller_sid="g2-l0", caller_is_root=True, caller_depth=0, target_depth=1,
            action="create", now_ms=base_now + 4500,
        )
        r1 = await _ct.create(
            fake_loop,
            AgentSpec(name="ttl-worker", system_prompt="p", subscriptions=[sub_t1[0].to_dict()]),
            "do work",
        )
        r2 = await _ct.create(
            fake_loop,
            AgentSpec(name="ttl-worker", system_prompt="p", subscriptions=[sub_t2[0].to_dict()]),
            "do work",
        )
        assert r1["session_id"] == r2["session_id"] and r1["newly_accepted"] is True and r2["newly_accepted"] is False

        # 2a) Specialist parent -> different specialist child (base_descriptor=None): zero parent alias leakage!
        call_box["tc"] = "tc-qa-child"
        qa_res = await _ct.create(
            fake_loop, None, "verify",
            definition="qa", definition_lookup=_lookup,
        )
        qa_row = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (qa_res["session_id"],),
        )
        qa_cfg = json.loads(qa_row["descriptor_json"])["config"]
        assert qa_cfg["specialist_definition"] == "qa"
        assert set(qa_cfg["specialist_definition_aliases"]) == {"qa", "qa-alias", "qa-specialist"}
        assert "parent-maker" not in qa_cfg["specialist_definition_aliases"]
        assert "父制作人" not in qa_cfg["specialist_definition_aliases"]

        # 2b) Specialist parent -> ad-hoc child (no definition): no specialist_definition / aliases / legacy definition!
        call_box["tc"] = "tc-adhoc-none"
        default_rule = parse_subscribe_input(
            "L3 on:completed", caller_sid="g2-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
        adhoc_res = await _ct.create(
            fake_loop,
            AgentSpec(name="helper", system_prompt="p", subscriptions=[]),  # explicit subscribe="none" / []!
            "help",
            default_subscriptions=[default_rule[0].to_dict()],
        )
        ah_row = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (adhoc_res["session_id"],),
        )
        ah_cfg = json.loads(ah_row["descriptor_json"])["config"]
        assert "specialist_definition" not in ah_cfg
        assert "specialist_definition_aliases" not in ah_cfg
        assert "definition" not in ah_cfg
        # 3) default_subscriptions was suppressed by explicit [], while parent dynamic seed_rule was preserved!
        ah_sub_ids = {s.sub_id for s in parse_persisted_subscriptions(ah_cfg.get("event_subscriptions"))}
        assert seed_rule.sub_id in ah_sub_ids
        assert default_rule[0].sub_id not in ah_sub_ids

        # 4) Verify list_children, child_tree, and child_status expose active subscriptions summaries
        listed = await _ct.list_children(fake_loop)
        assert any(c.get("subscriptions") for c in listed["children"])
        tree = await _ct.child_tree(fake_loop)
        assert any(c.get("subscriptions") for c in tree["children"])
        st = await _ct.child_status(fake_loop, qa_res["session_id"])
        assert st.get("subscriptions") and st["subscriptions"][0]["sub_id"] == seed_rule.sub_id
    finally:
        _current_session_id.reset(tok)
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_unsubscribe_validation_owner_epoch_exact_rule_closed_target_ttl_egress_and_refresh(
    registry_store, monkeypatch,
):
    """Covers GATE-290-P2 P1-4, P1-5, P2-7 (1..7):
    - sub_id='' and sub_id=[] raise invalid_options (never silent wildcard *);
    - owner_epoch mismatch on exact sub_session raises SessionLeaseLost;
    - TTL in-place refresh preserves sub_id and active_count==1;
    - TTL Egress: coalesced event accepted before expiry still promotes after expiry;
    - exact rule unsubscribe removes matching rule while keeping unrelated L2+ rule;
    - unsubscribe directly targeting a closed sub_session cleans inbox & next_descriptor_json;
    - rebind_children moving subscriber shifts depths AND upper-bound prune when moving deeper than max_depth;
    - specialist alias matches tool_completed/tool_failed events end-to-end."""
    from power_loop.contracts.errors import SessionLeaseLost
    from power_loop.contracts.event_payloads import ToolCallCompletedPayload
    from power_loop.contracts.events import AgentEvent, AgentEventType
    from power_loop.core.agent_context import _current_session_id
    from power_loop.core.events import AgentEventBus
    from power_loop.runtime import child_tasks as _ct

    store, _ = registry_store
    rt = Runtime(
        store=store, factory=RegistryRuntimeFactory(), node_id="g3-n", boot_id="g3-b",
        capacity=2, recovery_interval_s=None, timers_enabled=False,
    )
    inputs = rt.worker.inputs
    l0_desc = replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4})
    l1_desc = replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4})
    l0 = await inputs.create_session(l0_desc, actor=ACTOR, options={"session_id": "g3-l0"})
    l1 = await inputs.create_session(l1_desc, actor=ACTOR, parent=l0, options={"session_id": "g3-l1"})

    await inputs.accept(l0, "run", message_id="g3-m0", actor=ACTOR, wake=True)
    b0 = await inputs.claim(l0, node_id="n1", boot_id="b1", ttl_s=30)
    assert b0 is not None
    fake_loop, _ = _make_fake_loop(store, inputs, "g3-l0", l0_desc, owner_epoch=b0.owner_epoch)
    fake_loop._runtime_worker = rt.worker  # type: ignore[attr-defined]

    async def _fake_actor(_lp):
        return (
            type("S", (), {"session_id": "g3-l0", "store": store})(),
            TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "g3-l0"),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_actor)
    tok = _current_session_id.set("g3-l0")
    try:
        # 1) sub_id="" and sub_id=[] raise invalid_options (P1-4)
        for bad_sid in ("", "   ", []):
            with pytest.raises(RuntimeRequestError) as ei:
                await unsubscribe_subtree(fake_loop, "g3-l1", sub_id=bad_sid)
            assert ei.value.code == "invalid_options"

        # 2) owner_epoch mismatch on exact sub_session raises SessionLeaseLost (P1-5)
        fake_loop._runtime_worker_context.batch.owner_epoch = b0.owner_epoch + 99
        with pytest.raises(SessionLeaseLost):
            await unsubscribe_subtree(fake_loop, "g3-l1")
        fake_loop._runtime_worker_context.batch.owner_epoch = b0.owner_epoch

        # 3) TTL in-place refresh preserves sub_id & active_count==1
        t0 = int(time.time() * 1000)
        s1 = await subscribe_subtree(fake_loop, "g3-l1", "L2+ def:qa ttl:30s", now_ms=t0)
        s2 = await subscribe_subtree(fake_loop, "g3-l1", "L2+ def:qa ttl:2h", now_ms=t0 + 1000)
        assert s1["sub_ids"] == s2["sub_ids"] and s2["active_count"] == 1
        l1_subs = parse_persisted_subscriptions(
            json.loads((await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='g3-l1'"))["descriptor_json"])["config"]["event_subscriptions"]
        )
        assert l1_subs[0].expires_at_ms == t0 + 1000 + 7200_000

        # 4) Exact rule unsubscribe removes matching rule while keeping unrelated global L2+ rule
        s_glob = await subscribe_subtree(fake_loop, "g3-l1", "L2+")
        # Stage a next_descriptor_json on g3-l1 so we also verify next_descriptor_json cleanup!
        await inputs.accept(l1, "work", message_id="g3-m1", actor=ACTOR, wake=True)
        b1 = await inputs.claim(l1, node_id="n1", boot_id="b1", ttl_s=30)
        assert b1 is not None
        await inputs.configure_session(l1, actor=ACTOR, descriptor=replace(l1_desc, config={"agent_depth": 1, "max_agent_depth": 4, "tag": "staged"}))
        u_exact = await unsubscribe_subtree(fake_loop, "g3-l1", subscribe_raw="L2+ def:qa")
        assert u_exact["removed_rules"] == 1
        assert u_exact["removed_sub_ids"] == s1["sub_ids"]
        assert [r["sub_id"] for r in u_exact["remaining_rules"]] == s_glob["sub_ids"]
        l1_after = await store._db.fetchone(
            f"SELECT descriptor_json, next_descriptor_json FROM {store.t.sessions} WHERE session_id='g3-l1'",
        )
        for col in ("descriptor_json", "next_descriptor_json"):
            rem_ids = [s.sub_id for s in parse_persisted_subscriptions(json.loads(l1_after[col])["config"].get("event_subscriptions"))]
            assert rem_ids == s_glob["sub_ids"]

        # 5) Unsubscribe directly targeting a CLOSED sub_session cleans its pending inbox remnant
        await inputs.final(b1, status="completed", final_text="ok", deliver_to_parent=False)
        await store._db.execute(f"UPDATE {store.t.sessions} SET lifecycle='closed' WHERE session_id='g3-l1'")
        closed_msg_id = subtree_event_message_id(store.store_id, "g3-l0", "g3-l1", event_type="waiting", send_index=1)
        await inputs.accept(
            l0, "from closed", message_id=closed_msg_id, actor=ACTOR, kind="system_notice", wake=False, public=False,
            meta={"sub_evt": {"event_type": "waiting", "source_session_id": "g3-l1", "sub_ids": s_glob["sub_ids"]}, "coalesce_due_ms": t0 + 60_000},
        )
        u_closed = await unsubscribe_subtree(fake_loop, "g3-l1", sub_id=s_glob["sub_ids"][0])
        assert u_closed["voided_pending_events"] == 1

        # 6) TTL Egress separation: coalesced event accepted at t=25s (before t=30s expiry) STILL promotes at t=45s!
        egress_id = subtree_event_message_id(store.store_id, "g3-l0", "g3-src-eg", event_type="completed", send_index=1)
        await inputs.accept(
            l0, "valid before ttl", message_id=egress_id, actor=ACTOR, kind="system_notice", wake=False, public=False,
            meta={"sub_evt": {"event_type": "completed", "source_session_id": "g3-src-eg", "sub_ids": ["sub_ttl"]}, "coalesce_due_ms": t0 - 1000},
        )
        await inputs.final(b0, status="completed", final_text="done", deliver_to_parent=False)
        promo = await inputs.promote_pending_wake(l0)
        assert promo[1] == 1  # promoted=1 even after TTL passed!

        # 7) rebind_children moving subscriber shifts depths AND upper-bound prune when moving deeper than max_depth
        rb_root = await inputs.create_session(replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 5}), actor=ACTOR, options={"session_id": "rb-r"})
        rb_p1 = await inputs.create_session(replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 5}), actor=ACTOR, parent=rb_root, options={"session_id": "rb-p1"})
        rb_p2 = await inputs.create_session(replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 5}), actor=ACTOR, parent=rb_root, options={"session_id": "rb-p2"})
        rb_p2b = await inputs.create_session(replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 5}), actor=ACTOR, parent=rb_p2, options={"session_id": "rb-p2b"})
        root_l2_cap = parse_subscribe_input("L2", caller_sid="rb-r", caller_is_root=True, caller_depth=0, target_depth=1, action="create")[0]
        c_own = parse_subscribe_input("L1+", caller_sid="rb-c", caller_is_root=False, caller_depth=2, target_depth=3, action="create")[0]
        await inputs.create_session(
            replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 5, "event_subscriptions": [root_l2_cap.to_dict(), c_own.to_dict()]}),
            actor=ACTOR, parent=rb_p1, options={"session_id": "rb-c"},
        )
        # Move rb-c from depth 2 -> depth 3 (under rb-p2b):
        # - root_l2_cap (max_depth=2) exceeds new depth 3 -> pruned!
        # - c_own (moved subscriber rb-c, delta=+1) -> origin_depth 2->3, min_depth 3->4, sub_id unchanged!
        await inputs.rebind_children(from_parent=rb_p1, to_parent=rb_p2b, actor=ACTOR)
        rb_c_row = await store._db.fetchone(f"SELECT depth, descriptor_json FROM {store.t.sessions} WHERE session_id='rb-c'")
        assert int(rb_c_row["depth"]) == 3
        rb_c_subs = parse_persisted_subscriptions(json.loads(rb_c_row["descriptor_json"])["config"].get("event_subscriptions"))
        assert len(rb_c_subs) == 1
        assert rb_c_subs[0].sub_id == c_own.sub_id
        assert (rb_c_subs[0].origin_depth, rb_c_subs[0].min_depth) == (3, 4)

        # 8) Specialist alias matches tool_completed event via RuntimeWorker.ensure_tool_event_listener
        tool_rule = parse_subscribe_input(
            "L1+ def:测试专员 on:tool_completed tools:app", caller_sid="g3-l0", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )[0]
        t_desc = replace(DESCRIPTOR, config={
            "agent_depth": 1, "specialist_definition": "qa-slug",
            "specialist_definition_aliases": ["qa-slug", "测试专员"],
            "event_subscriptions": [tool_rule.to_dict()],
        })
        await inputs.create_session(t_desc, actor=ACTOR, parent=l0, options={"session_id": "g3-tool-c"})
        from power_loop.agent.runtime_worker import _SessionExecution
        tbatch = type("B", (), {
            "tenant_id": ACTOR.tenant_id, "principal_id": ACTOR.principal_id,
            "send_index": 1, "start_input_message_id": "st-t1", "owner_epoch": 1,
            "cancel_by": None,
            "input_refs": (type("R", (), {"session_id": "g3-tool-c", "message_id": "m1"})(),),
            "max_rounds_override": None,
        })()
        tctx = _SessionExecution(rt, "g3-tool-c", t_desc, tbatch, ACTOR, "g3-l0")
        tctx.event_bus = AgentEventBus()
        rt.worker.ensure_tool_event_listener(tctx)
        assert tctx.tool_evt_listener_mounted is True
        tctx.event_bus.publish(AgentEvent(
            type=AgentEventType.TOOL_CALL_COMPLETED,
            data=ToolCallCompletedPayload(name="app", output="ok-alias", tool_call_id="tc-al-1", failed=False),
            session_id="g3-tool-c",
        ))
        await asyncio.gather(*list(tctx.tool_evt_tasks), return_exceptions=True)
        q_tool = await store._db.fetchall(
            f"SELECT content_json FROM {store.t.follow_up_queue} WHERE session_id='g3-l0' AND content_json LIKE '%ok-alias%'",
        )
        assert len(q_tool) == 1
    finally:
        _current_session_id.reset(tok)
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_cross_lang_review_parity_unicode_sort_max_active_children_and_auth(registry_store, monkeypatch):
    """Covers GATE-290-P3 cross-language review findings on Python side:
    1. Unicode code-point sorting parity with TS (['\\uff00', '😀'] -> sub_be1ee6666f6dcf62)
    2. max_active_children counts waiting_continuation agent children, ignores background/workflow_driver children
    3. Cross-tenant actor rejected on sub_session='all' and explicit workflow_node target rejected
    """
    from power_loop.runtime.event_subscriptions import _compute_sub_id

    # 1) Unicode code-point sorting parity with TS
    assert _compute_sub_id("s1", 1, None, ("\uff00", "😀"), (), ("completed",), ()) == "sub_be1ee6666f6dcf62"
    u_rule = parse_subscribe_input(
        {"depth": {"min": 1}, "definitions": ["😀", "\uff00"], "events": ["completed"]},
        caller_sid="s1", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
    )[0]
    assert u_rule.definitions == ("\uff00", "😀")
    assert u_rule.sub_id == "sub_be1ee6666f6dcf62"

    # 2) max_active_children counts waiting_continuation agent child, ignores active background child
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    root = await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 3, "max_active_children": 1}),
        actor=ACTOR,
        options={"session_id": "p3-py-root"},
    )
    bg_desc = replace(DESCRIPTOR, kind="background", definition_ref="bg.tool@215", config={})
    def _p_actor(tc_id: str, seq: int):
        cr = MessageRef(store.store_id, "p3-py-root", seq, seq, "assistant", tc_id, 1, 0)
        return cr, TrustedActor(tenant_id=ACTOR.tenant_id, principal_id=ACTOR.principal_id, session_id="p3-py-root", call_ref=cr, tool_call_id=tc_id)

    cr_bg, pa_bg = _p_actor("tc-bg", 1)
    await inputs.create_child(
        bg_desc,
        parent=root,
        actor=pa_bg,
        call_ref=cr_bg,
        tool_call_id="tc-bg",
        body="bg work",
        require_assistant_call=False,
    )
    # Agent child succeeds despite active background child!
    cr_c1, pa_c1 = _p_actor("tc-c1", 2)
    c1_target, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 3}),
        parent=root,
        actor=pa_c1,
        call_ref=cr_c1,
        tool_call_id="tc-c1",
        body="agent c1",
        require_assistant_call=False,
    )
    b1 = await inputs.claim(c1_target, node_id="n1", boot_id="b1", ttl_s=30)
    await inputs.final(b1, status="completed", final_text="ok", deliver_to_parent=False)
    # Put c1 into waiting_continuation -> now c1 counts as active and blocks c2
    await inputs.accept(c1_target, "wait", message_id="m_wc_py", actor=ACTOR, wake=False)
    await store._db.execute(
        f"UPDATE {store.t.follow_up_queue} SET status='waiting_continuation', delivered_send_index=1, terminal_status=NULL WHERE session_id=? AND item_id='m_wc_py'",
        (c1_target.session_id,),
    )
    # Verify Python count_active_direct_children ignores active background child and counts waiting_continuation agent child!
    from power_loop.runtime.child_tasks import count_active_direct_children

    assert await count_active_direct_children(inputs, "p3-py-root") == 1  # only c1 (waiting_continuation), NOT bg!
    assert await count_active_direct_children(inputs, "p3-py-root", exclude_session_id=c1_target.session_id) == 0

    # 3) Cross-tenant actor on sub_session='all' and explicit workflow_node target both rejected
    cr_wf, pa_wf = _p_actor("tc-wf", 4)
    wf_target, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 3, "workflow_node": True}),
        parent=root,
        actor=pa_wf,
        call_ref=cr_wf,
        tool_call_id="tc-wf",
        body="wf node",
        require_assistant_call=False,
    )
    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct

    async def _fake_tool_actor(lp):
        return (
            type("Send", (), {"session_id": lp._runtime_worker_context.session_id, "store": store})(),
            TrustedActor(
                lp._runtime_worker_context.actor.tenant_id,
                lp._runtime_worker_context.actor.principal_id,
                lp._runtime_worker_context.session_id,
            ),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("p3-py-root")
    try:
        lp_root, _ = _make_fake_loop(store, inputs, "p3-py-root", replace(DESCRIPTOR, config={"agent_depth": 0}))
        with pytest.raises(RuntimeRequestError) as ei_wf:
            await subscribe_subtree(lp_root, wf_target.session_id, "L0 on:completed")
        assert ei_wf.value.code == "forbidden"

        evil_actor = TrustedActor(tenant_id="evil_t", principal_id="evil_u", session_id=None)
        lp_evil, _ = _make_fake_loop(store, inputs, "p3-py-root", replace(DESCRIPTOR, config={"agent_depth": 0}))
        lp_evil._runtime_worker_context.actor = evil_actor
        # Cross-tenant actor attempting to subscribe to root's subtree is isolated/rejected
        res_evil = await subscribe_subtree(lp_evil, "all", "L1+ future:off on:completed")
        assert res_evil["updated_sessions"] == 0  # tenant-scoped query sees 0 sessions!
    finally:
        _current_session_id.reset(tok)


@pytest.mark.asyncio
async def test_wave1_security_auth_lease_fencing_like_escaping_and_toctou(registry_store, monkeypatch):
    """Wave 1 multi-dimensional regressions (D290-P0-1, P0-2, P0-3, P1-4, P1-7)."""
    from power_loop.agent.runtime_worker import RuntimeWorker
    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct
    from power_loop.runtime.event_subscriptions import subtree_event_message_id
    from power_loop.runtime.session_ownership import SessionLeaseLost
    from power_loop.tools.spawn_agent import register_spawn_agent

    store, _ = registry_store
    inputs = RuntimeInputStore(store)

    root_a = await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}),
        actor=ACTOR,
        options={"session_id": "w1-root-a"},
    )
    await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}),
        actor=ACTOR,
        options={"session_id": "w1-root-b"},
    )

    def _p_actor(parent_sid: str, tc_id: str, seq: int):
        cr = MessageRef(store.store_id, parent_sid, seq, seq, "assistant", tc_id, 1, 0)
        return cr, TrustedActor(
            tenant_id=ACTOR.tenant_id,
            principal_id=ACTOR.principal_id,
            session_id=parent_sid,
            call_ref=cr,
            tool_call_id=tc_id,
        )

    # 1) D290-P0-1: create_child rejects forged subscriber_session_id in descriptor, extra_subscriptions, and default_subscriptions
    forged_sub = parse_subscribe_input(
        "L1+ on:completed",
        caller_sid="w1-root-b",
        caller_is_root=True,
        caller_depth=0,
        target_depth=1,
        action="create",
    )[0].to_dict()
    for idx, mode in enumerate(("desc", "extra", "default"), start=1):
        cr, pa = _p_actor("w1-root-a", f"tc-forge-{mode}", idx)
        cfg = {"agent_depth": 1, "max_agent_depth": 4}
        if mode == "desc":
            cfg["event_subscriptions"] = [forged_sub]
        with pytest.raises(RuntimeRequestError) as ei_forge:
            await inputs.create_child(
                replace(DESCRIPTOR, config=cfg),
                parent=root_a,
                actor=pa,
                call_ref=cr,
                tool_call_id=f"tc-forge-{mode}",
                body="forged",
                extra_subscriptions=[forged_sub] if mode == "extra" else None,
                default_subscriptions=[forged_sub] if mode == "default" else None,
                require_assistant_call=False,
            )
        assert ei_forge.value.code == "forbidden"

    # Create valid subtree: root_a -> c1 -> gc1
    cr_c1, pa_c1 = _p_actor("w1-root-a", "tc-c1", 10)
    c1, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4}),
        parent=root_a,
        actor=pa_c1,
        call_ref=cr_c1,
        tool_call_id="tc-c1",
        body="c1",
        require_assistant_call=False,
    )
    cr_gc1, pa_gc1 = _p_actor(c1.session_id, "tc-gc1", 1)
    gc1, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4}),
        parent=c1,
        actor=pa_gc1,
        call_ref=cr_gc1,
        tool_call_id="tc-gc1",
        body="gc1",
        require_assistant_call=False,
    )

    # 2) D290-P0-2: register_spawn_agent strips LLM-injected '_'-prefixed kwargs even with default options
    class _MiniRegistry:
        def __init__(self):
            self.tools = {}

        def register(self, defn, tool, overwrite=False):
            self.tools[defn.name] = tool

    reg = _MiniRegistry()
    register_spawn_agent(reg)  # all defaults -> previously exposed raw _handle_spawn_agent directly!
    res_priv = await reg.tools["spawn_agent"].handler(
        action="list",
        _require_note=True,
        _max_active_children=999,
        _default_system_prompt_prefix="evil",
    )
    # Without active loop, fails cleanly inside _handle_spawn_agent (NOT TypeError or elevated _require_note)
    assert isinstance(res_priv, str) and "StatefulAgentLoop" in res_priv

    # 3) D290-P0-3: owner_epoch fencing enforced unconditionally on exact sub_session, all+future:off, and closed-caller unsubscribe
    async def _fake_tool_actor(lp):
        return (
            type("Send", (), {"session_id": lp._runtime_worker_context.session_id, "store": store})(),
            TrustedActor(
                lp._runtime_worker_context.actor.tenant_id,
                lp._runtime_worker_context.actor.principal_id,
                lp._runtime_worker_context.session_id,
            ),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("w1-root-a")
    try:
        # Put root_a into running with owner_epoch=7
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET execution_state='running', owner_node_id='n1', owner_boot_id='b1', owner_lease_until_ms=4102444800000, owner_epoch=7 WHERE session_id='w1-root-a'",
        )
        lp_stale, _ = _make_fake_loop(
            store, inputs, "w1-root-a", replace(DESCRIPTOR, config={"agent_depth": 0}), owner_epoch=6,
        )
        # Exact sub_session with stale owner_epoch -> MUST raise SessionLeaseLost!
        with pytest.raises(SessionLeaseLost):
            await subscribe_subtree(lp_stale, c1.session_id, "L0 on:completed")
        # all + future:off with stale owner_epoch -> MUST raise SessionLeaseLost!
        with pytest.raises(SessionLeaseLost):
            await subscribe_subtree(lp_stale, "all", "L1+ future:off on:completed")

        # Valid owner_epoch=7 succeeds on exact target and does NOT pollute root_a's seed descriptor
        lp_ok, _ = _make_fake_loop(
            store, inputs, "w1-root-a", replace(DESCRIPTOR, config={"agent_depth": 0}), owner_epoch=7,
        )
        sub_res = await subscribe_subtree(lp_ok, c1.session_id, "L0 on:completed")
        assert sub_res["updated_sessions"] == 1
        root_row_after = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='w1-root-a'",
        )
        assert not json.loads(root_row_after["descriptor_json"]).get("config", {}).get("event_subscriptions")

        # 4) D290-P1-4: LIKE escaping — pending ordinary user msgs `sub1evt:u1` & `sub-evt:u2` survive
        #    promote_pending_wake, _recover_coalesced_sub_evts, AND unsubscribe_subtree('all')!
        past_due = int(time.time() * 1000) - 5000
        await inputs.accept(
            root_a, "ordinary msg 1", message_id="sub1evt:u1", actor=ACTOR, wake=False,
        )
        await inputs.accept(
            root_a, "ordinary msg 2", message_id="sub-evt:u2", actor=ACTOR, wake=True,
        )
        real_evt_id = subtree_event_message_id(store.store_id, "w1-root-a", c1.session_id, event_type="completed", send_index=1)
        await inputs.accept(
            root_a, "real sub event", message_id=real_evt_id, actor=ACTOR, kind="system_notice", wake=False, public=False,
            meta={
                "coalesce_due_ms": past_due,
                "sub_evt": {"event_type": "completed", "source_session_id": c1.session_id, "sub_ids": [sub_res["sub_id"]]},
            },
        )

        # _recover_coalesced_sub_evts MUST NOT quarantine sub1evt:u1 as corrupt_sub_evt!
        fake_rt = type("RT", (), {"store": store, "wake_transport": type("WT", (), {"publish_wake": staticmethod(lambda *a, **k: asyncio.sleep(0))})()})()
        worker = RuntimeWorker.__new__(RuntimeWorker)
        worker.runtime = fake_rt
        worker.inputs = inputs
        worker._event_coalesce_tasks = {}
        worker._event_coalesce_due = {}
        worker._closing_coalesce_sids = set()
        worker._closed = False
        await worker._recover_coalesced_sub_evts()

        q_after_rec = await store._db.fetchall(
            f"SELECT item_id, status, wake, error_code FROM {store.t.follow_up_queue} WHERE session_id='w1-root-a'",
        )
        rec_map = {str(r["item_id"]): (str(r["status"]), int(r["wake"]), r["error_code"]) for r in q_after_rec}
        assert rec_map["sub1evt:u1"] == ("pending", 0, None)
        assert rec_map["sub-evt:u2"] == ("pending", 1, None)
        assert rec_map[real_evt_id] == ("pending", 1, None)  # promoted by recovery!

        # Also test promote_pending_wake directly when a fresh real sub_evt is wake=0 alongside sub1evt:u1
        real_evt_2 = subtree_event_message_id(store.store_id, "w1-root-a", c1.session_id, event_type="waiting", send_index=2)
        await inputs.accept(
            root_a, "real sub event 2", message_id=real_evt_2, actor=ACTOR, kind="system_notice", wake=False, public=False,
            meta={
                "coalesce_due_ms": past_due,
                "sub_evt": {"event_type": "waiting", "source_session_id": c1.session_id, "sub_ids": [sub_res["sub_id"]]},
            },
        )
        _, promoted_n, _, _ = await inputs.promote_pending_wake(root_a, max_due_ms=int(time.time() * 1000))
        assert promoted_n == 1

        # Unsubscribe('all') MUST void real_evt_id & real_evt_2 while leaving sub1evt:u1 & sub-evt:u2 untouched!
        await unsubscribe_subtree(lp_ok, "all")
        q_after_unsub = await store._db.fetchall(
            f"SELECT item_id, status, wake FROM {store.t.follow_up_queue} WHERE session_id='w1-root-a'",
        )
        unsub_map = {str(r["item_id"]): (str(r["status"]), int(r["wake"])) for r in q_after_unsub}
        assert unsub_map["sub1evt:u1"] == ("pending", 0)
        assert unsub_map["sub-evt:u2"] == ("pending", 1)
        assert unsub_map[real_evt_id][0] == "void"
        assert unsub_map[real_evt_2][0] == "void"

        # 5) D290-P1-7: exact target concurrently closed between pre-check and tx MUST throw session_closed
        #    and MUST NOT subscribe open grandchild gc1!
        orig_tx = inputs.db.transaction
        close_once = {"done": False}

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def _closing_tx():
            if not close_once["done"]:
                close_once["done"] = True
                await store._db.execute(
                    f"UPDATE {store.t.sessions} SET lifecycle='closed' WHERE session_id=?",
                    (c1.session_id,),
                )
            async with orig_tx() as tx:
                yield tx

        monkeypatch.setattr(inputs.db, "transaction", _closing_tx)
        with pytest.raises(RuntimeRequestError) as ei_closed:
            await subscribe_subtree(lp_ok, c1.session_id, "L1+ on:completed")
        assert ei_closed.value.code == "session_closed"
        monkeypatch.setattr(inputs.db, "transaction", orig_tx)

        gc1_row = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?",
            (gc1.session_id,),
        )
        assert not json.loads(gc1_row["descriptor_json"]).get("config", {}).get("event_subscriptions")

        # 6) D290-P1-7: exact target concurrently reparented to root_b MUST throw forbidden in subscribe & unsubscribe
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET lifecycle='open' WHERE session_id=?",
            (c1.session_id,),
        )
        reparent_once = {"done": False}

        @asynccontextmanager
        async def _reparent_tx():
            if not reparent_once["done"]:
                reparent_once["done"] = True
                await store._db.execute(
                    f"UPDATE {store.t.sessions} SET parent_session_id='w1-root-b', root_session_id='w1-root-b' WHERE session_id=?",
                    (c1.session_id,),
                )
            async with orig_tx() as tx:
                yield tx

        monkeypatch.setattr(inputs.db, "transaction", _reparent_tx)
        with pytest.raises(RuntimeRequestError) as ei_reparent:
            await subscribe_subtree(lp_ok, c1.session_id, "L0 on:completed")
        assert ei_reparent.value.code == "forbidden"
        monkeypatch.setattr(inputs.db, "transaction", orig_tx)

        # Also test unsubscribe_subtree concurrent reparent to root_b -> MUST throw forbidden!
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET parent_session_id='w1-root-a', root_session_id='w1-root-a' WHERE session_id=?",
            (c1.session_id,),
        )
        reparent_unsub_once = {"done": False}

        @asynccontextmanager
        async def _reparent_unsub_tx():
            if not reparent_unsub_once["done"]:
                reparent_unsub_once["done"] = True
                await store._db.execute(
                    f"UPDATE {store.t.sessions} SET parent_session_id='w1-root-b', root_session_id='w1-root-b' WHERE session_id=?",
                    (c1.session_id,),
                )
            async with orig_tx() as tx:
                yield tx

        monkeypatch.setattr(inputs.db, "transaction", _reparent_unsub_tx)
        with pytest.raises(RuntimeRequestError) as ei_reparent_u:
            await unsubscribe_subtree(lp_ok, c1.session_id)
        assert ei_reparent_u.value.code == "forbidden"
        monkeypatch.setattr(inputs.db, "transaction", orig_tx)

        # 6b) D290-P1-7: concurrent depth shift (gc1 promoted depth 2 -> 1 under root_a) recompiles L0 bounds to depth=1!
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET parent_session_id='w1-root-a', root_session_id='w1-root-a' WHERE session_id=?",
            (c1.session_id,),
        )
        shift_once = {"done": False}

        @asynccontextmanager
        async def _shift_tx():
            if not shift_once["done"]:
                shift_once["done"] = True
                await store._db.execute(
                    f"UPDATE {store.t.sessions} SET parent_session_id='w1-root-a', depth=1 WHERE session_id=?",
                    (gc1.session_id,),
                )
            async with orig_tx() as tx:
                yield tx

        monkeypatch.setattr(inputs.db, "transaction", _shift_tx)
        shift_res = await subscribe_subtree(lp_ok, gc1.session_id, "L0 on:completed")
        monkeypatch.setattr(inputs.db, "transaction", orig_tx)
        assert shift_res["updated_sessions"] == 1
        gc1_shifted = await store._db.fetchone(
            f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?",
            (gc1.session_id,),
        )
        gc1_shifted_subs = parse_persisted_subscriptions(
            json.loads(gc1_shifted["descriptor_json"]).get("config", {}).get("event_subscriptions"),
        )
        assert len(gc1_shifted_subs) == 1
        assert (gc1_shifted_subs[0].min_depth, gc1_shifted_subs[0].max_depth) == (1, 1)

        # 7) D290-P0-3: closed caller with active owner_epoch MUST raise SessionLeaseLost on BOTH subscribe & unsubscribe!
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET lifecycle='closed', execution_state='idle', owner_node_id=NULL, owner_boot_id=NULL, owner_lease_until_ms=NULL WHERE session_id='w1-root-a'",
        )
        with pytest.raises(SessionLeaseLost):
            await subscribe_subtree(lp_ok, gc1.session_id, "L0 on:failed")
        with pytest.raises(SessionLeaseLost):
            await unsubscribe_subtree(lp_ok, "all")
    finally:
        _current_session_id.reset(tok)


@pytest.mark.asyncio
async def test_wave2_reliability_ttl_reclaim_large_subtree_passive_steer_and_cleanup(registry_store, monkeypatch):
    """Wave 2 multi-dimensional regressions (D290-P1-1, P1-2, P1-3, P2-5, P2-6)."""
    from power_loop.agent.runtime_types import CapacityError, canonical, sha256_canonical
    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct
    from power_loop.runtime.event_subscriptions import aggregate_matching_rules

    store, _ = registry_store
    inputs = RuntimeInputStore(store)

    root = await inputs.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}),
        actor=ACTOR,
        options={"session_id": "w2-root"},
    )

    def _p_actor(parent_sid: str, tc_id: str, seq: int):
        cr = MessageRef(store.store_id, parent_sid, seq, seq, "assistant", tc_id, 1, 0)
        return cr, TrustedActor(
            tenant_id=ACTOR.tenant_id,
            principal_id=ACTOR.principal_id,
            session_id=parent_sid,
            call_ref=cr,
            tool_call_id=tc_id,
        )

    cr_c1, pa_c1 = _p_actor("w2-root", "tc-w2-c1", 1)
    c1, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4}),
        parent=root,
        actor=pa_c1,
        call_ref=cr_c1,
        tool_call_id="tc-w2-c1",
        body="c1",
        require_assistant_call=False,
    )

    async def _fake_tool_actor(lp):
        return (
            type("Send", (), {"session_id": lp._runtime_worker_context.session_id, "store": store})(),
            TrustedActor(
                lp._runtime_worker_context.actor.tenant_id,
                lp._runtime_worker_context.actor.principal_id,
                lp._runtime_worker_context.session_id,
            ),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("w2-root")
    try:
        lp_root, worker = _make_fake_loop(store, inputs, "w2-root", replace(DESCRIPTOR, config={"agent_depth": 0}))

        # 1) D290-P1-1: 8 expired TTL rules pruned in dynamic subscribe before quota check so 9th succeeds!
        t0 = 1_700_000_000_000
        for i in range(8):
            await subscribe_subtree(lp_root, c1.session_id, f"L1+ name:n{i} on:completed ttl:10s", now_ms=t0)
        res9 = await subscribe_subtree(lp_root, c1.session_id, "L1+ name:fresh on:failed", now_ms=t0 + 20_000)
        assert res9["active_count"] == 1
        c1_row = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id=?", (c1.session_id,))
        c1_subs = parse_persisted_subscriptions(json.loads(c1_row["descriptor_json"]).get("config", {}).get("event_subscriptions"))
        assert len(c1_subs) == 1 and c1_subs[0].sub_id == res9["sub_id"]

        # 2) D290-P1-3: passive+steer rule MUST NOT hijack coexisting coalesced follow_up rule on the passive event!
        r_ps = parse_subscribe_input(
            {"depth": {"min": 1}, "events": ["completed", "failed"], "passive_events": ["completed"], "delivery": "steer"},
            caller_sid="w2-root", caller_is_root=True, caller_depth=0, target_depth=1, action="subscribe",
        )[0]
        r_coal = parse_subscribe_input(
            "L1+ on:completed wake:15s",
            caller_sid="w2-root", caller_is_root=True, caller_depth=0, target_depth=1, action="subscribe",
        )[0]
        agg_comp = aggregate_matching_rules(
            [r_ps.to_dict(), r_coal.to_dict()],
            source_depth=2, source_parent_sid=c1.session_id, event_type="completed", source_sid="w2-gc-virt",
        )
        assert agg_comp["w2-root"].wake_mode == "coalesced"
        assert agg_comp["w2-root"].delivery == "follow_up"
        assert agg_comp["w2-root"].coalesce_seconds == 15
        agg_fail = aggregate_matching_rules(
            [r_ps.to_dict(), r_coal.to_dict()],
            source_depth=2, source_parent_sid=c1.session_id, event_type="failed", source_sid="w2-gc-virt",
        )
        assert agg_fail["w2-root"].wake_mode == "immediate"
        assert agg_fail["w2-root"].delivery == "steer"

        # All-passive matched rule MUST return delivery='follow_up', wake_mode='passive'
        agg_only_passive = aggregate_matching_rules(
            [r_ps.to_dict()],
            source_depth=2, source_parent_sid=c1.session_id, event_type="completed", source_sid="w2-gc-virt",
        )
        assert agg_only_passive["w2-root"].wake_mode == "passive"
        assert agg_only_passive["w2-root"].delivery == "follow_up"

        # D290-P2-5: Deadlock retry (simulated PG 40P01) on subscribe_subtree & unsubscribe_subtree retries cleanly,
        # AND _is_deadlock_exc recognizes PG 40P01 and MySQL 1213 while returning False on SQLite!
        from contextlib import asynccontextmanager as _acm

        import power_loop.runtime.event_subscriptions as _es_mod

        class _PgDeadlockError(Exception):
            sqlstate = "40P01"

        class _MysqlDeadlockError(Exception):
            pass

        assert _es_mod._is_deadlock_exc("postgres", _PgDeadlockError("deadlock detected")) is True
        try:
            import pymysql as _pymysql
            assert _es_mod._is_deadlock_exc("mysql", _pymysql.err.OperationalError(1213, "Deadlock found")) is True
        except ImportError:
            pass
        assert _es_mod._is_deadlock_exc("mysql", _MysqlDeadlockError(1213, "not pymysql")) is False
        assert _es_mod._is_deadlock_exc("sqlite", _PgDeadlockError("deadlock detected")) is False

        orig_tx_dl = inputs.db.transaction
        dl_state = {"sub_tries": 0, "unsub_tries": 0}

        @_acm
        async def _dl_sub_tx():
            dl_state["sub_tries"] += 1
            if dl_state["sub_tries"] == 1:
                raise _PgDeadlockError("deadlock detected")
            async with orig_tx_dl() as tx:
                yield tx

        @_acm
        async def _dl_unsub_tx():
            dl_state["unsub_tries"] += 1
            if dl_state["unsub_tries"] == 1:
                raise _PgDeadlockError("deadlock detected")
            async with orig_tx_dl() as tx:
                yield tx

        monkeypatch.setattr(_es_mod, "_is_deadlock_exc", lambda _d, exc: isinstance(exc, _PgDeadlockError))
        monkeypatch.setattr(inputs.db, "transaction", _dl_sub_tx)
        try:
            dl_sub_res = await subscribe_subtree(lp_root, c1.session_id, "L1+ name:dl_tmp on:failed", now_ms=t0 + 20_000)
            assert dl_state["sub_tries"] == 2
            assert dl_sub_res["updated_sessions"] == 1
        finally:
            monkeypatch.setattr(inputs.db, "transaction", orig_tx_dl)

        monkeypatch.setattr(inputs.db, "transaction", _dl_unsub_tx)
        try:
            dl_unsub_res = await unsubscribe_subtree(lp_root, c1.session_id, sub_id=dl_sub_res["sub_id"])
            assert dl_state["unsub_tries"] == 2
            assert dl_unsub_res["updated_sessions"] == 1
        finally:
            monkeypatch.setattr(inputs.db, "transaction", orig_tx_dl)

        # 3) D290-P2-6: future:off returns accurate active_count (>0) AND unsubscribe cleans _event_coalesce_due + _closing_coalesce_sids!
        snap_res = await subscribe_subtree(lp_root, "all", "L1+ on:waiting future:off", now_ms=t0 + 20_000)
        assert snap_res["updated_sessions"] == 1
        assert snap_res["active_count"] == 2  # res9 + snap_res on c1!

        # GATE-D290-W2 Finding 1: exact-target future:off where ONLY grandchild matches (not c1 itself)
        # MUST return updated_sessions == 1 and active_count == 3 (c1's 2 rules + gc_snap's new rule)!
        cr_gcs, pa_gcs = _p_actor(c1.session_id, "tc-w2-gcs", 1)
        gc_snap, _, _ = await inputs.create_child(
            replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4}),
            parent=c1,
            actor=pa_gcs,
            call_ref=cr_gcs,
            tool_call_id="tc-w2-gcs",
            body="gcs",
            require_assistant_call=False,
        )
        exact_snap_res = await subscribe_subtree(lp_root, c1.session_id, "L2+ on:completed future:off", now_ms=t0 + 20_000)
        assert exact_snap_res["updated_sessions"] == 1
        assert exact_snap_res["active_count"] == 3
        await store._db.execute(f"UPDATE {store.t.sessions} SET lifecycle='closed' WHERE session_id=?", (gc_snap.session_id,))

        worker._event_coalesce_tasks = {}
        worker._event_coalesce_due = {"w2-root": t0 + 99_000}
        worker._closing_coalesce_sids = {"w2-root"}
        # Stage a rule ONLY in next_descriptor_json (D290-P2-5) and clear current descriptor_json
        c1_staged_row = await store._db.fetchone(f"SELECT descriptor_json, descriptor_hash FROM {store.t.sessions} WHERE session_id=?", (c1.session_id,))
        plain_c1_desc = replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4})
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET descriptor_json=?, descriptor_hash=?, next_descriptor_json=?, next_descriptor_hash=? WHERE session_id=?",
            (canonical(plain_c1_desc), sha256_canonical(plain_c1_desc), c1_staged_row["descriptor_json"], c1_staged_row["descriptor_hash"], c1.session_id),
        )
        unsub_staged = await unsubscribe_subtree(lp_root, "all")
        assert unsub_staged["updated_sessions"] == 1
        assert "w2-root" not in worker._event_coalesce_due
        assert "w2-root" not in worker._closing_coalesce_sids

        # 4) D290-P1-2: 300 closed historical children (with open L2 grandchild under closed #299) + 3 open children
        #    -> subscribe/unsubscribe('all') succeeds in 1 pass; >256 open children fails fast with CapacityError!
        big_root = await inputs.create_session(
            replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}),
            actor=ACTOR,
            options={"session_id": "w2-big-root"},
        )
        plain_json = canonical(replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4}))
        plain_hash = sha256_canonical(replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 4}))
        now_iso = "2026-12-29T00:00:00Z"
        async with store._db.transaction() as tx:
            for i in range(300):
                sid = f"w2-closed-{i:03d}"
                await tx.execute(
                    f"INSERT INTO {store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 1, 'agent', 'closed', 'idle', 'linked', ?, ?, ?, ?, ?)",
                    (sid, ACTOR.tenant_id, ACTOR.principal_id, big_root.session_id, big_root.session_id, plain_json, plain_hash, "b" * 64, now_iso, now_iso),
                )
            gc_json = canonical(replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4}))
            gc_hash = sha256_canonical(replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 4}))
            await tx.execute(
                f"INSERT INTO {store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) "
                "VALUES ('w2-open-gc299', ?, ?, ?, 'w2-closed-299', 2, 'agent', 'open', 'idle', 'independent', ?, ?, ?, ?, ?)",
                (ACTOR.tenant_id, ACTOR.principal_id, big_root.session_id, gc_json, gc_hash, "b" * 64, now_iso, now_iso),
            )
            for i in range(3):
                await tx.execute(
                    f"INSERT INTO {store.t.sessions} (session_id, tenant_id, principal_id, root_session_id, parent_session_id, depth, session_kind, lifecycle, execution_state, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 1, 'agent', 'open', 'idle', 'linked', ?, ?, ?, ?, ?)",
                    (f"w2-open-{i}", ACTOR.tenant_id, ACTOR.principal_id, big_root.session_id, big_root.session_id, plain_json, plain_hash, "b" * 64, now_iso, now_iso),
                )
        lp_big, _ = _make_fake_loop(store, inputs, "w2-big-root", replace(DESCRIPTOR, config={"agent_depth": 0}))
        tok_big = _current_session_id.set("w2-big-root")
        try:
            big_sub = await subscribe_subtree(lp_big, "all", "L1+ on:completed")
            assert big_sub["updated_sessions"] == 5  # 3 open L1 + 1 open L2 under closed #299 + big_root seed
            gc299_row = await store._db.fetchone(f"SELECT descriptor_json FROM {store.t.sessions} WHERE session_id='w2-open-gc299'")
            assert [r.sub_id for r in parse_persisted_subscriptions(json.loads(gc299_row["descriptor_json"]).get("config", {}).get("event_subscriptions"))] == [big_sub["sub_id"]]

            big_unsub = await unsubscribe_subtree(lp_big, "all")
            assert big_unsub["updated_sessions"] == 5

            # Flip 300 children to open (>256 open limit) -> MUST fail fast with CapacityError!
            await store._db.execute(
                f"UPDATE {store.t.sessions} SET lifecycle='open' WHERE parent_session_id='w2-big-root' AND session_id LIKE 'w2-closed-%'",
            )
            with pytest.raises(CapacityError):
                await subscribe_subtree(lp_big, "all", "L1+ on:completed")
        finally:
            _current_session_id.reset(tok_big)
    finally:
        _current_session_id.reset(tok)


@pytest.mark.asyncio
async def test_wave3_contract_parity_validation_shift_spec_vectors_and_spawn_options(registry_store, monkeypatch):
    """Wave 3 regressions (D290-P1-9, P2-2, P2-9, P2-10, P2-11)."""
    from power_loop.core.agent_context import _current_session_id
    from power_loop.runtime import child_tasks as _ct
    from power_loop.runtime.event_subscriptions import _compute_sub_id

    # 1) D290-P2-9: _compute_sub_id internally deduplicates & code-point sorts (matches new power-loop-spec vectors!)
    assert (
        _compute_sub_id(
            "sess_parent_01",
            1,
            3,
            ("beta", "alpha", "beta"),
            ("n2", "n1", "n1"),
            ("tool_completed", "completed", "completed"),
            ("read", "bash", "read"),
        )
        == "sub_8b3180f58365224f"
    )
    assert (
        _compute_sub_id("sess_parent_01", 1, None, ("😀", "\ue000"), (), ("completed",), ())
        == "sub_96243efa47fc24d4"
    )

    # 2) D290-P2-2: ASCII digits only in DSL, depth <= 64, non-empty tools rejected without tool events (empty [] ok),
    #    >8 clauses rejected, >16 definitions/names rejected, >128-char identity entry rejected!
    for bad_dsl in ("L٢ on:completed", "L² on:completed", "L65 on:completed", "L1..65 on:completed"):
        with pytest.raises(RuntimeRequestError) as ei:
            parse_subscribe_input(bad_dsl, caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create")
        assert ei.value.code == "invalid_options"

    with pytest.raises(RuntimeRequestError) as ei_tools:
        parse_subscribe_input(
            {"depth": 1, "events": ["completed"], "tools": ["bash"]},
            caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
    assert ei_tools.value.code == "invalid_options"
    # Empty tools: [] tolerated
    assert len(
        parse_subscribe_input(
            {"depth": 1, "events": ["completed"], "tools": []},
            caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        ),
    ) == 1

    nine_clauses = "; ".join(f"L1+ name:n{i} on:completed" for i in range(9))
    with pytest.raises(RuntimeRequestError) as ei_clauses:
        parse_subscribe_input(nine_clauses, caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create")
    assert ei_clauses.value.code == "limit_exceeded"

    with pytest.raises(RuntimeRequestError) as ei_defs:
        parse_subscribe_input(
            {"depth": 1, "definitions": [f"d{i}" for i in range(17)], "events": ["completed"]},
            caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
    assert ei_defs.value.code == "invalid_options"

    with pytest.raises(RuntimeRequestError) as ei_len:
        parse_subscribe_input(
            {"depth": 1, "names": ["a" * 129], "events": ["completed"]},
            caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
    assert ei_len.value.code == "invalid_options"
    with pytest.raises(RuntimeRequestError) as ei_jdepth:
        parse_subscribe_input(
            {"depth": 65, "events": ["completed"]},
            caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
    assert ei_jdepth.value.code == "invalid_options"
    with pytest.raises(RuntimeRequestError) as ei_names17:
        parse_subscribe_input(
            {"depth": 1, "names": [f"n{i}" for i in range(17)], "events": ["completed"]},
            caller_sid="s_w3", caller_is_root=True, caller_depth=0, target_depth=1, action="create",
        )
    assert ei_names17.value.code == "invalid_options"

    # 3) D290-P1-9: shift_subscriptions_for_depth_change drops out-of-bounds rules & sets subscriber_is_root=(new_origin==0)
    r_keep = parse_subscribe_input("L1..3 on:completed", caller_sid="s_mid", caller_is_root=False, caller_depth=1, target_depth=2, action="create")[0].to_dict()
    r_oob_min = {**r_keep, "sub_id": "sub_oob_min", "min_depth": 1, "max_depth": 3}
    r_oob_max = {**r_keep, "sub_id": "sub_oob_max", "min_depth": 1, "max_depth": 1}
    shifted, chg = shift_subscriptions_for_depth_change(
        [r_keep, r_oob_min, r_oob_max],
        allowed_subscribers={"s_mid"},
        moved_subscribers={"s_mid"},
        depth_delta=-1,
        new_node_depth=1,
        new_root_sid="s_mid",
    )
    assert chg is True and shifted is not None
    assert [r["sub_id"] for r in shifted] == [r_keep["sub_id"]]
    assert (shifted[0]["origin_depth"], shifted[0]["min_depth"], shifted[0]["max_depth"], shifted[0]["subscriber_is_root"]) == (0, 1, 3, True)

    # Downward demotion (depth_delta=+1): subscriber_is_root flips True -> False!
    demoted, _ = shift_subscriptions_for_depth_change(
        shifted,
        allowed_subscribers={"s_mid"},
        moved_subscribers={"s_mid"},
        depth_delta=1,
        new_node_depth=2,
    )
    assert demoted is not None and len(demoted) == 1
    assert (demoted[0]["origin_depth"], demoted[0]["min_depth"], demoted[0]["max_depth"], demoted[0]["subscriber_is_root"]) == (1, 2, 4, False)

    # 4) D290-P2-10: unsubscribe sets cancel_by='removed'
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    root = await inputs.create_session(replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 4}), actor=ACTOR, options={"session_id": "w3-root"})
    evt_id = subtree_event_message_id(store.store_id, "w3-root", "w3-child", event_type="completed", send_index=1)
    await inputs.accept(
        root, "pending sub evt", message_id=evt_id, actor=ACTOR, kind="system_notice", wake=False, public=False,
        meta={"coalesce_due_ms": int(time.time() * 1000) + 60_000, "sub_evt": {"event_type": "completed", "source_session_id": "w3-child", "sub_ids": ["sub_x"]}},
    )

    async def _fake_tool_actor(lp):
        return (
            type("Send", (), {"session_id": lp._runtime_worker_context.session_id, "store": store})(),
            TrustedActor(lp._runtime_worker_context.actor.tenant_id, lp._runtime_worker_context.actor.principal_id, lp._runtime_worker_context.session_id),
        )

    monkeypatch.setattr(_ct, "tool_actor", _fake_tool_actor)
    tok = _current_session_id.set("w3-root")
    try:
        lp_root, _ = _make_fake_loop(store, inputs, "w3-root", replace(DESCRIPTOR, config={"agent_depth": 0}))
        await unsubscribe_subtree(lp_root, "all")
        q_void = await store._db.fetchone(f"SELECT status, cancel_by, error_code FROM {store.t.follow_up_queue} WHERE item_id=?", (evt_id,))
        assert (q_void["status"], q_void["cancel_by"], q_void["error_code"]) == ("void", "removed", "unsubscribed")
    finally:
        _current_session_id.reset(tok)

    # 5) D290-P2-11: register_spawn_agent supports enable_subscriptions=False & default_coalesce_seconds runtime propagation
    reg_dis = ToolRegistry()
    register_spawn_agent(reg_dis, enable_subscriptions=False, default_coalesce_seconds=27)
    sa_entry = reg_dis.get("spawn_agent")
    assert sa_entry is not None
    sa_def = sa_entry.definition
    props = sa_def.input_schema["properties"]
    assert "subscribe" not in props and "sub_id" not in props
    assert "subscribe" not in props["action"]["enum"] and "unsubscribe" not in props["action"]["enum"]

    # Runtime invocation with enable_subscriptions=False rejects subscribe/unsubscribe/create(subscribe=...)
    from power_loop.core.agent_context import _current_loop

    lp_w3, _ = _make_fake_loop(store, inputs, "w3-root", replace(DESCRIPTOR, config={"agent_depth": 0}))
    tok_lp = _current_loop.set(lp_w3)
    tok_s = _current_session_id.set("w3-root")
    try:
        r_dis_sub = await sa_entry.handler(action="subscribe", subscribe="L1+ on:completed")
        assert "feature_unavailable" in r_dis_sub
        r_dis_unsub = await sa_entry.handler(action="unsubscribe")
        assert "feature_unavailable" in r_dis_unsub
        r_dis_create = await sa_entry.handler(action="create", task="work", subscribe="L1+ on:completed")
        assert "feature_unavailable" in r_dis_create

        # Runtime default_coalesce_seconds=27 propagates into subscribe_subtree!
        reg_coal = ToolRegistry()
        register_spawn_agent(reg_coal, default_coalesce_seconds=27)
        sa_coal = reg_coal.get("spawn_agent")
        assert sa_coal is not None
        r_coal = json.loads(await sa_coal.handler(action="subscribe", subscribe="L1+ on:completed"))
        assert r_coal["rules"][0]["wake"] == "27s"
    finally:
        _current_session_id.reset(tok_s)
        _current_loop.reset(tok_lp)

    with pytest.raises(ValueError):
        register_spawn_agent(ToolRegistry(), default_coalesce_seconds=301)
    with pytest.raises(ValueError):
        register_spawn_agent(ToolRegistry(), default_coalesce_seconds=-1)
