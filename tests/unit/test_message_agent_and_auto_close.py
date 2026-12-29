"""Design 276 tests: ``message_agent`` delivery modes, smart blocking defaults,
``auto_close=true`` multi-turn survival & 5-condition atomic close, and cross-node
``work``-channel urgent steering.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import Any

import pytest

from power_loop import (
    MESSAGE_AGENT_DEFINITION,
    SPAWN_AGENT_DEFINITION,
    AgentLoopConfig,
    ExecutionEnvironment,
    InMemoryWakeTransport,
    InputRef,
    MemoryMessageTransport,
    RegistryRuntimeFactory,
    Runtime,
    create_default_tool_registry,
    get_tool_definitions,
    register_message_agent,
    register_spawn_agent,
)
from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.agent.runtime_store import RuntimeInputStore, now_ms
from power_loop.tools import DEFAULT_TOOL_HANDLERS
from power_loop.tools.registry import ToolRegistry

from .session_native_fixture import ACTOR, DESCRIPTOR


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _registry(*, with_timers: bool = False) -> ToolRegistry:
    reg = create_default_tool_registry(preset="core", bind=False)
    if with_timers:
        for defn in get_tool_definitions(include=["schedule_wakeup"]):
            reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)
    register_spawn_agent(reg, overwrite=True)
    register_message_agent(reg, overwrite=True)
    return reg


async def _wait_for_session(store, sid: str, predicate, *, timeout_s: float = 8.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        row = await store._db.fetchone(
            f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (sid,),
        )
        if row is not None and predicate(row):
            return row
        await asyncio.sleep(0.03)
    raise AssertionError(f"session {sid} did not satisfy predicate in {timeout_s}s")


def test_message_agent_schema_and_description_budget():
    assert MESSAGE_AGENT_DEFINITION.name == "message_agent"
    assert len(MESSAGE_AGENT_DEFINITION.description) <= 900, (
        f"MESSAGE_AGENT_DEFINITION.description too long: {len(MESSAGE_AGENT_DEFINITION.description)}"
    )
    props = MESSAGE_AGENT_DEFINITION.input_schema["properties"]
    assert props["delivery"]["enum"] == ["follow_up", "steer"]
    assert props["delivery"]["default"] == "follow_up"
    assert "urgent" not in props
    assert "continuation_mode" not in props
    assert "default_if_continuing" not in props
    assert "target_session_id" in props and "target" in props
    assert "auto_close" in SPAWN_AGENT_DEFINITION.input_schema["properties"]
    assert "[SYSTEM · AGENT_MESSAGE · 子 Agent 向上级发来消息]" in MESSAGE_AGENT_DEFINITION.description
    assert "[SYSTEM · AGENT_MESSAGE · 上级 Agent 发来回复/指令]" in MESSAGE_AGENT_DEFINITION.description


@pytest.mark.asyncio
async def test_auto_close_nonblocking_question_closes_with_rewake_quota_and_reopens_once(
    registry_store,
):
    """Design 291 core contract:
    1. Ephemeral child (auto_close=True) asks parent a question via non-blocking message_agent
       and finishes send #1 cleanly (no blocking Condition 4 suspension!).
    2. Child immediately auto-closes (lifecycle='closed', rewake_quota=1) and delivers AGENT_RESULT
       with unclosed_message_agent=true + rewake_remaining=1; child disappears from default list/tree
       but shows rewake_remaining=1 in list(include_closed=True) / status.
    3. Parent replies via message_agent(target_session_id=child_sid, delivery='steer') -> atomically
       consumes rewake_quota (1 -> 0) and reopens child (closed -> open) for send #2.
    4. Child finishes cleanly on send #2 without new unclosed messages -> closes permanently
       (rewake_quota=0), parent receives AGENT_RESULT without unclosed_message_agent."""
    store, _ = registry_store
    child_sid_box: list[str] = []
    parent_replied = [False]
    list_while_closed_revivable: list[dict[str, Any]] = []
    status_while_closed_revivable: list[dict[str, Any]] = []
    list_after_final_close: list[dict[str, Any]] = []
    list_with_closed: list[dict[str, Any]] = []
    parent_agent_results: list[str] = []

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

            if sid == "ac-parent":
                if "FINAL_BRIEF_READY" in user_texts:
                    if not any("FINAL_BRIEF_READY" in r for r in parent_agent_results):
                        parent_agent_results.append(last_user)
                    if "p-list-open" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[
                                _tc("p-list-open", "spawn_agent", {"action": "list"}),
                                _tc("p-list-all", "spawn_agent", {"action": "list", "include_closed": True}),
                            ],
                        )
                    list_after_final_close.append(json.loads(by_cid["p-list-open"]))
                    list_with_closed.append(json.loads(by_cid["p-list-all"]))
                    return LLMResponse(raw_text="PARENT_ALL_DONE")

                if "FIRST_TURN_DONE" in user_texts and not parent_replied[0]:
                    if not any("FIRST_TURN_DONE" in r for r in parent_agent_results):
                        parent_agent_results.append(last_user)
                    if "p-inspect" not in by_cid:
                        await _wait_for_session(
                            store, child_sid_box[0],
                            lambda r: (
                                r["execution_state"] == "idle"
                                and r["lifecycle"] == "closed"
                                and int(r["send_index"]) == 1
                            ),
                        )
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[
                                _tc("p-inspect", "spawn_agent", {"action": "list", "include_closed": True}),
                                _tc("p-status", "spawn_agent", {"action": "status", "sub_session": child_sid_box[0]}),
                            ],
                        )
                    if "p-reply" not in by_cid:
                        list_while_closed_revivable.append(json.loads(by_cid["p-inspect"]))
                        status_while_closed_revivable.append(json.loads(by_cid["p-status"]))
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("p-reply", "message_agent", {
                                "target_session_id": child_sid_box[0],
                                "kind": "reply",
                                "delivery": "steer",
                                "message": "USE_SCHEME_B",
                            })],
                        )
                    parent_replied[0] = True
                    return LLMResponse(raw_text="PARENT_REPLIED")

                if not child_sid_box and "p-spawn" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("p-spawn", "spawn_agent", {
                            "action": "create",
                            "name": "brief-scout",
                            "task": "research and write briefs/x.md",
                            "system_prompt": "ROLE:SCOUT",
                            "auto_close": True,
                        })],
                    )
                if not child_sid_box and "p-spawn" in by_cid:
                    rec = json.loads(by_cid["p-spawn"])
                    assert rec.get("auto_close") is True
                    child_sid_box.append(rec["session_id"])
                return LLMResponse(raw_text="PARENT_SPAWNED")

            if "ROLE:SCOUT" in sys_prompt:
                if "USE_SCHEME_B" in user_texts:
                    return LLMResponse(raw_text="FINAL_BRIEF_READY: briefs/x.md (Scheme B)")
                if "c-q" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("c-q", "message_agent", {
                            "target_session_id": "parent",
                            "kind": "question",
                            "message": "WHICH_SCHEME_A_OR_B",
                            "options": ["A", "B"],
                        })],
                    )
                q_out = json.loads(by_cid["c-q"])
                assert "continuation_mode" not in q_out
                assert q_out["delivery"] == "follow_up"
                return LLMResponse(raw_text="FIRST_TURN_DONE: waiting if you want to reply")

            return LLMResponse(raw_text="ok")

        async def close(self):
            pass

    factory = RegistryRuntimeFactory()
    model = _Model()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _registry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="ac-node", boot_id="ac-boot",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        parent = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "ac-parent"})
        r0 = await rt.client.send(parent, "start", message_id="m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not list_after_final_close:
            await asyncio.sleep(0.05)

        assert child_sid_box
        csid = child_sid_box[0]
        assert len(parent_agent_results) == 2
        # First AGENT_RESULT: auto_closed=true, unclosed_message_agent=true, rewake_remaining=1
        assert '"auto_closed": true' in parent_agent_results[0]
        assert '"unclosed_message_agent": true' in parent_agent_results[0]
        assert '"rewake_remaining": 1' in parent_agent_results[0]
        # Second AGENT_RESULT: clean completion without unclosed_message_agent
        assert '"auto_closed": true' in parent_agent_results[1]
        assert '"unclosed_message_agent"' not in parent_agent_results[1]
        assert "FINAL_BRIEF_READY" in parent_agent_results[1]

        # While closed with quota=1, include_closed list & status expose rewake_remaining=1
        assert list_while_closed_revivable
        assert list_while_closed_revivable[0]["children"][0]["rewake_remaining"] == 1
        assert status_while_closed_revivable[0]["rewake_remaining"] == 1
        assert status_while_closed_revivable[0]["lifecycle"] == "closed"

        # After clean send #2 completion, child is permanently closed (rewake_quota=0)
        crow = await store._db.fetchone(
            f"SELECT lifecycle,send_index,result_route_json FROM {store.t.sessions} WHERE session_id=?",
            (csid,),
        )
        assert crow["lifecycle"] == "closed" and int(crow["send_index"]) == 2
        route_final = json.loads(crow["result_route_json"])
        assert "rewake_quota" not in route_final
        assert list_after_final_close[0]["count"] == 0
        assert list_with_closed[0]["count"] == 1
        assert list_with_closed[0]["children"][0]["lifecycle"] == "closed"
        assert "rewake_remaining" not in list_with_closed[0]["children"][0]
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_auto_close_parent_ignores_unclosed_message_zero_list_pollution(registry_store):
    """Design 291 Scenario 2: child sends heads_up/question and finishes send #1; parent chooses
    not to reply -> child stays closed (rewake_quota=1) with zero active list pollution."""
    store, _ = registry_store
    child_sid_box: list[str] = []
    list_open_after: list[dict[str, Any]] = []
    parent_done = asyncio.Event()

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            msgs = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            by_cid = {
                str(m.get("tool_call_id") or ""): str(m.get("content") or "")
                for m in msgs
                if m.get("role") == "tool"
            }

            if sid == "sup-parent":
                if "FINISHED_WITHOUT_WAIT" in user_texts:
                    if "p-list" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("p-list", "spawn_agent", {"action": "list"})],
                        )
                    list_open_after.append(json.loads(by_cid["p-list"]))
                    parent_done.set()
                    return LLMResponse(raw_text="ACK_IGNORED")
                if not child_sid_box and "sp" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp", "spawn_agent", {
                            "action": "create", "task": "check", "system_prompt": "ROLE:SUP", "auto_close": True,
                        })],
                    )
                if not child_sid_box and "sp" in by_cid:
                    child_sid_box.append(json.loads(by_cid["sp"])["session_id"])
                return LLMResponse(raw_text="WAIT")

            if "q1" not in by_cid:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("q1", "message_agent", {
                        "target_session_id": "parent", "kind": "heads_up", "message": "fyi progress",
                    })],
                )
            return LLMResponse(raw_text="FINISHED_WITHOUT_WAIT")

        async def close(self):
            pass

    factory = RegistryRuntimeFactory()
    model = _Model()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _registry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="sup-node", boot_id="sup-boot",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        parent = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "sup-parent"})
        r0 = await rt.client.send(parent, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(parent_done.wait(), timeout=8.0)

        crow = await _wait_for_session(store, child_sid_box[0], lambda r: r["lifecycle"] == "closed")
        assert int(crow["send_index"]) == 1
        assert list_open_after and list_open_after[0]["count"] == 0
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_auto_close_preserves_failure_and_blocks_on_wake_zero_pending_and_clears_after_delivery_timer(
    registry_store,
):
    """Low-level _final_tx invariants:
    1. Failed auto_close child stays lifecycle='open' (never silently closed).
    2. wake=0 pending item (pending_count=1, wake_pending_count=0, next_state='idle') blocks auto_close
       across SQLite/PG/MySQL (verifying MySQL bit 6 parity).
    3. Clean completion of auto_close child cancels after_delivery=True timer (keep_after_delivery=False)
       and closes atomically."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await port.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "inv-parent"})
    ac_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "child_spec": {"name": "tmp", "auto_close": True}},
    )

    # 1) Failure preserves open lifecycle
    c_fail_in = InputRef(store.store_id, "inv-fail", "in-1")
    c_fail = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_fail_in, "result_kind": "agent_result"},
        options={"session_id": "inv-fail", "start_input": c_fail_in},
    )
    await port.accept(c_fail, "run", message_id="in-1", actor=ACTOR)
    bf = await port.claim(c_fail, node_id="n1", boot_id="b1")
    fin_f = await port.final(bf, status="failed", final_text="", error="boom", error_code="err")
    assert fin_f.auto_closed is False
    row_f = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", ("inv-fail",))
    assert row_f["lifecycle"] == "open"

    # 2) wake=0 pending item blocks auto_close (pending_count=1, wake_pending_count=0)
    c_w0_in = InputRef(store.store_id, "inv-w0", "in-w0")
    c_w0 = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_w0_in, "result_kind": "agent_result"},
        options={"session_id": "inv-w0", "start_input": c_w0_in},
    )
    await port.accept(c_w0, "run", message_id="in-w0", actor=ACTOR)
    bw0 = await port.claim(c_w0, node_id="n1", boot_id="b1")
    await port.accept(c_w0, "silent notice", message_id="in-w0-silent", actor=ACTOR, kind="system_notice", wake=False)
    fin_w0 = await port.final(bw0, status="completed", final_text="done")
    assert fin_w0.auto_closed is False
    row_w0 = await store._db.fetchone(f"SELECT lifecycle,pending_count FROM {store.t.sessions} WHERE session_id=?", ("inv-w0",))
    assert row_w0["lifecycle"] == "open" and int(row_w0["pending_count"]) == 1

    # 3) Clean completion with after_delivery=True timer cancels timer & closes atomically
    c_tmr_in = InputRef(store.store_id, "inv-tmr", "in-tmr")
    c_tmr = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_tmr_in, "result_kind": "agent_result"},
        options={"session_id": "inv-tmr", "start_input": c_tmr_in},
    )
    await port.accept(c_tmr, "run", message_id="in-tmr", actor=ACTOR)
    bt = await port.claim(c_tmr, node_id="n1", boot_id="b1")
    await store.create_timer(
        "inv-tmr", due_at=now_ms() + 60_000, note="post-delivery check", after_delivery=True,
    )
    async with store._db.transaction() as tx:
        srow = await tx.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", ("inv-tmr",))
        await port._mark_session_has_async_waits_tx(tx, srow, mark_timers=True)
    fin_t = await port.final(bt, status="completed", final_text="clean done")
    assert fin_t.auto_closed is True
    assert fin_t.close_descendants_hint is False
    row_t = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", ("inv-tmr",))
    assert row_t["lifecycle"] == "closed"
    assert await store.list_timers("inv-tmr") == []


@pytest.mark.asyncio
async def test_auto_close_l1_closes_idle_l2_descendants_before_parent_wakes(registry_store):
    """When an auto_close=True L1 child spawned an L2 child (auto_close=False) that already
    completed and sits open+idle, L1's clean completion triggers post-final descendant soft-close
    BEFORE parent wakes!"""
    store, _ = registry_store
    l1_sid_box: list[str] = []
    l2_sid_box: list[str] = []
    l2_lifecycle_when_parent_woke: list[str] = []
    done = asyncio.Event()

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            last_user = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")
            turn_tools = [
                str(m.get("content") or "")
                for m in msgs
                if m.get("role") == "tool"
            ]

            if sid == "l0-root":
                if "L1_FINISHED_WITH_L2" in last_user:
                    row2 = await store._db.fetchone(
                        f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?",
                        (l2_sid_box[0],),
                    )
                    l2_lifecycle_when_parent_woke.append(str(row2["lifecycle"]))
                    done.set()
                    return LLMResponse(raw_text="L0_DONE")
                if not turn_tools:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-l1", "spawn_agent", {
                            "action": "create", "name": "l1-temp", "task": "delegate l2",
                            "system_prompt": "ROLE:L1", "auto_close": True,
                        })],
                    )
                l1_sid_box.append(json.loads(turn_tools[0])["session_id"])
                return LLMResponse(raw_text="L0_WAIT")

            if "ROLE:L1" in sys_prompt:
                if "L2_DONE" in last_user:
                    return LLMResponse(raw_text="L1_FINISHED_WITH_L2")
                if not turn_tools:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-l2", "spawn_agent", {
                            "action": "create", "name": "l2-leaf", "task": "leaf",
                            "system_prompt": "ROLE:L2", "auto_close": False,
                        })],
                    )
                l2_sid_box.append(json.loads(turn_tools[0])["session_id"])
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("pt-l1", "pass_turn", {"reason": "wait l2"})],
                )

            return LLMResponse(raw_text="L2_DONE")

        async def close(self):
            pass

    factory = RegistryRuntimeFactory()
    model = _Model()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _registry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="desc-node", boot_id="desc-boot",
        capacity=6, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        l0 = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "l0-root"})
        r0 = await rt.client.send(l0, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(done.wait(), timeout=8.0)

        assert l2_lifecycle_when_parent_woke == ["closed"]
        row1 = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", (l1_sid_box[0],))
        assert row1["lifecycle"] == "closed"
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_urgent_running_steer_routes_to_work_channel_and_notifies_owning_worker(registry_store):
    """P0-1 verification: RuntimeClient.send(priority='urgent') against a running session
    publishes ONLY on 'work' channel with reason='urgent_running' (not 'activation'),
    sets urgent_hint on owning worker, and does NOT enqueue _pending on non-owning worker."""
    store, _ = registry_store
    transport = MemoryMessageTransport()
    wake_tp = InMemoryWakeTransport()
    published_packets: list[Any] = []
    orig_publish = transport.publish

    async def spy_publish(packet):
        published_packets.append(packet)
        return await orig_publish(packet)

    transport.publish = spy_publish  # type: ignore[method-assign]

    gate = asyncio.Event()
    entered = asyncio.Event()

    class _SlowModel:
        async def complete(self, request, **_kwargs):
            entered.set()
            await asyncio.wait_for(gate.wait(), timeout=6.0)
            return LLMResponse(raw_text="done")

        async def close(self):
            pass

    factory = RegistryRuntimeFactory()
    model = _SlowModel()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, ToolRegistry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="steer-node", boot_id="steer-boot",
        capacity=2, transport=transport, wake_transport=wake_tp,
        recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        t = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "steer-s1"})
        r1 = await rt.client.send(t, "first", message_id="m1", actor=ACTOR)
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        published_packets.clear()
        wake_tp.published_wakes.clear()

        # Send urgent steer while steer-s1 is running (activate=False)!
        await rt.client.send(t, "urgent pivot", message_id="m2", actor=ACTOR, priority="urgent")
        assert rt.worker._active["steer-s1"].urgent_hint is True
        work_pkts = [p for p in published_packets if p.channel == "work"]
        act_pkts = [p for p in published_packets if p.channel == "activation"]
        assert work_pkts and work_pkts[-1].payload.get("reason") == "urgent_running"
        assert not act_pkts
        assert ("steer-s1", "urgent_running") in list(wake_tp.published_wakes)

        # Sending urgent_running for an unowned session must NOT enqueue _pending!
        rt.worker._pending.clear()
        await wake_tp.publish_wake("some-other-node-sid", reason="urgent_running")
        assert "some-other-node-sid" not in rt.worker._pending

        # Drain m2's async transport packet before testing P2-1 wake=False
        await asyncio.sleep(0.05)
        # P2-1: wake=False with priority='urgent' must NOT emit urgent_running or set urgent_hint!
        rt.worker._active["steer-s1"].urgent_hint = False
        published_packets.clear()
        wake_tp.published_wakes.clear()
        await rt.client.send(
            t, "silent urgent", message_id="m3-nowake", actor=ACTOR,
            priority="urgent", kind="system_notice", wake=False,
        )
        await asyncio.sleep(0.05)
        assert rt.worker._active["steer-s1"].urgent_hint is False
        assert not published_packets
        assert not list(wake_tp.published_wakes)

        gate.set()
        await rt.client.wait(r1.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
    finally:
        gate.set()
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_gate1_suspended_drain_does_not_emit_false_auto_closed(registry_store):
    """Gate-1 P1-1: an auto_close=True child suspended with inflight='drain' MUST NOT emit
    auto_closed=True to its parent or destroy after_delivery timers."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await port.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "susp-parent"})
    ac_desc = replace(
        DESCRIPTOR,
        config={**dict(DESCRIPTOR.config), "agent_depth": 1, "child_spec": {"name": "tmp", "auto_close": True}},
    )
    c_in = InputRef(store.store_id, "susp-child", "in-s1")
    child = await port.create_session(
        ac_desc, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_in, "result_kind": "agent_result"},
        options={"session_id": "susp-child", "start_input": c_in},
    )
    await port.accept(child, "work", message_id="in-s1", actor=ACTOR)
    batch = await port.claim(child, node_id="n1", boot_id="b1")
    await store.create_timer("susp-child", due_at=now_ms() + 60_000, note="keep-me", after_delivery=True)
    async with store._db.transaction() as tx:
        srow = await tx.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", ("susp-child",))
        await port._mark_session_has_async_waits_tx(tx, srow, mark_timers=True)

    # Suspend with inflight="drain" while child is running (cancel_seq unchanged, lifecycle='suspended')!
    await port.set_lifecycle(child, "suspended", actor=ACTOR, inflight="drain")
    fin = await port.final(batch, status="completed", final_text="finished while suspended")
    assert fin.auto_closed is False
    crow = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", ("susp-child",))
    assert crow["lifecycle"] == "suspended"
    # Parent inbox MUST NOT carry "auto_closed":true!
    qrow = await store._db.fetchone(
        f"SELECT content_json FROM {store.t.follow_up_queue} WHERE session_id=? ORDER BY id DESC LIMIT 1",
        ("susp-parent",),
    )
    assert qrow is not None and "auto_closed" not in str(qrow["content_json"])
    # after_delivery=True timer survived because will_auto_close was False!
    assert len(await store.list_timers("susp-child")) == 1


@pytest.mark.asyncio
async def test_gate1_failed_message_agent_compensates_outbound_stamp_without_wiping_prior_success(
    registry_store,
):
    """Design 291 P2-R2-1:
    1. If a child's ONLY message_agent(parent) fails with RuntimeRequestError (e.g. parent_wake_hook),
       the pre-delivery last_outbound_msg_seq/id stamp is compensated so child closes cleanly with
       rewake_quota=0 and NO unclosed_message_agent notice.
    2. If an earlier message_agent(parent) succeeded in the same send and a second one fails,
       compensation restores the prior successful stamp (does NOT erase it)."""
    store, _ = registry_store
    from power_loop import MessageParentHookContext, RuntimeRequestError

    child_sid_box: list[str] = []
    child_done_s1 = asyncio.Event()

    async def _fail_on_marker(hctx: MessageParentHookContext) -> dict[str, Any] | None:
        if "FAIL_DELIVERY" in hctx.envelope_text:
            raise RuntimeRequestError("capacity_exceeded", "simulated hook failure")
        return None

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            by_cid = {str(m.get("tool_call_id") or ""): str(m.get("content") or "") for m in msgs if m.get("role") == "tool"}

            if sid == "p12-parent":
                if "sp" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("sp", "spawn_agent", {
                                "action": "create", "task": "only-fail", "system_prompt": "ROLE:P12_FAIL_ONLY", "auto_close": True,
                            }),
                            _tc("sp2", "spawn_agent", {
                                "action": "create", "task": "ok-then-fail", "system_prompt": "ROLE:P12_OK_THEN_FAIL", "auto_close": True,
                            }),
                        ],
                    )
                if not child_sid_box:
                    child_sid_box.append(json.loads(by_cid["sp"])["session_id"])
                    child_sid_box.append(json.loads(by_cid["sp2"])["session_id"])
                return LLMResponse(raw_text="WAIT")

            if "ROLE:P12_FAIL_ONLY" in sys_prompt:
                if "f1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("f1", "message_agent", {
                            "target_session_id": "parent", "kind": "question", "message": "FAIL_DELIVERY",
                        })],
                    )
                assert by_cid["f1"].startswith("Error:")
                return LLMResponse(raw_text="FAIL_ONLY_DONE")

            if "ROLE:P12_OK_THEN_FAIL" in sys_prompt:
                if "ok1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("ok1", "message_agent", {
                            "target_session_id": "parent", "kind": "question", "message": "OK_FIRST",
                        })],
                    )
                if "f2" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("f2", "message_agent", {
                            "target_session_id": "parent", "kind": "heads_up", "message": "FAIL_DELIVERY",
                        })],
                    )
                assert by_cid["f2"].startswith("Error:")
                child_done_s1.set()
                return LLMResponse(raw_text="OK_THEN_FAIL_DONE")
            return LLMResponse(raw_text="ok")

        async def close(self):
            pass

    factory = RegistryRuntimeFactory()
    model = _Model()

    async def _build(_d, _c):
        reg = create_default_tool_registry(preset="core", bind=False)
        register_spawn_agent(reg, overwrite=True)
        register_message_agent(reg, overwrite=True, parent_wake_hook=_fail_on_marker)
        return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="p12-n", boot_id="p12-b",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        parent = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "p12-parent"})
        r0 = await rt.client.send(parent, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(child_done_s1.wait(), timeout=6.0)
        c1 = await _wait_for_session(
            store, child_sid_box[0],
            lambda r: r["execution_state"] == "idle" and r["lifecycle"] == "closed",
        )
        c2 = await _wait_for_session(
            store, child_sid_box[1],
            lambda r: r["execution_state"] == "idle" and r["lifecycle"] == "closed",
        )
        # c1 had ONLY a failed message_agent -> compensated cleanly -> rewake_quota NOT granted!
        r1 = json.loads(c1["result_route_json"])
        assert "rewake_quota" not in r1 and "last_outbound_msg_seq" not in r1
        # c2 had a prior successful message_agent + a second failed one -> prior stamp preserved -> rewake_quota == 1!
        r2 = json.loads(c2["result_route_json"])
        assert r2.get("rewake_quota") == 1
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_gate1_shallow_copy_isolation_and_validation_and_definition_override(registry_store, tmp_path):
    """Gate-1 P2-3:
    1. Invalid delivery / non-bool auto_close return clean Error strings.
    2. definition_lookup + auto_close=True merges cleanly through merge_resolved_definition.
    3. background_run and workflow spawned by an auto_close=True child do NOT inherit auto_close
       in _final_tx or tree/status metadata."""
    store, _ = registry_store
    from power_loop import ResolvedAgentDefinition
    from power_loop.contracts.tools import ToolDefinition
    from power_loop.runtime.pricing import Free
    from power_loop.workflow.facade import register_workflow_tool

    tool_errors: dict[str, str] = {}
    tree_snapshot: list[dict[str, Any]] = []
    bg_sid_box: list[str] = []
    def_child_sid: list[str] = []
    done = asyncio.Event()

    async def fast_bg():
        return "bg-done"

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            by_cid = {str(m.get("tool_call_id") or ""): str(m.get("content") or "") for m in msgs if m.get("role") == "tool"}

            if sid == "iso-parent":
                if "ISO_CHILD_DONE" in user_texts:
                    done.set()
                    return LLMResponse(raw_text="ALL_OK")
                if "bad-ac" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("bad-ac", "spawn_agent", {"action": "create", "task": "x", "auto_close": "true"}),
                            _tc("bad-del", "message_agent", {"target": "parent", "delivery": "urgent", "message": "x"}),
                            _tc("sp-def", "spawn_agent", {
                                "action": "create", "definition": "ephemeral-spec", "task": "run bg", "auto_close": True,
                            }),
                        ],
                    )
                tool_errors["bad-ac"] = by_cid["bad-ac"]
                tool_errors["bad-del"] = by_cid["bad-del"]
                rec = json.loads(by_cid["sp-def"])
                assert rec.get("auto_close") is True
                def_child_sid.append(rec["session_id"])
                return LLMResponse(raw_text="WAITING")

            if "SPEC_PROMPT" in sys_prompt:
                if "bg-done" in user_texts and "tree-chk" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("tree-chk", "spawn_agent", {"action": "tree"})],
                    )
                if "tree-chk" in by_cid:
                    tree_snapshot.append(json.loads(by_cid["tree-chk"]))
                    return LLMResponse(raw_text="ISO_CHILD_DONE")
                if "mk-bg" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("mk-bg", "background_run", {"action": "tool", "tool": "fast_bg", "args": {}})],
                    )
                bg_sid_box.append(json.loads(by_cid["mk-bg"])["session_id"])
                return LLMResponse(raw_text="", tool_calls=[_tc("pt", "pass_turn", {"reason": "wait bg"})])

            return LLMResponse(raw_text="leaf-ok")

        async def close(self):
            pass

    def _lookup(ctx):
        assert ctx.definition == "ephemeral-spec"
        return ResolvedAgentDefinition(
            name="ephemeral-spec",
            system_prompt="SPEC_PROMPT",
            max_rounds=10,
        )

    factory = RegistryRuntimeFactory()
    model = _Model()

    async def _build(_d, _c):
        reg = create_default_tool_registry(preset="core", workspace_dir=str(tmp_path), bind=False)
        for defn in get_tool_definitions(include=["background_run"]):
            reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)
        register_spawn_agent(reg, overwrite=True, definition_lookup=_lookup)
        register_message_agent(reg, overwrite=True)
        register_workflow_tool(reg, overwrite=True)
        reg.register(
            ToolDefinition(name="fast_bg", description="bg", input_schema={"type": "object"}, pricing=Free("read"), async_capable=True),
            fast_bg,
            overwrite=True,
        )
        return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="iso-n", boot_id="iso-b",
        capacity=6, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        parent = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "iso-parent"})
        r0 = await rt.client.send(parent, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(done.wait(), timeout=8.0)

        assert tool_errors["bad-ac"].startswith("Error:") and "auto_close" in tool_errors["bad-ac"]
        assert tool_errors["bad-del"].startswith("Error:") and "delivery" in tool_errors["bad-del"]
        assert tree_snapshot
        bg_nodes = [c for c in tree_snapshot[0].get("children", []) if c["kind"] == "background"]
        assert len(bg_nodes) == 1
        # background child MUST NOT inherit auto_close metadata or auto-close itself!
        assert "auto_close" not in bg_nodes[0]
        assert bg_nodes[0]["lifecycle"] == "open"
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_gate1_two_worker_cross_node_work_channel_steer(registry_store):
    """Gate-1 P2-3: True two-worker shared MemoryMessageTransport test proving Worker A's
    priority='urgent' send to a running session owned by Worker B triggers Worker B's
    _listen -> notify_urgent via 'work' channel WITHOUT enqueueing _pending on Worker A."""
    store, connect = registry_store
    store_b = await connect()
    from power_loop import TransportCapabilities

    class _SharedMemoryTransport(MemoryMessageTransport):
        @property
        def capabilities(self) -> TransportCapabilities:
            return replace(super().capabilities, scope="shared")

        async def publish(self, packet):
            # Broadcast activation in this heterogeneous two-node test (Node A has
            # can_execute=False, Node B has can_execute=True and recovery_interval_s=None),
            # avoiding a 50/50 set-order round-robin miss when Node A is picked first.
            if packet.channel == "activation":
                from power_loop import PublishReceipt

                accepted = True
                for sub in tuple(self._subscriptions):
                    if sub.matches(packet):
                        accepted = sub.offer(packet) and accepted
                return PublishReceipt(accepted)
            return await super().publish(packet)

    transport = _SharedMemoryTransport()
    gate = asyncio.Event()
    entered_b = asyncio.Event()

    class _SlowB:
        async def complete(self, request, **_kwargs):
            entered_b.set()
            await asyncio.wait_for(gate.wait(), timeout=6.0)
            return LLMResponse(raw_text="done-b")

        async def close(self):
            pass

    fac_a = RegistryRuntimeFactory()
    fac_b = RegistryRuntimeFactory()
    model_b = _SlowB()

    async def _build(_d, _c):
        return ExecutionEnvironment(model_b, ToolRegistry(), AgentLoopConfig(context_budget_tokens=10**9))

    fac_a.register(DESCRIPTOR.definition_ref, _build, can_execute=lambda _d: False)
    fac_b.register(DESCRIPTOR.definition_ref, _build, can_execute=lambda _d: True)

    rt_a = Runtime(
        store=store, factory=fac_a, node_id="node-a", boot_id="boot-a",
        capacity=2, transport=transport, recovery_interval_s=None, timers_enabled=False,
        shared_execution=True,
    )
    rt_b = Runtime(
        store=store_b, factory=fac_b, node_id="node-b", boot_id="boot-b",
        capacity=2, transport=transport, recovery_interval_s=None, timers_enabled=False,
        shared_execution=True,
    )
    await rt_a.worker.start()
    await rt_b.worker.start()
    try:
        # Idle urgent send from Node A -> wakes Node B via 'activation'
        t = await rt_a.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "xnode-s1"})
        r1 = await rt_a.client.send(t, "start on B", message_id="xm1", actor=ACTOR, priority="urgent")
        await asyncio.wait_for(entered_b.wait(), timeout=6.0)
        assert "xnode-s1" in rt_b.worker._active
        rt_b.worker._active["xnode-s1"].urgent_hint = False
        rt_a.worker._pending.clear()

        # Now send urgent steer from Node A while xnode-s1 is RUNNING on Node B!
        await rt_a.client.send(t, "steer from A", message_id="xm2", actor=ACTOR, priority="urgent")
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not rt_b.worker._active["xnode-s1"].urgent_hint:
            await asyncio.sleep(0.02)
        assert rt_b.worker._active["xnode-s1"].urgent_hint is True
        # Non-owning Node A did NOT enqueue xnode-s1 into _pending on urgent_running!
        assert "xnode-s1" not in rt_a.worker._pending

        gate.set()
        res = await rt_a.client.wait(r1.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert res.status == "completed"
    finally:
        gate.set()
        await rt_b.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt_a.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt_b.client.aclose()
        await rt_a.client.aclose()
        await transport.aclose()


@pytest.mark.asyncio
async def test_message_agent_steer_preempts_multi_tool_batch_while_follow_up_preserves_batch(
    registry_store,
):
    """Dedicated E2E test for message_agent delivery='steer' vs delivery='follow_up':
    - Sub-case A (delivery='steer'): while child is in tool 1 of a 3-tool batch [gate_tool, step_b, step_c],
      parent sends message_agent(delivery='steer') -> gate_tool finishes intact, step_b and step_c are
      SKIPPED, and child's immediate next round receives the steer envelope!
    - Sub-case B (delivery='follow_up'): same 3-tool batch while parent sends message_agent(delivery='follow_up')
      -> ALL 3 tools execute cleanly without interruption, and follow_up is absorbed at the next boundary!"""
    store, _ = registry_store
    from power_loop.contracts.tools import ToolDefinition
    from power_loop.runtime.pricing import Free

    async def _run_case(delivery: str, prefix: str) -> tuple[list[str], list[str]]:
        executed: list[str] = []
        child_seen_after: list[str] = []
        tool1_entered = asyncio.Event()
        parent_sent = asyncio.Event()
        child_sid_box: list[str] = []
        case_done = asyncio.Event()

        async def gate_tool() -> str:
            executed.append("gate_tool")
            tool1_entered.set()
            await asyncio.wait_for(parent_sent.wait(), timeout=6.0)
            return "gate_ok"

        async def step_b() -> str:
            executed.append("step_b")
            return "b_ok"

        async def step_c() -> str:
            executed.append("step_c")
            return "c_ok"

        class _BatchModel:
            async def complete(self, request, **_kwargs):
                from power_loop.core.execution_context import get_execution_context

                sid = get_execution_context().session_id
                sys_prompt = request.system_prompt or ""
                msgs = [m for m in request.messages if isinstance(m, dict)]
                user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
                by_cid = {
                    str(m.get("tool_call_id") or ""): str(m.get("content") or "")
                    for m in msgs
                    if m.get("role") == "tool"
                }

                if sid == f"{prefix}-parent":
                    if "CHILD_CASE_DONE" in user_texts:
                        case_done.set()
                        return LLMResponse(raw_text="P_DONE")
                    if "p-spawn" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("p-spawn", "spawn_agent", {
                                "action": "create", "name": f"{prefix}-child",
                                "task": "run 3-tool batch", "system_prompt": f"ROLE:{prefix}",
                            })],
                        )
                    if "p-msg" not in by_cid:
                        child_sid_box.append(json.loads(by_cid["p-spawn"])["session_id"])
                        await asyncio.wait_for(tool1_entered.wait(), timeout=6.0)
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("p-msg", "message_agent", {
                                "target": child_sid_box[0],
                                "kind": "instruction",
                                "delivery": delivery,
                                "message": f"MSG_{delivery.upper()}",
                            })],
                        )
                    parent_sent.set()
                    return LLMResponse(raw_text="P_SENT")

                if f"ROLE:{prefix}" in sys_prompt:
                    if f"MSG_{delivery.upper()}" in user_texts:
                        child_seen_after.append(user_texts)
                        return LLMResponse(raw_text="CHILD_CASE_DONE")
                    if "t1" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[
                                _tc("t1", "gate_tool", {}),
                                _tc("t2", "step_b", {}),
                                _tc("t3", "step_c", {}),
                            ],
                        )
                    return LLMResponse(raw_text="CHILD_CASE_DONE")

                return LLMResponse(raw_text="ok")

            async def close(self):
                pass

        model = _BatchModel()
        factory = RegistryRuntimeFactory()

        async def _build(_d, _c):
            reg = _registry()
            for tname, fn in (("gate_tool", gate_tool), ("step_b", step_b), ("step_c", step_c)):
                reg.register(
                    ToolDefinition(
                        name=tname, description=tname, input_schema={"type": "object"},
                        pricing=Free("test"),
                    ),
                    fn,
                    overwrite=True,
                )
            return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

        factory.register(DESCRIPTOR.definition_ref, _build)
        rt = Runtime(
            store=store, factory=factory, node_id=f"{prefix}-n", boot_id=f"{prefix}-b",
            capacity=4, recovery_interval_s=None, timers_enabled=False,
        )
        await rt.worker.start()
        try:
            parent = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": f"{prefix}-parent"})
            r0 = await rt.client.send(parent, "go", message_id=f"{prefix}-m0", actor=ACTOR)
            await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
            await asyncio.wait_for(case_done.wait(), timeout=8.0)
            return executed, child_seen_after
        finally:
            parent_sent.set()
            tool1_entered.set()
            await rt.worker.shutdown(timeout_s=3, cancel_running=True)
            await rt.client.aclose()
            await rt.transport.aclose()

    steer_exec, steer_seen = await _run_case("steer", "st")
    assert steer_exec == ["gate_tool"], f"steer must skip unstarted step_b/step_c, got {steer_exec}"
    assert steer_seen and "- delivery: steer" in steer_seen[0] and "MSG_STEER" in steer_seen[0]

    fup_exec, fup_seen = await _run_case("follow_up", "fu")
    assert fup_exec == ["gate_tool", "step_b", "step_c"], f"follow_up must preserve all 3 tools, got {fup_exec}"
    assert fup_seen and "- delivery: follow_up" in fup_seen[0] and "MSG_FOLLOW_UP" in fup_seen[0]


@pytest.mark.asyncio
async def test_auto_close_three_turn_dialog_writes_workspace_file_and_rejects_post_close_message(
    registry_store, tmp_path,
):
    """Design 291 Scenario 4 (multi-round relay): 3-send auto_close=True ephemeral child:
    - Send 1: asks question #1 -> auto-closes with rewake_quota=1
    - Send 2: parent replies (follow_up) -> reopens (1->0) -> child asks conflict #2 -> auto-closes
      with refreshed rewake_quota=1
    - Send 3: parent replies (steer) -> reopens (1->0) -> child writes briefs/report.md and finishes
      cleanly without new unclosed message_agent -> permanently closes (rewake_quota=0, vanished
      from default list/tree, briefs/report.md intact)
      -> parent's subsequent message_agent(target_session_id=child_sid) cleanly returns session_closed Error!"""
    store, _ = registry_store
    child_sid_box: list[str] = []
    replied_round_1 = [False]
    replied_round_2 = [False]
    mid_round_statuses: list[dict[str, Any]] = []
    post_close_err: list[str] = []
    tree_after: list[dict[str, Any]] = []
    parent_done = asyncio.Event()

    class _ThreeTurnModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            by_cid = {
                str(m.get("tool_call_id") or ""): str(m.get("content") or "")
                for m in msgs
                if m.get("role") == "tool"
            }

            if sid == "t3-parent":
                if not child_sid_box and "p-sp" in by_cid:
                    child_sid_box.append(json.loads(by_cid["p-sp"])["session_id"])
                if "REPORT_DELIVERED" in user_texts:
                    if "p-post-tree" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[
                                _tc("p-post-tree", "spawn_agent", {"action": "tree"}),
                                _tc("p-post-msg", "message_agent", {
                                    "target_session_id": child_sid_box[0],
                                    "kind": "instruction",
                                    "message": "one more thing after auto_close",
                                }),
                            ],
                        )
                    tree_after.append(json.loads(by_cid["p-post-tree"]))
                    post_close_err.append(by_cid["p-post-msg"])
                    parent_done.set()
                    return LLMResponse(raw_text="P_COMPLETE")
                if "CONFLICT_ROUND_2" in user_texts and not replied_round_2[0]:
                    if "p-st-2" not in by_cid:
                        await _wait_for_session(
                            store,
                            child_sid_box[0],
                            lambda r: (
                                r["execution_state"] == "idle"
                                and r["lifecycle"] == "closed"
                                and int(r["send_index"]) == 2
                            ),
                        )
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("p-st-2", "spawn_agent", {
                                "action": "status", "sub_session": child_sid_box[0],
                            })],
                        )
                    mid_round_statuses.append(json.loads(by_cid["p-st-2"]))
                    replied_round_2[0] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("p-rep-2", "message_agent", {
                            "target_session_id": child_sid_box[0], "kind": "reply",
                            "delivery": "steer", "message": "DECISION_2_GO_AHEAD",
                        })],
                    )
                if "QUESTION_ROUND_1" in user_texts and not replied_round_1[0]:
                    if "p-st-1" not in by_cid:
                        await _wait_for_session(
                            store,
                            child_sid_box[0],
                            lambda r: (
                                r["execution_state"] == "idle"
                                and r["lifecycle"] == "closed"
                                and int(r["send_index"]) == 1
                            ),
                        )
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("p-st-1", "spawn_agent", {
                                "action": "status", "sub_session": child_sid_box[0],
                            })],
                        )
                    mid_round_statuses.append(json.loads(by_cid["p-st-1"]))
                    replied_round_1[0] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("p-rep-1", "message_agent", {
                            "target_session_id": child_sid_box[0], "kind": "reply",
                            "delivery": "follow_up", "message": "ANSWER_1_CONFIRMED",
                        })],
                    )
                if not child_sid_box and "p-sp" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("p-sp", "spawn_agent", {
                            "action": "create", "name": "three-turn-scout",
                            "task": "clarify twice then write briefs/report.md",
                            "system_prompt": "ROLE:T3_SCOUT", "auto_close": True,
                        })],
                    )
                return LLMResponse(raw_text="P_WAIT")

            if "ROLE:T3_SCOUT" in sys_prompt:
                if "DECISION_2_GO_AHEAD" in user_texts:
                    if "c-write" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("c-write", "write_file", {
                                "path": "briefs/report.md",
                                "content": "# Scout Report\nConfirmed via 2 rounds of Q&A.\n",
                            })],
                        )
                    return LLMResponse(raw_text="REPORT_DELIVERED: briefs/report.md")
                if "ANSWER_1_CONFIRMED" in user_texts:
                    if "c-q2" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("c-q2", "message_agent", {
                                "target_session_id": "parent", "kind": "conflict",
                                "message": "CONFLICT_ROUND_2",
                            })],
                        )
                    return LLMResponse(raw_text="ROUND_2_AWAITING_IF_REPLIED")
                if "c-q1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("c-q1", "message_agent", {
                            "target_session_id": "parent", "kind": "question", "message": "QUESTION_ROUND_1",
                        })],
                    )
                return LLMResponse(raw_text="ROUND_1_AWAITING_IF_REPLIED")

            return LLMResponse(raw_text="ok")

        async def close(self):
            pass

    model = _ThreeTurnModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        from power_loop.runtime.env import RuntimeEnv

        reg = create_default_tool_registry(preset="core", workspace_dir=str(tmp_path), bind=False)
        for defn in get_tool_definitions(include=["write_file"]):
            reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)
        register_spawn_agent(reg, overwrite=True)
        register_message_agent(reg, overwrite=True)
        return ExecutionEnvironment(
            model,
            reg,
            AgentLoopConfig(context_budget_tokens=10**9),
            runtime_env=RuntimeEnv(workspace_dir=tmp_path, home_dir=tmp_path),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="t3-n", boot_id="t3-b",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        parent_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "max_rounds": 12})
        parent = await rt.client.create_session(parent_desc, actor=ACTOR, options={"session_id": "t3-parent"})
        r0 = await rt.client.send(parent, "start 3-turn flow", message_id="t3-m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(parent_done.wait(), timeout=8.0)

        assert len(mid_round_statuses) == 2
        for st in mid_round_statuses:
            assert st["lifecycle"] == "closed"
            assert st["rewake_remaining"] == 1
            assert st["auto_close"] is True
        crow = await store._db.fetchone(
            f"SELECT lifecycle,send_index,result_route_json FROM {store.t.sessions} WHERE session_id=?",
            (child_sid_box[0],),
        )
        assert crow["lifecycle"] == "closed" and int(crow["send_index"]) == 3
        assert "rewake_quota" not in json.loads(crow["result_route_json"])
        assert tree_after and tree_after[0]["children"] == []
        assert post_close_err and post_close_err[0].startswith("Error:") and "session_closed" in post_close_err[0]
        report_file = tmp_path / "briefs" / "report.md"
        assert report_file.exists() and "Confirmed via 2 rounds of Q&A" in report_file.read_text()
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


@pytest.mark.asyncio
async def test_auto_close_child_with_sub_workflow_isolates_during_run_and_closes_descendants_on_finish(
    registry_store, tmp_path,
):
    """Dedicated E2E test: an auto_close=True L1 child launches a nested workflow (driver + leaf node).
    - During workflow execution, neither workflow_driver nor workflow_node inherits auto_close.
    - When L1 completes cleanly on send #2, L1 AND its finished workflow_driver/workflow_node
      descendants are all closed BEFORE parent wakes!"""
    store, _ = registry_store
    from power_loop.workflow.facade import register_workflow_tool

    l1_sid_box: list[str] = []
    wf_tree_during: list[dict[str, Any]] = []
    descendant_states_on_parent_wake: list[tuple[str, str]] = []
    parent_done = asyncio.Event()

    class _WfAutoCloseModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            sys_prompt = request.system_prompt or ""
            msgs = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
            by_cid = {
                str(m.get("tool_call_id") or ""): str(m.get("content") or "")
                for m in msgs
                if m.get("role") == "tool"
            }

            if sid == "wfac-l0":
                if "L1_WF_COMPLETE" in user_texts:
                    rows = await store._db.fetchall(
                        f"SELECT session_kind,lifecycle FROM {store.t.sessions} "
                        "WHERE session_id<>? ORDER BY depth ASC, session_id ASC",
                        ("wfac-l0",),
                    )
                    descendant_states_on_parent_wake.extend(
                        (str(r["session_kind"]), str(r["lifecycle"])) for r in rows
                    )
                    parent_done.set()
                    return LLMResponse(raw_text="L0_DONE")
                if "sp-l1" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-l1", "spawn_agent", {
                            "action": "create", "name": "l1-wf-temp", "task": "run sub workflow",
                            "system_prompt": "ROLE:L1_WF", "auto_close": True,
                        })],
                    )
                l1_sid_box.append(json.loads(by_cid["sp-l1"])["session_id"])
                return LLMResponse(raw_text="L0_WAIT")

            if "ROLE:L1_WF" in sys_prompt:
                if "LEAF_WF_OUTPUT" in user_texts:
                    if "l1-tree" not in by_cid:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("l1-tree", "spawn_agent", {"action": "tree"})],
                        )
                    wf_tree_during.append(json.loads(by_cid["l1-tree"]))
                    return LLMResponse(raw_text="L1_WF_COMPLETE")
                if "mk-wf" not in by_cid:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("mk-wf", "workflow", {
                            "action": "create",
                            "spec": {
                                "name": "mini-wf",
                                "root": {
                                    "type": "agent", "id": "leaf1", "input": "produce leaf output",
                                    "spec": {
                                        "name": "leaf1", "system_prompt": "ROLE:WF_LEAF",
                                        "tools": [], "max_rounds": 2,
                                    },
                                },
                            },
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("pt-wf", "pass_turn", {"reason": "await sub-workflow"})],
                )

            return LLMResponse(raw_text="LEAF_WF_OUTPUT")

        async def close(self):
            pass

    model = _WfAutoCloseModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        reg = create_default_tool_registry(preset="core", workspace_dir=str(tmp_path), bind=False)
        register_spawn_agent(reg, overwrite=True)
        register_message_agent(reg, overwrite=True)
        register_workflow_tool(reg, overwrite=True)
        return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="wfac-n", boot_id="wfac-b",
        capacity=6, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        l0 = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "wfac-l0"})
        r0 = await rt.client.send(l0, "go", message_id="wfac-m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(parent_done.wait(), timeout=10.0)

        assert wf_tree_during
        # Neither workflow_driver nor workflow_node inherited auto_close during run,
        # and BOTH must actually be present & open in the live (include_closed=False) tree!
        seen_kinds: set[str] = set()

        def _walk(nodes):
            for n in nodes:
                kind = str(n.get("kind") or "")
                seen_kinds.add(kind)
                if kind in ("workflow", "workflow_node"):
                    assert "auto_close" not in n
                    assert n.get("lifecycle") == "open"
                _walk(n.get("children", []))

        _walk(wf_tree_during[0].get("children", []))
        assert seen_kinds >= {"workflow", "workflow_node"}, seen_kinds

        # Once L1 finished cleanly, L1 + workflow_driver + workflow_node are ALL closed before parent woke!
        assert len(descendant_states_on_parent_wake) >= 3
        assert {k for k, _lc in descendant_states_on_parent_wake} >= {"agent", "workflow_driver"}
        assert all(lc == "closed" for _k, lc in descendant_states_on_parent_wake), descendant_states_on_parent_wake
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()
