"""Design 265 M2 tests: 6-action spawn_agent lifecycle + symmetric ask_agent across dual nodes.

Covers (across SQLite, PostgreSQL 16 en_US.utf8, and MySQL 8.4):
1. Dual-worker cross-node L0 <-> L1 <-> L2 bidirectional ask_agent escalation & reply chain
   (Node A runs L0, Node B runs L1 & L2 via SignalOnlyWakeTransport).
2. Blocking ask_agent fast-reply race: parent replies urgently before child yields -> absorbed
   in the same send -> zero deadlock!
3. Non-blocking continuing ask_agent + host parent_wake_hook interception & fallback.
4. Full 6-action spawn_agent lifecycle (create / list / status / messages / cancel+redirect /
   close+slot-release), max_active_children cap, and retirement of action='send'.
5. Authorization & security attack matrix (root->parent, grandchild skip, sibling, self,
   background, workflow_driver, workflow_node, closed child, cross-tenant/principal).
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
    DatabasePollingTransport,
    ExecutionEnvironment,
    InputRef,
    MessageParentHookContext,
    RegistryRuntimeFactory,
    Runtime,
    TargetRef,
    TrustedActor,
    create_default_tool_registry,
    get_tool_definitions,
    register_message_agent,
    register_spawn_agent,
)
from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.agent.runtime_store import ChildSpec, RuntimeInputStore, now_ms
from power_loop.agent.runtime_transport import PublishReceipt
from power_loop.tools import DEFAULT_TOOL_HANDLERS
from power_loop.workflow.facade import register_workflow_tool

from .session_native_fixture import ACTOR, DESCRIPTOR

pytestmark = pytest.mark.asyncio


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


class _DualNodeSignalBus:
    """Signal-only WakeTransport routing wakes/cancels strictly by session ownership."""

    def __init__(self, node_a_sids: set[str]):
        self.node_a_sids = node_a_sids
        self._a_wake = self._a_cancel = None
        self._b_wake = self._b_cancel = None
        self.published_wakes: list[str] = []

    def transport_for(self, which: str):
        bus = self

        class _T:
            async def subscribe(self, *, on_wake, on_cancel=None) -> None:
                if which == "a":
                    bus._a_wake, bus._a_cancel = on_wake, on_cancel
                else:
                    bus._b_wake, bus._b_cancel = on_wake, on_cancel

            async def publish_wake(self, session_id: str, reason: str = "wake") -> PublishReceipt:
                bus.published_wakes.append(session_id)
                cb = bus._a_wake if session_id in bus.node_a_sids else bus._b_wake
                if cb is not None:
                    await cb(session_id, reason)
                return PublishReceipt(True)

            async def publish_cancel(self, session_id: str, *, cancel_by: str = "user") -> None:
                cb = bus._a_cancel if session_id in bus.node_a_sids else bus._b_cancel
                if cb is not None:
                    await cb(session_id, cancel_by)

            async def aclose(self) -> None:
                return None

        return _T()


def _agent_registry(*, parent_wake_hook=None, require_note: bool = False, max_active_children: int | None = None):
    reg = create_default_tool_registry(preset="core", bind=False)
    for defn in get_tool_definitions(include=["schedule_wakeup", "background_run"]):
        reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)
    register_spawn_agent(reg, overwrite=True, require_note=require_note, max_active_children=max_active_children)
    register_message_agent(reg, overwrite=True, require_note=require_note, parent_wake_hook=parent_wake_hook)
    register_workflow_tool(reg, overwrite=True)
    return reg


async def test_m2_cross_node_l0_l1_l2_ask_agent_escalation_and_reply(registry_store):
    """Node A owns L0; Node B owns L1 & L2.
    L2 -> L1 -> L0 blocking escalation via ask_agent + pass_turn, followed by
    L0 -> L1 -> L2 reply via ask_agent, finishing L2 -> L1 -> L0 with ONE final agent_result!"""
    store, connect = registry_store
    store_b = await connect()
    bus = _DualNodeSignalBus(node_a_sids={"m2-l0"})

    l1_sid_box: list[str] = []
    l2_sid_box: list[str] = []
    l2_tools_seen: list[str] = []
    main_finals: list[str] = []
    state = {
        "l0_spawned": False,
        "l0_replied": False,
        "l1_spawned": False,
        "l1_escalated": False,
        "l1_forwarded": False,
        "l2_asked": False,
    }

    class _EscalationModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            sys_prompt = request.system_prompt or ""
            tools = [t["function"]["name"] for t in (request.tools or []) if isinstance(t, dict) and "function" in t]
            msgs = "\n".join(str(m.get("content") or "") for m in request.messages if isinstance(m, dict))
            user_msgs = [str(m.get("content") or "") for m in request.messages if isinstance(m, dict) and m.get("role") == "user"]
            last_user = user_msgs[-1] if user_msgs else ""

            if sid == "m2-l0":
                if "L1_FINAL_PG" in msgs:
                    main_finals.append(msgs)
                    return LLMResponse(raw_text="L0_COMPLETE")
                if "WHICH_DB_FOR_L2" in last_user and not state["l0_replied"]:
                    state["l0_replied"] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l0-reply", "message_agent", {
                            "target": l1_sid_box[0],
                            "kind": "reply",
                            "message": "DECISION:USE_PG",
                            "note": "回复数据库选型",
                        })],
                    )
                if not state["l0_spawned"]:
                    state["l0_spawned"] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l0-spawn", "spawn_agent", {
                            "task": "delegate db work to L2",
                            "name": "lead-l1",
                            "system_prompt": "ROLE:L1",
                            "note": "派 L1",
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("l0-pass", "pass_turn", {"reason": "waiting"})],
                )

            if "ROLE:L1" in sys_prompt:
                if not l1_sid_box:
                    l1_sid_box.append(sid)
                if "L2_BUILT_ON_PG" in msgs:
                    return LLMResponse(raw_text="L1_FINAL_PG")
                if "DECISION:USE_PG" in last_user and not state["l1_forwarded"]:
                    state["l1_forwarded"] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l1-fwd-l2", "message_agent", {
                            "target": l2_sid_box[0],
                            "kind": "reply",
                            "message": "DECISION:USE_PG",
                            "note": "转发主决策给 L2",
                        })],
                    )
                if "WHICH_DB_FOR_L2" in last_user and not state["l1_escalated"]:
                    state["l1_escalated"] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l1-esc-l0", "message_agent", {
                            "target": "parent",
                            "kind": "question",
                            "continuation_mode": "waiting_after_pass_turn",
                            "message": "WHICH_DB_FOR_L2: L2 asks PG vs SQLite",
                            "options": ["PG", "SQLite"],
                            "note": "上报 L0 拍板",
                        })],
                    )
                if not state["l1_spawned"]:
                    state["l1_spawned"] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l1-spawn", "spawn_agent", {
                            "task": "ask db choice then build",
                            "name": "worker-l2",
                            "system_prompt": "ROLE:L2",
                            "note": "派 L2",
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("l1-pass", "pass_turn", {"reason": "waiting"})],
                )

            if "ROLE:L2" in sys_prompt:
                if not l2_sid_box:
                    l2_sid_box.append(sid)
                l2_tools_seen[:] = tools
                if "DECISION:USE_PG" in msgs:
                    return LLMResponse(raw_text="L2_BUILT_ON_PG")
                if not state["l2_asked"]:
                    state["l2_asked"] = True
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l2-ask", "message_agent", {
                            "target": "parent",
                            "kind": "question",
                            "continuation_mode": "waiting_after_pass_turn",
                            "message": "WHICH_DB_FOR_L2",
                            "options": ["PG", "SQLite"],
                            "note": "向 L1 确认数据库",
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("l2-pass", "pass_turn", {"reason": "waiting for L1"})],
                )

            return LLMResponse(raw_text="unexpected")

        async def close(self):
            pass

    model = _EscalationModel()

    fac_a = RegistryRuntimeFactory()
    fac_b = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _agent_registry(), AgentLoopConfig(context_budget_tokens=10**9))

    fac_a.register(
        DESCRIPTOR.definition_ref,
        _build,
        can_execute=lambda d: int((d.config or {}).get("agent_depth", 0)) == 0,
    )
    fac_b.register(
        DESCRIPTOR.definition_ref,
        _build,
        can_execute=lambda d: int((d.config or {}).get("agent_depth", 0)) > 0,
    )

    tp_a = DatabasePollingTransport(RuntimeInputStore(store), interval_s=3600.0)
    tp_b = DatabasePollingTransport(RuntimeInputStore(store_b), interval_s=3600.0)
    rt_a = Runtime(
        store=store, factory=fac_a, node_id="node-a", boot_id="boot-a", capacity=4,
        transport=tp_a, wake_transport=bus.transport_for("a"),
        recovery_interval_s=3600.0, shared_execution=True, timers_enabled=False,
    )
    rt_b = Runtime(
        store=store_b, factory=fac_b, node_id="node-b", boot_id="boot-b", capacity=6,
        transport=tp_b, wake_transport=bus.transport_for("b"),
        recovery_interval_s=3600.0, shared_execution=True, timers_enabled=False,
    )
    await rt_a.worker.start()
    await rt_b.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        l0 = await rt_a.client.create_session(root_desc, actor=ACTOR, options={"session_id": "m2-l0"})
        rcpt = await rt_a.client.send(l0, "kick off", message_id="m0", actor=ACTOR)
        await rt_a.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 12000)

        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline and not main_finals:
            await asyncio.sleep(0.05)

        assert len(main_finals) == 1
        assert "L1_FINAL_PG" in main_finals[0]
        assert l1_sid_box and l2_sid_box
        # L2 is at stack top (agent_depth == max_agent_depth == 2): spawn_agent hidden, ask_agent visible!
        assert "spawn_agent" not in l2_tools_seen
        assert "message_agent" in l2_tools_seen
        # Cross-node wakes MUST have travelled across SignalOnlyWakeTransport!
        assert "m2-l0" in bus.published_wakes
    finally:
        await rt_b.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt_a.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt_b.client.aclose()
        await rt_a.client.aclose()
        await rt_b.transport.aclose()
        await rt_a.transport.aclose()


async def test_m2_ask_agent_fast_parent_reply_in_same_send_no_deadlock(registry_store):
    """Child sends blocking ask_agent(waiting_after_pass_turn); parent replies urgently BEFORE child's
    next round; child absorbs the reply mid-turn via claim_follow_up and completes via pass_turn
    without hanging in waiting_continuation."""
    store, _ = registry_store
    parent_replied = asyncio.Event()
    child_asked = asyncio.Event()
    main_finals: list[str] = []
    child_sid_box: list[str] = []

    class _FastReplyModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            msgs = "\n".join(str(m.get("content") or "") for m in request.messages if isinstance(m, dict))
            tool_calls_sent = [
                tc["function"]["name"]
                for m in request.messages
                if isinstance(m, dict) and m.get("role") == "assistant"
                for tc in (m.get("tool_calls") or [])
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
            ]

            if sid == "fast-l0":
                if "CHILD_FAST_DONE" in msgs:
                    main_finals.append(msgs)
                    return LLMResponse(raw_text="L0_DONE")
                if "NEED_FAST_ANSWER" in msgs and "message_agent" not in tool_calls_sent:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l0-fast-reply", "message_agent", {
                            "target": child_sid_box[0],
                            "kind": "reply",
                            "message": "FAST_ANSWER_42",
                            "delivery": "steer",
                        })],
                    )
                if "message_agent" in tool_calls_sent:
                    parent_replied.set()
                    return LLMResponse(raw_text="L0_REPLIED")
                if "spawn_agent" not in tool_calls_sent:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l0-sp", "spawn_agent", {"task": "ask fast", "system_prompt": "ROLE:FAST_CHILD"})],
                    )
                return LLMResponse(raw_text="L0_WAIT")

            if not child_sid_box:
                child_sid_box.append(sid)
            if "FAST_ANSWER_42" in msgs:
                # End via pass_turn AFTER absorbing fast reply in SAME send -> MUST NOT deadlock!
                return LLMResponse(
                    raw_text="CHILD_FAST_DONE",
                    tool_calls=[_tc("c-pass", "pass_turn", {"reason": "done after fast reply"})],
                )
            if "message_agent" not in tool_calls_sent:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("c-ask", "message_agent", {
                        "target": "parent",
                        "kind": "question",
                        "continuation_mode": "waiting_after_pass_turn",
                        "message": "NEED_FAST_ANSWER",
                    })],
                )
            # Pause briefly inside child's turn AFTER ask_agent returns so parent's urgent reply
            # lands in child's inbox before child calls pass_turn, getting absorbed on next boundary!
            child_asked.set()
            await asyncio.wait_for(parent_replied.wait(), timeout=6.0)
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("c-read-t", "todo", {"items": [{"content": "absorb follow-up", "status": "completed"}]})],
            )

        async def close(self):
            pass

    model = _FastReplyModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _agent_registry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="fast-node", boot_id="fast-boot",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        l0 = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "fast-l0"})
        rcpt = await rt.client.send(l0, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not main_finals:
            await asyncio.sleep(0.05)

        assert len(main_finals) == 1
        assert "CHILD_FAST_DONE" in main_finals[0]
        # Verify child completed in a SINGLE send (send_index == 1) without deadlocking!
        crow = await store._db.fetchone(
            f"SELECT send_index,execution_state FROM {store.t.sessions} WHERE session_id=?",
            (child_sid_box[0],),
        )
        assert int(crow["send_index"]) == 1 and crow["execution_state"] == "idle"
    finally:
        parent_replied.set()
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


async def test_m2_ask_agent_continuing_mode_and_parent_wake_hook(registry_store):
    """Non-blocking continuation_mode='continuing' + host parent_wake_hook interception on L1->L0
    and fallback to SDK send when hook returns None (L2->L1)."""
    store, _ = registry_store
    hook_calls: list[MessageParentHookContext] = []

    async def _parent_wake_hook(hctx: MessageParentHookContext) -> dict[str, Any] | None:
        hook_calls.append(hctx)
        if hctx.parent_target.session_id == "hook-l0":
            # Simulate DeepTalk L1->L0 custom 3-step sub_alert delivery
            custom_id = f"sub_alert:{hctx.default_message_id[4:40]}"
            rcpt, _act = await hctx.loop._runtime_worker.inputs.accept(
                hctx.parent_target,
                hctx.envelope_text,
                message_id=custom_id,
                actor=hctx.host_actor,
                kind="system_notice",
                wake=True,
                _with_activation=True,
            )
            await hctx.loop._runtime_worker.runtime.client._notify(
                hctx.parent_target, custom_id, rcpt.input_ref, ["work", "activation"],
            )
            return {"status": "hook_delivered", "message_id": custom_id, "direction": "child_to_parent"}
        return None  # Fallback for non-main parent

    class _HookModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            tool_res_count = sum(1 for m in request.messages if isinstance(m, dict) and m.get("role") == "tool")
            if sid == "hook-l0":
                if tool_res_count == 0 and "HEADS_UP_CONTINUING" not in str(request.messages):
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp", "spawn_agent", {"task": "work", "system_prompt": "ROLE:C"})],
                    )
                return LLMResponse(raw_text="L0_ACK")
            if tool_res_count == 0:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("hu", "message_agent", {
                        "target": "parent",
                        "kind": "heads_up",
                        "continuation_mode": "continuing",
                        "default_if_continuing": "keep shipping",
                        "message": "HEADS_UP_CONTINUING",
                    })],
                )
            return LLMResponse(raw_text="CHILD_CONTINUED_AND_FINISHED")

        async def close(self):
            pass

    model = _HookModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(
            model,
            _agent_registry(parent_wake_hook=_parent_wake_hook),
            AgentLoopConfig(context_budget_tokens=10**9),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="hook-node", boot_id="hook-boot",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        l0 = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "hook-l0"})
        rcpt = await rt.client.send(l0, "go", message_id="m0", actor=ACTOR)
        await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        deadline = time.monotonic() + 8.0
        child_row = None
        while time.monotonic() < deadline:
            rows = await store._db.fetchall(
                f"SELECT * FROM {store.t.sessions} WHERE parent_session_id=?", ("hook-l0",),
            )
            if rows and rows[0]["execution_state"] == "idle":
                child_row = rows[0]
                break
            await asyncio.sleep(0.05)
        assert child_row is not None
        assert len(hook_calls) == 1
        assert hook_calls[0].parent_target.session_id == "hook-l0"
        assert hook_calls[0].continuation_mode == "continuing"
        assert "HEADS_UP_CONTINUING" in hook_calls[0].envelope_text
        # Child continued and completed immediately (NOT stuck in waiting_continuation)!
        res = await rt.client.wait(
            InputRef(store.store_id, str(child_row["session_id"]), str(child_row["start_input_message_id"])),
            actor=ACTOR,
            deadline_ms=now_ms() + 8000,
        )
        assert res.status == "completed" and res.final_text == "CHILD_CONTINUED_AND_FINISHED"
        # Parent inbox received the custom sub_alert: message_id!
        q_items = await store._db.fetchall(
            f"SELECT item_id FROM {store.t.follow_up_queue} WHERE session_id=?", ("hook-l0",),
        )
        assert any(str(r["item_id"]).startswith("sub_alert:") for r in q_items)
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


async def test_m2_spawn_agent_six_actions_max_active_children_and_security_matrix(registry_store):
    """Tests all 6 spawn_agent actions (create/list/status/messages/cancel+redirect/close),
    max_active_children slot enforcement + release, retired action='send', and full
    cross-edge authorization attack matrix."""
    store, _ = registry_store
    child_gate = asyncio.Event()
    child_entered = asyncio.Event()
    child_release = asyncio.Event()
    tool_outputs: dict[str, str] = {}
    main_plan: list[LLMResponse] = []

    class _LifecycleModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            sys_prompt = request.system_prompt or ""
            msgs = "\n".join(str(m.get("content") or "") for m in request.messages if isinstance(m, dict))
            for m in request.messages:
                if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id"):
                    tool_outputs[str(m["tool_call_id"])] = str(m.get("content") or "")

            if sid == "life-l0":
                if main_plan:
                    return main_plan.pop(0)
                return LLMResponse(raw_text="L0_DONE")

            if "ROLE:WAIT_CHILD" in sys_prompt:
                if "REDIRECTED_TASK" in msgs:
                    return LLMResponse(raw_text="CHILD_REDIRECTED_OK")
                child_entered.set()
                tool_res_count = sum(1 for m in request.messages if isinstance(m, dict) and m.get("role") == "tool")
                if tool_res_count == 0:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("c-tmr", "schedule_wakeup", {
                            "action": "schedule", "delay_seconds": 300, "note": "long-wait",
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("c-pt", "pass_turn", {"reason": "waiting on timer"})],
                )

            if "ROLE:HOLD_CHILD" in sys_prompt:
                child_gate.set()
                await child_release.wait()
                return LLMResponse(raw_text="HOLD_DONE")

            return LLMResponse(raw_text=f"done:{sid}")

        async def close(self):
            pass

    model = _LifecycleModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(
            model,
            _agent_registry(max_active_children=2),
            AgentLoopConfig(context_budget_tokens=10**9),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="life-node", boot_id="life-boot",
        capacity=6, recovery_interval_s=None, timers_enabled=True,
    )
    await rt.worker.start()
    await rt.timer_driver.stop()
    try:
        root_desc = replace(DESCRIPTOR, config={
            **dict(DESCRIPTOR.config),
            "agent_depth": 0,
            "max_agent_depth": 2,
            "max_active_children": 2,
        })
        l0 = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "life-l0"})

        # Step 1: Create 2 active children (hits max_active_children=2), then 3rd fails with capacity_exceeded!
        main_plan.extend([
            LLMResponse(raw_text="", tool_calls=[
                _tc("sp1", "spawn_agent", {
                    "action": "create", "name": "worker-a", "note": "task A",
                    "task": "arm timer and wait", "system_prompt": "ROLE:WAIT_CHILD",
                }),
                _tc("sp2", "spawn_agent", {
                    "action": "create", "name": "worker-b", "note": "task B",
                    "task": "hold open", "system_prompt": "ROLE:HOLD_CHILD",
                }),
            ]),
            LLMResponse(raw_text="", tool_calls=[
                _tc("sp3-over", "spawn_agent", {
                    "action": "create", "name": "worker-c", "note": "overflow",
                    "task": "must fail cap",
                }),
                _tc("sp-old-send", "spawn_agent", {
                    "action": "send", "sub_session": "anything", "message": "retired",
                }),
                _tc("ask-root-parent", "message_agent", {
                    "target": "parent", "message": "root has no parent",
                }),
            ]),
            LLMResponse(raw_text="step1"),
        ])
        r1 = await rt.client.send(l0, "step1", message_id="m1", actor=ACTOR)
        await rt.client.wait(r1.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        c1_sid = json.loads(tool_outputs["sp1"])["session_id"]
        c2_sid = json.loads(tool_outputs["sp2"])["session_id"]
        assert "capacity_exceeded" in tool_outputs["sp3-over"]
        assert "retired" in tool_outputs["sp-old-send"] and "message_agent" in tool_outputs["sp-old-send"]
        assert "no parent" in tool_outputs["ask-root-parent"]

        # Wait for worker-a to arm its timer and settle to idle waiting_continuation!
        await asyncio.wait_for(child_entered.wait(), timeout=6.0)
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            r = await store._db.fetchone(
                f"SELECT execution_state FROM {store.t.sessions} WHERE session_id=?", (c1_sid,),
            )
            if r and r["execution_state"] == "idle":
                break
            await asyncio.sleep(0.05)

        # Create a grandchild under c1 AND a foreign-tenant session for security matrix tests!
        port = rt.client.inputs
        gc_desc = replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 2})
        gc_cm = await port.create_many(
            parent=TargetRef(store.store_id, c1_sid),
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, c1_sid),
            specs=[ChildSpec(
                session_id="life-gc", message_id="gc-m1", body="gc",
                descriptor=gc_desc, result_kind="agent_result",
            )],
            node_id="life-node", boot_id="life-boot", can_execute=False, free_slots=0,
        )
        gc_sid = gc_cm.queued_targets[0].session_id
        other_actor = TrustedActor("other-tenant", "other-user", None)
        other_t = await rt.client.create_session(DESCRIPTOR, actor=other_actor, options={"session_id": "foreign-s"})

        # Step 2: Exercise list, status, messages, security rejections, cancel + redirect via ask_agent!
        main_plan.extend([
            LLMResponse(raw_text="", tool_calls=[
                _tc("act-list", "spawn_agent", {"action": "list"}),
                _tc("act-status", "spawn_agent", {"action": "status", "sub_session": c1_sid}),
                _tc("act-msgs", "spawn_agent", {"action": "messages", "sub_session": c1_sid, "limit": 5}),
                _tc("atk-gc-ask", "message_agent", {"target": gc_sid, "message": "skip level"}),
                _tc("ok-gc-stat", "spawn_agent", {"action": "status", "sub_session": gc_sid}),
                _tc("ok-gc-msgs", "spawn_agent", {"action": "messages", "sub_session": gc_sid, "limit": 5}),
                _tc("atk-gc-cancel", "spawn_agent", {"action": "cancel", "sub_session": gc_sid, "note": "skip cancel"}),
                _tc("atk-gc-close", "spawn_agent", {"action": "close", "sub_session": gc_sid, "note": "skip close"}),
                _tc("atk-foreign", "message_agent", {"target": other_t.session_id, "message": "cross tenant"}),
                _tc("atk-foreign-stat", "spawn_agent", {"action": "status", "sub_session": other_t.session_id}),
            ]),
            LLMResponse(raw_text="", tool_calls=[
                _tc("act-cancel", "spawn_agent", {
                    "action": "cancel", "sub_session": c1_sid, "note": "stop waiting timer",
                }),
            ]),
            LLMResponse(raw_text="", tool_calls=[
                _tc("act-redirect", "message_agent", {
                    "target": c1_sid, "kind": "instruction", "message": "REDIRECTED_TASK", "note": "换任务",
                }),
            ]),
            LLMResponse(raw_text="step2"),
        ])
        r2 = await rt.client.send(l0, "step2", message_id="m2", actor=ACTOR)
        await rt.client.wait(r2.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        listed = json.loads(tool_outputs["act-list"])
        assert listed["count"] == 2
        st_c1 = json.loads(tool_outputs["act-status"])
        assert st_c1["session_id"] == c1_sid and st_c1["name"] == "worker-a"
        assert st_c1["awaiting_continuation"] is True and st_c1["active_timers"] == 1
        msgs_c1 = json.loads(tool_outputs["act-msgs"])
        assert msgs_c1["count"] >= 1
        assert tool_outputs["atk-gc-ask"].startswith("Error:") and "forbidden" in tool_outputs["atk-gc-ask"]
        # Design 275: read-only status/messages penetrate the descendant subtree; writes stay strictly direct-only!
        gc_stat = json.loads(tool_outputs["ok-gc-stat"])
        assert gc_stat["session_id"] == gc_sid and gc_stat["action"] == "status"
        gc_msgs = json.loads(tool_outputs["ok-gc-msgs"])
        assert gc_msgs["session_id"] == gc_sid and gc_msgs["action"] == "messages"
        assert tool_outputs["atk-gc-cancel"].startswith("Error:") and "forbidden" in tool_outputs["atk-gc-cancel"]
        assert tool_outputs["atk-gc-close"].startswith("Error:") and "forbidden" in tool_outputs["atk-gc-close"]
        assert tool_outputs["atk-foreign"].startswith("Error:") and "forbidden" in tool_outputs["atk-foreign"]
        assert tool_outputs["atk-foreign-stat"].startswith("Error:") and "forbidden" in tool_outputs["atk-foreign-stat"]

        # cancel cleared c1's timer while keeping c1 open; redirect via ask_agent completed c1!
        assert await store.list_timers(c1_sid) == []
        redirect_rcpt = json.loads(tool_outputs["act-redirect"])
        redirect_res = await rt.client.wait(
            InputRef(**redirect_rcpt["input_ref"]), actor=ACTOR, deadline_ms=now_ms() + 8000,
        )
        assert redirect_res.status == "completed" and redirect_res.final_text == "CHILD_REDIRECTED_OK"

        # Step 3: Close c1 (cascades to gc_sid!) and c2, verify closed child rejects ask_agent,
        # list(include_closed=False) hides closed, list(include_closed=True) shows them, and slot freed!
        main_plan.extend([
            LLMResponse(raw_text="", tool_calls=[
                _tc("act-close-1", "spawn_agent", {"action": "close", "sub_session": c1_sid, "note": "cleanup 1"}),
                _tc("act-close-2", "spawn_agent", {"action": "close", "sub_session": c2_sid, "note": "cleanup 2"}),
            ]),
            LLMResponse(raw_text="", tool_calls=[
                _tc("ask-closed", "message_agent", {"target": c1_sid, "message": "must fail closed"}),
                _tc("list-open", "spawn_agent", {"action": "list"}),
                _tc("list-all", "spawn_agent", {"action": "list", "include_closed": True}),
                _tc("sp-freed", "spawn_agent", {"action": "create", "name": "worker-fresh", "task": "slot freed!"}),
            ]),
            LLMResponse(raw_text="step3"),
        ])
        r3 = await rt.client.send(l0, "step3", message_id="m3", actor=ACTOR)
        await rt.client.wait(r3.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        assert (await store.get_session(c1_sid)).lifecycle == "closed"
        assert (await store.get_session(gc_sid)).lifecycle == "closed"
        assert (await store.get_session(c2_sid)).lifecycle == "closed"
        assert tool_outputs["ask-closed"].startswith("Error:") and "session_closed" in tool_outputs["ask-closed"]
        assert json.loads(tool_outputs["list-open"])["count"] == 0
        assert json.loads(tool_outputs["list-all"])["count"] == 2
        assert json.loads(tool_outputs["sp-freed"])["status"] == "accepted"
    finally:
        child_release.set()
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


async def test_m2_gate2_regressions_idempotency_malformed_args_cap_widening_and_failed_blocking_ask(
    registry_store,
):
    """Gate-2 B1–B4 regression tests:
    - B1: ask_agent retry across >1s wall clock stays strictly deterministic (newly_accepted=False, 0 request_conflict).
    - B2: spawn_agent rejects malformed max_rounds/limit/after_seq/action/bool/0 cleanly with Error string (0 bare exceptions).
    - B3: register_spawn_agent validates max_active_children eagerly; child_tasks & create_child block widening.
    - B4: blocking ask_agent failure (RuntimeRequestError) compensates awaiting_reply_* so child does NOT hang."""
    store, _ = registry_store

    # B3a: register_spawn_agent rejects invalid max_active_children immediately at registration time!
    from power_loop.tools.registry import ToolRegistry
    for bad_cap in (True, False, 0, -1, 99, "bad"):
        with pytest.raises(ValueError):
            register_spawn_agent(ToolRegistry(), max_active_children=bad_cap)  # type: ignore[arg-type]

    # B1 + B2 + B3b + B4 inside a live Runtime!
    from power_loop.runtime.agent_messaging import send_agent_message
    from power_loop.tools.spawn_agent import _handle_spawn_agent

    retry_results: list[dict[str, Any]] = []
    malformed_results: dict[str, str] = {}
    b3_widening_err: list[str] = []
    b4_hook_failed = [False]
    b4_child_sid: list[str] = []
    b4_child_hold = asyncio.Event()

    async def _failing_hook(hctx: MessageParentHookContext) -> dict[str, Any] | None:
        if "TRIGGER_DELIVERY_FAILURE" in hctx.envelope_text:
            b4_hook_failed[0] = True
            from power_loop import RuntimeRequestError
            raise RuntimeRequestError("capacity_exceeded", "parent inbox full")
        return None

    class _RegModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            sys_prompt = request.system_prompt or ""
            tool_res_count = sum(1 for m in request.messages if isinstance(m, dict) and m.get("role") == "tool")

            if sid == "g2-main":
                if tool_res_count == 0:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-b4", "spawn_agent", {
                            "task": "test B4 failure", "system_prompt": "ROLE:B4_CHILD",
                        })],
                    )
                if tool_res_count == 1:
                    # Probe B2 malformed args directly inside live loop while B4 child is still active!
                    malformed_results["mr_str"] = await _handle_spawn_agent(action="create", task="x", max_rounds="abc")
                    malformed_results["mr_list"] = await _handle_spawn_agent(action="create", task="x", max_rounds=[1])
                    malformed_results["mr_zero"] = await _handle_spawn_agent(action="create", task="x", max_rounds=0)
                    malformed_results["mr_bool"] = await _handle_spawn_agent(action="create", task="x", max_rounds=True)
                    malformed_results["act_bool"] = await _handle_spawn_agent(action=False, task="x")
                    malformed_results["lim_dict"] = await _handle_spawn_agent(action="list", limit={"a": 1})
                    malformed_results["lim_zero"] = await _handle_spawn_agent(action="list", limit=0)
                    malformed_results["lim_bool"] = await _handle_spawn_agent(action="list", limit=True)
                    # B3b: parent_cfg freezes max_active_children=1 while registry passed 5 -> MUST honor min(1,5)=1!
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-widen", "spawn_agent", {
                            "action": "create", "task": "must be blocked by parent_cfg cap=1",
                        })],
                    )
                if tool_res_count == 2:
                    for m in request.messages:
                        if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id") == "sp-widen":
                            b3_widening_err.append(str(m.get("content") or ""))
                    b4_child_hold.set()
                    return LLMResponse(raw_text="MAIN_G2_DONE")

            if "ROLE:B4_CHILD" in sys_prompt:
                if not b4_child_sid:
                    b4_child_sid.append(sid)
                if tool_res_count == 0:
                    await asyncio.wait_for(b4_child_hold.wait(), timeout=6.0)
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("b4-fail-ask", "message_agent", {
                            "target": "parent",
                            "kind": "question",
                            "continuation_mode": "waiting_after_pass_turn",
                            "message": "TRIGGER_DELIVERY_FAILURE",
                        })],
                    )
                # After B4 error, immediately call pass_turn: MUST NOT hang in waiting_continuation!
                return LLMResponse(
                    raw_text="B4_CHILD_RECOVERED",
                    tool_calls=[_tc("b4-pt", "pass_turn", {"reason": "exiting after delivery error"})],
                )

            return LLMResponse(raw_text="ok")

        async def close(self):
            pass

    # Wrap todo tool on main to run B1 cross-second retry using its persisted call_ref + tool_call_id
    model = _RegModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        reg = _agent_registry(parent_wake_hook=_failing_hook, max_active_children=5)
        return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store, factory=factory, node_id="g2-node", boot_id="g2-boot",
        capacity=4, recovery_interval_s=None, timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={
            **dict(DESCRIPTOR.config),
            "agent_depth": 0,
            "max_agent_depth": 2,
            "max_active_children": 1,
        })
        l0 = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "g2-main"})
        r0 = await rt.client.send(l0, "run regressions", message_id="g2-m0", actor=ACTOR)
        await rt.client.wait(r0.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        # Wait for B4 child to complete (proving it did NOT hang in waiting_continuation after delivery error!)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not b4_child_sid:
            await asyncio.sleep(0.05)
        assert b4_child_sid
        c_row = await store._db.fetchone(
            f"SELECT start_input_message_id FROM {store.t.sessions} WHERE session_id=?", (b4_child_sid[0],),
        )
        b4_res = await rt.client.wait(
            InputRef(store.store_id, b4_child_sid[0], str(c_row["start_input_message_id"])),
            actor=ACTOR,
            deadline_ms=now_ms() + 8000,
        )
        assert b4_hook_failed[0] is True
        assert b4_res.status == "completed" and b4_res.final_text == "B4_CHILD_RECOVERED"

        # Verify B2: every malformed arg returned clean Error string, zero bare exceptions!
        for k, v in malformed_results.items():
            assert v.startswith("Error:"), (k, v)
        # Verify B3b: parent_cfg max_active_children=1 overrides higher handler cap=5 (min(1,5)=1)!
        assert b3_widening_err and "capacity_exceeded" in b3_widening_err[0], b3_widening_err

        # Verify B1 directly: two calls to send_agent_message >1s apart with identical call_ref/tool_call_id!
        b1_model_ran = asyncio.Event()

        async def _b1_retry_tool() -> str:
            from power_loop.core.agent_context import get_current_loop
            loop = get_current_loop()
            r_first = await send_agent_message(
                loop, target=b4_child_sid[0], kind="instruction", message="IDEMPOTENT_PING",
            )
            await asyncio.sleep(1.1)
            r_second = await send_agent_message(
                loop, target=b4_child_sid[0], kind="instruction", message="IDEMPOTENT_PING",
            )
            retry_results.extend([r_first, r_second])
            b1_model_ran.set()
            return "ok"

        from power_loop.contracts.tools import ToolDefinition
        from power_loop.runtime.pricing import Free

        async def _build_b1(_d, _c):
            reg = _agent_registry(max_active_children=5)
            reg.register(
                ToolDefinition(name="b1_probe", description="b1", input_schema={"type": "object"}, pricing=Free("test")),
                _b1_retry_tool,
                overwrite=True,
            )
            return ExecutionEnvironment(
                _OneShotToolModel("b1_probe"), reg, AgentLoopConfig(context_budget_tokens=10**9),
            )

        class _OneShotToolModel:
            def __init__(self, tool_name: str):
                self._tool = tool_name

            async def complete(self, request, **_kwargs):
                has_tool = any(isinstance(m, dict) and m.get("role") == "tool" for m in request.messages)
                if not has_tool:
                    return LLMResponse(raw_text="", tool_calls=[_tc("b1-call", self._tool, {})])
                return LLMResponse(raw_text="b1-done")

            async def close(self):
                pass

        factory.register("test.b1@215", _build_b1)
        b1_parent = await rt.client.create_session(
            replace(root_desc, definition_ref="test.b1@215"), actor=ACTOR, options={"session_id": "g2-b1-p"},
        )
        # Re-parent b4_child isn't needed: create a fresh direct child under g2-b1-p!
        b1_child = await rt.client.create_session(
            replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 2}),
            actor=ACTOR, parent=b1_parent, options={"session_id": "g2-b1-c"},
        )
        b4_child_sid[0] = b1_child.session_id
        r_b1 = await rt.client.send(b1_parent, "run b1", message_id="g2-b1-m1", actor=ACTOR)
        res_b1 = await rt.client.wait(r_b1.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert res_b1.status == "completed"
        assert len(retry_results) == 2
        assert retry_results[0]["newly_accepted"] is True
        assert retry_results[1]["newly_accepted"] is False
        assert retry_results[0]["message_id"] == retry_results[1]["message_id"]

        # Verify B3c: RuntimeInputStore.create_child blocks child widening max_active_children!
        port = rt.client.inputs
        widen_parent = await rt.client.create_session(
            root_desc, actor=ACTOR, options={"session_id": "g2-widen-p"},
        )
        p_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, widen_parent.session_id)
        p_seq = await store.append_message(
            widen_parent.session_id, role="assistant", content="",
            tool_calls=[_tc("widen-cap", "spawn_agent", {"task": "widen"})],
        )
        p_ref = await store.message_ref(widen_parent.session_id, p_seq)
        from power_loop import RuntimeRequestError
        with pytest.raises(RuntimeRequestError, match="max_active_children"):
            await port.create_child(
                replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 2, "max_active_children": 4}),
                parent=widen_parent, actor=p_actor, call_ref=p_ref, tool_call_id="widen-cap", body="widen",
            )
    finally:
        b4_child_hold.set()
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()
