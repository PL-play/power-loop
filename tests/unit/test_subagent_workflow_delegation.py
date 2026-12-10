"""Tests for subagent -> workflow delegation and Plan A deferred agent_result delivery (14.5.0)."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from power_loop import (
    AgentLoopConfig,
    ExecutionEnvironment,
    LLMResponse,
    RegistryRuntimeFactory,
    Runtime,
    ToolRegistry,
)
from power_loop.agent.runtime_store import ChildSpec, now_ms
from power_loop.agent.runtime_types import InputRef, TargetRef, TrustedActor
from power_loop.tools.spawn_agent import register_spawn_agent
from power_loop.workflow.facade import register_workflow_tool
from tests.unit.session_native_fixture import ACTOR, DESCRIPTOR

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _tc(call_id: str, name: str, args: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


async def test_subagent_workflow_plan_a_defers_main_wake_until_workflow_settled(registry_store):
    """Plan A: when a subagent launches an async workflow and ends send #1, main is NOT woken
    prematurely; start input enters waiting_continuation; once workflow finishes and wakes
    subagent send #2, main receives ONE final agent_result (send_index=2)."""
    store, _ = registry_store
    leaf_gate = asyncio.Event()
    leaf_entered = asyncio.Event()
    main_results_seen: list[str] = []
    sub_sends_seen: list[int] = []

    class _PlanAModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            sys_prompt = request.system_prompt or ""
            msgs_text = "\n".join(str(m.get("content") or "") for m in request.messages if isinstance(m, dict))

            # 1. Workflow leaf (depth=3)
            if "ROLE:WF_LEAF" in sys_prompt:
                leaf_entered.set()
                await leaf_gate.wait()
                return LLMResponse(raw_text="LEAF_AUDIT_OK: zero issues")

            # 2. Main agent (depth=0)
            if sid == "plan-a-main":
                if "SUB_FINAL_DELIVERED" in msgs_text or "agent_result" in msgs_text or "LEAF_AUDIT_OK" in msgs_text:
                    main_results_seen.append(msgs_text)
                    return LLMResponse(raw_text="MAIN_VERIFIED_ALL")
                if not any(
                    "spawn_agent" in json.dumps(m)
                    for m in request.messages
                    if isinstance(m, dict) and m.get("role") == "assistant"
                ):
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("m-spawn-1", "spawn_agent", {"task": "code and run audit workflow"})],
                    )
                return LLMResponse(raw_text="MAIN_WAITING_FOR_SUB")

            # 3. Subagent (depth=1)
            send_idx = int(ctx.send_index or 1)
            if send_idx not in sub_sends_seen:
                sub_sends_seen.append(send_idx)
            has_wf_call_in_turn = any(
                m.get("role") == "tool" and '"status": "accepted"' in str(m.get("content") or "")
                for m in request.messages
                if isinstance(m, dict)
            )
            if send_idx == 1 and not has_wf_call_in_turn:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        _tc(
                            "sub-wf-1",
                            "workflow",
                            {
                                "action": "create",
                                "note": "run audit leaf",
                                "spec": {
                                    "name": "sub_audit_wf",
                                    "root": {
                                        "type": "agent",
                                        "id": "auditor",
                                        "input": "audit current app",
                                        "spec": {
                                            "name": "auditor",
                                            "system_prompt": "ROLE:WF_LEAF",
                                            "tools": [],
                                        },
                                    },
                                },
                            },
                        )
                    ],
                )
            if send_idx == 1:
                return LLMResponse(raw_text="SUB_PAUSED_WAITING_FOR_WORKFLOW")
            return LLMResponse(raw_text="SUB_FINAL_DELIVERED after LEAF_AUDIT_OK")

        async def close(self):
            pass

    model = _PlanAModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        reg = ToolRegistry()
        register_spawn_agent(reg)
        register_workflow_tool(reg)
        return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="plan-a-node",
        boot_id="plan-a-boot",
        capacity=6,
        recovery_interval_s=None,
        timers_enabled=False,
    )
    await rt.worker.start()
    try:
        main = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "plan-a-main"})
        rcpt = await rt.client.send(main, "build feature", message_id="m-start", actor=ACTOR)
        main_turn1 = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert main_turn1.status == "completed"
        assert main_turn1.final_text == "MAIN_WAITING_FOR_SUB"

        # Wait until the depth=3 workflow leaf has started AND subagent send #1 has settled to idle!
        await asyncio.wait_for(leaf_entered.wait(), timeout=8.0)
        sub_row = None
        async with asyncio.timeout(5.0):
            while True:
                rows = await store._db.fetchall(
                    f"SELECT session_id,start_input_message_id,execution_state,send_index,depth "
                    f"FROM {store.t.sessions} WHERE parent_session_id=?",
                    ("plan-a-main",),
                )
                if rows and rows[0]["execution_state"] == "idle" and int(rows[0]["send_index"]) == 1:
                    sub_row = rows[0]
                    break
                await asyncio.sleep(0.02)

        sub_sid = str(sub_row["session_id"])
        sub_start_id = str(sub_row["start_input_message_id"])
        assert int(sub_row["depth"]) == 1

        # CRITICAL PLAN A ASSERTIONS WHILE WORKFLOW IS STILL RUNNING:
        # 1) ZERO agent_result rows delivered to main yet!
        main_agent_results_mid = await store._db.fetchall(
            f"SELECT item_id,status FROM {store.t.follow_up_queue} "
            f"WHERE session_id=? AND kind='agent_result'",
            ("plan-a-main",),
        )
        assert main_agent_results_mid == []
        assert main_results_seen == []

        # 2) Subagent's start input is in waiting_continuation (NOT prematurely terminal)!
        inspected_mid = await rt.client.inputs.inspect_input(
            InputRef(store.store_id, sub_sid, sub_start_id), actor=ACTOR,
        )
        assert inspected_mid["status"] == "waiting_continuation"
        assert inspected_mid["terminal_status"] is None

        # 3) Depth tree check: main(0) -> subagent(1) -> workflow_driver(2) -> workflow_node(3)
        drv_rows = await store._db.fetchall(
            f"SELECT session_id,depth,session_kind FROM {store.t.sessions} WHERE parent_session_id=?",
            (sub_sid,),
        )
        assert len(drv_rows) == 1
        assert drv_rows[0]["session_kind"] == "workflow_driver" and int(drv_rows[0]["depth"]) == 2
        leaf_rows = await store._db.fetchall(
            f"SELECT session_id,depth,session_kind FROM {store.t.sessions} WHERE parent_session_id=?",
            (drv_rows[0]["session_id"],),
        )
        assert len(leaf_rows) == 1 and int(leaf_rows[0]["depth"]) == 3

        # 4) Verify depth=4 background child under depth=3 workflow_node is allowed (DEFAULT_MAX_SPAWN_DEPTH >= 4)!
        leaf_sid = str(leaf_rows[0]["session_id"])
        bg_desc = replace(DESCRIPTOR, kind="background")
        cm_bg = await rt.client.inputs.create_many(
            parent=TargetRef(store.store_id, leaf_sid),
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, leaf_sid),
            specs=[
                ChildSpec(
                    session_id="plan-a-depth4-bg",
                    message_id="bg-m1",
                    body={"cmd": "echo ok"},
                    descriptor=bg_desc,
                    result_kind="background_result",
                )
            ],
            node_id="plan-a-node",
            boot_id="plan-a-boot",
            can_execute=False,
            free_slots=0,
        )
        assert len(cm_bg.queued_targets) == 1
        bg_row = await store._db.fetchone(
            f"SELECT depth FROM {store.t.sessions} WHERE session_id=?", ("plan-a-depth4-bg",),
        )
        assert int(bg_row["depth"]) == 4

        # Now release the workflow leaf -> driver finishes -> wakes subagent send #2 -> wakes main ONCE!
        leaf_gate.set()
        sub_final = await rt.client.wait(
            InputRef(store.store_id, sub_sid, sub_start_id),
            actor=ACTOR,
            deadline_ms=now_ms() + 10000,
        )
        assert sub_final.status == "completed"
        assert sub_final.send_index == 2
        assert "SUB_FINAL_DELIVERED" in sub_final.final_text
        assert sub_sends_seen == [1, 2]

        # Wait for main to process the single agent_result wake
        async with asyncio.timeout(8.0):
            while len(main_results_seen) < 1 or rt.worker._active:
                await asyncio.sleep(0.02)

        main_agent_results_end = await store._db.fetchall(
            f"SELECT item_id,status,content_json FROM {store.t.follow_up_queue} "
            f"WHERE session_id=? AND kind='agent_result'",
            ("plan-a-main",),
        )
        assert len(main_agent_results_end) == 1
        delivered_payload = json.loads(main_agent_results_end[0]["content_json"])
        assert delivered_payload["send_index"] == 2
        assert "SUB_FINAL_DELIVERED" in delivered_payload["final_text"]
    finally:
        leaf_gate.set()
        await rt.worker.shutdown(timeout_s=2, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


async def test_subagent_cancel_while_idle_waiting_on_child_workflow_settles_cleanly(registry_store):
    """Cancelling an idle subagent in waiting_continuation cascades to its child workflow_driver
    + leaves and delivers a single cancelled agent_result to main."""
    store, _ = registry_store
    leaf_gate = asyncio.Event()
    leaf_entered = asyncio.Event()

    class _CancelModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            if "ROLE:SLOW_LEAF" in (request.system_prompt or ""):
                leaf_entered.set()
                await leaf_gate.wait()
                return LLMResponse(raw_text="late leaf")
            if ctx.session_id == "cancel-main":
                if not any(
                    "spawn_agent" in json.dumps(m)
                    for m in request.messages
                    if isinstance(m, dict) and m.get("role") == "assistant"
                ):
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("m-sp", "spawn_agent", {"task": "start long wf"})],
                    )
                return LLMResponse(raw_text="main ack")
            has_wf = any(
                m.get("role") == "tool" and '"status": "accepted"' in str(m.get("content") or "")
                for m in request.messages
                if isinstance(m, dict)
            )
            if not has_wf:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        _tc(
                            "sub-wf-slow",
                            "workflow",
                            {
                                "action": "create",
                                "note": "slow wf",
                                "spec": {
                                    "name": "slow_wf",
                                    "root": {
                                        "type": "agent",
                                        "id": "slow_leaf",
                                        "spec": {"name": "sl", "system_prompt": "ROLE:SLOW_LEAF", "tools": []},
                                    },
                                },
                            },
                        )
                    ],
                )
            return LLMResponse(raw_text="sub waiting")

        async def close(self):
            pass

    model = _CancelModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        reg = ToolRegistry()
        register_spawn_agent(reg)
        register_workflow_tool(reg)
        return ExecutionEnvironment(model, reg, AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="cancel-node",
        boot_id="cancel-boot",
        capacity=6,
        recovery_interval_s=None,
        timers_enabled=False,
    )
    await rt.worker.start()
    try:
        main = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "cancel-main"})
        rcpt = await rt.client.send(main, "go", message_id="m-go", actor=ACTOR)
        await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await asyncio.wait_for(leaf_entered.wait(), timeout=8.0)

        sub_row = None
        async with asyncio.timeout(5.0):
            while True:
                rows = await store._db.fetchall(
                    f"SELECT session_id,start_input_message_id,execution_state "
                    f"FROM {store.t.sessions} WHERE parent_session_id=?",
                    ("cancel-main",),
                )
                if rows and rows[0]["execution_state"] == "idle":
                    sub_row = rows[0]
                    break
                await asyncio.sleep(0.02)

        sub_sid = str(sub_row["session_id"])
        sub_start_id = str(sub_row["start_input_message_id"])

        # Cancel subagent subtree while subagent is idle in waiting_continuation!
        cancel_rcpt = await rt.client.cancel(
            TargetRef(store.store_id, sub_sid),
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, "cancel-main"),
            scope="subtree",
            reason="parent aborted subagent",
        )
        assert cancel_rcpt.state in {"cancelled", "cancel_requested", "voided"}

        inspected = await rt.client.inputs.inspect_input(
            InputRef(store.store_id, sub_sid, sub_start_id), actor=ACTOR,
        )
        assert inspected["terminal_status"] == "cancelled"

        leaf_gate.set()
        async with asyncio.timeout(8.0):
            while rt.worker._active:
                await asyncio.sleep(0.02)

        main_res_rows = await store._db.fetchall(
            f"SELECT content_json FROM {store.t.follow_up_queue} "
            f"WHERE session_id=? AND kind='agent_result'",
            ("cancel-main",),
        )
        assert len(main_res_rows) == 1
        assert json.loads(main_res_rows[0]["content_json"])["status"] == "cancelled"
    finally:
        leaf_gate.set()
        await rt.worker.shutdown(timeout_s=2, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()
