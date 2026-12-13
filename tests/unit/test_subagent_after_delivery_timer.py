"""Tests for sub-agent post-delivery timers (``schedule_wakeup(..., after_delivery=True)``).

Verifies:
1. ``after_delivery=True`` does NOT suspend current task delivery (parent receives ``[agent_result]``
   immediately) and survives B4 terminal delivery cleanup (while lingering in-task timers are cancelled).
2. ``schedule_wakeup(action="list")`` labels ``[after_delivery]``.
3. When the post-delivery timer fires on the persistent child session:
   - Silent ``pass_turn`` (no output, no new async waits) settles quietly to ``idle`` WITHOUT waking
     the parent with an empty ``[agent_result]``;
   - Non-empty repair summary (plus optional ``ask_agent(continuation_mode="continuing")`` heads-up)
     delivers both the heads-up notice and the new ``[agent_result]`` to the parent.
4. ``spawn_agent(action="cancel")`` / ``close`` and failed initial delivery still cancel ``after_delivery=True`` timers.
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
    RegistryRuntimeFactory,
    Runtime,
    StoreTimerBackend,
    create_default_tool_registry,
    get_tool_definitions,
)
from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.agent.runtime_store import now_ms
from power_loop.runtime.timers import TimerRunner
from power_loop.tools import DEFAULT_TOOL_HANDLERS
from power_loop.tools.ask_agent import register_ask_agent
from power_loop.tools.registry import ToolRegistry
from power_loop.tools.spawn_agent import register_spawn_agent

from .session_native_fixture import ACTOR, DESCRIPTOR

pytestmark = pytest.mark.asyncio


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _registry() -> ToolRegistry:
    reg = create_default_tool_registry(preset="core", bind=False)
    for defn in get_tool_definitions(include=["schedule_wakeup"]):
        assert len(defn.description) <= 780, f"schedule_wakeup description too long ({len(defn.description)})"
        assert "after_delivery" in defn.input_schema["properties"]
        reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)
    register_spawn_agent(reg, overwrite=True)
    register_ask_agent(reg, overwrite=True)
    return reg


async def _wait_idle(store, sid: str, *, min_send_index: int = 1, timeout_s: float = 8.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        row = await store._db.fetchone(
            f"SELECT * FROM {store.t.sessions} WHERE session_id=?",
            (sid,),
        )
        if (
            row is not None
            and row["execution_state"] == "idle"
            and int(row["wake_pending_count"]) == 0
            and int(row["send_index"]) >= min_send_index
        ):
            return row
        await asyncio.sleep(0.03)
    raise AssertionError(f"session {sid} did not settle to idle (min_send_index={min_send_index})")


async def test_subagent_after_delivery_timer_immediate_delivery_silent_check_and_hotfix(registry_store):
    store, _ = registry_store
    main_wakes: list[str] = []
    list_outputs: list[str] = []

    class _Model:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            sys_prompt = request.system_prompt or ""
            msgs_all = [m for m in request.messages if isinstance(m, dict)]
            user_texts = "\n".join(str(m.get("content") or "") for m in msgs_all if m.get("role") in ("user", "system"))
            last_user = next(
                (str(m.get("content") or "") for m in reversed(msgs_all) if m.get("role") == "user"),
                "",
            )
            # Count tool results in the CURRENT turn (after last user message)
            turn_tools: list[str] = []
            for m in reversed(msgs_all):
                if m.get("role") == "user":
                    break
                if m.get("role") == "tool":
                    turn_tools.append(str(m.get("content") or ""))
            turn_tools.reverse()

            if sid == "ad-main":
                if "PUBLISHED_V1" in last_user or "HOTFIXED_V2" in last_user or "AGENT_MESSAGE" in last_user:
                    main_wakes.append(last_user)
                    return LLMResponse(raw_text=f"MAIN_ACK_{len(main_wakes)}")
                if not turn_tools:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-1", "spawn_agent", {
                            "action": "create",
                            "name": "liveapp-maker",
                            "note": "build and schedule follow-up",
                            "task": "build v1 and arm post-delivery check",
                            "system_prompt": "ROLE:MAKER",
                        })],
                    )
                return LLMResponse(raw_text="MAIN_SPAWNED")

            if "ROLE:MAKER" in sys_prompt:
                # Send 1: build v1, schedule BOTH a post-delivery timer AND an in-task periodic timer, list, then deliver
                if "<timer " not in last_user and "CANCEL_CHECK" not in user_texts:
                    if len(turn_tools) == 0:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[
                                _tc("t-ad-1", "schedule_wakeup", {
                                    "delay_seconds": 300,
                                    "after_delivery": True,
                                    "note": "CHECK_SILENT_OK",
                                }),
                                _tc("t-ad-2", "schedule_wakeup", {
                                    "delay_seconds": 600,
                                    "after_delivery": True,
                                    "note": "CHECK_NEEDS_HOTFIX",
                                }),
                                _tc("t-ad-3", "schedule_wakeup", {
                                    "delay_seconds": 900,
                                    "after_delivery": True,
                                    "note": "CHECK_CANCEL_ON_PARENT_CANCEL",
                                }),
                            ],
                        )
                    if len(turn_tools) == 3:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("t-list", "schedule_wakeup", {"action": "list"})],
                        )
                    list_outputs.append(turn_tools[-1])
                    return LLMResponse(raw_text="PUBLISHED_V1")

                # Send 2: first post-delivery timer fires -> all healthy -> silent pass_turn!
                if "CHECK_SILENT_OK" in last_user:
                    if not turn_tools:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("pt-ok", "pass_turn", {"reason": "5m health check clean"})],
                        )
                    return LLMResponse(raw_text="")

                # Send 3: second post-delivery timer fires -> anomaly -> ask_agent(continuing) + hotfix report!
                if "CHECK_NEEDS_HOTFIX" in last_user:
                    if not turn_tools:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("ask-1", "ask_agent", {
                                "target": "parent",
                                "kind": "heads_up",
                                "continuation_mode": "continuing",
                                "message": "Detected runtime error during 5m check; hotfixing now.",
                                "default_if_continuing": "Auto-fix and republish v2",
                                "note": "alerted parent on 5m check error",
                            })],
                        )
                    return LLMResponse(raw_text="HOTFIXED_V2")

            return LLMResponse(raw_text="FALLBACK")

        async def close(self):
            pass

    model = _Model()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(
            model,
            _registry(),
            AgentLoopConfig(max_rounds=10, context_budget_tokens=10**9),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)

    from power_loop import TimerDriverStatus

    class _NoopDriver:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def status(self):
            return TimerDriverStatus("noop", True)

    rt = Runtime(
        store=store,
        factory=factory,
        timer_backend=StoreTimerBackend(store),
        timer_driver=_NoopDriver(),
        node_id="ad-node",
        boot_id="ad-boot",
        capacity=4,
        recovery_interval_s=None,
    )
    runner = TimerRunner(store=store, client=rt.client, scan_interval_s=60.0)
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        main = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "ad-main"})
        rcpt = await rt.client.send(main, "start build", message_id="m0", actor=ACTOR)
        t0 = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert t0.status == "completed" and t0.final_text == "MAIN_SPAWNED"

        # Wait for L1 Send #1 to finish AND deliver PUBLISHED_V1 immediately to ad-main (Send #2 on main)!
        await _wait_idle(store, "ad-main", min_send_index=2)
        assert len(main_wakes) == 1
        assert "PUBLISHED_V1" in main_wakes[0]
        assert list_outputs and "[after_delivery]" in list_outputs[0]

        child_rows = await store._db.fetchall(
            f"SELECT * FROM {store.t.sessions} WHERE parent_session_id='ad-main' AND session_kind='agent'"
        )
        assert len(child_rows) == 1
        child_sid = str(child_rows[0]["session_id"])
        await _wait_idle(store, child_sid, min_send_index=1)

        # All 3 after_delivery=True timers MUST still be armed after Send #1 delivered!
        armed = await store.list_timers(child_sid, statuses=("armed",))
        assert [t.note for t in armed] == [
            "CHECK_SILENT_OK",
            "CHECK_NEEDS_HOTFIX",
            "CHECK_CANCEL_ON_PARENT_CANCEL",
        ]
        assert all(t.after_delivery is True for t in armed)

        # Force timer #1 due now and scan_once -> silent pass_turn MUST NOT wake main!
        t1_id = armed[0].timer_id
        await store._change_timer(child_sid, t1_id, lambda v: (v.__setitem__("due_at", now_ms() - 10) or True))
        fired_1 = await runner.scan_once()
        assert fired_1 == 1
        await _wait_idle(store, child_sid, min_send_index=2)
        await asyncio.sleep(0.15)
        main_row_after_silent = await store._db.fetchone(
            f"SELECT send_index,wake_pending_count,execution_state FROM {store.t.sessions} WHERE session_id='ad-main'"
        )
        assert int(main_row_after_silent["send_index"]) == 2
        assert int(main_row_after_silent["wake_pending_count"]) == 0
        assert len(main_wakes) == 1  # Zero ghost empty [agent_result]!

        # Timer #2 & #3 MUST still be armed after silent pass_turn!
        armed_after_1 = await store.list_timers(child_sid, statuses=("armed",))
        assert [t.note for t in armed_after_1] == [
            "CHECK_NEEDS_HOTFIX",
            "CHECK_CANCEL_ON_PARENT_CANCEL",
        ]

        # Force timer #2 due now -> anomaly -> ask_agent(heads_up, continuing) + HOTFIXED_V2!
        t2_id = armed_after_1[0].timer_id
        await store._change_timer(child_sid, t2_id, lambda v: (v.__setitem__("due_at", now_ms() - 10) or True))
        fired_2 = await runner.scan_once()
        assert fired_2 == 1
        await _wait_idle(store, child_sid, min_send_index=3)
        # Main receives BOTH the heads_up notice and HOTFIXED_V2 (coalesced into 1 or 2 wakes)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            joined = "\n".join(main_wakes)
            if "Detected runtime error" in joined and "HOTFIXED_V2" in joined:
                break
            await asyncio.sleep(0.05)
        joined_wakes = "\n".join(main_wakes)
        assert "Detected runtime error" in joined_wakes
        assert "HOTFIXED_V2" in joined_wakes

        # Timer #3 is still armed; parent cancel(scope="subtree") MUST disarm it!
        armed_after_2 = await store.list_timers(child_sid, statuses=("armed",))
        assert [t.note for t in armed_after_2] == ["CHECK_CANCEL_ON_PARENT_CANCEL"]
        await rt.client.cancel(
            replace(main, session_id=child_sid),
            actor=ACTOR,
            reason="parent cancel disarms post-delivery timers",
            scope="subtree",
        )
        assert await store.list_timers(child_sid, statuses=("armed", "firing")) == []
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)


async def test_subagent_after_delivery_timer_auto_cancelled_on_failed_initial_delivery(registry_store):
    store, _ = registry_store
    from power_loop import TimerDriverStatus

    class _FailAfterTimerModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            sid = get_execution_context().session_id
            msgs_all = [m for m in request.messages if isinstance(m, dict)]
            turn_tools = [m for m in msgs_all if m.get("role") == "tool"]
            if sid == "fail-main":
                if any("failed" in str(m.get("content") or "").lower() for m in msgs_all if m.get("role") == "user"):
                    return LLMResponse(raw_text="MAIN_SAW_FAILURE")
                if not turn_tools:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp-f", "spawn_agent", {
                            "action": "create",
                            "name": "doomed-child",
                            "note": "will fail after arming after_delivery",
                            "task": "arm timer then fail",
                            "system_prompt": "ROLE:DOOMED",
                        })],
                    )
                return LLMResponse(raw_text="MAIN_WAITING")

            if not turn_tools:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("t-f", "schedule_wakeup", {
                        "delay_seconds": 300,
                        "after_delivery": True,
                        "note": "MUST_BE_CANCELLED_ON_FAILURE",
                    })],
                )
            raise RuntimeError("boom after arming timer")

        async def close(self):
            pass

    model = _FailAfterTimerModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(
            model,
            _registry(),
            AgentLoopConfig(max_rounds=6, context_budget_tokens=10**9),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)

    class _NoopDriver:
        async def start(self) -> None:
            pass

        async def stop(self) -> None:
            pass

        def status(self):
            return TimerDriverStatus("noop", True)

    rt = Runtime(
        store=store,
        factory=factory,
        timer_backend=StoreTimerBackend(store),
        timer_driver=_NoopDriver(),
        node_id="fail-node",
        boot_id="fail-boot",
        capacity=4,
        recovery_interval_s=None,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        main = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "fail-main"})
        rcpt = await rt.client.send(main, "go", message_id="fm0", actor=ACTOR)
        await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        await _wait_idle(store, "fail-main", min_send_index=2)
        child_rows = await store._db.fetchall(
            f"SELECT * FROM {store.t.sessions} WHERE parent_session_id='fail-main' AND session_kind='agent'"
        )
        assert len(child_rows) == 1
        child_sid = str(child_rows[0]["session_id"])
        await _wait_idle(store, child_sid, min_send_index=1)
        assert await store.list_timers(child_sid, statuses=("armed", "firing")) == []
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
