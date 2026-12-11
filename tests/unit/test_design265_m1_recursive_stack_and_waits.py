"""Design 265 M1 unit & parity tests (SQLite / PostgreSQL 16 / MySQL 8.4).

Covers:
1. Recursive Agent stack depth guard (max_agent_depth=2, L0 -> L1 -> L2, stack-top spawn_agent hiding).
2. Unified waiting_continuation closure for background_run + pass_turn, child timers + pass_turn,
   and multi-level recursive waiting_continuation (L1 waiting on idle waiting L2).
3. Dialect-exact timer prefix matching (PG en_US.utf8 LIKE 'timer:%' + text_pattern_ops,
   SQLite/MySQL >= 'timer:' AND < 'timer;') & auto-cancel of lingering periodic timers on final delivery.
4. Blocking ask_agent fast-reply race prevention (Condition 4) and abnormal chain settlement (B2C).
5. Subtree cancel(scope='subtree', only_linked=False) and set_lifecycle('closed', close_descendants=True)
   clearing idle waiting_continuation descendants and their timers.
6. Route runtime-flag idempotency stripping on retried create_child & existing v18 index catch-up.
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
    StoreTimerBackend,
    TargetRef,
    TimerContext,
    TrustedActor,
    create_default_tool_registry,
    get_tool_definitions,
)
from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.agent.runtime_store import ChildSpec, RuntimeInputStore, now_ms
from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.pricing import Free
from power_loop.runtime.store.schema import StoreSchemaError
from power_loop.runtime.store.task_schema import ensure_task_schema, verify_task_schema
from power_loop.tools import DEFAULT_TOOL_HANDLERS
from power_loop.tools.registry import ToolRegistry
from power_loop.tools.spawn_agent import register_spawn_agent

from .session_native_fixture import ACTOR, DESCRIPTOR, target

pytestmark = pytest.mark.asyncio


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _full_registry(extra_tools: list[tuple[ToolDefinition, Any]] | None = None) -> ToolRegistry:
    reg = create_default_tool_registry(preset="core", bind=False)
    for defn in get_tool_definitions(include=["schedule_wakeup", "background_run"]):
        reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)
    register_spawn_agent(reg, overwrite=True)
    for defn, handler in extra_tools or ():
        reg.register(defn, handler, overwrite=True)
    return reg


async def test_m1_recursive_agent_stack_depth_guard_and_waiting_closure(registry_store):
    """max_agent_depth=2: L0 -> L1 -> L2 succeeds; L2 hides spawn_agent & rejects direct create;
    L1 waits in waiting_continuation while L2 runs (even while L2 waits on a background tool) and
    L0 receives ONE final agent_result after L2 -> L1 settle."""
    store, _ = registry_store
    bg_entered = asyncio.Event()
    bg_release = asyncio.Event()
    seen_tools_by_role: dict[str, list[str]] = {}
    main_results: list[str] = []

    async def slow_probe(label: str = "x") -> str:
        bg_entered.set()
        await bg_release.wait()
        return f"BG_DONE:{label}"

    slow_defn = ToolDefinition(
        name="slow_probe",
        description="Async-capable slow probe tool.",
        input_schema={"type": "object", "properties": {"label": {"type": "string"}}},
        pricing=Free("test_fixture"),
        async_capable=True,
    )

    class _StackModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            sys_prompt = request.system_prompt or ""
            tools = [t["function"]["name"] for t in (request.tools or []) if isinstance(t, dict) and "function" in t]
            msgs = "\n".join(str(m.get("content") or "") for m in request.messages if isinstance(m, dict))
            tool_res_count = sum(1 for m in request.messages if isinstance(m, dict) and m.get("role") == "tool")

            if sid == "stack-main":
                seen_tools_by_role["L0"] = tools
                if "L1_FINAL_WITH_BG_DONE" in msgs or "agent_result" in msgs:
                    main_results.append(msgs)
                    return LLMResponse(raw_text="MAIN_GOT_L1_FINAL")
                if tool_res_count == 0:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("c-l0", "spawn_agent", {
                            "task": "delegate to L2",
                            "system_prompt": "ROLE:L1",
                        })],
                    )
                return LLMResponse(raw_text="MAIN_WAIT")

            if "ROLE:L1" in sys_prompt:
                seen_tools_by_role["L1"] = tools
                if "L2_FINAL_WITH_BG_DONE" in msgs:
                    return LLMResponse(raw_text="L1_FINAL_WITH_BG_DONE")
                if tool_res_count == 0:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("c-l1", "spawn_agent", {
                            "task": "run background probe",
                            "system_prompt": "ROLE:L2",
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("p-l1", "pass_turn", {"reason": "waiting for L2"})],
                )

            if "ROLE:L2" in sys_prompt:
                seen_tools_by_role["L2"] = tools
                if "BG_DONE:deep" in msgs:
                    return LLMResponse(raw_text="L2_FINAL_WITH_BG_DONE")
                if tool_res_count == 0:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("c-l2-bg", "background_run", {
                            "action": "tool",
                            "tool": "slow_probe",
                            "args": {"label": "deep"},
                        })],
                    )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("p-l2", "pass_turn", {"reason": "waiting for bg"})],
                )

            return LLMResponse(raw_text="unexpected")

        async def close(self):
            pass

    model = _StackModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(
            model,
            _full_registry([(slow_defn, slow_probe)]),
            AgentLoopConfig(context_budget_tokens=10**9),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="stack-node",
        boot_id="stack-boot",
        capacity=6,
        recovery_interval_s=None,
        timers_enabled=False,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
        main = await rt.client.create_session(root_desc, actor=ACTOR, options={"session_id": "stack-main"})
        rcpt = await rt.client.send(main, "start", message_id="m0", actor=ACTOR)
        t1 = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert t1.status == "completed" and t1.final_text == "MAIN_WAIT"

        # Wait until L2's background tool is actively blocked on bg_release.
        await asyncio.wait_for(bg_entered.wait(), timeout=8.0)

        # Wait for BOTH L1 and L2 to finish send #1 and settle to idle waiting_continuation.
        deadline = time.monotonic() + 8.0
        l1_row = l2_row = None
        while time.monotonic() < deadline:
            l1_rows = await store._db.fetchall(
                f"SELECT * FROM {store.t.sessions} WHERE parent_session_id=? AND session_kind='agent'",
                ("stack-main",),
            )
            if l1_rows:
                l1_row = l1_rows[0]
                l2_rows = await store._db.fetchall(
                    f"SELECT * FROM {store.t.sessions} WHERE parent_session_id=? AND session_kind='agent'",
                    (l1_row["session_id"],),
                )
                if l2_rows:
                    l2_row = l2_rows[0]
                    if l1_row["execution_state"] == "idle" and l2_row["execution_state"] == "idle":
                        break
            await asyncio.sleep(0.05)

        assert l1_row is not None and l2_row is not None
        assert l1_row["execution_state"] == "idle"
        assert l2_row["execution_state"] == "idle"
        # Tool visibility contract: L0 & L1 have spawn_agent; L2 (stack top) hides spawn_agent!
        assert "spawn_agent" in seen_tools_by_role["L0"]
        assert "spawn_agent" in seen_tools_by_role["L1"]
        assert "spawn_agent" not in seen_tools_by_role["L2"]
        assert "schedule_wakeup" in seen_tools_by_role["L1"]
        assert "schedule_wakeup" in seen_tools_by_role["L2"]

        # Neither L1 nor L2 may have prematurely delivered agent_result to their parent!
        assert main_results == []
        l1_q = await store._db.fetchone(
            f"SELECT status,terminal_status FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND item_id=?",
            (l1_row["session_id"], l1_row["start_input_message_id"]),
        )
        l2_q = await store._db.fetchone(
            f"SELECT status,terminal_status FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND item_id=?",
            (l2_row["session_id"], l2_row["start_input_message_id"]),
        )
        assert l1_q["status"] == "waiting_continuation" and l1_q["terminal_status"] is None
        assert l2_q["status"] == "waiting_continuation" and l2_q["terminal_status"] is None

        # Verify L2 cannot bypass stack depth via direct RuntimeInputStore.create_child!
        port = rt.client.inputs
        l2_sid = str(l2_row["session_id"])
        l2_seq = await store.append_message(
            l2_sid,
            role="assistant",
            content="",
            tool_calls=[_tc("illegal-l3", "spawn_agent", {"task": "forbidden"})],
            send_index=1,
            round_index=99,
        )
        l2_call_ref = await store.message_ref(l2_sid, l2_seq)
        l2_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, l2_sid, l2_call_ref, "illegal-l3")
        with pytest.raises(RuntimeRequestError, match="execution_role_forbids_subagent"):
            await port.create_child(
                replace(root_desc, config={**dict(root_desc.config), "agent_depth": 3, "max_agent_depth": 2}),
                parent=TargetRef(store.store_id, l2_sid),
                actor=l2_actor,
                call_ref=l2_call_ref,
                tool_call_id="illegal-l3",
                body="should fail",
            )

        # Now release background probe -> L2 wakes & completes -> L1 wakes & completes -> L0 gets ONE result!
        bg_release.set()
        l1_res = await rt.client.wait(
            InputRef(store.store_id, str(l1_row["session_id"]), str(l1_row["start_input_message_id"])),
            actor=ACTOR,
            deadline_ms=now_ms() + 8000,
        )
        assert l1_res.status == "completed"
        assert l1_res.final_text == "L1_FINAL_WITH_BG_DONE"

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not main_results:
            await asyncio.sleep(0.05)
        assert len(main_results) == 1
        assert "L1_FINAL_WITH_BG_DONE" in main_results[0]
    finally:
        bg_release.set()
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


async def test_m1_subagent_timer_pass_turn_and_terminal_periodic_cleanup(registry_store):
    """Subagent schedules a one-shot timer + periodic timer and calls pass_turn:
    - Does NOT prematurely deliver agent_result to main.
    - TimerRunner fires one-shot timer (verified across SQLite / PG en_US.utf8 / MySQL).
    - When subagent completes on send #2, lingering periodic timer is auto-cancelled in _final_tx."""
    store, _ = registry_store
    main_results: list[str] = []

    class _TimerSubModel:
        async def complete(self, request, **_kwargs):
            from power_loop.core.execution_context import get_execution_context

            ctx = get_execution_context()
            sid = ctx.session_id
            msgs = "\n".join(str(m.get("content") or "") for m in request.messages if isinstance(m, dict))
            tool_res_count = sum(1 for m in request.messages if isinstance(m, dict) and m.get("role") == "tool")

            if sid == "tmr-main":
                if "SUB_TIMER_COMPLETE" in msgs:
                    main_results.append(msgs)
                    return LLMResponse(raw_text="MAIN_DONE")
                if tool_res_count == 0:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("m-sp", "spawn_agent", {
                            "task": "arm timers then wait",
                            "system_prompt": "ROLE:TIMER_SUB",
                        })],
                    )
                return LLMResponse(raw_text="MAIN_WAIT")

            if "wake-now" in msgs:
                return LLMResponse(raw_text="SUB_TIMER_COMPLETE")
            if tool_res_count == 0:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        _tc("t1", "schedule_wakeup", {
                            "action": "schedule", "delay_seconds": 60, "note": "wake-now",
                        }),
                        _tc("t2", "schedule_wakeup", {
                            "action": "schedule", "delay_seconds": 300, "every_seconds": 60,
                            "note": "periodic-check",
                        }),
                    ],
                )
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("pt", "pass_turn", {"reason": "waiting for timer"})],
            )

        async def close(self):
            pass

    model = _TimerSubModel()
    factory = RegistryRuntimeFactory()

    async def _build(_d, _c):
        return ExecutionEnvironment(model, _full_registry(), AgentLoopConfig(context_budget_tokens=10**9))

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="tmr-node",
        boot_id="tmr-boot",
        capacity=4,
        recovery_interval_s=None,
        timers_enabled=True,
    )
    await rt.worker.start()
    await rt.timer_driver.stop()  # Drive scan_once deterministically!
    try:
        main = await rt.client.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "tmr-main"})
        rcpt = await rt.client.send(main, "go", message_id="m1", actor=ACTOR)
        await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)

        # Wait for subagent send #1 to arm both timers and become idle waiting_continuation.
        deadline = time.monotonic() + 8.0
        sub_row = None
        while time.monotonic() < deadline:
            rows = await store._db.fetchall(
                f"SELECT * FROM {store.t.sessions} WHERE parent_session_id=? AND session_kind='agent'",
                ("tmr-main",),
            )
            if rows and rows[0]["execution_state"] == "idle":
                sub_row = rows[0]
                break
            await asyncio.sleep(0.05)
        assert sub_row is not None
        sub_sid = str(sub_row["session_id"])
        route = json.loads(sub_row["result_route_json"])
        assert route.get("has_async_waits") is True
        assert route.get("has_timers") is True
        assert main_results == []

        armed = await store.list_timers(sub_sid)
        assert len(armed) == 2
        oneshot = next(t for t in armed if t.note == "wake-now")
        periodic = next(t for t in armed if t.note == "periodic-check")

        # Fast-forward one-shot timer due_at so scan_once() fires it immediately (proves PG en_US.utf8 prefix!).
        assert await store.transition_timer(
            sub_sid, oneshot.timer_id, from_status="armed", to_status="armed", due_at=1,
        )
        fired_count = await rt.timer_driver.scan_once()
        assert fired_count == 1

        sub_res = await rt.client.wait(
            InputRef(store.store_id, sub_sid, str(sub_row["start_input_message_id"])),
            actor=ACTOR,
            deadline_ms=now_ms() + 8000,
        )
        assert sub_res.status == "completed"
        assert sub_res.final_text == "SUB_TIMER_COMPLETE"

        # Periodic timer MUST have been auto-cancelled in _final_tx!
        p_after = await store.get_timer(sub_sid, periodic.timer_id)
        assert p_after is not None and p_after.status == "cancelled"
        assert await store.list_timers(sub_sid) == []

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not main_results:
            await asyncio.sleep(0.05)
        assert len(main_results) == 1
        assert await rt.timer_driver.scan_once() == 0
    finally:
        await rt.worker.shutdown(timeout_s=3, cancel_running=True)
        await rt.client.aclose()
        await rt.transport.aclose()


async def test_m1_condition4_fast_reply_race_and_abnormal_chain_settlement(registry_store):
    """Condition 4 fast-reply race prevention + B2C abnormal chain settlement."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await target(port, "c4-parent")

    # 1) Blocking ask_agent ended via pass_turn with NO absorbed reply -> waiting_continuation
    c1_start = InputRef(store.store_id, "c4-child-wait", "c1-in")
    c1 = await port.create_session(
        DESCRIPTOR, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c1_start, "result_kind": "agent_result"},
        options={"session_id": "c4-child-wait", "start_input": c1_start},
    )
    await port.accept(c1, "work", message_id="c1-in", actor=ACTOR)
    b1 = await port.claim(c1, node_id="n1", boot_id="b1")
    async with store._db.transaction() as tx:
        srow = await tx.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (c1.session_id,))
        await port._mark_session_has_async_waits_tx(
            tx, srow, awaiting_reply_send_index=1, awaiting_reply_after_seq=2,
        )
    fin1 = await port.final(b1, status="completed", final_text="asking parent", turn_passed=True, max_absorbed_follow_up_seq=0)
    assert fin1.result_ref is None  # Deferred!
    q1 = await store._db.fetchone(
        f"SELECT status,terminal_status FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id=?",
        (c1.session_id, "c1-in"),
    )
    assert q1["status"] == "waiting_continuation" and q1["terminal_status"] is None

    # Now wake c1 on send #2 and fail abnormally -> BOTH c1-in (waiting) AND c1-reply (consumed) settle as failed! (B2C)
    await port.accept(c1, "parent reply", message_id="c1-reply", actor=ACTOR)
    b1_s2 = await port.claim(c1, node_id="n1", boot_id="b1")
    fin1_fail = await port.final(
        b1_s2, status="failed", final_text="", error="boom", error_code="runtime_error",
    )
    assert fin1_fail.result_ref is not None
    q_rows = await store._db.fetchall(
        f"SELECT item_id,status,terminal_status FROM {store.t.follow_up_queue} "
        "WHERE session_id=? ORDER BY id ASC",
        (c1.session_id,),
    )
    assert [(r["item_id"], r["status"], r["terminal_status"]) for r in q_rows] == [
        ("c1-in", "delivered", "failed"),
        ("c1-reply", "delivered", "failed"),
    ]

    # 2) Fast parent reply absorbed in SAME send (max_absorbed_follow_up_seq=4 > after_seq=2) -> NO deadlock!
    c2_start = InputRef(store.store_id, "c4-child-fast", "c2-in")
    c2 = await port.create_session(
        DESCRIPTOR, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c2_start, "result_kind": "agent_result"},
        options={"session_id": "c4-child-fast", "start_input": c2_start},
    )
    await port.accept(c2, "work", message_id="c2-in", actor=ACTOR)
    b2 = await port.claim(c2, node_id="n1", boot_id="b1")
    async with store._db.transaction() as tx:
        srow2 = await tx.fetchone(f"SELECT * FROM {store.t.sessions} WHERE session_id=?", (c2.session_id,))
        await port._mark_session_has_async_waits_tx(
            tx, srow2, awaiting_reply_send_index=1, awaiting_reply_after_seq=2,
        )
    fin2 = await port.final(
        b2, status="completed", final_text="finished with fast reply",
        turn_passed=True, max_absorbed_follow_up_seq=4,
    )
    assert fin2.result_ref is not None  # Delivered immediately!


async def test_m1_subtree_cancel_and_close_clear_idle_waiting_descendants_and_timers(registry_store):
    """cancel(scope='subtree', only_linked=False) and set_lifecycle('closed', close_descendants=True)
    both clear idle waiting_continuation descendants and cancel all armed timers."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    backend = StoreTimerBackend(store)

    async def build_waiting_tree(prefix: str):
        l0 = await target(port, f"{prefix}-l0")
        l1_start = InputRef(store.store_id, f"{prefix}-l1", "in-l1")
        l1 = await port.create_session(
            DESCRIPTOR, actor=ACTOR, parent=l0, cancel_propagation="independent",
            result_route={"target": l0, "input_ref": l1_start, "result_kind": "agent_result"},
            options={"session_id": f"{prefix}-l1", "start_input": l1_start},
        )
        l2_start = InputRef(store.store_id, f"{prefix}-l2", "in-l2")
        l2 = await port.create_session(
            DESCRIPTOR, actor=ACTOR, parent=l1, cancel_propagation="independent",
            result_route={"target": l1, "input_ref": l2_start, "result_kind": "agent_result"},
            options={"session_id": f"{prefix}-l2", "start_input": l2_start},
        )
        l2_idle = await target(port, f"{prefix}-l2-idle", parent=l1)
        # Put BOTH l1 and l2 into idle waiting_continuation with armed timers!
        for t_ref, mid in ((l2, "in-l2"), (l1, "in-l1")):
            await port.accept(t_ref, "wait", message_id=mid, actor=ACTOR)
            b = await port.claim(t_ref, node_id="n1", boot_id="b1")
            await backend.create(TimerContext(store.store_id, t_ref.session_id, ACTOR), due_at_ms=1, note="t")
            fin = await port.final(b, status="completed", final_text="waiting")
            assert fin.result_ref is None
        return l0, l1, l2, l2_idle

    # Case A: cancel(l1, scope='subtree', only_linked=False) clears l1 & l2 waiting + timers, keeps l1 open
    # AND keeps sessions.pending_count / pending_bytes strictly reconciled with follow_up_queue (B-M1-2)!
    _l0a, l1a, l2a, _l2ia = await build_waiting_tree("subcan")
    await port.cancel(l1a, actor=ACTOR, scope="subtree", only_linked=False, reason="redirect")
    assert await store.list_timers(l1a.session_id) == []
    assert await store.list_timers(l2a.session_id) == []
    for sid, mid in ((l1a.session_id, "in-l1"), (l2a.session_id, "in-l2")):
        q = await store._db.fetchone(
            f"SELECT status,terminal_status FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id=?",
            (sid, mid),
        )
        assert q["status"] == "delivered" and q["terminal_status"] == "cancelled"
    l1a_sess = await store._db.fetchone(
        f"SELECT lifecycle,pending_count,pending_bytes FROM {store.t.sessions} WHERE session_id=?",
        (l1a.session_id,),
    )
    l1a_pend = await store._db.fetchall(
        f"SELECT content_bytes FROM {store.t.follow_up_queue} WHERE session_id=? AND status='pending'",
        (l1a.session_id,),
    )
    assert l1a_sess["lifecycle"] == "open"
    assert int(l1a_sess["pending_count"]) == len(l1a_pend)
    assert int(l1a_sess["pending_bytes"]) == sum(int(r["content_bytes"]) for r in l1a_pend)

    # Case B: set_lifecycle(l1, 'closed', subtree='all', close_descendants=True) closes l1, l2 & l2_idle + timers!
    _l0b, l1b, l2b, l2ib = await build_waiting_tree("subcls")
    await port.set_lifecycle(
        l1b, "closed", actor=ACTOR, inflight="abort", subtree="all",
        reason="done_close", close_descendants=True,
    )
    for t_ref in (l1b, l2b, l2ib):
        assert (await store.get_session(t_ref.session_id)).lifecycle == "closed"
    assert await store.list_timers(l1b.session_id) == []
    assert await store.list_timers(l2b.session_id) == []
    for sid, mid in ((l1b.session_id, "in-l1"), (l2b.session_id, "in-l2")):
        q = await store._db.fetchone(
            f"SELECT status,terminal_status FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id=?",
            (sid, mid),
        )
        assert q["status"] == "delivered" and q["terminal_status"] == "cancelled"

    # Case C (B-M1-3):
    # C1) Closed intermediate node L2 must NOT hide open grandchild L3 & its armed timer from close_descendants BFS!
    c1_l0 = await target(port, "bfs-closed-l0")
    c1_l1 = await target(port, "bfs-closed-l1", parent=c1_l0)
    c1_l2 = await target(port, "bfs-closed-l2", parent=c1_l1)
    c1_l3 = await target(port, "bfs-closed-l3", parent=c1_l2)
    await backend.create(TimerContext(store.store_id, c1_l3.session_id, ACTOR), due_at_ms=1, note="deep-tmr")
    await port.set_lifecycle(c1_l2, "closed", actor=ACTOR, inflight="abort", subtree="none")
    assert (await store.get_session(c1_l2.session_id)).lifecycle == "closed"
    assert (await store.get_session(c1_l3.session_id)).lifecycle == "open"
    await port.set_lifecycle(
        c1_l1, "closed", actor=ACTOR, inflight="abort", subtree="all",
        reason="cascade_through_closed", close_descendants=True,
    )
    assert (await store.get_session(c1_l3.session_id)).lifecycle == "closed"
    assert await store.list_timers(c1_l3.session_id) == []

    # C2) inflight='drain' + close_descendants=True must NOT put running descendants in stopped_map!
    c2_l0 = await target(port, "drain-l0")
    c2_l1 = await target(port, "drain-l1", parent=c2_l0)
    await port.accept(c2_l1, "work", message_id="d-m1", actor=ACTOR)
    assert await port.claim(c2_l1, node_id="n1", boot_id="b1") is not None
    _st_d, stopped_map_d, _ = await port.set_lifecycle(
        c2_l0, "closed", actor=ACTOR, inflight="drain", subtree="all",
        reason="drain_close", close_descendants=True, _with_effects=True,
    )
    assert c2_l1.session_id not in stopped_map_d
    d1_row = await store._db.fetchone(
        f"SELECT lifecycle,cancel_seq,cancel_by FROM {store.t.sessions} WHERE session_id=?",
        (c2_l1.session_id,),
    )
    assert d1_row["lifecycle"] == "closed" and int(d1_row["cancel_seq"]) == 0 and d1_row["cancel_by"] is None

    # C3) set_lifecycle('suspended', subtree='all') must NOT falsely report untouched idle waiting children!
    s0, s1, _s2, _s2i = await build_waiting_tree("susp")
    st_susp = await port.set_lifecycle(s0, "suspended", actor=ACTOR, inflight="abort", subtree="all")
    assert st_susp.stopped_descendant_ids == ()
    assert len(await store.list_timers(s1.session_id)) == 1


async def test_m1_depth_guard_blocks_omitted_depth_and_create_many_bypass(registry_store):
    """B-M1-1: Neither create_child nor create_many may bypass max_agent_depth by omitting/spoofing agent_depth."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    root_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 0, "max_agent_depth": 2})
    r0 = await port.create_session(root_desc, actor=ACTOR, options={"session_id": "dg-r0"})
    r0_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, r0.session_id)
    r0_seq = await store.append_message(
        r0.session_id, role="assistant", content="",
        tool_calls=[_tc("c-l1", "spawn_agent", {"task": "l1"})],
    )
    r0_ref = await store.message_ref(r0.session_id, r0_seq)
    l1_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), "agent_depth": 1, "max_agent_depth": 2})
    l1, _, _ = await port.create_child(
        l1_desc, parent=r0, actor=r0_actor, call_ref=r0_ref, tool_call_id="c-l1", body="l1",
    )
    l1_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, l1.session_id)
    l1_seq = await store.append_message(
        l1.session_id, role="assistant", content="",
        tool_calls=[
            _tc("c-omit", "spawn_agent", {"task": "omit"}),
            _tc("c-none", "spawn_agent", {"task": "none"}),
            _tc("c-bool", "spawn_agent", {"task": "bool"}),
            _tc("c-low", "spawn_agent", {"task": "low"}),
            _tc("c-widen", "spawn_agent", {"task": "widen"}),
        ],
    )
    l1_ref = await store.message_ref(l1.session_id, l1_seq)

    # Omitting agent_depth at expected depth=2 MUST fail (cannot spoof depth=1)!
    with pytest.raises(RuntimeRequestError, match="child cannot lower agent_depth"):
        await port.create_child(
            replace(DESCRIPTOR, config={"max_agent_depth": 2}),
            parent=l1, actor=l1_actor, call_ref=l1_ref, tool_call_id="c-omit", body="omit",
        )
    with pytest.raises(RuntimeRequestError, match="child cannot lower agent_depth"):
        await port.create_child(
            replace(DESCRIPTOR, config={"agent_depth": None, "max_agent_depth": 2}),
            parent=l1, actor=l1_actor, call_ref=l1_ref, tool_call_id="c-none", body="none",
        )
    with pytest.raises(RuntimeRequestError, match="invalid_agent_depth"):
        await port.create_child(
            replace(DESCRIPTOR, config={"agent_depth": True, "max_agent_depth": 2}),
            parent=l1, actor=l1_actor, call_ref=l1_ref, tool_call_id="c-bool", body="bool",
        )
    with pytest.raises(RuntimeRequestError, match="child cannot lower agent_depth"):
        await port.create_child(
            replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 2}),
            parent=l1, actor=l1_actor, call_ref=l1_ref, tool_call_id="c-low", body="low",
        )
    with pytest.raises(RuntimeRequestError, match="child cannot widen max_agent_depth"):
        await port.create_child(
            replace(DESCRIPTOR, config={"agent_depth": 2, "max_agent_depth": 5}),
            parent=l1, actor=l1_actor, call_ref=l1_ref, tool_call_id="c-widen", body="widen",
        )

    # create_many MUST also enforce agent depth / role guards!
    r1_one = await port.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 1}),
        actor=ACTOR, options={"session_id": "dg-single-r0"},
    )
    l1_one = await port.create_session(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 1}),
        actor=ACTOR, parent=r1_one, options={"session_id": "dg-single-l1"},
    )
    with pytest.raises(RuntimeRequestError, match="execution_role_forbids_subagent"):
        await port.create_many(
            parent=l1_one,
            actor=TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, l1_one.session_id),
            specs=[ChildSpec(
                session_id="dg-illegal-l2",
                message_id="m-illegal",
                body="illegal",
                descriptor=replace(DESCRIPTOR, config={"agent_depth": 0, "max_agent_depth": 5}),
                result_kind="agent_result",
            )],
            node_id="n1", boot_id="b1", can_execute=False, free_slots=0,
        )


async def test_m1_oneshot_timer_in_send2_does_not_keep_earlier_periodic_timer_hanging(registry_store):
    """NB-M1-1: Creating+cancelling a one-shot timer in send #2 does not force an earlier periodic timer
    to suspend natural completion (turn_passed=False); terminal delivery cancels the periodic timer."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    backend = StoreTimerBackend(store)
    parent = await target(port, "nb1-parent")
    c_start = InputRef(store.store_id, "nb1-child", "nb1-in")
    child = await port.create_session(
        DESCRIPTOR, actor=ACTOR, parent=parent,
        result_route={"target": parent, "input_ref": c_start, "result_kind": "agent_result"},
        options={"session_id": "nb1-child", "start_input": c_start},
    )
    # Send #1: arm periodic timer T1 -> suspends into waiting_continuation
    await port.accept(child, "start", message_id="nb1-in", actor=ACTOR)
    b1 = await port.claim(child, node_id="n1", boot_id="b1")
    t1 = await backend.create(
        TimerContext(store.store_id, child.session_id, ACTOR),
        delay_s=300, interval_s=60, note="periodic",
    )
    fin1 = await port.final(b1, status="completed", final_text="waiting", turn_passed=True)
    assert fin1.result_ref is None

    # Send #2: arm AND cancel a one-shot timer T2, then complete naturally (turn_passed=False)!
    await port.accept(child, "wake", message_id="nb1-wake", actor=ACTOR)
    b2 = await port.claim(child, node_id="n1", boot_id="b1")
    t2 = await backend.create(
        TimerContext(store.store_id, child.session_id, ACTOR),
        delay_s=30, note="oneshot",
    )
    assert await backend.cancel(TimerContext(store.store_id, child.session_id, ACTOR), t2.timer_id)
    fin2 = await port.final(b2, status="completed", final_text="all done", turn_passed=False)
    assert fin2.result_ref is not None
    assert (await store.get_timer(child.session_id, t1.timer_id)).status == "cancelled"


async def test_m1_create_child_idempotency_and_existing_v18_index_catchup(registry_store):
    """Retried create_child tolerates runtime route flags; ensure_task_schema recreates missing
    idx_runtime_state_key on an existing v18 store."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    parent = await target(port, "idem-p")
    parent_actor = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, parent.session_id)
    seq = await store.append_message(
        parent.session_id, role="assistant", content="",
        tool_calls=[_tc("c-idem", "spawn_agent", {"task": "work"})],
    )
    call_ref = await store.message_ref(parent.session_id, seq)

    child, start, r1 = await port.create_child(
        DESCRIPTOR, parent=parent, actor=parent_actor, call_ref=call_ref,
        tool_call_id="c-idem", body="work",
    )
    assert r1.newly_accepted is True
    # Stamp runtime flags onto child's result_route_json (simulating child creating a timer).
    await StoreTimerBackend(store).create(
        TimerContext(store.store_id, child.session_id, ACTOR), delay_s=60, note="t",
    )
    # Retry identical create_child -> must NOT raise creation_conflict!
    child2, start2, r2 = await port.create_child(
        DESCRIPTOR, parent=parent, actor=parent_actor, call_ref=call_ref,
        tool_call_id="c-idem", body="work",
    )
    assert child2 == child and start2 == start and r2.newly_accepted is False

    # Verify missing idx_runtime_state_key is caught by verify_task_schema and recreated by ensure_task_schema!
    prefix = store.table_prefix
    idx_name = prefix + "idx_runtime_state_key"
    if store._db.dialect.name == "mysql":
        await store._db.execute(f"DROP INDEX {idx_name} ON {store.t.session_runtime_state}")
    else:
        await store._db.execute(f"DROP INDEX {idx_name}")
    with pytest.raises(StoreSchemaError, match="idx_runtime_state_key"):
        await verify_task_schema(store._db, prefix)
    await ensure_task_schema(store._db, prefix, create=True)
    await verify_task_schema(store._db, prefix)
