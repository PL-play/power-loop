"""Design 297 Wave 2 conformance & regression suite for Python ``power-loop`` SDK.

Covers all 12 Spec 08 conformance scenarios plus all Wave 1 P0/P1/P2 regressions:
1. 3 concurrent sync subagents under capacity=1 (ref-counted suspend_execution_slot) + hooks
1b. 3 concurrent agent_ctl run calls truly in parallel under capacity=4
2 & 3. send(sync) suppresses duplicate parent wake, preserves queued Send #3 sync_wait & sibling route flags,
       plus create_child idempotent retry with zero creation_conflict after sync_wait cleared
4. awaiting_continuation=True preserves route.sync_wait until L1 finishes after L2
5 & 6. Deterministic wait(mode="any") also_completed zero loss, promote_sync_wait_to_async Branch A
       (incl. 'interrupted' terminal status) & 6-part guard fallback
7. Concurrent duplicate --name mutex (0 TOCTOU) & reserved words rejection
8. max_open_children post-commit LRU skips timers & touched_by_turn & tolerates SessionBusy
9. Monotonic read_only inheritance (even independent_tools=True), 3-state allowed_definitions,
   and definition_not_found
10. --task-file guards (traversal, .git/, directory, symlink, binary NUL, > max_task_file_bytes,
    readonly root allowed, skills root rejected, intra-workspace symlink rejected)
11. Immutable leaf depth trimming (LEAF_AGENT_CTL_DEFINITION + JSON 2+1), REAL WaitTimeout
    demotion (Branch B & Branch A), and sync-vs-bg send parent behavior
12. cli_kit shell-op guard (no false positives on quoted text/input), aliases, typo hints,
    multi-value flags, kill cascade (incl. non-agent linked background descendant),
    L2+ default_subscriptions, and legacy register_spawn_agent compatibility
13. P0-1 regression: attach_sync_wait ignores passive wake=0 rows (idle & running), last_row
    unpolluted, and accept/accept_and_claim reject wake=False with sync_wait_patch
14. P0-2 regression: 3-layer wait("all") catches L1 in waiting_continuation & skips idle wake=0 sibling
15. P0-3 / P1-2 / P2-5 / P2-6: read_only default_tools convergence when --tools omitted,
    catalog.resolve returning None, non-empty allowed_definitions, descriptor read_only, roles() filtering
16. P0-4 & Invariant 4 & 6-part owner_epoch mismatch: partial wait() rollback, parent cancel
    calls promote_sync_wait_to_async 0 times, BEFORE_SPAWN SKIP & hook execution order
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from power_loop import (
    AGENT_CTL_DEFINITION,
    LEAF_AGENT_CTL_DEFINITION,
    AgentHooks,
    AgentLoopConfig,
    CliFlagSpec,
    CliSubcommandSpec,
    DefinitionCatalog,
    ExecutionEnvironment,
    HookDirective,
    HookPoint,
    LLMResponse,
    LLMService,
    ReadOnlyPolicy,
    RegistryRuntimeFactory,
    ResolvedAgentDefinition,
    Runtime,
    RuntimeDescriptor,
    RuntimeEnv,
    RuntimeRequestError,
    SessionBusy,
    SubagentRoleSummary,
    TargetRef,
    ToolDefinition,
    ToolRegistry,
    TrustedActor,
    VirtualCliError,
    WaitTimeout,
    create_subagent_cli_tool,
    create_subagent_manager,
    create_subagent_tools,
    execute_subagent_cli,
    open_store,
    parse_subcommand_flags,
    register_message_agent,
    register_spawn_agent,
    tokenize_virtual_cli,
)
from power_loop.agent.runtime_store import now_ms
from power_loop.core.pass_turn import PASS_TURN_TOOL
from power_loop.runtime.message_ref import MessageRef
from power_loop.runtime.pricing import Free

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

HOST_ACTOR = TrustedActor("t1", "u1", None)


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _desc(
    def_ref: str,
    config: dict[str, Any] | None = None,
    host_context: dict[str, Any] | None = None,
    kind: str = "agent",
) -> RuntimeDescriptor:
    return RuntimeDescriptor(
        schema_version=2,
        kind=kind,  # type: ignore[arg-type]
        definition_ref=def_ref,
        model_profile_ref="mock-model@215",
        tool_profile_ref="mock-tools@215",
        hook_profile_ref="mock-hooks@215",
        resource_profile_ref="mock-res@215",
        config=dict(config or {}),
        host_context=dict(host_context or {}),
    )


class _MockLLM(LLMService):
    def __init__(self, handler: Callable[[Any, int], Any]) -> None:
        self._handler = handler
        self._idx = 0

    async def complete(self, request, **_kwargs):
        self._idx += 1
        res = self._handler(request, self._idx)
        if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
            return await res
        return res

    async def stream(self, request):  # pragma: no cover
        if False:
            yield

    async def close(self) -> None:
        return None


def _register_dummy_tool(reg: ToolRegistry, name: str) -> None:
    async def _fn(**_kw: Any) -> str:
        return "ok"

    reg.register(
        ToolDefinition(name=name, description=name, pricing=Free("test")),
        _fn,
    )


def _register_pass_turn(reg: ToolRegistry) -> None:
    from power_loop.core.pass_turn import request_pass
    from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolRuntimeContract

    async def _pass_handler(reason: str = "") -> str:
        request_pass(reason)
        return json.dumps({"status": "passed", "reason": reason})

    reg.register(
        PASS_TURN_TOOL,
        FunctionRuntimeTool(
            _pass_handler,
            ToolRuntimeContract("sdk.pass", capabilities=("task.yield.v1",)),
        ),
    )


# ── Scenario 1: 3 concurrent sync run under capacity=1, ref-counted slot suspension, hooks ──


async def test_01_concurrent_sync_run_capacity_1_and_hooks(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t01.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    spawned_events: list[Any] = []
    settled_events: list[Any] = []
    before_roles: list[str | None] = []
    hook_order_by_name: dict[str, list[str]] = {}
    manager_box: list[Any] = []

    def _rec(name: str | None, stage: str) -> None:
        hook_order_by_name.setdefault(name or "anon", []).append(stage)

    proc_hooks = AgentHooks()

    def _on_before_proc(ctx: Any) -> None:
        _rec(ctx.name, "runtime")
        before_roles.append(ctx.role)
        ctx.descriptor = replace(
            ctx.descriptor,
            host_context={**dict(ctx.descriptor.host_context), "stamped_by_hook": True},
        )

    proc_hooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, _on_before_proc)
    proc_hooks.register(HookPoint.SUBAGENT_SPAWNED, lambda ctx: spawned_events.append(ctx))
    proc_hooks.register(HookPoint.SUBAGENT_SETTLED, lambda ctx: settled_events.append(ctx))

    mgr_hooks = AgentHooks()
    mgr_hooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, lambda ctx: _rec(ctx.name, "manager"))

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        is_child = int(desc.config.get("agent_depth", 0)) == 1
        per_turn_hooks = AgentHooks()
        per_turn_spawned = [0]
        per_turn_hooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, lambda ctx: _rec(ctx.name, "per_turn"))
        per_turn_hooks.register(HookPoint.SUBAGENT_SPAWNED, lambda _ctx: per_turn_spawned.__setitem__(0, per_turn_spawned[0] + 1))

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("tc_1", "spawn_agent", {"name": "w1", "task": "job-1"}),
                            _tc("tc_2", "spawn_agent", {"name": "w2", "task": "job-2"}),
                            _tc("tc_3", "spawn_agent", {"name": "w3", "task": "job-3"}),
                        ],
                    )
                tool_msgs = [m for m in req.messages if m.get("role") == "tool"]
                return LLMResponse(raw_text=f"ALL_DONE:{len(tool_msgs)}:perTurn={per_turn_spawned[0]}")
            await asyncio.sleep(0.04)
            return LLMResponse(
                raw_text=f"res_{desc.config.get('name')}_stamped={desc.host_context.get('stamped_by_hook')}",
            )

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6),
            hooks=per_turn_hooks,
        )

    factory.register("agent.main@215", _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="n1",
        capacity=1,
        recovery_interval_s=None,
        timers_enabled=False,
        hooks=proc_hooks,
    )
    manager_box.append(create_subagent_manager(runtime=rt, hooks=mgr_hooks))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.main@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        rec = await rt.client.send(root, "run 3 workers", message_id="m-root-1", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert res.final_text == "ALL_DONE:3:perTurn=3"
        assert len(before_roles) == 3
        assert len(spawned_events) == 3
        assert len(settled_events) == 3
        assert all(not e.degraded_to_bg and e.status == "completed" for e in settled_events)
        for nm in ("w1", "w2", "w3"):
            assert hook_order_by_name[nm] == ["per_turn", "manager", "runtime"]
        parent_q = await store._db.fetchall(
            "SELECT item_id FROM pl_follow_up_queue WHERE session_id=? AND kind='agent_result'",
            (root.session_id,),
        )
        assert len(parent_q) == 0
    finally:
        await rt.aclose()


# ── Scenario 1b: True parallel agent_ctl run under capacity=4 ──


async def test_01b_parallel_agent_ctl_capacity_4(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t01b.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    in_flight = [0]
    max_par = [0]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        defn, handler = create_subagent_cli_tool(manager_box[0])
        reg.register(defn, handler)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("c1", "agent_ctl", {"command": 'run --name a "task a"'}),
                            _tc("c2", "agent_ctl", {"command": 'run --name b "task b"'}),
                            _tc("c3", "agent_ctl", {"command": 'run --name c "task c"'}),
                        ],
                    )
                tool_msgs = [m for m in req.messages if m.get("role") == "tool"]
                return LLMResponse(raw_text=f"DONE:{len(tool_msgs)}")
            in_flight[0] += 1
            max_par[0] = max(max_par[0], in_flight[0])
            await asyncio.sleep(0.1)
            in_flight[0] -= 1
            return LLMResponse(raw_text=f"ok:{desc.config.get('name')}")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.cli@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n1b", capacity=4, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.cli@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        rec = await rt.client.send(root, "go", message_id="m-par", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert res.final_text == "DONE:3"
        assert max_par[0] >= 2
    finally:
        await rt.aclose()


# ── Scenario 2 & 3: send(sync) Send #2+, queued Send #3 sync_wait, sibling route flags, & idempotent create_child ──


async def test_02_03_send_sync_and_queued_sync_wait_and_idempotent_create(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t02.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    signaled: list[Any] = []
    hooks = AgentHooks()
    hooks.register(HookPoint.SUBAGENT_SIGNALED, lambda ctx: signaled.append(ctx))

    root_sid_box = [""]
    child_sid_box = [""]
    child_turns = [0]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(_req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("sp1", "spawn_agent", {"name": "helper", "task": "round1"})],
                    )
                if call_idx == 2:
                    kids = await store._db.fetchall(
                        "SELECT session_id, result_route_json FROM pl_sessions WHERE parent_session_id=?",
                        (root_sid_box[0],),
                    )
                    child_sid_box[0] = str(kids[0]["session_id"])
                    r_obj = json.loads(str(kids[0]["result_route_json"]))
                    r_obj["has_timers"] = True
                    r_obj["has_async_waits"] = False
                    await store._db.execute(
                        "UPDATE pl_sessions SET result_route_json=? WHERE session_id=?",
                        (json.dumps(r_obj), child_sid_box[0]),
                    )
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("ms2", "message_agent", {"to": "helper", "message": "round2 follow-up"})],
                    )
                return LLMResponse(raw_text="PARENT_FINISHED_SYNC_CONVO")
            child_turns[0] += 1
            return LLMResponse(raw_text=f"child_reply_{child_turns[0]}")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6),
            hooks=hooks,
        )

    factory.register("agent.send@215", _build)
    rt = Runtime(
        store=store, factory=factory, node_id="n2", capacity=4, fuse_local_send=True,
        recovery_interval_s=None, timers_enabled=False,
    )
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.send@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        root_sid_box[0] = root.session_id
        rec = await rt.client.send(root, "start", message_id="m-s2", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert res.final_text == "PARENT_FINISHED_SYNC_CONVO"
        assert child_turns[0] == 2
        assert any(s.action == "send" and s.to_session_id == child_sid_box[0] for s in signaled)

        parent_res = await store._db.fetchall(
            "SELECT item_id FROM pl_follow_up_queue WHERE session_id=? AND kind='agent_result'",
            (root.session_id,),
        )
        assert len(parent_res) == 0

        crow = await store._db.fetchone(
            "SELECT result_route_json FROM pl_sessions WHERE session_id=?", (child_sid_box[0],),
        )
        route_after = json.loads(str(crow["result_route_json"]))
        assert route_after.get("has_timers") is True
        assert "sync_wait" not in route_after

        # Queued Send #3 sync_wait preserved when async Send #2 settles + Single Active Waiter conflict!
        inputs = rt.client.inputs
        child_target = TargetRef(store.store_id, child_sid_box[0])
        p_actor = TrustedActor("t1", "u1", root.session_id)
        r_a = await inputs.accept(child_target, "async-A", message_id="msg-a", actor=p_actor)
        assert r_a.newly_accepted is True
        batch_a = await inputs.claim(child_target, node_id="n2", boot_id="b2", ttl_s=60)
        assert batch_a is not None
        await inputs.accept(
            child_target,
            "sync-B",
            message_id="msg-b",
            actor=p_actor,
            sync_wait_patch={"message_id": "msg-b", "parent_owner_epoch": 99, "parent_cancel_seq": 0},
        )
        with pytest.raises(RuntimeRequestError) as conflict_exc:
            await inputs.accept(
                child_target,
                "sync-C",
                message_id="msg-c",
                actor=p_actor,
                sync_wait_patch={"message_id": "msg-c", "parent_owner_epoch": 99, "parent_cancel_seq": 0},
            )
        assert conflict_exc.value.code == "request_conflict"

        await inputs.final(batch_a, status="completed", final_text="done-A", deliver_to_parent=True)
        row_mid = await store._db.fetchone(
            "SELECT result_route_json FROM pl_sessions WHERE session_id=?", (child_sid_box[0],),
        )
        route_mid = json.loads(str(row_mid["result_route_json"]))
        assert route_mid["sync_wait"]["message_id"] == "msg-b"

        # create_child idempotent retry zero creation_conflict even after sync_wait is cleared!
        p2 = await inputs.create_session(_desc("agent.send@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        p2_actor = TrustedActor("t1", "u1", p2.session_id)
        cref = MessageRef(store.store_id, p2.session_id, 1, 1, "assistant", "tc-idem", 1, 0)
        c_desc = _desc("agent.send@215", {"agent_depth": 1})
        c_tgt1, c_start1, c_rec1 = await inputs.create_child(
            c_desc,
            parent=p2,
            actor=p2_actor,
            call_ref=cref,
            tool_call_id="tc-idem",
            body="idem body",
            require_assistant_call=False,
            sync_wait={"parent_owner_epoch": 1, "parent_cancel_seq": 0},
        )
        assert c_rec1.newly_accepted is True
        cb = await inputs.claim(c_tgt1, node_id="n2", boot_id="b2", ttl_s=60)
        await inputs.final(cb, status="completed", final_text="done-idem")
        # Retry identical create_child AFTER sync_wait was cleared -> must NOT raise creation_conflict!
        c_tgt2, c_start2, c_rec2 = await inputs.create_child(
            c_desc,
            parent=p2,
            actor=p2_actor,
            call_ref=cref,
            tool_call_id="tc-idem",
            body="idem body",
            require_assistant_call=False,
            sync_wait={"parent_owner_epoch": 1, "parent_cancel_seq": 0},
        )
        assert c_tgt2 == c_tgt1
        assert c_start2 == c_start1
        assert c_rec2.newly_accepted is False
    finally:
        await rt.aclose()


# ── Scenario 4: awaiting_continuation=True preserves route.sync_wait until L1 finishes after L2 ──


async def test_04_awaiting_continuation_preserves_sync_wait(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t04.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        _register_pass_turn(reg)
        depth = int(desc.config.get("agent_depth", 0))

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if depth == 0:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("tc-l1", "spawn_agent", {"name": "l1", "task": "coordinate l2"})],
                    )
                tool_out = next(m["content"] for m in req.messages if m.get("role") == "tool")
                return LLMResponse(raw_text=f"L0_GOT:{tool_out}")
            if depth == 1:
                users = [str(m.get("content", "")) for m in req.messages if m.get("role") == "user"]
                if not any("L2_DONE" in u for u in users):
                    if call_idx == 1:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("tc-l2", "spawn_agent", {"name": "l2", "background": True, "task": "leaf"})],
                        )
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("tc-pt", "pass_turn", {"reason": "waiting for l2"})],
                    )
                return LLMResponse(raw_text="L1_FINAL_WITH_L2")
            await asyncio.sleep(0.06)
            return LLMResponse(raw_text="L2_DONE")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.l012@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n4", capacity=4, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.l012@215", {"max_agent_depth": 2}), actor=HOST_ACTOR)
        rec = await rt.client.send(root, "go", message_id="m-l012", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert "L1_FINAL_WITH_L2" in res.final_text
        l0_inbox = await store._db.fetchall(
            "SELECT item_id FROM pl_follow_up_queue WHERE session_id=? AND kind='agent_result'",
            (root.session_id,),
        )
        assert len(l0_inbox) == 0
    finally:
        await rt.aclose()


# ── Scenario 5 & 6: Deterministic wait(mode="any") also_completed, promote Branch A ('interrupted') & 6-part fallback ──


async def test_05_06_wait_any_also_completed_and_six_part_guard(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t05.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []

    gate_a = asyncio.Event()
    gate_b = asyncio.Event()
    gate_c = asyncio.Event()
    all_started = asyncio.Event()
    started_count = [0]
    root_sid_box = [""]
    sid_by_name: dict[str, str] = {}
    wait_any_res: list[dict[str, Any] | None] = [None]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("bgA", "spawn_agent", {"name": "a", "background": True, "task": "a"}),
                            _tc("bgB", "spawn_agent", {"name": "b", "background": True, "task": "b"}),
                            _tc("bgC", "spawn_agent", {"name": "c", "background": True, "task": "c"}),
                        ],
                    )
                if call_idx == 2:
                    await all_started.wait()
                    kids = await store._db.fetchall(
                        "SELECT session_id, descriptor_json FROM pl_sessions WHERE parent_session_id=?",
                        (root_sid_box[0],),
                    )
                    for ch in kids:
                        nm = json.loads(str(ch["descriptor_json"]))["config"].get("name")
                        if nm:
                            sid_by_name[nm] = str(ch["session_id"])

                    orig_promote = rt.client.inputs.promote_sync_wait_to_async

                    async def _sync_promote(child_target, **kw):
                        if child_target.session_id in (sid_by_name.get("a"), sid_by_name.get("b")):
                            dl = now_ms() + 3000
                            while now_ms() < dl:
                                srow = await store._db.fetchone(
                                    "SELECT execution_state, send_index FROM pl_sessions WHERE session_id=?",
                                    (child_target.session_id,),
                                )
                                if srow is not None and str(srow["execution_state"]) == "idle" and int(srow["send_index"]) >= 1:
                                    break
                                await asyncio.sleep(0.01)
                        return await orig_promote(child_target, **kw)

                    rt.client.inputs.promote_sync_wait_to_async = _sync_promote  # type: ignore[method-assign]

                    orig_wait = rt.client.wait
                    wait_calls = [0]

                    async def _wait_hook(ref, **kw):
                        if ref.session_id != root_sid_box[0]:
                            wait_calls[0] += 1
                            if wait_calls[0] == 3:
                                asyncio.get_running_loop().call_later(0.015, lambda: (gate_a.set(), gate_b.set()))
                        return await orig_wait(ref, **kw)

                    rt.client.wait = _wait_hook  # type: ignore[method-assign]

                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("wt1", "manage_agents", {"action": "wait", "target": ["a", "b", "c"], "mode": "any", "timeout_s": 10}),
                        ],
                    )
                wt_msg = [m for m in req.messages if m.get("role") == "tool"][-1]["content"]
                wait_any_res[0] = json.loads(str(wt_msg))
                gate_c.set()
                return LLMResponse(raw_text="WAIT_ANY_OK")

            nm = str(desc.config.get("name"))
            started_count[0] += 1
            if started_count[0] == 3:
                all_started.set()
            if nm == "a":
                await gate_a.wait()
            elif nm == "b":
                await gate_b.wait()
            elif nm == "c":
                await gate_c.wait()
            return LLMResponse(raw_text=f"done_{nm}")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.wait@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n5", capacity=6, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.wait@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        root_sid_box[0] = root.session_id
        rec = await rt.client.send(root, "start", message_id="m-wany", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert wait_any_res[0] is not None
        comp = wait_any_res[0]["completed"]
        also = wait_any_res[0]["also_completed"]
        running = wait_any_res[0]["still_running"]
        assert len(comp) == 1
        assert len(also) == 1
        assert {comp[0]["name"], also[0]["name"]} == {"a", "b"}
        assert [x["name"] for x in running] == ["c"]

        # Direct verification: promote Branch A on 'interrupted' + 6-part guard fallbacks
        inputs = rt.client.inputs
        p_tgt = await inputs.create_session(_desc("agent.wait@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        await inputs.accept(p_tgt, "p-run", message_id="pm1", actor=HOST_ACTOR)
        p_batch = await inputs.claim(p_tgt, node_id="n5", boot_id="b5", ttl_s=60)
        assert p_batch is not None
        p_actor = TrustedActor("t1", "u1", p_tgt.session_id)

        c1_tgt, c1_start, _ = await inputs.create_child(
            _desc("agent.wait@215", {"agent_depth": 1}),
            parent=p_tgt,
            actor=p_actor,
            call_ref=MessageRef(store.store_id, p_tgt.session_id, 1, 1, "assistant", "tc-int", 1, 0),
            tool_call_id="tc-int",
            body="hi",
            require_assistant_call=False,
            sync_wait={"parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": p_batch.cancel_seq},
        )
        c1_batch = await inputs.claim(c1_tgt, node_id="n5", boot_id="b5", ttl_s=60)
        await inputs.final(c1_batch, status="interrupted", final_text="", error_code="lease_expired_mid_turn", error="crashed")
        promo_int = await inputs.promote_sync_wait_to_async(
            c1_tgt, actor=p_actor, expected_message_id=c1_start.message_id, parent_target=p_tgt,
        )
        assert promo_int.promoted is False
        assert promo_int.settled_result is not None
        assert promo_int.settled_result.status == "interrupted"

        # 6-part fallback: cancel_seq mismatch
        c2_tgt, _, _ = await inputs.create_child(
            _desc("agent.wait@215", {"agent_depth": 1}),
            parent=p_tgt,
            actor=p_actor,
            call_ref=MessageRef(store.store_id, p_tgt.session_id, 2, 2, "assistant", "tc-fb-cseq", 1, 0),
            tool_call_id="tc-fb-cseq",
            body="cseq-fb",
            require_assistant_call=False,
            sync_wait={"parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": p_batch.cancel_seq + 1},
        )
        c2_b = await inputs.claim(c2_tgt, node_id="n5", boot_id="b5", ttl_s=60)
        fb2 = await inputs.final(c2_b, status="completed", final_text="cseq_fallback")
        assert fb2.result_ref is not None
        assert fb2.result_ref.session_id == p_tgt.session_id

        # 6-part fallback: owner_epoch mismatch
        c3_tgt, _, _ = await inputs.create_child(
            _desc("agent.wait@215", {"agent_depth": 1}),
            parent=p_tgt,
            actor=p_actor,
            call_ref=MessageRef(store.store_id, p_tgt.session_id, 3, 3, "assistant", "tc-fb-ep", 1, 0),
            tool_call_id="tc-fb-ep",
            body="ep-fb",
            require_assistant_call=False,
            sync_wait={"parent_owner_epoch": p_batch.owner_epoch + 99, "parent_cancel_seq": p_batch.cancel_seq},
        )
        c3_b = await inputs.claim(c3_tgt, node_id="n5", boot_id="b5", ttl_s=60)
        fb3 = await inputs.final(c3_b, status="completed", final_text="ep_fallback")
        assert fb3.result_ref is not None

        # 6-part fallback: expired parent lease
        c4_tgt, _, _ = await inputs.create_child(
            _desc("agent.wait@215", {"agent_depth": 1}),
            parent=p_tgt,
            actor=p_actor,
            call_ref=MessageRef(store.store_id, p_tgt.session_id, 4, 4, "assistant", "tc-fb-exp", 1, 0),
            tool_call_id="tc-fb-exp",
            body="exp-fb",
            require_assistant_call=False,
            sync_wait={"parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": p_batch.cancel_seq},
        )
        await store._db.execute("UPDATE pl_sessions SET owner_lease_until_ms=1 WHERE session_id=?", (p_tgt.session_id,))
        c4_b = await inputs.claim(c4_tgt, node_id="n5", boot_id="b5", ttl_s=60)
        fb4 = await inputs.final(c4_b, status="completed", final_text="exp_fallback")
        assert fb4.result_ref is not None
    finally:
        await rt.aclose()


# ── Scenario 7: Concurrent duplicate --name mutex (0 TOCTOU) & reserved words ──


async def test_07_duplicate_name_mutex_and_reserved_names(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t07.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    tool_outputs: list[str] = []

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("d1", "spawn_agent", {"name": "dup", "background": True, "task": "t1"}),
                            _tc("d2", "spawn_agent", {"name": "dup", "background": True, "task": "t2"}),
                            _tc("r1", "spawn_agent", {"name": "PARENT", "background": True, "task": "bad"}),
                            _tc("r2", "spawn_agent", {"name": "all", "background": True, "task": "bad"}),
                        ],
                    )
                tool_outputs.extend(str(m.get("content", "")) for m in req.messages if m.get("role") == "tool")
                return LLMResponse(raw_text="DUP_DONE")
            return LLMResponse(raw_text="child_ok")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.dup@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n7", capacity=4, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.dup@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        rec = await rt.client.send(root, "check", message_id="m-dup", actor=HOST_ACTOR)
        await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        kids = await store._db.fetchall("SELECT session_id FROM pl_sessions WHERE parent_session_id=?", (root.session_id,))
        assert len(kids) == 1
        assert any("already in use" in o for o in tool_outputs)
        assert sum(1 for o in tool_outputs if "reserved" in o) == 2
    finally:
        await rt.aclose()


# ── Scenario 8: max_open_children post-commit LRU (timer skip, touched_by_turn, SessionBusy) ──


async def test_08_lru_cleanup_skips_timers_touched_and_tolerates_session_busy(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t08.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    turn_num = [0]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(_req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if turn_num[0] == 1:
                    if call_idx == 1:
                        return LLMResponse(raw_text="", tool_calls=[_tc("l1", "spawn_agent", {"name": "c1", "task": "t1"})])
                    if call_idx == 2:
                        return LLMResponse(raw_text="", tool_calls=[_tc("l2", "spawn_agent", {"name": "c2", "task": "t2"})])
                    if call_idx == 3:
                        # c3 spawned in same turn -> c1 & c2 were touched in turn 1 so neither is closed yet!
                        return LLMResponse(raw_text="", tool_calls=[_tc("l3", "spawn_agent", {"name": "c3", "task": "t3"})])
                    return LLMResponse(raw_text="T1_OK")
                if turn_num[0] == 2:
                    if call_idx == 1:
                        return LLMResponse(raw_text="", tool_calls=[_tc("l4", "spawn_agent", {"name": "c4", "task": "t4"})])
                    return LLMResponse(raw_text="T2_OK")
                if call_idx == 1:
                    return LLMResponse(raw_text="", tool_calls=[_tc("l5", "spawn_agent", {"name": "c5", "task": "t5"})])
                return LLMResponse(raw_text="T3_OK")
            return LLMResponse(raw_text=f"ok_{desc.config.get('name')}")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.lru@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n8", capacity=4, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt, max_open_children=2))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.lru@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        turn_num[0] = 1
        r1 = await rt.client.send(root, "t1", message_id="m-lru-1", actor=HOST_ACTOR)
        await rt.client.wait(r1.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)

        ch1 = await store._db.fetchall(
            "SELECT session_id, lifecycle, descriptor_json FROM pl_sessions WHERE parent_session_id=? ORDER BY created_at ASC",
            (root.session_id,),
        )
        assert len(ch1) == 3
        # All 3 remain open after turn 1 because c1 & c2 were touched in turn 1!
        assert all(str(c["lifecycle"]) == "open" for c in ch1)
        c1_sid = str(ch1[0]["session_id"])
        c2_sid = str(ch1[1]["session_id"])
        c3_sid = str(ch1[2]["session_id"])

        # Arm a timer on c1 (oldest) -> turn 2 must skip c1 and close c2 & c3!
        await store.create_timer(c1_sid, due_at=now_ms() + 60_000, note="keep")
        # Make inputs.close throw SessionBusy once on first candidate in turn 2 to verify fallback!
        orig_close = rt.client.inputs.close
        threw_busy = [False]

        async def _busy_once(target, **kw):
            if not threw_busy[0]:
                threw_busy[0] = True
                raise SessionBusy(target.session_id)
            return await orig_close(target, **kw)

        rt.client.inputs.close = _busy_once  # type: ignore[method-assign]

        turn_num[0] = 2
        r2 = await rt.client.send(root, "t2", message_id="m-lru-2", actor=HOST_ACTOR)
        await rt.client.wait(r2.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)

        assert threw_busy[0] is True
        c1_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (c1_sid,))
        c2_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (c2_sid,))
        c3_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (c3_sid,))
        assert str(c1_row["lifecycle"]) == "open"
        # c2 threw SessionBusy (skipped), c3 closed!
        assert str(c2_row["lifecycle"]) == "open"
        assert str(c3_row["lifecycle"]) == "closed"
    finally:
        await rt.aclose()


# ── Scenario 9 & 15: Monotonic read_only, default_tools convergence, null resolve, 3-state allowed_definitions & roles() ──


async def test_09_15_readonly_default_tools_and_3state_catalog(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t09.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    child_descs: dict[str, RuntimeDescriptor] = {}
    tool_outs: list[str] = []
    resolve_called_for_blocked = [False]

    coder_def = ResolvedAgentDefinition(
        name="coder",
        system_prompt="You write code.",
        tools=["read_file", "write_file", "bash"],
        independent_tools=True,
        read_only=False,
    )

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        for tname in ("read_file", "grep", "write_file", "tts"):
            _register_dummy_tool(reg, tname)
        is_child = int(desc.config.get("agent_depth", 0)) == 1
        if is_child and isinstance(desc.config.get("name"), str):
            child_descs[str(desc.config["name"])] = desc

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("ad1", "spawn_agent", {"name": "ro_adhoc", "read_only": True, "task": "inspect"}),
                            _tc("rl1", "spawn_agent", {"name": "ro_role", "role": "research", "task": "read"}),
                            _tc("rl2", "spawn_agent", {"name": "ro_coder", "role": "coder", "read_only": True, "task": "audit"}),
                            _tc("bl1", "spawn_agent", {"role": "blocked_role", "task": "not in allowlist"}),
                            _tc("ms1", "spawn_agent", {"role": "missing_allowed", "task": "null resolve"}),
                            _tc("rls", "manage_agents", {"action": "roles"}),
                        ],
                    )
                tool_outs.extend(str(m.get("content", "")) for m in req.messages if m.get("role") == "tool")
                return LLMResponse(raw_text="RO_ALL_OK")
            return LLMResponse(raw_text=f"done_{desc.config.get('name')}")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.ro@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n9", capacity=6, recovery_interval_s=None, timers_enabled=False)

    def _resolve(ctx: Any) -> ResolvedAgentDefinition | None:
        if ctx.definition == "blocked_role":
            resolve_called_for_blocked[0] = True
        if ctx.definition == "coder":
            return coder_def
        if ctx.definition == "research":
            return ResolvedAgentDefinition(
                name="research",
                system_prompt="Research",
                descriptor=_desc("agent.ro@215", {"read_only": True}),
            )
        return None  # P1-2: direct None return

    manager_box.append(
        create_subagent_manager(
            runtime=rt,
            definition_catalog=DefinitionCatalog(
                resolve=_resolve,
                list=lambda **_kw: [
                    SubagentRoleSummary(name="research", read_only=True),
                    SubagentRoleSummary(name="coder", read_only=False),
                    SubagentRoleSummary(name="blocked_role", read_only=False),
                ],
                allowed_definitions={"research", "coder", "missing_allowed"},
            ),
            read_only_policy=ReadOnlyPolicy(
                denied_tools={"write_file", "bash", "spawn_agent", "manage_agents"},
                default_tools={"read_file", "grep", "glob"},
                prompt_notice="[STRICT RO]",
            ),
        )
    )
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.ro@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        rec = await rt.client.send(root, "go", message_id="m-ro", actor=HOST_ACTOR)
        await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)

        # P0-3: ad-hoc read_only omitting tools converges strictly to default_tools ∩ parent_tools (no tts, no write_file, no glob)
        assert child_descs["ro_adhoc"].config.get("read_only") is True
        assert list(child_descs["ro_adhoc"].config.get("tools", ())) == ["grep", "read_file"]
        assert "[STRICT RO]" in str(child_descs["ro_adhoc"].config.get("system_prompt_prefix"))
        # P2-5 + P0-3: role with descriptor.config.read_only & tools=None inherits read_only and converges to default_tools
        assert child_descs["ro_role"].config.get("read_only") is True
        assert list(child_descs["ro_role"].config.get("tools", ())) == ["grep", "read_file"]
        # Monotonic read-only strips denied_tools even when independent_tools=True!
        assert child_descs["ro_coder"].config.get("read_only") is True
        assert list(child_descs["ro_coder"].config.get("tools", ())) == ["read_file"]
        # Non-empty allowed_definitions rejects blocked_role BEFORE resolve()
        assert resolve_called_for_blocked[0] is False
        assert "not in allowed_definitions" in tool_outs[3]
        # P1-2: resolve returning None raises definition_not_found listing valid roles
        assert "definition_not_found" in tool_outs[4]
        assert "research" in tool_outs[4]
        roles_obj = json.loads(tool_outs[5])
        assert [r["name"] for r in roles_obj["roles"]] == ["research", "coder"]

        # P2-6: read_only parent's roles() filters denied_tools out of adhoc_ceiling.tools
        prev_len = len(tool_outs)
        root_ro = await rt.open_session(_desc("agent.ro@215", {"max_agent_depth": 1, "read_only": True}), actor=HOST_ACTOR)
        rec_ro = await rt.client.send(root_ro, "ro-parent", message_id="m-ro-p", actor=HOST_ACTOR)
        await rt.client.wait(rec_ro.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        ro_roles = json.loads(tool_outs[prev_len + 5])
        assert "write_file" not in (ro_roles["adhoc_ceiling"]["tools"] or [])
        assert "spawn_agent" not in (ro_roles["adhoc_ceiling"]["tools"] or [])
        assert "read_file" in (ro_roles["adhoc_ceiling"]["tools"] or [])

        # Empty allowed_definitions Set forbids ALL --role calls & returns empty roles()
        store_e = await open_store(str(tmp_path / "t09e.db"), table_prefix="pl_")
        fac_e = RegistryRuntimeFactory()
        mgr_e_box: list[Any] = []
        e_outs: list[str] = []

        async def _build_e(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
            reg = ToolRegistry()
            create_subagent_tools(mgr_e_box[0]).register(reg)

            async def _llm_e(req: Any, call_idx: int) -> LLMResponse:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("e1", "manage_agents", {"action": "roles"}),
                            _tc("e2", "spawn_agent", {"role": "coder", "task": "blocked"}),
                        ],
                    )
                e_outs.extend(str(m.get("content", "")) for m in req.messages if m.get("role") == "tool")
                return LLMResponse(raw_text="E_OK")

            return ExecutionEnvironment(llm=_MockLLM(_llm_e), tool_registry=reg, config=AgentLoopConfig(max_rounds=4))

        fac_e.register("agent.empty@215", _build_e)
        rt_e = Runtime(store=store_e, factory=fac_e, node_id="n9e", recovery_interval_s=None, timers_enabled=False)
        mgr_e_box.append(
            create_subagent_manager(
                runtime=rt_e,
                definition_catalog=DefinitionCatalog(
                    resolve=lambda _c: coder_def,
                    list=lambda **_kw: [SubagentRoleSummary(name="coder")],
                    allowed_definitions=set(),
                ),
            )
        )
        await rt_e.worker.start()
        try:
            re_root = await rt_e.open_session(_desc("agent.empty@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
            re_rec = await rt_e.client.send(re_root, "go", message_id="m-e", actor=HOST_ACTOR)
            await rt_e.client.wait(re_rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 5_000)
            assert json.loads(e_outs[0])["roles"] == []
            assert "allowed_definitions is empty" in e_outs[1]
        finally:
            await rt_e.aclose()
    finally:
        await rt.aclose()


# ── Scenario 10: --task-file guards (traversal, .git/, dir, symlinks incl. intra-ws, binary, size, ro vs skills) ──


async def test_10_task_file_security_guards(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ro_dir = tmp_path / "ro"
    sk_dir = tmp_path / "skills"
    outside = tmp_path / "secret.txt"
    (ws / ".git").mkdir(parents=True)
    (ws / "subdir").mkdir(parents=True)
    ro_dir.mkdir(parents=True)
    sk_dir.mkdir(parents=True)

    (ws / "good.md").write_text("Valid task prompt from file", encoding="utf-8")
    (ws / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (ws / "bin.dat").write_bytes(b"hi\x00!")
    (ws / "huge.txt").write_text("A" * 200, encoding="utf-8")
    outside.write_text("OUTSIDE_SECRET", encoding="utf-8")
    os.symlink(str(outside), str(ws / "escape.link"))
    os.symlink(str(ws / "good.md"), str(ws / "inner.link"))
    (ro_dir / "spec.md").write_text("FROM_RO_ROOT", encoding="utf-8")
    (sk_dir / "skill.md").write_text("SKILL_SECRET", encoding="utf-8")

    env = RuntimeEnv(workspace_dir=ws, skills_dir=sk_dir, read_only_roots=(ro_dir,))
    store = await open_store(str(tmp_path / "t10.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    outputs: list[str] = []

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        defn, handler = create_subagent_cli_tool(manager_box[0])
        reg.register(defn, handler)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("tf1", "agent_ctl", {"command": "run --task-file good.md"}),
                            _tc("tf2", "agent_ctl", {"command": "run --task-file ../secret.txt"}),
                            _tc("tf3", "agent_ctl", {"command": "run --task-file .git/config"}),
                            _tc("tf4", "agent_ctl", {"command": "run --task-file subdir"}),
                            _tc("tf5", "agent_ctl", {"command": "run --task-file escape.link"}),
                            _tc("tf6", "agent_ctl", {"command": "run --task-file inner.link"}),
                            _tc("tf7", "agent_ctl", {"command": "run --task-file bin.dat"}),
                            _tc("tf8", "agent_ctl", {"command": "run --task-file huge.txt"}),
                            _tc("tf9", "agent_ctl", {"command": f'run --task-file "{ro_dir / "spec.md"}"'}),
                            _tc("tf10", "agent_ctl", {"command": f'run --task-file "{sk_dir / "skill.md"}"'}),
                        ],
                    )
                outputs.extend(str(m.get("content", "")) for m in req.messages if m.get("role") == "tool")
                return LLMResponse(raw_text="TF_DONE")
            user_text = str(next((m.get("content") for m in req.messages if m.get("role") == "user"), ""))
            return LLMResponse(raw_text=f"CHILD_READ:{user_text}")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6),
            runtime_env=env,
        )

    factory.register("agent.tf@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n10", capacity=4, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt, max_task_file_bytes=100))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.tf@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        rec = await rt.client.send(root, "check", message_id="m-tf", actor=HOST_ACTOR)
        await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert len(outputs) == 10
        assert "CHILD_READ:Valid task prompt from file" in outputs[0]
        assert "rejected" in outputs[1].lower() or "escapes" in outputs[1].lower()
        assert ".git/" in outputs[2]
        assert "regular file" in outputs[3]
        assert "symbolic link" in outputs[4].lower() or "rejected" in outputs[4].lower()
        assert "symbolic link" in outputs[5].lower()
        assert "binary" in outputs[6].lower()
        assert "exceeds maximum size" in outputs[7].lower()
        assert "CHILD_READ:FROM_RO_ROOT" in outputs[8]
        assert "workspace or a read-only root" in outputs[9]
    finally:
        await rt.aclose()


# ── Scenario 11: Immutable leaf trimming (CLI + JSON 2+1), REAL WaitTimeout Branch B & A, & sync-vs-bg send parent ──


async def test_11_leaf_trimming_real_timeout_demotion_and_send_parent(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t11.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    settled_events: list[Any] = []
    hooks = AgentHooks()
    hooks.register(HookPoint.SUBAGENT_SETTLED, lambda ctx: settled_events.append(ctx))

    root_sid_box = [""]
    leaf_tools: list[str] = []
    leaf_cli_desc = [""]
    leaf_run_rejected = [""]
    leaf_typo_hint = [""]
    sync_send_resp = [""]
    bg_send_resp = [""]
    parent_run_out: list[dict[str, Any] | None] = [None]
    sync_observed = asyncio.Event()
    release_child = asyncio.Event()
    parent_got_bg = asyncio.Event()
    leaf_done = asyncio.Event()

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        defn, handler = create_subagent_cli_tool(manager_box[0])
        reg.register(defn, handler)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                users = [str(m.get("content", "")) for m in req.messages if m.get("role") == "user"]
                if any("HELLO_FROM_BG_LEAF" in u for u in users):
                    parent_got_bg.set()
                    return LLMResponse(raw_text="PARENT_RECEIVED_BG_MSG")
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("lf1", "agent_ctl", {"command": 'run --name leaf1 --timeout 10 "work"'})],
                    )
                t_out = [m for m in req.messages if m.get("role") == "tool"][-1]["content"]
                if parent_run_out[0] is None:
                    parent_run_out[0] = json.loads(str(t_out))
                return LLMResponse(raw_text="PARENT_DONE_AFTER_DEMOTION")

            if call_idx == 1:
                leaf_tools[:] = [t["function"]["name"] for t in (req.tools or ())]
                leaf_cli_desc[0] = next(
                    (t["function"]["description"] for t in (req.tools or ()) if t["function"]["name"] == "agent_ctl"),
                    "",
                )
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        _tc("c-bad", "agent_ctl", {"command": 'run "nope"'}),
                        _tc("c-typo", "agent_ctl", {"command": 'sned parent "oops"'}),
                        _tc("c-sync", "agent_ctl", {"command": 'send parent "sync question"'}),
                    ],
                )
            if call_idx == 2:
                tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
                leaf_run_rejected[0] = tms[0]
                leaf_typo_hint[0] = tms[1]
                sync_send_resp[0] = tms[2]
                sync_observed.set()
                await release_child.wait()
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("c-bg", "agent_ctl", {"command": 'send --bg parent "HELLO_FROM_BG_LEAF"'})],
                )
            tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
            bg_send_resp[0] = tms[-1]
            leaf_done.set()
            return LLMResponse(raw_text="LEAF_DONE")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.leaf@215", _build)
    rt = Runtime(
        store=store, factory=factory, node_id="n11", capacity=4,
        recovery_interval_s=None, timers_enabled=False, hooks=hooks,
    )
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.leaf@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        root_sid_box[0] = root.session_id

        orig_wait = rt.client.wait
        injected = [False]

        async def _timeout_once(ref, **kw):
            if not injected[0] and ref.session_id != root_sid_box[0]:
                injected[0] = True
                await sync_observed.wait()
                raise WaitTimeout(str(ref))
            return await orig_wait(ref, **kw)

        rt.client.wait = _timeout_once  # type: ignore[method-assign]

        rec = await rt.client.send(root, "spawn leaf", message_id="m-leaf", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert res.final_text == "PARENT_DONE_AFTER_DEMOTION"
        assert parent_run_out[0] is not None
        assert parent_run_out[0]["status"] == "running_in_background"
        assert any(e.degraded_to_bg and e.status == "running_in_background" for e in settled_events)
        assert "parent_waiting_sync" in sync_send_resp[0]
        assert "disabled at maximum agent depth" in leaf_run_rejected[0]
        assert "Did you mean 'send'?" in leaf_typo_hint[0]
        assert "agent_ctl" in leaf_tools
        assert leaf_cli_desc[0] == LEAF_AGENT_CTL_DEFINITION.description
        assert AGENT_CTL_DEFINITION.description != LEAF_AGENT_CTL_DEFINITION.description

        release_child.set()
        await asyncio.wait_for(asyncio.gather(parent_got_bg.wait(), leaf_done.wait()), timeout=5.0)
        assert "sent_to_parent" in bg_send_resp[0]

        # Also verify WaitTimeout Branch A (child already settled when WaitTimeout fires) + JSON 2+1 leaf trimming!
        store_a = await open_store(str(tmp_path / "t11a.db"), table_prefix="pl_")
        fac_a = RegistryRuntimeFactory()
        mgr_a_box: list[Any] = []
        settled_a: list[Any] = []
        hooks_a = AgentHooks()
        hooks_a.register(HookPoint.SUBAGENT_SETTLED, lambda ctx: settled_a.append(ctx))
        branch_a_out: list[dict[str, Any] | None] = [None]
        json_leaf_tools: list[str] = []
        root_a_sid = [""]

        async def _build_a(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
            reg = ToolRegistry()
            create_subagent_tools(mgr_a_box[0]).register(reg)
            is_child = int(desc.config.get("agent_depth", 0)) == 1

            async def _llm_a(req: Any, call_idx: int) -> LLMResponse:
                if not is_child:
                    if call_idx == 1:
                        return LLMResponse(raw_text="", tool_calls=[_tc("ba1", "spawn_agent", {"name": "fast", "task": "go"})])
                    branch_a_out[0] = json.loads(str([m for m in req.messages if m.get("role") == "tool"][-1]["content"]))
                    return LLMResponse(raw_text="BRANCH_A_OK")
                json_leaf_tools[:] = [t["function"]["name"] for t in (req.tools or ())]
                return LLMResponse(raw_text="FAST_SETTLED")

            return ExecutionEnvironment(llm=_MockLLM(_llm_a), tool_registry=reg, config=AgentLoopConfig(max_rounds=4))

        fac_a.register("agent.bra@215", _build_a)
        rt_a = Runtime(store=store_a, factory=fac_a, node_id="n11a", capacity=4, recovery_interval_s=None, timers_enabled=False, hooks=hooks_a)
        mgr_a_box.append(create_subagent_manager(runtime=rt_a))
        await rt_a.worker.start()
        try:
            r_a = await rt_a.open_session(_desc("agent.bra@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
            root_a_sid[0] = r_a.session_id
            orig_wa = rt_a.client.wait

            async def _race_timeout(ref, **kw):
                if ref.session_id != root_a_sid[0]:
                    await orig_wa(ref, **kw)
                    raise WaitTimeout(str(ref))
                return await orig_wa(ref, **kw)

            rt_a.client.wait = _race_timeout  # type: ignore[method-assign]
            rec_a = await rt_a.client.send(r_a, "go", message_id="m-bra", actor=HOST_ACTOR)
            await rt_a.client.wait(rec_a.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 5_000)
            assert branch_a_out[0] is not None
            assert branch_a_out[0]["status"] == "completed"
            assert branch_a_out[0]["result"] == "FAST_SETTLED"
            assert len(settled_a) == 1 and settled_a[0].degraded_to_bg is False
            # JSON 2+1 leaf trimming: spawn_agent & manage_agents removed, message_agent kept!
            assert "spawn_agent" not in json_leaf_tools
            assert "manage_agents" not in json_leaf_tools
            assert "message_agent" in json_leaf_tools
        finally:
            await rt_a.aclose()
    finally:
        await rt.aclose()


# ── Scenario 12: cli_kit hygiene, aliases, kill non-agent descendant, L2+ default_subscriptions, & legacy compat ──


async def test_12_cli_kit_kill_non_agent_l2_subs_and_legacy_compat(tmp_path: Path) -> None:
    for bad in ("run a && run b", "ps || roles", "ps; roles", "ps | grep foo", "run `whoami`", "run $(id)"):
        with pytest.raises(VirtualCliError):
            tokenize_virtual_cli(bad)
    with pytest.raises(VirtualCliError, match="unclosed"):
        tokenize_virtual_cli('run "unclosed')
    with pytest.raises(VirtualCliError, match="8192"):
        tokenize_virtual_cli("a" * 8200)
    with pytest.raises(VirtualCliError, match="128 tokens"):
        tokenize_virtual_cli(" ".join(f"t{i}" for i in range(130)))

    quoted = tokenize_virtual_cli(
        'run --role research --tools read_file,grep --tools glob "Check `foo && bar` | $(not_exec); ok"'
    )
    assert quoted == [
        "run", "--role", "research", "--tools", "read_file,grep", "--tools", "glob",
        "Check `foo && bar` | $(not_exec); ok",
    ]
    parsed_multi = parse_subcommand_flags(
        ["--tools", "read_file,grep", "--tools", "glob", "--name", "m1", "the task"],
        CliSubcommandSpec(
            name="run",
            summary="run",
            usage="run [flags] <task>",
            flags=(
                CliFlagSpec("--tools", "string", multi=True),
                CliFlagSpec("--name", "string"),
            ),
        ),
        "agent_ctl",
    )
    assert parsed_multi.flags["--tools"] == ["read_file", "grep", "glob"]
    assert parsed_multi.flags["--name"] == "m1"
    assert parsed_multi.positionals == ["the task"]

    store = await open_store(str(tmp_path / "t12.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    observed: dict[str, str] = {}
    l0_got_l2 = asyncio.Event()
    bg_child_sid = [""]
    root_sid_12 = [""]
    kill_json: list[dict[str, Any] | None] = [None]
    t12_turn1_done = [False]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        defn, handler = create_subagent_cli_tool(manager_box[0])
        reg.register(defn, handler)
        depth = int(desc.config.get("agent_depth", 0))

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if depth == 0:
                users = [str(m.get("content", "")) for m in req.messages if m.get("role") == "user"]
                if any("SUBTREE_EVENT" in u and "l2_worker" in u for u in users):
                    l0_got_l2.set()
                    return LLMResponse(raw_text="GOT_L2_SUB_EVENT")
                if t12_turn1_done[0]:
                    return LLMResponse(raw_text="ACK_LATER")
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("h1", "agent_ctl", {"command": "run --help"}),
                            _tc("t1", "agent_ctl", {"command": "rnu foo"}),
                            _tc("f1", "agent_ctl", {"command": "run --rloe x foo"}),
                            _tc("al1", "agent_ctl", {
                                "command": "agent_ctl run --def research --ro --background --name r1",
                                "input": "Review `a && b` with $(safe) markdown",
                            }),
                        ],
                    )
                if call_idx == 2:
                    tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
                    observed["help"] = tms[0]
                    observed["subTypo"] = tms[1]
                    observed["flagTypo"] = tms[2]
                    observed["aliasRun"] = tms[3]
                    # Attach a linked non-agent `background` child under r1 to verify P1-1 kill()!
                    kids = await store._db.fetchall(
                        "SELECT session_id, descriptor_json FROM pl_sessions WHERE parent_session_id=?",
                        (root_sid_12[0],),
                    )
                    r1_sid = str(next(k["session_id"] for k in kids if json.loads(str(k["descriptor_json"]))["config"].get("name") == "r1"))
                    r1_tgt = TargetRef(store.store_id, r1_sid)
                    r1_act = TrustedActor("t1", "u1", r1_sid)
                    bg_tgt, _, _ = await rt.client.inputs.create_child(
                        _desc("agent.cli12@215", kind="background"),
                        parent=r1_tgt,
                        actor=r1_act,
                        call_ref=MessageRef(store.store_id, r1_sid, 1, 1, "assistant", "bg-k", 1, 0),
                        tool_call_id="bg-k",
                        body="bg work",
                        cancel_propagation="linked",
                        result_kind="background_result",
                        require_assistant_call=False,
                    )
                    bg_child_sid[0] = bg_tgt.session_id
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("p1", "agent_ctl", {"command": "list --tree"}),
                            _tc("lg1", "agent_ctl", {"command": "status r1"}),
                        ],
                    )
                if call_idx == 3:
                    tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
                    observed["listAlias"] = tms[-2]
                    observed["statusAlias"] = tms[-1]
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("k1", "agent_ctl", {"command": "cancel r1"}),
                            _tc("l1s", "agent_ctl", {"command": 'run --name l1_coord --bg "spawn l2"'}),
                        ],
                    )
                tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
                observed["cancelAlias"] = tms[-2]
                # Pure valid JSON even when alias hints are attached (P1-3)
                kill_json[0] = json.loads(tms[-2])
                t12_turn1_done[0] = True
                return LLMResponse(raw_text="CLI12_DONE")

            if depth == 1:
                if desc.config.get("name") == "l1_coord" and call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("l2s", "agent_ctl", {"command": 'run --name l2_worker "leaf"'})],
                    )
                await asyncio.sleep(0.08)
                return LLMResponse(raw_text=f"d1_done:{desc.config.get('name')}")
            return LLMResponse(raw_text="d2_leaf_done")

        return ExecutionEnvironment(llm=_MockLLM(_llm_fn), tool_registry=reg, config=AgentLoopConfig(max_rounds=8))

    factory.register("agent.cli12@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n12", capacity=6, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(
        create_subagent_manager(
            runtime=rt,
            default_subscriptions="L2+ on:completed wake:0s",
            definition_catalog=DefinitionCatalog(
                resolve=lambda ctx: ResolvedAgentDefinition(name=ctx.definition, system_prompt="Researcher", read_only=True),
                list=lambda **_kw: [SubagentRoleSummary(name="research", read_only=True)],
            ),
        )
    )
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.cli12@215", {"max_agent_depth": 2}), actor=HOST_ACTOR)
        root_sid_12[0] = root.session_id
        rec = await rt.client.send(root, "run cli checks", message_id="m-cli12", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert "agent_ctl run" in observed["help"]
        assert "--task-file" in observed["help"]
        assert "Did you mean 'run'?" in observed["subTypo"]
        assert "Did you mean '--role'?" in observed["flagTypo"]
        assert "'--def' is an alias for '--role'" in observed["aliasRun"]
        assert "'--ro' is an alias for '--read-only'" in observed["aliasRun"]
        assert "'--background' is an alias for '--bg'" in observed["aliasRun"]
        # Pure valid JSON output with hints array (P1-3)
        alias_run_parsed = json.loads(observed["aliasRun"])
        assert isinstance(alias_run_parsed.get("hints"), list) and len(alias_run_parsed["hints"]) >= 3
        list_alias_parsed = json.loads(observed["listAlias"])
        assert any("'list' is an alias for 'ps'" in h for h in list_alias_parsed.get("hints", []))
        status_alias_parsed = json.loads(observed["statusAlias"])
        assert any("'status' is an alias for 'logs'" in h for h in status_alias_parsed.get("hints", []))
        assert any("'cancel' is an alias for 'kill'" in h for h in (kill_json[0] or {}).get("hints", []))

        # Verify P1-3 & P2-4 CLI / tool schema contracts:
        # - default spawn_agent & agent_ctl hide cancel_propagation, auto_close, --subscribe
        toolset_chk = create_subagent_tools(manager_box[0])
        sp_props = toolset_chk.spawn_agent[0].input_schema["properties"]
        assert "cancel_propagation" not in sp_props
        assert "auto_close" not in sp_props
        assert "subscribe" not in sp_props
        assert "--subscribe" not in observed["help"]
        assert "--auto-close" not in observed["help"]
        assert "--independent" not in observed["help"]
        # - execute_subagent_cli accepts 4th ctx arg (leaf_only) & trailing backslash raises unterminated_escape
        with pytest.raises(VirtualCliError, match="trailing backslash"):
            tokenize_virtual_cli("run foo\\")
        with pytest.raises(RuntimeRequestError) as leaf_ctx_exc:
            await execute_subagent_cli(["run", "nope"], None, manager_box[0], {"leaf_only": True})
        assert leaf_ctx_exc.value.code == "forbidden"
        with pytest.raises(VirtualCliError) as extra_arg_exc:
            await execute_subagent_cli(["ps", "unexpected"], None, manager_box[0])
        assert extra_arg_exc.value.code == "unexpected_args"
        # - wait --help advertises --any and --timeout-s
        wait_help = await execute_subagent_cli(["wait", "--help"], None, manager_box[0])
        assert "--any" in wait_help and "--timeout-s" in wait_help
        # P1-1: kill() closed BOTH the linked background child AND r1 cleanly!
        assert kill_json[0] is not None
        k_entry = kill_json[0]["killed"][0]
        assert k_entry["status"] == "closed"
        assert bg_child_sid[0] in k_entry["closed_session_ids"]
        bg_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (bg_child_sid[0],))
        assert str(bg_row["lifecycle"]) == "closed"

        await asyncio.wait_for(l0_got_l2.wait(), timeout=5.0)

        # Legacy register_spawn_agent / register_message_agent backward compat preserved!
        legacy_reg = ToolRegistry()
        register_spawn_agent(legacy_reg)
        register_message_agent(legacy_reg)
        assert legacy_reg.has("spawn_agent")
        assert legacy_reg.has("message_agent")
    finally:
        await rt.aclose()


# ── Scenario 13 (P0-1): attach_sync_wait ignores passive wake=0 rows & accept rejects wake=False + sync_wait_patch ──


async def test_13_p0_1_passive_wake0_and_wake_false_rejection(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t13.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    rt = Runtime(store=store, factory=factory, node_id="n13", recovery_interval_s=None, timers_enabled=False)
    inputs = rt.client.inputs
    try:
        p_tgt = await inputs.create_session(_desc("agent.p13@215", {"max_agent_depth": 2}), actor=HOST_ACTOR)
        await inputs.accept(p_tgt, "p-run", message_id="p13-m1", actor=HOST_ACTOR)
        p_batch = await inputs.claim(p_tgt, node_id="n13", boot_id="b13", ttl_s=60)
        assert p_batch is not None
        p_actor = TrustedActor("t1", "u1", p_tgt.session_id)

        c_tgt, c_start, _ = await inputs.create_child(
            _desc("agent.p13@215", {"agent_depth": 1}),
            parent=p_tgt,
            actor=p_actor,
            call_ref=MessageRef(store.store_id, p_tgt.session_id, 1, 1, "assistant", "tc-p01", 1, 0),
            tool_call_id="tc-p01",
            body="work-1",
            require_assistant_call=False,
        )

        # Reject wake=False with sync_wait_patch in accept() & accept_and_claim()
        with pytest.raises(RuntimeRequestError) as exc1:
            await inputs.accept(
                c_tgt, "bad", message_id="bad-w1", actor=p_actor, wake=False,
                sync_wait_patch={"message_id": "bad-w1", "parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": 0},
            )
        assert exc1.value.code == "invalid_options"
        with pytest.raises(RuntimeRequestError) as exc2:
            await inputs.accept_and_claim(
                c_tgt, "bad2", message_id="bad-w2", actor=p_actor, node_id="n13", boot_id="b13", wake=False,
                sync_wait_patch={"message_id": "bad-w2", "parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": 0},
            )
        assert exc2.value.code == "invalid_options"

        # Path B (running child + newer passive wake=0 row): must bind to delivered c_start, NOT passive row
        c_batch = await inputs.claim(c_tgt, node_id="n13", boot_id="b13", ttl_s=60)
        await inputs.accept(c_tgt, "[SUBTREE_EVENT passive]", message_id="passive-1", actor=HOST_ACTOR, kind="system_notice", wake=False)
        att_run = await inputs.attach_sync_wait(
            c_tgt, actor=p_actor, parent_target=p_tgt,
            parent_owner_epoch=p_batch.owner_epoch, parent_cancel_seq=p_batch.cancel_seq,
        )
        assert att_run.already_settled is False
        assert att_run.input_ref is not None
        assert att_run.input_ref.message_id == c_start.message_id

        fin = await inputs.final(c_batch, status="completed", final_text="DONE_ROUND_1")
        assert fin.result_ref is None

        # Path A & C (idle child + lingering passive wake=0 row): returns already_settled=True AND real latest_result
        att_idle = await inputs.attach_sync_wait(
            c_tgt, actor=p_actor, parent_target=p_tgt,
            parent_owner_epoch=p_batch.owner_epoch, parent_cancel_seq=p_batch.cancel_seq,
        )
        assert att_idle.already_settled is True
        assert att_idle.latest_result is not None
        assert att_idle.latest_result.status == "completed"
        assert att_idle.latest_result.final_text == "DONE_ROUND_1"
    finally:
        await rt.aclose()


# ── Scenario 14 (P0-2): 3-layer wait("all") catches L1 in waiting_continuation & skips idle wake=0 sibling ──


async def test_14_p0_2_wait_all_catches_waiting_continuation(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t14.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    gate_l2 = asyncio.Event()
    wait_all_out: list[dict[str, Any] | None] = [None]
    root_sid_14 = [""]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        _register_pass_turn(reg)
        depth = int(desc.config.get("agent_depth", 0))

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if depth == 0:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("s-idle", "spawn_agent", {"name": "done_sib", "task": "quick"}),
                            _tc("s-l1", "spawn_agent", {"name": "l1_wait", "background": True, "task": "spawn l2 and pass"}),
                        ],
                    )
                if call_idx == 2:
                    kids = await store._db.fetchall(
                        "SELECT session_id, descriptor_json FROM pl_sessions WHERE parent_session_id=?",
                        (root_sid_14[0],),
                    )
                    l1_sid = str(next(k["session_id"] for k in kids if json.loads(str(k["descriptor_json"]))["config"].get("name") == "l1_wait"))
                    done_sid = str(next(k["session_id"] for k in kids if json.loads(str(k["descriptor_json"]))["config"].get("name") == "done_sib"))
                    await rt.client.inputs.accept(
                        TargetRef(store.store_id, done_sid), "passive", message_id="pass-sib", actor=HOST_ACTOR, kind="system_notice", wake=False,
                    )
                    dl = now_ms() + 5000
                    while now_ms() < dl:
                        wc = await store._db.fetchone(
                            "SELECT 1 AS ok FROM pl_follow_up_queue WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL",
                            (l1_sid,),
                        )
                        fresh = await store._db.fetchone("SELECT execution_state FROM pl_sessions WHERE session_id=?", (l1_sid,))
                        if wc is not None and fresh is not None and str(fresh["execution_state"]) == "idle":
                            break
                        await asyncio.sleep(0.015)
                    asyncio.get_running_loop().call_later(0.05, gate_l2.set)
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("w-all", "manage_agents", {"action": "wait", "target": "all", "mode": "all", "timeout_s": 10})],
                    )
                wait_all_out[0] = json.loads(str([m for m in req.messages if m.get("role") == "tool"][-1]["content"]))
                return LLMResponse(raw_text="P02_DONE")

            if depth == 1:
                if desc.config.get("name") == "done_sib":
                    return LLMResponse(raw_text="QUICK_OK")
                users = [str(m.get("content", "")) for m in req.messages if m.get("role") == "user"]
                if not any("L2_RESULT_P02" in u for u in users):
                    if call_idx == 1:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("l2-bg", "spawn_agent", {"name": "l2", "background": True, "task": "leaf"})],
                        )
                    return LLMResponse(raw_text="", tool_calls=[_tc("pt", "pass_turn", {"reason": "wait l2"})])
                return LLMResponse(raw_text="L1_FINISHED_AFTER_L2")

            await gate_l2.wait()
            return LLMResponse(raw_text="L2_RESULT_P02")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.p02@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n14", capacity=6, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.p02@215", {"max_agent_depth": 2}), actor=HOST_ACTOR)
        root_sid_14[0] = root.session_id
        rec = await rt.client.send(root, "go", message_id="m-p02", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert wait_all_out[0] is not None
        assert wait_all_out[0].get("status") != "no_active_children"
        completed = wait_all_out[0]["completed"]
        assert len(completed) == 1
        assert completed[0]["name"] == "l1_wait"
        assert completed[0]["result"] == "L1_FINISHED_AFTER_L2"
    finally:
        await rt.aclose()


# ── Scenario 16 (P0-4, Invariant 4, & BEFORE_SPAWN SKIP): rollback on partial wait error & zero demote on parent abort ──


async def test_16_p0_4_rollback_invariant4_and_before_spawn_skip(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t16.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    gate_a = asyncio.Event()
    gate_b = asyncio.Event()
    parent_got_async_a = asyncio.Event()
    root_sid_16 = [""]
    wait_err_str = [""]
    skip_err_str = [""]
    turn1_done = [False]

    hooks = AgentHooks()

    def _reject_hook(ctx: Any) -> None:
        if ctx.name == "blocked_by_hook":
            ctx.directive = HookDirective.SKIP
            ctx.reject_reason = "policy_denied_spawn"

    hooks.register(HookPoint.SUBAGENT_BEFORE_SPAWN, _reject_hook)

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                users = [str(m.get("content", "")) for m in req.messages if m.get("role") == "user"]
                if any("ASYNC_A_DELIVERED" in u for u in users):
                    parent_got_async_a.set()
                    return LLMResponse(raw_text="GOT_ROLLBACK_A")
                if turn1_done[0]:
                    return LLMResponse(raw_text="IGNORE_LATER")
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("spA", "spawn_agent", {"name": "a", "background": True, "task": "a"}),
                            _tc("spB", "spawn_agent", {"name": "b", "background": True, "task": "b"}),
                            _tc("spSkip", "spawn_agent", {"name": "blocked_by_hook", "task": "nope"}),
                        ],
                    )
                if call_idx == 2:
                    tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
                    skip_err_str[0] = tms[2]
                    kids = await store._db.fetchall(
                        "SELECT session_id, descriptor_json, result_route_json FROM pl_sessions WHERE parent_session_id=?",
                        (root_sid_16[0],),
                    )
                    b_row = next(k for k in kids if json.loads(str(k["descriptor_json"]))["config"].get("name") == "b")
                    b_sid = str(b_row["session_id"])
                    b_route = json.loads(str(b_row["result_route_json"]))
                    b_q = await store._db.fetchone(
                        "SELECT item_id FROM pl_follow_up_queue WHERE session_id=? ORDER BY id ASC LIMIT 1", (b_sid,),
                    )
                    b_route["sync_wait"] = {"message_id": str(b_q["item_id"]), "parent_owner_epoch": 99999, "parent_cancel_seq": 0}
                    await store._db.execute(
                        "UPDATE pl_sessions SET result_route_json=? WHERE session_id=?", (json.dumps(b_route), b_sid),
                    )
                    await rt.client.inputs.accept(
                        TargetRef(store.store_id, b_sid), "second-waking",
                        message_id="b-second-waking", actor=TrustedActor("t1", "u1", root_sid_16[0]), wake=True,
                    )
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("wt-fail", "manage_agents", {"action": "wait", "target": ["a", "b"], "mode": "all", "timeout_s": 10})],
                    )
                wait_err_str[0] = str([m for m in req.messages if m.get("role") == "tool"][-1]["content"])
                turn1_done[0] = True
                return LLMResponse(raw_text="WAIT_FAILED_CLEANLY")
            if desc.config.get("name") == "a":
                await gate_a.wait()
                return LLMResponse(raw_text="ASYNC_A_DELIVERED")
            await gate_b.wait()
            return LLMResponse(raw_text="B_DONE")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.p04@215", _build)
    rt = Runtime(
        store=store, factory=factory, node_id="n16", capacity=6,
        recovery_interval_s=None, timers_enabled=False, hooks=hooks,
    )
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.p04@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        root_sid_16[0] = root.session_id
        rec = await rt.client.send(root, "go", message_id="m-p04", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert "policy_denied_spawn" in skip_err_str[0]
        assert "active synchronous waiter" in wait_err_str[0]

        # Child a's sync_wait MUST have been rolled back!
        kids = await store._db.fetchall(
            "SELECT descriptor_json, result_route_json FROM pl_sessions WHERE parent_session_id=?", (root.session_id,),
        )
        a_row = next(k for k in kids if json.loads(str(k["descriptor_json"]))["config"].get("name") == "a")
        assert "sync_wait" not in json.loads(str(a_row["result_route_json"]))

        gate_a.set()
        gate_b.set()
        await asyncio.wait_for(parent_got_async_a.wait(), timeout=5.0)

        # Invariant 4: parent cancel MUST NOT call promote_sync_wait_to_async!
        promote_calls_on_abort = [0]
        orig_promote = rt.client.inputs.promote_sync_wait_to_async

        async def _spy_promote(*args, **kw):
            promote_calls_on_abort[0] += 1
            return await orig_promote(*args, **kw)

        rt.client.inputs.promote_sync_wait_to_async = _spy_promote  # type: ignore[method-assign]
        slow_started = asyncio.Event()
        slow_gate = asyncio.Event()

        async def _build_inv4(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
            reg = ToolRegistry()
            create_subagent_tools(manager_box[0]).register(reg)
            is_child = int(desc.config.get("agent_depth", 0)) == 1

            async def _llm_i(_req: Any, call_idx: int) -> LLMResponse:
                if not is_child and call_idx == 1:
                    return LLMResponse(raw_text="", tool_calls=[_tc("inv4", "spawn_agent", {"name": "slow", "task": "hang"})])
                if is_child:
                    slow_started.set()
                    await slow_gate.wait()
                return LLMResponse(raw_text="done")

            return ExecutionEnvironment(llm=_MockLLM(_llm_i), tool_registry=reg, config=AgentLoopConfig(max_rounds=4))

        factory.register("agent.inv4@215", _build_inv4)
        inv_root = await rt.open_session(_desc("agent.inv4@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        inv_rec = await rt.client.send(inv_root, "go", message_id="m-inv4", actor=HOST_ACTOR)
        await asyncio.wait_for(slow_started.wait(), timeout=5.0)
        await rt.client.cancel(inv_root, actor=HOST_ACTOR, scope="subtree", reason="user abort")
        slow_gate.set()
        inv_res = await rt.client.wait(inv_rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 5_000)
        assert inv_res.status == "cancelled"
        assert promote_calls_on_abort[0] == 0
    finally:
        await rt.aclose()


# ── Scenario 17 (3-DB matrix: SQLite + PostgreSQL 16 + MySQL 8.4): sync_wait store protocol parity ──


async def test_17_three_db_sync_wait_protocol_parity(registry_store) -> None:
    """Exercises sync_wait store invariants across SQLite, PostgreSQL 16, and MySQL 8.4,
    including MySQL 9-bit route_changed mid-turn attach_sync_wait detection and 0-UPDATE completed fast path.
    """
    store, _connect = registry_store
    from power_loop.agent.runtime_store import RuntimeInputStore

    port = RuntimeInputStore(store)
    p_tgt = await port.create_session(_desc("agent.db3@215", {"max_agent_depth": 2}), actor=HOST_ACTOR)
    await port.accept(p_tgt, "p-run", message_id="db3-pm1", actor=HOST_ACTOR)
    p_batch = await port.claim(p_tgt, node_id="ndb", boot_id="bdb", ttl_s=60)
    assert p_batch is not None
    p_actor = TrustedActor("t1", "u1", p_tgt.session_id)

    # 1. create_child with sync_wait + mid-turn normal completion + idempotent retry (0 creation_conflict)
    c1_ref = MessageRef(store.store_id, p_tgt.session_id, 1, 1, "assistant", "tc-db3-1", 1, 0)
    c1_desc = _desc("agent.db3@215", {"agent_depth": 1})
    c1_tgt, c1_start, c1_rec = await port.create_child(
        c1_desc,
        parent=p_tgt,
        actor=p_actor,
        call_ref=c1_ref,
        tool_call_id="tc-db3-1",
        body="db3 work 1",
        require_assistant_call=False,
        sync_wait={"parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": p_batch.cancel_seq},
    )
    assert c1_rec.newly_accepted is True
    c1_b = await port.claim(c1_tgt, node_id="ndb", boot_id="bdb", ttl_s=60)
    assert c1_b is not None
    c1_fin = await port.final(c1_b, status="completed", final_text="DB3_SYNC_OK")
    # 6-part guard passed -> parent inbox delivery suppressed!
    assert c1_fin.result_ref is None
    # Idempotent retry after sync_wait cleared -> ZERO creation_conflict!
    c1_tgt2, _, c1_rec2 = await port.create_child(
        c1_desc,
        parent=p_tgt,
        actor=p_actor,
        call_ref=c1_ref,
        tool_call_id="tc-db3-1",
        body="db3 work 1",
        require_assistant_call=False,
        sync_wait={"parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": p_batch.cancel_seq},
    )
    assert c1_tgt2 == c1_tgt
    assert c1_rec2.newly_accepted is False

    # 2. Mid-turn attach_sync_wait on ALREADY-RUNNING async child with pre-appended assistant message
    #    (result_seq is not None -> write_message=False -> ONLY MySQL bit 5 route_changed triggers diag!)
    c2_ref = MessageRef(store.store_id, p_tgt.session_id, 2, 2, "assistant", "tc-db3-2", 1, 0)
    c2_tgt, c2_start, _ = await port.create_child(
        _desc("agent.db3@215", {"agent_depth": 1}),
        parent=p_tgt,
        actor=p_actor,
        call_ref=c2_ref,
        tool_call_id="tc-db3-2",
        body="db3 async then wait",
        require_assistant_call=False,
    )
    c2_b = await port.claim(c2_tgt, node_id="ndb", boot_id="bdb", ttl_s=60)
    assert c2_b is not None
    # Pre-append assistant message just like real RuntimeWorker so result_seq is non-None (write_message=False)!
    c2_asst_seq = c2_b.message_seq + 1
    await store.append_message_fenced(
        c2_tgt.session_id,
        owner_epoch=c2_b.owner_epoch,
        seq=c2_asst_seq,
        role="assistant",
        content="DB3_ATTACHED_OK",
        send_index=c2_b.send_index,
    )
    # Enqueue passive wake=0 row while running -> attach_sync_wait MUST still bind to c2_start!
    await port.accept(c2_tgt, "passive", message_id="db3-pass-1", actor=HOST_ACTOR, kind="system_notice", wake=False)
    att = await port.attach_sync_wait(
        c2_tgt,
        actor=p_actor,
        parent_target=p_tgt,
        parent_owner_epoch=p_batch.owner_epoch,
        parent_cancel_seq=p_batch.cancel_seq,
    )
    assert att.already_settled is False
    assert att.input_ref == c2_start
    c2_fin = await port.final(
        c2_b,
        status="completed",
        final_text="DB3_ATTACHED_OK",
        result_seq=c2_asst_seq,
        next_seq=c2_asst_seq + 1,
    )
    # Genuine MySQL bit 5 (route_changed) verification with write_message=False!
    assert c2_fin.result_ref is None

    # 3. promote_sync_wait_to_async Branch A on 0-UPDATE normally completed round + attach_sync_wait idle last_row!
    promo_done = await port.promote_sync_wait_to_async(
        c2_tgt, actor=p_actor, expected_message_id=c2_start.message_id, parent_target=p_tgt,
    )
    assert promo_done.promoted is False
    assert promo_done.settled_result is not None
    assert promo_done.settled_result.status == "completed"
    assert promo_done.settled_result.final_text == "DB3_ATTACHED_OK"

    att_idle = await port.attach_sync_wait(
        c2_tgt,
        actor=p_actor,
        parent_target=p_tgt,
        parent_owner_epoch=p_batch.owner_epoch,
        parent_cancel_seq=p_batch.cancel_seq,
    )
    assert att_idle.already_settled is True
    assert att_idle.latest_result is not None
    assert att_idle.latest_result.final_text == "DB3_ATTACHED_OK"

    # 4. accept_and_claim with sync_wait_patch -> mid-turn promote Branch B -> final(result_seq=...)
    #    (write_message=False -> ONLY MySQL bit 5 route_changed detects cleared sync_wait and delivers async!)
    r3, b3, _ = await port.accept_and_claim(
        c1_tgt,
        "round 2 sync",
        message_id="db3-r2",
        actor=p_actor,
        node_id="ndb",
        boot_id="bdb",
        ttl_s=60,
        sync_wait_patch={
            "message_id": "db3-r2",
            "parent_owner_epoch": p_batch.owner_epoch,
            "parent_cancel_seq": p_batch.cancel_seq,
        },
    )
    assert r3.newly_accepted is True
    assert b3 is not None
    assert b3.result_route is not None and b3.result_route["sync_wait"]["message_id"] == "db3-r2"
    c1_r2_seq = b3.message_seq + 1
    await store.append_message_fenced(
        c1_tgt.session_id,
        owner_epoch=b3.owner_epoch,
        seq=c1_r2_seq,
        role="assistant",
        content="DB3_DEMOTED_ASYNC",
        send_index=b3.send_index,
    )
    # Demote Branch B before final -> final() with write_message=False MUST detect route_changed and deliver async!
    promo_b = await port.promote_sync_wait_to_async(
        c1_tgt, actor=p_actor, expected_message_id="db3-r2", parent_target=p_tgt,
    )
    assert promo_b.promoted is True
    fin3 = await port.final(
        b3,
        status="completed",
        final_text="DB3_DEMOTED_ASYNC",
        result_seq=c1_r2_seq,
        next_seq=c1_r2_seq + 1,
    )
    assert fin3.result_ref is not None
    assert fin3.result_ref.session_id == p_tgt.session_id

    # 5. P1-1 regression: Branch A clears stale sync_wait (e.g. cancelled pending input),
    #    and max_active_children enforces capacity_exceeded.
    c3_ref = MessageRef(store.store_id, p_tgt.session_id, 3, 3, "assistant", "tc-db3-3", 1, 0)
    c3_tgt, c3_start, _ = await port.create_child(
        _desc("agent.db3@215", {"agent_depth": 1}),
        parent=p_tgt,
        actor=p_actor,
        call_ref=c3_ref,
        tool_call_id="tc-db3-3",
        body="db3 cancel before run",
        require_assistant_call=False,
        sync_wait={"parent_owner_epoch": p_batch.owner_epoch, "parent_cancel_seq": p_batch.cancel_seq},
    )
    # max_active_children=1 rejects a second active child while c3 is queued
    c4_ref = MessageRef(store.store_id, p_tgt.session_id, 4, 4, "assistant", "tc-db3-4", 1, 0)
    with pytest.raises(RuntimeRequestError) as cap_exc:
        await port.create_child(
            _desc("agent.db3@215", {"agent_depth": 1}),
            parent=p_tgt,
            actor=p_actor,
            call_ref=c4_ref,
            tool_call_id="tc-db3-4",
            body="over cap",
            require_assistant_call=False,
            max_active_children=1,
        )
    assert cap_exc.value.code == "capacity_exceeded"

    # Cancel pending c3 (does not run _final_tx -> sync_wait remains on route until Branch A promote cleans it)
    await port.cancel(c3_tgt, actor=p_actor, scope="self", reason="cancel pending")
    promo_c3 = await port.promote_sync_wait_to_async(
        c3_tgt, actor=p_actor, expected_message_id=c3_start.message_id, parent_target=p_tgt,
    )
    assert promo_c3.promoted is False
    c3_row = await store._db.fetchone(
        f"SELECT result_route_json FROM {port.s} WHERE session_id=?", (c3_tgt.session_id,),
    )
    assert "sync_wait" not in json.loads(str(c3_row["result_route_json"]))


# ── Scenario 18 (P1-1, P1-3, P2-3): stale sync_wait send("parent") not blocked, wait --any / bare wait / --timeout-s, padded denied tool ──


async def test_18_stale_sync_wait_send_parent_wait_any_and_padded_denied_tool(tmp_path: Path) -> None:
    store = await open_store(str(tmp_path / "t18.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    root_sid_18 = [""]
    child_send_parent_resp = [""]
    padded_err = [""]
    bare_wait_resp = [""]
    wait_any_cli_resp = [""]
    child_gate = asyncio.Event()
    parent_done = [False]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        defn, handler = create_subagent_cli_tool(manager_box[0])
        reg.register(defn, handler)
        _register_dummy_tool(reg, "read_file")
        _register_dummy_tool(reg, "write_file")
        is_child = int(desc.config.get("agent_depth", 0)) == 1

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if not is_child:
                if parent_done[0]:
                    return LLMResponse(raw_text="ACK_MSG")
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("pad", "agent_ctl", {"command": 'run --read-only --tools " write_file " "bad"'}),
                            _tc("bg1", "agent_ctl", {"command": 'run --name c1 --bg --timeout-s 30 "work"'}),
                            _tc("bw", "agent_ctl", {"command": "wait"}),
                        ],
                    )
                if call_idx == 2:
                    tms = [str(m.get("content", "")) for m in req.messages if m.get("role") == "tool"]
                    padded_err[0] = tms[0]
                    bare_wait_resp[0] = tms[2]
                    # Plant a STALE sync_wait pointing to c1's ALREADY-COMPLETED start input with parent's CURRENT
                    # (owner_epoch, cancel_seq), then send an async bg round 2 -> c1 calling `send parent` MUST succeed!
                    kids = await store._db.fetchall(
                        "SELECT session_id, result_route_json, start_input_message_id FROM pl_sessions WHERE parent_session_id=?",
                        (root_sid_18[0],),
                    )
                    c1_sid = str(kids[0]["session_id"])
                    p_row = await store._db.fetchone(
                        "SELECT owner_epoch, cancel_seq FROM pl_sessions WHERE session_id=?", (root_sid_18[0],),
                    )
                    r_obj = json.loads(str(kids[0]["result_route_json"]))
                    r_obj["sync_wait"] = {
                        "message_id": str(kids[0]["start_input_message_id"]),
                        "parent_owner_epoch": int(p_row["owner_epoch"]),
                        "parent_cancel_seq": int(p_row["cancel_seq"]),
                    }
                    await store._db.execute(
                        "UPDATE pl_sessions SET result_route_json=? WHERE session_id=?", (json.dumps(r_obj), c1_sid),
                    )
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("s2", "agent_ctl", {"command": 'send --bg c1 "round2_ask_parent"'})],
                    )
                if call_idx == 3:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("wa", "agent_ctl", {"command": "wait --any --timeout-s 15 c1"})],
                    )
                wait_any_cli_resp[0] = str([m for m in req.messages if m.get("role") == "tool"][-1]["content"])
                parent_done[0] = True
                return LLMResponse(raw_text="T18_OK")

            users = [str(m.get("content", "")) for m in req.messages if m.get("role") == "user"]
            if any("round2_ask_parent" in u for u in users):
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("askp", "agent_ctl", {"command": 'send parent "async_msg_despite_stale_sw"'})],
                    )
                child_send_parent_resp[0] = str([m for m in req.messages if m.get("role") == "tool"][-1]["content"])
                child_gate.set()
                return LLMResponse(raw_text="C1_R2_DONE")
            return LLMResponse(raw_text="C1_R1_DONE")

        return ExecutionEnvironment(llm=_MockLLM(_llm_fn), tool_registry=reg, config=AgentLoopConfig(max_rounds=8))

    factory.register("agent.t18@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n18", capacity=4, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(
        create_subagent_manager(
            runtime=rt,
            read_only_policy=ReadOnlyPolicy(
                denied_tools={"write_file"},
                default_tools={"read_file"},
            ),
        )
    )
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.t18@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        root_sid_18[0] = root.session_id
        rec = await rt.client.send(root, "go", message_id="m-t18", actor=HOST_ACTOR)
        res = await rt.client.wait(rec.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        # P2-3: padded " write_file " rejected explicitly as forbidden
        assert "denied tools" in padded_err[0]
        # P1-3: bare `wait` defaulted to all & returned valid JSON
        bw_obj = json.loads(bare_wait_resp[0])
        assert bw_obj["mode"] == "all"
        # P1-1: stale sync_wait pointing to completed round 1 did NOT block async round 2's send("parent")!
        assert "sent_to_parent" in child_send_parent_resp[0]
        # P1-3: `wait --any --timeout-s 15 c1` worked and returned pure JSON with --timeout-s hint
        wa_obj = json.loads(wait_any_cli_resp[0])
        assert wa_obj["mode"] == "any"
        assert any("'--timeout-s' is an alias for '--timeout'" in h for h in wa_obj.get("hints", []))
    finally:
        await rt.aclose()


# ── Scenario 19 (GATE-297-POST): P1-5 LRU inputs.close + waiting_continuation skip, P1-6 >205 closed children, P2 cli_kit Spec 08 §4.1 & manage_agents(wait) default 'all' ──


async def test_19_post_audit_lru_close_205_closed_children_and_cli_spec08(tmp_path: Path) -> None:
    # Core P2: cli_kit Spec 08 §4.1 double-quote unescape ONLY \" and \\ (preserves \n, \t, \$, \`)
    toks = tokenize_virtual_cli(r'run "line1\nline2\t\$a\`b \"q\" \\s"')
    assert toks == ["run", r'line1\nline2\t\$a\`b "q" \s']

    store = await open_store(str(tmp_path / "t19.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    root_sid_19 = [""]
    ps_open_out: list[dict[str, Any] | None] = [None]
    ps_all_out: list[dict[str, Any] | None] = [None]
    wait_omit_out: list[dict[str, Any] | None] = [None]
    turn_num = [0]

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        depth = int(desc.config.get("agent_depth", 0))

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if depth == 0:
                if turn_num[0] == 1:
                    if call_idx == 1:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[
                                _tc("wo", "manage_agents", {"action": "wait"}),
                                _tc("po", "manage_agents", {"action": "ps"}),
                                _tc("pa", "manage_agents", {"action": "ps", "all": True}),
                            ],
                        )
                    tms = [json.loads(str(m["content"])) for m in req.messages if m.get("role") == "tool"]
                    wait_omit_out[0] = tms[0]
                    ps_open_out[0] = tms[1]
                    ps_all_out[0] = tms[2]
                    return LLMResponse(raw_text="T19_TURN1_OK")
                if turn_num[0] == 2:
                    if call_idx == 1:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("sp_lru", "spawn_agent", {"name": "lru_trigger", "task": "go"})],
                        )
                    return LLMResponse(raw_text="T19_TURN2_OK")
            return LLMResponse(raw_text="CHILD_OK")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, tool_result_max_chars=200_000),
        )

    factory.register("agent.t19@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n19", capacity=6, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt, max_open_children=2))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.t19@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        root_sid_19[0] = root.session_id

        # P1-6: Seed 205 CLOSED children directly, then create open child #206 (`alive_206`)
        base_ts = now_ms() - 100_000
        for i in range(205):
            sid = f"ses_closed_{i:03d}"
            djson = json.dumps({
                "schema_version": 2,
                "kind": "agent",
                "definition_ref": "agent.t19@215",
                "model_profile_ref": "m@215",
                "tool_profile_ref": "t@215",
                "hook_profile_ref": "h@215",
                "resource_profile_ref": "r@215",
                "config": {"name": f"old_{i}", "agent_depth": 1},
                "host_context": {},
            })
            await store._db.execute(
                "INSERT INTO pl_sessions (session_id, tenant_id, principal_id, session_kind, lifecycle, execution_state, "
                "parent_session_id, root_session_id, depth, send_index, next_seq, pending_count, pending_bytes, wake_pending_count, "
                "owner_epoch, cancel_seq, cancel_propagation, descriptor_json, descriptor_hash, creation_identity_hash, created_at, updated_at) "
                "VALUES (?, ?, ?, 'agent', 'closed', 'idle', ?, ?, 1, 1, 1, 0, 0, 0, 1, 0, 'linked', ?, ?, ?, ?, ?)",
                (sid, HOST_ACTOR.tenant_id, HOST_ACTOR.principal_id, root.session_id, root.session_id, djson, "a" * 64, f"{i:064x}", base_ts + i, base_ts + i),
            )

        open_kids: list[str] = []
        parent_actor_19 = TrustedActor(HOST_ACTOR.tenant_id, HOST_ACTOR.principal_id, root.session_id)
        for idx, nm in enumerate(("wc_protected", "busy_protected", "evictable_idle")):
            c_target, c_start_ref, _ = await rt.client.inputs.create_child(
                _desc("agent.t19@215", {"name": nm, "agent_depth": 1, "max_agent_depth": 1}),
                parent=root,
                actor=parent_actor_19,
                call_ref=MessageRef(
                    store_id=store.store_id,
                    session_id=root.session_id,
                    id=idx + 1,
                    seq=idx + 1,
                    role="assistant",
                    tool_call_id=f"c_seed_{idx}",
                    send_index=1,
                    round_index=0,
                ),
                tool_call_id=f"c_seed_{idx}",
                body="init",
                require_assistant_call=False,
            )
            await rt.client._notify(c_target, c_start_ref.message_id, c_start_ref, ["work", "activation"])
            await rt.client.wait(c_start_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 5000)
            open_kids.append(c_target.session_id)

        wc_sid, busy_sid, evict_sid = open_kids

        # Turn 1: Verify P1-6 (`ps` sees all 3 open children past 205 closed rows; `ps --all` orders DESC) & P2 omitted wait target defaults to 'all'
        turn_num[0] = 1
        r1 = await rt.client.send(root, "turn1", message_id="m-t19-1", actor=HOST_ACTOR)
        await rt.client.wait(r1.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert wait_omit_out[0] is not None and wait_omit_out[0]["status"] == "no_active_children"
        open_names = {a.get("name") for a in (ps_open_out[0] or {}).get("agents", [])}
        assert {"wc_protected", "busy_protected", "evictable_idle"}.issubset(open_names)
        all_agents = (ps_all_out[0] or {}).get("agents", [])
        assert all_agents[0].get("name") != "old_0"

        # P1-5: Mark wc_protected as having an active waiting_continuation row, and make inputs.close raise SessionBusy on busy_protected!
        await store._db.execute(
            "UPDATE pl_follow_up_queue SET status='waiting_continuation', terminal_status=NULL WHERE session_id=?",
            (wc_sid,),
        )
        # Age updated_at so wc_protected is oldest, busy_protected is 2nd oldest, evictable_idle is 3rd
        await store._db.execute("UPDATE pl_sessions SET updated_at=? WHERE session_id=?", (base_ts + 1, wc_sid))
        await store._db.execute("UPDATE pl_sessions SET updated_at=? WHERE session_id=?", (base_ts + 2, busy_sid))
        await store._db.execute("UPDATE pl_sessions SET updated_at=? WHERE session_id=?", (base_ts + 3, evict_sid))

        orig_close = rt.client.inputs.close
        busy_hit = [False]

        async def _guarded_close(target: TargetRef, **kw: Any) -> Any:
            if target.session_id == busy_sid:
                busy_hit[0] = True
                raise SessionBusy(busy_sid)
            return await orig_close(target, **kw)

        rt.client.inputs.close = _guarded_close  # type: ignore[method-assign]
        try:
            turn_num[0] = 2
            r2 = await rt.client.send(root, "turn2", message_id="m-t19-2", actor=HOST_ACTOR)
            await rt.client.wait(r2.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        finally:
            rt.client.inputs.close = orig_close  # type: ignore[method-assign]

        # Assert P1-5: wc_protected remained open (skipped), busy_protected raised SessionBusy & remained open (NOT aborted!),
        # and evictable_idle WAS closed cleanly!
        assert busy_hit[0] is True
        wc_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (wc_sid,))
        busy_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (busy_sid,))
        evict_row = await store._db.fetchone("SELECT lifecycle FROM pl_sessions WHERE session_id=?", (evict_sid,))
        assert str(wc_row["lifecycle"]) == "open"
        assert str(busy_row["lifecycle"]) == "open"
        assert str(evict_row["lifecycle"]) == "closed"
    finally:
        await rt.aclose()


async def test_20_wait_any_early_return_fires_subagent_settled_without_crash(tmp_path: Path) -> None:
    """NEW-P1-1 regression: wait(mode='any') early-return path fires SUBAGENT_SETTLED without TypeError/AttributeError."""
    store = await open_store(str(tmp_path / "t20.db"), table_prefix="pl_")
    factory = RegistryRuntimeFactory()
    manager_box: list[Any] = []
    running_a_gate = asyncio.Event()
    settled_events: list[Any] = []
    wait_out: list[dict[str, Any] | None] = [None]
    settled_b_done = asyncio.Event()

    hooks = AgentHooks()

    async def _on_settled(ctx: Any) -> None:
        settled_events.append(ctx)

    hooks.register(HookPoint.SUBAGENT_SETTLED, _on_settled)

    async def _build(desc: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        reg = ToolRegistry()
        create_subagent_tools(manager_box[0]).register(reg)
        depth = int(desc.config.get("agent_depth", 0))
        nm = str(desc.config.get("name") or "")

        async def _llm_fn(req: Any, call_idx: int) -> LLMResponse:
            if depth == 0:
                if call_idx == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("sp_a", "spawn_agent", {"name": "running_a", "task": "slow", "background": True}),
                            _tc("sp_b", "spawn_agent", {"name": "settled_b", "task": "fast", "background": True}),
                        ],
                    )
                if call_idx == 2:
                    await asyncio.wait_for(settled_b_done.wait(), timeout=5.0)
                    await asyncio.sleep(0.05)
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            _tc("w_any", "manage_agents", {"action": "wait", "target": "running_a,settled_b", "mode": "any"}),
                        ],
                    )
                last_tool = [m for m in req.messages if m.get("role") == "tool"][-1]
                wait_out[0] = json.loads(str(last_tool["content"]))
                return LLMResponse(raw_text="T20_OK")
            if nm == "running_a":
                await asyncio.wait_for(running_a_gate.wait(), timeout=5.0)
                return LLMResponse(raw_text="A_DONE")
            if nm == "settled_b":
                settled_b_done.set()
                return LLMResponse(raw_text="B_DONE")
            return LLMResponse(raw_text="OK")

        return ExecutionEnvironment(
            llm=_MockLLM(_llm_fn),
            tool_registry=reg,
            hooks=hooks if depth == 0 else None,
            config=AgentLoopConfig(max_rounds=6),
        )

    factory.register("agent.t20@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="n20", capacity=6, recovery_interval_s=None, timers_enabled=False)
    manager_box.append(create_subagent_manager(runtime=rt))
    await rt.worker.start()
    try:
        root = await rt.open_session(_desc("agent.t20@215", {"max_agent_depth": 1}), actor=HOST_ACTOR)
        r = await rt.client.send(root, "run t20", message_id="m-t20-1", actor=HOST_ACTOR)
        res = await rt.client.wait(r.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        assert wait_out[0] is not None
        assert wait_out[0]["mode"] == "any"
        assert any(c.get("name") == "settled_b" for c in wait_out[0].get("completed", []))
        assert any(s.get("name") == "running_a" for s in wait_out[0].get("still_running", []))
        assert any(ev.name == "running_a" and ev.degraded_to_bg is True for ev in settled_events)
    finally:
        running_a_gate.set()
        await rt.aclose()




