"""Design 299 Wave 2 conformance & regression suite for Python ``power-loop`` SDK.

Covers all 12 Spec 09 §6 conformance scenarios plus Wave 1/2 P0/P1/P2 regressions:
1. templates / syntax / check dry-run, multi-problem aggregation, Fail-Closed uses: skill:,
   @home/ & symlink blocking on --file and uses: file:
2. Default synchronous run (workflow_ctl + JSON 2+1), sync_wait suppression (0 parent ghost wake),
   WORKFLOW_BEFORE_RUN / WORKFLOW_STARTED (graph_summary) / WORKFLOW_SETTLED + on_workflow_driver_settled
3. Sync timeout degradation to background (running_in_background) + single-shot async workflow_result
4. Running leaf send (--steer / follow-up non-blocking, rejecting --timeout / background=False) + ps running leaf
5. Post-completion resume_run via send (single-tx, resume_meta, sync default, immutable result_route_json.input_ref)
6. wait(all) & wait(any) with also_completed race & WORKFLOW_SETTLED emission
7. logs + --export-file (0600, O_EXCL workflow_export_path_exists, read-only block, @home/ & symlink block, @workspace/)
8. kill queued unclaimed driver (driver_voided=True on WORKFLOW_SIGNALED, 0 on_workflow_driver_settled bypass)
   & kill actively running driver (on_workflow_driver_settled fires once with status=cancelled)
9. Strict Fail-Closed WorkflowCeiling (inherit_parent_tools/skills=False + None -> empty set, tool_exclude,
   leaf_rounds_ceiling, allowed_templates=frozenset())
10. workflow_ctl --arg comma & JSON array/object preservation + matrix expansion + JSON 2+1 parity
11. Execution role & depth stripping (workflow_node, max_agent_depth, max_spawn_depth, read_only parent)
12. capacity=1 concurrent sync parallel workflows + background noise session stress test (P1-3 leaf priority propagation)
13. WORKFLOW_BEFORE_RUN HookDirective.SKIP rejection (initial run & resume)
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from power_loop import (
    AgentHooks,
    AgentLoopConfig,
    ExecutionEnvironment,
    HookDirective,
    HookPoint,
    LLMResponse,
    LLMService,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeDescriptor,
    RuntimeEnv,
    RuntimeRequestError,
    TargetRef,
    ToolDefinition,
    ToolRegistry,
    TrustedActor,
    WorkflowCeiling,
    WorkflowDriverSettledEvent,
    WorkflowTemplateCatalog,
    WorkflowTemplateSummary,
    build_workflow_graph_summary,
    create_workflow_cli_tool,
    create_workflow_manager,
    create_workflow_tools,
    open_store,
)
from power_loop.agent.runtime_store import now_ms
from power_loop.agent.runtime_types import canonical
from power_loop.core.agent_context import _current_loop, _current_session_id
from power_loop.runtime.env import runtime_env_context
from power_loop.runtime.pricing import Free
from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolRuntimeContract
from power_loop.workflow import journal
from power_loop.workflow.spec import WorkflowSpec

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
        return json.dumps({"tool": name, "ok": True})

    reg.register(
        ToolDefinition(
            name=name,
            description=f"Dummy {name}",
            input_schema={"type": "object", "properties": {}},
            pricing=Free("dummy"),
        ),
        FunctionRuntimeTool(_fn, ToolRuntimeContract(f"dummy.{name}")),
        overwrite=True,
    )


@contextmanager
def _direct_session_ctx(sid: str, rt: Runtime, env: RuntimeEnv):
    fake_loop = SimpleNamespace(store=rt.store, config=AgentLoopConfig(), _runtime_worker=rt.worker, _runtime_worker_context=None)
    t_sid = _current_session_id.set(sid)
    t_loop = _current_loop.set(fake_loop)  # type: ignore[arg-type]
    try:
        with runtime_env_context(env):
            yield
    finally:
        _current_loop.reset(t_loop)
        _current_session_id.reset(t_sid)


async def _wait_for(predicate: Callable[[], Any], *, timeout_s: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        val = predicate()
        if asyncio.iscoroutine(val) or hasattr(val, "__await__"):
            val = await val
        if val:
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out waiting for predicate")


def _extract_tool_results(req: Any) -> list[str]:
    return [str(m.get("content") or "") for m in req.messages if m.get("role") == "tool"]


def _extract_last_tool_result(req: Any) -> str:
    items = _extract_tool_results(req)
    return items[-1] if items else ""


def _build_harness(
    tmp_path: Path,
    *,
    parent_llm_handler: Callable[[Any, int], Any],
    leaf_llm_handler: Callable[[RuntimeDescriptor, Any, int], Any],
    template_catalog: WorkflowTemplateCatalog | None = None,
    ceiling: WorkflowCeiling | None = None,
    hooks: AgentHooks | None = None,
    capacity: int = 8,
    max_active_workflows: int | None = 4,
    default_background: bool = False,
    default_sync_timeout_s: float = 180.0,
    allow_inline_yaml: bool = True,
    allow_workspace_files: bool = True,
    on_workflow_driver_settled: Callable[[WorkflowDriverSettledEvent], Any] | None = None,
    extra_tools: tuple[str, ...] = ("read_file", "grep", "bash"),
    inspect_leaf_registry: Callable[[RuntimeDescriptor, ToolRegistry], None] | None = None,
    output_mode: str = "text",
):
    ws = tmp_path / "workspace"
    home = tmp_path / "home"
    ws.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    env = RuntimeEnv(workspace_dir=ws, home_dir=home)

    factory = RegistryRuntimeFactory()
    for prof in ("mock-model@215", "mock-tools@215", "mock-hooks@215", "mock-res@215"):
        factory.register_profile(prof)

    rt_holder: dict[str, Any] = {}

    async def _build(descriptor: RuntimeDescriptor, _exec_ctx: Any) -> ExecutionEnvironment:
        mgr = rt_holder["manager"]
        reg = ToolRegistry()
        for t in extra_tools:
            _register_dummy_tool(reg, t)
        wf_cli_def, wf_cli_tool = create_workflow_cli_tool(mgr)
        reg.register(wf_cli_def, wf_cli_tool, overwrite=True)
        create_workflow_tools(mgr).register(reg, overwrite=True)

        if descriptor.kind == "workflow_driver":
            return ExecutionEnvironment(
                llm=_MockLLM(lambda _r, _i: LLMResponse(raw_text="driver")),
                tool_registry=reg,
                config=AgentLoopConfig(system_prompt="driver", max_rounds=4),
                hooks=hooks,
                runtime_env=env,
            )

        is_leaf = "workflow_node" in (descriptor.config or {})
        if is_leaf:
            if inspect_leaf_registry is not None:
                inspect_leaf_registry(descriptor, reg)

            def _leaf_fn(req: Any, idx: int, _d: RuntimeDescriptor = descriptor) -> Any:
                return leaf_llm_handler(_d, req, idx)

            leaf_sys = (
                (descriptor.config or {}).get("child_options", {}).get("system_prompt")
                or (descriptor.config or {}).get("child_spec", {}).get("system_prompt")
                or (descriptor.config or {}).get("system_prompt")
                or "leaf"
            )
            return ExecutionEnvironment(
                llm=_MockLLM(_leaf_fn),
                tool_registry=reg,
                config=AgentLoopConfig(
                    system_prompt=str(leaf_sys),
                    max_rounds=int((descriptor.config or {}).get("max_rounds") or 6),
                ),
                hooks=hooks,
                runtime_env=env,
            )

        return ExecutionEnvironment(
            llm=_MockLLM(parent_llm_handler),
            tool_registry=reg,
            config=AgentLoopConfig(system_prompt="parent", max_rounds=12),
            hooks=hooks,
            runtime_env=env,
        )

    factory.register("test-agent@215", _build)

    async def _start() -> tuple[Runtime, Any, RuntimeEnv]:
        store = await open_store(str(tmp_path / "test.db"))
        rt = Runtime(
            store=store,
            factory=factory,
            node_id="n1",
            boot_id="b1",
            capacity=capacity,
            recovery_interval_s=None,
            timers_enabled=False,
            hooks=hooks,
            on_workflow_driver_settled=on_workflow_driver_settled,
        )
        mgr = create_workflow_manager(
            runtime=rt,
            template_catalog=template_catalog,
            ceiling=ceiling,
            runtime_env=env,
            default_background=default_background,
            output_mode=output_mode,  # type: ignore[arg-type]
            allow_inline_yaml=allow_inline_yaml,
            allow_workspace_files=allow_workspace_files,
            default_sync_timeout_s=default_sync_timeout_s,
            max_active_workflows=max_active_workflows,
            hooks=hooks,
        )
        rt_holder["runtime"] = rt
        rt_holder["manager"] = mgr
        await rt.worker.start()
        return rt, mgr, env

    return _start, ws, home


async def test_scenario_1_and_9_templates_syntax_check_ceilings_and_security(tmp_path: Path) -> None:
    """Scenario 1 & 9: templates, syntax, check, Fail-Closed uses: skill:, @home/ & symlink block, Fail-Closed ceilings."""
    results_seen: list[dict[str, Any]] = []

    tpl_yaml = """
name: review-tpl
inputs:
  topic: { default: "auth" }
jobs:
  step1:
    prompt: "Review ${{ inputs.topic }}"
    tools: [read_file]
"""
    cat = WorkflowTemplateCatalog(
        resolve_raw=lambda name, _ctx: tpl_yaml if name == "review" else None,
        list_templates=lambda _ctx: [
            WorkflowTemplateSummary(name="review", description="Review flow", inputs=("topic",), nodes=("step1",)),
            WorkflowTemplateSummary(name="secret", description="Blocked"),
        ],
        allowed_templates=frozenset({"review"}),
    )

    def _parent(req: Any, idx: int) -> LLMResponse:
        if idx > 1:
            raw = _extract_last_tool_result(req)
            try:
                results_seen.append(json.loads(raw))
            except Exception:
                results_seen.append({"raw": raw})
        calls = [
            _tc("c1", "workflow_ctl", {"command": "templates"}),
            _tc("c2", "workflow_ctl", {"command": "syntax"}),
            _tc("c3", "workflow_ctl", {"command": "check --template review"}),
            _tc("c4", "workflow_ctl", {"command": "check --template secret"}),
            _tc(
                "c5",
                "workflow_ctl",
                {
                    "command": "check",
                    "input": "name: bad\njobs:\n  a:\n    uses: skill:demo/charter.md\n  b:\n    uses: file:missing.md\n",
                },
            ),
            _tc("c6", "workflow_ctl", {"command": "check --file @home/.cache/evil.yaml"}),
            _tc("c7", "workflow_ctl", {"command": "check --file link.yaml"}),
            _tc(
                "c8",
                "workflow_ctl",
                {
                    "command": "check",
                    "input": "name: over\njobs:\n  a:\n    prompt: 'hi'\n    tools: [bash]\n",
                },
            ),
        ]
        if idx <= len(calls):
            return LLMResponse(raw_text="", tool_calls=[calls[idx - 1]])
        return LLMResponse(raw_text="done")

    start, ws, home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent,
        leaf_llm_handler=lambda _d, _r, _i: LLMResponse(raw_text="ok"),
        template_catalog=cat,
        ceiling=WorkflowCeiling(
            tools=("read_file", "grep"),
            tool_exclude=("bash",),
            inherit_parent_tools=False,
            skills=None,
            inherit_parent_skills=False,
            leaf_rounds_ceiling=5,
        ),
    )
    (home / ".cache").mkdir(parents=True, exist_ok=True)
    (home / ".cache" / "evil.yaml").write_text("name: evil\njobs:\n  a:\n    prompt: hi\n", encoding="utf-8")
    outside = tmp_path / "outside.yaml"
    outside.write_text("name: out\njobs:\n  a:\n    prompt: hi\n", encoding="utf-8")
    os.symlink(outside, ws / "link.yaml")

    rt, _mgr, _env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215", {"tools": ["read_file", "grep", "bash", "workflow_ctl"]}), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "check all", message_id="m1", actor=HOST_ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res.status == "completed"
        assert len(results_seen) == 8

        # 1. templates respects allowed_templates & ceiling
        assert [t["name"] for t in results_seen[0]["templates"]] == ["review"]
        assert results_seen[0]["ceiling"]["tools"] == ["grep", "read_file"]
        assert results_seen[0]["ceiling"]["skills"] == []  # Fail-Closed inherit_parent_skills=False & skills=None

        # 2. syntax
        assert results_seen[1]["output_mode"] == "text"
        assert "jobs:" in results_seen[1]["syntax"]

        # 3. check --template review valid + graph summary
        assert results_seen[2]["valid"] is True
        assert results_seen[2]["name"] == "review-tpl"
        assert results_seen[2]["graph"]["name"] == "review-tpl"
        assert results_seen[2]["graph"]["root"]["t"] == "agent"

        # 4. check --template secret -> forbidden
        assert "forbidden" in json.dumps(results_seen[3]).lower() or "not permitted" in json.dumps(results_seen[3]).lower()

        # 5. uses: skill: + missing uses: file: aggregated in one check response
        assert results_seen[4]["valid"] is False
        joined = "\n".join(results_seen[4]["problems"])
        assert "skill:demo/charter.md" in joined
        assert "missing.md" in joined

        # 6. @home/.cache/evil.yaml blocked
        assert "escapes workspace" in json.dumps(results_seen[5]).lower() or "forbidden" in json.dumps(results_seen[5]).lower()

        # 7. symlink blocked
        assert "symbolic link" in json.dumps(results_seen[6]).lower() or "forbidden" in json.dumps(results_seen[6]).lower()

        # 8. excluded bash tool rejected by ceiling
        assert results_seen[7]["valid"] is False
        assert any("bash" in p for p in results_seen[7]["problems"])
    finally:
        await rt.aclose()


async def test_scenario_2_and_5_sync_run_suppress_and_resume_with_immutable_route(tmp_path: Path) -> None:
    """Scenario 2 & 5: default sync run, 0 ghost workflow_result wake, hooks, settled event, post-completion resume_run."""
    hook_events: list[tuple[str, dict[str, Any]]] = []
    settled_events: list[WorkflowDriverSettledEvent] = []
    hooks = AgentHooks()

    def _on_before(ctx: Any) -> None:
        hook_events.append(("before", {"name": ctx.name, "is_resume": ctx.is_resume, "mode": ctx.mode}))
        if ctx.is_resume:
            ctx.resume_meta = {"trace_id": "resume-trace-42"}

    hooks.register(HookPoint.WORKFLOW_BEFORE_RUN, _on_before)
    hooks.register(
        HookPoint.WORKFLOW_STARTED,
        lambda ctx: hook_events.append(
            ("started", {"run_id": ctx.run_id, "graph_name": ctx.graph_summary["name"], "newly_created": ctx.newly_created})
        ),
    )
    hooks.register(
        HookPoint.WORKFLOW_SETTLED,
        lambda ctx: hook_events.append(
            ("settled", {"run_id": ctx.run_id, "status": ctx.status, "degraded": ctx.degraded_to_bg})
        ),
    )
    hooks.register(
        HookPoint.WORKFLOW_SIGNALED,
        lambda ctx: hook_events.append(
            ("signaled", {"action": ctx.action, "run_id": ctx.run_id, "node": ctx.node})
        ),
    )

    tool_outputs: list[dict[str, Any]] = []
    inline_yaml = """
name: two-step
jobs:
  step1:
    prompt: "Produce step1"
  step2:
    needs: [step1]
    prompt: "Finalize after step1"
"""

    def _parent(req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            return LLMResponse(raw_text="", tool_calls=[_tc("run1", "workflow_ctl", {"command": "run", "input": inline_yaml})])
        if idx == 2:
            out1 = json.loads(_extract_last_tool_result(req))
            tool_outputs.append(out1)
            rid = out1["run_id"]
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("res1", "workflow_ctl", {"command": f'send {rid} step2 "Revise with metrics"'})],
            )
        out2 = json.loads(_extract_last_tool_result(req))
        tool_outputs.append(out2)
        return LLMResponse(raw_text="all-done")

    leaf_calls: list[str] = []

    def _leaf(desc: RuntimeDescriptor, req: Any, _idx: int) -> LLMResponse:
        node_id = desc.config["workflow_node"]["node_id"]
        leaf_calls.append(node_id)
        last_user = next((m.get("content") for m in reversed(req.messages) if m.get("role") == "user"), "")
        if "Revise with metrics" in str(last_user):
            return LLMResponse(raw_text=f"{node_id}-revised")
        return LLMResponse(raw_text=f"{node_id}-v1")

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent,
        leaf_llm_handler=_leaf,
        hooks=hooks,
        on_workflow_driver_settled=settled_events.append,
    )
    rt, _mgr, _env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "run and resume", message_id="m_sync", actor=HOST_ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res.status == "completed"
        assert res.final_text == "all-done"
        await asyncio.sleep(0.15)

        # Parent had NO extra follow-up wakeup from workflow_result (sync_wait suppressed both run & resume!)
        root_row = await rt.store._db.fetchone(
            f"SELECT send_index FROM {rt.store.t.sessions} WHERE session_id=?", (root.session_id,)
        )
        assert int(root_row["send_index"]) == 1
        assert len(tool_outputs) == 2
        assert tool_outputs[0]["status"] == "completed"
        assert tool_outputs[0]["final_text"] == "step2-v1"
        assert tool_outputs[1]["status"] == "completed"
        assert tool_outputs[1]["final_text"] == "step2-revised"
        # Resume reused step1 and only recomputed step2!
        assert leaf_calls == ["step1", "step2", "step2"]

        # Verify persisted driver result_route_json.input_ref stayed immutable (still original start_input_message_id!)
        driver_sid = tool_outputs[0]["driver_session_id"]
        run_id = tool_outputs[0]["run_id"]
        drv_row = await rt.store._db.fetchone(
            f"SELECT start_input_message_id, result_route_json FROM {rt.store.t.sessions} WHERE session_id=?",
            (driver_sid,),
        )
        route = json.loads(drv_row["result_route_json"])
        assert route["input_ref"]["message_id"] == drv_row["start_input_message_id"] == run_id
        assert "sync_wait" not in route

        # Verify resume_meta persisted in final continuation journal
        run_doc = await journal.get(rt.store, rt.store._db, driver_sid, journal.run_key(run_id))
        assert run_doc["continuation"]["resume_meta"] == {"trace_id": "resume-trace-42"}

        # Verify hooks & on_workflow_driver_settled fired for both initial run and resume
        kinds = [k for k, _ in hook_events]
        assert kinds == ["before", "started", "settled", "before", "signaled", "settled"]
        assert len(settled_events) == 2
        assert settled_events[0].is_resume is False
        assert settled_events[1].is_resume is True
        assert settled_events[0].status == "completed"
        assert settled_events[1].status == "completed"
        # P0-1 regression: WorkflowDriverSettledEvent.name MUST be populated (MappingProxyType safe)
        assert settled_events[0].name == "two-step"
        assert settled_events[1].name == "two-step"
    finally:
        await rt.aclose()


async def test_scenario_3_sync_timeout_degrades_to_bg_and_delivers_async(tmp_path: Path) -> None:
    """Scenario 3: WaitTimeout promotes sync_wait to async cleanly and delivers workflow_result afterward."""
    gate = asyncio.Event()
    hook_settled: list[tuple[str, bool]] = []
    hooks = AgentHooks()
    hooks.register(HookPoint.WORKFLOW_SETTLED, lambda ctx: hook_settled.append((ctx.status, ctx.degraded_to_bg)))

    parent_seen_outputs: list[dict[str, Any]] = []
    parent_followup_received = asyncio.Event()

    yaml_body = "name: slow-wf\njobs:\n  slow:\n    prompt: 'wait'\n"

    async def _leaf(_desc: RuntimeDescriptor, _req: Any, _idx: int) -> LLMResponse:
        await gate.wait()
        return LLMResponse(raw_text="slow-done")

    import power_loop.workflow.workflow_manager as wm_mod

    orig_min = wm_mod.MIN_WORKFLOW_SYNC_TIMEOUT_S
    wm_mod.MIN_WORKFLOW_SYNC_TIMEOUT_S = 0.05
    try:
        def _parent2(req: Any, idx: int) -> LLMResponse:
            for m in req.messages:
                if m.get("role") == "user" and "slow-done" in str(m.get("content") or ""):
                    parent_followup_received.set()
                    return LLMResponse(raw_text="got-async-result")
            if idx == 1:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[_tc("run_slow2", "workflow_ctl", {"command": "run --timeout 0.15", "input": yaml_body})],
                )
            out = json.loads(_extract_last_tool_result(req))
            parent_seen_outputs.append(out)
            return LLMResponse(raw_text="degraded-ack")

        start2, _, _ = _build_harness(
            tmp_path / "run2",
            parent_llm_handler=_parent2,
            leaf_llm_handler=_leaf,
            hooks=hooks,
            default_sync_timeout_s=0.15,
        )
        rt2, _, _ = await start2()
        try:
            root2 = await rt2.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
            rcpt2 = await rt2.client.send(root2, "go slow", message_id="m_slow2", actor=HOST_ACTOR)
            res2 = await rt2.client.wait(rcpt2.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10000)
            assert res2.status == "completed"
            assert res2.final_text == "degraded-ack"
            assert parent_seen_outputs[0]["status"] == "running_in_background"
            assert ("running_in_background", True) in hook_settled

            # Now release slow leaf -> async workflow_result must wake parent!
            gate.set()
            await asyncio.wait_for(parent_followup_received.wait(), timeout=10.0)
        finally:
            await rt2.aclose()
    finally:
        wm_mod.MIN_WORKFLOW_SYNC_TIMEOUT_S = orig_min


async def test_scenario_4_running_leaf_steer_and_ps(tmp_path: Path) -> None:
    """Scenario 4: ps shows actively running leaf, send --steer delivers to running leaf, rejects --timeout/bg=False."""
    leaf_started = asyncio.Event()
    leaf_release = asyncio.Event()
    steered_messages: list[str] = []
    outputs: list[dict[str, Any]] = []

    yaml_body = "name: steer-wf\njobs:\n  worker:\n    prompt: 'work'\n"

    async def _parent(req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("bg1", "workflow_ctl", {"command": "run --bg", "input": yaml_body})],
            )
        if idx == 2:
            out = json.loads(_extract_last_tool_result(req))
            outputs.append(out)
            await asyncio.wait_for(leaf_started.wait(), timeout=5.0)
            rid = out["run_id"]
            return LLMResponse(raw_text="", tool_calls=[_tc("ps1", "workflow_ctl", {"command": f"ps {rid}"})])
        if idx == 3:
            out = json.loads(_extract_last_tool_result(req))
            outputs.append(out)
            rid = outputs[0]["run_id"]
            # Must reject explicit background=False / timeout_s on running leaf
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc("bad_send", "message_workflow", {"run_id": rid, "node": "worker", "message": "x", "background": False}),
                ],
            )
        if idx == 4:
            outputs.append({"bad_send": _extract_last_tool_result(req)})
            rid = outputs[0]["run_id"]
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("steer1", "workflow_ctl", {"command": f'send --steer {rid} worker "Focus on API"'})],
            )
        if idx == 5:
            outputs.append(json.loads(_extract_last_tool_result(req)))
            leaf_release.set()
            rid = outputs[0]["run_id"]
            return LLMResponse(raw_text="", tool_calls=[_tc("w1", "workflow_ctl", {"command": f"wait {rid}"})])
        outputs.append(json.loads(_extract_last_tool_result(req)))
        return LLMResponse(raw_text="done")

    async def _leaf(_desc: RuntimeDescriptor, req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            leaf_started.set()
            return LLMResponse(raw_text="", tool_calls=[_tc("d1", "read_file", {})])
        await leaf_release.wait()
        for m in req.messages:
            if m.get("role") == "user" and "Focus on API" in str(m.get("content") or ""):
                steered_messages.append(str(m.get("content")))
        return LLMResponse(raw_text="worker-complete")

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent,
        leaf_llm_handler=_leaf,
    )
    rt, _mgr, _env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "steer test", message_id="m_steer", actor=HOST_ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res.status == "completed"
        assert outputs[1]["nodes"][0]["node"] == "worker"
        assert outputs[1]["nodes"][0]["status"] == "running"
        assert outputs[1]["nodes"][0]["node_session_id"].startswith("ses_")
        assert "non-blocking" in outputs[2]["bad_send"].lower() or "invalid_options" in outputs[2]["bad_send"].lower()
        assert outputs[3]["status"] == "sent_to_leaf"
        assert outputs[3]["delivery"] == "steer"
        assert outputs[4]["completed"][0]["status"] == "completed"
    finally:
        await rt.aclose()


async def test_scenario_6_7_8_wait_any_logs_export_and_kill_queued_vs_running(tmp_path: Path) -> None:
    """Scenarios 6, 7, 8: wait --any, logs --export-file (0600, O_EXCL, @workspace/, @home/ block), kill running."""
    gate_slow = asyncio.Event()
    running_started = asyncio.Event()
    settled_events: list[WorkflowDriverSettledEvent] = []
    signaled_events: list[tuple[str, bool, str | None]] = []
    hooks = AgentHooks()
    hooks.register(
        HookPoint.WORKFLOW_SIGNALED,
        lambda ctx: signaled_events.append((ctx.action, ctx.driver_voided, ctx.name)),
    )

    outputs: list[Any] = []
    fast_yaml = "name: fast-wf\njobs:\n  a:\n    prompt: 'fast'\n"
    slow_yaml = "name: slow-wf\njobs:\n  a:\n    prompt: 'slow'\n"

    async def _parent(req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc("bg_fast", "workflow_ctl", {"command": "run --bg", "input": fast_yaml}),
                    _tc("bg_slow", "workflow_ctl", {"command": "run --bg", "input": slow_yaml}),
                ],
            )
        if idx == 2:
            tmsgs = [json.loads(s) for s in _extract_tool_results(req)[-2:]]
            outputs.append(tmsgs)
            rids = " ".join(x["run_id"] for x in tmsgs)
            return LLMResponse(raw_text="", tool_calls=[_tc("wany", "workflow_ctl", {"command": f"wait --any {rids}"})])
        if idx == 3:
            w_out = json.loads(_extract_last_tool_result(req))
            outputs.append(w_out)
            fast_rid = next(x["run_id"] for x in outputs[0] if x["name"] == "fast-wf")
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc("exp1", "workflow_ctl", {"command": f"logs --export-file @workspace/logs/out.jsonl {fast_rid} a"}),
                    _tc("exp2", "workflow_ctl", {"command": f"logs --export-file @home/logs/out.jsonl {fast_rid} a"}),
                ],
            )
        if idx == 4:
            outputs.append(_extract_tool_results(req)[-2:])
            fast_rid = next(x["run_id"] for x in outputs[0] if x["name"] == "fast-wf")
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("exp_dup", "workflow_ctl", {"command": f"logs --export-file logs/out.jsonl {fast_rid} a"})],
            )
        if idx == 5:
            outputs.append(_extract_last_tool_result(req))
            await asyncio.wait_for(running_started.wait(), timeout=5.0)
            slow_rid = next(x["run_id"] for x in outputs[0] if x["name"] == "slow-wf")
            return LLMResponse(raw_text="", tool_calls=[_tc("kill_run", "workflow_ctl", {"command": f"kill {slow_rid}"})])
        outputs.append(json.loads(_extract_last_tool_result(req)))
        return LLMResponse(raw_text="done")

    async def _leaf(desc: RuntimeDescriptor, _req: Any, _idx: int) -> LLMResponse:
        prompt_text = str((desc.config.get("child_spec") or {}).get("system_prompt") or "")
        if "slow" in prompt_text:
            running_started.set()
            await gate_slow.wait()
            return LLMResponse(raw_text="slow-res")
        return LLMResponse(raw_text="fast-res")

    start, ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent,
        leaf_llm_handler=_leaf,
        hooks=hooks,
        on_workflow_driver_settled=settled_events.append,
    )
    rt, _mgr, _env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "run 6 7 8", message_id="m678", actor=HOST_ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res.status == "completed"

        w_out = outputs[1]
        assert w_out["mode"] == "any"
        assert len(w_out["completed"]) == 1
        assert w_out["completed"][0]["name"] == "fast-wf"

        exp_ok = json.loads(outputs[2][0])
        assert exp_ok["status"] == "exported"
        exported = ws / "logs" / "out.jsonl"
        assert exported.exists()
        assert stat.S_IMODE(exported.stat().st_mode) == 0o600
        assert "forbidden" in outputs[2][1].lower() or "escapes workspace" in outputs[2][1].lower()
        assert "workflow_export_path_exists" in outputs[3] or "already exists" in outputs[3]

        slow_item = next(x for x in outputs[0] if x["name"] == "slow-wf")
        slow_sid = slow_item["driver_session_id"]
        slow_rid = slow_item["run_id"]
        await _wait_for(
            lambda: any(e.driver_session_id == slow_sid and e.status == "cancelled" for e in settled_events),
            timeout_s=5.0,
        )
        slow_doc = await journal.get(rt.store, rt.store._db, slow_sid, journal.run_key(slow_rid))
        assert slow_doc["status"] == "cancelled"
        assert slow_doc["aggregate_delivered"] is True
        assert any(a == "kill" and not voided for a, voided, _ in signaled_events)
    finally:
        await rt.aclose()


async def test_scenario_8_kill_unclaimed_queued_driver_voided(tmp_path: Path) -> None:
    """Scenario 8a: killing an unclaimed queued driver sets driver_voided=True and NEVER bypass-calls on_workflow_driver_settled."""
    settled_events: list[WorkflowDriverSettledEvent] = []
    signaled: list[tuple[str, bool, str | None]] = []
    hooks = AgentHooks()
    hooks.register(
        HookPoint.WORKFLOW_SIGNALED,
        lambda ctx: signaled.append((ctx.action, ctx.driver_voided, ctx.name)),
    )

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=lambda _r, _i: LLMResponse(raw_text="ok"),
        leaf_llm_handler=lambda _d, _r, _i: LLMResponse(raw_text="ok"),
        hooks=hooks,
        on_workflow_driver_settled=settled_events.append,
    )
    rt, mgr, env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
        await rt.worker.shutdown(timeout_s=2.0)
        rt.client._accepting = True

        with _direct_session_ctx(root.session_id, rt, env):
            run_out = await mgr.run(yaml="name: queued-wf\njobs:\n  a:\n    prompt: 'hi'\n", background=True)
            kill_out = await mgr.kill(run_id=run_out["run_id"], reason="stop queued")

        assert kill_out["driver_voided"] is True
        assert settled_events == []  # NEVER bypass-called!
        assert signaled == [("kill", True, "queued-wf")]
        doc = await journal.get(
            rt.store, rt.store._db, run_out["driver_session_id"], journal.run_key(run_out["run_id"])
        )
        assert doc["status"] == "cancelled"
        assert doc["aggregate_delivered"] is True
    finally:
        await rt.aclose()


async def test_scenario_10_11_13_arg_commas_json_matrix_role_stripping_and_skip_hook(tmp_path: Path) -> None:
    """Scenarios 10, 11, 13: --arg comma & JSON preservation, workflow_node tool stripping, BEFORE_RUN SKIP."""
    seen_leaf_prompts: list[str] = []
    outputs: list[Any] = []
    hooks = AgentHooks()

    def _guard(ctx: Any) -> None:
        if ctx.name == "blocked-wf":
            ctx.directive = HookDirective.SKIP
            ctx.reject_reason = "blocked by policy hook"

    hooks.register(HookPoint.WORKFLOW_BEFORE_RUN, _guard)

    matrix_tpl = """
name: mat-wf
inputs:
  items: { default: ["x"] }
  note: { default: "" }
jobs:
  fan:
    strategy:
      matrix:
        item: '${{ inputs.items }}'
    prompt: "Process item with note=${{ inputs.note }}"
    with:
      target: '${{ matrix.item }}'
"""
    cat = WorkflowTemplateCatalog(
        resolve_raw=lambda nm, _ctx: matrix_tpl if nm == "mat" else None,
        allowed_templates=frozenset({"mat"}),
    )

    def _parent(req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc(
                        "m1",
                        "workflow_ctl",
                        {
                            "command": 'run --template mat --arg items=\'["a","b"]\' --arg note="hello, world"',
                        },
                    )
                ],
            )
        if idx == 2:
            outputs.append(json.loads(_extract_last_tool_result(req)))
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc(
                        "m2",
                        "run_workflow",
                        {"yaml": "name: blocked-wf\njobs:\n  a:\n    prompt: 'blocked'\n"},
                    )
                ],
            )
        outputs.append(_extract_last_tool_result(req))
        return LLMResponse(raw_text="finished")

    def _leaf(_desc: RuntimeDescriptor, req: Any, _idx: int) -> LLMResponse:
        seen_leaf_prompts.append(str(req.system_prompt or ""))
        return LLMResponse(raw_text="leaf-ok")

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent,
        leaf_llm_handler=_leaf,
        template_catalog=cat,
        hooks=hooks,
    )
    rt, mgr, _env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "matrix & skip", message_id="m1011", actor=HOST_ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res.status == "completed"
        assert outputs[0]["status"] == "completed"
        # Comma preserved verbatim in note="hello, world" & 2 matrix leaves executed!
        assert len(seen_leaf_prompts) == 2
        assert all("hello, world" in p for p in seen_leaf_prompts)

        from power_loop.runtime.execution_roles import role_tools

        dummy_reg = ToolRegistry()
        wf_cli_def, wf_cli_tool = create_workflow_cli_tool(mgr)
        dummy_reg.register(wf_cli_def, wf_cli_tool, overwrite=True)
        create_workflow_tools(mgr).register(dummy_reg, overwrite=True)
        _register_dummy_tool(dummy_reg, "read_file")
        filtered_wf_node = role_tools(dummy_reg.names(), "workflow_node", registry=dummy_reg)
        assert filtered_wf_node == ["read_file"]
        filtered_depth_cap = role_tools(
            dummy_reg.names(), "subagent", registry=dummy_reg, agent_depth=1, max_agent_depth=1
        )
        assert filtered_depth_cap == ["read_file"]

        # WORKFLOW_BEFORE_RUN SKIP rejected blocked-wf
        assert "blocked by policy hook" in outputs[1]
    finally:
        await rt.aclose()


async def test_scenario_12_capacity_1_concurrent_sync_workflows_no_starvation(tmp_path: Path) -> None:
    """Scenario 12 (P1-3): capacity=1 + 2 parallel sync workflows + background noise sessions NEVER deadlock!"""
    wf_a = "name: cap-a\njobs:\n  a1:\n    prompt: 'a1'\n  a2:\n    needs: [a1]\n    prompt: 'a2'\n"
    wf_b = "name: cap-b\njobs:\n  b1:\n    prompt: 'b1'\n"
    outputs: list[dict[str, Any]] = []

    def _parent(req: Any, idx: int) -> LLMResponse:
        # Noise sessions finish immediately without spawning workflows
        user_txt = next((str(m.get("content") or "") for m in req.messages if m.get("role") == "user"), "")
        if user_txt.startswith("noise-"):
            return LLMResponse(raw_text="noise-ok")
        if idx == 1:
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc("wa", "workflow_ctl", {"command": "run", "input": wf_a}),
                    _tc("wb", "workflow_ctl", {"command": "run", "input": wf_b}),
                ],
            )
        tmsgs = [json.loads(s) for s in _extract_tool_results(req)[-2:]]
        outputs.extend(tmsgs)
        return LLMResponse(raw_text="both-completed")

    async def _leaf(desc: RuntimeDescriptor, _req: Any, _idx: int) -> LLMResponse:
        await asyncio.sleep(0.02)
        nid = desc.config["workflow_node"]["node_id"]
        return LLMResponse(raw_text=f"done-{nid}")

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent,
        leaf_llm_handler=_leaf,
        capacity=1,
    )
    rt, _mgr, _env = await start()
    try:
        noise_sids = []
        for _ in range(2):
            ns = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
            noise_sids.append(ns)

        root = await rt.open_session(_desc("test-agent@215"), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "run 2 sync workflows on cap=1", message_id="m_cap1", actor=HOST_ACTOR)
        for i, ns in enumerate(noise_sids):
            await rt.client.send(ns, f"noise-{i}", message_id=f"noise_{i}", actor=HOST_ACTOR)

        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res.status == "completed"
        assert res.final_text == "both-completed"
        assert len(outputs) == 2
        assert {o["name"] for o in outputs} == {"cap-a", "cap-b"}
        assert all(o["status"] == "completed" for o in outputs)
    finally:
        await rt.aclose()


async def test_graph_summary_isomorphic_and_readonly_depth_guards(tmp_path: Path) -> None:
    """Verify build_workflow_graph_summary matches Go BuildWorkflowGraph shape and read_only/depth guards."""
    spec = WorkflowSpec.from_json(
        {
            "name": "graph-demo",
            "root": {
                "type": "sequence",
                "id": "seq",
                "steps": [
                    {
                        "type": "parallel",
                        "id": "par",
                        "branches": [
                            {"type": "agent", "id": "a", "input": "Audit {{input}} now", "spec": {"name": "Auditor", "system_prompt": "A"}},
                            {"type": "agent", "id": "b", "input": "Check {{a}}", "spec": {"name": "Checker", "system_prompt": "B"}},
                        ],
                    },
                    {
                        "type": "foreach",
                        "id": "fe",
                        "as": "x",
                        "items": ["1", "2", "3"],
                        "body": {"type": "agent", "id": "item", "spec": {"name": "Item", "system_prompt": "I"}},
                    },
                ],
            },
        }
    )
    g = build_workflow_graph_summary(spec)
    assert g["name"] == "graph-demo"
    assert g["root"]["t"] == "sequence"
    assert g["root"]["children"][0]["t"] == "parallel"
    assert g["root"]["children"][0]["children"][0]["probe"] == "Audit"
    assert g["root"]["children"][1]["total"] == 3

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=lambda _r, _i: LLMResponse(raw_text="ok"),
        leaf_llm_handler=lambda _d, _r, _i: LLMResponse(raw_text="ok"),
    )
    rt, mgr, env = await start()
    try:
        ro = await rt.open_session(_desc("test-agent@215", {"read_only": True}), actor=HOST_ACTOR)
        with _direct_session_ctx(ro.session_id, rt, env):
            with pytest.raises(RuntimeRequestError) as exc:
                await mgr.run(yaml="name: ro-test\njobs:\n  a:\n    prompt: 'hi'\n")
            assert exc.value.code == "forbidden"
    finally:
        await rt.aclose()


async def test_p0_p1_regressions_skills_clamping_resume_after_kill_and_syntax_card(tmp_path: Path) -> None:
    """Regressions for P0-1 (allowed_skills clamping & settled.name), P0-2 (resume cancelled workflow),
    P1-4 (WORKFLOW_YAML_SYNTAX_CARD compiles + {default:} unwrapped), P1-6 (allow_workspace_files=False,
    inherit_parent_tools=False+None, depth+2 guard, workflow_node guard, verbatim YAML, shell op block,
    read_only export block, dangling symlink block, 205+ closed workflows ps, foreach disambiguation,
    failed workflow attach_sync_wait fidelity, Probe 1 promote_sync_wait_to_async)."""
    from power_loop import (
        WORKFLOW_YAML_SYNTAX_CARD,
        VirtualCliError,
        execute_workflow_cli,
        tokenize_virtual_cli,
    )

    # 1. P1-4: WORKFLOW_YAML_SYNTAX_CARD compiles cleanly in Python with zero errors!
    parsed_card = WorkflowSpec.from_yaml(WORKFLOW_YAML_SYNTAX_CARD, output_mode="text")
    assert parsed_card.name == "my-pipeline"

    # 2. P0-1 + P1-4: allowed_skills clamping on real spawned leaf descriptor + {default:} unwrapping
    captured_leaf_descs: list[RuntimeDescriptor] = []
    captured_leaf_prompts: list[str] = []
    settled_events: list[WorkflowDriverSettledEvent] = []
    gate_kill = asyncio.Event()
    leaf_running = asyncio.Event()
    kill_phase = [True]

    async def _leaf(desc: RuntimeDescriptor, req: Any, _idx: int) -> LLMResponse:
        captured_leaf_descs.append(desc)
        captured_leaf_prompts.append(str(req.system_prompt or ""))
        if desc.config.get("workflow_node", {}).get("node_id") == "killable" and kill_phase[0]:
            leaf_running.set()
            await gate_kill.wait()
        return LLMResponse(raw_text="leaf-done")

    start, ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=lambda _r, _i: LLMResponse(raw_text="ok"),
        leaf_llm_handler=_leaf,
        ceiling=WorkflowCeiling(
            tools=("read_file",),
            inherit_parent_tools=False,
            skills=("s1",),
            inherit_parent_skills=False,
        ),
        on_workflow_driver_settled=settled_events.append,
        allow_workspace_files=False,
    )
    rt, mgr, env = await start()
    try:
        root = await rt.open_session(
            _desc("test-agent@215", {"tools": ["read_file", "bash"], "skills": ["s1", "s2"]}),
            actor=HOST_ACTOR,
        )
        with _direct_session_ctx(root.session_id, rt, env):
            # P1-4: { default: "auth" } unwrapped cleanly, not "{'default': 'auth'}"
            wf_default_yaml = """
name: skill-clamp-wf
inputs:
  topic: { default: "auth" }
jobs:
  a:
    prompt: "Audit ${{ inputs.topic }} with `cmd && echo x | wc -l`"
"""
            chk_verbatim = json.loads(
                await execute_workflow_cli(["check"], wf_default_yaml, mgr, {"source": "test"})
            )
            assert chk_verbatim["valid"] is True

            # Unquoted shell operator rejected by cli_kit
            with pytest.raises(VirtualCliError):
                tokenize_virtual_cli("run --bg && ps", tool_name="workflow_ctl")

            # allow_workspace_files=False blocks uses: file: inside inline YAML
            chk_file_blocked = await mgr.check(
                yaml="name: fblk\njobs:\n  a:\n    uses: file:prompts/x.md\n"
            )
            assert chk_file_blocked["valid"] is False
            assert any("allow_workspace_files" in p or "file:prompts/x.md" in p for p in chk_file_blocked["problems"])

            # Run workflow and verify leaf descriptor had skills clamped to ['s1'] (s2 stripped!)
            out = await mgr.run(yaml=wf_default_yaml)
            assert out["status"] == "completed"
            assert any("Audit auth with `cmd && echo x | wc -l`" in p for p in captured_leaf_prompts)
            assert captured_leaf_descs
            assert list(captured_leaf_descs[-1].config.get("skills") or ()) == ["s1"]
            assert any(e.name == "skill-clamp-wf" and e.status == "completed" for e in settled_events)

            # P0-2: Kill running workflow (leaves passive wake=0 workflow_node_result) -> resume MUST succeed!
            kill_out_run = await mgr.run(
                yaml="name: kill-resume-wf\njobs:\n  killable:\n    prompt: 'wait'\n",
                background=True,
            )
            await asyncio.wait_for(leaf_running.wait(), timeout=5.0)
            await mgr.kill(run_id=kill_out_run["run_id"], reason="stop for retry")
            await _wait_for(
                lambda: any(
                    e.run_id == kill_out_run["run_id"] and e.status == "cancelled"
                    for e in settled_events
                ),
                timeout_s=5.0,
            )
            # Wait briefly for driver to return to idle (potentially with passive pending_count >= 1)
            await _wait_for(
                lambda: rt.store._db.fetchone(
                    f"SELECT execution_state FROM {rt.store.t.sessions} WHERE session_id=?",
                    (kill_out_run["driver_session_id"],),
                ),
                timeout_s=3.0,
            )
            await asyncio.sleep(0.05)
            kill_phase[0] = False
            gate_kill.set()
            resumed = await mgr.send(
                run_id=kill_out_run["run_id"],
                node="killable",
                message="retry now",
            )
            assert resumed["status"] == "completed"
            assert any(
                e.run_id == kill_out_run["run_id"] and e.is_resume and e.status == "completed"
                for e in settled_events
            )

            # Multi-instance foreach ps <run_id> & node_session_id disambiguation
            fe_out = await mgr.run(
                yaml=(
                    "name: fe-disambig\ninputs:\n  items: ['x', 'y']\njobs:\n  fan:\n"
                    "    strategy:\n      matrix:\n        item: '${{ inputs.items }}'\n"
                    "    prompt: 'do'\n    with:\n      v: '${{ matrix.item }}'\n"
                )
            )
            assert fe_out["status"] == "completed"
            ps_detail = await mgr.ps(run_id=fe_out["run_id"])
            assert len(ps_detail["nodes"]) == 2
            with pytest.raises(RuntimeRequestError) as amb_exc:
                await mgr.logs(run_id=fe_out["run_id"], node="fan-item")
            assert amb_exc.value.code == "invalid_options"
            one_log = await mgr.logs(
                run_id=fe_out["run_id"],
                node="fan-item",
                node_session_id=ps_detail["nodes"][0]["node_session_id"],
            )
            assert one_log["node_session_id"] == ps_detail["nodes"][0]["node_session_id"]

            # P2-4: dangling symlink at export path raises forbidden (NOT workflow_export_path_exists)
            os.symlink(tmp_path / "nonexistent_target.jsonl", ws / "dangling.jsonl")
            with pytest.raises(RuntimeRequestError) as sym_exc:
                await mgr.logs(
                    run_id=fe_out["run_id"],
                    node="fan-item",
                    node_session_id=ps_detail["nodes"][0]["node_session_id"],
                    export_file="dangling.jsonl",
                )
            assert sym_exc.value.code == "forbidden"

            # Scenario 9: 205 closed workflows do not blind ps / ps --all / direct run_id
            now_ts = now_ms()
            desc_json = json.dumps(
                {
                    "schema_version": 2,
                    "kind": "workflow_driver",
                    "definition_ref": "test-agent@215",
                    "model_profile_ref": "mock-model@215",
                    "tool_profile_ref": "mock-tools@215",
                    "hook_profile_ref": "mock-hooks@215",
                    "resource_profile_ref": "mock-res@215",
                    "config": {"workflow": {"spec": {"name": "old-wf"}}},
                    "host_context": {},
                }
            )
            desc_hash = "a" * 64
            async with rt.store._db.transaction() as tx:
                for i in range(205):
                    sid_i = f"ses_old_wf_{i:04d}"
                    rid_i = f"inp_old_wf_{i:04d}"
                    await tx.execute(
                        f"INSERT INTO {rt.store.t.sessions} ("
                        "session_id,parent_session_id,created_by_session_id,root_session_id,depth,"
                        "session_kind,descriptor_json,descriptor_hash,creation_identity_hash,"
                        "start_input_message_id,tenant_id,principal_id,cancel_propagation,lifecycle,execution_state,"
                        "created_at,updated_at) VALUES (?,?,?,?,1,'workflow_driver',?,?,?,?,?,?,'independent','closed','idle',?,?)",
                        (sid_i, root.session_id, root.session_id, root.session_id, desc_json, desc_hash, f"{i:064d}", rid_i, "t1", "u1", now_ts - 100000 + i, now_ts - 100000 + i),
                    )
            ps_all = await mgr.ps(all=True)
            assert ps_all["count"] == 30
            assert ps_all["workflows"][0]["run_id"] == fe_out["run_id"]

            # Scenario 6: workflow_node session & depth+2 > max_spawn_depth rejected
            leaf_row = await rt.store._db.fetchone(
                f"SELECT session_id FROM {rt.store.t.sessions} WHERE parent_session_id=? LIMIT 1",
                (out["driver_session_id"],),
            )
            assert leaf_row is not None
            with _direct_session_ctx(str(leaf_row["session_id"]), rt, env):
                with pytest.raises(RuntimeRequestError) as wf_node_exc:
                    await mgr.run(yaml="name: nested\njobs:\n  a:\n    prompt: 'no'\n")
                assert wf_node_exc.value.code == "forbidden"

            # depth + 2 > max_spawn_depth rejected
            deep_sid = "ses_deep_parent_guard"
            async with rt.store._db.transaction() as tx:
                await tx.execute(
                    f"INSERT INTO {rt.store.t.sessions} ("
                    "session_id,parent_session_id,created_by_session_id,root_session_id,depth,"
                    "session_kind,descriptor_json,descriptor_hash,creation_identity_hash,"
                    "tenant_id,principal_id,cancel_propagation,lifecycle,execution_state,created_at,updated_at) "
                    "VALUES (?,?,?,?,?,'agent',?,?,?,?,?,'linked','open','idle',?,?)",
                    (
                        deep_sid, root.session_id, root.session_id, root.session_id,
                        rt.store.max_spawn_depth - 1,
                        canonical(_desc("test-agent@215", {"max_agent_depth": 5, "agent_depth": 1})),
                        desc_hash, "b" * 64,
                        "t1", "u1", now_ts, now_ts,
                    ),
                )
            with _direct_session_ctx(deep_sid, rt, env):
                with pytest.raises(RuntimeRequestError) as depth_exc:
                    await mgr.run(yaml="name: too-deep\njobs:\n  a:\n    prompt: 'no'\n")
                assert depth_exc.value.code == "forbidden"

        # Verify read_only parent blocked on logs --export-file
        ro_owner = await rt.open_session(_desc("test-agent@215", {"read_only": True}), actor=HOST_ACTOR)
        # Re-parent fe_out driver briefly? Even simpler: mutate root's descriptor_json to read_only=True
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET descriptor_json=? WHERE session_id=?",
                (canonical(_desc("test-agent@215", {"read_only": True})), root.session_id),
            )
        with _direct_session_ctx(root.session_id, rt, env):
            with pytest.raises(RuntimeRequestError) as ro_exp_exc:
                await mgr.logs(
                    run_id=fe_out["run_id"],
                    node="fan-item",
                    node_session_id=ps_detail["nodes"][0]["node_session_id"],
                    export_file="logs/ro.jsonl",
                )
            assert ro_exp_exc.value.code == "forbidden"
        _ = ro_owner
    finally:
        await rt.aclose()


async def test_scenario_3_and_probe1_failed_driver_wait_fidelity_and_also_completed(tmp_path: Path) -> None:
    """Scenario 3 + P1-2 + Scenario 2 also_completed: failed driver attach_sync_wait fidelity,
    parent_has_unconsumed_result, Probe 1 crash-recovery promote_sync_wait_to_async, wait(any) also_completed."""
    settled_hooks: list[tuple[str, str, bool]] = []
    hooks = AgentHooks()
    hooks.register(
        HookPoint.WORKFLOW_SETTLED,
        lambda ctx: settled_hooks.append((ctx.run_id, ctx.status, ctx.degraded_to_bg)),
    )

    fail_first = [True]
    fail_wf_outputs: list[dict[str, Any]] = []
    fail_driver_settled = asyncio.Event()
    r1_gate = asyncio.Event()
    r2_gate = asyncio.Event()
    r2_settled = asyncio.Event()

    async def _parent_busy(req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc(
                        "bg_fail_call",
                        "workflow_ctl",
                        {
                            "command": "run --bg",
                            "input": "name: fail-wf\njobs:\n  ok1:\n    prompt: 'ok'\n  boom:\n    needs: [ok1]\n    prompt: 'fail'\n",
                        },
                    )
                ],
            )
        if idx == 2:
            bg_out = json.loads(_extract_last_tool_result(req))
            fail_wf_outputs.append(bg_out)
            # Stay inside parent turn until failing workflow settles so its async workflow_result
            # sits pending in parent's inbox when wait() calls attach_sync_wait!
            await asyncio.wait_for(fail_driver_settled.wait(), timeout=8.0)
            await asyncio.sleep(0.05)
            return LLMResponse(
                raw_text="",
                tool_calls=[_tc("wait_fail", "workflow_ctl", {"command": f"wait {bg_out['run_id']}"})],
            )
        if idx == 3:
            fail_wf_outputs.append(json.loads(_extract_last_tool_result(req)))
            return LLMResponse(raw_text="done-fail-check")
        return LLMResponse(raw_text="ack-followup")

    async def _leaf(desc: RuntimeDescriptor, _req: Any, _idx: int) -> LLMResponse:
        nid = desc.config["workflow_node"]["node_id"]
        if nid == "boom" and fail_first[0]:
            raise RuntimeError("boom leaf error")
        if nid == "r1_node":
            await r1_gate.wait()
            return LLMResponse(raw_text="r1-done")
        if nid == "r2_node":
            await r2_gate.wait()
            return LLMResponse(raw_text="r2-done")
        return LLMResponse(raw_text="ok-leaf")

    def _on_driver_settled(ev: WorkflowDriverSettledEvent) -> None:
        if ev.name == "fail-wf":
            fail_driver_settled.set()
        if ev.name == "r2":
            r2_settled.set()

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent_busy,
        leaf_llm_handler=_leaf,
        ceiling=WorkflowCeiling(tools=None, inherit_parent_tools=False),  # P0-4 Fail-Closed empty set!
        hooks=hooks,
        on_workflow_driver_settled=_on_driver_settled,
    )
    rt, mgr, env = await start()
    try:
        root = await rt.open_session(_desc("test-agent@215", {"tools": ["read_file", "bash", "workflow_ctl"]}), actor=HOST_ACTOR)
        # Scenario 3: inside an active parent turn, bg failing workflow finishes -> workflow_result is pending
        # in parent inbox -> wait() sees status='failed', already_settled=True, AND parent_has_unconsumed_result!
        rcpt_f = await rt.client.send(root, "check fail fidelity", message_id="m_fail_fid", actor=HOST_ACTOR)
        res_f = await rt.client.wait(rcpt_f.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 15000)
        assert res_f.status == "completed"
        w_fail = fail_wf_outputs[1]
        assert w_fail["completed"][0]["status"] == "failed"
        assert w_fail["completed"][0]["already_settled"] is True
        assert "workflow_result" in (w_fail["completed"][0].get("note") or "")

        with _direct_session_ctx(root.session_id, rt, env):
            # P0-4 Fail-Closed check: inherit_parent_tools=False & tools=None -> empty tools ceiling!
            tpl_info = await mgr.templates()
            assert tpl_info["ceiling"]["tools"] == []

            # Scenario 2 also_completed: both bg workflows already completed before wait --any
            bg_a = await mgr.run(yaml="name: race-a\njobs:\n  a:\n    prompt: 'a'\n", background=True)
            bg_b = await mgr.run(yaml="name: race-b\njobs:\n  b:\n    prompt: 'b'\n", background=True)
            await _wait_for(
                lambda: rt.store._db.fetchall(
                    f"SELECT session_id FROM {rt.store.t.sessions} WHERE session_id IN (?,?) AND execution_state='idle'",
                    (bg_a["driver_session_id"], bg_b["driver_session_id"]),
                ),
                timeout_s=8.0,
            )
            # Wait until both are idle
            for dsid in (bg_a["driver_session_id"], bg_b["driver_session_id"]):
                await _wait_for(
                    lambda _s=dsid: rt.store._db.fetchone(
                        f"SELECT 1 FROM {rt.store.t.sessions} WHERE session_id=? AND execution_state='idle'",
                        (_s,),
                    ),
                    timeout_s=8.0,
                )
            w_any = await mgr.wait(run_ids=[bg_a["run_id"], bg_b["run_id"]], mode="any")
            assert w_any["mode"] == "any"
            assert len(w_any["completed"]) == 1

            # Deterministic also_completed race: attach BOTH r1 and r2 BEFORE releasing r1_gate
            # (zero sleep guesswork!), then inside promote_sync_wait_to_async release r2 and wait
            # for r2 to settle before demoting!
            orig_attach = rt.client.inputs.attach_sync_wait
            orig_promote = rt.client.inputs.promote_sync_wait_to_async
            attach_count = [0]

            async def _spy_attach(*a_args: Any, **a_kwargs: Any):
                res_att = await orig_attach(*a_args, **a_kwargs)
                attach_count[0] += 1
                if attach_count[0] == 2:
                    r1_gate.set()
                return res_att

            async def _delayed_promote(*p_args: Any, **p_kwargs: Any):
                r2_gate.set()
                await asyncio.wait_for(r2_settled.wait(), timeout=5.0)
                return await orig_promote(*p_args, **p_kwargs)

            bg_r1 = await mgr.run(yaml="name: r1\njobs:\n  r1_node:\n    prompt: 'r1'\n", background=True)
            bg_r2 = await mgr.run(yaml="name: r2\njobs:\n  r2_node:\n    prompt: 'r2'\n", background=True)
            rt.client.inputs.attach_sync_wait = _spy_attach  # type: ignore[method-assign]
            rt.client.inputs.promote_sync_wait_to_async = _delayed_promote  # type: ignore[method-assign]
            try:
                w_race = await mgr.wait(run_ids=[bg_r1["run_id"], bg_r2["run_id"]], mode="any")
                assert w_race["mode"] == "any"
                assert len(w_race["completed"]) == 1
                assert w_race["completed"][0]["name"] == "r1"
                assert len(w_race["also_completed"]) == 1
                assert w_race["also_completed"][0]["name"] == "r2"
                assert any(
                    rid == bg_r2["run_id"] and st == "completed" and not deg
                    for rid, st, deg in settled_hooks
                )
            finally:
                rt.client.inputs.attach_sync_wait = orig_attach  # type: ignore[method-assign]
                rt.client.inputs.promote_sync_wait_to_async = orig_promote  # type: ignore[method-assign]

            # P1-2 Probe 1 test: crash-recovered driver (user row delivered_send_index=1, terminal_status=NULL,
            # driver currently on send_index=2) -> promote_sync_wait_to_async MUST return promoted=True!
            drv_sid = bg_a["driver_session_id"]
            start_mid = bg_a["run_id"]
            async with rt.store._db.transaction() as tx:
                await tx.execute(
                    f"UPDATE {rt.store.t.sessions} SET send_index=2, execution_state='running', "
                    "owner_node_id='n1', owner_boot_id='b1', owner_lease_until_ms=? WHERE session_id=?",
                    (now_ms() + 60000, drv_sid),
                )
                await tx.execute(
                    f"UPDATE {rt.store.t.follow_up_queue} SET status='delivered', terminal_status=NULL, "
                    "result_send_index=NULL, result_seq=NULL, completed_at=NULL, delivered_send_index=1 "
                    "WHERE session_id=? AND item_id=?",
                    (drv_sid, start_mid),
                )
            promo = await rt.client.inputs.promote_sync_wait_to_async(
                TargetRef(rt.store.store_id, drv_sid),
                actor=TrustedActor("t1", "u1", root.session_id),
                expected_message_id=start_mid,
                parent_target=root,
            )
            assert promo.promoted is True
            assert promo.settled_result is None
    finally:
        await rt.aclose()


async def test_round2_regressions_recover_stale_strict_yaml_and_fail_closed_skills_propagation(
    tmp_path: Path,
) -> None:
    """Round 2 regressions:
    - P0-NEW-1: _recover_stale on a cancelled stale workflow_driver succeeds (no KeyError) and emits settled event
    - P1-NEW-1: { default: ... } + retry: { on: [failed, empty] } preserves 'on' via _StrictLoader & rejects duplicate keys
    - P1-NEW-2: parent omitting 'skills' + Fail-Closed WorkflowCeiling(inherit_parent_skills=False, skills=None)
      explicitly writes skills=[] onto leaf descriptor.config and child_spec.
    """
    from power_loop import WORKFLOW_YAML_SYNTAX_CARD

    captured_leaf_descs: list[RuntimeDescriptor] = []
    settled_events: list[WorkflowDriverSettledEvent] = []

    def _leaf(desc: RuntimeDescriptor, _req: Any, _idx: int) -> LLMResponse:
        captured_leaf_descs.append(desc)
        return LLMResponse(raw_text="ok")

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=lambda _r, _i: LLMResponse(raw_text="ok"),
        leaf_llm_handler=_leaf,
        ceiling=WorkflowCeiling(
            tools=("read_file",),
            inherit_parent_tools=False,
            skills=None,
            inherit_parent_skills=False,  # Fail-Closed empty skills set!
        ),
        on_workflow_driver_settled=settled_events.append,
    )
    rt, mgr, env = await start()
    try:
        # Parent explicitly omits "skills" from descriptor.config!
        root = await rt.open_session(_desc("test-agent@215", {"tools": ["read_file", "workflow_ctl"]}), actor=HOST_ACTOR)
        with _direct_session_ctx(root.session_id, rt, env):
            # P1-NEW-1: WORKFLOW_YAML_SYNTAX_CARD with { default: 'demo' } + retry: { on: [failed, empty] }
            card_with_default_obj = WORKFLOW_YAML_SYNTAX_CARD.replace(
                "  topic: 'demo'", "  topic: { default: 'demo' }"
            )
            chk_card = await mgr.check(yaml=card_with_default_obj)
            assert chk_card["valid"] is True, chk_card

            # Duplicate YAML key must still be rejected by _StrictLoader even when inputs has { default: ... }
            dup_yaml = (
                "name: dup-key\n"
                "inputs:\n  topic: { default: 'a' }\n"
                "jobs:\n  a:\n    prompt: 'first'\n  a:\n    prompt: 'second'\n"
            )
            chk_dup = await mgr.check(yaml=dup_yaml)
            assert chk_dup["valid"] is False

            # P1-NEW-2: Fail-Closed allowed_skills=[] propagates onto leaf descriptor even when parent omits skills
            out = await mgr.run(
                yaml="name: fc-skills\njobs:\n  a:\n    prompt: 'hi'\n",
            )
            assert out["status"] == "completed"
            assert captured_leaf_descs
            leaf_cfg = captured_leaf_descs[-1].config
            assert "skills" in leaf_cfg and list(leaf_cfg["skills"]) == []
            assert "skills" in leaf_cfg["child_spec"] and list(leaf_cfg["child_spec"]["skills"]) == []

        # P0-NEW-1: _recover_stale on a cancelled stale workflow_driver succeeds & emits WorkflowDriverSettledEvent
        await rt.worker.shutdown(timeout_s=2.0)
        rt.client._accepting = True
        with _direct_session_ctx(root.session_id, rt, env):
            bg = await mgr.run(yaml="name: stale-wf\njobs:\n  a:\n    prompt: 'hi'\n", background=True)
        drv_target = TargetRef(rt.store.store_id, bg["driver_session_id"])
        # Claim on a dead node, cancel it, then expire its lease so _recover_stale recovers it cleanly
        claimed = await rt.client.inputs.claim(
            drv_target, node_id="dead-node", boot_id="dead-boot", ttl_s=30.0,
        )
        assert claimed is not None
        await rt.client.cancel(drv_target, actor=HOST_ACTOR, scope="subtree", reason="stale cancel")
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET owner_lease_until_ms=? WHERE session_id=?",
                (now_ms() - 5000, drv_target.session_id),
            )
        recovered_requeue = await rt.worker._recover_stale(drv_target)
        assert recovered_requeue is False
        stale_evts = [e for e in settled_events if e.driver_session_id == drv_target.session_id]
        assert len(stale_evts) == 1
        assert stale_evts[0].name == "stale-wf"
        assert stale_evts[0].status == "cancelled"
        assert stale_evts[0].is_resume is False

        # P1-R3-1: periodic_tick() expired cancelled workflow_driver takeover MUST also emit settled event
        with _direct_session_ctx(root.session_id, rt, env):
            bg2 = await mgr.run(yaml="name: periodic-wf\njobs:\n  a:\n    prompt: 'hi'\n", background=True)
        drv2 = TargetRef(rt.store.store_id, bg2["driver_session_id"])
        claimed2 = await rt.client.inputs.claim(
            drv2, node_id="dead-node-2", boot_id="dead-boot-2", ttl_s=30.0,
        )
        assert claimed2 is not None
        await rt.client.cancel(drv2, actor=HOST_ACTOR, scope="subtree", reason="periodic cancel")
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET owner_lease_until_ms=? WHERE session_id=?",
                (now_ms() - 5000, drv2.session_id),
            )
        reclaimed_tick = await rt.worker.periodic_tick()
        assert len(reclaimed_tick) >= 1
        periodic_evts = [e for e in settled_events if e.driver_session_id == drv2.session_id]
        assert len(periodic_evts) == 1
        assert periodic_evts[0].name == "periodic-wf"
        assert periodic_evts[0].status == "cancelled"
        assert periodic_evts[0].is_resume is False
        assert periodic_evts[0].descriptor is not None
    finally:
        await rt.aclose()


async def test_gate299_post_regressions_p1_8_through_p1_11_and_p2(tmp_path: Path) -> None:
    """GATE-299-POST regressions:
    - P1-8: tool_exclude enforced on default root main session when job omits `tools:`
    - P1-9: cancel/recovery sync_wait suppression & cleanup, parent self-kill wake=0,
      abnormal resume_run terminalization updating journal + transient deliver_start_ref
    - P1-10: preclaimed leaf not self-blocked by _ready_awaited + _driver_awaited_handoffs propagation
    - P1-11: crash-recovered workflow_continue attach_sync_wait succeeds without request_conflict
    - P2-3 & P2-5: --bg=false override, cli_kit split_comma=False help text, settled event descriptor.
    """
    from power_loop.runtime.cli_kit import render_subcommand_help
    from power_loop.workflow import journal
    from power_loop.workflow.workflow_cli import WORKFLOW_CTL_APP_SPEC

    # P2-3: cli_kit split_comma=False help text renders "(repeatable)" (not comma-separated)
    run_sub = next(s for s in WORKFLOW_CTL_APP_SPEC.subcommands if s.name == "run")
    help_txt = render_subcommand_help(WORKFLOW_CTL_APP_SPEC, run_sub)
    assert "--arg" in help_txt
    arg_line = next(ln for ln in help_txt.splitlines() if ln.lstrip().startswith("--arg"))
    assert "(repeatable)" in arg_line
    assert "comma-separated" not in arg_line

    captured_leaf_tools: list[list[str]] = []
    settled_events: list[WorkflowDriverSettledEvent] = []
    handoff_observed: list[Any] = []

    def _leaf(desc: RuntimeDescriptor, req: Any, _idx: int) -> LLMResponse:
        captured_leaf_tools.append(
            [
                (t.get("function", {}).get("name") if isinstance(t, dict) else getattr(t, "name", ""))
                for t in (req.tools or ())
            ]
        )
        return LLMResponse(raw_text="LEAF_OK")

    def _parent_llm(req: Any, idx: int) -> LLMResponse:
        if idx == 1:
            # P1-8: Run workflow from default root main session (no descriptor.config.tools)
            # AND P2-3: override default_background=True via --bg=false!
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    _tc(
                        "call_p18",
                        "workflow_ctl",
                        {
                            "command": "run --bg=false",
                            "input": "name: p18-excl\njobs:\n  n1:\n    prompt: 'check tools'\n",
                        },
                    )
                ],
            )
        return LLMResponse(raw_text=_extract_last_tool_result(req))

    start, _ws, _home = _build_harness(
        tmp_path,
        parent_llm_handler=_parent_llm,
        leaf_llm_handler=_leaf,
        ceiling=WorkflowCeiling(
            inherit_parent_tools=True,
            tool_exclude=("bash",),
        ),
        default_background=True,
        on_workflow_driver_settled=settled_events.append,
    )
    rt, mgr, env = await start()
    try:
        # Root session deliberately omits `tools` in descriptor.config (default root main session)
        root = await rt.open_session(_desc("test-agent@215", {}), actor=HOST_ACTOR)
        rcpt = await rt.client.send(root, "run p18", message_id="m_p18_root", actor=HOST_ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=HOST_ACTOR, deadline_ms=now_ms() + 10000)
        assert res.status == "completed"
        tool_out = json.loads(res.final_text)
        # P2-3: --bg=false ran synchronously despite default_background=True!
        assert tool_out["status"] == "completed"
        assert tool_out["final_text"] == "LEAF_OK"
        # P1-8: leaf omitted `tools:` yet MUST NOT have received excluded `bash`!
        assert captured_leaf_tools
        assert "bash" not in captured_leaf_tools[-1]
        assert "read_file" in captured_leaf_tools[-1]
        # P2-5: WorkflowDriverSettledEvent includes descriptor
        assert any(e.name == "p18-excl" and e.descriptor is not None for e in settled_events)

        # P1-10: suspend_execution_slot records _driver_awaited_handoffs even when driver is active
        # and DurableExecutor._register_leaf_priority propagates it without self-blocking dispatch_claimed
        fake_driver_sid = "ses_active_driver_p10"
        fake_leaf_sid = "ses_queued_leaf_p10"
        fake_ctx = type("C", (), {
            "session_id": root.session_id,
            "descriptor": _desc("test-agent@215", {}),
            "task": asyncio.current_task(),
            "_slot_suspend_depth": 0,
            "slot_suspended": False,
            "closing": False,
            "stop": type("S", (), {"is_cancelled": lambda self: False, "is_never": True})(),
        })()
        from dataclasses import replace as dc_replace

        rt.worker._active[root.session_id] = fake_ctx
        rt.worker._active[fake_driver_sid] = type(
            "DCtx",
            (),
            {"descriptor": dc_replace(_desc("test-agent@215", {}), kind="workflow_driver"), "slot_suspended": False},
        )()  # driver is ALREADY active!
        try:
            async with rt.worker.suspend_execution_slot(fake_ctx, child_sids=(fake_driver_sid,)):
                handoff_observed.append(rt.worker._driver_awaited_handoffs.get(fake_driver_sid))
                assert handoff_observed[-1] is asyncio.current_task()
                # Simulate leaf spawned by DurableExecutor while driver is active & leaf is queued
                from power_loop.workflow.runner import DurableExecutor

                drv_ctx = type("DC", (), {
                    "store_id": rt.store.store_id,
                    "session_id": fake_driver_sid,
                    "actor": HOST_ACTOR,
                    "send_index": 1,
                })()
                ex = DurableExecutor(rt.worker, drv_ctx, env, "inp_r10", {})
                ex._register_leaf_priority(fake_leaf_sid)
                assert rt.worker._awaited_handoffs.get(fake_leaf_sid) is asyncio.current_task()
                assert fake_leaf_sid in rt.worker._ready_awaited
                ex._unregister_leaf_priority(fake_leaf_sid)
                assert fake_leaf_sid not in rt.worker._awaited_handoffs
        finally:
            rt.worker._active.pop(root.session_id, None)
            rt.worker._active.pop(fake_driver_sid, None)

        # Pause worker so we can deterministically inspect store-level P1-9 & P1-11 invariants
        await rt.worker.shutdown(timeout_s=2.0)
        rt.client._accepting = True

        # P1-9A (1): Queued driver with live parent + sync_wait -> cancel suppresses parent delivery & clears sync_wait
        parent_row = await rt.store._db.fetchone(
            f"SELECT owner_epoch, cancel_seq FROM {rt.store.t.sessions} WHERE session_id=?",
            (root.session_id,),
        )
        assert parent_row is not None
        p_epoch = int(parent_row["owner_epoch"]) + 1
        p_cseq = int(parent_row["cancel_seq"])
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET execution_state='running', owner_epoch=?, "
                "owner_node_id='n1', owner_boot_id='b1', owner_lease_until_ms=? WHERE session_id=?",
                (p_epoch, now_ms() + 60000, root.session_id),
            )
        from power_loop.workflow.runner import submit as submit_wf

        h_sw = await submit_wf(
            rt.client,
            root,
            WorkflowSpec.from_yaml("name: sw-queued\njobs:\n  a:\n    prompt: 'hi'\n"),
            message_id="m_sw_queued",
            actor=TrustedActor("t1", "u1", root.session_id),
            sync_wait={"parent_owner_epoch": p_epoch, "parent_cancel_seq": p_cseq},
            defer_wake=True,
        )
        before_q = await rt.store._db.fetchone(
            f"SELECT COUNT(*) AS c FROM {rt.store.t.follow_up_queue} WHERE session_id=? AND kind='workflow_result'",
            (root.session_id,),
        )
        await rt.client.cancel(
            h_sw.target, actor=TrustedActor("t1", "u1", root.session_id), scope="subtree", reason="stop queued"
        )
        after_q = await rt.store._db.fetchone(
            f"SELECT COUNT(*) AS c FROM {rt.store.t.follow_up_queue} WHERE session_id=? AND kind='workflow_result'",
            (root.session_id,),
        )
        assert int(after_q["c"]) == int(before_q["c"])  # sync_wait suppressed parent delivery!
        drv_sw_row = await rt.store._db.fetchone(
            f"SELECT result_route_json FROM {rt.store.t.sessions} WHERE session_id=?",
            (h_sw.target.session_id,),
        )
        assert "sync_wait" not in json.loads(drv_sw_row["result_route_json"])

        # P1-9A (2): Parent self-kill on async queued driver (no sync_wait) delivers wake=0 (no redundant wake=1)
        h_async = await submit_wf(
            rt.client,
            root,
            WorkflowSpec.from_yaml("name: async-queued\njobs:\n  a:\n    prompt: 'hi'\n"),
            message_id="m_async_queued",
            actor=TrustedActor("t1", "u1", root.session_id),
            sync_wait=None,
            defer_wake=True,
        )
        before_wake_row = await rt.store._db.fetchone(
            f"SELECT wake_pending_count FROM {rt.store.t.sessions} WHERE session_id=?",
            (root.session_id,),
        )
        await rt.client.cancel(
            h_async.target, actor=TrustedActor("t1", "u1", root.session_id), scope="subtree", reason="self kill"
        )
        after_wake_row = await rt.store._db.fetchone(
            f"SELECT wake_pending_count FROM {rt.store.t.sessions} WHERE session_id=?",
            (root.session_id,),
        )
        assert int(after_wake_row["wake_pending_count"]) == int(before_wake_row["wake_pending_count"])

        # P1-9A (3): Cancelled stale driver recovery (_recover_workflow_tx) with active sync_wait suppresses parent delivery & clears sync_wait
        h_rec = await submit_wf(
            rt.client,
            root,
            WorkflowSpec.from_yaml("name: sw-recover\njobs:\n  a:\n    prompt: 'hi'\n"),
            message_id="m_sw_recover",
            actor=TrustedActor("t1", "u1", root.session_id),
            sync_wait={"parent_owner_epoch": p_epoch, "parent_cancel_seq": p_cseq},
            defer_wake=True,
        )
        c_rec = await rt.client.inputs.claim(h_rec.target, node_id="dead-rec", boot_id="b-rec", ttl_s=30.0)
        assert c_rec is not None
        await rt.client.cancel(h_rec.target, actor=HOST_ACTOR, scope="subtree", reason="stale cancel sw")
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET owner_lease_until_ms=? WHERE session_id=?",
                (now_ms() - 5000, h_rec.target.session_id),
            )
        before_rec_q = await rt.store._db.fetchone(
            f"SELECT COUNT(*) AS c FROM {rt.store.t.follow_up_queue} WHERE session_id=? AND kind='workflow_result'",
            (root.session_id,),
        )
        await rt.worker._recover_stale(h_rec.target)
        after_rec_q = await rt.store._db.fetchone(
            f"SELECT COUNT(*) AS c FROM {rt.store.t.follow_up_queue} WHERE session_id=? AND kind='workflow_result'",
            (root.session_id,),
        )
        assert int(after_rec_q["c"]) == int(before_rec_q["c"])
        rec_route_row = await rt.store._db.fetchone(
            f"SELECT result_route_json FROM {rt.store.t.sessions} WHERE session_id=?",
            (h_rec.target.session_id,),
        )
        assert "sync_wait" not in json.loads(rec_route_row["result_route_json"])

        # P1-11: Crash recovery creates wfc_... (continuation_of=start_id) -> attach_sync_wait succeeds without request_conflict!
        h_wfc = await submit_wf(
            rt.client,
            root,
            WorkflowSpec.from_yaml("name: wfc-attach\njobs:\n  a:\n    prompt: 'hi'\n"),
            message_id="m_wfc_attach",
            actor=TrustedActor("t1", "u1", root.session_id),
            sync_wait={"parent_owner_epoch": p_epoch, "parent_cancel_seq": p_cseq},
            defer_wake=True,
        )
        c_wfc = await rt.client.inputs.claim(h_wfc.target, node_id="dead-wfc", boot_id="b-wfc", ttl_s=30.0)
        assert c_wfc is not None
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET owner_lease_until_ms=? WHERE session_id=?",
                (now_ms() - 5000, h_wfc.target.session_id),
            )
        # Uncancelled stale crash -> creates wfc_... with continuation_of = h_wfc.run_id
        requeued = await rt.worker._recover_stale(h_wfc.target)
        assert requeued is True
        att = await rt.client.inputs.attach_sync_wait(
            h_wfc.target,
            actor=TrustedActor("t1", "u1", root.session_id),
            parent_target=root,
            parent_owner_epoch=p_epoch,
            parent_cancel_seq=p_cseq,
        )
        assert att.already_settled is False
        assert att.input_ref is not None
        assert att.input_ref.message_id.startswith("wfc_")

        # Restore root to idle for clean resume test
        async with rt.store._db.transaction() as tx:
            await tx.execute(
                f"UPDATE {rt.store.t.sessions} SET execution_state='idle', owner_node_id=NULL, "
                "owner_boot_id=NULL, owner_lease_until_ms=NULL WHERE session_id=?",
                (root.session_id,),
            )

        # P1-9B: Abnormal terminal failure (_final_failed) on a resume_run batch updates journal AND
        # routes transient deliver_start_ref without overwriting persisted result_route_json.input_ref!
        drv_p18 = TargetRef(rt.store.store_id, tool_out["driver_session_id"])
        from power_loop.workflow.runner import resume_run as resume_wf

        res_h = await resume_wf(
            rt.client,
            drv_p18,
            node_id="n1",
            message="resume that fails before run_driver",
            message_id="m_res_abn_fail",
            actor=TrustedActor("t1", "u1", root.session_id),
            defer_wake=True,
        )
        res_batch = await rt.client.inputs.claim(drv_p18, node_id="n1", boot_id="b1", ttl_s=30.0)
        assert res_batch is not None
        await rt.worker._final_failed(res_batch, "resource_unavailable", "simulated build failure")
        # Journal MUST reflect failed status (NOT stale Run #1 'completed'!)
        j_after = await journal.get(rt.store, rt.store._db, drv_p18.session_id, journal.run_key(tool_out["run_id"]))
        assert j_after is not None
        assert j_after["status"] == "failed"
        assert j_after["aggregate_delivered"] is True
        # Persisted sessions.result_route_json.input_ref MUST stay immutable start_input_ref!
        s_after = await rt.store._db.fetchone(
            f"SELECT result_route_json FROM {rt.store.t.sessions} WHERE session_id=?",
            (drv_p18.session_id,),
        )
        persisted_route = json.loads(s_after["result_route_json"])
        assert persisted_route["input_ref"]["message_id"] == tool_out["run_id"]
        # And parent inbox received workflow_result keyed by the transient resume input_ref!
        res_row = await rt.store._db.fetchone(
            f"SELECT content_json FROM {rt.store.t.follow_up_queue} WHERE session_id=? AND kind='workflow_result' ORDER BY id DESC LIMIT 1",
            (root.session_id,),
        )
        assert res_row is not None
        assert json.loads(res_row["content_json"])["input_ref"]["message_id"] == res_h.input_ref.message_id
    finally:
        await rt.aclose()



