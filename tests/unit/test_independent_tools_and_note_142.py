"""Tests for 14.2.0: independent child/workflow tools + skills + durable note."""
from __future__ import annotations

import json

import pytest

from power_loop.agent.runtime import ExecutionEnvironment, RegistryRuntimeFactory, Runtime
from power_loop.agent.runtime_types import RuntimeDescriptor, TrustedActor
from power_loop.contracts.tools import ToolDefinition
from power_loop.core.agent_context import reset_effective_tools, set_effective_tools
from power_loop.runtime.spec import AgentSpec, AgentSpecError
from power_loop.tools.registry import ToolRegistry
from power_loop.tools.spawn_agent import register_spawn_agent
from power_loop.workflow.facade import (
    WorkflowToolInputError,
    WorkflowToolPorts,
    prepare_workflow,
    register_workflow_tool,
)
from power_loop.workflow.result import WorkflowResult


def test_agent_spec_independent_tools_skills_note_validation() -> None:
    spec = AgentSpec(
        name="backend",
        system_prompt="write backend",
        tools=["app", "edit_file"],
        independent_tools=True,
        skills=["l4-server"],
        note="账本与单测",
    )
    roundtrip = AgentSpec.from_dict(
        {
            "name": spec.name,
            "system_prompt": spec.system_prompt,
            "tools": spec.tools,
            "independent_tools": spec.independent_tools,
            "skills": spec.skills,
            "note": spec.note,
        }
    )
    assert roundtrip.independent_tools is True
    assert roundtrip.skills == ["l4-server"]
    assert roundtrip.note == "账本与单测"

    with pytest.raises(AgentSpecError):
        AgentSpec(name="x", system_prompt="p", independent_tools="yes")  # type: ignore[arg-type]
    with pytest.raises(AgentSpecError):
        AgentSpec(name="x", system_prompt="p", skills=[123])  # type: ignore[list-item]
    with pytest.raises(AgentSpecError):
        AgentSpec(name="x", system_prompt="p", note=123)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_prepare_workflow_independent_tools_and_note() -> None:
    spec = {
        "name": "wf-backend",
        "root": {
            "type": "agent",
            "id": "build",
            "spec": {"name": "build", "system_prompt": "do backend"},
        },
    }
    tok = set_effective_tools(frozenset({"workflow", "read_file"}))
    try:
        # Default inherit_parent_tools=True clamps to parent's effective tools.
        clamped = await prepare_workflow(
            {"spec": spec},
            WorkflowToolPorts(
                allowed_tools_factory=lambda loop, sid: frozenset({"app", "edit_file", "read_file"}),
            ),
        )
        assert clamped.allowed_tools == frozenset({"read_file"})

        # inherit_parent_tools=False preserves independent leaf tool pool.
        indep = await prepare_workflow(
            {"spec": spec, "note": "构建后端模块与单测"},
            WorkflowToolPorts(
                inherit_parent_tools=False,
                require_note=True,
                allowed_tools_factory=lambda loop, sid: frozenset({"app", "edit_file", "read_file"}),
            ),
        )
        assert indep.allowed_tools == frozenset({"app", "edit_file", "read_file"})
        assert indep.note == "构建后端模块与单测"

        # validate path (enforce_note=False) waives note even when require_note=True.
        validated = await prepare_workflow(
            {"spec": spec},
            WorkflowToolPorts(inherit_parent_tools=False, require_note=True),
        )
        assert validated.note is None

        # create path (enforce_note=True) rejects missing note.
        with pytest.raises(WorkflowToolInputError, match="workflow_note_required"):
            await prepare_workflow(
                {"spec": spec},
                WorkflowToolPorts(inherit_parent_tools=False, require_note=True),
                enforce_note=True,
            )
    finally:
        reset_effective_tools(tok)


def test_workflow_result_note_serialization() -> None:
    r1 = WorkflowResult(name="demo", status="completed")
    assert "note" not in r1.to_dict()
    r2 = WorkflowResult(name="demo", status="completed", note="三路调研蓝图")
    assert r2.to_dict()["note"] == "三路调研蓝图"


@pytest.mark.asyncio
async def test_child_independent_tools_and_note_end_to_end(registry_store) -> None:
    from power_loop import AgentLoopConfig, LLMResponse, StatefulAgentLoop
    from power_loop.agent.runtime_store import now_ms
    from power_loop.agent.runtime_types import InputRef
    from power_loop.runtime.delegation import start as start_subagent
    from power_loop.runtime.pricing import Free

    from ._workflow_fixture_203 import Model

    def _tc(call_id: str, name: str, args: dict) -> dict:
        return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    store, _ = registry_store
    child_tool_called: list[str] = []

    async def _secret_app_tool(**kwargs):
        child_tool_called.append(str(kwargs.get("action") or ""))
        return "app_ok"

    secret_def = ToolDefinition(
        name="app",
        description="child-only app tool",
        input_schema={"type": "object", "properties": {"action": {"type": "string"}}},
        pricing=Free("local"),
    )

    async def _spawn_indep_tool(**kwargs):
        from power_loop.core.agent_context import get_current_loop

        loop = get_current_loop()
        spec = AgentSpec(
            name="indep_sub",
            system_prompt="IND_SUB",
            tools=["app"],
            independent_tools=True,
            skills=["l4-server"],
            note="独立子任务验证",
        )
        return json.dumps(await start_subagent(loop, spec, "check"), ensure_ascii=False)

    spawn_indep_def = ToolDefinition(
        name="spawn_indep",
        description="host-controlled independent subagent launcher",
        input_schema={"type": "object", "properties": {}},
        pricing=Free("local"),
    )

    class _FakeLLM(Model):
        def __init__(self) -> None:
            self.wf_launched = False
            self.sub_launched = False

        async def complete(self, req, **kwargs):
            tool_names = [
                (t["function"]["name"] if isinstance(t, dict) else t.name)
                for t in (req.tools or [])
            ]
            if "app" in tool_names:
                if req.system_prompt.startswith("IND_SUB"):
                    if "sub_check" not in child_tool_called:
                        return LLMResponse(
                            raw_text="",
                            tool_calls=[_tc("tc_sub_app", "app", {"action": "sub_check"})],
                        )
                    return LLMResponse(raw_text="sub green")
                if "wf_check" not in child_tool_called:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[_tc("tc_wf_app", "app", {"action": "wf_check"})],
                    )
                return LLMResponse(raw_text="backend green")
            if "workflow" in tool_names and not self.wf_launched:
                self.wf_launched = True
                self.sub_launched = True
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        _tc(
                            "tc_wf",
                            "workflow",
                            {
                                "action": "create",
                                "note": "独立验证后端构建",
                                "spec": {
                                    "name": "wf-backend",
                                    "root": {
                                        "type": "agent",
                                        "id": "build",
                                        "spec": {"name": "build", "system_prompt": "run app check"},
                                    },
                                },
                            },
                        ),
                        _tc("tc_sub", "spawn_indep", {}),
                    ],
                )
            return LLMResponse(raw_text="done")

    llm = _FakeLLM()
    ports = WorkflowToolPorts(
        inherit_parent_tools=False,
        require_note=True,
        allowed_tools_factory=lambda loop, sid: frozenset({"app"}),
    )

    async def _build(descriptor, execution_context):
        reg = ToolRegistry()
        if (
            descriptor.kind == "workflow_driver"
            or "workflow_node" in descriptor.config
            or "child_spec" in descriptor.config
        ):
            reg.register(secret_def, _secret_app_tool, overwrite=True)
        else:
            register_workflow_tool(reg, ports=ports, overwrite=True)
            register_spawn_agent(reg, overwrite=True, require_note=True)
            reg.register(spawn_indep_def, _spawn_indep_tool, overwrite=True)
        return ExecutionEnvironment(
            llm=llm,
            config=AgentLoopConfig(system_prompt="orchestrator", max_rounds=4),
            tool_registry=reg,
        )

    factory = RegistryRuntimeFactory()
    factory.register("d1@215", _build)
    runtime = Runtime(store=store, factory=factory, node_id="n1", capacity=4, recovery_interval_s=None)
    loop = StatefulAgentLoop(runtime=runtime)
    await runtime.worker.start()
    try:
        actor = TrustedActor("t1", "u1", None)
        desc = RuntimeDescriptor(2, "agent", "d1@215", None, "t1@215", "h1@215", "r1@215", {}, {})
        target = await loop.new_session(desc, actor=actor)
        import asyncio

        try:
            res = await asyncio.wait_for(
                loop.send(target, "start", message_id="m1", actor=actor, deadline_ms=now_ms() + 10000),
                2.0,
            )
        except TimeoutError as exc:
            rows = await store._db.fetchall(f"SELECT session_id, session_kind, execution_state FROM {store.t.sessions}")
            raise AssertionError(f"timeout! status={runtime.status()} sessions={[dict(r) for r in rows]} child_tool={child_tool_called}") from exc
        assert res.status == "completed", f"main failed: {res} last_err={runtime.worker.last_error}"

        wf_rows = await store._db.fetchall(
            f"SELECT session_id, start_input_message_id FROM {store.t.sessions} "
            "WHERE session_kind='workflow_driver'"
        )
        assert len(wf_rows) == 1
        driver_sid = wf_rows[0]["session_id"]
        run_id = wf_rows[0]["start_input_message_id"]
        wf_res = await asyncio.wait_for(
            runtime.client.wait(InputRef(store.store_id, driver_sid, run_id), actor=actor, deadline_ms=now_ms() + 10000),
            5.0,
        )
        assert wf_res.status == "completed"
        assert (wf_res.structured_output or {}).get("note") == "独立验证后端构建"

        sub_rows = await store._db.fetchall(
            f"SELECT session_id, start_input_message_id FROM {store.t.sessions} "
            "WHERE parent_session_id=? AND session_kind='agent'",
            (target.session_id,),
        )
        assert len(sub_rows) == 1
        sub_res = await asyncio.wait_for(
            runtime.client.wait(
                InputRef(store.store_id, sub_rows[0]["session_id"], sub_rows[0]["start_input_message_id"]),
                actor=actor,
                deadline_ms=now_ms() + 10000,
            ),
            5.0,
        )
        assert sub_res.status == "completed"
        assert set(child_tool_called) == {"wf_check", "sub_check"}

        # Parent inbox received both workflow_result and agent_result carrying durable notes.
        inbox_rows = await store._db.fetchall(
            f"SELECT kind, content_json FROM {store.t.follow_up_queue} "
            "WHERE session_id=? AND kind IN ('workflow_result', 'agent_result')",
            (target.session_id,),
        )
        by_kind = {r["kind"]: json.loads(r["content_json"]) for r in inbox_rows}
        assert by_kind["workflow_result"].get("note") == "独立验证后端构建"
        assert by_kind["agent_result"].get("note") == "独立子任务验证"
    finally:
        await runtime.worker.shutdown(timeout_s=2, cancel_running=True)
        await loop.aclose()
        await runtime.client.aclose()
        await runtime.transport.aclose()
