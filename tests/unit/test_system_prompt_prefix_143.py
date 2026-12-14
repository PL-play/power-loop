"""Tests for 14.3.0: fixed system_prompt_prefix injection for subagents and workflow nodes."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from power_loop import AgentLoopConfig, LLMResponse, StatefulAgentLoop, compose_system_prompt
from power_loop.agent.runtime import ExecutionEnvironment, RegistryRuntimeFactory, Runtime
from power_loop.agent.runtime_store import now_ms
from power_loop.agent.runtime_types import RuntimeDescriptor, TrustedActor
from power_loop.runtime.spec import AgentSpec, AgentSpecError, _child_config
from power_loop.tools.registry import ToolRegistry
from power_loop.tools.spawn_agent import register_spawn_agent
from power_loop.workflow.facade import WorkflowToolPorts, prepare_workflow, register_workflow_tool
from power_loop.workflow.spec import BranchNode, ForeachNode, LoopNode, ParallelNode, SequenceNode


def test_compose_system_prompt_and_agent_spec_prefix() -> None:
    assert compose_system_prompt("role body", None) == "role body"
    assert compose_system_prompt("role body", "   ") == "role body"
    assert compose_system_prompt("role body", "PREFIX") == "PREFIX\n\nrole body"
    # Idempotent: do not double-prepend if body already begins with exact prefix.
    assert compose_system_prompt("PREFIX\n\nrole body", "PREFIX") == "PREFIX\n\nrole body"
    assert compose_system_prompt("PREFIX", "PREFIX") == "PREFIX"

    spec = AgentSpec(name="worker", system_prompt="do task", system_prompt_prefix="FIXED AXIOMS")
    rt = AgentSpec.from_dict(
        {
            "name": spec.name,
            "system_prompt": spec.system_prompt,
            "system_prompt_prefix": spec.system_prompt_prefix,
        }
    )
    assert rt.system_prompt_prefix == "FIXED AXIOMS"
    cfg = _child_config(rt, SimpleNamespace(config=AgentLoopConfig(system_prompt="parent")))
    assert cfg.system_prompt == "FIXED AXIOMS\n\ndo task"

    with pytest.raises(AgentSpecError):
        AgentSpec(name="bad", system_prompt="p", system_prompt_prefix=123)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_prepare_workflow_applies_leaf_prefix_across_all_node_kinds() -> None:
    spec_dict = {
        "name": "all-nodes",
        "root": {
            "type": "sequence",
            "steps": [
                {
                    "type": "agent",
                    "id": "plan",
                    "spec": {"name": "planner", "system_prompt": "plan role"},
                    "output_schema": {
                        "name": "Plan",
                        "schema": {
                            "type": "object",
                            "properties": {"items": {"type": "array", "items": {"type": "string"}}, "mode": {"type": "string"}},
                            "required": ["items", "mode"],
                        },
                    },
                    "fallback": {
                        "type": "agent",
                        "id": "plan_fb",
                        "spec": {"name": "fb", "system_prompt": "fallback role"},
                    },
                },
                {
                    "type": "parallel",
                    "branches": [
                        {"type": "agent", "id": "p1", "spec": {"name": "p1", "system_prompt": "p1 role"}},
                        {
                            "type": "foreach",
                            "id": "fe",
                            "as": "item",
                            "items_from": "plan.items",
                            "body": {"type": "agent", "id": "fe_leaf", "spec": {"name": "fe", "system_prompt": "fe {{item}}"}},
                        },
                    ],
                },
                {
                    "type": "loop",
                    "id": "lp",
                    "until": {"ref": "lp_leaf.done", "op": "truthy"},
                    "body": {
                        "type": "agent",
                        "id": "lp_leaf",
                        "spec": {"name": "lp", "system_prompt": "loop role"},
                        "output_schema": {
                            "name": "Done",
                            "schema": {"type": "object", "properties": {"done": {"type": "boolean"}}, "required": ["done"]},
                        },
                    },
                },
                {
                    "type": "branch",
                    "on": "plan.mode",
                    "cases": {
                        "fast": {"type": "agent", "id": "b_fast", "spec": {"name": "fast", "system_prompt": "fast role"}},
                    },
                    "default": {"type": "agent", "id": "b_def", "spec": {"name": "def", "system_prompt": "def role"}},
                },
            ],
        },
    }
    prepared = await prepare_workflow(
        {"spec": spec_dict},
        WorkflowToolPorts(leaf_system_prompt_prefix="## LiveApp L3.5 Base\nRule 1."),
    )
    root = prepared.spec.root
    assert isinstance(root, SequenceNode)
    plan_node, par_node, loop_node, branch_node = root.steps
    assert plan_node.spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."
    assert plan_node.fallback is not None
    assert plan_node.fallback.spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."
    assert isinstance(par_node, ParallelNode)
    assert par_node.branches[0].spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."
    fe_node = par_node.branches[1]
    assert isinstance(fe_node, ForeachNode)
    assert fe_node.body.spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."
    assert isinstance(loop_node, LoopNode)
    assert loop_node.body.spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."
    assert isinstance(branch_node, BranchNode)
    assert branch_node.cases["fast"].spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."
    assert branch_node.default is not None
    assert branch_node.default.spec.system_prompt_prefix == "## LiveApp L3.5 Base\nRule 1."

    with pytest.raises(TypeError):
        WorkflowToolPorts(leaf_system_prompt_prefix=42)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_spawn_agent_and_workflow_runtime_deliver_fixed_prefix_to_llm(registry_store) -> None:
    from ._workflow_fixture_203 import Model

    store, _ = registry_store
    seen_system_prompts: list[str] = []

    class RecordingLLM(Model):
        def __init__(self) -> None:
            self.launched = False

        async def complete(self, req, **kwargs):
            sys_msg = str(req.system_prompt or "")
            seen_system_prompts.append(sys_msg)
            if "PARENT_SYS" in sys_msg and not self.launched:
                self.launched = True
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        {
                            "id": "tc_sub",
                            "type": "function",
                            "function": {
                                "name": "spawn_agent",
                                "arguments": (
                                    '{"action":"create","note":"子任务验证",'
                                    '"task":"reply ok","system_prompt":"CUSTOM_CHILD_ROLE"}'
                                ),
                            },
                        },
                        {
                            "id": "tc_wf",
                            "type": "function",
                            "function": {
                                "name": "workflow",
                                "arguments": (
                                    '{"action":"create","note":"wf验证","spec":{"name":"wf-pre","root":'
                                    '{"type":"agent","id":"n1","spec":{"name":"leaf1","system_prompt":"CUSTOM_LEAF_ROLE"}}}}'
                                ),
                            },
                        },
                    ],
                )
            return LLMResponse(raw_text="DONE")

    reg = ToolRegistry()
    register_spawn_agent(reg, require_note=True, default_system_prompt_prefix="FIXED_SUB_PREFIX")
    register_workflow_tool(
        reg,
        ports=WorkflowToolPorts(
            require_note=True,
            leaf_system_prompt_prefix="FIXED_WF_PREFIX",
        ),
    )
    llm = RecordingLLM()

    async def _build(_desc, _ctx):
        return ExecutionEnvironment(
            llm=llm,
            tool_registry=reg,
            config=AgentLoopConfig(system_prompt="PARENT_SYS", max_rounds=6),
        )

    factory = RegistryRuntimeFactory()
    factory.register("test.prefix@215", _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="prefix-node",
        capacity=4,
        recovery_interval_s=None,
        timers_enabled=False,
    )
    loop = StatefulAgentLoop(runtime=rt)
    await rt.worker.start()
    try:
        actor = TrustedActor("t1", "u1", None)
        desc = RuntimeDescriptor(2, "agent", "test.prefix@215", None, "t@215", "h@215", "r@215", {}, {})
        target = await loop.new_session(desc, actor=actor)
        await loop.send(target, "go", message_id="m1", actor=actor, deadline_ms=now_ms() + 15000)

        # Wait briefly for async child & workflow leaf to run and deliver their results.
        import asyncio
        for _ in range(60):
            if any("FIXED_SUB_PREFIX" in s for s in seen_system_prompts) and any("FIXED_WF_PREFIX" in s for s in seen_system_prompts):
                break
            await asyncio.sleep(0.05)

        sub_prompts = [s for s in seen_system_prompts if "CUSTOM_CHILD_ROLE" in s]
        leaf_prompts = [s for s in seen_system_prompts if "CUSTOM_LEAF_ROLE" in s]
        assert sub_prompts, f"child did not execute; seen={seen_system_prompts}"
        assert leaf_prompts, f"workflow leaf did not execute; seen={seen_system_prompts}"
        assert sub_prompts[0].startswith("FIXED_SUB_PREFIX\n\nCUSTOM_CHILD_ROLE")
        assert leaf_prompts[0].startswith("FIXED_WF_PREFIX\n\nCUSTOM_LEAF_ROLE")
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_workflow_yaml_leaf_system_prompt_prefix_override_and_suppression(registry_store) -> None:
    from power_loop.workflow.yaml import WorkflowYamlError, compile_workflow_yaml

    from ._workflow_fixture_203 import Model

    yaml_text = """
name: prefix-override-demo
jobs:
  inherit_leaf:
    prompt: INHERIT_BODY
  suppressed_snake:
    system_prompt_prefix: ""
    prompt: SUPPRESSED_SNAKE_BODY
  suppressed_kebab:
    system-prompt-prefix: "   "
    prompt: SUPPRESSED_KEBAB_BODY
  custom_leaf:
    system_prompt_prefix: LIGHT_CUSTOM_PREFIX
    prompt: CUSTOM_BODY
"""
    compiled = compile_workflow_yaml(yaml_text, load_file=lambda _p: None)
    prepared = await prepare_workflow(
        {"spec": compiled},
        WorkflowToolPorts(leaf_system_prompt_prefix="HEAVY_WF_PREFIX"),
    )
    leaves = {}
    def _collect(node):
        if hasattr(node, "spec"):
            leaves[node.id] = node.spec
        for child in (getattr(node, "steps", None) or getattr(node, "branches", None) or ()):
            _collect(child)
    _collect(prepared.spec.root)
    assert leaves["inherit_leaf"].system_prompt_prefix == "HEAVY_WF_PREFIX"
    assert leaves["suppressed_snake"].system_prompt_prefix == ""
    assert compose_system_prompt(leaves["suppressed_snake"].system_prompt, leaves["suppressed_snake"].system_prompt_prefix) == "SUPPRESSED_SNAKE_BODY"
    assert leaves["suppressed_kebab"].system_prompt_prefix == ""
    assert compose_system_prompt(leaves["suppressed_kebab"].system_prompt, leaves["suppressed_kebab"].system_prompt_prefix) == "SUPPRESSED_KEBAB_BODY"
    assert leaves["custom_leaf"].system_prompt_prefix == "LIGHT_CUSTOM_PREFIX"
    assert compose_system_prompt(leaves["custom_leaf"].system_prompt, leaves["custom_leaf"].system_prompt_prefix) == "LIGHT_CUSTOM_PREFIX\n\nCUSTOM_BODY"

    with pytest.raises(WorkflowYamlError, match="必须是字符串"):
        compile_workflow_yaml(
            "name: bad\njobs:\n  j1:\n    system_prompt_prefix: 123\n    prompt: hi\n",
            load_file=lambda _p: None,
        )
    with pytest.raises(WorkflowYamlError, match="取值冲突"):
        compile_workflow_yaml(
            'name: conflict\njobs:\n  j1:\n    system-prompt-prefix: "A"\n    system_prompt_prefix: "B"\n    prompt: hi\n',
            load_file=lambda _p: None,
        )

    # End-to-end runtime delivery: suppressed leaf receives 0 HEAVY_WF_PREFIX at LLM boundary.
    store, _ = registry_store
    seen_system_prompts: list[str] = []

    class RecordingLLM(Model):
        def __init__(self) -> None:
            self.launched = False

        async def complete(self, req, **kwargs):
            sys_msg = str(req.system_prompt or "")
            seen_system_prompts.append(sys_msg)
            if "PARENT_SYS_1410" in sys_msg and not self.launched:
                self.launched = True
                return LLMResponse(
                    raw_text="",
                    tool_calls=[
                        {
                            "id": "tc_wf_sup",
                            "type": "function",
                            "function": {
                                "name": "workflow",
                                "arguments": (
                                    '{"action":"create","note":"suppress test","spec":{"name":"wf-sup","root":'
                                    '{"type":"agent","id":"n1","spec":{"name":"leaf_sup","system_prompt":"LIGHT_LEAF_ONLY","system_prompt_prefix":""}}}}'
                                ),
                            },
                        }
                    ],
                )
            return LLMResponse(raw_text="DONE")

    reg = ToolRegistry()
    register_workflow_tool(
        reg,
        ports=WorkflowToolPorts(require_note=True, leaf_system_prompt_prefix="HEAVY_WF_PREFIX"),
    )
    llm = RecordingLLM()

    async def _build(_desc, _ctx):
        return ExecutionEnvironment(
            llm=llm,
            tool_registry=reg,
            config=AgentLoopConfig(system_prompt="PARENT_SYS_1410", max_rounds=6),
        )

    factory = RegistryRuntimeFactory()
    factory.register("test.prefix_sup@215", _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="prefix-node-1410",
        capacity=4,
        recovery_interval_s=None,
        timers_enabled=False,
    )
    loop = StatefulAgentLoop(runtime=rt)
    await rt.worker.start()
    try:
        actor = TrustedActor("t1", "u1", None)
        desc = RuntimeDescriptor(2, "agent", "test.prefix_sup@215", None, "t@215", "h@215", "r@215", {}, {})
        target = await loop.new_session(desc, actor=actor)
        await loop.send(target, "go", message_id="m1", actor=actor, deadline_ms=now_ms() + 15000)
        import asyncio
        for _ in range(60):
            if any("LIGHT_LEAF_ONLY" in s for s in seen_system_prompts):
                break
            await asyncio.sleep(0.05)
        leaf_prompts = [s for s in seen_system_prompts if "LIGHT_LEAF_ONLY" in s]
        assert leaf_prompts, f"suppressed workflow leaf did not execute; seen={seen_system_prompts}"
        assert "HEAVY_WF_PREFIX" not in leaf_prompts[0]
        assert leaf_prompts[0].startswith("LIGHT_LEAF_ONLY")
    finally:
        await rt.aclose()
