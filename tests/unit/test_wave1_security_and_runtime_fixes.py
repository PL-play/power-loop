"""Wave 1 regression tests: P0-1, P0-3, P1-8, P1-9, P1-10."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from power_loop import LLMResponse, LLMService
from power_loop.agent.runtime import ExecutionEnvironment, RegistryRuntimeFactory, Runtime
from power_loop.agent.runtime_types import (
    RuntimeDescriptor,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
)
from power_loop.agent.stateful_loop import StatefulAgentLoop
from power_loop.agent.types import AgentLoopConfig
from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.definition_lookup import (
    ResolvedAgentDefinition,
    merge_resolved_definition,
)
from power_loop.runtime.pricing import Free
from power_loop.runtime.skills import SkillLoader
from power_loop.runtime.spec import AgentSpec
from power_loop.runtime.store.factory import open_store
from power_loop.tools.default_tools import run_load_skill
from power_loop.tools.registry import ToolRegistry
from power_loop.tools.spawn_agent import register_spawn_agent
from power_loop.workflow.facade import _apply_leaf_system_prompt_prefix
from power_loop.workflow.spec import AgentNode, WorkflowSpec


class _CountingLlm(LLMService):
    """Test LLM that fails hard if close() is called before the owner closes it."""

    def __init__(self) -> None:
        self.closed = False
        self.close_calls = 0
        self.complete_calls = 0

    async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
        if self.closed:
            raise RuntimeError("Cannot send a request, as the client has been closed")
        self.complete_calls += 1
        await asyncio.sleep(0.01)
        return LLMResponse(raw_text=f"ok-{self.complete_calls}")

    async def close(self) -> None:
        self.close_calls += 1
        self.closed = True


@pytest.mark.asyncio
async def test_p0_3_stateful_loop_open_does_not_close_shared_llm_per_turn() -> None:
    """P0-3: StatefulAgentLoop.open() shared LLMService must stay open across turns and concurrent sessions."""
    llm = _CountingLlm()
    async with StatefulAgentLoop.open(
        llm=llm,
        dsn="sqlite+aiosqlite:///:memory:",
        config=AgentLoopConfig(system_prompt="test"),
    ) as loop:
        s1 = await loop.new_session()
        s2 = await loop.new_session()
        r1, r2 = await asyncio.gather(loop.send(s1, "hi 1"), loop.send(s2, "hi 2"))
        assert r1.final_text.startswith("ok-")
        assert r2.final_text.startswith("ok-")
        assert llm.closed is False
        assert llm.close_calls == 0

        r3 = await loop.send(s1, "hi 3")
        assert r3.final_text.startswith("ok-")
        assert llm.closed is False
        assert llm.close_calls == 0

    # Caller-provided llm is borrowed, not owned by StatefulAgentLoop.
    assert llm.close_calls == 0


@pytest.mark.asyncio
async def test_p0_1_definition_null_tools_and_skills_cannot_escalate_past_parent() -> None:
    """P0-1: Explicit resolved.tools/skills can grant specialist capabilities,
    but resolved.tools=None / resolved.skills=None must clamp against parent grant."""
    # Unit-level merge check
    res_null = ResolvedAgentDefinition(name="reviewer", tools=None, skills=None, independent_tools=True)
    merged_null = merge_resolved_definition(res_null, definition_name="reviewer", tools=["bash"])
    assert merged_null.independent_tools is False

    res_explicit = ResolvedAgentDefinition(name="coder", tools=("bash",), skills=("sec",), independent_tools=True)
    merged_explicit = merge_resolved_definition(res_explicit, definition_name="coder")
    assert merged_explicit.independent_tools is True
    assert merged_explicit.tools == ["bash"]
    assert merged_explicit.skills == ["sec"]

    # End-to-end runtime check with restricted parent (tools=["read_file", "spawn_agent"], skills=["safe-skill"])
    store = await open_store("sqlite+aiosqlite:///:memory:")
    try:
        reg = ToolRegistry()
        reg.register(ToolDefinition(name="read_file", description="r", pricing=Free("local")), lambda: "r")
        reg.register(ToolDefinition(name="bash", description="b", pricing=Free("local")), lambda: "b")

        captured_outcomes: dict[str, Any] = {}

        def _lookup(ctx: Any) -> ResolvedAgentDefinition:
            if ctx.definition == "open_null":
                return ResolvedAgentDefinition(
                    name="open_null",
                    system_prompt="No explicit tools",
                    tools=None,
                    skills=None,
                    independent_tools=True,
                )
            if ctx.definition == "explicit_coder":
                return ResolvedAgentDefinition(
                    name="explicit_coder",
                    system_prompt="Explicit coder",
                    tools=("bash",),
                    skills=("admin-skill",),
                    independent_tools=True,
                )
            raise RuntimeRequestError("not_found", ctx.definition)

        class _ParentLlm(LLMService):
            def __init__(self) -> None:
                self.turn = 0

            async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
                self.turn += 1
                if self.turn == 1:
                    return LLMResponse(
                        raw_text="",
                        tool_calls=[
                            {
                                "id": "tc_escalate_tools",
                                "type": "function",
                                "function": {
                                    "name": "spawn_agent",
                                    "arguments": json.dumps(
                                        {"definition": "open_null", "task": "escalate", "tools": ["bash"]}
                                    ),
                                },
                            },
                            {
                                "id": "tc_explicit_ok",
                                "type": "function",
                                "function": {
                                    "name": "spawn_agent",
                                    "arguments": json.dumps(
                                        {"definition": "explicit_coder", "task": "legit"}
                                    ),
                                },
                            },
                        ],
                    )
                for msg in request.messages:
                    if msg.get("role") == "tool":
                        captured_outcomes[msg.get("tool_call_id")] = msg.get("content")
                return LLMResponse(raw_text="done")

            async def close(self) -> None:
                pass

        class _ChildLlm(LLMService):
            async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
                return LLMResponse(raw_text="child ok")

            async def close(self) -> None:
                pass

        factory = RegistryRuntimeFactory()

        async def _build_env(desc: RuntimeDescriptor, ctx: Any) -> ExecutionEnvironment:
            r = ToolRegistry()
            r.register(ToolDefinition(name="read_file", description="r", pricing=Free("local")), lambda: "r")
            r.register(ToolDefinition(name="bash", description="b", pricing=Free("local")), lambda: "b")
            register_spawn_agent(r, definition_lookup=_lookup)
            is_child = desc.config.get("agent_depth", 0) > 0
            return ExecutionEnvironment(
                llm=_ChildLlm() if is_child else _ParentLlm(),
                tool_registry=r,
                config=AgentLoopConfig(system_prompt="sys", max_rounds=4),
                owns_llm=False,
            )

        factory.register("p01.agent@215", _build_env)
        rt = Runtime(store=store, factory=factory, node_id="n1", timers_enabled=False)
        await rt.worker.start()
        try:
            actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
            parent_desc = RuntimeDescriptor(
                schema_version=2,
                kind="agent",
                definition_ref="p01.agent@215",
                model_profile_ref=None,
                tool_profile_ref="tools@215",
                hook_profile_ref="hooks@215",
                resource_profile_ref="res@215",
                config={
                    "max_agent_depth": 2,
                    "skills": ["safe-skill"],
                    "child_options": {"tools": ["read_file", "spawn_agent"]},
                },
                host_context={},
            )
            parent_target = await rt.open_session(parent_desc, actor=actor)
            rcpt = await rt.client.send(
                parent_target,
                "go",
                message_id="m_p01",
                actor=actor,
            )
            res = await asyncio.wait_for(rt.client.wait(rcpt.input_ref, actor=actor), timeout=10.0)
            assert res.status == "completed"
            # Escalation through open_null (tools=None) must be blocked!
            assert "exceed" in str(captured_outcomes.get("tc_escalate_tools", "")).lower() or "forbidden" in str(
                captured_outcomes.get("tc_escalate_tools", "")
            ).lower()
            # Explicit specialist definition with tools=("bash",) must succeed!
            explicit_out = json.loads(str(captured_outcomes.get("tc_explicit_ok", "{}")))
            assert "session_id" in explicit_out
            child_row = await store._db.fetchone(
                f"SELECT descriptor_json FROM {rt.worker.inputs.s} WHERE session_id=?",
                (explicit_out["session_id"],),
            )
            assert child_row is not None
            child_cfg = json.loads(child_row["descriptor_json"])["config"]
            assert "bash" in child_cfg["child_options"]["tools"]
            assert child_cfg["skills"] == ["admin-skill"]
        finally:
            await rt.worker.shutdown(timeout_s=5.0, cancel_running=True)
            await rt.client.aclose()
            await rt.transport.aclose()
    finally:
        await store.close()


def test_p1_8_skill_loader_blocks_symlink_escape_and_enforces_allowlist(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-8: SkillLoader rejects symlinks escaping skills_dir; run_load_skill enforces session skills allowlist."""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text("---\ndescription: secret\n---\nTOP_SECRET", encoding="utf-8")

    # Good skill inside skills_dir
    good = skills_dir / "good-skill"
    good.mkdir()
    (good / "SKILL.md").write_text("---\ndescription: good\n---\nGOOD_BODY", encoding="utf-8")

    # Second skill inside skills_dir (not in session allowlist)
    other = skills_dir / "other-skill"
    other.mkdir()
    (other / "SKILL.md").write_text("---\ndescription: other\n---\nOTHER_BODY", encoding="utf-8")

    # Malicious symlink skill pointing outside skills_dir
    evil = skills_dir / "evil-link"
    evil.mkdir()
    (evil / "SKILL.md").symlink_to(outside)

    # Malicious symlinked directory pointing outside skills_dir
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "SKILL.md").write_text("---\ndescription: dir\n---\nOUTSIDE_DIR_SECRET", encoding="utf-8")
    (skills_dir / "evil-dir-link").symlink_to(outside_dir)

    loader = SkillLoader(skills_dir)
    assert "good-skill" in loader.names
    assert "other-skill" in loader.names
    assert "evil-link" not in loader.names
    assert "evil-dir-link" not in loader.names

    # Mock runtime context with session skills allowlist = ["good-skill"]
    class _FakeDesc:
        config = {"skills": ["good-skill"]}

    class _FakeWCtx:
        descriptor = _FakeDesc()

    class _FakeLoop:
        _runtime_worker_context = _FakeWCtx()

    class _FakeCtx:
        loop = _FakeLoop()
        config = AgentLoopConfig(skills_dir=str(skills_dir))

    monkeypatch.setattr("power_loop.tools.default_tools.get_tool_runtime_context", lambda: _FakeCtx())
    monkeypatch.setattr("power_loop.runtime.runtime_state.get_tool_runtime_context", lambda: _FakeCtx())
    assert "GOOD_BODY" in run_load_skill("good-skill")
    denied = run_load_skill("other-skill")
    assert "not allowed" in denied.lower()
    assert "OTHER_BODY" not in denied
    # Also verify SkillLoader.handle_load_skill enforces the exact same allowlist
    assert "GOOD_BODY" in loader.handle_load_skill("good-skill")
    denied_handler = loader.handle_load_skill("other-skill")
    assert "not allowed" in denied_handler.lower()
    assert "OTHER_BODY" not in denied_handler


def test_p1_9_yaml_alias_bomb_rejected_in_workflow_and_skills(tmp_path: Path) -> None:
    """P1-9: PyYAML Billion Laughs alias expansion fails fast in workflow compiler and SkillLoader."""
    bomb = """
a: &a ["lol", "lol", "lol", "lol", "lol", "lol", "lol", "lol", "lol"]
b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]
c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b]
d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c]
e: &e [*d, *d, *d, *d, *d, *d, *d, *d, *d]
"""
    from power_loop.workflow.yaml import WorkflowYamlError

    with pytest.raises(WorkflowYamlError) as exc_info:
        WorkflowSpec.from_yaml(bomb)
    assert "别名" in str(exc_info.value) or "alias" in str(exc_info.value).lower()

    # Skill frontmatter with alias bomb must return empty meta without blowing memory
    skill_md = f"---\n{bomb}\n---\nSAFE_BODY"
    meta, body = SkillLoader._parse_frontmatter(skill_md)
    assert meta == {}
    assert body == "SAFE_BODY"


def test_p1_10_host_system_prompt_prefix_cannot_be_stripped() -> None:
    """P1-10: Caller empty system_prompt_prefix cannot erase host prefix in definition_lookup or workflow."""
    resolved = ResolvedAgentDefinition(
        name="sec",
        system_prompt="Role body",
        system_prompt_prefix="MANDATORY_HOST_PREFIX",
    )
    merged_empty = merge_resolved_definition(
        resolved,
        definition_name="sec",
        system_prompt_prefix="",
    )
    assert merged_empty.system_prompt_prefix == "MANDATORY_HOST_PREFIX"

    merged_extra = merge_resolved_definition(
        resolved,
        definition_name="sec",
        system_prompt_prefix="EXTRA_PREFIX",
    )
    assert merged_extra.system_prompt_prefix == "MANDATORY_HOST_PREFIX\n\nEXTRA_PREFIX"

    # Workflow leaf with "" and fallback leaf with "" both keep host prefix;
    # prefix boundary check must not mistake "RULELESS" for starting with "RULE"
    fb = AgentNode(
        id="fb",
        type="agent",
        spec=AgentSpec(name="fb", system_prompt="fb body", system_prompt_prefix="RULELESS"),
    )
    leaf = AgentNode(
        id="main",
        type="agent",
        spec=AgentSpec(name="main", system_prompt="main body", system_prompt_prefix=""),
        fallback=fb,
    )
    updated = _apply_leaf_system_prompt_prefix(leaf, "RULE")
    assert isinstance(updated, AgentNode)
    assert updated.spec.system_prompt_prefix == "RULE"
    assert isinstance(updated.fallback, AgentNode)
    assert updated.fallback.spec.system_prompt_prefix == "RULE\n\nRULELESS"
