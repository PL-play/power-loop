"""Unit tests for universal CoT/thinking transport control and generic definition_lookup."""
from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from power_loop import (
    SPAWN_AGENT_DEFINITION,
    AgentLoopConfig,
    AgentSpec,
    AgentSpecError,
    DefinitionLookupContext,
    ExecutionEnvironment,
    LLMRequest,
    LLMResponse,
    RegistryRuntimeFactory,
    ResolvedAgentDefinition,
    Runtime,
    RuntimeRequestError,
    ToolRegistry,
    register_spawn_agent,
)
from power_loop._vendor.llm_client.anthropic_factory import AnthropicMessagesLLMService
from power_loop._vendor.llm_client.interface import AnthropicChatConfig, OpenAICompatibleChatConfig
from power_loop._vendor.llm_client.llm_factory import OpenAICompatibleChatLLMService
from power_loop._vendor.llm_client.thinking_control import (
    clear_unsupported_reason_cache,
    is_reason_unsupported,
    is_thinking_param_rejection,
)
from power_loop.agent.runtime_store import now_ms
from power_loop.runtime.definition_lookup import invoke_definition_lookup
from power_loop.workflow.yaml import compile_workflow_yaml

from .session_native_fixture import ACTOR, DESCRIPTOR


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


@pytest.fixture(autouse=True)
def _reset_thinking_cache():
    clear_unsupported_reason_cache()
    yield
    clear_unsupported_reason_cache()


# ── 1. Universal thinking wire mapping ───────────────────────────────────────


def test_openai_thinking_mapping_per_provider_and_child_override():
    # OpenRouter
    or_svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(
            base_url="https://openrouter.ai/api/v1",
            api_key="k",
            model="qwen/qwen3.8-flash",
            reason=True,
        )
    )
    kw_on = or_svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert kw_on["extra_body"] == {"reasoning": {"enabled": True}}
    kw_off = or_svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}], reason=False))
    assert kw_off["extra_body"] == {"reasoning": {"enabled": False}}

    # DeepSeek
    ds_svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(
            base_url="https://api.deepseek.com/v1",
            api_key="k",
            model="deepseek-flash",
            request_extra={
                "extra_body": {
                    "thinking": {"type": "enabled"},
                    "enable_thinking": True,
                    "reasoning": {"enabled": True},
                }
            },
        )
    )
    # Legacy request_extra normalized to DeepSeek's native key only
    kw_ds_on = ds_svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert kw_ds_on["extra_body"] == {"thinking": {"type": "enabled"}}
    # Explicit request.reason=False cleanly overrides parent's legacy request_extra (reason=True)
    kw_ds_off = ds_svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}], reason=False))
    assert kw_ds_off["extra_body"] == {"thinking": {"type": "disabled"}}

    # DashScope / Bailian
    ba_svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="k",
            model="qwen3.8-flash",
            reason=False,
        )
    )
    kw_ba = ba_svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert kw_ba["extra_body"] == {"enable_thinking": False}

    # OpenAI official: reasoning-series gets reasoning_effort; gpt-4o gets nothing
    oa_o3 = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(base_url="https://api.openai.com/v1", api_key="k", model="o3-mini", reason=False)
    )
    kw_o3 = oa_o3._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert kw_o3["reasoning_effort"] == "low"
    assert "extra_body" not in kw_o3

    oa_4o = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(base_url="https://api.openai.com/v1", api_key="k", model="gpt-4o", reason=True)
    )
    kw_4o = oa_4o._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert "reasoning_effort" not in kw_4o
    assert "extra_body" not in kw_4o

    # Generic OpenAI-compatible gateway sends all 3 standard keys, never dead "reason"
    gen_svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(base_url="https://gateway.internal/v1", api_key="k", model="my-model", reason=True)
    )
    kw_gen = gen_svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert kw_gen["extra_body"] == {
        "thinking": {"type": "enabled"},
        "enable_thinking": True,
        "reasoning": {"enabled": True},
    }
    assert "reason" not in kw_gen["extra_body"]


def test_anthropic_thinking_mapping():
    svc = AnthropicMessagesLLMService(
        AnthropicChatConfig(
            base_url="https://api.anthropic.com",
            api_key="k",
            model="claude-sonnet-4",
            max_tokens=4096,
            temperature=0.2,
            reason=True,
        )
    )
    kw_on = svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert kw_on["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert kw_on["temperature"] == 1.0

    kw_off = svc._request_kwargs(LLMRequest(messages=[{"role": "user", "content": "hi"}], reason=False))
    assert kw_off["thinking"] == {"type": "disabled"}
    assert kw_off["temperature"] == 0.2


# ── 2. Transport 400/422 auto-fallback & caching ─────────────────────────────


class _FakeBadRequestError(Exception):
    def __init__(self, message: str, *, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class _FakeStream:
    def __init__(self, text: str):
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def __aiter__(self):
        async def _gen():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=self._text, tool_calls=None))],
                usage=None,
            )

        return _gen()


@pytest.mark.asyncio
async def test_openai_transport_auto_fallback_and_cache_on_mandatory_reasoning():
    calls: list[dict[str, Any]] = []

    async def _create(**kwargs):
        calls.append(dict(kwargs))
        eb = kwargs.get("extra_body") or {}
        if isinstance(eb, dict) and eb.get("reasoning") == {"enabled": False}:
            raise _FakeBadRequestError(
                "Error code: 400 - Reasoning is mandatory for this endpoint and cannot be disabled.",
                status_code=400,
            )
        return _FakeStream("ok-from-glm")

    svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(
            base_url="https://openrouter.ai/api/v1",
            api_key="k",
            model="z-ai/glm-5.3-flash",
            reason=False,
        )
    )
    svc._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_create)))

    # First call: tries reasoning.enabled=False -> 400 -> strips & succeeds transparently
    resp1 = await svc.complete(LLMRequest(messages=[{"role": "user", "content": "ping"}]))
    assert resp1.content_text == "ok-from-glm"
    assert len(calls) == 2
    assert calls[0]["extra_body"] == {"reasoning": {"enabled": False}}
    assert "extra_body" not in calls[1]
    assert is_reason_unsupported("https://openrouter.ai/api/v1", "z-ai/glm-5.3-flash", False)

    # Second call: hits in-process cache -> 1 HTTP call, 0 wasted 400s
    resp2 = await svc.complete(LLMRequest(messages=[{"role": "user", "content": "ping2"}]))
    assert resp2.content_text == "ok-from-glm"
    assert len(calls) == 3
    assert "extra_body" not in calls[2]


@pytest.mark.asyncio
async def test_anthropic_transport_auto_fallback_restores_temperature_and_caches():
    calls: list[dict[str, Any]] = []

    async def _create(**kwargs):
        calls.append(dict(kwargs))
        if "thinking" in kwargs:
            raise _FakeBadRequestError("Error code: 400 - thinking parameter is not supported for this model")
        return SimpleNamespace(content=[{"type": "text", "text": "ok-claude"}], usage=None)

    svc = AnthropicMessagesLLMService(
        AnthropicChatConfig(
            base_url="https://api.anthropic.com",
            api_key="k",
            model="claude-3-haiku",
            temperature=0.3,
            reason=True,
        )
    )
    svc._client = SimpleNamespace(messages=SimpleNamespace(create=_create))

    resp1 = await svc.complete(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert resp1.content_text == "ok-claude"
    assert len(calls) == 2
    assert calls[0]["thinking"]["type"] == "enabled"
    assert calls[0]["temperature"] == 1.0
    assert "thinking" not in calls[1]
    assert calls[1]["temperature"] == 0.3

    resp2 = await svc.complete(LLMRequest(messages=[{"role": "user", "content": "hi2"}]))
    assert resp2.content_text == "ok-claude"
    assert len(calls) == 3
    assert "thinking" not in calls[2]
    assert calls[2]["temperature"] == 0.3


def test_is_thinking_param_rejection_excludes_auth_and_rate_limit():
    assert is_thinking_param_rejection(_FakeBadRequestError("Reasoning is mandatory", status_code=400))
    assert is_thinking_param_rejection(_FakeBadRequestError("unknown parameter: enable_thinking", status_code=422))
    assert not is_thinking_param_rejection(_FakeBadRequestError("invalid api key", status_code=401))
    assert not is_thinking_param_rejection(_FakeBadRequestError("rate limit exceeded", status_code=429))
    assert not is_thinking_param_rejection(_FakeBadRequestError("insufficient quota balance", status_code=400))


# ── 3. Schema, AgentSpec & YAML workflow support ─────────────────────────────


def test_spawn_agent_schema_and_agentspec_thinking_validation():
    assert len(SPAWN_AGENT_DEFINITION.description) < 1024
    props = SPAWN_AGENT_DEFINITION.input_schema["properties"]
    assert props["reason"]["type"] == "string"
    assert props["thinking"]["type"] == "boolean"
    assert props["definition"]["type"] == "string"

    s1 = AgentSpec.from_dict({"name": "a", "system_prompt": "p", "thinking": False})
    assert s1.reason is False
    s2 = AgentSpec.from_dict({"name": "a", "system_prompt": "p", "reason": True})
    assert s2.reason is True
    with pytest.raises(AgentSpecError):
        AgentSpec.from_dict({"name": "a", "system_prompt": "p", "thinking": True, "reason": False})

    wf = compile_workflow_yaml(
        """
name: test-thinking
jobs:
  fast_step:
    prompt: "Return ok"
    thinking: false
  deep_step:
    needs: [fast_step]
    prompt: "Analyze deeply"
    thinking: true
""",
        load_file=lambda _p: None,
        output_mode="text",
    )
    nodes = wf.root.steps
    assert nodes[0].spec.reason is False
    assert nodes[1].spec.reason is True


# ── 4. Generic definition_lookup in Runtime + spawn_agent ────────────────────


@pytest.mark.asyncio
async def test_spawn_agent_definition_fails_closed_without_lookup(registry_store):
    with pytest.raises(RuntimeRequestError, match="definition_lookup is not configured") as exc_info:
        await invoke_definition_lookup(None, DefinitionLookupContext(definition="specialist-a", loop=None))
    assert exc_info.value.code == "feature_unavailable"

    store, _ = registry_store
    observed_tool_errors: list[str] = []

    class _ParentLLM:
        def __init__(self):
            self.turns = 0

        async def complete(self, request: LLMRequest, **kw) -> LLMResponse:
            self.turns += 1
            if self.turns == 1:
                return LLMResponse(
                    raw_text="",
                    content_text="",
                    tool_calls=[
                        _tc(
                            "call_def_1",
                            "spawn_agent",
                            {"action": "create", "definition": "specialist-a", "task": "do work"},
                        )
                    ],
                )
            for m in request.messages:
                if m.get("role") == "tool":
                    observed_tool_errors.append(str(m.get("content") or ""))
            return LLMResponse(raw_text="handled", content_text="handled")

        async def close(self):
            return None

    factory = RegistryRuntimeFactory()

    async def _build(descriptor, exec_ctx):
        reg = ToolRegistry()
        register_spawn_agent(reg)
        return ExecutionEnvironment(
            llm=_ParentLLM(),
            tool_registry=reg,
            config=AgentLoopConfig(model="parent-model", delegation_policy="bounded_depth"),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(store=store, factory=factory, node_id="node-1", timers_enabled=False)
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**DESCRIPTOR.config, "max_agent_depth": 2})
        target = await rt.open_session(root_desc, actor=ACTOR)
        rcpt = await rt.client.send(target, "start", message_id="m-fail-1", actor=ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert res.status == "completed"
        assert any("definition_lookup is not configured" in err for err in observed_tool_errors)
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_definition_lookup_persists_descriptor_and_supports_overrides_and_precedence(registry_store):
    store, _ = registry_store

    captured_child_requests: list[tuple[str, LLMRequest]] = []
    captured_child_descriptors: list[dict[str, Any]] = []
    lookup_sources: list[str] = []

    class _ScriptedLLM:
        def __init__(self, tag: str, *, mode: str = "child"):
            self.tag = tag
            self.mode = mode
            self.turn = 0

        async def complete(self, request: LLMRequest, **kw) -> LLMResponse:
            self.turn += 1
            if self.mode == "parent":
                if self.turn == 1:
                    # Spawn specialist with defaults + appended system_prompt + thinking=False override
                    return LLMResponse(
                        raw_text="",
                        content_text="",
                        tool_calls=[
                            _tc(
                                "c1",
                                "spawn_agent",
                                {
                                    "action": "create",
                                    "definition": "headless-maker",
                                    "task": "build widget",
                                    "system_prompt": "Extra task focus: keep it tiny.",
                                    "max_rounds": 7,
                                    "thinking": False,
                                    "tools": ["tool_a"],
                                },
                            ),
                            # Attempt to escalate beyond definition tools -> must be rejected
                            _tc(
                                "c2",
                                "spawn_agent",
                                {
                                    "action": "create",
                                    "definition": "headless-maker",
                                    "task": "escalate",
                                    "tools": ["tool_a", "forbidden_tool"],
                                },
                            ),
                        ],
                    )
                return LLMResponse(raw_text="parent-done", content_text="parent-done")
            captured_child_requests.append((self.tag, request))
            return LLMResponse(raw_text="child-done", content_text="child-done")

        async def close(self):
            return None

    async def _runtime_lookup(ctx: DefinitionLookupContext) -> ResolvedAgentDefinition:
        lookup_sources.append("runtime")
        assert ctx.definition == "headless-maker"
        assert ctx.child_agent_depth == 1
        assert ctx.max_agent_depth == 3
        child_desc = replace(
            ctx.parent_descriptor,
            config={
                **ctx.parent_descriptor.config,
                "specialist_tag": "maker-753",
                "model": "specialist-model",
                "max_active_children": 4,
            },
        )
        return ResolvedAgentDefinition(
            name="headless-maker",
            system_prompt="BASE_SPECIALIST_PROMPT",
            tools=("tool_a", "tool_b"),
            independent_tools=True,
            max_rounds=50,
            max_tokens=16000,
            model="specialist-model",
            reason=True,
            descriptor=child_desc,
        )

    factory = RegistryRuntimeFactory()

    async def _build(descriptor, exec_ctx):
        cfg = dict(descriptor.config)
        is_child = "child_spec" in cfg
        if is_child:
            captured_child_descriptors.append(cfg)
        reg = ToolRegistry()
        from power_loop.contracts.tools import ToolDefinition
        from power_loop.runtime.pricing import Free

        for tname in ("tool_a", "tool_b"):
            reg.register(
                ToolDefinition(
                    name=tname,
                    description=tname,
                    input_schema={"type": "object", "properties": {}},
                    pricing=Free("test"),
                ),
                lambda: "ok",
            )
        register_spawn_agent(reg)
        return ExecutionEnvironment(
            llm=_ScriptedLLM(cfg.get("specialist_tag", "parent"), mode="child" if is_child else "parent"),
            tool_registry=reg,
            config=AgentLoopConfig(
                model=cfg.get("model", "parent-model"),
                reason=True,
                delegation_policy="bounded_depth",
            ),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="node-1",
        timers_enabled=False,
        definition_lookup=_runtime_lookup,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**DESCRIPTOR.config, "max_agent_depth": 3, "model": "parent-model"})
        target = await rt.open_session(root_desc, actor=ACTOR)
        rcpt = await rt.client.send(target, "go", message_id="m-lookup-1", actor=ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert res.status == "completed"

        # Wait briefly for the spawned child to run
        children = await store._db.fetchall(
            f"SELECT session_id, descriptor_json FROM {store.t.sessions} "
            "WHERE parent_session_id=? AND session_kind='agent'",
            (target.session_id,),
        )
        assert len(children) == 1  # second call rejected tool escalation!
        child_row = children[0]
        child_desc_stored = json.loads(child_row["descriptor_json"])
        assert child_desc_stored["config"]["specialist_tag"] == "maker-753"
        assert child_desc_stored["config"]["max_agent_depth"] == 3
        assert child_desc_stored["config"]["max_active_children"] == 4
        assert child_desc_stored["config"]["child_options"]["max_rounds"] == 7
        assert child_desc_stored["config"]["child_options"]["reason"] is False
        assert child_desc_stored["config"]["child_options"]["model"] == "specialist-model"
        assert child_desc_stored["config"]["child_options"]["tools"] == ["tool_a"]
        # Verify base specialist prompt was preserved alongside appended caller prompt
        sp = child_desc_stored["config"]["child_options"]["system_prompt"]
        assert "BASE_SPECIALIST_PROMPT" in sp
        assert "Extra task focus: keep it tiny." in sp

        # Wait until child completes and verify child's LLMRequest carried reason=False + specialist-model
        for _ in range(50):
            if captured_child_requests:
                break
            import asyncio

            await asyncio.sleep(0.05)
        assert captured_child_requests
        tag, child_req = captured_child_requests[0]
        assert tag == "maker-753"
        assert child_req.model == "specialist-model"
        assert child_req.reason is False
        assert lookup_sources == ["runtime", "runtime"]
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_register_spawn_agent_explicit_lookup_overrides_runtime_lookup(registry_store):
    store, _ = registry_store
    hits: list[str] = []

    async def _runtime_lookup(ctx: DefinitionLookupContext) -> ResolvedAgentDefinition:
        hits.append("runtime")
        return ResolvedAgentDefinition(name="from-runtime", system_prompt="rt")

    async def _tool_lookup(ctx: DefinitionLookupContext) -> ResolvedAgentDefinition:
        hits.append("tool")
        return ResolvedAgentDefinition(name="from-tool", system_prompt="tool-prompt", reason=False)

    class _LLM:
        def __init__(self, parent: bool):
            self.parent = parent
            self.n = 0

        async def complete(self, request: LLMRequest, **kw) -> LLMResponse:
            self.n += 1
            if self.parent and self.n == 1:
                return LLMResponse(
                    raw_text="",
                    content_text="",
                    tool_calls=[_tc("c1", "spawn_agent", {"definition": "x", "task": "t"})],
                )
            return LLMResponse(raw_text="done", content_text="done")

        async def close(self):
            return None

    factory = RegistryRuntimeFactory()

    async def _build(descriptor, exec_ctx):
        is_child = "child_spec" in descriptor.config
        reg = ToolRegistry()
        register_spawn_agent(reg, definition_lookup=_tool_lookup)
        return ExecutionEnvironment(
            llm=_LLM(parent=not is_child),
            tool_registry=reg,
            config=AgentLoopConfig(model="m", delegation_policy="bounded_depth"),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(
        store=store,
        factory=factory,
        node_id="node-1",
        timers_enabled=False,
        definition_lookup=_runtime_lookup,
    )
    await rt.worker.start()
    try:
        root_desc = replace(DESCRIPTOR, config={**DESCRIPTOR.config, "max_agent_depth": 2})
        target = await rt.open_session(root_desc, actor=ACTOR)
        rcpt = await rt.client.send(target, "go", message_id="m-ovr-1", actor=ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert res.status == "completed"
        assert hits == ["tool"]
    finally:
        await rt.aclose()


@pytest.mark.asyncio
async def test_spawn_agent_system_prompt_prefix_override_and_suppression(registry_store):
    from power_loop.runtime.definition_lookup import merge_resolved_definition

    # 1. merge_resolved_definition prefix override & suppression
    res_def = ResolvedAgentDefinition(
        name="maker",
        system_prompt="BASE_CHARTER",
        system_prompt_prefix="HEAVY_DEF_PREFIX",
    )
    spec_keep = merge_resolved_definition(res_def, definition_name="maker")
    assert spec_keep.system_prompt_prefix == "HEAVY_DEF_PREFIX"
    assert spec_keep.system_prompt == "BASE_CHARTER"

    spec_clear = merge_resolved_definition(res_def, definition_name="maker", system_prompt_prefix="")
    assert spec_clear.system_prompt_prefix is None
    assert spec_clear.system_prompt == "BASE_CHARTER"

    spec_replace = merge_resolved_definition(
        res_def, definition_name="maker", system_prompt_prefix="LIGHT_PREFIX", system_prompt="EXTRA_ROLE"
    )
    assert spec_replace.system_prompt_prefix == "LIGHT_PREFIX"
    assert spec_replace.system_prompt == "BASE_CHARTER\n\nEXTRA_ROLE"

    # 2. End-to-end spawn_agent tool with default_system_prompt_prefix: inherit / "" suppress / custom / bad type
    store, _ = registry_store
    child_sys_prompts: dict[str, str] = {}
    tool_errors: list[str] = []

    class _LLM:
        def __init__(self, parent: bool, tag: str = "child"):
            self.parent = parent
            self.tag = tag
            self.turn = 0

        async def complete(self, request: LLMRequest, **kw) -> LLMResponse:
            self.turn += 1
            if self.parent:
                if self.turn == 1:
                    return LLMResponse(
                        raw_text="",
                        content_text="",
                        tool_calls=[
                            _tc(
                                "p_inherit",
                                "spawn_agent",
                                {"name": "code-child", "task": "write code", "system_prompt": "ROLE_CODE"},
                            ),
                            _tc(
                                "p_clear",
                                "spawn_agent",
                                {
                                    "name": "img-child",
                                    "task": "gen icon",
                                    "system_prompt_prefix": "",
                                    "system_prompt": "ROLE_IMG",
                                },
                            ),
                            _tc(
                                "p_custom",
                                "spawn_agent",
                                {
                                    "name": "custom-child",
                                    "task": "search web",
                                    "system_prompt_prefix": "CUSTOM_LIGHT_PREFIX",
                                    "system_prompt": "ROLE_WEB",
                                },
                            ),
                            _tc(
                                "p_bad",
                                "spawn_agent",
                                {"name": "bad-child", "task": "bad", "system_prompt_prefix": 123},
                            ),
                        ],
                    )
                for m in request.messages:
                    if m.get("role") == "tool" and "system_prompt_prefix must be a string" in str(m.get("content") or ""):
                        tool_errors.append(str(m.get("content") or ""))
                return LLMResponse(raw_text="all-spawned", content_text="all-spawned")
            child_sys_prompts[self.tag] = str(request.system_prompt or "")
            return LLMResponse(raw_text="ok", content_text="ok")

        async def close(self):
            return None

    factory = RegistryRuntimeFactory()

    async def _build(descriptor, exec_ctx):
        from power_loop.agent.runtime_types import plain as _plain

        cfg = _plain(descriptor.config)
        child_spec = cfg.get("child_spec")
        is_child = isinstance(child_spec, dict)
        tag = str(child_spec.get("name") or "child") if is_child else "parent"
        reg = ToolRegistry()
        register_spawn_agent(reg, default_system_prompt_prefix="HEAVY_LIVEAPP_AXIOMS")
        return ExecutionEnvironment(
            llm=_LLM(parent=not is_child, tag=tag),
            tool_registry=reg,
            config=AgentLoopConfig(model="m", delegation_policy="bounded_depth"),
        )

    factory.register(DESCRIPTOR.definition_ref, _build)
    rt = Runtime(store=store, factory=factory, node_id="node-1", timers_enabled=False)
    await rt.worker.start()
    try:
        root_desc = replace(
            DESCRIPTOR,
            config={**DESCRIPTOR.config, "max_agent_depth": 2, "max_active_children": 5},
        )
        target = await rt.open_session(root_desc, actor=ACTOR)
        rcpt = await rt.client.send(target, "dispatch children", message_id="m-pre-1", actor=ACTOR)
        res = await rt.client.wait(rcpt.input_ref, actor=ACTOR, deadline_ms=now_ms() + 8000)
        assert res.status == "completed"
        # Wait briefly for all 3 async children to complete
        import asyncio
        for _ in range(40):
            if len(child_sys_prompts) >= 3:
                break
            await asyncio.sleep(0.05)
        assert "HEAVY_LIVEAPP_AXIOMS" in child_sys_prompts["code-child"]
        assert "ROLE_CODE" in child_sys_prompts["code-child"]
        assert "HEAVY_LIVEAPP_AXIOMS" not in child_sys_prompts["img-child"]
        assert "ROLE_IMG" in child_sys_prompts["img-child"]
        assert "HEAVY_LIVEAPP_AXIOMS" not in child_sys_prompts["custom-child"]
        assert "CUSTOM_LIGHT_PREFIX" in child_sys_prompts["custom-child"]
        assert "ROLE_WEB" in child_sys_prompts["custom-child"]
        assert len(tool_errors) == 1
    finally:
        await rt.aclose()
