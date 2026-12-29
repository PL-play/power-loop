"""Regression tests for reasoning_effort control across OpenAI/OpenRouter/Anthropic transports."""

from __future__ import annotations

import pytest

from power_loop import (
    AgentLoopConfig,
    AnthropicChatConfig,
    LLMProviderConfig,
    LLMRequest,
    OpenAICompatibleChatConfig,
)
from power_loop._vendor.llm_client.anthropic_factory import AnthropicMessagesLLMService
from power_loop._vendor.llm_client.llm_factory import OpenAICompatibleChatLLMService
from power_loop._vendor.llm_client.thinking_control import (
    REASONING_EFFORT_LEVELS,
    apply_anthropic_thinking,
    apply_openai_thinking,
    clear_unsupported_reason_cache,
    is_reason_unsupported,
    mark_reason_unsupported,
    normalize_reasoning_effort,
)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_unsupported_reason_cache()


def test_normalize_reasoning_effort() -> None:
    for lvl in REASONING_EFFORT_LEVELS:
        assert normalize_reasoning_effort(f"  {lvl.upper()} ") == lvl
    assert normalize_reasoning_effort("") is None
    assert normalize_reasoning_effort("turbo") is None
    assert normalize_reasoning_effort(None) is None


def test_openrouter_reasoning_effort_and_switch_precedence() -> None:
    out, injected, injected_re = apply_openai_thinking(
        {"model": "moonshotai/kimi-k3.2-flash", "reasoning_effort": "high"},
        base_url="https://openrouter.ai/api/v1",
        model="moonshotai/kimi-k3.2-flash",
        reason=True,
        reasoning_effort="low",
    )
    assert out["extra_body"]["reasoning"] == {"enabled": True, "effort": "low"}
    assert "reasoning_effort" not in out
    assert injected is True
    assert injected_re is False

    # Explicit reason=False overrides effort
    out_off, injected_off, _ = apply_openai_thinking(
        {"model": "moonshotai/kimi-k3.2-flash"},
        base_url="https://openrouter.ai/api/v1",
        model="moonshotai/kimi-k3.2-flash",
        reason=False,
        reasoning_effort="high",
    )
    assert out_off["extra_body"]["reasoning"] == {"enabled": False}
    assert injected_off is False

    # effort="none" disables when reason=None
    out_none, injected_none, _ = apply_openai_thinking(
        {"model": "moonshotai/kimi-k3.2-flash"},
        base_url="https://openrouter.ai/api/v1",
        model="moonshotai/kimi-k3.2-flash",
        reason=None,
        reasoning_effort="none",
    )
    assert out_none["extra_body"]["reasoning"] == {"enabled": False}
    assert injected_none is False


def test_openai_and_anthropic_reasoning_effort_mapping() -> None:
    oai, injected, injected_re = apply_openai_thinking(
        {"model": "gpt-5"},
        base_url="https://api.openai.com/v1",
        model="gpt-5",
        reason=True,
        reasoning_effort="high",
    )
    assert oai["reasoning_effort"] == "high"
    assert injected is True
    assert injected_re is True

    ant_low, ant_inj = apply_anthropic_thinking(
        {"model": "claude-sonnet-4", "max_tokens": 10000},
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4",
        reason=None,
        reasoning_effort="low",
    )
    assert ant_low["thinking"] == {"type": "enabled", "budget_tokens": 2000}
    assert ant_inj is True

    ant_high, _ = apply_anthropic_thinking(
        {"model": "claude-sonnet-4", "max_tokens": 10000},
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4",
        reason=True,
        reasoning_effort="high",
    )
    assert ant_high["thinking"] == {"type": "enabled", "budget_tokens": 7500}


def test_cache_scopes_by_effort_and_provider_config_propagates() -> None:
    mark_reason_unsupported("https://openrouter.ai/api/v1", "moonshotai/kimi-k3.2-flash", True, "xhigh")
    assert is_reason_unsupported("https://openrouter.ai/api/v1", "moonshotai/kimi-k3.2-flash", True, "xhigh")
    assert not is_reason_unsupported("https://openrouter.ai/api/v1", "moonshotai/kimi-k3.2-flash", True, "low")

    prov = LLMProviderConfig(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-test",
        model="moonshotai/kimi-k3.2-flash",
        reasoning_effort="medium",
    )
    oai_cfg = prov.to_openai_compatible()
    assert isinstance(oai_cfg, OpenAICompatibleChatConfig)
    assert oai_cfg.reasoning_effort == "medium"

    ant_cfg = prov.to_anthropic()
    assert isinstance(ant_cfg, AnthropicChatConfig)
    assert ant_cfg.reasoning_effort == "medium"

    svc = OpenAICompatibleChatLLMService(oai_cfg)
    kw = svc._request_kwargs(LLMRequest.from_prompt(prompt="hi"))
    assert kw["extra_body"]["reasoning"] == {"enabled": True, "effort": "medium"}

    # Per-request override takes precedence over config
    kw_override = svc._request_kwargs(LLMRequest.from_prompt(prompt="hi", reasoning_effort="low"))
    assert kw_override["extra_body"]["reasoning"] == {"enabled": True, "effort": "low"}

    ant_svc = AnthropicMessagesLLMService(
        AnthropicChatConfig(
            base_url="https://api.anthropic.com",
            api_key="sk-test",
            model="claude-sonnet-4",
            max_tokens=10000,
            reasoning_effort="high",
        )
    )
    ant_kw = ant_svc._request_kwargs(LLMRequest.from_prompt(prompt="hi"))
    assert ant_kw["thinking"] == {"type": "enabled", "budget_tokens": 7500}

    loop_cfg = AgentLoopConfig(reasoning_effort="low")
    assert loop_cfg.reasoning_effort == "low"
