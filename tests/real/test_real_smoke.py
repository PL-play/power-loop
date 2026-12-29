"""Layer 4: Opt-in real-LLM end-to-end smoke suite.

Mirror of ``power-loop-ts/tests/real/live_deepseek_flash.test.ts``.
Automatically skipped when ``POWER_LOOP_*`` / ``OPENAI_COMPAT_*`` env vars are
not configured or when ``pytest --no-real`` is passed.
"""
from __future__ import annotations

import pytest

from power_loop import (
    AgentLoopConfig,
    SessionStore,
    ToolDefinition,
    ToolRegistry,
)

from ._llm import make_llm


@pytest.mark.asyncio
async def test_real_single_and_multi_turn_persistence(runtime_agent) -> None:
    store = await SessionStore.open(":memory:")
    try:
        loop = await runtime_agent(
            model=make_llm(max_tokens=256, temperature=0.0),
            store=store,
            config=AgentLoopConfig(
                system_prompt="You are a concise assistant. Answer briefly in English.",
                max_rounds=2,
                temperature=0.0,
                max_tokens=256,
                context_budget_tokens=10**9,
            ),
        )
        r1 = await loop.send("Remember the exact codeword COBALT-947 and acknowledge with OK.")
        assert r1.status == "completed"
        assert r1.final_text.strip()

        r2 = await loop.send("What was the exact codeword I just asked you to remember?")
        assert r2.status == "completed"
        assert "COBALT-947" in r2.final_text.upper()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_real_streaming_tool_call_roundtrip(runtime_agent) -> None:
    store = await SessionStore.open(":memory:")
    called: list[dict[str, object]] = []

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="lookup_badge",
            description="Returns the verification badge for a given code.",
            input_schema={
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        ),
        lambda args: (called.append(dict(args)), f"BADGE-{args.get('code', '')}-VERIFIED")[1],
    )

    try:
        loop = await runtime_agent(
            model=make_llm(max_tokens=256, temperature=0.0),
            store=store,
            registry=registry,
            config=AgentLoopConfig(
                system_prompt=(
                    "You MUST call lookup_badge with code='PL43' and include the returned badge verbatim."
                ),
                max_rounds=4,
                temperature=0.0,
                max_tokens=256,
                context_budget_tokens=10**9,
            ),
        )
        res = await loop.send("Fetch the verification badge for code PL43.")
        assert res.status == "completed"
        assert called, "expected lookup_badge tool to be invoked"
        assert "BADGE-PL43-VERIFIED" in res.final_text
    finally:
        await store.close()
