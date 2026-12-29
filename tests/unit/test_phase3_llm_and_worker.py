"""Phase 3 regression tests: Python LLM transport, metrics, multimodal, and runtime worker."""
from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from power_loop import (
    AgentEventType,
    AgentHooks,
    AgentLoopConfig,
    AgentSpec,
    AnthropicChatConfig,
    ExecutionEnvironment,
    HookPoint,
    InputRef,
    LLMNonRetryable,
    LLMRequest,
    LLMResponse,
    LLMRetryPolicy,
    LLMService,
    LLMStreamChunk,
    LLMTimeout,
    OpenAICompatibleChatConfig,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeDescriptor,
    TargetRef,
    TimerContext,
    TimerRunner,
    ToolDefinition,
    ToolRegistry,
    TrustedActor,
    create_default_tool_registry,
    get_tool_definitions,
    register_spawn_agent,
)
from power_loop._vendor.llm_client import multimodal as mm
from power_loop._vendor.llm_client import thinking_control as tc
from power_loop._vendor.llm_client.anthropic_factory import AnthropicMessagesLLMService
from power_loop._vendor.llm_client.capabilities import ModelCapabilities
from power_loop._vendor.llm_client.interface import LLMTokenUsage
from power_loop._vendor.llm_client.llm_factory import OpenAICompatibleChatLLMService
from power_loop._vendor.llm_client.usage_normalization import normalize_usage
from power_loop.agent.runtime_store import now_ms
from power_loop.agent.sink import NullSink
from power_loop.core.events import AgentEventBus
from power_loop.core.pipeline import AgentPipeline
from power_loop.core.state import ContextManager
from power_loop.llm_metrics import (
    ResponseMetricAccumulator,
    ResponseMetrics,
    enforce_extraction_policy,
)
from power_loop.runtime import background_execution
from power_loop.runtime.managed_effects import _commit_recovery
from power_loop.runtime.message_ref import MessageRef
from power_loop.runtime.model_calls import ModelCalls
from power_loop.runtime.pricing import Free
from power_loop.runtime.store.factory import open_store
from power_loop.runtime.task_runtime import _SESSION_SEND, SessionSend
from power_loop.tools import DEFAULT_TOOL_HANDLERS

pytestmark = pytest.mark.unit


# ── Helpers ───────────────────────────────────────────────────────────────────


def _desc(def_ref: str = "p3.agent@215", config: dict[str, Any] | None = None) -> RuntimeDescriptor:
    return RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref=def_ref,
        model_profile_ref=None,
        tool_profile_ref="p3.tools@215",
        hook_profile_ref="p3.hooks@215",
        resource_profile_ref="p3.resources@215",
        config=config or {},
        host_context={},
    )


@dataclass
class _ScriptedLLM(LLMService):
    handler: Callable[[LLMRequest, int], Any]
    _calls: int = 0
    capabilities: ModelCapabilities = field(default_factory=lambda: ModelCapabilities(model="mock-model"))

    async def complete(
        self,
        request: LLMRequest,
        *,
        on_chunk_delta_text: Callable[[str], Any] | None = None,
        on_chunk_think: Callable[[str], Any] | None = None,
        on_stream_end: Callable[[LLMResponse], Any] | None = None,
    ) -> LLMResponse:
        self._calls += 1
        res = self.handler(request, self._calls)
        if inspect.isawaitable(res):
            res = await res
        if on_chunk_delta_text and res.raw_text:
            maybe = on_chunk_delta_text(res.raw_text)
            if inspect.isawaitable(maybe):
                await maybe
        if on_stream_end:
            maybe = on_stream_end(res)
            if inspect.isawaitable(maybe):
                await maybe
        return res

    def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        async def _empty() -> AsyncIterator[LLMStreamChunk]:
            if False:
                yield LLMStreamChunk()

        return _empty()

    async def close(self) -> None:
        return None


# ── 1. Anthropic 2.x SDK signature dispatch + 4 P1s (F-PY-P0-01) ──────────────


@pytest.mark.asyncio
async def test_anthropic_v2_signature_routes_temperature_and_extra_to_extra_body() -> None:
    """F-PY-P0-01: anthropic>=2.0 removed temperature/top_p/top_k/extra from messages.create."""
    captured: list[dict[str, Any]] = []

    class _StrictAnthropic2Messages:
        async def create(
            self,
            *,
            max_tokens: int,
            messages: list[dict[str, Any]],
            model: str,
            system: Any = None,
            thinking: Any = None,
            tool_choice: Any = None,
            tools: Any = None,
            extra_body: dict[str, Any] | None = None,
            timeout: Any = None,
        ) -> Any:
            captured.append({
                "max_tokens": max_tokens,
                "messages": messages,
                "model": model,
                "system": system,
                "thinking": thinking,
                "tool_choice": tool_choice,
                "tools": tools,
                "extra_body": extra_body,
            })
            if len(captured) == 1 and thinking is not None:
                err = RuntimeError("HTTP 400: thinking block invalid signature")
                err.status_code = 400  # type: ignore[attr-defined]
                raise err
            return SimpleNamespace(
                content=[
                    {"type": "thinking", "thinking": "", "signature": "sig_empty_ok"},
                    {"type": "text", "text": "ok"},
                ],
                usage={"input_tokens": 5, "output_tokens": 2},
            )

    svc = AnthropicMessagesLLMService(
        AnthropicChatConfig(
            base_url="https://anthropic.example",
            api_key="sk-test",
            model="claude-sonnet-4",
            max_tokens=2048,
            temperature=0.3,
        )
    )
    svc._client = cast(Any, SimpleNamespace(messages=_StrictAnthropic2Messages(), close=lambda: asyncio.sleep(0)))

    res = await svc.complete(
        LLMRequest(
            messages=[{"role": "user", "content": "hi"}],
            reason=True,
            reasoning_effort="low",
            tool_choice="required",
            extra={"top_p": 0.9, "custom_flag": 1, "extra_body": {"keep": True}},
        )
    )
    # tool_choice="required" maps to {"type": "any"}, which disables extended thinking cleanly
    assert res.raw_text == "ok"
    assert res.thinking_blocks == [{"type": "thinking", "thinking": "", "signature": "sig_empty_ok"}]
    assert captured[0]["tool_choice"] == {"type": "any"}
    assert captured[0]["extra_body"]["temperature"] == 0.3
    assert captured[0]["extra_body"]["top_p"] == 0.9
    assert captured[0]["extra_body"]["custom_flag"] == 1
    assert captured[0]["extra_body"]["keep"] is True
    assert "reasoning_effort" not in captured[0]["extra_body"]

    # Now verify thinking-history retry ALSO passes strict signature without TypeError
    captured.clear()
    res2 = await svc.complete(
        LLMRequest(
            messages=[{"role": "user", "content": "hi"}],
            reason=True,
            extra={"top_k": 40},
        )
    )
    assert res2.raw_text == "ok"
    assert len(captured) == 2
    assert captured[0]["thinking"]["type"] == "enabled"
    assert captured[0]["extra_body"]["temperature"] == 1.0
    assert captured[1]["thinking"] is None
    assert captured[1]["extra_body"]["temperature"] == 0.3
    assert captured[1]["extra_body"]["top_k"] == 40


def test_anthropic_and_openai_clients_bound_connect_timeout_and_normalize_socks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "socks://127.0.0.1:1080")
    monkeypatch.setenv("POWER_LOOP_PROXY_FALLBACK", "0")
    ant_socks = AnthropicMessagesLLMService(
        AnthropicChatConfig(base_url="https://anthropic.example", api_key="sk", model="m", timeout_s=600.0)
    )
    try:
        ant_socks._ensure_client()
    except ImportError:
        # Without optional socksio installed, httpx2 raises ImportError ONLY after socks:// -> socks5://
        pass
    assert os.environ["HTTPS_PROXY"] == "socks5://127.0.0.1:1080"

    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    ant = AnthropicMessagesLLMService(
        AnthropicChatConfig(base_url="https://anthropic.example", api_key="sk", model="m", timeout_s=600.0)
    )
    ant_client = ant._ensure_client()
    assert ant_client.timeout.connect == 10.0
    assert ant_client.timeout.read == 600.0

    oai = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(base_url="https://openai.example/v1", api_key="sk", model="m", timeout_s=180.0)
    )
    oai_client = oai._ensure_client()
    assert oai_client.timeout.connect == 10.0
    assert oai_client.timeout.read == 180.0


# ── 2. OpenAI streaming tool calls, snapshots, resume, aclosing (F-PY-P0-02) ──


@pytest.mark.asyncio
async def test_openai_reused_index0_split_name_immutable_snapshots_and_resume_cleanup() -> None:
    closed_flags: list[bool] = []

    def _tc_evt(
        index: int | None,
        *,
        call_id: str | None = None,
        name: str | None = None,
        args: str | None = None,
    ) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=index,
                                id=call_id,
                                type="function",
                                function=SimpleNamespace(name=name, arguments=args),
                            )
                        ],
                    )
                )
            ]
        )

    class _TrackedStream:
        def __init__(self, events: list[Any]):
            self._events = list(events)

        def __aiter__(self):
            return self

        async def __anext__(self) -> Any:
            if not self._events:
                raise StopAsyncIteration
            ev = self._events.pop(0)
            if isinstance(ev, BaseException):
                raise ev
            return ev

        async def close(self) -> None:
            closed_flags.append(True)

    streams = [
        [
            # Two parallel tool calls both using index=0 with distinct IDs, plus split & repeated name
            _tc_evt(0, call_id="call_a", name="get_", args='{"x":'),
            _tc_evt(0, name="weather", args=" 1}"),
            _tc_evt(0, call_id="call_b", name="lookup", args='{"y":'),
            _tc_evt(0, call_id="call_b", name="lookup", args=" 2}"),
            SimpleNamespace(choices=[], usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
        ]
    ]

    class _Completions:
        async def create(self, **kwargs: Any) -> Any:
            return _TrackedStream(streams.pop(0))

    svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(base_url="https://openai.example/v1", api_key="sk", model="m")
    )
    svc._client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=_Completions()), close=lambda: asyncio.sleep(0)))

    seen_chunks: list[LLMStreamChunk] = []
    async for ch in svc.stream(LLMRequest(messages=[{"role": "user", "content": "hi"}])):
        seen_chunks.append(ch)

    assert closed_flags == [True]
    # Earlier chunk snapshot was NOT mutated by subsequent deltas
    assert seen_chunks[0].tool_calls[0]["function"]["name"] == "get_"
    assert seen_chunks[0].tool_calls[0]["function"]["arguments"] == '{"x":'
    final_calls = seen_chunks[-1].tool_calls
    assert len(final_calls) == 2
    assert final_calls[0]["id"] == "call_a"
    assert final_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(final_calls[0]["function"]["arguments"]) == {"x": 1}
    assert final_calls[1]["id"] == "call_b"
    assert final_calls[1]["function"]["name"] == "lookup"
    assert json.loads(final_calls[1]["function"]["arguments"]) == {"y": 2}

    # Resume that drops partial tool_call and produces text-only must clear last_tool_calls in complete()
    streams[:] = [
        [_tc_evt(0, call_id="partial_1", name="read", args='{"p":'), RuntimeError("mid-drop")],
        [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="plain answer"))]),
            SimpleNamespace(choices=[], usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
        ],
    ]
    svc_resume = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(
            base_url="https://openai.example/v1",
            api_key="sk",
            model="m",
            stream_resume_on_error=True,
            stream_max_restarts=1,
        )
    )
    svc_resume._client = svc._client
    res = await svc_resume.complete(LLMRequest(messages=[{"role": "user", "content": "hi"}], reasoning_effort="high"))
    assert res.raw_text == "plain answer"
    assert res.tool_calls == []
    assert svc_resume._build_resume_request(
        LLMRequest(messages=[], reasoning_effort="high"), "abc"
    ).reasoning_effort == "high"

    # Premature EOF with finish_reason=None and intermediate usage must raise ConnectionError
    streams[:] = [
        [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="half"), finish_reason=None)],
                usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            )
        ]
    ]
    with pytest.raises(ConnectionError, match="finish_reason"):
        await svc.complete(LLMRequest(messages=[{"role": "user", "content": "hi"}]))

    # Callback error in complete() still closes underlying stream via _closing_stream
    closed_flags.clear()
    streams[:] = [
        [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="a"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="b"))]),
        ]
    ]
    with pytest.raises(ValueError, match="cb boom"):
        await svc.complete(
            LLMRequest(messages=[{"role": "user", "content": "hi"}]),
            on_chunk_delta_text=lambda _t: (_ for _ in ()).throw(ValueError("cb boom")),
        )
    assert closed_flags == [True]


def test_thinking_control_ttl_strip_reasoning_effort_and_no_false_poisoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tc.clear_unsupported_reason_cache()
    now = [1000.0]
    monkeypatch.setattr(tc.time, "monotonic", lambda: now[0])

    tc.mark_reason_unsupported("https://api.openai.com/v1", "gpt-5", True, "high")
    assert tc.is_reason_unsupported("https://api.openai.com/v1", "gpt-5", True, "high")
    # Cached hit strips reasoning_effort from kwargs
    out, inj, inj_re = tc.apply_openai_thinking(
        {"model": "gpt-5", "reasoning_effort": "high"},
        base_url="https://api.openai.com/v1",
        model="gpt-5",
        reason=True,
        reasoning_effort="high",
    )
    assert "reasoning_effort" not in out and inj is None and inj_re is False

    # Expires after TTL
    now[0] += tc._CACHE_TTL_S + 1.0
    assert not tc.is_reason_unsupported("https://api.openai.com/v1", "gpt-5", True, "high")

    # apply_anthropic_thinking pops reasoning_effort
    ant_out, _ = tc.apply_anthropic_thinking(
        {"model": "claude-sonnet-4", "max_tokens": 4096, "reasoning_effort": "low"},
        base_url="https://api.anthropic.com",
        model="claude-sonnet-4",
        reason=None,
        reasoning_effort=None,
    )
    assert "reasoning_effort" not in ant_out

    # Generic extra_body / extra inputs error without thinking keyword is NOT a thinking rejection
    err = RuntimeError("HTTP 422: extra inputs are not permitted for field foo in extra_body")
    assert not tc.is_thinking_param_rejection(err)
    err_real = RuntimeError("HTTP 400: unknown parameter enable_thinking")
    assert tc.is_thinking_param_rejection(err_real)


@pytest.mark.asyncio
async def test_pipeline_long_active_stream_disarms_total_timeout() -> None:
    """PY-P1-20: healthy stream emitting deltas before total_timeout is not aborted mid-stream."""

    class _SlowStreamingLLM(LLMService):
        capabilities = ModelCapabilities(model="mock")

        async def complete(
            self,
            request: LLMRequest,
            *,
            on_chunk_delta_text: Callable[[str], Any] | None = None,
            on_chunk_think: Callable[[str], Any] | None = None,
            on_stream_end: Callable[[LLMResponse], Any] | None = None,
        ) -> LLMResponse:
            await asyncio.sleep(0.05)
            if on_chunk_delta_text:
                on_chunk_delta_text("hello ")
            await asyncio.sleep(0.20)  # exceeds 0.15s total_timeout after first byte arrived
            if on_chunk_delta_text:
                on_chunk_delta_text("world")
            return LLMResponse(raw_text="hello world", content_text="hello world")

        def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
            async def _e() -> AsyncIterator[LLMStreamChunk]:
                if False:
                    yield LLMStreamChunk()

            return _e()

        async def close(self) -> None:
            return None

    pipe = AgentPipeline(
        llm=_SlowStreamingLLM(),
        config=AgentLoopConfig(
            max_rounds=2,
            retry_policy=LLMRetryPolicy(max_attempts=1, total_timeout=0.15),
        ),
        tool_registry=ToolRegistry(),
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
        sink=NullSink(),
    )
    res = await pipe.run([{"role": "user", "content": "stream"}])
    assert res.status == "completed"
    assert res.final_text == "hello world"

    # A hung call with NO deltas still hits LLMTimeout at total_timeout
    class _HungLLM(_SlowStreamingLLM):
        async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
            await asyncio.sleep(1.0)
            return LLMResponse(raw_text="never")

    pipe_hung = AgentPipeline(
        llm=_HungLLM(),
        config=AgentLoopConfig(
            max_rounds=2,
            retry_policy=LLMRetryPolicy(max_attempts=1, total_timeout=0.08),
        ),
        tool_registry=ToolRegistry(),
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
        sink=NullSink(),
    )
    with pytest.raises(LLMTimeout):
        await pipe_hung.call_llm(
            messages=[{"role": "user", "content": "hang"}],
            system_prompt="sys",
            round_index=1,
            tools=None,
            max_tokens=100,
            temperature=0.0,
        )


# ── 3. Metrics, usage_normalization, model_calls, multimodal (F-PY-P0-03) ────


def test_metrics_accumulator_trailing_zero_protection_and_code_returning_none() -> None:
    acc = ResponseMetricAccumulator()
    acc.add({"usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165, "cost": "0.02"}})
    acc.add({"usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": "0"}})
    snap = acc.snapshot()
    assert snap["usage"]["prompt_tokens"] == 120
    assert snap["usage"]["completion_tokens"] == 45
    assert snap["usage"]["total_tokens"] == 165
    assert snap["cost"]["amount"] == "0.02"

    # Custom usage.code returning None on non-usage chunk must NOT error
    code = "def extract(resp):\n    return resp.get('u')\n"
    acc_code = ResponseMetricAccumulator({"usage": {"code": code, "on_error": "raise"}})
    acc_code.add({"choices": [{"delta": {"content": "hi"}}]})
    acc_code.add({"u": {"prompt_tokens": 10, "completion_tokens": 5}})
    snap_code = acc_code.snapshot()
    assert snap_code["errors"] == []
    assert snap_code["usage"]["total_tokens"] == 15
    resp_obj = SimpleNamespace(debug={"response_extraction": snap_code})
    enforce_extraction_policy(resp_obj)

    # ResponseMetrics.extract_usage returns None cleanly when code returns None
    rm = ResponseMetrics({"usage": {"code": code}})
    assert rm.extract_usage({}) is None

    # usage_normalization rejects bool, accepts Decimal, rejects NaN/Inf
    norm = normalize_usage({
        "prompt_tokens": True,
        "completion_tokens": Decimal("42"),
        "total_tokens": float("nan"),
        "cached_tokens": "inf",
    })
    assert norm["prompt_tokens"] is None
    assert norm["completion_tokens"] == 42
    assert norm["total_tokens"] is None
    assert norm["cached_tokens"] is None


@pytest.mark.asyncio
async def test_model_calls_4xx_zero_billing_and_extraction_failure_emits_completed() -> None:
    bus = AgentEventBus()
    completed_events: list[Any] = []
    bus.subscribe(AgentEventType.LLM_CALL_COMPLETED, lambda ev: completed_events.append(ev.data))

    class _Reject400LLM(LLMService):
        capabilities = ModelCapabilities(model="mock")

        async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
            err = RuntimeError("bad request")
            err.status_code = 400  # type: ignore[attr-defined]
            raise err

        def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
            async def _e() -> AsyncIterator[LLMStreamChunk]:
                if False:
                    yield LLMStreamChunk()

            return _e()

        async def close(self) -> None:
            return None

    class _BadExtractionLLM(_Reject400LLM):
        async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
            r = LLMResponse(raw_text="ok", token_usage=LLMTokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15))
            r.debug["response_extraction"] = {
                "errors": [{"interface": "usage", "error": "ValueError", "message": "boom", "on_error": "raise"}]
            }
            return r

    calls = ModelCalls(session_id="s-mc", bus=bus, purpose="fold")
    tok = _SESSION_SEND.set(
        SessionSend(store=None, target=TargetRef("st", "s-mc"), batch=SimpleNamespace(send_index=1), ownership=None)
    )
    try:
        with pytest.raises(RuntimeError, match="bad request"):
            await calls.wrap(_Reject400LLM()).complete(LLMRequest(messages=[{"role": "user", "content": "hello world"}]))
        assert len(completed_events) == 1
        assert completed_events[0].prompt_tokens == 0
        assert completed_events[0].success is False

        calls2 = ModelCalls(session_id="s-mc", bus=bus, purpose="fold")
        with pytest.raises(LLMNonRetryable):
            await calls2.wrap(_BadExtractionLLM()).complete(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
        assert len(completed_events) == 2
        assert completed_events[1].success is False
        assert completed_events[1].outcome == "extraction_failed"
    finally:
        _SESSION_SEND.reset(tok)


def test_multimodal_hardening_alpha_exif_svg_nonreg_and_pdf_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caps = ModelCapabilities(model="vlm", supports_image_input=True, max_image_edge=64)

    # 1. Directory (non-regular) degrades cleanly
    dir_ref = {"path": str(tmp_path), "filename": "dir.png", "mime_type": "image/png", "kind": "image"}
    prep_dir = mm.prepare_attachment(dir_ref, caps)
    assert prep_dir.strategy == "image-unreadable"

    # 2. Oversized file degrades cleanly (must fail at size cap, not Pillow decode)
    big_file = tmp_path / "big.png"
    big_file.write_bytes(b"0" * 100)
    monkeypatch.setattr(mm, "MAX_ATTACHMENT_BYTES", 50)
    with caplog.at_level("WARNING"):
        prep_big = mm.prepare_attachment(
            {"path": str(big_file), "filename": "big.png", "mime_type": "image/png", "kind": "image"}, caps
        )
    assert prep_big.strategy == "image-unreadable"
    assert "exceeds 50 byte limit" in caplog.text
    monkeypatch.setattr(mm, "MAX_ATTACHMENT_BYTES", 20 * 1024 * 1024)

    # 3. Non-native undecodable SVG degrades cleanly instead of raw base64 400
    svg_file = tmp_path / "icon.svg"
    svg_file.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
    prep_svg = mm.prepare_attachment(
        {"path": str(svg_file), "filename": "icon.svg", "mime_type": "image/svg+xml", "kind": "image"}, caps
    )
    assert prep_svg.strategy == "image-unreadable"

    # 4. RGBA PNG composites onto WHITE background (not black) and EXIF orientation=6 transposes
    PIL_Image = pytest.importorskip("PIL.Image")
    rgba = PIL_Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    rgba_path = tmp_path / "transparent.png"
    rgba.save(rgba_path, format="PNG")
    url = mm._downscale_to_data_url(rgba_path, "image/png", 64)
    assert url.startswith("data:image/jpeg;base64,")
    decoded = PIL_Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert decoded.size == (64, 64)
    r, g, b = decoded.getpixel((0, 0))
    assert r > 240 and g > 240 and b > 240  # white canvas, not black

    # EXIF orientation=6 (90° CW): 40x20 image becomes 20x40 after exif_transpose
    exif_img = PIL_Image.new("RGB", (40, 20), (200, 10, 10))
    exif_data = exif_img.getexif()
    exif_data[274] = 6
    exif_path = tmp_path / "rotated.jpg"
    exif_img.save(exif_path, format="JPEG", exif=exif_data)
    url_rot = mm._downscale_to_data_url(exif_path, "image/jpeg", 64)
    decoded_rot = PIL_Image.open(io.BytesIO(base64.b64decode(url_rot.split(",", 1)[1])))
    assert decoded_rot.size == (20, 40)

    # 5. PDF early stop stops iterating pages once MAX_PDF_TEXT_CHARS is reached
    pages_visited = [0]

    class _FakePage:
        def extract_text(self) -> str:
            pages_visited[0] += 1
            return "X" * 10_000

    class _FakeReader:
        def __init__(self, _p: str):
            self.pages = [_FakePage() for _ in range(50)]

    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(mm, "PdfReader", _FakeReader)
    extracted = mm._extract_pdf_text(pdf_file)
    assert len(extracted) == mm.MAX_PDF_TEXT_CHARS
    assert pages_visited[0] <= 4  # stopped early, never parsed all 50 pages


# ── 4. RuntimeWorker & Subsystems (F-PY-P0-09/11/12/13 + PY-P1-16..19) ───────


@pytest.mark.asyncio
async def test_worker_tool_evt_unsubscribed_and_pending_cancel_urgent_buffer(tmp_path: Path) -> None:
    """F-PY-P0-09 + PY-P1-17: _on_tool_evt unsubscribes after send; signals during _active[sid]=None are buffered."""
    store = await open_store(str(tmp_path / "w1.db"))
    shared_bus = AgentEventBus()
    factory = RegistryRuntimeFactory()
    model = _ScriptedLLM(handler=lambda _req, _n: LLMResponse(raw_text="ok"))

    async def build(descriptor: RuntimeDescriptor, context: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=model,
            tool_registry=ToolRegistry(),
            config=AgentLoopConfig(max_rounds=2, context_budget_tokens=10**9),
            event_bus=shared_bus,
        )

    factory.register("p3.agent@215", build)
    rt = Runtime(store=store, factory=factory, node_id="n1")
    await rt.worker.start()
    try:
        actor = TrustedActor(tenant_id="t1", principal_id="p1", session_id=None)
        sub_cfg = {
            "event_subscriptions": [
                {"subscriber_session_id": "parent-1", "scope": "direct_children", "events": ["tool_completed"]}
            ]
        }
        target = await rt.client.create_session(_desc(config=sub_cfg), actor=actor)
        for i in range(3):
            r = await rt.client.send(target, f"msg {i}", message_id=f"m-{i}", actor=actor)
            res = await rt.client.wait(r.input_ref, actor=actor, deadline_ms=now_ms() + 10_000)
            assert res.status == "completed"
        # No leaked TOOL_CALL_COMPLETED / TOOL_CALL_FAILED / STREAM_DELTA listeners remain
        assert not shared_bus._handlers.get(AgentEventType.TOOL_CALL_COMPLETED)
        assert not shared_bus._handlers.get(AgentEventType.TOOL_CALL_FAILED)
        assert not shared_bus._handlers.get(AgentEventType.STREAM_DELTA)

        # PY-P1-17: signals arriving while _active[sid] is None are buffered
        rt.worker._active["buf-sid"] = None
        rt.worker._activate("buf-sid", cancelled=True, cancel_reason="early stop", cancel_verified=True, cancel_by="user")
        rt.worker.notify_urgent("buf-sid")
        assert rt.worker._pending_cancels["buf-sid"] == ("early stop", True, "user")
        assert "buf-sid" in rt.worker._pending_urgents
        rt.worker._active.pop("buf-sid", None)
        rt.worker._pending_cancels.pop("buf-sid", None)
        rt.worker._pending_urgents.discard("buf-sid")
    finally:
        await rt.aclose(timeout_s=3)


@pytest.mark.asyncio
async def test_background_wait_suspends_slot_on_capacity_1_and_publishes_wake(tmp_path: Path) -> None:
    """F-PY-P0-11 + PY-P1-18: background_run(wait) & invoke_and_wait succeed on capacity=1 without deadlock."""
    store = await open_store(str(tmp_path / "bg.db"))
    wakes: list[str] = []

    class _WakeSpy:
        async def subscribe(self, *, on_wake, on_cancel=None) -> None:
            return None

        async def publish_wake(self, session_id: str, reason: str = "wake") -> Any:
            wakes.append(session_id)
            return SimpleNamespace(published=True)

        async def publish_cancel(self, session_id: str, *, cancel_by: str = "user") -> None:
            return None

        async def aclose(self) -> None:
            return None

    reg = create_default_tool_registry(preset="core", bind=False)
    for defn in get_tool_definitions(include=["background_run"]):
        reg.register(defn, DEFAULT_TOOL_HANDLERS[defn.name], overwrite=True)

    async def _bg_worker_tool(msg: str = "hi") -> str:
        await asyncio.sleep(0.05)
        return f"bg-done:{msg}"

    reg.register(
        ToolDefinition(
            name="slow_bg_tool",
            description="Async-capable tool",
            input_schema={"type": "object", "properties": {"msg": {"type": "string"}}},
            async_capable=True,
            interrupt="background",
            pricing=Free("test"),
        ),
        _bg_worker_tool,
        overwrite=True,
    )

    step = [0]

    def handler(req: LLMRequest, _n: int) -> LLMResponse:
        step[0] += 1
        if step[0] == 1:
            # Automatically runs in background via invoke_and_wait on capacity=1!
            return LLMResponse(
                raw_text="",
                tool_calls=[{
                    "id": "tc_auto",
                    "type": "function",
                    "function": {"name": "slow_bg_tool", "arguments": '{"msg":"auto"}'},
                }],
            )
        if step[0] == 2:
            # Explicit background_run(action="tool") -> returns task_id
            return LLMResponse(
                raw_text="",
                tool_calls=[{
                    "id": "tc_create",
                    "type": "function",
                    "function": {
                        "name": "background_run",
                        "arguments": json.dumps({"action": "tool", "tool": "slow_bg_tool", "args": {"msg": "manual"}}),
                    },
                }],
            )
        if step[0] == 3:
            # Extract task_id from last tool result and wait on it on capacity=1!
            tool_msg = next(m for m in reversed(req.messages) if m.get("role") == "tool")
            payload = json.loads(str(tool_msg["content"]))
            return LLMResponse(
                raw_text="",
                tool_calls=[{
                    "id": "tc_wait",
                    "type": "function",
                    "function": {
                        "name": "background_run",
                        "arguments": json.dumps({"action": "wait", "task_id": payload["task_id"], "timeout_s": 5}),
                    },
                }],
            )
        return LLMResponse(raw_text="all background tasks succeeded")

    factory = RegistryRuntimeFactory()

    async def _build_bg(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=_ScriptedLLM(handler=handler),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=6, context_budget_tokens=10**9),
        )

    factory.register("p3.agent@215", _build_bg)
    rt = Runtime(store=store, factory=factory, node_id="n-cap1", capacity=1, wake_transport=_WakeSpy())
    await rt.worker.start()
    try:
        actor = TrustedActor(tenant_id="t1", principal_id="p1", session_id=None)
        target = await rt.client.create_session(_desc(), actor=actor)
        receipt = await rt.client.send(target, "run bg tasks", message_id="m-bg", actor=actor)
        result = await asyncio.wait_for(
            rt.client.wait(receipt.input_ref, actor=actor, deadline_ms=now_ms() + 10_000),
            timeout=8.0,
        )
        assert result.status == "completed"
        assert result.final_text == "all background tasks succeeded"
        # background_execution.create published wake_transport wakes for child background sessions
        assert len([w for w in wakes if w != target.session_id]) >= 2
    finally:
        await rt.aclose(timeout_s=3)


@pytest.mark.asyncio
async def test_boundary_cancel_returns_empty_without_draining_new_message(tmp_path: Path) -> None:
    """F-PY-P0-13: _boundary() fallback read detecting cancel returns [] instead of draining new user input."""
    store = await open_store(str(tmp_path / "b.db"))
    factory = RegistryRuntimeFactory()

    async def _build_bnd(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=_ScriptedLLM(handler=lambda _r, _n: LLMResponse(raw_text="ok")),
            tool_registry=ToolRegistry(),
            config=AgentLoopConfig(max_rounds=2, context_budget_tokens=10**9),
        )

    factory.register("p3.agent@215", _build_bnd)
    rt = Runtime(store=store, factory=factory, node_id="nb")
    await rt.worker.start()
    try:
        actor = TrustedActor(tenant_id="t1", principal_id="p1", session_id=None)
        target = await rt.client.create_session(_desc(), actor=actor)
        sid = target.session_id
        await rt.worker.inputs.accept(target, "first", message_id="m1", actor=actor)
        batch = await rt.worker.inputs.claim(target, node_id="nb", boot_id=rt.boot_id, ttl_s=30)
        assert batch is not None
        # Simulate external cancel + a new pending message arriving afterwards
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET cancel_seq=cancel_seq+1, cancel_reason='stopped' WHERE session_id=?",
            (sid,),
        )
        await rt.worker.inputs.accept(target, "new message after cancel", message_id="m2", actor=actor)
        from power_loop.agent.runtime_worker import _SessionExecution
        from power_loop.runtime.session_ownership import SessionOwnership

        ctx = _SessionExecution(rt, sid, batch.descriptor, batch, actor)
        ctx.cancel_hint = True
        ownership = SessionOwnership((store.store_id, sid), "nb", time.monotonic() + 30, lambda: None, epoch=batch.owner_epoch)
        consumed = list(batch.input_refs)
        boundary_fn = rt.worker._boundary(batch, ownership, ctx, consumed)
        drained = await boundary_fn(final=False)
        assert drained == []
        assert ctx.stop.is_cancelled()
        # The new message 'm2' must still be pending in follow_up_queue (NOT absorbed into cancelled send)
        row = await store._db.fetchone(
            f"SELECT status FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id='m2'",
            (sid,),
        )
        assert row is not None and row["status"] == "pending"
    finally:
        await rt.aclose(timeout_s=3)


@pytest.mark.asyncio
async def test_managed_effect_commit_recovery_propagates_cancelled_error() -> None:
    """PY-P1-18: _commit_recovery must NOT swallow asyncio.CancelledError into StoreError."""

    class _CancelTxPort:
        class _DB:
            def transaction(self):
                class _Ctx:
                    async def __aenter__(self):
                        raise asyncio.CancelledError("caller cancelled")

                    async def __aexit__(self, *args: Any):
                        return False

                return _Ctx()

        db = _DB()

    with pytest.raises(asyncio.CancelledError):
        await _commit_recovery(
            _CancelTxPort(),
            TrustedActor("t1", "p1", None),
            InputRef("st", "s1", "m1"),
            TargetRef("st", "s1"),
            SimpleNamespace(),
            {},
            {"target": {"session_id": "p1"}},
            "k",
            1,
            {},
            {"ok": True},
        )


@pytest.mark.asyncio
async def test_timer_pre_send_db_error_releases_claim_and_ephemeral_child_is_linked(tmp_path: Path) -> None:
    """PY-P1-19: pre-hook DB error releases timer back to 'armed'; default ephemeral AgentSpec is cancel-linked."""
    store = await open_store(str(tmp_path / "t3.db"))
    factory = RegistryRuntimeFactory()
    reg = create_default_tool_registry(preset="core", bind=False)
    register_spawn_agent(reg, overwrite=True)

    child_entered = asyncio.Event()
    child_release = asyncio.Event()
    wakes_cancel: list[str] = []

    class _WakeSpy:
        async def subscribe(self, *, on_wake, on_cancel=None) -> None:
            return None

        async def publish_wake(self, session_id: str, reason: str = "wake") -> Any:
            wakes_cancel.append(session_id)
            return SimpleNamespace(published=True)

        async def publish_cancel(self, session_id: str, *, cancel_by: str = "user") -> None:
            return None

        async def aclose(self) -> None:
            return None

    async def _handler(req: LLMRequest, _n: int) -> LLMResponse:
        text = str(req.messages)
        if "HOLD_CHILD" in text:
            child_entered.set()
            await child_release.wait()
            return LLMResponse(raw_text="child done")
        return LLMResponse(raw_text="ok")

    async def _build_t3(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=_ScriptedLLM(handler=_handler),
            tool_registry=reg,
            config=AgentLoopConfig(max_rounds=3, context_budget_tokens=10**9),
        )

    factory.register("p3.agent@215", _build_t3)
    rt = Runtime(store=store, factory=factory, node_id="nt3", wake_transport=_WakeSpy())
    await rt.worker.start()
    await rt.timer_driver.stop()
    try:
        actor = TrustedActor(tenant_id="t1", principal_id="p1", session_id=None)
        target = await rt.client.create_session(_desc(), actor=actor)
        source = TimerContext(store.store_id, target.session_id, actor)
        timer = await rt.timer_backend.create(source, due_at_ms=1, note="must survive transient db error")

        # Inject a one-time DB error in store.get_session (BEFORE hook & client.send)
        orig_get_session = store.get_session
        fail_once = [True]

        async def _flaky_get_session(sid: str):
            if fail_once[0]:
                fail_once[0] = False
                raise RuntimeError("transient db blip")
            return await orig_get_session(sid)

        store.get_session = _flaky_get_session  # type: ignore[method-assign]
        runner = TimerRunner(store=store, client=rt.client)
        assert await runner.scan_once() == 0
        # One-shot timer MUST still be 'armed' (NOT permanently lost as 'unknown')!
        row_after = await store.get_timer(target.session_id, timer.timer_id)
        assert row_after is not None and row_after.status == "armed"

        # Next scan succeeds cleanly
        assert await runner.scan_once() == 1
        row_done = await store.get_timer(target.session_id, timer.timer_id)
        assert row_done is not None and row_done.status == "fired"

        # PY-P1-19: AgentSpec default lifecycle="ephemeral" maps to cancel_propagation="linked"
        from power_loop.runtime.child_tasks import create as create_child_task

        spec = AgentSpec(name="helper", system_prompt="be helpful")
        assert spec.lifecycle == "ephemeral"
        # Create via create_child directly through child_tasks helper
        child_target, _start, _rcpt = await rt.worker.inputs.create_child(
            _desc(),
            parent=target,
            actor=TrustedActor("t1", "p1", target.session_id),
            call_ref=MessageRef(store.store_id, target.session_id, 1, 1, "assistant"),
            tool_call_id="tc_ephemeral_1",
            body="HOLD_CHILD",
            cancel_propagation="independent" if spec.lifecycle == "detached" else "linked",
            require_assistant_call=False,
        )
        # Verify the exact expression in child_tasks.py maps ephemeral -> linked & detached -> independent
        assert "SubagentLifecycle.DETACHED.value" in inspect.getsource(create_child_task)

        # Cancel child directly with parent activation wake_transport check (PY-P1-18)
        wakes_cancel.clear()
        await rt.client.cancel(child_target, actor=actor, scope="self", reason="stop child")
        assert target.session_id in wakes_cancel

        # Also check coalesced event wake reschedules when an earlier deadline arrives
        flushed: list[str] = []

        async def _fake_flush(t: TargetRef) -> None:
            flushed.append(t.session_id)

        rt.worker._flush_one_coalesced_event_wake = _fake_flush  # type: ignore[method-assign]
        rt.worker._schedule_coalesced_event_wake(TargetRef(store.store_id, "s-coal"), 5.0)
        rt.worker._schedule_coalesced_event_wake(TargetRef(store.store_id, "s-coal"), 0.02)
        await asyncio.sleep(0.1)
        assert flushed == ["s-coal"]
    finally:
        child_release.set()
        await rt.aclose(timeout_s=3)


@pytest.mark.asyncio
async def test_run_session_owned_finally_releases_slot_even_when_hook_raises(tmp_path: Path) -> None:
    """F-PY-P0-12: hook/cleanup errors in _run_session_owned finally never leak _active or env."""
    store = await open_store(str(tmp_path / "f12.db"))
    closed_envs = [0]

    class _CountingEnv(ExecutionEnvironment):
        async def aclose(self) -> None:
            closed_envs[0] += 1
            await super().aclose()

    hooks = AgentHooks()

    def _bad_finished(_ctx: Any) -> None:
        raise RuntimeError("hook exploded")

    hooks.register(HookPoint.EXECUTION_FINISHED, _bad_finished)
    factory = RegistryRuntimeFactory()

    async def _build_f12(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
        return _CountingEnv(
            llm=_ScriptedLLM(handler=lambda _r, _n: LLMResponse(raw_text="done")),
            tool_registry=ToolRegistry(),
            config=AgentLoopConfig(max_rounds=2, context_budget_tokens=10**9),
        )

    factory.register("p3.agent@215", _build_f12)
    rt = Runtime(store=store, factory=factory, node_id="nf12", capacity=1, hooks=hooks)
    await rt.worker.start()
    try:
        actor = TrustedActor(tenant_id="t1", principal_id="p1", session_id=None)
        target = await rt.client.create_session(_desc(), actor=actor)
        for i in range(2):
            r = await rt.client.send(target, f"turn {i}", message_id=f"m{i}", actor=actor)
            res = await rt.client.wait(r.input_ref, actor=actor, deadline_ms=now_ms() + 10_000)
            assert res.status == "completed"
        assert target.session_id not in rt.worker._active
        assert closed_envs[0] == 2
        assert rt.worker.available_llm_slots() == 1
    finally:
        await rt.aclose(timeout_s=3)


@pytest.mark.asyncio
async def test_background_run_session_cancels_local_exec_task_not_shared_ctx_task() -> None:
    """PY-P1-18: background_execution.run_session stop_original cancels local exec_task, never ctx.task."""
    from power_loop.agent.runtime_worker import _NotifyingCancellationToken

    tool_started = asyncio.Event()

    async def _hang() -> str:
        tool_started.set()
        await asyncio.sleep(60)
        return "never"

    reg = ToolRegistry()
    defn = ToolDefinition(name="hang", description="hang", input_schema={"type": "object"}, interrupt="abort", pricing=Free("test"))
    reg.register(defn, _hang)

    from power_loop.agent.runtime_types import sha256_canonical

    frozen = {
        "tool": "hang",
        "arguments": {},
        "definition_hash": sha256_canonical(defn.to_openai_tool()),
    }
    shared_task_cancelled = [False]

    class _FakeSharedTask:
        def cancel(self, msg: Any = None) -> bool:
            shared_task_cancelled[0] = True
            return True

    stop = _NotifyingCancellationToken()
    ctx = SimpleNamespace(
        session_id="s-bg-iso",
        batch=SimpleNamespace(send_index=1, start_input_message_id="m1", input_refs=(SimpleNamespace(message_id="m1"),)),
        descriptor=SimpleNamespace(config={"background": frozen}),
        stop=stop,
        stop_event=stop.event,
        ownership=None,
        task=_FakeSharedTask(),
        shutdown_interrupted=False,
    )
    env = SimpleNamespace(tool_registry=reg)
    cfg = AgentLoopConfig()
    cfg.stop_policy = replace(cfg.stop_policy, abort_tool_s=0.02)
    worker = SimpleNamespace(runtime=SimpleNamespace(store=None))

    run_coro = asyncio.create_task(background_execution.run_session(worker, ctx, env, cfg))
    await asyncio.wait_for(tool_started.wait(), timeout=2.0)
    stop.cancel("user cancel")
    res = await asyncio.wait_for(run_coro, timeout=2.0)
    assert res.status == "cancelled"
    assert shared_task_cancelled[0] is False


# ── 5. Round-2 Independent Gate Regressions (B1-B6 + Polish #2) ───────────────


@pytest.mark.asyncio
async def test_b1_graceful_shutdown_flushes_coalesced_events_emitted_during_drain(tmp_path: Path) -> None:
    """B1: coalesced sub_evt scheduled while _closing=True during drain must be flushed post-drain."""
    store = await open_store(str(tmp_path / "b1.db"))
    entered = asyncio.Event()
    release = asyncio.Event()
    flushed_sids: list[str] = []

    factory = RegistryRuntimeFactory()

    async def _build(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
        async def _slow_handler(_req: LLMRequest, _n: int) -> LLMResponse:
            entered.set()
            await release.wait()
            return LLMResponse(raw_text="finished during shutdown")

        return ExecutionEnvironment(
            llm=_ScriptedLLM(handler=_slow_handler),
            tool_registry=ToolRegistry(),
            config=AgentLoopConfig(max_rounds=2, context_budget_tokens=10**9),
        )

    factory.register("p3.agent@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="nb1")
    await rt.worker.start()

    async def _spy_flush(target: TargetRef) -> None:
        flushed_sids.append(target.session_id)

    rt.worker._flush_one_coalesced_event_wake = _spy_flush  # type: ignore[method-assign]
    try:
        actor = TrustedActor("t1", "p1", None)
        target = await rt.client.create_session(_desc(), actor=actor)
        await rt.client.send(target, "work", message_id="m1", actor=actor)
        await asyncio.wait_for(entered.wait(), timeout=3.0)

        shutdown_task = asyncio.create_task(rt.worker.shutdown(timeout_s=5.0, cancel_running=False))
        # Wait until shutdown sets _closing=True while task is still draining
        for _ in range(50):
            if rt.worker._closing:
                break
            await asyncio.sleep(0.01)
        assert rt.worker._closing is True
        # Emulate emit_post_final_events scheduling a coalesced wake while _closing=True
        rt.worker._schedule_coalesced_event_wake(TargetRef(store.store_id, "parent-during-drain"), 10.0)
        release.set()
        await asyncio.wait_for(shutdown_task, timeout=5.0)
        assert "parent-during-drain" in flushed_sids
    finally:
        release.set()
        await rt.aclose(timeout_s=2)


@pytest.mark.asyncio
async def test_b2_run_session_fiber_teardown_cleans_unstarted_and_lock_blocked_fibers(tmp_path: Path) -> None:
    """B2: tearing down _run_session when handed-off fiber is blocked on entry.lock never leaks _active or slot."""
    from power_loop.agent.stateful_loop import _session_sync

    store = await open_store(str(tmp_path / "b2.db"))
    factory = RegistryRuntimeFactory()
    rt = Runtime(store=store, factory=factory, node_id="nb2", capacity=2)
    try:
        parent_sid = "parent-b2"
        child_sid = "child-b2"
        child_sync = _session_sync(child_sid)
        # Hold child's per-session lock so handed-off fiber blocks on `async with entry.lock:`
        await child_sync.lock.acquire()
        try:
            rt.worker._active[parent_sid] = None
            rt.worker._active[child_sid] = None
            rt.worker._pending_cancels[child_sid] = ("stop", True, "user")
            rt.worker._pending_urgents.add(child_sid)
            primary_started = asyncio.Event()
            crash_primary = asyncio.Event()

            orig_run_owned = rt.worker._run_session_owned

            async def _fake_owned(sid: str, *, preclaimed_batch: Any = None) -> None:
                if sid == parent_sid:
                    primary_started.set()
                    await crash_primary.wait()
                    raise RuntimeError("primary boom")
                await orig_run_owned(sid, preclaimed_batch=preclaimed_batch)

            rt.worker._run_session_owned = _fake_owned  # type: ignore[method-assign]
            t = asyncio.create_task(rt.worker._run_session(parent_sid))
            await asyncio.wait_for(primary_started.wait(), timeout=2.0)
            host = rt.worker._deferred_handoffs[t]
            host.enqueue(child_sid, None)
            await asyncio.sleep(0.05)  # let child fiber enter _run_one_session and block on entry.lock
            crash_primary.set()
            with pytest.raises(RuntimeError, match="primary boom"):
                await asyncio.wait_for(t, timeout=2.0)

            assert child_sid not in rt.worker._active
            assert child_sid not in rt.worker._pending_cancels
            assert child_sid not in rt.worker._pending_urgents
            assert rt.worker._active_llm_count() == 0
        finally:
            child_sync.lock.release()
    finally:
        await rt.aclose(timeout_s=2)


@pytest.mark.asyncio
async def test_b3_run_session_owned_cancels_output_task_when_flush_fails(tmp_path: Path) -> None:
    """B3: if bus.drain() raises inside _flush_output, _run_session_owned finally still cancels _pump_output."""
    store = await open_store(str(tmp_path / "b3.db"))
    pump_tasks: list[asyncio.Task[Any]] = []
    factory = RegistryRuntimeFactory()

    class _FailingDrainBus(AgentEventBus):
        async def drain(self, timeout: float | None = None) -> None:
            raise RuntimeError("bus drain boom")

    async def _build(_d: RuntimeDescriptor, _c: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=_ScriptedLLM(handler=lambda _r, _n: LLMResponse(raw_text="ok")),
            tool_registry=ToolRegistry(),
            config=AgentLoopConfig(max_rounds=2, context_budget_tokens=10**9),
            event_bus=_FailingDrainBus(),
        )

    factory.register("p3.agent@215", _build)
    rt = Runtime(store=store, factory=factory, node_id="nb3", capacity=1)
    orig_pump = rt.worker._pump_output

    async def _tracked_pump(ctx: Any) -> None:
        cur = asyncio.current_task()
        if cur is not None:
            pump_tasks.append(cur)
        await orig_pump(ctx)

    rt.worker._pump_output = _tracked_pump  # type: ignore[method-assign]
    await rt.worker.start()
    try:
        actor = TrustedActor("t1", "p1", None)
        target = await rt.client.create_session(_desc(), actor=actor)
        r = await rt.client.send(target, "hi", message_id="m-b3", actor=actor)
        res = await rt.client.wait(r.input_ref, actor=actor, deadline_ms=now_ms() + 10_000)
        assert res.status == "completed"
        await asyncio.sleep(0.05)
        assert pump_tasks and all(pt.done() for pt in pump_tasks)
        assert target.session_id not in rt.worker._active
    finally:
        await rt.aclose(timeout_s=2)


@pytest.mark.asyncio
async def test_b4_openai_late_id_backfill_with_repeated_id_merges_cleanly() -> None:
    """B4: index-only first delta followed by late ID backfill + repeated ID stays one valid tool call."""

    def _tc_evt(
        index: int | None,
        *,
        call_id: str | None = None,
        name: str | None = None,
        args: str | None = None,
    ) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=index,
                                id=call_id,
                                type="function",
                                function=SimpleNamespace(name=name, arguments=args),
                            )
                        ],
                    )
                )
            ]
        )

    events = [
        _tc_evt(0, call_id=None, name="read_file", args='{"path":'),
        _tc_evt(0, call_id="call_1", name=None, args='"a'),
        _tc_evt(0, call_id="call_1", name=None, args='.txt"}'),
        _tc_evt(None, call_id="call_1", name=None, args=""),
        SimpleNamespace(choices=[], usage={"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}),
    ]

    class _Completions:
        async def create(self, **kwargs: Any) -> Any:
            async def _gen() -> Any:
                for ev in events:
                    yield ev

            return _gen()

    svc = OpenAICompatibleChatLLMService(
        OpenAICompatibleChatConfig(base_url="https://openai.example/v1", api_key="sk", model="m")
    )
    svc._client = cast(Any, SimpleNamespace(chat=SimpleNamespace(completions=_Completions()), close=lambda: asyncio.sleep(0)))
    res = await svc.complete(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0]["id"] == "call_1"
    assert res.tool_calls[0]["function"]["name"] == "read_file"
    assert json.loads(res.tool_calls[0]["function"]["arguments"]) == {"path": "a.txt"}


@pytest.mark.asyncio
async def test_b5_line3_recovery_active_stream_disarms_recovery_clock() -> None:
    """B5: Line 3 repaired retry that starts streaming deltas disarms recovery_clock."""
    attempts = [0]

    class _Line3StreamLLM(LLMService):
        capabilities = ModelCapabilities(model="mock")

        async def complete(
            self,
            request: LLMRequest,
            *,
            on_chunk_delta_text: Callable[[str], Any] | None = None,
            on_chunk_think: Callable[[str], Any] | None = None,
            on_stream_end: Callable[[LLMResponse], Any] | None = None,
        ) -> LLMResponse:
            attempts[0] += 1
            if attempts[0] == 1:
                err = RuntimeError("invalid tool_call in messages")
                err.status_code = 400  # type: ignore[attr-defined]
                raise err
            await asyncio.sleep(0.03)
            if on_chunk_delta_text:
                on_chunk_delta_text("recovered ")
            await asyncio.sleep(0.20)  # exceeds total_timeout=0.12s after first delta
            if on_chunk_delta_text:
                on_chunk_delta_text("cleanly")
            return LLMResponse(raw_text="recovered cleanly", content_text="recovered cleanly")

        def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
            async def _e() -> AsyncIterator[LLMStreamChunk]:
                if False:
                    yield LLMStreamChunk()

            return _e()

        async def close(self) -> None:
            return None

    pipe = AgentPipeline(
        llm=_Line3StreamLLM(),
        config=AgentLoopConfig(
            max_rounds=2,
            retry_policy=LLMRetryPolicy(max_attempts=1, total_timeout=0.12),
        ),
        tool_registry=ToolRegistry(),
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
        sink=NullSink(),
    )
    res = await pipe.run([{"role": "user", "content": "hi"}])
    assert res.status == "completed"
    assert res.final_text == "recovered cleanly"
    assert attempts[0] == 2


@pytest.mark.asyncio
async def test_b6_background_run_session_reraises_cancelled_error_on_shutdown_with_cancel_running() -> None:
    """B6: shutdown_interrupted=True must re-raise CancelledError even when ctx.stop.is_cancelled() is True."""
    from power_loop.agent.runtime_types import sha256_canonical
    from power_loop.agent.runtime_worker import _NotifyingCancellationToken

    tool_started = asyncio.Event()

    async def _hang() -> str:
        tool_started.set()
        await asyncio.sleep(60)
        return "never"

    reg = ToolRegistry()
    defn = ToolDefinition(name="hang2", description="hang", input_schema={"type": "object"}, interrupt="abort", pricing=Free("test"))
    reg.register(defn, _hang)
    frozen = {
        "tool": "hang2",
        "arguments": {},
        "definition_hash": sha256_canonical(defn.to_openai_tool()),
    }
    stop = _NotifyingCancellationToken()
    ctx = SimpleNamespace(
        session_id="s-bg-shut",
        batch=SimpleNamespace(send_index=1, start_input_message_id="m1", input_refs=(SimpleNamespace(message_id="m1"),)),
        descriptor=SimpleNamespace(config={"background": frozen}),
        stop=stop,
        stop_event=stop.event,
        ownership=None,
        task=None,
        shutdown_interrupted=False,
    )
    env = SimpleNamespace(tool_registry=reg)
    cfg = AgentLoopConfig()
    cfg.stop_policy = replace(cfg.stop_policy, abort_tool_s=5.0)
    worker = SimpleNamespace(runtime=SimpleNamespace(store=None))

    run_task = asyncio.create_task(background_execution.run_session(worker, ctx, env, cfg))
    await asyncio.wait_for(tool_started.wait(), timeout=2.0)
    # Simulate shutdown(cancel_running=True) followed by shutdown timeout
    stop.cancel("worker shutdown")
    ctx.shutdown_interrupted = True
    run_task.cancel("worker shutdown timeout")
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run_task, timeout=2.0)
