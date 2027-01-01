"""
LLM factory utilities for zrag.

This module provides a small, explicit way to build an OpenAI-compatible `LLMService`
from environment / `src.config.settings`, similar in spirit to agent-psychology's
model utilities, but adapted to zrag's `LLMService` Protocol.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import random
from collections.abc import AsyncIterator, Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from openai._streaming import SSEDecoder

from .capabilities import ModelCapabilities, coerce_capabilities
from .exact_json import configure_http_client, exact_event
from .interface import LLMRequest, LLMResponse, LLMService, LLMStreamChunk, LLMTokenUsage, OpenAICompatibleChatConfig
from .llm_utils import parse_json_from_model_output_detailed
from .proxy_fallback import (
    env_proxy_http_client,
    httpx_timeout,
)
from .proxy_fallback import (
    normalize_proxy_env_inplace as _normalize_proxy_env_inplace,
)
from .thinking_control import (
    apply_openai_thinking,
    is_thinking_param_rejection,
    mark_reason_unsupported,
    normalize_reasoning_effort,
    resolve_thinking_intent,
    strip_openai_thinking_keys,
)

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionChunk
else:
    ChatCompletionChunk = Any

logger = logging.getLogger(__name__)


class ExactSSEDecoder(SSEDecoder):
    async def aiter_bytes(self, iterator):
        async for event in super().aiter_bytes(iterator):
            yield exact_event(event)

    def iter_bytes(self, iterator):
        for event in super().iter_bytes(iterator):
            yield exact_event(event)


class ExactAsyncOpenAI(AsyncOpenAI):
    def __init__(self, *args, **options):
        client = options.get('http_client') or DefaultAsyncHttpxClient()
        options['http_client'] = configure_http_client(client)
        options.setdefault('max_retries', 0)
        super().__init__(*args, **options)

    def _make_sse_decoder(self):
        return ExactSSEDecoder()


@contextlib.asynccontextmanager
async def _closing_stream(stream: Any) -> AsyncIterator[Any]:
    if hasattr(stream, "__aenter__") and hasattr(stream, "__aexit__"):
        async with stream as entered:
            yield entered
        return
    try:
        yield stream
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            res = close()
            if inspect.isawaitable(res):
                await res
        else:
            aclose = getattr(stream, "aclose", None)
            if callable(aclose):
                res = aclose()
                if inspect.isawaitable(res):
                    await res


def _sanitize_debug_payload(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            if key == "url" and isinstance(item, str) and item.startswith("data:"):
                prefix, _, payload = item.partition(",")
                sanitized[key] = f"{prefix},<base64:{len(payload)} chars>"
            else:
                sanitized[key] = _sanitize_debug_payload(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_debug_payload(item) for item in value]
    return value


def _format_messages_for_debug(messages: Sequence[dict[str, Any]]) -> str:
    sanitized = _sanitize_debug_payload(list(messages))
    return json.dumps(sanitized, ensure_ascii=False, indent=2)




def merge_request_extra(base: dict[str, Any] | None, override: dict[str, Any] | None) -> dict[str, Any]:
    """Config-level ``request_extra`` under a request's ``extra`` (request wins; ``extra_body`` merged)."""
    out: dict[str, Any] = dict(base or {})
    for k, v in dict(override or {}).items():
        if k == "extra_body" and isinstance(v, dict) and isinstance(out.get("extra_body"), dict):
            out["extra_body"] = {**out["extra_body"], **v}
        else:
            out[k] = v
    if isinstance(out.get("extra_body"), dict):
        out["extra_body"] = dict(out["extra_body"])
    return out


def _is_permanent_status(exc: BaseException) -> bool:
    """4xx other than 408/409/429 — mirrors power_loop.runtime.retry.is_permanent_llm_error (kept
    local: the vendored client must not import the runtime package)."""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 409, 429)

class OpenAICompatibleChatLLMService(LLMService):
    """
    Minimal OpenAI-compatible chat completion client.

    - Uses `openai.AsyncOpenAI`
    - Records token usage from response.usage (if present)
    """

    def __init__(self, cfg: OpenAICompatibleChatConfig):
        self._cfg = cfg
        self._client: Any = None
        self._last_usage: dict[str, Any] = {}
        # Read straight from config — no inference from the model name (that guessing table
        # is gone; see capabilities.py). Declared nothing => capable of nothing but text.
        # A declaration that names ANOTHER model (e.g. handed down from a parent process whose
        # model differs from this client's) says nothing about this one → undeclared.
        self._capabilities: ModelCapabilities = coerce_capabilities(
            cfg.capabilities, model=cfg.model
        ).for_model(cfg.model)

        logger.info(
            "GraphExtractor LLM: base_url=%s model=%s timeout_s=%s max_tokens=%s temperature=%s api_key=%s",
            cfg.base_url,
            cfg.model,
            cfg.timeout_s,
            cfg.max_tokens,
            cfg.temperature,
            "set" if bool(cfg.api_key) else "missing",
        )

    def get_last_token_usage(self) -> dict[str, Any]:
        return dict(self._last_usage or {})

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def _ensure_client(self) -> Any:
        from .attempt_scope import single_attempt_client
        if self._client is not None:
            return single_attempt_client(self._client)
        _normalize_proxy_env_inplace()

        self._client = ExactAsyncOpenAI(
            base_url=self._cfg.base_url,
            api_key=self._cfg.api_key,
            timeout=httpx_timeout(DefaultAsyncHttpxClient, self._cfg.timeout_s),
            max_retries=0,
            http_client=env_proxy_http_client(DefaultAsyncHttpxClient),
        )
        return single_attempt_client(self._client)

    async def close(self) -> None:
        """
        Close underlying HTTP resources (httpx) to avoid ResourceWarning in tests.
        """
        if self._client is None:
            return
        try:
            # openai.AsyncOpenAI exposes `close()` (async).
            await self._client.close()
        finally:
            self._client = None

    def _record_usage(self, usage: Any, *, method: str) -> None:
        self._last_usage = self._usage_dict_from_any(usage)

        total_tokens = self._last_usage.get("total_tokens")
        if isinstance(total_tokens, int) and total_tokens > 0:
            logger.info(
                "[llm:%s] token_usage prompt=%s completion=%s total=%s",
                method,
                self._last_usage.get("prompt_tokens"),
                self._last_usage.get("completion_tokens"),
                self._last_usage.get("total_tokens"),
            )

    def _emit_debug_payload(self, *, method: str, messages: Any, kwargs: Any) -> None:
        """
        Emit request debug payload.

        This is a best-effort helper used by stream/complete paths. It must exist
        because some code paths call it unconditionally.
        """
        # Avoid spamming logs unless explicitly requested.
        env_flag = (os.getenv("POWER_LOOP_LLM_DEBUG") or "").strip().lower()
        debug_enabled = env_flag in {"1", "true", "yes", "y"} or logger.isEnabledFor(logging.DEBUG)
        if not debug_enabled:
            return

        try:
            rendered_messages = (
                _format_messages_for_debug(messages)
                if isinstance(messages, (list, tuple))
                else _sanitize_debug_payload(messages)
            )
        except Exception:
            rendered_messages = "<unrenderable messages>"

        try:
            sanitized_kwargs = _sanitize_debug_payload(kwargs)
        except Exception:
            sanitized_kwargs = "<unrenderable kwargs>"

        logger.debug("[llm:%s] request messages=%s kwargs=%s", method, rendered_messages, sanitized_kwargs)

    def _usage_dict_from_any(self, usage: Any) -> dict[str, Any]:
        from .usage_normalization import normalize_usage
        return normalize_usage(usage)

    def _usage_obj(self, usage: Any = None):
        from power_loop.llm_metrics import DefaultTokenUsageExtractor
        return DefaultTokenUsageExtractor().extract({"usage": self._last_usage if usage is None else usage})

    async def _with_retries(self, fn, *, method: str) -> Any:
        """
        Lightweight retry wrapper inspired by LangChain's ergonomics.
        """
        last_err: Exception | None = None
        from .attempt_scope import single_attempt
        attempts = 1 if single_attempt.get() else max(1, int(self._cfg.max_retries) + 1)
        for i in range(attempts):
            try:
                return await fn()
            except Exception as e:
                last_err = e
                if i >= attempts - 1 or _is_permanent_status(e):
                    # A 4xx other than 408/409/429 (bad key, insufficient balance, unknown model…)
                    # comes back identical on a retry — don't spend the budget (design/124 Z11).
                    break
                # exponential backoff + jitter
                base = float(self._cfg.retry_base_delay_s)
                delay = base * (2 ** i) * (0.75 + 0.5 * random.random())
                logger.warning("[llm:%s] call failed (attempt %s/%s), retrying in %.2fs: %s", method, i + 1, attempts,
                               delay, e)
                await asyncio.sleep(delay)
        raise cast(Exception, last_err)

    def _prepare_request_kwargs(self, request: LLMRequest) -> tuple[dict[str, Any], bool | None, bool]:  # noqa: C901
        """
        Map `LLMRequest` into kwargs for OpenAI-compatible chat.completions.create,
        returning ``(kwargs, injected_reason, injected_reasoning_effort)``.
        Falls back to self._cfg for default settings.
        """
        out: dict[str, Any] = merge_request_extra(getattr(self._cfg, "request_extra", None), request.extra)
        out["model"] = request.model if request.model else self._cfg.model

        req_temp = request.temperature if request.temperature is not None else self._cfg.temperature
        if req_temp is not None:
            out["temperature"] = float(req_temp)

        req_max_tokens = request.max_tokens if request.max_tokens is not None else self._cfg.max_tokens
        if req_max_tokens is not None:
            try:
                max_tokens = int(req_max_tokens)
            except Exception:
                max_tokens = None
            if max_tokens is not None and max_tokens > 0:
                out["max_tokens"] = max_tokens

        reason_value: bool | None = None
        if "reason" in out:
            raw_reason = out.pop("reason")
            if isinstance(raw_reason, bool):
                reason_value = raw_reason
            elif raw_reason is not None:
                reason_value = bool(raw_reason)
        elif request.reason is not None:
            reason_value = bool(request.reason)
        elif getattr(self._cfg, "reason", None) is not None:
            reason_value = bool(self._cfg.reason)

        effort_value: str | None = None
        if request.reasoning_effort is not None:
            effort_value = normalize_reasoning_effort(request.reasoning_effort)
        elif getattr(self._cfg, "reasoning_effort", None) is not None:
            effort_value = normalize_reasoning_effort(self._cfg.reasoning_effort)
        elif "reasoning_effort" in out:
            effort_value = normalize_reasoning_effort(out.get("reasoning_effort"))

        out, injected_reason, injected_effort = apply_openai_thinking(
            out,
            base_url=self._cfg.base_url,
            model=str(out.get("model") or ""),
            reason=reason_value,
            reasoning_effort=effort_value,
        )

        if request.tools is not None:
            out["tools"] = request.tools
        if request.tool_choice is not None:
            out["tool_choice"] = request.tool_choice
        if request.response_format is not None:
            out["response_format"] = request.response_format
        return out, injected_reason, injected_effort

    def _request_kwargs(self, request: LLMRequest) -> dict[str, Any]:
        """Map `LLMRequest` into kwargs for OpenAI-compatible chat.completions.create."""
        return self._prepare_request_kwargs(request)[0]

    def _build_resume_request(self, request: LLMRequest, partial_text: str) -> LLMRequest:
        resumed_messages = list(request.messages or [])
        trimmed = (partial_text or "").strip()
        if trimmed:
            resumed_messages.append({"role": "assistant", "content": trimmed})
        resumed_messages.append({"role": "user", "content": self._cfg.stream_resume_instruction})
        return LLMRequest(
            messages=resumed_messages,
            system_prompt=request.system_prompt,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            parse_json=request.parse_json,
            reason=request.reason,
            reasoning_effort=request.reasoning_effort,
            tools=request.tools,
            tool_choice=request.tool_choice,
            response_format=request.response_format,
            extra=dict(request.extra or {}),
        )

    async def complete(
        self,
        request: LLMRequest,
        *,
        on_chunk_delta_text: Callable[[str], Any] | None = None,
        on_chunk_think: Callable[[str], Any] | None = None,
        on_stream_end: Callable[[LLMResponse], Any] | None = None,
    ) -> LLMResponse:
        """
        Canonical non-streaming API (preferred).
        """
        text_parts: list[str] = []
        think_parts: list[str] = []
        chunks: list[LLMStreamChunk] = []
        last_tool_calls: list[dict[str, Any]] = []
        final_usage: LLMTokenUsage | None = None
        last_raw_event: Any = None
        final_cost = None
        final_metrics = {}

        async with _closing_stream(self.stream(request)) as stream_iter:
            async for chunk in stream_iter:
                chunks.append(chunk)
                if chunk.delta_text:
                    text_parts.append(chunk.delta_text)
                    if on_chunk_delta_text:
                        res_val = on_chunk_delta_text(chunk.delta_text)
                        if inspect.isawaitable(res_val):
                            await res_val
                if chunk.think:
                    think_parts.append(chunk.think)
                    if on_chunk_think:
                        res_val = on_chunk_think(chunk.think)
                        if inspect.isawaitable(res_val):
                            await res_val
                if chunk.is_final:
                    last_tool_calls = list(chunk.tool_calls or [])
                elif chunk.tool_calls:
                    last_tool_calls = list(chunk.tool_calls)
                if chunk.token_usage is not None:
                    final_usage = chunk.token_usage
                if chunk.provider_cost is not None:
                    final_cost = chunk.provider_cost
                if chunk.response_metrics:
                    final_metrics = chunk.response_metrics
                if chunk.raw_event is not None:
                    last_raw_event = chunk.raw_event

        text = "".join(text_parts)

        if request.parse_json:
            res = parse_json_from_model_output_detailed(text)
        else:
            res = LLMResponse(raw_text=text, content_text=text)

        # No fallback to the instance's LAST usage: that belonged to some other call (possibly
        # another session sharing this service) — reporting it would double-count or misattribute
        # (design/124 U1). No usage in the stream = unknown; the pipeline estimates and flags it.
        res.token_usage = final_usage
        res.tool_calls = last_tool_calls
        res.stream_chunks = chunks
        res.raw_completion = last_raw_event
        res.think = "".join(think_parts)
        res.provider_cost = final_cost
        res.debug['response_extraction'] = final_metrics

        if on_stream_end:
            res_val = on_stream_end(res)
            if inspect.isawaitable(res_val):
                await res_val

        return res

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        """
        Streaming API.

        Best-effort real streaming for OpenAI-compatible servers.
        If provider does not support streaming, callers can switch to `complete()`.
        """
        client: AsyncOpenAI = self._ensure_client()
        # json_schema only to a model that declares it; otherwise the schema rides in the system
        # prompt. Done once here so kwargs, rendering and a stream resume all see the same request.
        request = request.with_structured_fallback(self._capabilities.for_model(request.model))
        kwargs, injected_reason, injected_effort = self._prepare_request_kwargs(request)
        _, active_effort = resolve_thinking_intent(
            request.reason if request.reason is not None else getattr(self._cfg, "reason", None),
            request.reasoning_effort
            if request.reasoning_effort is not None
            else getattr(self._cfg, "reasoning_effort", None),
        )

        stream_kwargs = dict(kwargs)
        stream_kwargs["stream"] = True
        stream_kwargs.setdefault("stream_options", {"include_usage": True})
        emitted_any = False

        last_event: ChatCompletionChunk | None = None
        final_usage: LLMTokenUsage | None = None
        from power_loop.llm_metrics import ProviderCost, ResponseMetricAccumulator
        response_metrics = ResponseMetricAccumulator(self._cfg.response_extraction)
        tool_call_store: dict[str, dict[str, Any]] = {}
        tool_call_order: list[str] = []
        tool_call_index_to_key: dict[int, str] = {}
        aggregated_text: str = ""
        current_request = request
        restart_count = 0
        max_restarts = max(0, int(self._cfg.stream_max_restarts or 0))
        from .attempt_scope import single_attempt
        resume_enabled = bool(self._cfg.stream_resume_on_error) and not single_attempt.get()

        def _as_dict(obj: Any) -> Any:
            if obj is None:
                return None
            if isinstance(obj, dict):
                return obj
            if hasattr(obj, "model_dump"):
                try:
                    return obj.model_dump()
                except Exception:
                    return obj
            # best-effort: fallback to __dict__
            try:
                return dict(obj.__dict__)
            except Exception:
                return obj

        def _tool_calls_snapshot() -> list[dict[str, Any]]:
            return [
                {
                    **tool_call_store[k],
                    "function": dict(tool_call_store[k].get("function") or {}),
                }
                for k in tool_call_order
            ]

        def _merge_tool_calls_delta(delta_tool_calls_obj: Any) -> list[dict[str, Any]]:
            """
            Merge OpenAI-compatible streaming `delta.tool_calls` into an aggregated list.

            Delta items commonly look like:
            {"index":0,"id":"...","type":"function","function":{"name":"x","arguments":"{...partial..."}}
            """
            if not delta_tool_calls_obj:
                # return immutable snapshot
                return _tool_calls_snapshot()

            items = delta_tool_calls_obj
            # sometimes it's a single object
            if not isinstance(items, list):
                items = [items]

            for it in items:
                d = _as_dict(it)
                if not isinstance(d, dict):
                    continue
                explicit_id = d.get("id")
                delta_index = d.get("index")
                fn = d.get("function") or {}
                if not isinstance(fn, dict):
                    fn = _as_dict(fn) or {}

                call_key: str
                if explicit_id:
                    id_key = f"id_{explicit_id}"
                    prev_idx_key = (
                        tool_call_index_to_key.get(delta_index)
                        if isinstance(delta_index, int)
                        else None
                    )
                    if (
                        id_key not in tool_call_store
                        and prev_idx_key is not None
                        and prev_idx_key.startswith("index_")
                        and tool_call_store[prev_idx_key].get("id") == prev_idx_key
                        and not fn.get("name")
                    ):
                        # Late ID backfill: re-key prev_idx_key -> id_key so subsequent deltas
                        # repeating the same explicit_id (with or without index) hit id_key directly.
                        existing_entry = tool_call_store.pop(prev_idx_key)
                        existing_entry["id"] = explicit_id
                        tool_call_store[id_key] = existing_entry
                        try:
                            order_pos = tool_call_order.index(prev_idx_key)
                            tool_call_order[order_pos] = id_key
                        except ValueError:
                            tool_call_order.append(id_key)
                        if isinstance(delta_index, int):
                            tool_call_index_to_key[delta_index] = id_key
                        call_key = id_key
                    else:
                        # Explicit call ID takes precedence over delta_index so providers
                        # that reuse index=0 across parallel calls never collide (F-PY-P0-02).
                        call_key = id_key
                elif isinstance(delta_index, int) and delta_index in tool_call_index_to_key:
                    call_key = tool_call_index_to_key[delta_index]
                elif delta_index is not None:
                    call_key = f"index_{delta_index}"
                else:
                    # Ambiguous: neither id nor index (non-standard provider). Keying purely by this
                    # event's position collided sequential DISTINCT calls (both arriving at pos 0 in
                    # separate events) into one entry, merging their arguments (llm-transport-5).
                    # OpenAI-style streaming starts a call with a function NAME and continues it with
                    # arguments-only deltas: a name-bearing (or first-ever) ambiguous delta opens a
                    # NEW slot; an arguments-only one continues the most-recent call.
                    if fn.get("name") or not tool_call_order:
                        call_key = f"ambiguous_{len(tool_call_order)}"
                    else:
                        call_key = tool_call_order[-1]

                if call_key not in tool_call_store:
                    tool_call_store[call_key] = {
                        "id": explicit_id or call_key,
                        "type": d.get("type") or "function",
                        "function": {"name": "", "arguments": ""},
                    }
                    tool_call_order.append(call_key)

                entry = tool_call_store[call_key]
                if explicit_id and entry.get("id") != explicit_id:
                    entry["id"] = explicit_id
                if isinstance(delta_index, int):
                    tool_call_index_to_key[delta_index] = call_key
                if isinstance(fn, dict):
                    name = fn.get("name")
                    if isinstance(name, str) and name:
                        existing_name = entry["function"].get("name") or ""
                        if not existing_name:
                            entry["function"]["name"] = name
                        elif name == existing_name:
                            pass
                        elif name.startswith(existing_name):
                            entry["function"]["name"] = name
                        else:
                            entry["function"]["name"] = existing_name + name
                    args = fn.get("arguments")
                    if args:
                        entry["function"]["arguments"] = (entry["function"].get("arguments") or "") + str(args)

                # allow other keys to be updated if present
                if d.get("type"):
                    entry["type"] = d.get("type")

            return _tool_calls_snapshot()

        def _extract_text_from_value(v: Any) -> str:
            if isinstance(v, str):
                return v
            if isinstance(v, list):
                parts: list[str] = []
                for item in v:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict):
                        t = item.get("text") or item.get("content")
                        if isinstance(t, str):
                            parts.append(t)
                    else:
                        d = _as_dict(item)
                        if isinstance(d, dict):
                            t2 = d.get("text") or d.get("content")
                            if isinstance(t2, str):
                                parts.append(t2)
                return "".join(parts)
            return ""

        def _extract_text_and_think_from_value(v: Any) -> tuple[str, str]:
            """Split provider content blocks into user-visible text vs reasoning text.

            Some OpenAI-compatible providers stream `delta.content` as a list of
            typed blocks (for example type=reasoning). Those reasoning blocks
            should feed the think panel, not the main chat text.
            """
            if isinstance(v, str):
                return v, ""

            if isinstance(v, list):
                text_parts: list[str] = []
                think_parts: list[str] = []
                for item in v:
                    if isinstance(item, str):
                        text_parts.append(item)
                        continue

                    data = item if isinstance(item, dict) else _as_dict(item)
                    if not isinstance(data, dict):
                        continue

                    part = _extract_text_from_value(data.get("text") or data.get("content"))
                    if not part:
                        continue

                    item_type = str(data.get("type") or data.get("role") or "").lower()
                    if any(tag in item_type for tag in ("reason", "think", "thought")):
                        think_parts.append(part)
                    else:
                        text_parts.append(part)

                return "".join(text_parts), "".join(think_parts)

            data = _as_dict(v)
            if isinstance(data, dict):
                part = _extract_text_from_value(data.get("text") or data.get("content"))
                if not part:
                    return "", ""
                item_type = str(data.get("type") or data.get("role") or "").lower()
                if any(tag in item_type for tag in ("reason", "think", "thought")):
                    return "", part
                return part, ""

            return "", ""

        def _extract_delta_text_and_think(delta: Any) -> tuple[str, str]:
            if delta is None:
                return "", ""

            delta_dict = _as_dict(delta)
            if isinstance(delta_dict, dict):
                text, think = _extract_text_and_think_from_value(delta_dict.get("content"))
                if not text:
                    text = _extract_text_from_value(delta_dict.get("text"))
                for key in [
                    "reasoning_content",
                    "reasoning",
                    "thinking",
                    "thinking_content",
                    "reasoning_text",
                    "thought",
                ]:
                    extra_think = _extract_text_from_value(delta_dict.get(key))
                    if extra_think:
                        think += extra_think
                        break
                return text, think

            text, think = _extract_text_and_think_from_value(getattr(delta, "content", None))
            if not text:
                text = _extract_text_from_value(getattr(delta, "text", None))
            for key in [
                "reasoning_content",
                "reasoning",
                "thinking",
                "thinking_content",
                "reasoning_text",
                "thought",
            ]:
                extra_think = _extract_text_from_value(getattr(delta, key, None))
                if extra_think:
                    think += extra_think
                    break
            return text, think

        def _extract_delta_tool_calls(delta: Any) -> Any:
            if delta is None:
                return None

            delta_dict = _as_dict(delta)
            if isinstance(delta_dict, dict):
                tc = delta_dict.get("tool_calls")
                if tc:
                    return tc
                fc = delta_dict.get("function_call")
                if fc:
                    return [{"index": 0, "type": "function", "function": fc}]
                return None

            tc = getattr(delta, "tool_calls", None)
            if tc:
                return tc
            fc = getattr(delta, "function_call", None)
            if fc:
                return [{"index": 0, "type": "function", "function": fc}]
            return None

        rendered_messages = current_request.to_messages(
            self._capabilities.for_model(current_request.model),
            attachment_reader=self._cfg.attachment_reader,
        )
        self._emit_debug_payload(method="stream", messages=rendered_messages, kwargs=stream_kwargs)

        while True:
            # Bind loop variables explicitly to avoid late-binding in the closure (B023).
            async def _open_stream(_msgs=rendered_messages, _kw=stream_kwargs) -> Any:
                return await client.chat.completions.create(messages=_msgs, **_kw)

            try:
                stream: Any = await self._with_retries(
                    _open_stream,
                    method="stream_open",
                )
            except Exception as exc:
                if injected_reason is not None and is_thinking_param_rejection(exc):
                    mark_reason_unsupported(
                        self._cfg.base_url,
                        str(stream_kwargs.get("model") or ""),
                        injected_reason,
                        active_effort,
                    )
                    logger.warning(
                        "[llm:stream] endpoint=%s model=%s rejected reason=%s (%s); "
                        "retrying without thinking params",
                        self._cfg.base_url,
                        stream_kwargs.get("model"),
                        injected_reason,
                        exc,
                    )
                    stream_kwargs = strip_openai_thinking_keys(
                        stream_kwargs,
                        strip_reasoning_effort=injected_effort,
                    )
                    injected_reason = None
                    injected_effort = False
                    continue
                raise

            try:
                has_finish_reason_field = False
                saw_finish_reason = False
                last_event_was_terminal_usage = False
                attempt_events = 0
                async with _closing_stream(stream) as active_stream:
                    async for event in active_stream:
                        attempt_events += 1
                        delta_text = ""
                        delta_think = ""
                        last_event = event
                        delta_tool_calls: Any = None
                        aggregated_tool_calls: list[dict[str, Any]] = []
                        delta = None
                        # Detect HTTP 200 in-band SSE error payloads (OpenRouter, LiteLLM, vLLM, DashScope)
                        # even when bypassed or mocked outside openai.AsyncStream.
                        err_obj = getattr(event, "error", None)
                        if err_obj is None and isinstance(event, dict):
                            err_obj = event.get("error")
                        if err_obj is not None:
                            err_msg = (
                                err_obj.get("message") if isinstance(err_obj, dict) else getattr(err_obj, "message", None)
                            ) or str(err_obj)
                            raise RuntimeError(f"LLM stream error: {err_msg}")
                        choices = getattr(event, "choices", None)
                        has_choices = False
                        if isinstance(choices, (list, tuple)) and choices:
                            has_choices = True
                            choice0 = choices[0]
                            delta = getattr(choice0, "delta", None)
                            if isinstance(choice0, dict):
                                if "finish_reason" in choice0:
                                    has_finish_reason_field = True
                                    if choice0.get("finish_reason"):
                                        saw_finish_reason = True
                                if delta is None:
                                    delta = choice0.get("delta")
                            elif hasattr(choice0, "finish_reason"):
                                has_finish_reason_field = True
                                if getattr(choice0, "finish_reason", None):
                                    saw_finish_reason = True
                        else:
                            # Some providers emit non-content events with empty choices.
                            delta = getattr(event, "delta", None)
                            if delta is None and hasattr(event, "model_dump"):
                                try:
                                    dumped = event.model_dump()
                                    if isinstance(dumped, dict):
                                        if dumped.get("error") is not None:
                                            e_d = dumped["error"]
                                            e_msg = e_d.get("message") if isinstance(e_d, dict) else str(e_d)
                                            raise RuntimeError(f"LLM stream error: {e_msg}")
                                        dumped_choices = dumped.get("choices")
                                        if isinstance(dumped_choices, list) and dumped_choices:
                                            has_choices = True
                                            choice0 = dumped_choices[0]
                                            if isinstance(choice0, dict):
                                                delta = choice0.get("delta")
                                                if "finish_reason" in choice0:
                                                    has_finish_reason_field = True
                                                    if choice0.get("finish_reason"):
                                                        saw_finish_reason = True
                                except RuntimeError:
                                    raise
                                except Exception as exc:
                                    logger.error("[llm:stream] failed to extract delta from model_dump: %s", exc)

                        try:
                            delta_text, delta_think = _extract_delta_text_and_think(delta)
                            delta_tool_calls = _extract_delta_tool_calls(delta)
                            aggregated_tool_calls = _merge_tool_calls_delta(delta_tool_calls)
                        except Exception as e:
                            delta_text = ""
                            delta_think = ""
                            delta_tool_calls = None
                            aggregated_tool_calls = _tool_calls_snapshot()
                            logger.error("[llm:stream] failed to extract delta: %s", e)
                        inspected_metrics = response_metrics.should_inspect(event)
                        if inspected_metrics:
                            response_metrics.add(event)
                        last_event_was_terminal_usage = (
                            not has_choices
                            and not delta_text
                            and not delta_think
                            and not delta_tool_calls
                            and inspected_metrics
                            and response_metrics.snapshot().get("usage") is not None
                        )

                        if delta_text or delta_think or delta_tool_calls:
                            emitted_any = True
                            if delta_text:
                                aggregated_text += str(delta_text)
                            yield LLMStreamChunk(
                                delta_text=delta_text,
                                think=delta_think,
                                delta_tool_calls=delta_tool_calls,
                                tool_calls=aggregated_tool_calls,
                                token_usage=None,
                                raw_event=event,
                                is_final=False,
                            )
                # Guard against clean premature EOF (e.g. proxy closes chunked HTTP 200 cleanly
                # with 0\r\n\r\n before finish_reason/[DONE], leaving truncated text or invalid-JSON
                # tool_calls). Raise inside the retry/resume try-block rather than yielding is_final=True.
                if not saw_finish_reason:
                    truncated_tool_call = False
                    for tc_key in tool_call_order:
                        tc_args = (tool_call_store[tc_key].get("function") or {}).get("arguments")
                        if isinstance(tc_args, str) and tc_args.strip():
                            try:
                                json.loads(tc_args)
                            except Exception:
                                truncated_tool_call = True
                                break
                    if truncated_tool_call:
                        raise ConnectionError(
                            "LLM stream ended prematurely with truncated tool_calls arguments"
                        )
                    if has_finish_reason_field and not last_event_was_terminal_usage:
                        raise ConnectionError(
                            "LLM stream ended prematurely before receiving finish_reason"
                        )
                    if attempt_events == 0 and hasattr(stream, "response"):
                        raise ConnectionError(
                            "LLM stream ended prematurely with empty SSE body"
                        )
                break
            except Exception as e:
                if not emitted_any and injected_reason is not None and is_thinking_param_rejection(e):
                    mark_reason_unsupported(
                        self._cfg.base_url,
                        str(stream_kwargs.get("model") or ""),
                        injected_reason,
                        active_effort,
                    )
                    logger.warning(
                        "[llm:stream] endpoint=%s model=%s rejected reason=%s during stream start (%s); "
                        "retrying without thinking params",
                        self._cfg.base_url,
                        stream_kwargs.get("model"),
                        injected_reason,
                        e,
                    )
                    stream_kwargs = strip_openai_thinking_keys(
                        stream_kwargs,
                        strip_reasoning_effort=injected_effort,
                    )
                    injected_reason = None
                    injected_effort = False
                    continue
                if not resume_enabled or restart_count >= max_restarts:
                    raise
                restart_count += 1
                logger.warning(
                    "[llm:stream] stream interrupted, attempting resume (%s/%s): %s",
                    restart_count,
                    max_restarts,
                    e,
                )
                current_request = self._build_resume_request(request, aggregated_text)
                rendered_messages = current_request.to_messages(
                    self._capabilities.for_model(current_request.model),
                    attachment_reader=self._cfg.attachment_reader,
                )
                self._emit_debug_payload(method="stream-resume", messages=rendered_messages, kwargs=stream_kwargs)
                # Reset the tool-call accumulators before re-opening the stream: a tool
                # call only partially streamed on the interrupted attempt has truncated
                # (invalid-JSON) arguments and would otherwise be emitted ALONGSIDE the
                # resume attempt's call — a duplicate, and an empty-args execution of the
                # broken one. The resume request carries only the partial assistant TEXT
                # plus a continue instruction, which cannot validly resume a half-streamed
                # tool-call JSON, so the resume attempt must produce a fresh, complete set.
                # (aggregated_text is intentionally kept — it is the resume's basis.) (U3)
                tool_call_store.clear()
                tool_call_order.clear()
                tool_call_index_to_key.clear()
                continue

        extracted = response_metrics.snapshot()
        if extracted['usage'] is not None:
            final_usage = LLMTokenUsage(**extracted['usage'])
            self._last_usage = dict(extracted['usage'])
        # Final chunk carries best-effort usage + last raw event so callers can inspect finish_reason, tool_calls, etc.
        yield LLMStreamChunk(
            delta_text="",
            think="",
            delta_tool_calls=None,
            tool_calls=_tool_calls_snapshot(),
            token_usage=final_usage,
            raw_event=last_event,
            provider_cost=ProviderCost(**extracted['cost']) if extracted['cost'] is not None else None,
            response_metrics=extracted,
            is_final=True,
        )

    # NOTE: `predict/chat/predict_stream` wrappers are provided as default methods on the Protocol.
