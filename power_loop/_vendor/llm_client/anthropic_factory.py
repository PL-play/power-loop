"""Anthropic Messages API transport for the shared ``LLMService`` interface."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

from anthropic import AsyncAnthropic, DefaultAsyncHttpxClient

from .capabilities import ModelCapabilities, coerce_capabilities
from .exact_json import configure_http_client
from .interface import AnthropicChatConfig, LLMRequest, LLMResponse, LLMService, LLMStreamChunk
from .llm_utils import parse_json_from_model_output_detailed
from .multimodal import render_message_content
from .proxy_fallback import env_proxy_http_client
from .thinking_control import (
    apply_anthropic_thinking,
    is_thinking_param_rejection,
    mark_reason_unsupported,
)

logger = logging.getLogger(__name__)


def _as_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        try:
            dumped = obj.model_dump()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            return {}
    try:
        return dict(obj.__dict__)
    except Exception:
        return {}


class AnthropicMessagesLLMService(LLMService):
    """Native Anthropic-compatible Messages API client.

    The public ``LLMRequest`` shape stays OpenAI-like because the rest of
    power-loop speaks that canonical format. This transport converts at the
    edge: OpenAI tool schemas become Anthropic tools, assistant ``tool_calls``
    become ``tool_use`` blocks, and ``tool`` messages become ``tool_result``
    blocks.
    """

    def __init__(self, cfg: AnthropicChatConfig):
        self._cfg = cfg
        self._client: AsyncAnthropic | None = None
        self._last_usage: dict[str, Any] = {}
        # Same declared-capabilities contract as the OpenAI-compatible transport. This
        # transport translates messages itself instead of calling LLMRequest.to_messages(),
        # so it never ran the multimodal renderer: an `attachment` block arrived here
        # unrendered and _non_text_blocks emitted "[unsupported content block dropped]".
        # Images therefore vanished on this path with only a marker to show for it.
        self._capabilities: ModelCapabilities = coerce_capabilities(
            cfg.capabilities, model=cfg.model
        ).for_model(cfg.model)  # a declaration naming another model → undeclared here
        logger.info(
            "Anthropic LLM: base_url=%s model=%s timeout_s=%s max_tokens=%s temperature=%s api_key=%s",
            cfg.base_url,
            cfg.model,
            cfg.timeout_s,
            cfg.max_tokens,
            cfg.temperature,
            "set" if bool(cfg.api_key) else "missing",
        )

    def get_last_token_usage(self) -> dict[str, Any]:
        return dict(self._last_usage or {})

    def _ensure_client(self) -> AsyncAnthropic:
        from .attempt_scope import single_attempt_client
        if self._client is None:
            self._client = AsyncAnthropic(
                api_key=self._cfg.api_key,
                base_url=self._cfg.base_url,
                timeout=self._cfg.timeout_s,
                max_retries=self._cfg.max_retries,
                http_client=configure_http_client(env_proxy_http_client(DefaultAsyncHttpxClient) or DefaultAsyncHttpxClient()),
            )
        return single_attempt_client(self._client)

    async def close(self) -> None:
        if self._client is None:
            return
        try:
            await self._client.close()
        finally:
            self._client = None

    def _usage_dict_from_any(self, usage: Any = None):
        result = self._usage_obj(usage)
        return result.as_dict() if result is not None else {}

    def _usage_obj(self, usage: Any = None):
        from power_loop.llm_metrics import DefaultTokenUsageExtractor, response_dict
        raw_usage = self._last_usage if usage is None else response_dict(usage)
        return DefaultTokenUsageExtractor().extract({"usage": raw_usage})

    def _record_usage(self, usage: Any) -> None:
        self._last_usage = self._usage_dict_from_any(usage)

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    def _system_and_messages(self, request: LLMRequest) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        if request.system_prompt:
            system_parts.append(request.system_prompt)

        messages: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def flush_tool_results() -> None:
            nonlocal pending_tool_results
            if pending_tool_results:
                messages.append({"role": "user", "content": pending_tool_results})
                pending_tool_results = []

        for raw in request.messages or []:
            msg = dict(raw)
            role = str(msg.get("role") or "user")
            if "content" in msg:
                # Render attachments FIRST (attachment -> image_url data URL, PDF -> text),
                # enforcing the declared-capability check, then let the translation below
                # turn image_url blocks into native Anthropic image blocks.
                msg["content"] = render_message_content(
                    msg.get("content"), role=role,
                    capabilities=self._capabilities.for_model(request.model),
                )
            if role == "system":
                content = self._text_from_content(msg.get("content"))
                if content:
                    system_parts.append(content)
                continue
            if role == "tool":
                pending_tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": str(msg.get("tool_call_id") or ""),
                    "content": self._text_from_content(msg.get("content")),
                })
                continue

            flush_tool_results()
            anthropic_role = "assistant" if role == "assistant" else "user"
            blocks = self._anthropic_content_blocks(msg)
            self._append_or_merge(messages, {"role": anthropic_role, "content": blocks})

        flush_tool_results()

        if request.response_format is not None:
            instruction = self._json_instruction(request.response_format)
            if instruction:
                system_parts.append(instruction)

        system = "\n\n".join(part for part in system_parts if part).strip() or None
        return system, messages

    def _anthropic_content_blocks(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        text = self._text_from_content(msg.get("content"))
        if text:
            blocks.append({"type": "text", "text": text})
        # Translate / surface non-text blocks (images) rather than silently dropping
        # them as _text_from_content does — otherwise multimodal input vanishes with no
        # error (U2). Symmetric with the OpenAI transport's image handling.
        blocks.extend(self._non_text_blocks(msg.get("content")))

        for call in self._normalize_openai_tool_calls(msg.get("tool_calls") or msg.get("function_call")):
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            if not name:
                continue
            blocks.append({
                "type": "tool_use",
                "id": str(call.get("id") or f"toolu_{len(blocks)}"),
                "name": name,
                "input": self._json_object(fn.get("arguments")),
            })

        if not blocks:
            blocks.append({"type": "text", "text": ""})
        return blocks

    def _append_or_merge(self, messages: list[dict[str, Any]], item: dict[str, Any]) -> None:
        if messages and messages[-1].get("role") == item.get("role"):
            prev = messages[-1].setdefault("content", [])
            if isinstance(prev, list) and isinstance(item.get("content"), list):
                prev.extend(item["content"])
                return
        messages.append(item)

    def _non_text_blocks(self, content: Any) -> list[dict[str, Any]]:
        """Translate OpenAI ``image_url`` / passthrough ``image`` blocks into Anthropic
        image blocks; emit a VISIBLE marker for any other non-text block. Never drops a
        non-text block silently. Text items are handled by ``_text_from_content``."""
        if not isinstance(content, list):
            return []
        out: list[dict[str, Any]] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype in (None, "text"):
                continue  # text already collected by _text_from_content
            if itype == "image" and isinstance(item.get("source"), dict):
                out.append({"type": "image", "source": item["source"]})  # already Anthropic shape
                continue
            if itype == "image_url":
                block = self._anthropic_image_block(item.get("image_url"))
                out.append(block if block is not None
                           else {"type": "text", "text": "[image dropped: unsupported url]"})
                continue
            out.append({"type": "text", "text": f"[unsupported content block dropped: {itype}]"})
        return out

    @staticmethod
    def _anthropic_image_block(image_url: Any) -> dict[str, Any] | None:
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        if not isinstance(url, str) or not url:
            return None
        if url.startswith("data:"):
            # data:<media_type>;base64,<data>
            try:
                header, data = url.split(",", 1)
            except ValueError:
                return None
            media_type = header[len("data:"):].split(";")[0] or "image/png"
            return {"type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": data}}
        if url.startswith(("http://", "https://")):
            return {"type": "image", "source": {"type": "url", "url": url}}
        return None

    def _text_from_content(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text") or item.get("content")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return str(content)

    def _normalize_openai_tool_calls(self, value: Any) -> list[dict[str, Any]]:
        if not value:
            return []
        if isinstance(value, dict) and value.get("name"):
            return [{"type": "function", "function": value}]
        items = value if isinstance(value, list) else [value]
        out: list[dict[str, Any]] = []
        for item in items:
            data = item if isinstance(item, dict) else _as_dict(item)
            if isinstance(data, dict):
                out.append(data)
        return out

    def _json_object(self, value: Any) -> dict[str, Any]:
        if isinstance(value, dict):
            return value
        if isinstance(value, str) and value.strip():
            try:
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return {"arguments": value}
        return {}

    def _json_instruction(self, response_format: dict[str, Any]) -> str:
        schema = response_format.get("json_schema")
        if not isinstance(schema, dict):
            return "Return only valid JSON. Do not wrap it in Markdown."
        payload = schema.get("schema")
        try:
            rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        except Exception:
            rendered = "{}"
        return f"Return only valid JSON matching this JSON Schema. Do not wrap it in Markdown.\nSchema: {rendered}"

    def _anthropic_tools(self, tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        out: list[dict[str, Any]] = []
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            if not name:
                continue
            out.append({
                "name": str(name),
                "description": str(fn.get("description") or ""),
                "input_schema": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object"},
            })
        return out or None

    def _tool_choice(self, choice: Any) -> Any:
        if choice in (None, "auto"):
            return None
        if choice == "none":
            return {"type": "none"}
        if isinstance(choice, dict):
            if "dashscope.aliyuncs.com" in self._cfg.base_url:
                logger.warning(
                    "Skipping forced Anthropic tool_choice for DashScope endpoint; "
                    "the endpoint rejects object tool_choice in thinking mode."
                )
                return None
            fn = choice.get("function")
            if isinstance(fn, dict) and fn.get("name"):
                return {"type": "tool", "name": str(fn["name"])}
            if choice.get("name"):
                return {"type": "tool", "name": str(choice["name"])}
        return None

    def _prepare_request_kwargs(
        self, request: LLMRequest
    ) -> tuple[dict[str, Any], bool | None, float | None]:
        system, messages = self._system_and_messages(request)
        kwargs: dict[str, Any] = dict(request.extra or {})
        kwargs["model"] = request.model or self._cfg.model
        kwargs["messages"] = messages
        kwargs["max_tokens"] = int(request.max_tokens if request.max_tokens is not None else self._cfg.max_tokens)

        temperature = request.temperature if request.temperature is not None else self._cfg.temperature
        orig_temp: float | None = float(temperature) if temperature is not None else None
        if orig_temp is not None:
            kwargs["temperature"] = orig_temp
        if system:
            kwargs["system"] = system
        tools = self._anthropic_tools(request.tools)
        if tools:
            kwargs["tools"] = tools
        tool_choice = self._tool_choice(request.tool_choice)
        if tool_choice:
            kwargs["tool_choice"] = tool_choice

        reason_value: bool | None = None
        if "reason" in kwargs:
            raw_reason = kwargs.pop("reason")
            if isinstance(raw_reason, bool):
                reason_value = raw_reason
            elif raw_reason is not None:
                reason_value = bool(raw_reason)
        elif request.reason is not None:
            reason_value = bool(request.reason)
        elif getattr(self._cfg, "reason", None) is not None:
            reason_value = bool(self._cfg.reason)

        kwargs, injected_reason = apply_anthropic_thinking(
            kwargs,
            base_url=self._cfg.base_url,
            model=str(kwargs.get("model") or ""),
            reason=reason_value,
        )
        return kwargs, injected_reason, orig_temp

    def _request_kwargs(self, request: LLMRequest) -> dict[str, Any]:
        return self._prepare_request_kwargs(request)[0]

    async def complete(
        self,
        request: LLMRequest,
        *,
        on_chunk_delta_text: Callable[[str], Any] | None = None,
        on_chunk_think: Callable[[str], Any] | None = None,
        on_stream_end: Callable[[LLMResponse], Any] | None = None,
    ) -> LLMResponse:
        client = self._ensure_client()
        kwargs, injected_reason, orig_temp = self._prepare_request_kwargs(request)
        try:
            response = await client.messages.create(**kwargs)
        except Exception as exc:
            if injected_reason is not None and is_thinking_param_rejection(exc):
                mark_reason_unsupported(
                    self._cfg.base_url,
                    str(kwargs.get("model") or ""),
                    injected_reason,
                )
                logger.warning(
                    "[llm:anthropic] endpoint=%s model=%s rejected reason=%s (%s); "
                    "retrying without thinking params",
                    self._cfg.base_url,
                    kwargs.get("model"),
                    injected_reason,
                    exc,
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("thinking", None)
                if orig_temp is None:
                    retry_kwargs.pop("temperature", None)
                else:
                    retry_kwargs["temperature"] = orig_temp
                response = await client.messages.create(**retry_kwargs)
            else:
                raise
        text, think, tool_calls = self._extract_response(response)

        if request.parse_json:
            result = parse_json_from_model_output_detailed(text)
        else:
            result = LLMResponse(raw_text=text, content_text=text)
        result.raw_completion = response
        result.raw_message = response
        result.think = think
        result.tool_calls = tool_calls
        # From THIS response only — never the instance's shared last-usage (design/124 U1).
        from power_loop.llm_metrics import ResponseMetrics
        ResponseMetrics(self._cfg.response_extraction).apply(result)
        _u = getattr(response, "usage", None)
        if (
            result.token_usage is None
            and _u is not None
            and not result.debug.get("response_extraction", {}).get("errors")
            and not (self._cfg.response_extraction or {}).get("usage")
        ):
            result.token_usage = self._usage_obj(_u)
        self._last_usage = result.token_usage.as_dict() if result.token_usage is not None else {}

        if on_chunk_delta_text and text:
            maybe = on_chunk_delta_text(text)
            if hasattr(maybe, "__await__"):
                await maybe
        if on_chunk_think and think:
            maybe = on_chunk_think(think)
            if hasattr(maybe, "__await__"):
                await maybe
        if on_stream_end:
            maybe = on_stream_end(result)
            if hasattr(maybe, "__await__"):
                await maybe
        return result

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        response = await self.complete(request)
        if response.raw_text or response.think or response.tool_calls:
            yield LLMStreamChunk(
                delta_text=response.raw_text,
                think=response.think,
                tool_calls=response.tool_calls,
                token_usage=None,
                raw_event=response.raw_completion,
                is_final=False,
            )
        yield LLMStreamChunk(
            delta_text="",
            think="",
            tool_calls=response.tool_calls,
            token_usage=response.token_usage,
            raw_event=response.raw_completion,
            provider_cost=response.provider_cost,
            response_metrics=dict(response.debug.get("response_extraction") or {}),
            is_final=True,
        )

    def _extract_response(self, response: Any) -> tuple[str, str, list[dict[str, Any]]]:
        text_parts: list[str] = []
        think_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in getattr(response, "content", []) or []:
            data = _as_dict(block)
            block_type = str(data.get("type") or "").lower()
            if block_type == "text":
                text = data.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif block_type in {"thinking", "reasoning"}:
                text = data.get("thinking") or data.get("text")
                if isinstance(text, str):
                    think_parts.append(text)
            elif block_type == "tool_use":
                name = data.get("name")
                if not name:
                    continue
                tool_calls.append({
                    "id": data.get("id") or f"toolu_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(data.get("input") or {}, ensure_ascii=False),
                    },
                })
        return "".join(text_parts), "".join(think_parts), tool_calls


__all__ = ["AnthropicMessagesLLMService"]
