"""MCP (Model Context Protocol) tool adapter (ECO-1).

Surfaces tools from an MCP server as power-loop :class:`ToolDefinition`s, so an agent can
call them through the normal :class:`ToolRegistry` — the same convention as the built-in
``register_*_tools`` helpers.

The integration point is the small :class:`MCPToolSource` Protocol (``list_tools`` +
``call_tool``), so the official ``mcp`` SDK is **not** a hard dependency: implement the
Protocol over any client. :func:`register_mcp_tools` maps each tool's JSON ``inputSchema``
straight to a ``ToolDefinition`` and registers an async handler that proxies the call.

A default :class:`StdioMCPClient` (lazy-imports the ``mcp`` SDK — ``power-loop[mcp]``)
talks to a stdio MCP server::

    from power_loop.contrib.mcp import StdioMCPClient, register_mcp_tools

    client = await StdioMCPClient("npx", ["-y", "@modelcontextprotocol/server-filesystem", "/data"]).connect()
    from power_loop.runtime.pricing import Free
    names = await register_mcp_tools(registry, client, pricing=Free("local_filesystem"), prefix="fs_")
    ...
    await client.aclose()
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.pricing import PricingError, PricingSpec
from power_loop.tools.registry import ToolRegistry

__all__ = ["McpToolSpec", "MCPToolSource", "register_mcp_tools", "StdioMCPClient"]

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}

logger = logging.getLogger(__name__)

#: What every function-calling API accepts as a tool name: OpenAI and Anthropic both allow
#: ``^[a-zA-Z0-9_-]{1,64}$``; DeepSeek enforces it (400 on ``mcp.add``) while some other
#: OpenAI-compatible endpoints let dots through — so a name that "works" on one provider
#: breaks the whole request on the next. MCP servers are free to name tools ``github.search``
#: or ``fs/read``, hence the adapter, not the caller, owns the conversion.
_INVALID_NAME_CHARS = re.compile(r"[^A-Za-z0-9_-]")
_MAX_NAME_LEN = 64


def _portable_tool_name(name: str) -> str:
    return _INVALID_NAME_CHARS.sub("_", name)[:_MAX_NAME_LEN] or "_"


@dataclass
class McpToolSpec:
    """One MCP tool: its name, description, and JSON-Schema input shape."""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=lambda: dict(_EMPTY_SCHEMA))


@runtime_checkable
class MCPToolSource(Protocol):
    """Anything that can enumerate + call MCP tools. Implement this over any client
    (the shipped :class:`StdioMCPClient`, an HTTP/SSE client, or a fake in tests)."""

    async def list_tools(self) -> list[McpToolSpec]: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str: ...


async def register_mcp_tools(
    registry: ToolRegistry,
    source: MCPToolSource,
    *,
    pricing: PricingSpec | Mapping[str, PricingSpec],
    prefix: str = "",
    overwrite: bool = False,
) -> list[str]:
    """Register every tool from ``source`` into ``registry`` (names optionally
    ``prefix``-ed to avoid collisions). Each tool's ``inputSchema`` becomes the
    ``ToolDefinition`` schema (its ``required`` list drives missing-param validation),
    and the handler proxies the call to ``source.call_tool``. Returns the registered
    tool names. Pricing is mandatory: pass one explicit server rule or a mapping
    keyed by remote tool name. Async because discovery is a network round-trip.

    Registered names are made portable (characters outside ``[A-Za-z0-9_-]`` → ``_``, at most
    64 long) so the same registry works on every provider; the remote call still uses the
    server's own name. Two tools that collapse onto one portable name raise ``ValueError``
    instead of one silently shadowing the other."""
    registered: list[str] = []
    origin: dict[str, str] = {}
    specs = await source.list_tools()
    prices = {}
    for spec in specs:
        value = pricing.get(spec.name) if isinstance(pricing, Mapping) else pricing
        if not isinstance(value, PricingSpec):
            raise PricingError('tool_pricing_required:' + spec.name)
        prices[spec.name] = value
    for spec in specs:
        schema = spec.input_schema or dict(_EMPTY_SCHEMA)
        required = tuple(schema.get("required", []) or ())
        wanted = f"{prefix}{spec.name}"
        local_name = _portable_tool_name(wanted)
        if local_name in origin:
            raise ValueError(
                f"MCP tools {origin[local_name]!r} and {wanted!r} both map to tool name "
                f"{local_name!r}; use a prefix or rename one on the server"
            )
        origin[local_name] = wanted
        if local_name != wanted:
            logger.warning("MCP tool %r registered as %r (tool names allow only [A-Za-z0-9_-], "
                           "max %d)", wanted, local_name, _MAX_NAME_LEN)

        def _make_handler(remote_name: str):
            async def _handler(**kwargs: Any) -> str:
                return await source.call_tool(remote_name, dict(kwargs))

            return _handler

        registry.register(
            ToolDefinition(
                name=local_name,
                pricing=prices[spec.name],
                description=spec.description or f"MCP tool {spec.name}",
                input_schema=schema,
                required_params=required,
            ),
            _make_handler(spec.name),
            overwrite=overwrite,
        )
        registered.append(local_name)
    return registered


class StdioMCPClient:
    """Default :class:`MCPToolSource` over a stdio MCP server, via the ``mcp`` SDK
    (``power-loop[mcp]``). Call :meth:`connect` before use and :meth:`aclose` after.

    The ``mcp`` SDK is imported lazily, so this module is importable without the extra;
    only constructing/connecting requires it."""

    def __init__(self, command: str, args: list[str] | None = None, *, env: dict[str, str] | None = None) -> None:
        self._command = command
        self._args = list(args or [])
        self._env = env
        self._session: Any = None
        self._stack: Any = None
        self._connect_task: asyncio.Task[Any] | None = None

    async def connect(self) -> StdioMCPClient:
        if self._stack is not None:
            raise RuntimeError("MCP client is already connected or awaiting cleanup")
        try:
            from contextlib import AsyncExitStack

            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "StdioMCPClient needs the MCP SDK: pip install 'power-loop[mcp]'"
            ) from exc
        self._connect_task = asyncio.current_task()
        self._stack = AsyncExitStack()
        try:
            params = StdioServerParameters(command=self._command, args=self._args, env=self._env)
            read, write = await self._stack.enter_async_context(stdio_client(params))
            self._session = await self._stack.enter_async_context(ClientSession(read, write))
            await self._session.initialize()
        except BaseException:
            # MCP contexts contain task-local AnyIO cancel scopes. Unwind here,
            # in the original connecting task, not later via async-generator GC.
            await self.aclose()
            raise
        return self

    async def list_tools(self) -> list[McpToolSpec]:
        specs: list[McpToolSpec] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(100):
            resp = (
                await self._session.list_tools()
                if cursor is None
                else await self._session.list_tools(cursor=cursor)
            )
            for t in getattr(resp, "tools", None) or []:
                specs.append(
                    McpToolSpec(
                        name=t.name,
                        description=getattr(t, "description", "") or "",
                        input_schema=dict(
                            getattr(t, "input_schema", getattr(t, "inputSchema", None))
                            or _EMPTY_SCHEMA
                        ),
                    )
                )
            next_cursor = getattr(resp, "nextCursor", None)
            if next_cursor is None:
                next_cursor = getattr(resp, "next_cursor", None)
            if not next_cursor or str(next_cursor) in seen_cursors:
                break
            seen_cursors.add(str(next_cursor))
            cursor = str(next_cursor)
        return specs

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self._session.call_tool(name, arguments)
        raw_content = (
            result.get("content")
            if isinstance(result, Mapping)
            else getattr(result, "content", None)
        )
        text = _content_to_text(raw_content)
        is_error = bool(
            getattr(result, "isError", False)
            or getattr(result, "is_error", False)
            or (isinstance(result, Mapping) and (result.get("isError") or result.get("is_error")))
        )
        if is_error:
            raise RuntimeError(text or f"MCP tool {name!r} returned isError=true")
        return text

    async def aclose(self) -> None:
        stack = self._stack
        connect_task = self._connect_task
        self._stack = None
        self._session = None
        self._connect_task = None
        if stack is None:
            return
        try:
            await stack.aclose()
        except RuntimeError as exc:
            # AnyIO raises RuntimeError when an AsyncExitStack holding a cancel scope is closed
            # from a different asyncio Task than the one that called connect(). Avoid crashing
            # shutdown/teardown when callers close cross-task.
            if connect_task is not None and asyncio.current_task() is not connect_task:
                logger.warning("StdioMCPClient.aclose() called cross-task; ignoring AnyIO scope error: %s", exc)
            else:
                raise


_MAX_INLINE_BINARY_CHARS = 4096


def _format_content_block(block: Any) -> str:
    if isinstance(block, str):
        return block
    if isinstance(block, Mapping):
        text = block.get("text")
        if isinstance(text, str):
            return text
        data = block.get("data")
        if isinstance(data, str) and len(data) > _MAX_INLINE_BINARY_CHARS:
            label = str(block.get("mimeType") or block.get("mime_type") or block.get("type") or "binary")
            return f"[{label} content omitted, {len(data)} chars]"
        if isinstance(data, (bytes, bytearray)):
            label = str(block.get("mimeType") or block.get("mime_type") or block.get("type") or "binary")
            return f"[{label} content omitted, {len(data)} bytes]"
        return json.dumps(dict(block), ensure_ascii=False, default=str)
    text = getattr(block, "text", None)
    if isinstance(text, str):
        return text
    data = getattr(block, "data", None)
    if isinstance(data, str) and len(data) > _MAX_INLINE_BINARY_CHARS:
        label = str(
            getattr(block, "mimeType", None)
            or getattr(block, "mime_type", None)
            or getattr(block, "type", None)
            or "binary"
        )
        return f"[{label} content omitted, {len(data)} chars]"
    if isinstance(data, (bytes, bytearray)):
        label = str(
            getattr(block, "mimeType", None)
            or getattr(block, "mime_type", None)
            or getattr(block, "type", None)
            or "binary"
        )
        return f"[{label} content omitted, {len(data)} bytes]"
    return str(block)


def _content_to_text(content: Any) -> str:
    """Flatten an MCP tool result's content blocks to text (best-effort)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return _format_content_block(content)
    if isinstance(content, (bytes, bytearray)):
        return f"[binary content omitted, {len(content)} bytes]"
    parts: list[str] = []
    for block in content:
        parts.append(_format_content_block(block))
    return "\n".join(parts)
