from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from power_loop.contracts.errors import ToolNotFound, ToolValidationError
from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.pricing import PricingError, PricingSpec

ToolCallable = Callable[..., Any] | Callable[..., Awaitable[Any]]


def is_async_callable(handler):
    return inspect.iscoroutinefunction(handler) or (
        not inspect.isfunction(handler) and callable(handler)
        and inspect.iscoroutinefunction(cast(Any, handler).__call__)
    )


def _missing(definition, args):
    required = dict.fromkeys((*definition.required_params, *definition.input_schema.get("required", ())))
    return [name for name in required if name not in args]


def _call_sync_once(handler, args):
    """Choose the legacy mapping convention before invoking user code.

    A TypeError from inside a tool is an execution failure, never evidence
    that it is safe to repeat a potentially paid or state-changing call.
    Opaque callables use the documented keyword convention exactly once.
    """
    arguments = dict(args)
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return handler(**arguments)
    try:
        signature.bind(**arguments)
    except TypeError as keyword_error:
        try:
            signature.bind(arguments)
        except TypeError:
            raise keyword_error from None
        return handler(arguments)
    return handler(**arguments)


async def _call_async_once(handler, args):
    """Async counterpart to ``_call_sync_once`` supporting both ``(**kwargs)`` and ``(args: dict)``."""
    arguments = dict(args)
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return await handler(**arguments)
    try:
        signature.bind(**arguments)
    except TypeError as keyword_error:
        try:
            signature.bind(arguments)
        except TypeError:
            raise keyword_error from None
        return await handler(arguments)
    return await handler(**arguments)


class AsyncToolInSyncContext(TypeError):
    """Raised when ``ToolRegistry.invoke`` (sync) is called for a handler
    that is a coroutine function. The caller should use ``invoke_async``
    instead — silently returning the unawaited coroutine corrupts loop
    state and is the single most common cause of "tool seemed to succeed
    but did nothing" bugs.
    """


@dataclass(frozen=True)
class RegisteredTool:
    definition: ToolDefinition
    handler: ToolCallable
    is_async: bool = False
    runtime_binding: tuple[object, object, object] | None = None
    pricing: PricingSpec | None = None
    pricing_version: str | None = None


def async_capable_for(definition: Any, args: Mapping[str, Any] | None = None) -> bool:
    """这次调用可不可以异步跑（6.15.0：``async_capable`` 支持 action 粒度）。

    ``True``/``False`` 是工具级的老语义。给一组 action 名时，只有 ``args["action"]`` 命中
    这一组才算可异步——**拿不到 args 就一律判否**：同轮并发要在发起前就决定，宁可少并发一次，
    也不能把一个写 action 当成只读的并发出去。标错的代价不对称。
    """
    flag = getattr(definition, "async_capable", False)
    if isinstance(flag, bool):
        return flag
    if not flag:
        return False
    action = str((args or {}).get("action") or "").strip()
    return bool(action) and action in flag


def async_capable_actions(definition: Any) -> tuple[str, ...]:
    """标了 action 粒度时返回那几个 action 名（工具级 True/False 返回空）——只给文案用。"""
    flag = getattr(definition, "async_capable", False)
    return tuple(sorted(flag)) if not isinstance(flag, bool) and flag else ()


class ToolRegistry:
    """Open tool registry for dynamic bind/add/remove operations.

    Design goals:
    - Runtime dynamic registration for library users
    - Tool schema and handler decoupled but bound by the same name
    - One execution entry (`invoke`/`invoke_async`) with built-in required-param validation
    """

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, definition: ToolDefinition, handler: ToolCallable, *, overwrite: bool = False) -> None:
        from power_loop.runtime.tool_contracts import snapshot

        if not overwrite and definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name}")
        # Detect async at register time so ``invoke()`` can raise a clear
        # error without doing the call first. ``iscoroutinefunction``
        # covers ``async def``; for callable objects whose ``__call__`` is
        # async we additionally check that. Plain sync callables that
        # *happen* to return awaitables are still handled at call time by
        # ``invoke_async``.
        pricing = definition.pricing
        if not isinstance(pricing, PricingSpec):
            raise PricingError('tool_pricing_required:' + definition.name)
        version = pricing.version()
        if not isinstance(version, str) or not version or not isinstance(pricing.rule_id, str) or not pricing.rule_id:
            raise PricingError('tool_pricing_identity_invalid:' + definition.name)
        is_async = is_async_callable(handler)
        self._tools[definition.name] = RegisteredTool(
            definition=definition, handler=handler, is_async=is_async,
            runtime_binding=snapshot(handler, definition), pricing=pricing, pricing_version=version,
        )

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def definitions(self) -> list[ToolDefinition]:
        return [item.definition for item in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """Return a new registry with only the named tools (definition + handler).

        Unknown names are ignored. Used for per-call tool allowlisting so the
        model only sees a permitted subset — see ``StatefulAgentLoop.send(tools=...)``.
        The new registry shares handler callables (no rebinding).
        """
        wanted = set(names)
        new = ToolRegistry()
        for name, rt in self._tools.items():
            if name in wanted:
                # Preserve the original registration contract; subset must not
                # bless a changed implementation by taking a new snapshot.
                new._tools[name] = rt
        return new

    def to_openai_tools(self) -> list[dict[str, Any]]:
        defs = self.definitions()
        # Only a unique registered scheduler may advertise background submission.
        from power_loop.runtime.tool_contracts import background_allowed, resolve

        schedulers = [(name, implementation) for name in self.names()
                      if (implementation := resolve(self.get(name))) is not None
                      and "tool.background-submit.v1" in implementation.runtime_contract.capabilities]
        scheduler = schedulers[0] if len(schedulers) == 1 else None
        out: list[dict[str, Any]] = []
        for d in defs:
            t = d.to_openai_tool()
            if (scheduler is not None and d.async_capable and background_allowed(self.get(d.name))
                    and d.background_hint):
                acts = async_capable_actions(d)
                scope = ("（仅 action=" + "/".join(acts) + "）") if acts else ""
                t["function"]["description"] = (
                    str(t["function"]["description"])
                    + f"\n可异步{scope}：" + (scheduler[1].background_hint(d, scheduler_name=scheduler[0]) or "")
                )
            out.append(t)
        return out

    def validate(self, name: str, args: Mapping[str, Any]) -> str | None:
        """Validate tool name and arguments. Returns an error string or ``None``.

        This is a **legacy internal** method kept for the pipeline's
        ``execute_tool``; new code should call ``_raise_if_invalid`` or
        invoke directly and catch ``ToolNotFound`` / ``ToolValidationError``.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Unknown tool: {name}"

        missing = _missing(tool.definition, args)
        if missing:
            return f"Error: missing required parameter(s): {', '.join(missing)}"
        return None

    def _raise_if_invalid(self, name: str, args: Mapping[str, Any]) -> None:
        """Raise :class:`ToolNotFound` / :class:`ToolValidationError` if the
        tool or its args are invalid."""
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFound(name)

        missing = _missing(tool.definition, args)
        if missing:
            raise ToolValidationError(
                name, f"missing required parameter(s): {', '.join(missing)}",
            )

    def invoke(self, name: str, args: Mapping[str, Any]) -> Any:
        """Sync invocation. Raises :class:`ToolNotFound` if the tool is
        not registered, :class:`ToolValidationError` if args fail validation,
        and :class:`AsyncToolInSyncContext` if the handler is ``async def``.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFound(name)

        if tool.is_async:
            raise AsyncToolInSyncContext(
                f"Tool {name!r} has an async handler; call invoke_async() instead."
            )

        self._raise_if_invalid(name, args)

        handler = cast(Callable[..., Any], tool.handler)
        return _call_sync_once(handler, args)

    async def invoke_async(self, name: str, args: Mapping[str, Any]) -> Any:
        """Universal invocation entry. Raises :class:`ToolNotFound` if the
        tool is not registered, :class:`ToolValidationError` if args fail
        validation.

        Sync handlers run in a worker thread (``asyncio.to_thread``) so a
        slow tool — a blocking subprocess, a network call — never stalls the
        event loop and every other session on it. contextvars (runtime env,
        session identity) propagate into the thread. Handlers that must run
        on the loop thread should be ``async def``.
        """
        tool = self._tools.get(name)
        if tool is None:
            raise ToolNotFound(name)

        self._raise_if_invalid(name, args)

        handler = cast(Callable[..., Any], tool.handler)
        if tool.is_async:
            return await _call_async_once(handler, args)

        def _call_sync() -> Any:
            return _call_sync_once(handler, args)

        result = await asyncio.to_thread(_call_sync)
        if inspect.isawaitable(result):
            return await result
        return result


def build_registry(definitions: list[ToolDefinition], handlers: Mapping[str, ToolCallable]) -> ToolRegistry:
    registry = ToolRegistry()
    for definition in definitions:
        handler = handlers.get(definition.name)
        if handler is None:
            raise ValueError(f"Missing handler for tool definition: {definition.name}")
        registry.register(definition, handler)
    return registry


def validate_pricing(registered):
    if (registered is None or registered.pricing is None
            or registered.definition.pricing is not registered.pricing):
        raise PricingError('tool_pricing_binding_changed')
    return registered.pricing
