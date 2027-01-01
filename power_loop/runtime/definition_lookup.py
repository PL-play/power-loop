"""Host-injected specialist definition lookup protocol for ``spawn_agent``.

When ``spawn_agent(definition=...)`` or ``child_tasks.create(..., definition=...)`` is
invoked, ``power-loop`` delegates resolution of the named specialist definition to an
explicit host callback (``definition_lookup``).

Fail-closed by design: if no ``definition_lookup`` is configured on the tool, loop, or
``Runtime``, requesting a ``definition`` raises ``RuntimeRequestError("feature_unavailable", ...)``
instead of silently cloning the parent session.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import Any

from power_loop.agent.runtime_types import RuntimeRequestError
from power_loop.runtime.spec import AgentSpec

_FALLBACK_DEF_PROMPT = (
    "You are a specialist sub-agent. Complete the delegated task and return your final answer."
)


@dataclass(frozen=True)
class DefinitionLookupContext:
    """Context passed to a host ``definition_lookup`` callback."""

    definition: str
    loop: Any
    parent_descriptor: Any = None
    parent_session_id: str | None = None
    child_agent_depth: int = 1
    max_agent_depth: int = 1


@dataclass(frozen=True)
class ResolvedAgentDefinition:
    """Host-resolved specialist definition defaults plus optional child ``RuntimeDescriptor``.

    Scalar fields supply defaults that safe caller parameters (``name``, ``max_rounds``,
    ``thinking`` -> ``reason``, narrowed ``tools``/``skills``, appended ``system_prompt``)
    may override. When ``descriptor`` is supplied, ``child_tasks.create`` persists it as
    the base ``RuntimeDescriptor`` for the child session (preserving stack depth ceilings).
    """

    name: str | None = None
    system_prompt: str | None = None
    system_prompt_prefix: str | None = None
    tools: tuple[str, ...] | list[str] | None = None
    independent_tools: bool = True
    skills: tuple[str, ...] | list[str] | None = None
    max_rounds: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    model: str | None = None
    reason: bool | None = None
    reasoning_effort: str | None = None
    read_only: bool = False
    lifecycle: str = "linked"
    aliases: tuple[str, ...] | list[str] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    descriptor: Any = None


@dataclass(frozen=True)
class SubagentRoleSummary:
    """Compact summary entry returned by :meth:`DefinitionCatalog.list` and ``roles()``."""

    name: str
    description: str | None = None
    read_only: bool | None = None
    model: str | None = None
    aliases: tuple[str, ...] = ()


CatalogDefinitionLookup = Callable[
    [DefinitionLookupContext],
    Awaitable[ResolvedAgentDefinition | None] | ResolvedAgentDefinition | None,
]


@dataclass(frozen=True)
class DefinitionCatalog:
    """Host-injected catalog of pre-defined subagent roles with strict 3-state allowlist.

    ``allowed_definitions`` semantics:
    - ``None``: unrestricted (all roles in catalog permitted).
    - empty set (``len == 0``): forbids ALL ``--role`` pre-defined roles.
    - non-empty set: strict allowlist of permitted role names.
    """

    resolve: CatalogDefinitionLookup
    list: Callable[..., Awaitable[Sequence[SubagentRoleSummary]] | Sequence[SubagentRoleSummary]] | None = None
    allowed_definitions: AbstractSet[str] | None = None


DefinitionLookup = Callable[
    [DefinitionLookupContext],
    Awaitable[ResolvedAgentDefinition] | ResolvedAgentDefinition,
]


def resolve_definition_lookup(
    loop: Any,
    explicit: DefinitionLookup | None = None,
) -> DefinitionLookup | None:
    """Resolve the active ``definition_lookup`` callback (tool arg > loop > Runtime)."""
    if explicit is not None:
        return explicit
    loop_lookup = getattr(loop, "definition_lookup", None)
    if loop_lookup is not None:
        return loop_lookup
    worker = getattr(loop, "_runtime_worker", None)
    runtime = getattr(worker, "runtime", None)
    return getattr(runtime, "definition_lookup", None)


async def invoke_definition_lookup(
    lookup: DefinitionLookup | None,
    ctx: DefinitionLookupContext,
) -> ResolvedAgentDefinition:
    """Invoke ``lookup`` fail-closed and validate its return type."""
    if lookup is None:
        raise RuntimeRequestError(
            "feature_unavailable",
            f"cannot resolve definition {ctx.definition!r}: definition_lookup is not configured",
        )
    resolved = lookup(ctx)
    if inspect.isawaitable(resolved):
        resolved = await resolved
    if not isinstance(resolved, ResolvedAgentDefinition):
        raise RuntimeRequestError(
            "definition_unavailable",
            "definition_lookup must return a ResolvedAgentDefinition "
            f"(got {type(resolved).__name__})",
        )
    return resolved


def merge_resolved_definition(
    resolved: ResolvedAgentDefinition,
    *,
    definition_name: str,
    name: str | None = None,
    system_prompt: str | None = None,
    system_prompt_prefix: str | None = None,
    tools: Sequence[str] | None = None,
    skills: Sequence[str] | None = None,
    max_rounds: int | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    model: str | None = None,
    thinking: bool | None = None,
    output_schema: dict[str, Any] | None = None,
    auto_close: bool | None = None,
    note: str | None = None,
    subscriptions: Sequence[Mapping[str, Any]] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> AgentSpec:
    """Merge host-resolved definition defaults with safe caller overrides into an ``AgentSpec``."""
    eff_name = (
        (name or "").strip()
        or (resolved.name or "").strip()
        or definition_name.strip()
        or "delegate"
    )

    res_prefix = (resolved.system_prompt_prefix or "").strip() or None
    res_sp = (resolved.system_prompt or "").strip()
    caller_sp = (system_prompt or "").strip()

    if system_prompt_prefix is not None:
        if not isinstance(system_prompt_prefix, str):
            raise RuntimeRequestError("invalid_options", "system_prompt_prefix must be a string")
        override_prefix = system_prompt_prefix.strip() or None
        if res_prefix is not None:
            if override_prefix is not None and override_prefix != res_prefix:
                prefix: str | None = f"{res_prefix}\n\n{override_prefix}"
            else:
                prefix = res_prefix
        else:
            prefix = override_prefix
        body = "\n\n".join(part for part in (res_sp, caller_sp) if part)
        if not body and prefix is not None:
            body = prefix
            prefix = None
        elif not body:
            body = _FALLBACK_DEF_PROMPT
    elif res_prefix is not None:
        prefix = res_prefix
        body = "\n\n".join(part for part in (res_sp, caller_sp) if part)
        if not body:
            body = prefix
            prefix = None
    elif res_sp and caller_sp:
        # Preserve the definition's base prompt as fixed prefix; append caller role instructions.
        prefix = res_sp
        body = caller_sp
    else:
        prefix = None
        body = res_sp or caller_sp or _FALLBACK_DEF_PROMPT

    if tools is not None:
        if not isinstance(tools, (list, tuple)) or not all(isinstance(t, str) for t in tools):
            raise RuntimeRequestError("invalid_options", "tools must be a list of strings")
        caller_tools = [t.strip() for t in tools if t.strip()]
        if resolved.tools is not None:
            allowed_set = set(resolved.tools)
            extra = [t for t in caller_tools if t not in allowed_set]
            if extra:
                raise RuntimeRequestError(
                    "forbidden",
                    f"caller tools exceed resolved definition tool grant: {sorted(extra)}",
                )
        eff_tools: list[str] | None = caller_tools
    else:
        eff_tools = list(resolved.tools) if resolved.tools is not None else None

    if skills is not None:
        if not isinstance(skills, (list, tuple)) or not all(isinstance(s, str) for s in skills):
            raise RuntimeRequestError("invalid_options", "skills must be a list of strings")
        caller_skills = [s.strip() for s in skills if s.strip()]
        if resolved.skills is not None:
            allowed_skills = set(resolved.skills)
            extra_sk = [s for s in caller_skills if s not in allowed_skills]
            if extra_sk:
                raise RuntimeRequestError(
                    "forbidden",
                    f"caller skills exceed resolved definition skill grant: {sorted(extra_sk)}",
                )
        eff_skills: list[str] | None = caller_skills
    else:
        eff_skills = list(resolved.skills) if resolved.skills is not None else None

    if thinking is not None and not isinstance(thinking, bool):
        raise RuntimeRequestError("invalid_options", "thinking must be a boolean")
    if auto_close is not None and not isinstance(auto_close, bool):
        raise RuntimeRequestError("invalid_options", "auto_close must be a boolean")

    eff_max_rounds = (
        int(max_rounds)
        if max_rounds is not None
        else (int(resolved.max_rounds) if resolved.max_rounds is not None else 20)
    )
    eff_max_tokens = (
        int(max_tokens)
        if max_tokens is not None
        else (int(resolved.max_tokens) if resolved.max_tokens is not None else None)
    )
    eff_temperature = (
        float(temperature)
        if temperature is not None
        else (float(resolved.temperature) if resolved.temperature is not None else 0.0)
    )
    eff_model = (
        model.strip()
        if isinstance(model, str) and model.strip()
        else (resolved.model.strip() if isinstance(resolved.model, str) and resolved.model.strip() else None)
    )
    eff_reason = thinking if thinking is not None else resolved.reason
    eff_metadata = {
        **(dict(resolved.metadata) if resolved.metadata else {}),
        **(dict(extra_metadata) if extra_metadata else {}),
    }

    return AgentSpec(
        name=eff_name,
        system_prompt=body,
        system_prompt_prefix=prefix,
        tools=eff_tools,
        independent_tools=bool(resolved.independent_tools and resolved.tools is not None),
        skills=eff_skills,
        max_rounds=eff_max_rounds,
        max_tokens=eff_max_tokens,
        temperature=eff_temperature,
        model=eff_model,
        reason=eff_reason,
        output_schema=output_schema,
        lifecycle=resolved.lifecycle or "linked",
        auto_close=bool(auto_close) if auto_close is not None else False,
        note=note.strip() if isinstance(note, str) and note.strip() else None,
        subscriptions=[dict(s) for s in subscriptions] if subscriptions is not None else None,
        metadata=eff_metadata,
    )


__all__ = [
    "CatalogDefinitionLookup",
    "DefinitionCatalog",
    "DefinitionLookup",
    "DefinitionLookupContext",
    "ResolvedAgentDefinition",
    "SubagentRoleSummary",
    "invoke_definition_lookup",
    "merge_resolved_definition",
    "resolve_definition_lookup",
]
