"""Host-selected bounded-depth delegation policy; roles survive continuation/restart.

All Agent stack frames (agent_depth = 0..max_agent_depth) share identical execution
capabilities (workflow, background_run, timers, projection, finalize), bounded by
``max_agent_depth`` (default 1, configurable 1..5). An AgentSpec/prompt cannot widen
``max_agent_depth`` or choose a child's role.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from power_loop.core.agent_context import get_session_id

VALID_DELEGATION_POLICIES = ("single_level", "bounded_depth")
DEFAULT_MAX_AGENT_DEPTH = 1
MAX_CONFIGURABLE_AGENT_DEPTH = 5


def normalize_max_agent_depth(value: Any, *, default: int = DEFAULT_MAX_AGENT_DEPTH) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError("invalid_max_agent_depth")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_max_agent_depth") from exc
    if parsed < 1 or parsed > MAX_CONFIGURABLE_AGENT_DEPTH:
        raise ValueError(
            f"max_agent_depth must be between 1 and {MAX_CONFIGURABLE_AGENT_DEPTH}"
        )
    return parsed


def agent_depth_from_facts(
    parent_session_id: str | None, config: Mapping[str, Any] | None,
) -> int:
    cfg = config or {}
    raw = cfg.get("agent_depth")
    if raw is not None and not isinstance(raw, bool):
        parsed = int(raw)
        return max(1, parsed) if parent_session_id is not None else max(0, parsed)
    if parent_session_id is None:
        return 0
    return 1


def max_agent_depth_from_config(config: Mapping[str, Any] | None) -> int:
    cfg = config or {}
    return normalize_max_agent_depth(cfg.get("max_agent_depth"))


def finite_delegation(loop) -> bool:
    policy = getattr(getattr(loop, "config", None), "delegation_policy", "single_level")
    if policy not in VALID_DELEGATION_POLICIES:
        raise ValueError("invalid_delegation_policy")
    return True


def role_from_facts(parent_session_id: str | None, session_kind: str, config) -> str:
    if session_kind == "workflow_driver":
        return "workflow"
    cfg = config or {}
    if "workflow_node" in cfg:
        return "workflow_node"
    if parent_session_id is None:
        return "main"
    if "child_spec" in cfg or "agent_depth" in cfg or session_kind == "background":
        return "subagent"
    if session_kind == "agent":
        return "subagent"
    raise ValueError("execution_role_unavailable")


async def session_role(store, sid: str) -> str:
    row = await store._db.fetchone(
        f"SELECT parent_session_id,session_kind,descriptor_json FROM {store.t.sessions} "
        "WHERE session_id=?", (sid,),
    )
    if row is None:
        raise ValueError("execution_role_unavailable")
    config = json.loads(row["descriptor_json"]).get("config") or {}
    return role_from_facts(row["parent_session_id"], row["session_kind"], config)


async def _session_facts(loop, sid: str) -> tuple[str | None, str, dict[str, Any]]:
    ctx = getattr(loop, "_runtime_worker_context", None)
    if (
        ctx is not None
        and getattr(ctx, "session_id", None) == sid
        and getattr(ctx, "descriptor", None) is not None
    ):
        cfg = ctx.descriptor.config if isinstance(ctx.descriptor.config, Mapping) else {}
        return ctx.parent_session_id, ctx.descriptor.kind, dict(cfg)
    store = await loop._ensure_store()
    row = await store._db.fetchone(
        f"SELECT parent_session_id,session_kind,descriptor_json FROM {store.t.sessions} "
        "WHERE session_id=?", (sid,),
    )
    if row is None:
        raise ValueError("execution_role_unavailable")
    config = json.loads(row["descriptor_json"]).get("config") or {}
    return row["parent_session_id"], row["session_kind"], config


async def require_orchestration(loop, capability: str, *, sid: str | None = None) -> None:
    allowed_roles = {"workflow": ("main", "subagent"), "subagent": ("main", "subagent")}
    if capability not in allowed_roles:
        raise ValueError("unknown_orchestration_capability")
    if not finite_delegation(loop):
        return
    sid = get_session_id() or sid
    if not sid:
        raise ValueError("execution_role_unavailable")
    parent_sid, kind, config = await _session_facts(loop, sid)
    role = role_from_facts(parent_sid, kind, config)
    if role not in allowed_roles[capability] or kind != "agent":
        raise ValueError("execution_role_forbids_" + capability)
    if capability == "subagent":
        depth = agent_depth_from_facts(parent_sid, config)
        max_depth = max_agent_depth_from_config(config)
        if depth >= max_depth:
            raise ValueError("execution_role_forbids_subagent")


def role_tools(
    names,
    role: str,
    *,
    registry,
    agent_depth: int | None = None,
    max_agent_depth: int | None = None,
) -> list[str]:
    from .tool_contracts import ROLES, resolve

    if role not in ROLES:
        raise ValueError("execution_role_unavailable")
    eff_depth = (
        int(agent_depth) if agent_depth is not None
        else (0 if role == "main" else 1)
    )
    eff_max = normalize_max_agent_depth(max_agent_depth)
    result = []
    for name in names:
        registered = registry.get(name) if registry is not None else None
        implementation = resolve(registered)
        if implementation is None:
            result.append(name)
            continue
        contract = implementation.runtime_contract
        if role not in contract.allowed_roles:
            continue
        if (
            contract.key == "sdk.subagent"
            or "subagent_spawn" in contract.capabilities
            or "subagent_manage" in contract.capabilities
        ) and eff_depth >= eff_max:
            continue
        if (
            "workflow_run" in contract.capabilities
            or "workflow_message" in contract.capabilities
            or "workflow_manage" in contract.capabilities
            or "workflow_cli" in contract.capabilities
        ) and (role == "workflow_node" or eff_depth >= eff_max):
            continue
        result.append(name)
    return result


async def require_timer_creation(loop, *, sid: str | None = None) -> None:
    """Allow timers for any open non-workflow_node agent session (main or subagent).

    Still forbids workflow_node / workflow_driver / background sessions, and forbids
    a child session from arming a timer on another session (e.g. its parent).
    """
    if loop is None or not finite_delegation(loop):
        return
    caller_sid = get_session_id()
    if caller_sid and sid and sid != caller_sid:
        parent_sid, kind, config = await _session_facts(loop, caller_sid)
        if role_from_facts(parent_sid, kind, config) != "main":
            raise ValueError("execution_role_forbids_timer")
    sessions = {value for value in (caller_sid, sid) if value}
    if not sessions:
        raise ValueError("execution_role_unavailable")
    for session in sessions:
        parent_sid, kind, config = await _session_facts(loop, session)
        role = role_from_facts(parent_sid, kind, config)
        if role not in ("main", "subagent") or kind != "agent":
            raise ValueError("execution_role_forbids_timer")
