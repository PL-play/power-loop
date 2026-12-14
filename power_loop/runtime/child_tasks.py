"""Deterministic child session lifecycle operations (Design 265 M2).

``spawn_agent`` owns downward Parent -> Child lifecycle control exclusively:
``create | list | status | messages | cancel | close``.
Bidirectional Parent <-> Child messaging lives in ``power_loop.runtime.agent_messaging`` (``ask_agent``).
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import Any

from power_loop.agent.runtime_types import (
    InputRef,
    RequestOptions,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    plain,
    sha256_canonical,
)

from .invocation import current_invocation

log = logging.getLogger(__name__)

# Host reference default (SDK leaves max_active_children uncapped unless configured by host/descriptor).
DEFAULT_MAX_ACTIVE_CHILDREN = 3
MAX_CONFIGURABLE_ACTIVE_CHILDREN = 16
MAX_MESSAGES_LIMIT = 30
_MSG_CONTENT_PREVIEW_CHARS = 1200


def parse_strict_int(
    value: Any,
    *,
    name: str,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    clamp_max: bool = False,
) -> int:
    if value is None:
        if default is None:
            raise RuntimeRequestError("invalid_options", f"{name} is required")
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise RuntimeRequestError("invalid_options", f"{name} must be an integer")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise RuntimeRequestError("invalid_options", f"{name} must be an integer")
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise RuntimeRequestError("invalid_options", f"{name} must be an integer") from exc
    else:
        parsed = int(value)
    if minimum is not None and parsed < minimum:
        raise RuntimeRequestError("invalid_options", f"{name} must be >= {minimum}")
    if maximum is not None and parsed > maximum:
        if clamp_max:
            return maximum
        raise RuntimeRequestError("invalid_options", f"{name} must be <= {maximum}")
    return parsed


def normalize_max_active_children(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("invalid_max_active_children")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_max_active_children") from exc
    if parsed < 1 or parsed > MAX_CONFIGURABLE_ACTIVE_CHILDREN:
        raise ValueError(
            f"max_active_children must be between 1 and {MAX_CONFIGURABLE_ACTIVE_CHILDREN}"
        )
    return parsed


async def tool_actor(loop):
    from .task_runtime import current_session_send

    binding = current_session_send(loop.store, loop._runtime_worker_context.session_id)
    if binding is None:
        raise RuntimeRequestError("invalid_options", "session tool call required")
    sid = binding.session_id
    host = getattr(loop, "_host_command", None)
    if host is not None:
        seq = host["message_seq"]
        call_id = f"inline:{loop._runtime_worker_context.input_ref.message_id}:{max(1, host['next_child'])}"
    else:
        seq, call_id = current_invocation(sid)
    if seq is None or not call_id:
        raise RuntimeRequestError("invalid_options", "persisted tool call required")
    ref = await loop.store.message_ref(sid, seq)
    actor = TrustedActor(
        loop._runtime_worker_context.actor.tenant_id,
        loop._runtime_worker_context.actor.principal_id,
        sid,
        ref,
        call_id,
    )
    return binding, actor


async def count_active_direct_children(
    port, parent_sid: str, *, exclude_session_id: str | None = None,
) -> int:
    """Count active direct child agent sessions (running, queued, waking, or waiting_continuation)."""
    params: list[Any] = [parent_sid]
    excl_sql = ""
    if exclude_session_id:
        excl_sql = "AND c.session_id<>? "
        params.append(exclude_session_id)
    row = await port.db.fetchone(
        f"SELECT COUNT(*) AS cnt FROM {port.s} c "
        "WHERE c.parent_session_id=? AND c.session_kind='agent' AND c.lifecycle='open' "
        f"{excl_sql}"
        "AND ("
        "  c.execution_state IN ('queued','running') "
        "  OR c.wake_pending_count>0 "
        "  OR EXISTS ("
        f"    SELECT 1 FROM {port.q} q "
        "    WHERE q.session_id=c.session_id "
        "      AND q.status='waiting_continuation' "
        "      AND q.terminal_status IS NULL"
        "  )"
        ")",
        tuple(params),
    )
    return int(row["cnt"]) if row is not None else 0


async def _require_direct_agent_child(loop, sid: str):
    from .execution_roles import require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    clean_sid = str(sid or "").strip()
    if not clean_sid:
        raise RuntimeRequestError("invalid_options", "sub_session is required")
    if clean_sid == actor.session_id:
        raise RuntimeRequestError("forbidden", "cannot target own session")
    target = TargetRef(loop.store.store_id, clean_sid)
    port = loop._runtime_worker.inputs
    session = await port.authorize(port.db, target, actor)
    cfg = json.loads(session["descriptor_json"]).get("config") or {}
    if (
        session["parent_session_id"] != actor.session_id
        or session["session_kind"] != "agent"
        or "workflow_node" in cfg
    ):
        raise RuntimeRequestError(
            "forbidden",
            "target must be a direct agent child session",
        )
    return actor, target, session, cfg


def _child_metadata(cfg: Mapping[str, Any]) -> tuple[str | None, str | None, int]:
    spec = cfg.get("child_spec") if isinstance(cfg.get("child_spec"), Mapping) else {}
    raw_name = spec.get("name")
    name = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
    raw_note = spec.get("note")
    note = str(raw_note).strip() if isinstance(raw_note, str) and raw_note.strip() else None
    raw_depth = cfg.get("agent_depth")
    depth = int(raw_depth) if raw_depth is not None and not isinstance(raw_depth, bool) else 1
    return name, note, max(1, depth)


async def create(
    loop,
    spec=None,
    task="",
    *,
    on_created=None,
    max_active_children: int | None = None,
    definition: str | None = None,
    definition_lookup=None,
    definition_overrides: Mapping[str, Any] | None = None,
    base_descriptor=None,
):
    from power_loop.core.agent_context import get_effective_tools

    from .definition_lookup import (
        DefinitionLookupContext,
        invoke_definition_lookup,
        merge_resolved_definition,
        resolve_definition_lookup,
    )
    from .execution_roles import (
        agent_depth_from_facts,
        max_agent_depth_from_config,
        require_orchestration,
        role_tools,
    )
    from .spec import _child_config

    await require_orchestration(loop, "subagent")
    host = getattr(loop, "_host_command", None)
    if host is not None:
        if host["next_child"] >= 1000:
            from power_loop.agent.runtime_types import CapacityError
            raise CapacityError()
        host["next_child"] += 1
    binding, actor = await tool_actor(loop)
    parent = TargetRef(loop.store.store_id, actor.session_id)
    parent_ctx = loop._runtime_worker_context
    parent_descriptor = parent_ctx.descriptor
    parent_cfg = plain(parent_descriptor.config)
    parent_agent_depth = agent_depth_from_facts(parent_ctx.parent_session_id, parent_cfg)
    max_agent_depth = max_agent_depth_from_config(parent_cfg)
    child_agent_depth = parent_agent_depth + 1
    if child_agent_depth > max_agent_depth:
        raise ValueError("execution_role_forbids_subagent")

    parent_cap = normalize_max_active_children(parent_cfg.get("max_active_children"))
    arg_cap = normalize_max_active_children(max_active_children)
    if parent_cap is not None and arg_cap is not None:
        eff_max_children = min(parent_cap, arg_cap)
    else:
        eff_max_children = parent_cap if parent_cap is not None else arg_cap
    if eff_max_children is not None:
        deterministic_sid = "ses_" + sha256_canonical([
            "child", parent.store_id, parent.session_id, actor.call_ref.to_dict(), actor.tool_call_id,
        ])[:56]
        active_count = await count_active_direct_children(
            loop._runtime_worker.inputs, parent.session_id, exclude_session_id=deterministic_sid,
        )
        if active_count >= eff_max_children:
            raise RuntimeRequestError(
                "capacity_exceeded",
                f"active direct child agent limit reached ({active_count}/{eff_max_children}); "
                "wait for a child to finish or close one via spawn_agent(action='close')",
            )

    clean_def = definition.strip() if isinstance(definition, str) and definition.strip() else None
    if clean_def is not None:
        lookup = resolve_definition_lookup(loop, definition_lookup)
        resolved = await invoke_definition_lookup(
            lookup,
            DefinitionLookupContext(
                definition=clean_def,
                loop=loop,
                parent_descriptor=parent_descriptor,
                parent_session_id=parent.session_id,
                child_agent_depth=child_agent_depth,
                max_agent_depth=max_agent_depth,
            ),
        )
        if spec is None:
            spec = merge_resolved_definition(
                resolved,
                definition_name=clean_def,
                **(dict(definition_overrides) if definition_overrides else {}),
            )
        if base_descriptor is None and resolved.descriptor is not None:
            base_descriptor = resolved.descriptor

    if spec is None:
        raise RuntimeRequestError("invalid_options", "AgentSpec or definition is required")

    names = list(loop.tool_registry.names()) if loop.tool_registry else []
    effective = get_effective_tools()
    allowed = [name for name in names if effective is None or name in effective]
    if spec.tools is not None:
        if spec.independent_tools:
            allowed = list(spec.tools)
        else:
            missing = set(spec.tools) - set(allowed)
            if missing:
                raise RuntimeRequestError("forbidden", "child tools exceed the current tool grant")
            allowed = list(spec.tools)
    allowed = role_tools(
        allowed,
        "subagent",
        registry=loop.tool_registry,
        agent_depth=child_agent_depth,
        max_agent_depth=max_agent_depth,
    )
    config = _child_config(spec, loop)
    if base_descriptor is not None:
        if getattr(base_descriptor, "kind", None) != "agent":
            raise RuntimeRequestError(
                "invalid_options",
                "resolved definition descriptor must have kind='agent'",
            )
        template_descriptor = base_descriptor
        template_cfg = plain(base_descriptor.config)
        opt_fields = {
            "model": spec.model if spec.model is not None else template_cfg.get("model"),
            "temperature": config.temperature,
            "max_tokens": spec.max_tokens if spec.max_tokens is not None else template_cfg.get("max_tokens"),
            "max_rounds": config.max_rounds,
            "max_tokens_per_run": config.max_tokens_per_run,
            "system_prompt": config.system_prompt,
            "response_format": config.response_format,
            "reason": spec.reason,
        }
    else:
        template_descriptor = parent_descriptor
        template_cfg = parent_cfg
        opt_fields = {
            name: getattr(config, name)
            for name in (
                "model", "temperature", "max_tokens", "max_rounds", "max_tokens_per_run",
                "system_prompt", "response_format", "reason",
            )
        }
    options = RequestOptions(tools=allowed, **opt_fields)
    child_config = {
        **template_cfg,
        "agent_depth": child_agent_depth,
        "max_agent_depth": max_agent_depth,
        "child_spec": asdict(spec),
        "child_options": plain(options),
    }
    if base_descriptor is not None:
        if "max_active_children" not in template_cfg and eff_max_children is not None:
            child_config["max_active_children"] = eff_max_children
    elif eff_max_children is not None:
        child_config["max_active_children"] = eff_max_children
    descriptor = replace(template_descriptor, config=child_config)
    target, start, receipt = await loop._runtime_worker.inputs.create_child(
        descriptor,
        parent=parent,
        actor=actor,
        call_ref=actor.call_ref,
        tool_call_id=actor.tool_call_id,
        body=task,
        cancel_propagation="linked" if spec.lifecycle == "linked" else "independent",
        require_assistant_call=host is None,
    )
    if on_created is not None:
        on_created(target, int(config.max_rounds))
    client = loop._runtime_worker.runtime.client
    await client._notify(target, start.message_id, start, ["work", "activation"])
    if client.wake_transport is not None:
        try:
            await client.wake_transport.publish_wake(target.session_id)
        except Exception:
            log.warning("wake_transport publish_wake failed for %s", target.session_id, exc_info=True)
    receipt_out = {
        "target_ref": plain(target),
        "input_ref": plain(start),
        "session_id": target.session_id,
        "run_id": start.message_id,
        "agent_depth": child_agent_depth,
        "status": "accepted",
        "newly_accepted": receipt.newly_accepted,
        "mode": "create",
    }
    if spec.note and spec.note.strip():
        receipt_out["note"] = spec.note.strip()
    return receipt_out


async def list_children(
    loop, *, include_closed: bool = False, limit: int = 50,
) -> dict[str, Any]:
    from .execution_roles import require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    port = loop._runtime_worker.inputs
    eff_limit = parse_strict_int(limit, name="limit", default=50, minimum=1, maximum=100, clamp_max=True)
    closed_clause = "" if include_closed else "AND s.lifecycle<>'closed' "
    rows = await port.db.fetchall(
        "SELECT s.session_id,s.lifecycle,s.execution_state,s.send_index,s.descriptor_json,"
        "s.cancel_reason,s.created_at,s.updated_at,s.wake_pending_count,"
        "EXISTS("
        f"  SELECT 1 FROM {port.q} q "
        "  WHERE q.session_id=s.session_id "
        "    AND q.status='waiting_continuation' "
        "    AND q.terminal_status IS NULL"
        ") AS awaiting_continuation "
        f"FROM {port.s} s "
        "WHERE s.parent_session_id=? AND s.session_kind='agent' "
        "AND s.tenant_id=? AND s.principal_id=? "
        f"{closed_clause}"
        "ORDER BY s.created_at DESC, s.session_id DESC LIMIT ?",
        (actor.session_id, actor.tenant_id, actor.principal_id, eff_limit),
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        cfg = json.loads(row["descriptor_json"]).get("config") or {}
        if "workflow_node" in cfg:
            continue
        name, note, depth = _child_metadata(cfg)
        items.append({
            "session_id": str(row["session_id"]),
            "name": name,
            "note": note,
            "agent_depth": depth,
            "lifecycle": str(row["lifecycle"]),
            "execution_state": str(row["execution_state"]),
            "awaiting_continuation": bool(row["awaiting_continuation"]),
            "wake_pending_count": int(row["wake_pending_count"]),
            "send_index": int(row["send_index"]),
            "cancel_reason": row["cancel_reason"],
            "created_at": int(row["created_at"]),
            "updated_at": int(row["updated_at"]),
        })
    return {
        "action": "list",
        "parent_session_id": actor.session_id,
        "count": len(items),
        "children": items,
    }


async def child_status(loop, sid: str) -> dict[str, Any]:
    actor, target, row, cfg = await _require_direct_agent_child(loop, sid)
    port = loop._runtime_worker.inputs
    name, note, depth = _child_metadata(cfg)
    waiting_row = await port.db.fetchone(
        f"SELECT 1 AS present FROM {port.q} "
        "WHERE session_id=? AND status='waiting_continuation' AND terminal_status IS NULL LIMIT 1",
        (target.session_id,),
    )
    active_sub_children = await port.db.fetchone(
        f"SELECT COUNT(*) AS cnt FROM {port.s} c "
        "WHERE c.parent_session_id=? AND c.lifecycle='open' "
        "AND ("
        "  c.execution_state IN ('queued','running') "
        "  OR c.wake_pending_count>0 "
        "  OR EXISTS ("
        f"    SELECT 1 FROM {port.q} q "
        "    WHERE q.session_id=c.session_id "
        "      AND q.status='waiting_continuation' "
        "      AND q.terminal_status IS NULL"
        "  )"
        ")",
        (target.session_id,),
    )
    route = json.loads(row["result_route_json"]) if row["result_route_json"] else {}
    active_timers = 0
    if isinstance(route, dict) and route.get("has_timers"):
        active_timers = len(await loop.store.list_timers(target.session_id))
    start_status = None
    start_id = row["start_input_message_id"]
    if start_id:
        start_ref = InputRef(target.store_id, target.session_id, str(start_id))
        insp = await port.inspect(start_ref, actor=actor)
        start_status = {
            "input_id": str(start_id),
            "input_state": insp.input_state,
            "terminal_status": insp.terminal_status,
            "send_index": insp.send_index,
        }
    return {
        "action": "status",
        "session_id": target.session_id,
        "name": name,
        "note": note,
        "agent_depth": depth,
        "lifecycle": str(row["lifecycle"]),
        "execution_state": str(row["execution_state"]),
        "awaiting_continuation": waiting_row is not None,
        "wake_pending_count": int(row["wake_pending_count"]),
        "send_index": int(row["send_index"]),
        "latest_seq": max(0, int(row["next_seq"]) - 1),
        "active_subtasks": int(active_sub_children["cnt"]) if active_sub_children is not None else 0,
        "active_timers": active_timers,
        "start_input": start_status,
        "cancel_reason": row["cancel_reason"],
        "updated_at": int(row["updated_at"]),
    }


async def child_messages(
    loop, sid: str, *, after_seq: int | None = None, limit: int = 10,
) -> dict[str, Any]:
    _actor, target, row, cfg = await _require_direct_agent_child(loop, sid)
    port = loop._runtime_worker.inputs
    eff_limit = parse_strict_int(
        limit, name="limit", default=10, minimum=1, maximum=MAX_MESSAGES_LIMIT, clamp_max=True,
    )
    if after_seq is not None:
        seq_lo = parse_strict_int(after_seq, name="after_seq", minimum=0)
        rows = await port.db.fetchall(
            f"SELECT seq,role,name,content,tool_calls_json,send_index,created_at "
            f"FROM {loop.store.t.messages} "
            "WHERE session_id=? AND state='active' AND seq>? "
            "ORDER BY seq ASC LIMIT ?",
            (target.session_id, seq_lo, eff_limit),
        )
    else:
        rows = await port.db.fetchall(
            f"SELECT seq,role,name,content,tool_calls_json,send_index,created_at "
            f"FROM {loop.store.t.messages} "
            "WHERE session_id=? AND state='active' "
            "ORDER BY seq DESC LIMIT ?",
            (target.session_id, eff_limit),
        )
        rows = list(reversed(rows))

    messages: list[dict[str, Any]] = []
    for m in rows:
        raw_content = m["content"] or ""
        text = str(raw_content)
        if len(text) > _MSG_CONTENT_PREVIEW_CHARS:
            text = text[:_MSG_CONTENT_PREVIEW_CHARS] + "...(truncated)"
        item: dict[str, Any] = {
            "seq": int(m["seq"]),
            "role": str(m["role"]),
            "send_index": int(m["send_index"]) if m["send_index"] is not None else None,
            "content": text,
        }
        if m["name"]:
            item["name"] = str(m["name"])
        if m["tool_calls_json"]:
            try:
                parsed_calls = json.loads(m["tool_calls_json"])
            except Exception:
                parsed_calls = []
            if isinstance(parsed_calls, list) and parsed_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.get("id"),
                        "name": (tc.get("function") or {}).get("name") if isinstance(tc.get("function"), dict) else tc.get("name"),
                    }
                    for tc in parsed_calls if isinstance(tc, dict)
                ]
        messages.append(item)

    name, _note, depth = _child_metadata(cfg)
    return {
        "action": "messages",
        "session_id": target.session_id,
        "name": name,
        "agent_depth": depth,
        "latest_seq": max(0, int(row["next_seq"]) - 1),
        "count": len(messages),
        "messages": messages,
    }


async def cancel_child(
    loop, sid: str, *, reason: str | None = None, note: str | None = None,
) -> dict[str, Any]:
    actor, target, row, _cfg = await _require_direct_agent_child(loop, sid)
    eff_reason = (reason or "").strip() or (note or "").strip() or "cancelled by parent"
    client = loop._runtime_worker.runtime.client
    receipt = await client.cancel(
        target,
        actor=actor,
        scope="subtree",
        only_linked=False,
        reason=eff_reason,
    )
    out: dict[str, Any] = {
        "action": "cancel",
        "session_id": target.session_id,
        "state": receipt.state,
        "lifecycle": str(row["lifecycle"]),
        "reason": eff_reason,
    }
    if note and note.strip():
        out["note"] = note.strip()
    return out


async def close_child(
    loop, sid: str, *, reason: str | None = None, note: str | None = None,
) -> dict[str, Any]:
    actor, target, _row, _cfg = await _require_direct_agent_child(loop, sid)
    eff_reason = (reason or "").strip() or (note or "").strip() or "closed by parent"
    client = loop._runtime_worker.runtime.client
    status = await client.set_lifecycle(
        target,
        "closed",
        actor=actor,
        inflight="abort",
        subtree="all",
        reason=eff_reason,
        close_descendants=True,
    )
    out: dict[str, Any] = {
        "action": "close",
        "session_id": target.session_id,
        "lifecycle": status.lifecycle,
        "stopped_descendant_ids": list(status.stopped_descendant_ids),
        "voided_pending_inputs": int(status.voided_pending_inputs),
        "reason": eff_reason,
    }
    if note and note.strip():
        out["note"] = note.strip()
    return out
