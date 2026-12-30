"""Asynchronous downward child-agent lifecycle & subtree observability tool (Design 265 M2 / Design 275).

``spawn_agent`` manages direct child lifecycle, read-only subtree inspection, and event subscriptions:
``create | list | tree | status | messages | subscribe | unsubscribe | cancel | close``.
For bidirectional Parent <-> Child messaging, use ``message_agent``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from power_loop.contracts.tools import ToolDefinition
from power_loop.core.agent_context import get_current_loop
from power_loop.runtime.pricing import Free
from power_loop.runtime.spec import (
    AgentSpec,
    AgentSpecError,
    normalize_output_schema,
)

DEFAULT_MAX_ROUNDS = 20

SPAWN_AGENT_DEFINITION = ToolDefinition(
    pricing=Free("composite"),
    name="spawn_agent",
    description=(
        "Manage async child agents & descendant subtree: create/list/tree/status/messages/"
        "subscribe/unsubscribe/cancel/close. "
        "subscribe DSL: \"<L2|L2+|L2..3> [def:a,b] [name:x] [on:completed,tool_failed] "
        "[tools:bash] [passive:spawned] [wake:10s|0s|passive|steer] [ttl:10m|forever] "
        "[future:on|off]\" (';' for multi), Rule/Rule[] JSON, or 'none'. "
        "Incoming events: \"[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]\". "
        "Use message_agent for Parent <-> Child messages."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "list", "tree", "status", "messages", "subscribe", "unsubscribe", "cancel", "close"],
                "default": "create",
                "description": (
                    "Action: create (needs task), list, tree (optional sub_session), "
                    "status (needs sub_session), messages (needs sub_session), "
                    "subscribe (sub_session defaults to 'all'), unsubscribe (sub_session defaults to 'all'), "
                    "cancel (needs sub_session), close (needs sub_session)."
                ),
            },
            "sub_session": {
                "type": "string",
                "description": (
                    "Target session_id (or 'all' for subscribe/unsubscribe; omit on subscribe/unsubscribe to default 'all'; "
                    "read-only tree/status/messages also accept name/definition alias)."
                ),
            },
            "subscribe": {
                "anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}],
                "description": (
                    "create/subscribe/unsubscribe: DSL string (';' for multi), structured Rule object, or mixed array. "
                    "Use 'none' or [] on create to suppress default_subscribe; on unsubscribe removes matching exact sub_id(s)."
                ),
            },
            "sub_id": {
                "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                "description": "unsubscribe only: sub_id, array of sub_ids, or '*' (omit sub_id & subscribe to clear all).",
            },
            "task": {
                "type": "string",
                "description": "create only: clear task instructions, input locations, and expected result.",
            },
            "name": {
                "type": "string",
                "description": "create only: optional short label for the child agent.",
            },
            "definition": {
                "type": "string",
                "description": "create only: optional specialist agent definition name resolved via host definition_lookup.",
            },
            "system_prompt": {
                "type": "string",
                "description": "create only: optional role instructions (appended after any system_prompt_prefix or definition base prompt).",
            },
            "system_prompt_prefix": {
                "type": "string",
                "description": (
                    "create only: optional additional prefix prepended to system_prompt "
                    "(appended after any host-configured mandatory default prefix)."
                ),
            },
            "tools": {
                "type": "array",
                "items": {"type": "string"},
                "description": "create only: optional whitelist of tool names (narrowing parent or definition grant).",
            },
            "max_rounds": {
                "type": "integer",
                "description": f"create only: maximum rounds (default {DEFAULT_MAX_ROUNDS}, min 1).",
            },
            "thinking": {
                "type": "boolean",
                "description": "create only: optional thinking/CoT toggle (true=enable, false=disable; defaults to definition or parent).",
            },
            "output_schema": {
                "type": "object",
                "description": "create only: optional JSON Schema (root type=object) for structured JSON output.",
            },
            "auto_close": {
                "type": "boolean",
                "default": False,
                "description": (
                    "create only: when true (for ephemeral/one-off tasks), automatically soft-close "
                    "this child after it cleanly finishes and delivers its final agent_result "
                    "(if the child finished with an unclosed child->parent message_agent, it still "
                    "closes cleanly while retaining 1 automatic rewake quota so you can reply via "
                    "message_agent to wake and continue it once; stays open if it fails or has "
                    "active sub-children/timers; instruct the child to "
                    "save durable outputs to workspace files such as briefs/<topic>.md)."
                ),
            },
            "include_closed": {
                "type": "boolean",
                "description": "list/tree only: include closed sessions (default false).",
            },
            "max_depth": {
                "type": "integer",
                "description": "tree only: maximum descendant depth to traverse (default 4, range 1..6).",
            },
            "state_filter": {
                "type": "string",
                "enum": ["all", "active", "running", "waiting", "failed"],
                "description": "tree only: filter nodes by phase_state category (default 'all').",
            },
            "include": {
                "type": "array",
                "items": {"type": "string", "enum": ["todo", "notes", "messages", "subtasks", "timers", "artifacts"]},
                "description": "status only: optional list of sections to include (defaults to all).",
            },
            "recent_messages": {
                "type": "integer",
                "description": "status only: number of recent messages to embed (default 5, range 0..20).",
            },
            "after_seq": {
                "type": "integer",
                "description": "messages only: return active messages with seq > after_seq (mutually exclusive with before_seq).",
            },
            "before_seq": {
                "type": "integer",
                "description": "messages only: return active messages with seq < before_seq (mutually exclusive with after_seq).",
            },
            "roles": {
                "type": "array",
                "items": {"type": "string", "enum": ["user", "assistant", "tool", "system"]},
                "description": "messages only: filter to matching message roles.",
            },
            "tool_name": {
                "type": "string",
                "description": "messages only: filter to tool calls or tool results matching this tool name.",
            },
            "contains": {
                "type": "string",
                "description": "messages only: case-insensitive substring match against redacted message text/tool summaries.",
            },
            "max_chars": {
                "type": "integer",
                "description": "tree/status/messages only: hard JSON response char budget (range 500..16000).",
            },
            "limit": {
                "type": "integer",
                "description": "list/messages only: maximum items to return (list default 50 max 100; messages default 10 max 50).",
            },
            "reason": {
                "type": "string",
                "description": "cancel/close only: optional reason for interrupting or closing the child.",
            },
            "note": {
                "type": "string",
                "description": (
                    "Concise memo describing the delegated task or lifecycle action "
                    "(retained in receipts and projected history after context distillation)."
                ),
            },
        },
        "required": [],
    },
    required_params=(),
    # design/124 §8.4: a stop gives the sub-agent subtask_s to wind down instead of killing it.
    interrupt="background",
)


# ── handler ───────────────────────────────────────────────────────────────


_DEFAULT_SUB_SYSTEM_PROMPT = (
    "You are a delegated sub-agent. Complete the task the parent gave you, "
    "be concise, and return your final answer in the last assistant message."
)


async def _handle_spawn_agent(
    *,
    _require_note: bool = False,
    _default_system_prompt_prefix: str | None = None,
    _max_active_children: int | None = None,
    _definition_lookup: Any = None,
    _enable_subscriptions: bool = True,
    _default_coalesce_seconds: int = 10,
    **kwargs: Any,
) -> str:
    loop = get_current_loop()
    if loop is None:
        return (
            "Error: spawn_agent must be invoked from inside an active "
            "StatefulAgentLoop run."
        )
    raw_note = kwargs.get("note")
    if raw_note is not None and not isinstance(raw_note, str):
        return "Error: 'note' must be a non-empty string."
    note = raw_note.strip() if isinstance(raw_note, str) else ""
    raw_action = kwargs.get("action")
    if raw_action is None:
        action = "create"
    elif isinstance(raw_action, str):
        action = raw_action.strip()
    else:
        return (
            "Error: action must be a string "
            "(create, list, tree, status, messages, subscribe, unsubscribe, cancel, close)."
        )

    if action == "send":
        return (
            "Error: spawn_agent(action='send') has been retired; "
            "use message_agent(target_session_id='<sub_session>', ...) to send messages or instructions to a child agent."
        )
    if action not in {"create", "list", "tree", "status", "messages", "subscribe", "unsubscribe", "cancel", "close"}:
        return "Error: action must be one of create, list, tree, status, messages, subscribe, unsubscribe, cancel, close."
    if not _enable_subscriptions and action in {"subscribe", "unsubscribe"}:
        return f"Error: feature_unavailable: spawn_agent(action='{action}') is disabled (enable_subscriptions=False)."

    if _require_note and action in {"create", "cancel", "close"} and not note:
        return (
            f"Error: spawn_agent(action='{action}') requires a non-empty 'note' "
            "(concise memo retained after context projection)."
        )

    from power_loop.runtime import child_tasks

    if action == "list":
        raw_inc = kwargs.get("include_closed")
        if raw_inc is not None and not isinstance(raw_inc, bool):
            return "Error: include_closed must be a boolean."
        try:
            out = await child_tasks.list_children(
                loop,
                include_closed=raw_inc is True,
                limit=kwargs.get("limit"),
            )
            return json.dumps(out, ensure_ascii=False)
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "tree":
        raw_sid = kwargs.get("sub_session")
        if raw_sid is not None and not isinstance(raw_sid, str):
            return "Error: sub_session must be a string."
        raw_inc = kwargs.get("include_closed")
        if raw_inc is not None and not isinstance(raw_inc, bool):
            return "Error: include_closed must be a boolean."
        raw_sf = kwargs.get("state_filter")
        if raw_sf is not None and not isinstance(raw_sf, str):
            return "Error: state_filter must be a string."
        try:
            out = await child_tasks.child_tree(
                loop,
                raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else None,
                max_depth=kwargs.get("max_depth"),
                state_filter=raw_sf if raw_sf is not None else "all",
                include_closed=raw_inc is True,
                max_chars=kwargs.get("max_chars"),
            )
            return json.dumps(out, ensure_ascii=False, separators=(",", ":"))
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "status":
        raw_sid = kwargs.get("sub_session")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid:
            return "Error: status requires sub_session."
        try:
            return json.dumps(
                await child_tasks.child_status(
                    loop,
                    sid,
                    include=kwargs.get("include"),
                    recent_messages=kwargs.get("recent_messages"),
                    max_chars=kwargs.get("max_chars"),
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "messages":
        raw_sid = kwargs.get("sub_session")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid:
            return "Error: messages requires sub_session."
        try:
            return json.dumps(
                await child_tasks.child_messages(
                    loop,
                    sid,
                    after_seq=kwargs.get("after_seq"),
                    before_seq=kwargs.get("before_seq"),
                    limit=kwargs.get("limit"),
                    roles=kwargs.get("roles"),
                    tool_name=kwargs.get("tool_name"),
                    contains=kwargs.get("contains"),
                    max_chars=kwargs.get("max_chars"),
                ),
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "subscribe":
        raw_sid = kwargs.get("sub_session")
        if raw_sid is not None and not isinstance(raw_sid, str):
            return "Error: sub_session must be a string."
        sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else "all"
        if "subscribe" not in kwargs or kwargs.get("subscribe") is None:
            return "Error: subscribe requires a non-empty 'subscribe' DSL string, rule object, or array."
        from power_loop.runtime.event_subscriptions import subscribe_subtree

        try:
            return json.dumps(
                await subscribe_subtree(
                    loop,
                    sid,
                    kwargs.get("subscribe"),
                    default_coalesce_seconds=_default_coalesce_seconds,
                ),
                ensure_ascii=False,
            )
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "unsubscribe":
        raw_sid = kwargs.get("sub_session")
        if raw_sid is not None and not isinstance(raw_sid, str):
            return "Error: sub_session must be a string."
        sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else "all"
        raw_sub_id = kwargs.get("sub_id")
        if raw_sub_id is not None and not isinstance(raw_sub_id, (str, list, tuple)):
            return "Error: sub_id must be a string or list of strings."
        from power_loop.runtime.event_subscriptions import unsubscribe_subtree

        try:
            return json.dumps(
                await unsubscribe_subtree(
                    loop,
                    sid,
                    sub_id=raw_sub_id,
                    subscribe_raw=kwargs.get("subscribe"),
                ),
                ensure_ascii=False,
            )
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "cancel":
        raw_sid = kwargs.get("sub_session")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid:
            return "Error: cancel requires sub_session."
        raw_reason = kwargs.get("reason")
        if raw_reason is not None and not isinstance(raw_reason, str):
            return "Error: reason must be a string."
        reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
        try:
            return json.dumps(
                await child_tasks.cancel_child(loop, sid, reason=reason, note=note or None),
                ensure_ascii=False,
            )
        except ValueError as exc:
            return "Error: " + str(exc)

    if action == "close":
        raw_sid = kwargs.get("sub_session")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid:
            return "Error: close requires sub_session."
        raw_reason = kwargs.get("reason")
        if raw_reason is not None and not isinstance(raw_reason, str):
            return "Error: reason must be a string."
        reason = raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
        try:
            return json.dumps(
                await child_tasks.close_child(loop, sid, reason=reason, note=note or None),
                ensure_ascii=False,
            )
        except ValueError as exc:
            return "Error: " + str(exc)

    raw_task = kwargs.get("task")
    task = raw_task.strip() if isinstance(raw_task, str) else ""
    if not task:
        return "Error: spawn_agent requires 'task'."

    raw_def = kwargs.get("definition")
    if raw_def is not None and not isinstance(raw_def, str):
        return "Error: spawn_agent 参数有误，子 agent 没有启动：definition must be a string"
    clean_def = raw_def.strip() if isinstance(raw_def, str) and raw_def.strip() else None

    raw_thinking = kwargs.get("thinking")
    if raw_thinking is not None and not isinstance(raw_thinking, bool):
        return "Error: spawn_agent 参数有误，子 agent 没有启动：thinking must be a boolean"

    raw_auto_close = kwargs.get("auto_close")
    if raw_auto_close is not None and not isinstance(raw_auto_close, bool):
        return "Error: spawn_agent 参数有误，子 agent 没有启动：auto_close must be a boolean"
    eff_auto_close = raw_auto_close is True

    raw_max_rounds = kwargs.get("max_rounds")
    try:
        caller_max_rounds = (
            child_tasks.parse_strict_int(raw_max_rounds, name="max_rounds", minimum=1)
            if raw_max_rounds is not None
            else None
        )
    except ValueError as exc:
        return f"Error: spawn_agent 参数有误，子 agent 没有启动：{exc}"

    output_schema = None
    raw_schema = kwargs.get("output_schema")
    if raw_schema not in (None, "", {}):
        try:
            output_schema = normalize_output_schema(raw_schema, default_strict=False)
        except AgentSpecError as exc:
            return f"Error: output_schema 无效，子 agent 没有启动：{exc}"

    raw_name = kwargs.get("name")
    if raw_name is not None and not isinstance(raw_name, str):
        return "Error: spawn_agent 参数有误，子 agent 没有启动：name must be a string"
    raw_sp = kwargs.get("system_prompt")
    if raw_sp is not None and not isinstance(raw_sp, str):
        return "Error: spawn_agent 参数有误，子 agent 没有启动：system_prompt must be a string"
    raw_prefix = kwargs.get("system_prompt_prefix")
    if raw_prefix is not None and not isinstance(raw_prefix, str):
        return "Error: spawn_agent 参数有误，子 agent 没有启动：system_prompt_prefix must be a string"

    resolved_subs: list[dict[str, Any]] | None = None
    raw_subscribe = kwargs.get("subscribe")
    if raw_subscribe is not None:
        if not _enable_subscriptions:
            return "Error: feature_unavailable: subscribe is disabled (enable_subscriptions=False)."
        from power_loop.runtime.event_subscriptions import parse_subscribe_input
        from power_loop.runtime.execution_roles import agent_depth_from_facts

        pctx = getattr(loop, "_runtime_worker_context", None)
        if pctx is not None:
            pcfg = pctx.descriptor.config if isinstance(pctx.descriptor.config, Mapping) else {}
            caller_depth = agent_depth_from_facts(pctx.parent_session_id, pcfg)
            caller_is_root = pctx.parent_session_id is None
            caller_sid = pctx.session_id
        else:
            caller_depth = 0
            caller_is_root = True
            caller_sid = getattr(loop, "session_id", None) or ""
        try:
            sub_recs = parse_subscribe_input(
                raw_subscribe,
                caller_sid=caller_sid,
                caller_is_root=caller_is_root,
                caller_depth=caller_depth,
                target_depth=caller_depth + 1,
                action="create",
                sub_session_is_all=False,
                default_coalesce_seconds=_default_coalesce_seconds,
            )
        except ValueError as exc:
            return f"Error: spawn_agent 参数有误，子 agent 没有启动：{exc}"
        resolved_subs = [r.to_dict() for r in sub_recs]

    host_default_prefix = (
        _default_system_prompt_prefix.strip()
        if isinstance(_default_system_prompt_prefix, str) and _default_system_prompt_prefix.strip()
        else None
    )
    caller_clean_prefix = raw_prefix.strip() if isinstance(raw_prefix, str) and raw_prefix.strip() else None
    if host_default_prefix is not None:
        if caller_clean_prefix is not None and caller_clean_prefix != host_default_prefix:
            composed_prefix: str | None = f"{host_default_prefix}\n\n{caller_clean_prefix}"
        else:
            composed_prefix = host_default_prefix
    else:
        composed_prefix = caller_clean_prefix

    if clean_def is not None:
        overrides: dict[str, Any] = {
            "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None,
            "system_prompt": raw_sp.strip() if isinstance(raw_sp, str) and raw_sp.strip() else None,
            "system_prompt_prefix": composed_prefix if composed_prefix is not None else raw_prefix,
            "tools": kwargs.get("tools"),
            "max_rounds": caller_max_rounds,
            "thinking": raw_thinking,
            "output_schema": output_schema,
            "auto_close": eff_auto_close,
            "note": note or None,
            "subscriptions": resolved_subs,
        }
        try:
            result = await child_tasks.create(
                loop,
                None,
                task,
                max_active_children=_max_active_children,
                definition=clean_def,
                definition_lookup=_definition_lookup,
                definition_overrides=overrides,
            )
            return json.dumps(result, ensure_ascii=False)
        except (AgentSpecError, ValueError, TypeError) as exc:
            return "Error: " + str(exc)

    eff_max_rounds = caller_max_rounds if caller_max_rounds is not None else DEFAULT_MAX_ROUNDS
    try:
        prefix = composed_prefix
        spec = AgentSpec(
            name=(raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "delegate"),
            system_prompt=(raw_sp if isinstance(raw_sp, str) and raw_sp.strip() else _DEFAULT_SUB_SYSTEM_PROMPT),
            system_prompt_prefix=prefix,
            tools=kwargs.get("tools"),
            max_rounds=eff_max_rounds,
            reason=raw_thinking,
            output_schema=output_schema,
            lifecycle="linked",
            auto_close=eff_auto_close,
            note=note or None,
            subscriptions=resolved_subs,
        )
    except (AgentSpecError, ValueError, TypeError) as exc:
        return f"Error: spawn_agent 参数有误，子 agent 没有启动：{exc}"
    try:
        result = await child_tasks.create(
            loop, spec, task, max_active_children=_max_active_children,
        )
        return json.dumps(result, ensure_ascii=False)
    except ValueError as exc:
        return "Error: " + str(exc)


# ── registration helpers ──────────────────────────────────────────────────


def register_spawn_agent(
    registry,
    *,
    overwrite: bool = False,
    require_note: bool = False,
    default_system_prompt_prefix: str | None = None,
    max_active_children: int | None = None,
    definition_lookup: Any = None,
    enable_subscriptions: bool = True,
    default_coalesce_seconds: int = 10,
) -> None:
    """Register the 9-action ``spawn_agent`` lifecycle, observability & subscription tool on ``registry``."""
    from dataclasses import replace as _dc_replace

    from power_loop.runtime.child_tasks import normalize_max_active_children
    from power_loop.runtime.delegation import result_view
    from power_loop.runtime.event_subscriptions import MAX_COALESCE_SECONDS
    from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolDispatchPolicy, ToolRuntimeContract

    if default_system_prompt_prefix is not None and not isinstance(default_system_prompt_prefix, str):
        raise TypeError("default_system_prompt_prefix must be a str or None")
    if isinstance(default_coalesce_seconds, bool) or not isinstance(default_coalesce_seconds, int):
        raise ValueError(f"default_coalesce_seconds must be an integer in 0..{MAX_COALESCE_SECONDS}")
    if default_coalesce_seconds < 0 or default_coalesce_seconds > MAX_COALESCE_SECONDS:
        raise ValueError(f"default_coalesce_seconds must be in 0..{MAX_COALESCE_SECONDS}")
    clean_prefix = default_system_prompt_prefix.strip() if default_system_prompt_prefix else None
    clean_max_children = normalize_max_active_children(max_active_children)

    definition = SPAWN_AGENT_DEFINITION
    if not enable_subscriptions:
        raw_schema = dict(SPAWN_AGENT_DEFINITION.input_schema)
        props = {
            k: v for k, v in dict(raw_schema.get("properties") or {}).items()
            if k not in {"subscribe", "sub_id"}
        }
        if "action" in props and isinstance(props["action"], Mapping):
            act_prop = dict(props["action"])
            act_prop["enum"] = [
                a for a in act_prop.get("enum", ()) if a not in {"subscribe", "unsubscribe"}
            ]
            props["action"] = act_prop
        raw_schema["properties"] = props
        definition = _dc_replace(SPAWN_AGENT_DEFINITION, input_schema=raw_schema)

    async def _configured_handler(**kwargs: Any) -> str:
        clean_kwargs = {k: v for k, v in kwargs.items() if not k.startswith("_")}
        return await _handle_spawn_agent(
            _require_note=require_note,
            _default_system_prompt_prefix=clean_prefix,
            _max_active_children=clean_max_children,
            _definition_lookup=definition_lookup,
            _enable_subscriptions=enable_subscriptions,
            _default_coalesce_seconds=default_coalesce_seconds,
            **clean_kwargs,
        )

    handler = _configured_handler

    registry.register(definition, FunctionRuntimeTool(
        handler,
        ToolRuntimeContract(
            "sdk.subagent",
            background_allowed=False,
            allowed_roles=("main", "subagent"),
            capabilities=("subagent_spawn",),
        ),
        policy=lambda arguments: ToolDispatchPolicy(native_admitted=True), formatter=result_view,
    ), overwrite=overwrite)


__all__ = [
    "SPAWN_AGENT_DEFINITION",
    "register_spawn_agent",
]
