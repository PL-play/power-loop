"""Asynchronous downward child-agent lifecycle tool (Design 265 M2).

``spawn_agent`` exclusively manages direct child lifecycle:
``create | list | status | messages | cancel | close``.
For bidirectional Parent <-> Child messaging, use ``ask_agent``.
"""

from __future__ import annotations

import json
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
        "Manage direct child agent sessions (lifecycle control only, always asynchronous): "
        "create starts an isolated child session; list shows direct children; status inspects one child; "
        "messages reads a child's recent messages; cancel aborts a child and its subtree while keeping "
        "the child open for redirection; close terminates and permanently closes a child and its subtree. "
        "To send replies, follow-up instructions, or questions between parent and child, use ask_agent."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "list", "status", "messages", "cancel", "close"],
                "default": "create",
                "description": (
                    "Lifecycle action: create (needs task), list, status (needs sub_session), "
                    "messages (needs sub_session), cancel (needs sub_session), close (needs sub_session)."
                ),
            },
            "sub_session": {
                "type": "string",
                "description": "Target direct child session_id (required for status / messages / cancel / close).",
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
                    "create only: optional override for the host default system_prompt_prefix "
                    '(omit to inherit default prefix; pass "" to suppress it for lightweight sub-tasks).'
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
            "include_closed": {
                "type": "boolean",
                "description": "list only: include closed child sessions (default false).",
            },
            "after_seq": {
                "type": "integer",
                "description": "messages only: return active messages with seq > after_seq.",
            },
            "limit": {
                "type": "integer",
                "description": "list/messages only: maximum items to return (messages default 10, max 30).",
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
        return "Error: action must be a string (create, list, status, messages, cancel, close)."

    if action == "send":
        return (
            "Error: spawn_agent(action='send') has been retired; "
            "use ask_agent(target='<sub_session>', ...) to send messages or instructions to a child agent."
        )
    if action not in {"create", "list", "status", "messages", "cancel", "close"}:
        return "Error: action must be one of create, list, status, messages, cancel, close."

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

    if action == "status":
        raw_sid = kwargs.get("sub_session")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid:
            return "Error: status requires sub_session."
        try:
            return json.dumps(await child_tasks.child_status(loop, sid), ensure_ascii=False)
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
                    limit=kwargs.get("limit"),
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

    if clean_def is not None:
        overrides: dict[str, Any] = {
            "name": raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else None,
            "system_prompt": raw_sp.strip() if isinstance(raw_sp, str) and raw_sp.strip() else None,
            "system_prompt_prefix": raw_prefix,
            "tools": kwargs.get("tools"),
            "max_rounds": caller_max_rounds,
            "thinking": raw_thinking,
            "output_schema": output_schema,
            "note": note or None,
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
        if raw_prefix is not None:
            prefix = raw_prefix.strip() or None
        else:
            prefix = (
                _default_system_prompt_prefix.strip()
                if isinstance(_default_system_prompt_prefix, str) and _default_system_prompt_prefix.strip()
                else None
            )
        spec = AgentSpec(
            name=(raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "delegate"),
            system_prompt=(raw_sp if isinstance(raw_sp, str) and raw_sp.strip() else _DEFAULT_SUB_SYSTEM_PROMPT),
            system_prompt_prefix=prefix,
            tools=kwargs.get("tools"),
            max_rounds=eff_max_rounds,
            reason=raw_thinking,
            output_schema=output_schema,
            lifecycle="linked",
            note=note or None,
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
) -> None:
    """Register the 6-action ``spawn_agent`` lifecycle tool on ``registry``."""
    from power_loop.runtime.child_tasks import normalize_max_active_children
    from power_loop.runtime.delegation import result_view
    from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolDispatchPolicy, ToolRuntimeContract

    if default_system_prompt_prefix is not None and not isinstance(default_system_prompt_prefix, str):
        raise TypeError("default_system_prompt_prefix must be a str or None")
    clean_prefix = default_system_prompt_prefix.strip() if default_system_prompt_prefix else None
    clean_max_children = normalize_max_active_children(max_active_children)

    definition = SPAWN_AGENT_DEFINITION
    handler = _handle_spawn_agent
    if require_note or clean_prefix or clean_max_children is not None or definition_lookup is not None:
        async def _configured_handler(**kwargs: Any) -> str:
            return await _handle_spawn_agent(
                _require_note=require_note,
                _default_system_prompt_prefix=clean_prefix,
                _max_active_children=clean_max_children,
                _definition_lookup=definition_lookup,
                **kwargs,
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
