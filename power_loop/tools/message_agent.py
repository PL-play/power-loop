"""Symmetric bidirectional cross-agent communication tool ``message_agent`` (Design 276 / Design 291)."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from power_loop.contracts.tools import ToolDefinition
from power_loop.core.agent_context import get_current_loop
from power_loop.runtime.agent_messaging import (
    VALID_DELIVERY_MODES,
    VALID_MESSAGE_KINDS,
    AgentMessagePolicy,
    ParentWakeHook,
    send_agent_message,
)
from power_loop.runtime.pricing import Free

MESSAGE_AGENT_DEFINITION = ToolDefinition(
    pricing=Free("composite"),
    name="message_agent",
    description=(
        "Non-blocking bidirectional messaging between a parent agent and direct child sessions "
        "(never for human chat — use send_message for humans).\n"
        "- target_session_id: \"parent\" (child -> parent) or exact \"<child_session_id>\" "
        "(parent -> child; alias 'target' accepted).\n"
        "- delivery: \"follow_up\" (default; wakes idle target, queues politely without breaking an "
        "active tool batch) or \"steer\" (urgent redirect between tools). For hard stop/close, use "
        "spawn_agent(action=\"cancel\"|\"close\").\n"
        "- Non-blocking: never suspends your loop. An auto_close=true child with an unclosed "
        "child->parent message still auto-closes cleanly while retaining 1 automatic rewake quota "
        "for a parent reply.\n"
        "- Format: \"[SYSTEM · AGENT_MESSAGE · 子 Agent 向上级发来消息]\" (reply to from_session_id) "
        "or \"[SYSTEM · AGENT_MESSAGE · 上级 Agent 发来回复/指令]\"."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "target_session_id": {
                "type": "string",
                "description": (
                    "'parent' (child -> parent) or exact direct child '<child_session_id>' "
                    "(parent -> child; exact session_id required)."
                ),
            },
            "target": {
                "type": "string",
                "description": "Backward-compatible alias for target_session_id.",
            },
            "message": {
                "type": "string",
                "description": "Clear, specific question, reply, instruction, or status update.",
            },
            "delivery": {
                "type": "string",
                "enum": list(VALID_DELIVERY_MODES),
                "default": "follow_up",
                "description": (
                    "Delivery urgency: 'follow_up' (default: wakes idle target immediately; if running, "
                    "queues politely without interrupting its active tool batch) or 'steer' (urgent "
                    "mid-flight redirect: interrupts between tools in a running multi-tool batch and "
                    "prioritizes ahead of normal items)."
                ),
            },
            "kind": {
                "type": "string",
                "enum": list(VALID_MESSAGE_KINDS),
                "description": (
                    "Optional display intent metadata: question | conflict | missing_context | "
                    "heads_up | progress | reply | instruction (does not affect suspension or blocking)."
                ),
            },
            "context": {
                "type": ["string", "object"],
                "description": "Optional concise background facts, file paths, or structured context.",
            },
            "options": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional candidate choices when asking a decision question.",
            },
            "note": {
                "type": "string",
                "description": "Concise memo retained after context projection.",
            },
        },
        "required": ["message"],
    },
    required_params=("message",),
)


async def _handle_message_agent(
    *,
    _require_note: bool = False,
    _policy: AgentMessagePolicy | None = None,
    _parent_wake_hook: ParentWakeHook | None = None,
    **kwargs: Any,
) -> str:
    loop = get_current_loop()
    if loop is None:
        return "Error: message_agent must be invoked from inside an active StatefulAgentLoop run."
    raw_note = kwargs.get("note")
    if raw_note is not None and not isinstance(raw_note, str):
        return "Error: 'note' must be a non-empty string."
    note = raw_note.strip() if isinstance(raw_note, str) else ""
    if _require_note and not note:
        return "Error: message_agent requires a non-empty 'note' (concise memo retained after context projection)."
    raw_delivery = kwargs.get("delivery")
    if raw_delivery is not None:
        if not isinstance(raw_delivery, str) or raw_delivery.strip() not in VALID_DELIVERY_MODES:
            return "Error: delivery must be 'follow_up' or 'steer'."
        clean_delivery = raw_delivery.strip()
    else:
        clean_delivery = "follow_up"
    try:
        out = await send_agent_message(
            loop,
            target_session_id=kwargs.get("target_session_id"),
            target=kwargs.get("target"),
            message=kwargs.get("message"),
            delivery=clean_delivery,
            kind=kwargs.get("kind"),
            context=kwargs.get("context"),
            options=kwargs.get("options"),
            note=note or None,
            policy=_policy,
            parent_wake_hook=_parent_wake_hook,
        )
        return json.dumps(out, ensure_ascii=False)
    except ValueError as exc:
        return "Error: " + str(exc)


def build_message_agent_tool(
    *,
    require_note: bool = False,
    policy: AgentMessagePolicy | None = None,
    parent_wake_hook: ParentWakeHook | None = None,
):
    """Build ``(ToolDefinition, FunctionRuntimeTool)`` for ``message_agent``."""
    from power_loop.runtime.delegation import result_view
    from power_loop.runtime.tool_contracts import (
        FunctionRuntimeTool,
        ToolDispatchPolicy,
        ToolRuntimeContract,
    )

    definition = MESSAGE_AGENT_DEFINITION
    if require_note:
        schema = json.loads(json.dumps(definition.input_schema))
        req = list(schema.get("required") or [])
        if "note" not in req:
            req.append("note")
        schema["required"] = req
        definition = replace(
            definition,
            input_schema=schema,
            required_params=tuple(req),
        )

    async def _handler(**kwargs: Any) -> str:
        return await _handle_message_agent(
            _require_note=require_note,
            _policy=policy,
            _parent_wake_hook=parent_wake_hook,
            **kwargs,
        )

    runtime_tool = FunctionRuntimeTool(
        _handler,
        ToolRuntimeContract(
            "sdk.message-agent",
            background_allowed=False,
            allowed_roles=("main", "subagent"),
            capabilities=("agent_messaging",),
        ),
        policy=lambda arguments: ToolDispatchPolicy(native_admitted=True),
        formatter=result_view,
    )
    return definition, runtime_tool


def register_message_agent(
    registry,
    *,
    overwrite: bool = False,
    require_note: bool = False,
    policy: AgentMessagePolicy | None = None,
    parent_wake_hook: ParentWakeHook | None = None,
) -> None:
    """Register the symmetric ``message_agent`` communication tool on ``registry``."""
    definition, runtime_tool = build_message_agent_tool(
        require_note=require_note,
        policy=policy,
        parent_wake_hook=parent_wake_hook,
    )
    registry.register(definition, runtime_tool, overwrite=overwrite)


__all__ = [
    "MESSAGE_AGENT_DEFINITION",
    "build_message_agent_tool",
    "register_message_agent",
]
