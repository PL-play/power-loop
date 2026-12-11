"""Symmetric bidirectional cross-agent communication tool ``ask_agent`` (Design 265 M2)."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from power_loop.contracts.tools import ToolDefinition
from power_loop.core.agent_context import get_current_loop
from power_loop.runtime.agent_messaging import (
    VALID_ASK_KINDS,
    VALID_CONTINUATION_MODES,
    AgentMessagePolicy,
    ParentWakeHook,
    send_agent_message,
)
from power_loop.runtime.pricing import Free

ASK_AGENT_DEFINITION = ToolDefinition(
    pricing=Free("composite"),
    name="ask_agent",
    description=(
        "Send a structured message between parent and direct child agent sessions. "
        "Use target='parent' from a child agent to ask questions, report conflicts/missing context, "
        "or send progress/heads-up updates; use target='<child_session_id>' from a parent agent to "
        "reply, clarify, redirect, or assign follow-up instructions to an open direct child. "
        "When target='parent' and continuation_mode='waiting_after_pass_turn', call pass_turn "
        "afterwards to suspend cleanly until your parent replies (without finishing prematurely); "
        "with continuation_mode='continuing', keep working while the parent is notified asynchronously."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "'parent' (child -> parent) or direct child '<session_id>' (parent -> child).",
            },
            "kind": {
                "type": "string",
                "enum": list(VALID_ASK_KINDS),
                "description": (
                    "Message intent: question | conflict | missing_context | heads_up | "
                    "progress | reply | instruction."
                ),
            },
            "message": {
                "type": "string",
                "description": "Clear, specific question, reply, instruction, or status update.",
            },
            "continuation_mode": {
                "type": "string",
                "enum": list(VALID_CONTINUATION_MODES),
                "default": "continuing",
                "description": (
                    "Child -> parent only: 'waiting_after_pass_turn' (blocking — follow with pass_turn "
                    "to wait for reply) or 'continuing' (non-blocking — keep working)."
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
            "default_if_continuing": {
                "type": "string",
                "description": "Optional default plan you will follow if continuation_mode='continuing'.",
            },
            "urgent": {
                "type": "boolean",
                "default": False,
                "description": "When true, prioritize delivery at the recipient's next loop boundary.",
            },
            "note": {
                "type": "string",
                "description": "Concise memo retained after context projection.",
            },
        },
        "required": ["target", "message"],
    },
    required_params=("target", "message"),
)


async def _handle_ask_agent(
    *,
    _require_note: bool = False,
    _policy: AgentMessagePolicy | None = None,
    _parent_wake_hook: ParentWakeHook | None = None,
    **kwargs: Any,
) -> str:
    loop = get_current_loop()
    if loop is None:
        return "Error: ask_agent must be invoked from inside an active StatefulAgentLoop run."
    raw_note = kwargs.get("note")
    if raw_note is not None and not isinstance(raw_note, str):
        return "Error: 'note' must be a non-empty string."
    note = raw_note.strip() if isinstance(raw_note, str) else ""
    if _require_note and not note:
        return "Error: ask_agent requires a non-empty 'note' (concise memo retained after context projection)."
    raw_urgent = kwargs.get("urgent")
    if raw_urgent is not None and not isinstance(raw_urgent, bool):
        return "Error: 'urgent' must be a boolean."
    try:
        out = await send_agent_message(
            loop,
            target=kwargs.get("target"),
            message=kwargs.get("message"),
            kind=kwargs.get("kind"),
            continuation_mode=kwargs.get("continuation_mode"),
            context=kwargs.get("context"),
            options=kwargs.get("options"),
            default_if_continuing=kwargs.get("default_if_continuing"),
            urgent=raw_urgent is True,
            note=note or None,
            policy=_policy,
            parent_wake_hook=_parent_wake_hook,
        )
        return json.dumps(out, ensure_ascii=False)
    except ValueError as exc:
        return "Error: " + str(exc)


def build_ask_agent_tool(
    *,
    require_note: bool = False,
    policy: AgentMessagePolicy | None = None,
    parent_wake_hook: ParentWakeHook | None = None,
    description: str | None = None,
):
    """Build ``(ToolDefinition, FunctionRuntimeTool)`` for ``ask_agent``."""
    from power_loop.runtime.tool_contracts import (
        FunctionRuntimeTool,
        ToolDispatchPolicy,
        ToolRuntimeContract,
    )

    definition = ASK_AGENT_DEFINITION
    if description:
        definition = replace(definition, description=description)
    if require_note:
        schema = dict(definition.input_schema)
        schema["required"] = ["target", "message", "note"]
        definition = replace(
            definition,
            input_schema=schema,
            required_params=("target", "message", "note"),
        )

    async def _configured_handler(**kwargs: Any) -> str:
        return await _handle_ask_agent(
            _require_note=require_note,
            _policy=policy,
            _parent_wake_hook=parent_wake_hook,
            **kwargs,
        )

    runtime_tool = FunctionRuntimeTool(
        _configured_handler,
        ToolRuntimeContract(
            "sdk.ask-agent",
            background_allowed=False,
            allowed_roles=("main", "subagent"),
        ),
        policy=lambda arguments: ToolDispatchPolicy(native_admitted=True),
    )
    return definition, runtime_tool


def register_ask_agent(
    registry,
    *,
    overwrite: bool = False,
    require_note: bool = False,
    policy: AgentMessagePolicy | None = None,
    parent_wake_hook: ParentWakeHook | None = None,
    description: str | None = None,
) -> None:
    """Register the symmetric ``ask_agent`` communication tool on ``registry``."""
    definition, runtime_tool = build_ask_agent_tool(
        require_note=require_note,
        policy=policy,
        parent_wake_hook=parent_wake_hook,
        description=description,
    )
    registry.register(definition, runtime_tool, overwrite=overwrite)


__all__ = [
    "ASK_AGENT_DEFINITION",
    "build_ask_agent_tool",
    "register_ask_agent",
]
