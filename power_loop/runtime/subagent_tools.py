"""Official JSON ``2+1`` subagent toolset over :class:`SubagentManager` (Design 297 / Spec 08).

- ``spawn_agent`` (``run``, ``async_capable=True``, capability ``"subagent_spawn"``)
- ``message_agent`` (``send``, ``async_capable=True``, capability ``"subagent_message"``)
- ``manage_agents`` (``roles``/``ps``/``logs``/``wait``/``kill``, ``async_capable=frozenset({"roles","ps","logs","wait"})``, capability ``"subagent_manage"``)

Legacy async ``power_loop.tools.spawn_agent`` / ``power_loop.tools.message_agent`` are
preserved untouched for backward compatibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from power_loop.agent.runtime_types import RuntimeRequestError
from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.pricing import Free
from power_loop.runtime.subagent_manager import SubagentManager
from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolRuntimeContract
from power_loop.tools.registry import ToolRegistry


def _json_out(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True)
class SubagentToolset:
    spawn_agent: tuple[ToolDefinition, FunctionRuntimeTool]
    message_agent: tuple[ToolDefinition, FunctionRuntimeTool]
    manage_agents: tuple[ToolDefinition, FunctionRuntimeTool]

    def register(self, registry: ToolRegistry, *, overwrite: bool = False) -> None:
        registry.register(self.spawn_agent[0], self.spawn_agent[1], overwrite=overwrite)
        registry.register(self.message_agent[0], self.message_agent[1], overwrite=overwrite)
        registry.register(self.manage_agents[0], self.manage_agents[1], overwrite=overwrite)


def create_subagent_tools(
    manager: SubagentManager,
    *,
    allow_custom_adhoc: bool | None = None,
    expose_subscriptions: bool | None = None,
) -> SubagentToolset:
    eff_adhoc = manager.allow_custom_adhoc if allow_custom_adhoc is None else bool(allow_custom_adhoc)
    eff_subs = manager.expose_subscriptions if expose_subscriptions is None else bool(expose_subscriptions)

    spawn_props: dict[str, Any] = {
        "task": {
            "type": "string",
            "description": "Task instructions for the subagent (mutually exclusive with task_file).",
        },
        "task_file": {
            "type": "string",
            "description": "Workspace or read-only file path containing task instructions (<= 64KiB).",
        },
        "role": {
            "type": "string",
            "description": "Pre-defined specialist role name (call manage_agents action='roles' to inspect).",
        },
        "name": {
            "type": "string",
            "description": "Optional short readable name for this subagent (must be unique among open siblings).",
        },
        "read_only": {
            "type": "boolean",
            "description": "Run the subagent in strict read-only mode (cannot write files or mutate state).",
        },
        "background": {
            "type": "boolean",
            "description": "If true, launch asynchronously and return immediately; default false (wait synchronously).",
        },
        "effort": {
            "type": "string",
            "enum": ["none", "minimal", "low", "medium", "high", "xhigh"],
            "description": "Optional reasoning effort tier for this subagent.",
        },
        "timeout_s": {
            "type": "number",
            "description": "Synchronous wait timeout in seconds (clamped to 10..600; on timeout smoothly continues in background).",
        },
    }
    if eff_adhoc:
        spawn_props.update({
            "tools": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional tool allowlist for ad-hoc subagent (bounded by parent/ceiling).",
            },
            "skills": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional skill names for ad-hoc subagent.",
            },
            "system_prompt": {
                "type": "string",
                "description": "Optional role system prompt for ad-hoc subagent.",
            },
            "max_rounds": {
                "type": "integer",
                "description": "Optional round ceiling for this subagent.",
            },
            "model": {
                "type": "string",
                "description": "Optional model override.",
            },
        })
    if eff_subs:
        spawn_props["subscribe"] = {
            "anyOf": [{"type": "string"}, {"type": "object"}, {"type": "array"}],
            "description": "Advanced: explicit subtree event subscription rule(s).",
        }

    spawn_def = ToolDefinition(
        name="spawn_agent",
        description=(
            "Spawn a subagent to execute a focused subtask. Synchronous by default (waits and returns final result; "
            "issue multiple spawn_agent calls in one turn to run in parallel). Pass background=true for long-running work."
        ),
        input_schema={"type": "object", "properties": spawn_props},
        async_capable=True,
        interrupt="background",
        pricing=Free("composite"),
    )

    async def _spawn_handler(**kwargs: Any) -> str:
        res = await manager.run(
            task=kwargs.get("task"),
            task_file=kwargs.get("task_file"),
            role=kwargs.get("role"),
            name=kwargs.get("name"),
            read_only=bool(kwargs.get("read_only", False)),
            background=bool(kwargs.get("background", False)),
            effort=kwargs.get("effort"),
            timeout_s=kwargs.get("timeout_s"),
            tools=kwargs.get("tools"),
            skills=kwargs.get("skills"),
            system_prompt=kwargs.get("system_prompt"),
            max_rounds=kwargs.get("max_rounds"),
            model=kwargs.get("model"),
            cancel_propagation="independent" if kwargs.get("cancel_propagation") == "independent" else "linked",
            auto_close=bool(kwargs.get("auto_close", False)),
            subscribe=kwargs.get("subscribe"),
        )
        return _json_out(res)

    spawn_tool = FunctionRuntimeTool(
        _spawn_handler,
        ToolRuntimeContract(
            "sdk.subagent_spawn",
            allowed_roles=("main", "subagent"),
            capabilities=("subagent_spawn",),
            background_allowed=False,
        ),
    )

    msg_def = ToolDefinition(
        name="message_agent",
        description=(
            "Send a follow-up message to an existing subagent (by name or session_id) or to 'parent'. "
            "When messaging a child, waits synchronously by default (pass background=true for fire-and-forget; "
            "steer=true to interrupt/redirect a running child)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Target direct child name/session_id, or 'parent'.",
                },
                "message": {
                    "type": "string",
                    "description": "Message body to deliver.",
                },
                "steer": {
                    "type": "boolean",
                    "description": "If true, deliver with urgent priority to steer a running agent.",
                },
                "background": {
                    "type": "boolean",
                    "description": "If true, return immediately without waiting for child's reply.",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Synchronous wait timeout in seconds (10..600).",
                },
            },
            "required": ["to", "message"],
        },
        required_params=("to", "message"),
        async_capable=True,
        interrupt="background",
        pricing=Free("composite"),
    )

    async def _msg_handler(**kwargs: Any) -> str:
        res = await manager.send(
            to=str(kwargs.get("to") or ""),
            message=str(kwargs.get("message") or ""),
            steer=bool(kwargs.get("steer", False)),
            background=bool(kwargs.get("background", False)),
            timeout_s=kwargs.get("timeout_s"),
        )
        return _json_out(res)

    msg_tool = FunctionRuntimeTool(
        _msg_handler,
        ToolRuntimeContract(
            "sdk.subagent_message",
            allowed_roles=("main", "subagent"),
            capabilities=("subagent_message",),
            background_allowed=False,
        ),
    )

    manage_def = ToolDefinition(
        name="manage_agents",
        description=(
            "Inspect, wait on, or terminate subagents: action='roles' | 'ps' | 'logs' | 'wait' | 'kill'."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["roles", "ps", "logs", "wait", "kill"],
                    "description": "Management action to perform.",
                },
                "target": {
                    "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    "description": "Target name/session_id (or array/'all' for wait/kill).",
                },
                "tail": {
                    "type": "integer",
                    "description": "logs only: number of recent messages to return (default 10, max 50).",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "wait only: wait timeout in seconds (10..600).",
                },
                "tree": {
                    "type": "boolean",
                    "description": "ps only: include full descendant tree.",
                },
                "all": {
                    "type": "boolean",
                    "description": "ps only: include closed sessions.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["all", "any"],
                    "description": "wait only: wait for 'all' targets or the first 'any' target.",
                },
            },
            "required": ["action"],
        },
        required_params=("action",),
        async_capable=frozenset({"roles", "ps", "logs", "wait"}),
        interrupt="background",
        pricing=Free("composite"),
    )

    async def _manage_handler(**kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        if action == "roles":
            return _json_out(await manager.roles())
        if action == "ps":
            return _json_out(
                await manager.ps(tree=bool(kwargs.get("tree", False)), include_all=bool(kwargs.get("all", False)))
            )
        if action == "logs":
            raw_target = kwargs.get("target")
            target_str = str(raw_target) if isinstance(raw_target, str) else ""
            raw_tail = kwargs.get("tail", 10)
            return _json_out(await manager.logs(target=target_str, tail=int(raw_tail) if raw_tail is not None else 10))
        if action == "wait":
            raw_target = kwargs.get("target")
            if raw_target is None or (isinstance(raw_target, str) and not raw_target.strip()) or (
                isinstance(raw_target, (list, tuple)) and len(raw_target) == 0
            ):
                raw_target = "all"
            wait_mode: Literal["all", "any"] = "any" if kwargs.get("mode") == "any" else "all"
            return _json_out(
                await manager.wait(
                    targets=raw_target,
                    mode=wait_mode,
                    timeout_s=kwargs.get("timeout_s"),
                )
            )
        if action == "kill":
            raw_target = kwargs.get("target")
            target_str = str(raw_target) if isinstance(raw_target, str) else ""
            return _json_out(await manager.kill(target=target_str))
        raise RuntimeRequestError(
            "invalid_options",
            f"unknown manage_agents action '{action}' (expected: roles, ps, logs, wait, kill)",
        )

    manage_tool = FunctionRuntimeTool(
        _manage_handler,
        ToolRuntimeContract(
            "sdk.subagent_manage",
            allowed_roles=("main", "subagent"),
            capabilities=("subagent_manage",),
            background_allowed=False,
        ),
    )

    return SubagentToolset(
        spawn_agent=(spawn_def, spawn_tool),
        message_agent=(msg_def, msg_tool),
        manage_agents=(manage_def, manage_tool),
    )


__all__ = [
    "SubagentToolset",
    "create_subagent_tools",
]
