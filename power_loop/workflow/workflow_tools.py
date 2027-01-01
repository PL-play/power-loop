"""Official JSON ``2+1`` workflow toolset over :class:`WorkflowManager` (Design 299 / Spec 09 §4.1).

- ``run_workflow`` (``check``/``run``, ``async_capable=True``, capability ``"workflow_run"``)
- ``message_workflow`` (``send``, ``async_capable=True``, capability ``"workflow_message"``)
- ``manage_workflows`` (``templates``/``syntax``/``ps``/``logs``/``wait``/``kill``,
  ``async_capable=frozenset({"templates","syntax","ps","logs","wait"})``, capability ``"workflow_manage"``)

Legacy ``register_workflow_tool`` / ``register_workflow_tools`` remain untouched for backward compatibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from power_loop.agent.runtime_types import RuntimeRequestError
from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.pricing import Free
from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolRuntimeContract
from power_loop.tools.registry import ToolRegistry

from .workflow_manager import WorkflowManager


def _json_out(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


@dataclass(frozen=True)
class WorkflowToolset:
    run_workflow: tuple[ToolDefinition, FunctionRuntimeTool]
    message_workflow: tuple[ToolDefinition, FunctionRuntimeTool]
    manage_workflows: tuple[ToolDefinition, FunctionRuntimeTool]

    def register(self, registry: ToolRegistry, *, overwrite: bool = False) -> None:
        registry.register(self.run_workflow[0], self.run_workflow[1], overwrite=overwrite)
        registry.register(self.message_workflow[0], self.message_workflow[1], overwrite=overwrite)
        registry.register(self.manage_workflows[0], self.manage_workflows[1], overwrite=overwrite)


def create_workflow_tools(
    manager: WorkflowManager,
    *,
    allow_inline_yaml: bool | None = None,
    allow_workspace_files: bool | None = None,
) -> WorkflowToolset:
    eff_inline = manager.allow_inline_yaml if allow_inline_yaml is None else bool(allow_inline_yaml)
    eff_files = (
        manager.allow_workspace_files
        if allow_workspace_files is None
        else bool(allow_workspace_files)
    )

    run_props: dict[str, Any] = {
        "template": {
            "type": "string",
            "description": (
                "Pre-configured workflow template name "
                "(list permitted templates via manage_workflows action='templates')."
            ),
        },
    }
    if eff_files:
        run_props["file"] = {
            "type": "string",
            "description": "Workspace-relative .yaml/.yml workflow file path.",
        }
    if eff_inline:
        run_props["yaml"] = {
            "type": "string",
            "description": (
                "Inline YAML 1.2 workflow definition "
                "(call manage_workflows action='syntax' for quick reference)."
            ),
        }
    run_props.update(
        {
            "args": {
                "type": "object",
                "description": "Key-value input arguments mapped into workflow YAML inputs.",
            },
            "input": {
                "type": "string",
                "description": "Optional initial task/input string passed to workflow nodes.",
            },
            "path": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional dependency-closed subset of job IDs to execute.",
            },
            "dry_run": {
                "type": "boolean",
                "description": "Validate YAML and policy ceilings without starting a run (default: false).",
            },
            "background": {
                "type": "boolean",
                "description": (
                    "Start asynchronously in background and return run_id immediately "
                    "(default: false, waits synchronously)."
                ),
            },
            "timeout_s": {
                "type": "number",
                "description": (
                    "Synchronous wait timeout in seconds (10..600, default 180). "
                    "On timeout, promotes smoothly to background."
                ),
            },
            "note": {
                "type": "string",
                "description": "Optional short label/note stored on the workflow run.",
            },
        }
    )

    run_def = ToolDefinition(
        name="run_workflow",
        description=(
            "Compile and run a deterministic multi-stage YAML workflow (specify exactly one of template, file, or yaml). "
            "Synchronous by default (blocks until completion and returns compact WorkflowResult; promotes smoothly to "
            "background on timeout). Set dry_run=true to validate before running, or background=true to run asynchronously."
        ),
        input_schema={"type": "object", "properties": run_props},
        async_capable=True,
        interrupt="background",
        pricing=Free("composite"),
    )

    async def _run_handler(**kwargs: Any) -> str:
        raw_args = kwargs.get("args")
        args_dict = raw_args if isinstance(raw_args, dict) else None
        raw_path = kwargs.get("path")
        path_val = raw_path if isinstance(raw_path, (list, str)) else None
        if kwargs.get("dry_run") is True:
            res = await manager.check(
                template=kwargs.get("template") if isinstance(kwargs.get("template"), str) else None,
                file=kwargs.get("file") if isinstance(kwargs.get("file"), str) else None,
                yaml=kwargs.get("yaml") if isinstance(kwargs.get("yaml"), str) else None,
                args=args_dict,
                input=kwargs.get("input") if isinstance(kwargs.get("input"), str) else None,
                path=path_val,
            )
            return _json_out(res)
        res = await manager.run(
            template=kwargs.get("template") if isinstance(kwargs.get("template"), str) else None,
            file=kwargs.get("file") if isinstance(kwargs.get("file"), str) else None,
            yaml=kwargs.get("yaml") if isinstance(kwargs.get("yaml"), str) else None,
            args=args_dict,
            input=kwargs.get("input") if isinstance(kwargs.get("input"), str) else None,
            path=path_val,
            background=kwargs.get("background") if isinstance(kwargs.get("background"), bool) else None,
            timeout_s=kwargs.get("timeout_s") if isinstance(kwargs.get("timeout_s"), (int, float)) else None,
            note=kwargs.get("note") if isinstance(kwargs.get("note"), str) else None,
        )
        return _json_out(res)

    run_tool = FunctionRuntimeTool(
        _run_handler,
        ToolRuntimeContract(
            "sdk.workflow_run",
            allowed_roles=("main", "subagent"),
            capabilities=("workflow_run",),
            background_allowed=False,
        ),
    )

    msg_def = ToolDefinition(
        name="message_workflow",
        description=(
            "Send a message to a workflow node. If the workflow is running, delivers a non-blocking follow-up/steer "
            "message to the active leaf node. If the workflow has finished, triggers post-completion resume_run "
            "(reusing upstream outputs and recomputing only downstream nodes; synchronous by default)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Target workflow run_id (e.g. inp_...)."},
                "node": {"type": "string", "description": "Target job/node ID inside the workflow."},
                "message": {"type": "string", "description": "Message body or revision instructions."},
                "node_session_id": {
                    "type": "string",
                    "description": (
                        "Optional leaf session_id to disambiguate foreach/loop instances "
                        "(see manage_workflows action='ps')."
                    ),
                },
                "steer": {
                    "type": "boolean",
                    "description": "Deliver as urgent steering message to an actively running leaf (default: false).",
                },
                "background": {
                    "type": "boolean",
                    "description": "For post-completion resume_run, return immediately without waiting synchronously.",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Synchronous wait timeout in seconds for post-completion resume_run (10..600).",
                },
            },
            "required": ["run_id", "node", "message"],
        },
        required_params=("run_id", "node", "message"),
        async_capable=True,
        interrupt="background",
        pricing=Free("composite"),
    )

    async def _msg_handler(**kwargs: Any) -> str:
        res = await manager.send(
            run_id=str(kwargs.get("run_id") or ""),
            node=str(kwargs.get("node") or ""),
            message=str(kwargs.get("message") or ""),
            node_session_id=(
                kwargs.get("node_session_id")
                if isinstance(kwargs.get("node_session_id"), str)
                else None
            ),
            steer=bool(kwargs.get("steer", False)),
            background=kwargs.get("background") if isinstance(kwargs.get("background"), bool) else None,
            timeout_s=kwargs.get("timeout_s") if isinstance(kwargs.get("timeout_s"), (int, float)) else None,
        )
        return _json_out(res)

    msg_tool = FunctionRuntimeTool(
        _msg_handler,
        ToolRuntimeContract(
            "sdk.workflow_message",
            allowed_roles=("main", "subagent"),
            capabilities=("workflow_message",),
            background_allowed=False,
        ),
    )

    manage_def = ToolDefinition(
        name="manage_workflows",
        description=(
            "List workflow templates, inspect YAML syntax, list/inspect runs and per-instance node_session_ids, "
            "read/export node logs, wait for background workflows, or cancel workflows."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["templates", "syntax", "ps", "logs", "wait", "kill"],
                    "description": "Operation to perform.",
                },
                "run_id": {
                    "anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}],
                    "description": "Target run_id, list of run_ids, or 'all' (omitted wait defaults to 'all').",
                },
                "node": {"type": "string", "description": "Target node ID (for logs or single-node kill)."},
                "node_session_id": {
                    "type": "string",
                    "description": "Optional leaf session_id to disambiguate foreach/loop instances.",
                },
                "tail": {
                    "type": "integer",
                    "description": "Number of recent messages to return for action='logs' (1..30, default 15).",
                },
                "timeout_s": {
                    "type": "number",
                    "description": "Wait timeout in seconds for action='wait' (10..600, default 180).",
                },
                "all": {
                    "type": "boolean",
                    "description": "Include completed/failed/cancelled runs for action='ps' (default: false).",
                },
                "mode": {
                    "type": "string",
                    "enum": ["all", "any"],
                    "description": (
                        "Wait mode for action='wait' ('all' waits for every target; "
                        "'any' returns on first settlement)."
                    ),
                },
                "export_file": {
                    "type": "string",
                    "description": (
                        "Optional workspace path to export up to tail (1..30) JSONL log records "
                        "(refuses overwrite; forbidden in read-only mode)."
                    ),
                },
                "reason": {"type": "string", "description": "Optional cancellation reason for action='kill'."},
            },
            "required": ["action"],
        },
        required_params=("action",),
        async_capable=frozenset({"templates", "syntax", "ps", "logs", "wait"}),
        interrupt="background",
        pricing=Free("composite"),
    )

    async def _manage_handler(**kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        if action == "templates":
            return _json_out(await manager.templates())
        if action == "syntax":
            return _json_out(manager.syntax())
        if action == "ps":
            return _json_out(
                await manager.ps(
                    run_id=kwargs.get("run_id") if isinstance(kwargs.get("run_id"), str) else None,
                    all=bool(kwargs.get("all", False)),
                )
            )
        if action == "logs":
            raw_tail = kwargs.get("tail")
            return _json_out(
                await manager.logs(
                    run_id=str(kwargs.get("run_id") or ""),
                    node=kwargs.get("node") if isinstance(kwargs.get("node"), str) else None,
                    node_session_id=(
                        kwargs.get("node_session_id")
                        if isinstance(kwargs.get("node_session_id"), str)
                        else None
                    ),
                    tail=int(raw_tail) if isinstance(raw_tail, int) and not isinstance(raw_tail, bool) else 15,
                    export_file=(
                        kwargs.get("export_file")
                        if isinstance(kwargs.get("export_file"), str)
                        else None
                    ),
                )
            )
        if action == "wait":
            raw_rid = kwargs.get("run_id")
            if isinstance(raw_rid, list):
                eff_targets: str | list[str] = raw_rid if raw_rid else "all"
            elif isinstance(raw_rid, str) and raw_rid.strip():
                eff_targets = raw_rid.strip()
            else:
                eff_targets = "all"
            return _json_out(
                await manager.wait(
                    run_ids=eff_targets,
                    mode="any" if kwargs.get("mode") == "any" else "all",
                    timeout_s=(
                        kwargs.get("timeout_s")
                        if isinstance(kwargs.get("timeout_s"), (int, float))
                        else None
                    ),
                )
            )
        if action == "kill":
            return _json_out(
                await manager.kill(
                    run_id=str(kwargs.get("run_id") or ""),
                    node=kwargs.get("node") if isinstance(kwargs.get("node"), str) else None,
                    node_session_id=(
                        kwargs.get("node_session_id")
                        if isinstance(kwargs.get("node_session_id"), str)
                        else None
                    ),
                    reason=kwargs.get("reason") if isinstance(kwargs.get("reason"), str) else None,
                )
            )
        raise RuntimeRequestError(
            "invalid_options",
            f"Unknown manage_workflows action '{action}' (valid: templates, syntax, ps, logs, wait, kill)",
        )

    manage_tool = FunctionRuntimeTool(
        _manage_handler,
        ToolRuntimeContract(
            "sdk.workflow_manage",
            allowed_roles=("main", "subagent"),
            capabilities=("workflow_manage",),
            background_allowed=False,
        ),
    )

    return WorkflowToolset(
        run_workflow=(run_def, run_tool),
        message_workflow=(msg_def, msg_tool),
        manage_workflows=(manage_def, manage_tool),
    )


__all__ = ["WorkflowToolset", "create_workflow_tools"]
