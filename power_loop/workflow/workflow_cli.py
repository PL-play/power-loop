"""Official in-process virtual CLI ``workflow_ctl`` over :class:`WorkflowManager` (Design 299 / Spec 09 §4.2).

- Pure in-process lexical parser via :mod:`power_loop.runtime.cli_kit` (NEVER spawns ``/bin/sh``).
- Decoupled :func:`execute_workflow_cli` entrypoint reusable by future sandbox UDS clients.
- ``--arg`` uses ``split_comma=False`` so commas and JSON arrays/objects survive verbatim.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.cli_kit import (
    CliAppSpec,
    CliFlagSpec,
    CliSubcommandSpec,
    VirtualCliError,
    parse_subcommand_flags,
    render_app_help,
    render_subcommand_help,
    resolve_subcommand,
    strip_cli_prefix,
    tokenize_virtual_cli,
)
from power_loop.runtime.pricing import Free
from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolRuntimeContract

from .workflow_manager import WorkflowManager

_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")

WORKFLOW_CTL_APP_SPEC = CliAppSpec(
    tool_name="workflow_ctl",
    summary=(
        "Manage deterministic YAML workflows "
        "(synchronous by default; issue multiple tool calls to run in parallel)."
    ),
    strip_prefixes=("workflow_ctl", "workflow"),
    help_name_width=10,
    subcommands=(
        CliSubcommandSpec(
            name="templates",
            summary="List permitted workflow templates and effective tool/skill ceilings.",
            usage="templates",
            examples=("templates",),
        ),
        CliSubcommandSpec(
            name="syntax",
            summary="Show concise YAML 1.2 workflow authoring reference card.",
            usage="syntax",
            examples=("syntax",),
        ),
        CliSubcommandSpec(
            name="check",
            summary="Dry-run compile and validate a workflow template, file, or inline YAML (via 'input').",
            usage="check [--template <name> | --file <path>] [--arg k=v ...] [--path a,b] [--input-text <text>]",
            aliases=("validate",),
            flags=(
                CliFlagSpec(
                    "--template",
                    "string",
                    aliases=("--tpl",),
                    value_hint="name",
                    description="Pre-configured template name.",
                ),
                CliFlagSpec(
                    "--file",
                    "string",
                    value_hint="path",
                    description="Workspace-relative .yaml/.yml file path.",
                ),
                CliFlagSpec(
                    "--arg",
                    "string",
                    multi=True,
                    split_comma=False,
                    value_hint="k=v",
                    description="Input argument key=value (repeatable; preserves commas & JSON).",
                ),
                CliFlagSpec(
                    "--path",
                    "string",
                    multi=True,
                    value_hint="n1,n2",
                    description="Optional dependency-closed subset of job IDs.",
                ),
                CliFlagSpec(
                    "--input-text",
                    "string",
                    value_hint="text",
                    description="Initial workflow input text.",
                ),
            ),
            notes=("To validate inline YAML, pass the YAML body in the separate 'input' parameter.",),
            examples=(
                "check --template deploy --arg env=staging",
                "check --file workflows/pipeline.yaml",
            ),
        ),
        CliSubcommandSpec(
            name="run",
            summary="Run a workflow from template, workspace file, or inline YAML in 'input' (sync by default).",
            usage="run [--template <name> | --file <path>] [--arg k=v ...] [--bg] [--timeout <sec>] [--note <text>]",
            aliases=("create", "submit"),
            flags=(
                CliFlagSpec(
                    "--template",
                    "string",
                    aliases=("--tpl",),
                    value_hint="name",
                    description="Pre-configured template name.",
                ),
                CliFlagSpec(
                    "--file",
                    "string",
                    value_hint="path",
                    description="Workspace-relative .yaml/.yml file path.",
                ),
                CliFlagSpec(
                    "--arg",
                    "string",
                    multi=True,
                    split_comma=False,
                    value_hint="k=v",
                    description="Input argument key=value (repeatable; preserves commas & JSON).",
                ),
                CliFlagSpec(
                    "--path",
                    "string",
                    multi=True,
                    value_hint="n1,n2",
                    description="Optional dependency-closed subset of job IDs.",
                ),
                CliFlagSpec(
                    "--input-text",
                    "string",
                    value_hint="text",
                    description="Initial workflow input text.",
                ),
                CliFlagSpec(
                    "--bg",
                    "boolean",
                    aliases=("--background",),
                    description="Run asynchronously in background and return run_id immediately.",
                ),
                CliFlagSpec(
                    "--timeout",
                    "number",
                    aliases=("--timeout-s",),
                    value_hint="sec",
                    description="Sync wait timeout in seconds (10..600, default 180).",
                ),
                CliFlagSpec(
                    "--note",
                    "string",
                    value_hint="text",
                    description="Optional short label stored on this run.",
                ),
            ),
            notes=(
                "Pass inline YAML in the separate 'input' parameter (no shell escaping needed).",
                "When --template or --file is used, the separate 'input' parameter is forwarded as workflow input text.",
            ),
            examples=(
                'run --template review --arg items=\'["a","b"]\' --arg note="hello, world"',
                "run --bg --file workflows/release.yaml",
            ),
        ),
        CliSubcommandSpec(
            name="send",
            summary="Send to a running leaf node (non-blocking) or resume a finished workflow from a node (sync by default).",
            usage="send [--steer] [--bg] [--timeout <sec>] [--node-session <sid>] <run_id> <node> <message>",
            flags=(
                CliFlagSpec(
                    "--steer",
                    "boolean",
                    description="Deliver as urgent steering message to an actively running leaf.",
                ),
                CliFlagSpec(
                    "--bg",
                    "boolean",
                    aliases=("--background",),
                    description="For post-completion resume_run, return immediately without waiting.",
                ),
                CliFlagSpec(
                    "--timeout",
                    "number",
                    aliases=("--timeout-s",),
                    value_hint="sec",
                    description="Sync wait timeout in seconds for resume_run (10..600).",
                ),
                CliFlagSpec(
                    "--node-session",
                    "string",
                    value_hint="sid",
                    description="Leaf session_id to disambiguate foreach/loop instances.",
                ),
            ),
            notes=("Long message bodies may be passed via the separate 'input' parameter.",),
            examples=(
                'send inp_abc123 draft "Tighten section 2 and cite metrics"',
                'send --steer inp_abc123 worker "Stop scanning docs/"',
            ),
        ),
        CliSubcommandSpec(
            name="ps",
            summary="List workflows (active by default; --all includes history) or inspect a run's nodes & node_session_ids.",
            usage="ps [--all] [<run_id>]",
            aliases=("list", "status", "leaves"),
            flags=(
                CliFlagSpec("--all", "boolean", description="Include completed/failed/cancelled runs."),
            ),
            examples=("ps", "ps --all", "ps inp_abc123"),
        ),
        CliSubcommandSpec(
            name="logs",
            summary="Inspect recent messages of a workflow leaf node (or export JSONL inside workspace).",
            usage="logs [--tail <n>] [--node-session <sid>] [--export-file <path>] <run_id> <node>",
            flags=(
                CliFlagSpec(
                    "--tail",
                    "number",
                    value_hint="n",
                    description="Recent message count (1..30, default 15).",
                ),
                CliFlagSpec(
                    "--node-session",
                    "string",
                    value_hint="sid",
                    description="Leaf session_id to disambiguate foreach/loop instances.",
                ),
                CliFlagSpec(
                    "--export-file",
                    "string",
                    value_hint="path",
                    description="Export JSONL to new workspace file (mode 0600; refuses overwrite).",
                ),
            ),
            examples=(
                "logs inp_abc123 reviewer",
                "logs --tail 20 --export-file logs/rev.jsonl inp_abc123 reviewer",
            ),
        ),
        CliSubcommandSpec(
            name="wait",
            summary="Wait for one, multiple, or all background workflows to settle.",
            usage="wait [--any] [--timeout <sec>] [<run_id>...|all]",
            flags=(
                CliFlagSpec(
                    "--any",
                    "boolean",
                    description="Return as soon as any workflow settles (returns also_completed for concurrent races).",
                ),
                CliFlagSpec(
                    "--timeout",
                    "number",
                    aliases=("--timeout-s",),
                    value_hint="sec",
                    description="Wait timeout in seconds (10..600).",
                ),
            ),
            examples=("wait all", "wait --any inp_abc123 inp_def456"),
        ),
        CliSubcommandSpec(
            name="kill",
            summary="Cancel a workflow run (or a single node, or 'all' active workflows).",
            usage="kill [--node <id>] [--node-session <sid>] [--reason <text>] <run_id|all>",
            aliases=("cancel",),
            flags=(
                CliFlagSpec(
                    "--node",
                    "string",
                    value_hint="id",
                    description="Cancel only a specific node instead of the entire workflow.",
                ),
                CliFlagSpec(
                    "--node-session",
                    "string",
                    value_hint="sid",
                    description="Cancel a specific leaf session_id.",
                ),
                CliFlagSpec(
                    "--reason",
                    "string",
                    value_hint="text",
                    description="Cancellation reason.",
                ),
            ),
            examples=("kill inp_abc123", "kill all"),
        ),
    ),
)

WORKFLOW_CTL_DEFINITION = ToolDefinition(
    name="workflow_ctl",
    description="\n".join(
        [
            "In-process deterministic YAML workflow CLI (NOT a shell; do not chain commands with &&, ||, ;, or |).",
            "Commands:",
            "  templates                                      List permitted templates & tool/skill ceilings",
            "  syntax                                         Print concise YAML 1.2 authoring reference",
            "  check [--template T | --file F] [--arg k=v]    Validate YAML & policy ceilings without running",
            "  run [--template T | --file F] [--bg] [--arg k=v]  Run workflow (sync by default; inline YAML in 'input')",
            "  send [--steer] [--bg] <run_id> <node> <msg>    Message running leaf or resume finished workflow",
            "  ps [--all] [<run_id>]                          List workflows or inspect per-node status & node_session_ids",
            "  logs [--tail N] [--export-file P] <run_id> <node>  Read or export leaf node messages",
            "  wait [--any] [--timeout S] [<run_id>...|all]   Wait for background workflow(s)",
            "  kill [--node N] [--reason R] <run_id|all>      Cancel workflow(s)",
            "Run '<cmd> --help' for all flags. Pass inline YAML or long message bodies in the 'input' parameter.",
        ]
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    "Single workflow_ctl command line "
                    "(e.g. 'syntax', 'check', 'run --template review', 'ps')."
                ),
            },
            "input": {
                "type": "string",
                "description": (
                    "Optional inline YAML 1.2 body (for 'check'/'run' without --template/--file) "
                    "or long text body (for 'send'/workflow input)."
                ),
            },
        },
        "required": ["command"],
    },
    required_params=("command",),
    async_capable=True,
    interrupt="background",
    pricing=Free("composite"),
)


def _parse_typed_arg_value(raw_val: str) -> Any:
    trimmed = raw_val.strip()
    if trimmed == "true":
        return True
    if trimmed == "false":
        return False
    if trimmed == "null":
        return None
    if _NUM_RE.fullmatch(trimmed):
        try:
            return int(trimmed) if "." not in trimmed else float(trimmed)
        except ValueError:
            pass
    if (trimmed.startswith("[") and trimmed.endswith("]")) or (
        trimmed.startswith("{") and trimmed.endswith("}")
    ):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            return raw_val
    return raw_val


def _parse_arg_pairs(raw_args: Any, sub_name: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not isinstance(raw_args, list):
        return out
    for item in raw_args:
        entry = str(item)
        eq = entry.find("=")
        if eq <= 0:
            raise VirtualCliError(
                "invalid_flag_value",
                f"workflow_ctl {sub_name}: --arg expects 'key=value', got '{entry}'.",
            )
        key = entry[:eq].strip()
        raw_val = entry[eq + 1 :]
        if not key:
            raise VirtualCliError(
                "invalid_flag_value",
                f"workflow_ctl {sub_name}: --arg key cannot be empty in '{entry}'.",
            )
        out[key] = _parse_typed_arg_value(raw_val)
    return out


def _extract_source_from_flags(
    flags: Mapping[str, Any],
    positionals: Sequence[str],
    extra_input: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    raw_tpl = flags.get("--template")
    template = raw_tpl.strip() or None if isinstance(raw_tpl, str) else None
    raw_file = flags.get("--file")
    file_path = raw_file.strip() or None if isinstance(raw_file, str) else None
    if template is None and file_path is None and positionals:
        first = positionals[0].strip()
        if first.endswith((".yaml", ".yml")):
            file_path = first
        elif first:
            template = first
    input_text_flag = flags.get("--input-text") if isinstance(flags.get("--input-text"), str) else None
    if template is None and file_path is None:
        return None, None, (extra_input if extra_input.strip() else None), input_text_flag
    parts = [p for p in ((input_text_flag or "").strip(), extra_input.strip()) if p]
    return template, file_path, None, ("\n\n".join(parts) if parts else None)


def _format_cli_output(payload: dict[str, Any], hints: Sequence[str]) -> str:
    if not hints:
        return json.dumps(payload, ensure_ascii=False)
    return json.dumps({**payload, "hints": list(hints)}, ensure_ascii=False)


async def execute_workflow_cli(
    argv: Sequence[str],
    input_text: str | None,
    manager: WorkflowManager,
    ctx: Mapping[str, Any] | None = None,
) -> str:
    """Decoupled pure argv execution entrypoint for ``workflow_ctl`` (Spec 09 §4.2)."""
    del ctx
    tokens = strip_cli_prefix(argv, WORKFLOW_CTL_APP_SPEC)
    if not tokens or tokens[0] in ("--help", "-h", "help"):
        if len(tokens) >= 2 and tokens[0] == "help":
            help_sub, _ = resolve_subcommand(tokens[1], WORKFLOW_CTL_APP_SPEC)
            return render_subcommand_help(WORKFLOW_CTL_APP_SPEC, help_sub)
        return render_app_help(WORKFLOW_CTL_APP_SPEC)

    sub, sub_hint = resolve_subcommand(tokens[0], WORKFLOW_CTL_APP_SPEC)
    parsed = parse_subcommand_flags(tokens[1:], sub, WORKFLOW_CTL_APP_SPEC.tool_name)
    if parsed.help_requested:
        return render_subcommand_help(WORKFLOW_CTL_APP_SPEC, sub)

    hints: list[str] = []
    if sub_hint:
        hints.append(sub_hint)
    hints.extend(parsed.hints)
    extra_input = input_text if isinstance(input_text, str) else ""

    if sub.name == "templates":
        if parsed.positionals:
            raise VirtualCliError(
                "unexpected_args", "workflow_ctl templates takes no positional arguments."
            )
        return _format_cli_output(await manager.templates(), hints)

    if sub.name == "syntax":
        if parsed.positionals:
            raise VirtualCliError(
                "unexpected_args", "workflow_ctl syntax takes no positional arguments."
            )
        return _format_cli_output(manager.syntax(), hints)

    if sub.name == "check":
        tpl, fpath, ytext, inp = _extract_source_from_flags(
            parsed.flags, parsed.positionals, extra_input
        )
        args_obj = _parse_arg_pairs(parsed.flags.get("--arg"), "check")
        path_opt = parsed.flags.get("--path") if isinstance(parsed.flags.get("--path"), list) else None
        return _format_cli_output(
            await manager.check(
                template=tpl,
                file=fpath,
                yaml=ytext,
                args=args_obj,
                input=inp,
                path=path_opt,
            ),
            hints,
        )

    if sub.name == "run":
        tpl, fpath, ytext, inp = _extract_source_from_flags(
            parsed.flags, parsed.positionals, extra_input
        )
        args_obj = _parse_arg_pairs(parsed.flags.get("--arg"), "run")
        path_opt = parsed.flags.get("--path") if isinstance(parsed.flags.get("--path"), list) else None
        raw_timeout = parsed.flags.get("--timeout")
        return _format_cli_output(
            await manager.run(
                template=tpl,
                file=fpath,
                yaml=ytext,
                args=args_obj,
                input=inp,
                path=path_opt,
                background=(
                    parsed.flags.get("--bg")
                    if isinstance(parsed.flags.get("--bg"), bool)
                    else None
                ),
                timeout_s=raw_timeout if isinstance(raw_timeout, (int, float)) else None,
                note=parsed.flags.get("--note") if isinstance(parsed.flags.get("--note"), str) else None,
            ),
            hints,
        )

    if sub.name == "send":
        run_id = parsed.positionals[0].strip() if len(parsed.positionals) >= 1 else ""
        node = parsed.positionals[1].strip() if len(parsed.positionals) >= 2 else ""
        if not run_id or not node:
            raise VirtualCliError(
                "missing_args",
                "workflow_ctl send requires <run_id> <node> <message>. Run 'send --help'.",
            )
        pos_msg = " ".join(parsed.positionals[2:]).strip()
        msg_parts = [p for p in (pos_msg, extra_input.strip()) if p]
        msg = "\n\n".join(msg_parts)
        if not msg:
            raise VirtualCliError(
                "missing_message",
                "workflow_ctl send requires a non-empty message (positional or 'input').",
            )
        raw_timeout = parsed.flags.get("--timeout")
        return _format_cli_output(
            await manager.send(
                run_id=run_id,
                node=node,
                message=msg,
                node_session_id=(
                    parsed.flags.get("--node-session")
                    if isinstance(parsed.flags.get("--node-session"), str)
                    else None
                ),
                steer=parsed.flags.get("--steer") is True,
                background=(
                    parsed.flags.get("--bg")
                    if isinstance(parsed.flags.get("--bg"), bool)
                    else None
                ),
                timeout_s=raw_timeout if isinstance(raw_timeout, (int, float)) else None,
            ),
            hints,
        )

    if sub.name == "ps":
        run_id = parsed.positionals[0].strip() if parsed.positionals else None
        return _format_cli_output(
            await manager.ps(
                run_id=run_id or None,
                all=parsed.flags.get("--all") is True,
            ),
            hints,
        )

    if sub.name == "logs":
        run_id = parsed.positionals[0].strip() if len(parsed.positionals) >= 1 else ""
        node = parsed.positionals[1].strip() if len(parsed.positionals) >= 2 else None
        node_sid = (
            parsed.flags.get("--node-session")
            if isinstance(parsed.flags.get("--node-session"), str)
            else None
        )
        if not run_id or (not node and not node_sid):
            raise VirtualCliError(
                "missing_args",
                "workflow_ctl logs requires <run_id> <node> (or --node-session <sid>). Run 'logs --help'.",
            )
        raw_tail = parsed.flags.get("--tail")
        return _format_cli_output(
            await manager.logs(
                run_id=run_id,
                node=node or None,
                node_session_id=node_sid,
                tail=int(raw_tail) if isinstance(raw_tail, (int, float)) else 15,
                export_file=(
                    parsed.flags.get("--export-file")
                    if isinstance(parsed.flags.get("--export-file"), str)
                    else None
                ),
            ),
            hints,
        )

    if sub.name == "wait":
        targets = list(parsed.positionals) if parsed.positionals else ["all"]
        raw_timeout = parsed.flags.get("--timeout")
        return _format_cli_output(
            await manager.wait(
                run_ids=targets,
                mode="any" if parsed.flags.get("--any") is True else "all",
                timeout_s=raw_timeout if isinstance(raw_timeout, (int, float)) else None,
            ),
            hints,
        )

    if sub.name == "kill":
        run_id = parsed.positionals[0].strip() if parsed.positionals else ""
        if not run_id:
            raise VirtualCliError(
                "missing_target",
                "workflow_ctl kill requires <run_id|all>. Run 'kill --help'.",
            )
        return _format_cli_output(
            await manager.kill(
                run_id=run_id,
                node=parsed.flags.get("--node") if isinstance(parsed.flags.get("--node"), str) else None,
                node_session_id=(
                    parsed.flags.get("--node-session")
                    if isinstance(parsed.flags.get("--node-session"), str)
                    else None
                ),
                reason=(
                    parsed.flags.get("--reason")
                    if isinstance(parsed.flags.get("--reason"), str)
                    else None
                ),
            ),
            hints,
        )

    raise VirtualCliError("unknown_subcommand", f"workflow_ctl: unsupported subcommand '{sub.name}'")


def create_workflow_cli_tool(
    manager: WorkflowManager,
    *,
    description_suffix: str | None = None,
) -> tuple[ToolDefinition, FunctionRuntimeTool]:
    """Create the official ``workflow_ctl`` virtual CLI tool pair."""
    if description_suffix and description_suffix.strip():
        from dataclasses import replace

        defn = replace(
            WORKFLOW_CTL_DEFINITION,
            description=f"{WORKFLOW_CTL_DEFINITION.description}\n\n{description_suffix.strip()}",
        )
    else:
        defn = WORKFLOW_CTL_DEFINITION

    async def _handler(command: str = "", input: str | None = None) -> str:
        argv = tokenize_virtual_cli(
            command,
            tool_name="workflow_ctl",
            max_bytes_hint="Put long YAML or text in the 'input' parameter or use '--file'.",
        )
        return await execute_workflow_cli(argv, input, manager)

    tool = FunctionRuntimeTool(
        _handler,
        ToolRuntimeContract(
            "sdk.workflow_cli",
            allowed_roles=("main", "subagent"),
            capabilities=("workflow_cli",),
            background_allowed=False,
        ),
    )
    return defn, tool


__all__ = [
    "WORKFLOW_CTL_APP_SPEC",
    "WORKFLOW_CTL_DEFINITION",
    "create_workflow_cli_tool",
    "execute_workflow_cli",
]
