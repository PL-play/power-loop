"""Official in-process virtual CLI ``agent_ctl`` over :class:`SubagentManager` (Design 297 / Spec 08).

- Pure in-process lexical parser via :mod:`power_loop.runtime.cli_kit` (NEVER spawns ``/bin/sh``).
- Decoupled :func:`execute_subagent_cli` entrypoint cleanly reusable by future sandbox UDS clients.
- Distinct immutable :data:`LEAF_AGENT_CTL_DEFINITION` swapped in by ``RuntimeWorker`` at max depth.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from power_loop.agent.runtime_types import RuntimeRequestError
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
from power_loop.runtime.subagent_manager import SubagentManager
from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolRuntimeContract

AGENT_CTL_APP_SPEC = CliAppSpec(
    tool_name="agent_ctl",
    summary="Manage and coordinate subagents in-process (roles/run/send/ps/logs/wait/kill).",
    strip_prefixes=("agent_ctl", "subagent"),
    subcommands=(
        CliSubcommandSpec(
            name="roles",
            summary="List available pre-defined roles and ad-hoc ceiling.",
            usage="roles",
            examples=("roles",),
        ),
        CliSubcommandSpec(
            name="run",
            summary="Launch a subagent (synchronous by default; pass --bg for background).",
            usage='run [--role <r>] [--name <n>] [--read-only] [--bg] [--effort <e>] [--timeout <s>] [--task-file <p>] ["<task>"]',
            flags=(
                CliFlagSpec("--role", "string", aliases=("--def",), value_hint="<role>", description="Pre-defined specialist role name."),
                CliFlagSpec("--name", "string", value_hint="<name>", description="Readable name unique among open children."),
                CliFlagSpec("--read-only", "boolean", aliases=("--ro",), description="Strict read-only mode (cannot write files or mutate state)."),
                CliFlagSpec("--bg", "boolean", aliases=("--background",), description="Run asynchronously in background and return immediately."),
                CliFlagSpec("--effort", "string", value_hint="<tier>", description="Reasoning effort: none|minimal|low|medium|high|xhigh."),
                CliFlagSpec("--timeout", "number", aliases=("--timeout-s",), value_hint="<sec>", description="Sync wait timeout in seconds (10..600; degrades to bg on timeout)."),
                CliFlagSpec("--task-file", "string", value_hint="<path>", description="Read task instructions from workspace/readonly file (<= 64KiB)."),
                CliFlagSpec("--tools", "string", multi=True, value_hint="<t1,t2>", description="Ad-hoc tool allowlist."),
                CliFlagSpec("--skills", "string", multi=True, value_hint="<s1,s2>", description="Ad-hoc skill allowlist."),
                CliFlagSpec("--system-prompt", "string", value_hint="<text>", description="Ad-hoc system prompt."),
                CliFlagSpec("--max-rounds", "number", value_hint="<n>", description="Maximum execution rounds."),
                CliFlagSpec("--model", "string", value_hint="<model>", description="Optional model override."),
            ),
            notes=(
                "Pass long or multi-line task prompts via the separate 'input' parameter or '--task-file <path>'.",
                "Run multiple parallel subagents by issuing multiple agent_ctl tool calls in the same turn.",
            ),
            examples=(
                'run --role research --name rev "Audit auth middleware"',
                'run --read-only --bg --name scan --task-file briefs/scan.md',
            ),
        ),
        CliSubcommandSpec(
            name="send",
            summary="Send a message to a child subagent (or 'parent').",
            usage='send [--steer] [--bg] [--timeout <s>] <target|parent> ["<message>"]',
            flags=(
                CliFlagSpec("--steer", "boolean", description="Urgent priority message to steer a running agent."),
                CliFlagSpec("--bg", "boolean", aliases=("--background",), description="Return immediately without waiting for reply."),
                CliFlagSpec("--timeout", "number", aliases=("--timeout-s",), value_hint="<sec>", description="Sync wait timeout in seconds (10..600)."),
            ),
            examples=(
                'send rev "Also check OAuth refresh path"',
                'send parent "Need API token scope clarification"',
            ),
        ),
        CliSubcommandSpec(
            name="ps",
            summary="List direct children (or full subtree with --tree).",
            usage="ps [--tree] [--all]",
            aliases=("list",),
            flags=(
                CliFlagSpec("--tree", "boolean", description="Include all descendants in subtree."),
                CliFlagSpec("--all", "boolean", description="Include closed sessions."),
            ),
            examples=("ps", "ps --tree --all"),
        ),
        CliSubcommandSpec(
            name="logs",
            summary="Inspect a subagent's state, todos, timers, and recent messages.",
            usage="logs [--tail <n>] <target>",
            aliases=("status",),
            flags=(
                CliFlagSpec("--tail", "number", value_hint="<n>", description="Recent message count (default 10, max 50)."),
            ),
            examples=("logs rev", "logs --tail 20 rev"),
        ),
        CliSubcommandSpec(
            name="wait",
            summary="Wait for one, several, or all active background subagents.",
            usage="wait [--any] [--mode all|any] [--timeout <s>] [<target...|all>]",
            flags=(
                CliFlagSpec("--any", "boolean", description="Return as soon as any target completes (shorthand for --mode any)."),
                CliFlagSpec("--mode", "string", value_hint="all|any", description="Wait for all targets or the first completed target (default: all)."),
                CliFlagSpec("--timeout", "number", aliases=("--timeout-s",), value_hint="<sec>", description="Wait timeout in seconds (10..600)."),
            ),
            examples=("wait", "wait all", "wait --any a b c"),
        ),
        CliSubcommandSpec(
            name="kill",
            summary="Cancel and close a direct child (and its subtree), or 'all'.",
            usage="kill <target|all>",
            aliases=("cancel", "close"),
            examples=("kill rev", "kill all"),
        ),
    ),
)

LEAF_AGENT_CTL_APP_SPEC = CliAppSpec(
    tool_name="agent_ctl",
    summary="Leaf subagent messaging tool (spawning further subagents is disabled at maximum agent depth).",
    strip_prefixes=("agent_ctl", "subagent"),
    subcommands=(
        CliSubcommandSpec(
            name="send",
            summary="Send an asynchronous message to your parent session.",
            usage='send [--steer] [--bg] parent ["<message>"]',
            flags=(
                CliFlagSpec("--steer", "boolean", description="Deliver with urgent priority."),
                CliFlagSpec("--bg", "boolean", aliases=("--background",), description="Send asynchronously (default for parent)."),
            ),
            examples=('send parent "Blocked on missing fixture path"',),
        ),
    ),
)

AGENT_CTL_DEFINITION = ToolDefinition(
    name="agent_ctl",
    description=(
        "In-process subagent manager CLI (NOT a shell — never chain with &&/|/;). "
        "Subcommands: roles | run | send | ps | logs | wait | kill. "
        "Run '--help' or '<subcmd> --help' for flags. Pass long prompts via the separate 'input' parameter "
        "or '--task-file <path>'. To run multiple subagents in parallel, make multiple tool calls in one turn."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": 'Single subcommand string, e.g. \'run --role research --name rev "Check auth"\' or \'ps\' or \'run --help\'.',
            },
            "input": {
                "type": "string",
                "description": "Optional multi-line body (task text for 'run', or message body for 'send'). Passed verbatim without shell escaping.",
            },
        },
        "required": ["command"],
    },
    required_params=("command",),
    async_capable=True,
    interrupt="background",
    pricing=Free("composite"),
)

LEAF_AGENT_CTL_DEFINITION = ToolDefinition(
    name="agent_ctl",
    description=(
        "Send a message to your parent agent (spawning further subagents is disabled at maximum agent depth). "
        'Usage: command=\'send parent "<message>"\' (or pass body in \'input\'). Run \'--help\' for usage.'
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": 'Single command string: \'send parent "<message>"\' or \'send --help\'.',
            },
            "input": {
                "type": "string",
                "description": "Optional multi-line message body for 'send parent'.",
            },
        },
        "required": ["command"],
    },
    required_params=("command",),
    async_capable=True,
    interrupt="background",
    pricing=Free("composite"),
)


def _format_cli_output(payload: dict[str, Any], hints: Sequence[str]) -> str:
    if not hints:
        return json.dumps(payload, ensure_ascii=False)
    return json.dumps({**payload, "hints": list(hints)}, ensure_ascii=False)


def _effective_app_spec(manager: SubagentManager) -> CliAppSpec:
    if not manager.expose_subscriptions:
        return AGENT_CTL_APP_SPEC
    updated_subs: list[CliSubcommandSpec] = []
    for sub in AGENT_CTL_APP_SPEC.subcommands:
        if sub.name == "run":
            updated_subs.append(
                CliSubcommandSpec(
                    name=sub.name,
                    summary=sub.summary,
                    usage=sub.usage,
                    aliases=sub.aliases,
                    flags=(
                        *sub.flags,
                        CliFlagSpec("--subscribe", "string", value_hint="<dsl>", description="Advanced: explicit subtree event subscription DSL."),
                    ),
                    examples=sub.examples,
                    notes=sub.notes,
                )
            )
        else:
            updated_subs.append(sub)
    return CliAppSpec(
        tool_name=AGENT_CTL_APP_SPEC.tool_name,
        summary=AGENT_CTL_APP_SPEC.summary,
        strip_prefixes=AGENT_CTL_APP_SPEC.strip_prefixes,
        subcommands=tuple(updated_subs),
    )


async def execute_subagent_cli(
    argv: Sequence[str],
    input_text: str | None,
    manager: SubagentManager,
    ctx: Mapping[str, Any] | None = None,
) -> str:
    """Decoupled virtual CLI execution entrypoint cleanly reusable by future UDS sandbox clients."""
    leaf_only = bool(ctx.get("leaf_only")) if isinstance(ctx, Mapping) else False
    app_spec = LEAF_AGENT_CTL_APP_SPEC if leaf_only else _effective_app_spec(manager)
    tokens = strip_cli_prefix(argv, app_spec)
    if not tokens or tokens[0] in ("--help", "-h", "help"):
        if len(tokens) >= 2 and tokens[0] == "help":
            sub, _ = resolve_subcommand(tokens[1], app_spec)
            return render_subcommand_help(app_spec, sub)
        return render_app_help(app_spec)

    if leaf_only:
        first_lower = tokens[0].lower()
        if first_lower in {"roles", "run", "ps", "list", "logs", "status", "wait", "kill", "cancel", "close"}:
            raise RuntimeRequestError(
                "forbidden",
                f"agent_ctl {tokens[0]}: disabled at maximum agent depth (leaf subagent can only run 'send parent').",
            )

    sub_spec, sub_hint = resolve_subcommand(tokens[0], app_spec)
    parsed = parse_subcommand_flags(tokens[1:], sub_spec, app_spec.tool_name)
    if parsed.help_requested:
        return render_subcommand_help(app_spec, sub_spec)

    hints: list[str] = []
    if sub_hint:
        hints.append(sub_hint)
    hints.extend(parsed.hints)

    sub_name = sub_spec.name
    if sub_name == "roles":
        if parsed.positionals:
            raise VirtualCliError("unexpected_args", f"agent_ctl roles: unexpected arguments: {' '.join(parsed.positionals)}")
        return _format_cli_output(await manager.roles(), hints)

    if sub_name == "ps":
        if parsed.positionals:
            raise VirtualCliError("unexpected_args", f"agent_ctl ps: unexpected arguments: {' '.join(parsed.positionals)}")
        return _format_cli_output(
            await manager.ps(
                tree=bool(parsed.flags.get("--tree", False)),
                include_all=bool(parsed.flags.get("--all", False)),
            ),
            hints,
        )

    if sub_name == "logs":
        if not parsed.positionals:
            raise VirtualCliError("missing_argument", "agent_ctl logs: target name or session_id is required.")
        raw_tail = parsed.flags.get("--tail", 10)
        return _format_cli_output(
            await manager.logs(target=parsed.positionals[0], tail=int(raw_tail)),  # type: ignore[arg-type]
            hints,
        )

    if sub_name == "wait":
        targets = parsed.positionals if parsed.positionals else ["all"]
        raw_any = bool(parsed.flags.get("--any", False))
        raw_mode = parsed.flags.get("--mode", "any" if raw_any else "all")
        if raw_mode not in ("all", "any"):
            raise VirtualCliError("invalid_flag_value", f"agent_ctl wait: --mode must be 'all' or 'any' (got '{raw_mode}').")
        eff_wait_mode: Literal["all", "any"] = "any" if (raw_any or raw_mode == "any") else "all"
        raw_timeout = parsed.flags.get("--timeout")
        return _format_cli_output(
            await manager.wait(
                targets=targets,
                mode=eff_wait_mode,
                timeout_s=float(raw_timeout) if isinstance(raw_timeout, (int, float)) else None,
            ),
            hints,
        )

    if sub_name == "kill":
        if not parsed.positionals:
            raise VirtualCliError("missing_argument", "agent_ctl kill: target name/session_id or 'all' is required.")
        return _format_cli_output(await manager.kill(target=parsed.positionals[0]), hints)

    if sub_name == "send":
        if not parsed.positionals:
            raise VirtualCliError("missing_argument", "agent_ctl send: target (or 'parent') is required.")
        to_target = parsed.positionals[0]
        if leaf_only and to_target.lower() != "parent":
            raise RuntimeRequestError(
                "forbidden",
                "agent_ctl send: leaf subagent can only message 'parent'.",
            )
        pos_msg = " ".join(parsed.positionals[1:]).strip()
        in_msg = input_text.strip() if isinstance(input_text, str) else ""
        msg_body = "\n\n".join(p for p in (pos_msg, in_msg) if p)
        if not msg_body:
            raise VirtualCliError("missing_argument", "agent_ctl send: message text (or 'input') is required.")
        raw_timeout = parsed.flags.get("--timeout")
        return _format_cli_output(
            await manager.send(
                to=to_target,
                message=msg_body,
                steer=bool(parsed.flags.get("--steer", False)),
                background=bool(parsed.flags.get("--bg", False)),
                timeout_s=float(raw_timeout) if isinstance(raw_timeout, (int, float)) else None,
            ),
            hints,
        )

    if sub_name == "run":
        pos_task = " ".join(parsed.positionals).strip()
        in_task = input_text.strip() if isinstance(input_text, str) else ""
        task_file = parsed.flags.get("--task-file")
        task_file_str = str(task_file).strip() if isinstance(task_file, str) else ""
        combined_task = "\n\n".join(p for p in (pos_task, in_task) if p)
        if combined_task and task_file_str:
            raise VirtualCliError(
                "invalid_options",
                "agent_ctl run: specify either task text/'input' or '--task-file', not both.",
            )
        raw_timeout = parsed.flags.get("--timeout")
        raw_max_rounds = parsed.flags.get("--max-rounds")
        raw_tools = parsed.flags.get("--tools")
        raw_skills = parsed.flags.get("--skills")
        return _format_cli_output(
            await manager.run(
                task=combined_task or None,
                task_file=task_file_str or None,
                role=str(parsed.flags["--role"]) if "--role" in parsed.flags else None,
                name=str(parsed.flags["--name"]) if "--name" in parsed.flags else None,
                read_only=bool(parsed.flags.get("--read-only", False)),
                background=bool(parsed.flags.get("--bg", False)),
                effort=str(parsed.flags["--effort"]) if "--effort" in parsed.flags else None,
                timeout_s=float(raw_timeout) if isinstance(raw_timeout, (int, float)) else None,
                tools=list(raw_tools) if isinstance(raw_tools, list) else None,
                skills=list(raw_skills) if isinstance(raw_skills, list) else None,
                system_prompt=str(parsed.flags["--system-prompt"]) if "--system-prompt" in parsed.flags else None,
                max_rounds=int(raw_max_rounds) if isinstance(raw_max_rounds, (int, float)) else None,
                model=str(parsed.flags["--model"]) if "--model" in parsed.flags else None,
                subscribe=parsed.flags.get("--subscribe") if manager.expose_subscriptions else None,
            ),
            hints,
        )

    raise VirtualCliError("unknown_subcommand", f"agent_ctl: unsupported subcommand '{sub_name}'")


def wrap_leaf_agent_cli_handler(
    inner: Callable[..., Awaitable[str]],
) -> Callable[..., Awaitable[str]]:
    """Wrap an ``agent_ctl`` handler for leaf sessions (``agent_depth >= max_agent_depth``)."""
    forbidden_subs = {"roles", "run", "ps", "list", "logs", "status", "wait", "kill", "cancel", "close"}

    async def _leaf_handler(*, command: str = "", input: str | None = None, **_extra: Any) -> str:
        tokens = strip_cli_prefix(
            tokenize_virtual_cli(command, tool_name="agent_ctl"),
            LEAF_AGENT_CTL_APP_SPEC,
        )
        if not tokens or tokens[0] in ("--help", "-h", "help"):
            if len(tokens) >= 2 and tokens[0] == "help":
                sub, _ = resolve_subcommand(tokens[1], LEAF_AGENT_CTL_APP_SPEC)
                return render_subcommand_help(LEAF_AGENT_CTL_APP_SPEC, sub)
            return render_app_help(LEAF_AGENT_CTL_APP_SPEC)

        first_lower = tokens[0].lower()
        if first_lower in forbidden_subs:
            raise RuntimeRequestError(
                "forbidden",
                f"agent_ctl {tokens[0]}: disabled at maximum agent depth (leaf subagent can only run 'send parent').",
            )
        if first_lower != "send":
            # Delegate unknown typos (e.g. 'sned') to resolve_subcommand for helpful suggestion.
            resolve_subcommand(tokens[0], LEAF_AGENT_CTL_APP_SPEC)

        parsed = parse_subcommand_flags(tokens[1:], LEAF_AGENT_CTL_APP_SPEC.subcommands[0], "agent_ctl")
        if parsed.help_requested:
            return render_subcommand_help(LEAF_AGENT_CTL_APP_SPEC, LEAF_AGENT_CTL_APP_SPEC.subcommands[0])
        if not parsed.positionals or parsed.positionals[0].lower() != "parent":
            raise RuntimeRequestError(
                "forbidden",
                "agent_ctl send: leaf subagent can only message 'parent'.",
            )
        return await inner(command=command, input=input)

    return _leaf_handler


def create_subagent_cli_tool(
    manager: SubagentManager,
) -> tuple[ToolDefinition, FunctionRuntimeTool]:
    """Create the official in-process ``agent_ctl`` virtual CLI tool."""

    async def _handler(*, command: str = "", input: str | None = None, **_extra: Any) -> str:
        argv = tokenize_virtual_cli(command, tool_name="agent_ctl")
        return await execute_subagent_cli(argv, input, manager)

    tool = FunctionRuntimeTool(
        _handler,
        ToolRuntimeContract(
            "sdk.subagent_cli",
            allowed_roles=("main", "subagent"),
            capabilities=("subagent_cli",),
            background_allowed=False,
        ),
    )
    return AGENT_CTL_DEFINITION, tool


__all__ = [
    "AGENT_CTL_APP_SPEC",
    "AGENT_CTL_DEFINITION",
    "LEAF_AGENT_CTL_APP_SPEC",
    "LEAF_AGENT_CTL_DEFINITION",
    "create_subagent_cli_tool",
    "execute_subagent_cli",
    "wrap_leaf_agent_cli_handler",
]
