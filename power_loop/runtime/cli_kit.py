"""Shared in-process virtual CLI lexical kit (``cli_kit``) for ``power-loop`` SDK shells.

Used by Design 297 ``agent_ctl`` and future Design 298 ``workflow_ctl``.

Security contract:
- Pure in-process lexical tokenization; NEVER invokes ``/bin/sh`` or any subprocess.
- Enforces byte and token ceilings (``max_command_bytes=8192``, ``max_tokens=128``).
- Rejects unquoted bare shell operators (``&&``, ``||``, ``;``, ``|``, bare `` ` ``, bare ``$(``)
  ONLY outside quotes; single/double-quoted arguments (including Markdown backticks and ``&&``)
  and separate ``input`` bodies pass through verbatim without false positives.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

DEFAULT_MAX_CLI_COMMAND_BYTES = 8192
DEFAULT_MAX_CLI_TOKENS = 128


class VirtualCliError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def tokenize_virtual_cli(
    command: str,
    *,
    tool_name: str = "agent_ctl",
    max_bytes: int = DEFAULT_MAX_CLI_COMMAND_BYTES,
    max_tokens: int = DEFAULT_MAX_CLI_TOKENS,
    max_bytes_hint: str | None = None,
) -> list[str]:
    """Pure lexical shlex-like tokenizer with strict unquoted shell-operator guard."""
    if not isinstance(command, str):
        raise VirtualCliError("invalid_command", f"{tool_name}: command must be a string")
    byte_len = len(command.encode("utf-8"))
    if byte_len > max_bytes:
        hint = (
            max_bytes_hint
            if max_bytes_hint is not None
            else "Use the separate 'input' parameter or '--task-file <path>' for long prompts."
        )
        raise VirtualCliError(
            "command_too_long",
            f"{tool_name}: command exceeds {max_bytes} bytes (got {byte_len} bytes). {hint}",
        )

    tokens: list[str] = []
    cur: list[str] = []
    has_token = False
    quote: str | None = None
    i = 0
    n = len(command)

    def reject_shell_op(op: str) -> None:
        raise VirtualCliError(
            "shell_operator_forbidden",
            f"{tool_name}: shell operator '{op}' is not supported — this is an in-process single-command tool, "
            "not a shell. Issue multiple parallel tool calls in one turn instead of chaining commands; "
            "if the operator is literal text inside a prompt, wrap it in quotes or pass it via 'input'.",
        )

    while i < n:
        ch = command[i]

        if quote == "'":
            if ch == "'":
                quote = None
            else:
                cur.append(ch)
            i += 1
            continue

        if quote == '"':
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                nxt = command[i + 1]
                # Spec 08 §4.1: inside double quotes ONLY unescape `\"` and `\\`
                if nxt in ('"', "\\"):
                    cur.append(nxt)
                    i += 2
                    continue
            cur.append(ch)
            i += 1
            continue

        # Outside quotes
        if ch in (" ", "\t", "\n", "\r"):
            if has_token:
                tokens.append("".join(cur))
                cur = []
                has_token = False
                if len(tokens) > max_tokens:
                    raise VirtualCliError(
                        "too_many_tokens",
                        f"{tool_name}: command exceeds maximum of {max_tokens} tokens.",
                    )
            i += 1
            continue

        if ch == "'":
            quote = "'"
            has_token = True
            i += 1
            continue

        if ch == '"':
            quote = '"'
            has_token = True
            i += 1
            continue

        if ch == "\\":
            if i + 1 >= n:
                raise VirtualCliError(
                    "unterminated_escape",
                    f"{tool_name}: trailing backslash escape at end of command.",
                )
            cur.append(command[i + 1])
            has_token = True
            i += 2
            continue

        # Unquoted bare shell operator guard (ONLY outside quotes!)
        if ch == "&" and i + 1 < n and command[i + 1] == "&":
            reject_shell_op("&&")
        if ch == "|" and i + 1 < n and command[i + 1] == "|":
            reject_shell_op("||")
        if ch == "|":
            reject_shell_op("|")
        if ch == ";":
            reject_shell_op(";")
        if ch == "`":
            reject_shell_op("`")
        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            reject_shell_op("$(")

        cur.append(ch)
        has_token = True
        i += 1

    if quote is not None:
        raise VirtualCliError(
            "unclosed_quote",
            f"{tool_name}: unclosed {quote} quote in command string.",
        )

    if has_token:
        tokens.append("".join(cur))
        if len(tokens) > max_tokens:
            raise VirtualCliError(
                "too_many_tokens",
                f"{tool_name}: command exceeds maximum of {max_tokens} tokens.",
            )

    return tokens


def levenshtein(a: str, b: str) -> int:
    """Optimal String Alignment (Damerau-Levenshtein) distance with adjacent transposition cost = 1."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        ca = a[i - 1]
        for j in range(1, n + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            val = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                val = min(val, dp[i - 2][j - 2] + 1)
            dp[i][j] = val
    return dp[m][n]


def suggest_closest(
    raw: str,
    candidates: Iterable[str],
    *,
    max_distance: int = 2,
) -> str | None:
    needle = raw.lower()
    best: str | None = None
    best_dist = max_distance + 1
    for cand in candidates:
        d = levenshtein(needle, cand.lower())
        if d < best_dist or (d == best_dist and best is not None and cand < best):
            best_dist = d
            best = cand
    return best if best_dist <= max_distance else None


@dataclass(frozen=True)
class CliFlagSpec:
    """Canonical flag spec including leading dashes (e.g. ``'--role'``, ``'--bg'``)."""

    name: str
    type: Literal["boolean", "string", "number"]
    multi: bool = False
    split_comma: bool = True
    aliases: tuple[str, ...] = ()
    description: str = ""
    value_hint: str = ""


@dataclass(frozen=True)
class CliSubcommandSpec:
    name: str
    summary: str
    usage: str
    aliases: tuple[str, ...] = ()
    flags: tuple[CliFlagSpec, ...] = ()
    examples: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class CliAppSpec:
    tool_name: str
    summary: str
    subcommands: tuple[CliSubcommandSpec, ...]
    strip_prefixes: tuple[str, ...] = ()
    help_name_width: int | None = None


@dataclass(frozen=True)
class ParsedCliFlags:
    flags: dict[str, str | float | bool | list[str]]
    positionals: list[str]
    hints: list[str]
    help_requested: bool


def parse_subcommand_flags(
    argv: Sequence[str],
    sub_spec: CliSubcommandSpec,
    tool_name: str,
) -> ParsedCliFlags:
    """Parse subcommand argv against ``CliFlagSpec``s with alias hints, multi-value merge & typo suggestions."""
    canonical_by_flag: dict[str, CliFlagSpec] = {}
    alias_to_canonical: dict[str, str] = {}
    canonical_flags: list[str] = ["--help", "-h"]

    for f in sub_spec.flags:
        canonical_by_flag[f.name] = f
        canonical_flags.append(f.name)
        for a in f.aliases:
            canonical_by_flag[a] = f
            alias_to_canonical[a] = f.name

    flags: dict[str, str | float | bool | list[str]] = {}
    positionals: list[str] = []
    hints: list[str] = []
    seen_alias_hints: set[str] = set()
    help_requested = False

    def push_multi(canon_name: str, raw_val: str, *, split_comma: bool = True) -> None:
        if split_comma:
            parts = [p.strip() for p in raw_val.split(",") if p.strip()]
        else:
            parts = [raw_val] if raw_val != "" else []
        existing = flags.get(canon_name)
        if not isinstance(existing, list):
            existing = []
            flags[canon_name] = existing
        existing.extend(parts)

    def parse_num(flag_name: str, raw_val: str) -> float:
        try:
            num = float(raw_val)
        except ValueError as exc:
            raise VirtualCliError(
                "invalid_flag_value",
                f"{tool_name} {sub_spec.name}: flag '{flag_name}' expects a finite number (got '{raw_val}').",
            ) from exc
        if num != num or num in (float("inf"), float("-inf")):
            raise VirtualCliError(
                "invalid_flag_value",
                f"{tool_name} {sub_spec.name}: flag '{flag_name}' expects a finite number (got '{raw_val}').",
            )
        return num

    after_double_dash = False
    i = 0
    while i < len(argv):
        tok = argv[i]
        if after_double_dash:
            positionals.append(tok)
            i += 1
            continue
        if tok == "--":
            after_double_dash = True
            i += 1
            continue
        if tok in ("--help", "-h"):
            help_requested = True
            i += 1
            continue
        if not tok.startswith("-") or tok == "-":
            positionals.append(tok)
            i += 1
            continue

        # Support --flag=value syntax
        eq_idx = tok.find("=")
        raw_flag = tok[:eq_idx] if eq_idx > 0 else tok
        inline_val = tok[eq_idx + 1 :] if eq_idx > 0 else None

        spec = canonical_by_flag.get(raw_flag)
        if spec is None:
            suggestion = suggest_closest(raw_flag, canonical_flags, max_distance=2)
            hint = f" Did you mean '{suggestion}'?" if suggestion else ""
            ex = f"\nExample: {sub_spec.examples[0]}" if sub_spec.examples else ""
            raise VirtualCliError(
                "unknown_flag",
                f"{tool_name} {sub_spec.name}: unknown flag '{raw_flag}'.{hint} "
                f"Run '{sub_spec.name} --help' to see supported flags.{ex}",
            )

        if raw_flag in alias_to_canonical and raw_flag not in seen_alias_hints:
            seen_alias_hints.add(raw_flag)
            hints.append(
                f"Note: '{raw_flag}' is an alias for '{alias_to_canonical[raw_flag]}' (canonical)."
            )

        if spec.type == "boolean":
            if inline_val is not None:
                lower = inline_val.lower()
                if lower in ("true", "1", "yes"):
                    flags[spec.name] = True
                elif lower in ("false", "0", "no"):
                    flags[spec.name] = False
                else:
                    raise VirtualCliError(
                        "invalid_flag_value",
                        f"{tool_name} {sub_spec.name}: boolean flag '{spec.name}' got invalid value '{inline_val}'.",
                    )
            else:
                flags[spec.name] = True
            i += 1
            continue

        # string or number flag requires a value
        val = inline_val
        if val is None:
            if i + 1 >= len(argv):
                raise VirtualCliError(
                    "missing_flag_value",
                    f"{tool_name} {sub_spec.name}: flag '{raw_flag}' requires a value.",
                )
            i += 1
            val = argv[i]

        if spec.type == "number":
            flags[spec.name] = parse_num(spec.name, val)
        elif spec.multi:
            push_multi(spec.name, val, split_comma=spec.split_comma)
        else:
            flags[spec.name] = val
        i += 1

    return ParsedCliFlags(
        flags=flags,
        positionals=positionals,
        hints=hints,
        help_requested=help_requested,
    )


def strip_cli_prefix(tokens: Sequence[str], app: CliAppSpec) -> list[str]:
    if not tokens:
        return []
    prefixes = {app.tool_name.lower(), *(p.lower() for p in app.strip_prefixes)}
    if tokens[0].lower() in prefixes:
        return list(tokens[1:])
    return list(tokens)


def resolve_subcommand(
    raw_sub: str,
    app: CliAppSpec,
) -> tuple[CliSubcommandSpec, str | None]:
    lower = raw_sub.lower()
    canonical_names: list[str] = []
    for sub in app.subcommands:
        canonical_names.append(sub.name)
        if sub.name.lower() == lower:
            return sub, None
        for a in sub.aliases:
            if a.lower() == lower:
                return sub, f"Note: '{raw_sub}' is an alias for '{sub.name}' (canonical)."

    suggestion = suggest_closest(raw_sub, canonical_names, max_distance=2)
    hint = f" Did you mean '{suggestion}'?" if suggestion else ""
    valid = ", ".join(s.name for s in app.subcommands)
    raise VirtualCliError(
        "unknown_subcommand",
        f"{app.tool_name}: unknown subcommand '{raw_sub}'.{hint} "
        f"Available subcommands: {valid}. Run '--help' for usage.",
    )


def render_app_help(app: CliAppSpec) -> str:
    col_width = (
        app.help_name_width
        if app.help_name_width is not None
        else max([8, *(len(s.name) for s in app.subcommands)])
    )
    lines = [
        f"{app.tool_name} — {app.summary}",
        "",
        "Subcommands:",
    ]
    for sub in app.subcommands:
        alias_str = f" (aliases: {', '.join(sub.aliases)})" if sub.aliases else ""
        lines.append(f"  {sub.name:<{col_width}} {sub.summary}{alias_str}")
    lines.append("")
    lines.append(
        f"Run '<subcommand> --help' for flags and examples (e.g. '{app.subcommands[0].name} --help')."
        if app.subcommands
        else "Run '--help' for usage."
    )
    return "\n".join(lines)


def render_subcommand_help(app: CliAppSpec, sub: CliSubcommandSpec) -> str:
    lines = [
        f"{app.tool_name} {sub.name} — {sub.summary}",
        f"Usage: {sub.usage}",
    ]
    if sub.aliases:
        lines.append(f"Aliases: {', '.join(sub.aliases)}")
    if sub.flags:
        lines.append("")
        lines.append("Flags:")
        for f in sub.flags:
            alias_str = f", {', '.join(f.aliases)}" if f.aliases else ""
            val_str = f" {f.value_hint}" if f.value_hint else ("" if f.type == "boolean" else " <value>")
            multi_str = (
                (" (repeatable or comma-separated)" if f.split_comma else " (repeatable)")
                if f.multi
                else ""
            )
            lines.append(f"  {f.name}{alias_str}{val_str}  {f.description}{multi_str}".rstrip())
    if sub.notes:
        lines.append("")
        for note in sub.notes:
            lines.append(f"Note: {note}")
    if sub.examples:
        lines.append("")
        lines.append("Examples:")
        for ex in sub.examples:
            lines.append(f"  {ex}")
    return "\n".join(lines)


__all__ = [
    "CliAppSpec",
    "CliFlagSpec",
    "CliSubcommandSpec",
    "DEFAULT_MAX_CLI_COMMAND_BYTES",
    "DEFAULT_MAX_CLI_TOKENS",
    "ParsedCliFlags",
    "VirtualCliError",
    "levenshtein",
    "parse_subcommand_flags",
    "render_app_help",
    "render_subcommand_help",
    "resolve_subcommand",
    "strip_cli_prefix",
    "suggest_closest",
    "tokenize_virtual_cli",
]
