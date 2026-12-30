"""Configurable rule layer for ``bash`` / ``background_run`` (6.42.0).

Before 6.42.0 the rule layer was hard-coded in two places: the absolute deny-list in
``default_tools._dangerous_command_reason`` (privileged programs, ``rm -rf /``-style regexes, raw
device redirection) and the category policy in ``command_policy`` (which categories are always
blocked, the refusal text per category). Hosts could only choose which *grantable* categories to
block (``RuntimeEnv.blocked_command_categories``).

``CommandRules`` turns those constants into data. The built-in defaults below are exactly the old
constants, so ``CommandRules()`` / ``command_rules=None`` behaves byte-for-byte like 6.41.0.
A host overrides field by field (``from_overrides``): a field that is absent or ``None`` keeps the
built-in value; a field that is present **replaces** it (an empty list really means "none").

What is deliberately *not* here: the POWER_LOOP_HOME path guard in ``default_tools`` — it protects
the runtime's own files, not a policy choice about which commands an agent may run.

PROVISIONAL.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

#: Categories the classifier in ``command_policy`` knows about (ordered most-severe first).
CATEGORIES: tuple[str, ...] = ("package_install", "download", "pipe_to_shell", "daemon")


@dataclass(frozen=True)
class DenyPattern:
    """One absolute-deny regex. Matched (``re.search``) against the lowered, whitespace-collapsed command."""

    name: str
    pattern: str
    reason: str


DEFAULT_DENY_PROGRAMS: frozenset[str] = frozenset({
    "sudo", "su", "shutdown", "reboot", "halt", "poweroff", "mkfs", "diskutil", "dd",
})

DEFAULT_DENY_PATTERNS: tuple[DenyPattern, ...] = (
    # Recursive/force rm targeting root, home, or a top-level SYSTEM directory. The target alternatives
    # deliberately allow /tmp and relative paths (scratch is fine) while blocking '/', '~', '$HOME',
    # '~/…', '$HOME/…', and '/etc', '/usr/local', '/var/…' etc. The flag group repeats so
    # 'rm -r -f /x' is caught too.
    DenyPattern(
        name="rm_rf_system",
        pattern=(
            r"\brm[ \t]+"
            r"(?:(?:-[a-z]+|--[a-z0-9-]+)[ \t]+)*"
            r"(?:-[a-z]*[rf][a-z]*|--(?:recursive|force|no-preserve-root))[ \t]+"
            r"(?:(?:[^\s;&|()'\"`]+|'[^']*'|\"[^\"]*\")[ \t]+)*"
            r"['\"]?(?:/+(?:\*|\s|$|['\"])"
            r"|~(?:/|\s|$|['\"])"
            r"|\$home(?:/|\s|$|['\"])|\$\{home\}"
            r"|/+(?:bin|boot|dev|etc|home|lib|lib64|opt|proc|root|run|sbin|srv|sys|usr|var)(?:/|\s|$|['\"]))"
        ),
        reason="refusing recursive deletion of a root/home/system path",
    ),
    DenyPattern(
        name="raw_device_redirect",
        pattern=r">\s*/dev/(sd|disk|rdisk|nvme|zero|mem)",
        reason="refusing redirection to raw device paths",
    ),
)

DEFAULT_ALWAYS_BLOCKED: frozenset[str] = frozenset({"pipe_to_shell"})

DEFAULT_CATEGORY_MESSAGES: Mapping[str, str] = {
    "package_install": (
        "installing packages (npm/pip/apt/cargo…) is disabled for this agent. Use what is preinstalled "
        "in the sandbox; if something is genuinely missing, tell the user so the platform can add it. "
        "For screenshots of HTML prototypes use the render_html tool, not a browser install."
    ),
    "download": (
        "downloading files with curl/wget/git clone is disabled for this agent. Use the platform's "
        "fetch_file / web_read tools for content you need, or ask the user to provide the file."
    ),
    "pipe_to_shell": (
        "piping a download straight into a shell/interpreter (curl … | sh) is never allowed."
    ),
    "daemon": (
        "starting long-running/background daemons is disabled for this agent. Run the command in the "
        "foreground with a timeout, or use the background_run tool for a bounded job."
    ),
}


@dataclass(frozen=True)
class CommandRules:
    """The whole rule layer as data. Defaults == the pre-6.42.0 hard-coded constants."""

    #: Program basenames refused anywhere in the command (``sudo``, ``dd``…).
    deny_programs: frozenset[str] = DEFAULT_DENY_PROGRAMS
    #: Absolute-deny regexes.
    deny_patterns: tuple[DenyPattern, ...] = DEFAULT_DENY_PATTERNS
    #: Categories blocked for every agent regardless of its grants.
    always_blocked: frozenset[str] = DEFAULT_ALWAYS_BLOCKED
    #: Extra regexes (``re.search``, case-insensitive) that also put a command into a category —
    #: *added* to the built-in lexical classifier.
    category_patterns: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: Refusal text per category (falls back to the built-in text for categories not listed).
    category_messages: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_CATEGORY_MESSAGES))


DEFAULT_COMMAND_RULES = CommandRules()


@lru_cache(maxsize=512)
def _compile(pattern: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(pattern, flags)


def _tokenize_for_deny(command: str, *, preserve_newlines: bool = False) -> list[str]:
    import shlex

    def _lex(text: str) -> list[str]:
        try:
            lexer = shlex.shlex(
                text,
                posix=True,
                punctuation_chars=";&|()<>\n" if preserve_newlines else True,
            )
            lexer.whitespace_split = True
            if preserve_newlines:
                lexer.whitespace = " \t\r"
            lexer.commenters = ""
            raw = list(lexer)
            if preserve_newlines:
                return [";" if "\n" in t and set(t) <= {"\n", ";", "&", "|"} else t for t in raw]
            return raw
        except ValueError:
            if preserve_newlines:
                out: list[str] = []
                for line in text.splitlines():
                    out.extend(part for part in re.split(r"([;|&()<>]+|[ \t]+)", line) if part and not part.isspace())
                    out.append(";")
                return out
            return [part for part in re.split(r"[\s;|&()<>]+", text) if part]

    tokens: list[str] = []
    for tok in _lex(command):
        if not tok:
            continue
        cleaned = tok
        if cleaned.startswith("$("):
            cleaned = cleaned[2:]
        cleaned = cleaned.strip("`")
        if cleaned:
            tokens.append(cleaned)
        if "$(" in tok or "`" in tok:
            inner = tok.replace("$(", " ").replace("`", " ")
            for sub in _lex(inner):
                sub_clean = sub.strip("`(){}")
                if sub_clean:
                    tokens.append(sub_clean)
        elif "{" in cleaned or "}" in cleaned:
            stripped = cleaned.strip("{}")
            if stripped and stripped != cleaned:
                tokens.append(stripped)
    return tokens


_NESTED_SHELLS: frozenset[str] = frozenset({"sh", "bash", "zsh", "dash", "ksh", "ash"})


def _extract_nested_scripts(tokens: list[str]) -> list[str]:
    """Extract inline script arguments from ``sh/bash -c/-ec/-- <script>`` and ``eval [--] <script>``."""
    from pathlib import Path

    scripts: list[str] = []
    n = len(tokens)
    for i, tok in enumerate(tokens):
        base = Path(tok).name.lower()
        if base in _NESTED_SHELLS:
            saw_c = False
            j = i + 1
            while j < n:
                flag = tokens[j]
                if flag == "--":
                    j += 1
                    if saw_c and j < n and tokens[j].strip():
                        scripts.append(tokens[j])
                    break
                if flag in {"-o", "+o", "-O", "+O"}:
                    j += 2
                    continue
                if flag == "-c" or re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", flag):
                    saw_c = True
                    j += 1
                    continue
                if flag.startswith("-") or flag.startswith("+"):
                    j += 1
                    continue
                if saw_c and flag.strip():
                    scripts.append(flag)
                break
        elif base == "eval" and i + 1 < n:
            eval_args = tokens[i + 1 :]
            if eval_args and eval_args[0] == "--":
                eval_args = eval_args[1:]
            rest = " ".join(eval_args).strip()
            if rest:
                scripts.append(rest)
    return scripts


def dangerous_command_reason(
    command: str, rules: CommandRules | None = None, *, _depth: int = 0
) -> str | None:
    """Absolute deny-list check. Returns the refusal reason, or None when the command is allowed."""
    if _depth > 4:
        return None
    r = rules or DEFAULT_COMMAND_RULES
    # Elide POSIX line continuations so `su\\\ndo` or `rm -r\\\nf /` cannot bypass checks (F-PY-P0-15).
    unwrapped = re.sub(r"\\\r?\n", "", command)
    tokens = _tokenize_for_deny(unwrapped)
    # Preserve newline statement boundaries while collapsing horizontal spaces so multi-line
    # scripts (e.g. `rm -rf ./tmp\ncd /home/user`) never falsely match across lines.
    normalized_lines = re.sub(r"[ \t]+", " ", unwrapped.replace("\r\n", "\n").replace("\r", "\n").strip().lower())
    compact_candidates = [normalized_lines]
    sep_tokens = _tokenize_for_deny(unwrapped, preserve_newlines=True)
    if sep_tokens:
        # Lexical token stream removes intra-word quotes (`r""m -rf /`, `rm -rf "/"`).
        dequoted_compact = re.sub(r"[ \t]+", " ", " ".join(sep_tokens).strip().lower())
        if dequoted_compact != compact_candidates[0]:
            compact_candidates.append(dequoted_compact)
    for dp in r.deny_patterns:
        compiled = _compile(dp.pattern)
        if any(compiled.search(cand) for cand in compact_candidates):
            return dp.reason
    if r.deny_programs:
        from pathlib import Path

        used = sorted({
            Path(t).name.lower()
            for t in tokens
            if t and not t.startswith("-") and t not in {"{", "}", "!", ";"}
        } & set(r.deny_programs))
        if used:
            return f"refusing privileged or device-level command: {', '.join(used)}"
    if _depth < 4:
        for script in _extract_nested_scripts(tokens):
            nested = dangerous_command_reason(script, r, _depth=_depth + 1)
            if nested is not None:
                return nested
    return None


def extra_categories(command: str, rules: CommandRules | None = None) -> set[str]:
    """Categories hit by the host's extra regexes (the built-in classifier is separate)."""
    r = rules or DEFAULT_COMMAND_RULES
    hit: set[str] = set()
    for cat, patterns in (r.category_patterns or {}).items():
        if any(_compile(p, re.I).search(command) for p in patterns):
            hit.add(cat)
    return hit


def category_message(category: str, rules: CommandRules | None = None) -> str:
    r = rules or DEFAULT_COMMAND_RULES
    return (r.category_messages or {}).get(category) or DEFAULT_CATEGORY_MESSAGES.get(
        category, f"commands in category {category!r} are disabled for this agent."
    )


# ── host config (JSON) ⇄ CommandRules ────────────────────────────────────────


def _str_list(value: Any, what: str, errors: list[str]) -> list[str] | None:
    if not isinstance(value, list | tuple):
        errors.append(f"{what} must be a list of strings")
        return None
    out = [str(v).strip() for v in value if str(v).strip()]
    return out


def _check_regex(pattern: str, what: str, errors: list[str]) -> bool:
    try:
        re.compile(pattern)
    except re.error as exc:
        errors.append(f"{what}: invalid regex ({exc})")
        return False
    return True


def validate_overrides(overrides: Mapping[str, Any] | None) -> list[str]:
    """Problems with a host override dict; empty list = valid."""
    errors: list[str] = []
    _build(overrides, errors)
    return errors


def from_overrides(overrides: Mapping[str, Any] | None) -> CommandRules:
    """Build rules from a host override dict. Absent / None fields keep the built-in value.

    Raises ``ValueError`` (all problems joined) on invalid input — hosts validate at save time and
    fall back to ``DEFAULT_COMMAND_RULES`` at run time if a stored value is somehow bad.
    """
    errors: list[str] = []
    rules = _build(overrides, errors)
    if errors:
        raise ValueError("; ".join(errors))
    return rules


def _build(overrides: Mapping[str, Any] | None, errors: list[str]) -> CommandRules:
    o = overrides if isinstance(overrides, Mapping) else {}
    if overrides is not None and not isinstance(overrides, Mapping):
        errors.append("command rules must be an object")
    kw: dict[str, Any] = {}

    if o.get("deny_programs") is not None:
        progs = _str_list(o["deny_programs"], "deny_programs", errors)
        if progs is not None:
            bad = [p for p in progs if "/" in p or " " in p]
            if bad:
                errors.append(f"deny_programs: program names only (no paths / spaces): {bad}")
            kw["deny_programs"] = frozenset(progs)

    if o.get("deny_patterns") is not None:
        items = o["deny_patterns"]
        if not isinstance(items, list | tuple):
            errors.append("deny_patterns must be a list of {name, pattern, reason}")
        else:
            pats: list[DenyPattern] = []
            names: set[str] = set()
            for i, it in enumerate(items):
                if not isinstance(it, Mapping):
                    errors.append(f"deny_patterns[{i}] must be an object")
                    continue
                name = str(it.get("name") or "").strip() or f"pattern_{i + 1}"
                pattern = str(it.get("pattern") or "").strip()
                reason = str(it.get("reason") or "").strip() or f"refusing command matching rule {name}"
                if not pattern:
                    errors.append(f"deny_patterns[{i}] ({name}): pattern is empty")
                    continue
                if name in names:
                    errors.append(f"deny_patterns: duplicate name {name!r}")
                names.add(name)
                if _check_regex(pattern, f"deny_patterns[{i}] ({name})", errors):
                    pats.append(DenyPattern(name=name, pattern=pattern, reason=reason))
            kw["deny_patterns"] = tuple(pats)

    if o.get("always_blocked") is not None:
        cats = _str_list(o["always_blocked"], "always_blocked", errors)
        if cats is not None:
            unknown = [c for c in cats if c not in CATEGORIES]
            if unknown:
                errors.append(f"always_blocked: unknown categories {unknown} (known: {list(CATEGORIES)})")
            kw["always_blocked"] = frozenset(c for c in cats if c in CATEGORIES)

    if o.get("category_patterns") is not None:
        cp = o["category_patterns"]
        if not isinstance(cp, Mapping):
            errors.append("category_patterns must be an object {category: [regex, …]}")
        else:
            out: dict[str, tuple[str, ...]] = {}
            for cat, pats in cp.items():
                if cat not in CATEGORIES:
                    errors.append(f"category_patterns: unknown category {cat!r} (known: {list(CATEGORIES)})")
                    continue
                lst = _str_list(pats, f"category_patterns.{cat}", errors)
                if lst is None:
                    continue
                ok = [p for p in lst if _check_regex(p, f"category_patterns.{cat}", errors)]
                if ok:
                    out[cat] = tuple(ok)
            kw["category_patterns"] = out

    if o.get("category_messages") is not None:
        cm = o["category_messages"]
        if not isinstance(cm, Mapping):
            errors.append("category_messages must be an object {category: text}")
        else:
            msgs = dict(DEFAULT_CATEGORY_MESSAGES)
            for cat, text in cm.items():
                if cat not in CATEGORIES:
                    errors.append(f"category_messages: unknown category {cat!r}")
                    continue
                if str(text or "").strip():
                    msgs[cat] = str(text).strip()
            kw["category_messages"] = msgs

    return CommandRules(**kw)


def defaults_as_dict() -> dict[str, Any]:
    """The built-in rules in the same JSON shape ``from_overrides`` accepts (for host UIs)."""
    return rules_as_dict(DEFAULT_COMMAND_RULES)


def rules_as_dict(rules: CommandRules) -> dict[str, Any]:
    return {
        "deny_programs": sorted(rules.deny_programs),
        "deny_patterns": [{"name": p.name, "pattern": p.pattern, "reason": p.reason} for p in rules.deny_patterns],
        "always_blocked": [c for c in CATEGORIES if c in rules.always_blocked],
        "category_patterns": {k: list(v) for k, v in (rules.category_patterns or {}).items()},
        "category_messages": {c: category_message(c, rules) for c in CATEGORIES},
    }


__all__ = [
    "CATEGORIES",
    "DEFAULT_ALWAYS_BLOCKED",
    "DEFAULT_CATEGORY_MESSAGES",
    "DEFAULT_COMMAND_RULES",
    "DEFAULT_DENY_PATTERNS",
    "DEFAULT_DENY_PROGRAMS",
    "CommandRules",
    "DenyPattern",
    "category_message",
    "dangerous_command_reason",
    "defaults_as_dict",
    "extra_categories",
    "from_overrides",
    "rules_as_dict",
    "validate_overrides",
]
