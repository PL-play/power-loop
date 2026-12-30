"""Category-level command policy for ``bash`` / ``background_run`` (rule layer).

`_dangerous_command_reason` in default_tools is the *absolute* deny-list (sudo, mkfs, rm -rf /…).
This module is the layer above it: it classifies a shell command into coarse **categories** —
installing packages, downloading files, piping a download into an interpreter, starting daemons —
and the host decides per agent which categories are blocked (``RuntimeEnv.blocked_command_categories``).

Why a category layer and not one big regex: a sandbox that can reach npm/pypi through the egress
proxy *will* have a model install playwright + chromium the first time a skill points it at a
tool it doesn't have (that is exactly what happened, and it cost 20 minutes and a few hundred MB).
The fix is not to blacklist "playwright" — it is to make "install software" a capability the
operator grants, with a refusal message that tells the model what to do instead.

Lexical only, no semantics: we split on shell operators (shlex with punctuation_chars) and look at
each simple command's program name + subcommand. False negatives are possible (``python -c
"import subprocess; …"``); that is what the host's optional LLM review layer is for. False
positives are cheap: the model gets a tool result telling it the category and the exit.

Library default: nothing blocked except ``pipe_to_shell`` (there is no legitimate use for
``curl … | sh`` inside an agent sandbox). Hosts opt in to more. Since 6.42.0 the always-blocked set,
extra category regexes and the refusal text are data (``command_rules.CommandRules``) a host can override.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

from power_loop.tools.command_rules import (
    CATEGORIES,
    DEFAULT_ALWAYS_BLOCKED,
    DEFAULT_CATEGORY_MESSAGES,
    CommandRules,
    category_message,
    extra_categories,
)

#: Built-in "always blocked" set (hosts can override it via ``CommandRules.always_blocked``, 6.42.0).
ALWAYS_BLOCKED: frozenset[str] = DEFAULT_ALWAYS_BLOCKED

_OPERATORS = {"|", "||", "&&", ";", "&", "(", ")", ";;", "|&"}
_PIPE_OPERATORS = {"|", "|&"}
_SHELL_KEYWORDS = frozenset({
    "{", "}", "!", "if", "then", "elif", "else", "fi", "do", "done", "while", "until", "coproc",
})
_INTERPRETERS = {"sh", "bash", "zsh", "dash", "ksh", "python", "python3", "node", "perl", "ruby", "php"}
_WRAPPERS = {"env", "nice", "time", "command", "exec", "builtin", "nohup", "setsid", "stdbuf", "timeout", "sudo"}
_WRAPPER_VALUE_FLAGS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "timeout": frozenset({"-k", "-s", "--kill-after", "--signal"}),
    "sudo": frozenset({"-u", "-g", "-C", "-h", "-p", "-r", "-t", "-T", "-U", "--user", "--group"}),
}
_DOWNLOAD_PIPE_SOURCES = {"curl", "wget"}

_NODE_PM = {"npm", "pnpm", "yarn", "bun"}
_NODE_PM_INSTALL = {"i", "install", "add", "ci", "update", "upgrade", "up", "dlx", "exec"}
_PY_PM = {"pip", "pip3", "pipx", "poetry", "uv", "conda", "mamba", "pipenv"}
_PY_PM_INSTALL = {"install", "add", "sync", "download"}
_SYS_PM = {"apt", "apt-get", "apk", "yum", "dnf", "brew", "pacman", "zypper", "snap"}
_SYS_PM_INSTALL = {"install", "add", "reinstall", "upgrade", "dist-upgrade"}
_LANG_PM = {"cargo": {"install"}, "gem": {"install"}, "go": {"install", "get"}, "cpan": {"install"}}
_DAEMON_PROGS = {"systemctl", "service", "daemonize", "pm2", "forever", "supervisord", "supervisorctl",
                 "screen", "tmux", "start-stop-daemon"}
_SERVER_PROGS = {"node", "python", "python3", "npm", "npx", "pnpm", "yarn", "bun", "deno", "serve",
                 "http-server", "uvicorn", "gunicorn", "flask", "ruby", "php", "caddy", "nginx"}

_PIPE_TO_SHELL_RE = re.compile(
    r"<\(\s*(?:/\S+/)?(?:curl|wget)\b"
    r"|(?:^|[\s;&|({!])(?:/\S+/)?(?:sh|bash|zsh|dash|ksh|python\d*(?:\.\d+)?|node|perl|ruby|php)[ \t]+-[a-zA-Z]*c[a-zA-Z]*[ \t]+[\"']?(?:\$\(|`)\s*(?:/\S+/)?(?:curl|wget)\b"
    r"|(?:^|[\s;&|({!])(?:/\S+/)?(?:sh|bash|zsh|dash|ksh|python\d*(?:\.\d+)?|node|perl|ruby|php)(?:[ \t]+[^\s;&|()<>]+)*[ \t]*<<<[ \t]*[\"']?(?:\$\(|`)\s*(?:/\S+/)?(?:curl|wget)\b"
    r"|(?:^|[\s;&|({!])eval[ \t]+[\"']?(?:\$\(|`)\s*(?:/\S+/)?(?:curl|wget)\b",
    re.I,
)


def _is_interpreter(prog: str) -> bool:
    name = prog.lower()
    return name in _INTERPRETERS or bool(re.fullmatch(r"python\d+(?:\.\d+)?", name))


_REDIR_THREE = {"<<<", "&>>", "<<-"}
_REDIR_TWO = {">>", "<<", "<>", ">|", ">&", "<&", "&>"}
_REDIR_ONE = {"<", ">"}
_STDOUT_FILE_REDIRS = {">", ">>", ">|", "1>", "1>>", "1>|", "&>", "&>>"}


def _lex_shell_tokens(command: str) -> list[tuple[str, str]]:
    """Tokenize a shell command into ``(text, kind)`` pairs (``word`` / ``redir`` / ``op``)."""
    out: list[tuple[str, str]] = []
    buf: list[str] = []
    in_word = False
    word_quoted = False
    i = 0
    n = len(command)

    def flush() -> None:
        nonlocal in_word, word_quoted
        if in_word:
            out.append(("".join(buf), "word"))
            buf.clear()
            in_word = False
            word_quoted = False

    def emit_redir(op: str) -> None:
        nonlocal in_word, word_quoted
        if in_word and not word_quoted and not op.startswith("&") and all("0" <= c <= "9" for c in buf):
            fd = "".join(buf)
            buf.clear()
            in_word = False
            word_quoted = False
            out.append((fd + op, "redir"))
        else:
            flush()
            out.append((op, "redir"))

    while i < n:
        ch = command[i]
        if ch in " \t\r":
            flush()
            i += 1
            continue
        if ch == "'":
            in_word = True
            word_quoted = True
            i += 1
            while i < n and command[i] != "'":
                buf.append(command[i])
                i += 1
            if i < n:
                i += 1
            continue
        if ch == '"':
            in_word = True
            word_quoted = True
            i += 1
            while i < n and command[i] != '"':
                if command[i] == "\\" and i + 1 < n and command[i + 1] in {'"', "\\", "$", "`", "\n"}:
                    if command[i + 1] != "\n":
                        buf.append(command[i + 1])
                    i += 2
                else:
                    buf.append(command[i])
                    i += 1
            if i < n:
                i += 1
            continue
        if ch == "\\":
            if i + 1 < n:
                if command[i + 1] == "\n":
                    i += 2
                    continue
                if command[i + 1] == "\r" and i + 2 < n and command[i + 2] == "\n":
                    i += 3
                    continue
                in_word = True
                word_quoted = True
                buf.append(command[i + 1])
                i += 2
            else:
                in_word = True
                word_quoted = True
                buf.append(ch)
                i += 1
            continue
        if ch == "#" and not in_word:
            while i < n and command[i] != "\n":
                i += 1
            continue
        three = command[i : i + 3]
        if three in _REDIR_THREE:
            emit_redir(three)
            i += 3
            continue
        two = command[i : i + 2]
        if two in _REDIR_TWO:
            emit_redir(two)
            i += 2
            continue
        if ch in _REDIR_ONE:
            emit_redir(ch)
            i += 1
            continue
        if len(two) == 2 and two in _OPERATORS:
            flush()
            out.append((two, "op"))
            i += 2
            continue
        if ch in _OPERATORS or ch == "\n":
            flush()
            out.append((ch, "op"))
            i += 1
            continue
        in_word = True
        buf.append(ch)
        i += 1
    flush()
    return out


def _has_file_output_redirect(seg_tokens: list[tuple[str, str]]) -> bool:
    for idx, (tok, kind) in enumerate(seg_tokens):
        if kind != "redir" or tok not in _STDOUT_FILE_REDIRS:
            continue
        target = seg_tokens[idx + 1][0] if idx + 1 < len(seg_tokens) and seg_tokens[idx + 1][1] == "word" else ""
        if target != "/dev/null":
            return True
    return False


def _segments_with_separators(command: str) -> list[tuple[list[tuple[str, str]], str]]:
    """Split a shell command into (typed_token_list, preceding_separator) pairs.

    Preserves ``(`` and ``)`` as explicit marker segments so callers can track subshell
    grouping boundaries for multi-stage download-to-shell taint tracking.
    """
    tokens = _lex_shell_tokens(command)
    segs: list[tuple[list[tuple[str, str]], str]] = []
    cur: list[tuple[str, str]] = []
    pending_sep = ""
    for tok, kind in tokens:
        if kind == "op":
            if cur:
                segs.append((cur, pending_sep))
                cur = []
                pending_sep = ""
            if tok == "&":
                segs.append(([("&", "op")], "&"))  # marker: previous segment was backgrounded
                pending_sep = ""
            elif tok in {"(", ")"}:
                segs.append(([(tok, "op")], pending_sep))
                pending_sep = ""
            else:
                pending_sep = tok
        else:
            cur.append((tok, kind))
    if cur:
        segs.append((cur, pending_sep))
    return segs


def _segments(command: str) -> list[list[str]]:
    """Split a shell command into simple commands (token lists) on operators."""
    return [
        [tok for tok, _ in seg]
        for seg, _ in _segments_with_separators(command)
        if seg not in ([("(", "op")], [(")", "op")])
    ]


def _program(seg: list[str]) -> tuple[str, list[str]]:
    """Program basename + remaining args, skipping shell keywords, ``FOO=bar`` assignments, and wrappers."""
    i = 0
    while i < len(seg):
        tok = seg[i]
        if tok in _SHELL_KEYWORDS:
            i += 1
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tok):
            i += 1
            continue
        name = Path(tok).name
        if name in _WRAPPERS:
            value_flags = _WRAPPER_VALUE_FLAGS.get(name, frozenset())
            split_string = False
            i += 1
            # `timeout 30 cmd`, `timeout 1.5s cmd`, `nice -n 5 cmd`, `env -S sh`, `env -u FOO sh`:
            # skip wrapper options/values
            while i < len(seg):
                opt = seg[i]
                if opt == "--":
                    i += 1
                    break
                if name == "env" and opt in {"-S", "--split-string"}:
                    split_string = True
                    i += 1
                    continue
                if name == "env" and opt.startswith("--split-string="):
                    payload = opt.split("=", 1)[1].strip()
                    if payload:
                        try:
                            parts = shlex.split(payload, posix=True)
                        except ValueError:
                            parts = payload.split()
                        if parts:
                            return _program(parts + seg[i + 1:])
                    i += 1
                    continue
                if opt in value_flags:
                    i += 2
                    continue
                if opt.startswith("-") or re.fullmatch(r"\d+(?:\.\d+)?[smhd]?", opt):
                    i += 1
                    continue
                break
            if split_string and i < len(seg) and any(ch.isspace() for ch in seg[i]):
                try:
                    parts = shlex.split(seg[i], posix=True)
                except ValueError:
                    parts = seg[i].split()
                if parts:
                    return _program(parts + seg[i + 1:])
            continue
        return name, seg[i + 1:]
    return "", []


def _subcommand(args: list[str]) -> str:
    for a in args:
        if not a.startswith("-"):
            return a
    return ""


_SHELL_PROGS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})


def _extract_command_substitutions(command: str) -> list[str]:
    """Extract nested ``$(...)`` and backtick `` `...` `` command substitutions outside single quotes."""
    found: list[str] = []
    i = 0
    n = len(command)
    in_single = False
    in_double = False
    while i < n:
        ch = command[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = not in_double
            i += 1
            continue
        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            # Scan balanced $( ... ) respecting nested quotes & parens.
            start = i + 2
            j = start
            depth = 1
            sub_single = False
            sub_double = False
            while j < n and depth > 0:
                c = command[j]
                if sub_single:
                    if c == "'":
                        sub_single = False
                    j += 1
                    continue
                if c == "\\" and j + 1 < n:
                    j += 2
                    continue
                if c == "'" and not sub_double:
                    sub_single = True
                    j += 1
                    continue
                if c == '"':
                    sub_double = not sub_double
                    j += 1
                    continue
                if not sub_double:
                    if c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                        if depth == 0:
                            break
                j += 1
            body = command[start:j].strip()
            if body:
                found.append(body)
            i = j + 1 if j < n else n
            continue
        if ch == "`":
            start = i + 1
            j = start
            while j < n:
                if command[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if command[j] == "`":
                    break
                j += 1
            body = command[start:j].strip()
            if body:
                found.append(body)
            i = j + 1 if j < n else n
            continue
        i += 1
    return found


def _extract_shell_c_script(args: list[str]) -> str | None:
    """Return the script string passed to ``sh/bash -c <script>`` (including ``-c --``, ``-c -e``, ``-lc``).

    In POSIX ``sh``/``bash``, ``-c`` is a boolean option taking no option-argument: the command
    string is the first non-option positional operand after all flags and ``--``.
    """
    saw_c = False
    i = 0
    n = len(args)
    while i < n:
        a = args[i]
        if a == "--":
            i += 1
            return args[i] if saw_c and i < n else None
        if a in {"-o", "+o", "-O", "+O"}:
            i += 2
            continue
        if a == "-c" or re.fullmatch(r"-[a-zA-Z]*c[a-zA-Z]*", a):
            saw_c = True
            i += 1
            continue
        if a.startswith("-") or a.startswith("+"):
            i += 1
            continue
        return a if saw_c else None
    return None


def classify_command(command: str, *, _depth: int = 0) -> set[str]:
    """Return the set of policy categories a command touches (empty = plain)."""
    cats: set[str] = set()
    if not command or not command.strip() or _depth > 4:
        return cats
    # Normalize POSIX line continuations before regex and lexical inspection (F-PY-P0-15).
    command = re.sub(r"\\\r?\n", "", command)
    if _PIPE_TO_SHELL_RE.search(command):
        cats.add("pipe_to_shell")
    for sub_cmd in _extract_command_substitutions(command):
        cats.update(classify_command(sub_cmd, _depth=_depth + 1))
    segs_with_seps = _segments_with_separators(command)
    pipeline_has_download = False
    # Each open compound group `(` or `{` stores [stdin_tainted, produced_download]
    group_stack: list[list[bool]] = []
    for idx, (typed_seg, sep) in enumerate(segs_with_seps):
        if typed_seg == [("&", "op")]:
            pipeline_has_download = False
            continue
        if typed_seg == [("(", "op")]:
            entered_tainted = (sep in _PIPE_OPERATORS and pipeline_has_download) or any(
                frame[0] for frame in group_stack
            )
            group_stack.append([entered_tainted, False])
            pipeline_has_download = entered_tainted
            continue
        if typed_seg == [(")", "op")]:
            if group_stack:
                _in_taint, produced_dl = group_stack.pop()
                if produced_dl:
                    pipeline_has_download = True
                    if group_stack:
                        group_stack[-1][1] = True
                else:
                    pipeline_has_download = any(frame[0] for frame in group_stack)
            continue

        group_stdin_tainted = any(frame[0] for frame in group_stack)
        if sep not in _PIPE_OPERATORS:
            pipeline_has_download = group_stdin_tainted

        seg = [tok for tok, _ in typed_seg]
        # Track brace-group `{` ... `}` entry/exit so `curl ... | { true; sh; }` keeps stdin taint
        # and `{ curl ...; } | sh` propagates download production out of `}`.
        leading_braces = 0
        while leading_braces < len(seg) and seg[leading_braces] == "{":
            entered_tainted = (
                leading_braces == 0 and sep in _PIPE_OPERATORS and pipeline_has_download
            ) or any(frame[0] for frame in group_stack)
            group_stack.append([entered_tainted, False])
            pipeline_has_download = entered_tainted
            leading_braces += 1
        group_stdin_tainted = any(frame[0] for frame in group_stack)
        trailing_closes = 0
        while trailing_closes < len(seg) and seg[-1 - trailing_closes] == "}":
            trailing_closes += 1

        prog, args = _program(seg)
        if not prog:
            for _ in range(trailing_closes):
                if group_stack:
                    _in_taint, produced_dl = group_stack.pop()
                    if produced_dl:
                        pipeline_has_download = True
                        if group_stack:
                            group_stack[-1][1] = True
                    else:
                        pipeline_has_download = any(frame[0] for frame in group_stack)
            continue
        prog_l = prog.lower()
        effective_piped_in = (sep in _PIPE_OPERATORS) or group_stdin_tainted
        if effective_piped_in and (pipeline_has_download or group_stdin_tainted) and _is_interpreter(prog_l):
            cats.add("pipe_to_shell")
        if prog_l in _DOWNLOAD_PIPE_SOURCES:
            pipeline_has_download = True
            if group_stack:
                group_stack[-1][1] = True
        sub = _subcommand(args)
        backgrounded = idx + 1 < len(segs_with_seps) and segs_with_seps[idx + 1][0] == [("&", "op")]

        # ── package_install ──
        if prog in _NODE_PM and (sub in _NODE_PM_INSTALL or (prog == "yarn" and not sub)):
            cats.add("package_install")
        elif prog == "npx" or prog == "corepack":
            cats.add("package_install")
        elif prog in _PY_PM:
            subs = {a.lower() for a in args if not a.startswith("-")}
            if subs & _PY_PM_INSTALL or (prog == "uv" and "pip" in subs and "install" in subs):
                cats.add("package_install")
            if "download" in subs:
                cats.add("download")
        elif prog.startswith("python") and "-m" in args:
            m = args.index("-m")
            if m + 1 < len(args):
                mod = args[m + 1].lower()
                if mod == "ensurepip":
                    cats.add("package_install")
                elif mod == "pip":
                    mod_subs = {a.lower() for a in args[m + 2:] if not a.startswith("-")}
                    if mod_subs & _PY_PM_INSTALL:
                        cats.add("package_install")
                    if "download" in mod_subs:
                        cats.add("download")
        elif prog in _SYS_PM and sub in _SYS_PM_INSTALL:
            cats.add("package_install")
        elif prog in _LANG_PM and sub in _LANG_PM[prog]:
            cats.add("package_install")
        elif prog == "playwright" and sub == "install":
            cats.add("package_install")

        # ── download ──
        if prog == "curl":
            if _has_file_output_redirect(typed_seg) or any(
                a in {"-o", "-O", "--output", "--remote-name", "-J", "--remote-header-name"}
                or a.startswith(("-o", "--output=")) or re.fullmatch(r"-[a-zA-Z]*[oO][a-zA-Z]*", a)
                for a in args
            ):
                cats.add("download")
        elif prog == "wget":
            # Evaluate the LAST -O / --output-document flag (GNU wget last-option-wins semantics)
            # so `wget -O - -O evil.sh url` cannot masquerade as stdout-only.
            last_output: str | None = None
            ai = 0
            while ai < len(args):
                a = args[ai]
                if a == "--":
                    break
                if a in {"-O", "--output-document"}:
                    last_output = args[ai + 1] if ai + 1 < len(args) else ""
                    ai += 2
                    continue
                if a.startswith("--output-document="):
                    last_output = a.split("=", 1)[1]
                elif a.startswith("-O") and len(a) > 2:
                    last_output = a[2:]
                elif a.startswith("-") and not a.startswith("--") and "O" in a[1:]:
                    oidx = a.index("O")
                    if oidx + 1 < len(a):
                        last_output = a[oidx + 1:]
                    else:
                        last_output = args[ai + 1] if ai + 1 < len(args) else ""
                        ai += 2
                        continue
                ai += 1
            to_stdout = last_output == "-"
            if not to_stdout or _has_file_output_redirect(typed_seg):
                cats.add("download")
        elif prog in {"aria2c", "axel"}:
            cats.add("download")
        elif prog == "git" and sub in {"clone", "fetch", "pull"}:
            cats.add("download")

        # ── daemon ──
        if prog in _DAEMON_PROGS:
            cats.add("daemon")
        elif backgrounded and prog in _SERVER_PROGS:
            cats.add("daemon")
        # wrappers that only exist to daemonize (check any leading token before prog)
        if any(Path(t).name in {"nohup", "setsid"} for t in seg):
            cats.add("daemon")
        # nested shell invocation: sh/bash/zsh -c "<script>" (incl. -c --, -c -e, -lc) and eval [--] "<script>"
        if prog_l in _SHELL_PROGS:
            script = _extract_shell_c_script(args)
            if script:
                cats.update(classify_command(script, _depth=_depth + 1))
        elif prog_l == "eval" and args:
            eval_args = args[1:] if args[0] == "--" else args
            eval_script = " ".join(eval_args).strip()
            if eval_script:
                cats.update(classify_command(eval_script, _depth=_depth + 1))

        for _ in range(trailing_closes):
            if group_stack:
                _in_taint, produced_dl = group_stack.pop()
                if produced_dl:
                    pipeline_has_download = True
                    if group_stack:
                        group_stack[-1][1] = True
                else:
                    pipeline_has_download = any(frame[0] for frame in group_stack)
    return cats


#: Built-in refusal text per category (kept for backward compatibility; see command_rules).
_EXITS = DEFAULT_CATEGORY_MESSAGES


def command_categories(command: str, rules: CommandRules | None = None) -> set[str]:
    """Built-in lexical classification ∪ the host's extra category regexes (6.42.0)."""
    return classify_command(command) | extra_categories(command, rules)


def command_policy_reason(
    command: str,
    blocked: frozenset[str] | set[str] | None,
    rules: CommandRules | None = None,
) -> str | None:
    """Return a refusal message if ``command`` touches a blocked category, else None.

    ``rules`` (6.42.0) overrides the always-blocked set, adds category regexes and replaces refusal
    text; ``None`` = built-in rules (identical to 6.41.0).
    """
    always = rules.always_blocked if rules is not None else ALWAYS_BLOCKED
    effective = set(always) | set(blocked or ())
    hit = command_categories(command, rules) & effective
    if not hit:
        return None
    cat = next(c for c in CATEGORIES if c in hit)  # stable, most-severe-first order
    return f"Error: Command blocked by sandbox policy ({cat}): {category_message(cat, rules)}"


__all__ = ["ALWAYS_BLOCKED", "CATEGORIES", "classify_command", "command_categories", "command_policy_reason"]
