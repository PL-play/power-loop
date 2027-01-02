from __future__ import annotations

import difflib
import fnmatch
import json
import logging
import os
import queue
import re
import select
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from power_loop.core.agent_context import get_ctx, get_current_cancel_token
from power_loop.runtime.env import get_runtime_env, safe_path
from power_loop.runtime.exec_backend import DEFAULT_SHELL_BACKEND, ShellBackend
from power_loop.runtime.file_backend import (
    FileBackend,
    ResolvedFileTarget,
    is_local_file_backend,
    lexical_canonicalize_path,
    target_to_logical_path,
)
from power_loop.runtime.process_control import bind_shell_control, stop_shell_target
from power_loop.runtime.runtime_state import get_tool_runtime_context
from power_loop.runtime.skills import get_default_loader
from power_loop.runtime.store.types import MessageRow
from power_loop.runtime.tool_contracts import FunctionRuntimeTool, ToolDispatchPolicy, ToolRuntimeContract
from power_loop.tools.background_contract import BackgroundTool
from power_loop.tools.command_policy import command_policy_reason
from power_loop.tools.command_rules import CommandRules, dangerous_command_reason
from power_loop.tools.shell_contract import ShellTool
from power_loop.tools.skill_contract import SkillTool

logger = logging.getLogger(__name__)

RESULT_MAX_CHARS = 20000
TEXT_FILE_MAX_BYTES = 5 * 1024 * 1024
READ_DEFAULT_LIMIT = 2000
READ_MAX_LIMIT = 20000
SEARCH_MAX_RESULTS = 500
GLOB_MAX_RESULTS = 500
SENTINEL_PREFIX = "___POWER_LOOP_CMD_DONE_"

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_COMMON_SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    "vendor",
}

# Process-global optimistic read-before-write stamps. Bounded (LRU) so a long-lived
# process that reads many distinct files can't grow it without limit (C9).
_MAX_FILE_READ_STATE = 4096
FILE_READ_STATE: OrderedDict[str, tuple[int, int]] = OrderedDict()
_FILE_READ_STATE_LOCK = threading.Lock()


def _active_remote_file_backend() -> FileBackend | None:
    env = get_runtime_env()
    if is_local_file_backend(env.file_backend):
        return None
    return env.file_backend


def _file_stamp(fp: Path) -> tuple[int, int]:
    remote = _active_remote_file_backend()
    if remote is not None:
        env = get_runtime_env()
        target = remote.resolve_target(str(fp), env, "read")
        st = remote.stat(target)
        if st is None:
            raise FileNotFoundError(fp)
        return st.mtime_ns, st.size
    stat = fp.stat()
    return stat.st_mtime_ns, stat.st_size


def _display_path(path: Path) -> str:
    runtime_env = get_runtime_env()
    if _active_remote_file_backend() is not None:
        resolved = lexical_canonicalize_path(path)
        ws = lexical_canonicalize_path(runtime_env.workspace_dir) if runtime_env.workspace_dir is not None else None
        home = lexical_canonicalize_path(runtime_env.home_dir) if runtime_env.home_dir is not None else None
        if ws is not None and resolved.is_relative_to(ws):
            rel = resolved.relative_to(ws)
            return "." if str(rel) == "." else rel.as_posix()
        if home is not None and resolved.is_relative_to(home):
            return f"@home/{resolved.relative_to(home).as_posix()}"
        return str(resolved)
    resolved = path.resolve()
    # Compare against RESOLVED roots: ``resolved`` has symlinks/.. collapsed, so an
    # unresolved (symlinked) workspace_dir would otherwise fail is_relative_to and
    # render an absolute path for files that are in fact inside the workspace.
    ws = runtime_env.workspace_dir.resolve() if runtime_env.workspace_dir is not None else None
    home = runtime_env.home_dir.resolve() if runtime_env.home_dir is not None else None
    if ws is not None and resolved.is_relative_to(ws):
        return str(resolved.relative_to(ws))
    if home is not None and resolved.is_relative_to(home):
        return f"@home/{resolved.relative_to(home)}"
    return str(resolved)


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(parsed, maximum))


def _truncate_chars(text: str, limit: int | None = None) -> str:
    if limit is None:
        from power_loop.core.agent_context import get_current_loop
        config = getattr(get_current_loop(), 'config', None)
        limit = getattr(config, 'tool_result_max_chars', RESULT_MAX_CHARS) if config is not None else RESULT_MAX_CHARS
    if not limit or len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 80
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n... ({omitted} chars omitted) ...\n\n{text[-tail:]}"


# In-memory caps for persistent-bash output accumulation (default-tools-4). Both exceed
# _truncate_lines' 30+170 display window, so capping here never changes the rendered output.
_BASH_HEAD_KEEP = 256
_BASH_TAIL_KEEP = 2048
_BASH_QUEUE_MAXSIZE = 256
_BASH_READER_MAX_LINE_BYTES = 16 * 1024
_BASH_HEAD_MAX_BYTES = 512 * 1024
_BASH_TAIL_MAX_BYTES = 1536 * 1024
_BASH_CANCEL_POLL_S = 0.1


def _truncate_lines(lines: list[str], head: int = 30, tail: int = 170) -> str:
    limit = head + tail
    if len(lines) <= limit:
        return "\n".join(lines)
    omitted = len(lines) - limit
    return (
        "\n".join(lines[:head])
        + f"\n\n... ({omitted} lines omitted) ...\n\n"
        + "\n".join(lines[-tail:])
    )


def _clean_terminal_line(line: str) -> str:
    return _ANSI_RE.sub("", line).rstrip("\r")


def _looks_binary(data: bytes) -> bool:
    if b"\x00" in data:
        return True
    if not data:
        return False
    sample = data[:4096]
    # Fast path: mostly-ASCII text (incl. common whitespace) is clearly text.
    ascii_ish = sum(byte in b"\n\r\t\b\f" or 32 <= byte <= 126 for byte in sample)
    if ascii_ish / len(sample) >= 0.70:
        return False
    # Otherwise it may be NON-Latin UTF-8 text (CJK / emoji, whose bytes are mostly >126) —
    # NOT binary. Decode leniently (a multibyte char truncated at the 4KB sample boundary is
    # negligible) and flag as binary only if the text is littered with undecodable bytes
    # (U+FFFD) or C0/C1 control chars (excluding normal whitespace), which real text lacks.
    text = sample.decode("utf-8", errors="replace")
    bad = sum(
        1
        for ch in text
        if ch == "�" or ord(ch) == 0x7f or (ord(ch) < 32 and ch not in "\n\r\t\f\b")
    )
    return bad / len(text) > 0.15


def _atomic_write_text(fp: Path, content: str) -> None:
    """Write ``content`` to ``fp`` via sibling temp file + fsync + os.replace (or remote FileBackend)."""
    remote = _active_remote_file_backend()
    if remote is not None:
        env = get_runtime_env()
        target = remote.resolve_target(str(fp), env, "write")
        existing = remote.stat(target)
        mode = existing.mode if (existing is not None and existing.is_file) else None
        remote.write_bytes(target, content.encode("utf-8"), mode=mode, mkdirp=True)
        return
    fp.parent.mkdir(parents=True, exist_ok=True)
    existing_mode: int | None = None
    try:
        st = fp.stat()
        if stat.S_ISREG(st.st_mode):
            existing_mode = stat.S_IMODE(st.st_mode)
    except OSError:
        existing_mode = None
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(fp.parent),
            prefix=f".{fp.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(content)
            tmp.flush()
            try:
                os.fsync(tmp.fileno())
            except OSError:
                pass
        if existing_mode is not None:
            try:
                os.chmod(tmp_path, existing_mode)
            except OSError:
                pass
        os.replace(tmp_path, fp)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _read_text(fp: Path, *, max_bytes: int | None = TEXT_FILE_MAX_BYTES) -> str:
    remote = _active_remote_file_backend()
    if remote is not None:
        env = get_runtime_env()
        target = remote.resolve_target(str(fp), env, "read")
        st = remote.stat(target)
        if st is None:
            raise FileNotFoundError(fp)
        if st.is_dir:
            raise IsADirectoryError(fp)
        if not st.is_file:
            raise ValueError(f"Refusing to read non-regular file as text: {_display_path(fp)}")
        if max_bytes is not None and st.size > max_bytes:
            raise ValueError(
                f"File is too large to read as text ({st.size} bytes > {max_bytes} bytes): {_display_path(fp)}. "
                "Use read_file with offset/limit for previews or grep/glob for targeted search."
            )
        data = remote.read_bytes(target, max_bytes=(max_bytes + 1) if max_bytes is not None else None)
        if max_bytes is not None and len(data) > max_bytes:
            raise ValueError(
                f"File is too large to read as text (>{max_bytes} bytes): {_display_path(fp)}. "
                "Use read_file with offset/limit for previews or grep/glob for targeted search."
            )
        if _looks_binary(data):
            raise ValueError(f"Refusing to read binary-looking file as text: {_display_path(fp)}")
        return data.decode("utf-8", errors="replace")

    if not fp.exists():
        raise FileNotFoundError(fp)
    if fp.is_dir():
        raise IsADirectoryError(fp)
    local_st = fp.stat()
    if not stat.S_ISREG(local_st.st_mode):
        raise ValueError(f"Refusing to read non-regular file as text: {_display_path(fp)}")
    size = local_st.st_size
    if max_bytes is not None and size > max_bytes:
        raise ValueError(
            f"File is too large to read as text ({size} bytes > {max_bytes} bytes): {_display_path(fp)}. "
            "Use read_file with offset/limit for previews or grep/glob for targeted search."
        )
    if max_bytes is not None:
        with fp.open("rb") as fh:
            data = fh.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(
                f"File is too large to read as text (>{max_bytes} bytes): {_display_path(fp)}. "
                "Use read_file with offset/limit for previews or grep/glob for targeted search."
            )
    else:
        data = fp.read_bytes()
    if _looks_binary(data):
        raise ValueError(f"Refusing to read binary-looking file as text: {_display_path(fp)}")
    return data.decode("utf-8", errors="replace")


def _state_key(fp: Path) -> str:
    if _active_remote_file_backend() is not None:
        return str(lexical_canonicalize_path(fp))
    return str(fp.resolve())


def _remember_read(fp: Path) -> None:
    key = _state_key(fp)
    with _FILE_READ_STATE_LOCK:
        FILE_READ_STATE[key] = _file_stamp(fp)
        FILE_READ_STATE.move_to_end(key)
        while len(FILE_READ_STATE) > _MAX_FILE_READ_STATE:
            FILE_READ_STATE.popitem(last=False)  # evict least-recently-read


def _read_state_kind(fp: Path) -> str | None:
    """``"unread"``（从没读过）/ ``"stale"``（读过但文件后来变了）/ ``None``（干净）。"""
    key = _state_key(fp)
    stamp = FILE_READ_STATE.get(key)  # .get(): tolerate a concurrent LRU eviction
    if stamp is None:
        return "unread"
    remote = _active_remote_file_backend()
    if remote is not None:
        try:
            cur = _file_stamp(fp)
            if cur != stamp:
                return "stale"
        except FileNotFoundError:
            pass
        return None
    if fp.exists() and _file_stamp(fp) != stamp:
        return "stale"
    return None


def _detect_line_ending(content: str) -> str:
    """Pick the file's dominant line ending by COUNT (not first occurrence).

    Returns ``\\r\\n``, ``\\r`` (classic Mac), or ``\\n``. The old first-occurrence
    heuristic flattened a CRLF file to LF whenever a stray lone-LF appeared before
    the first CRLF, and never recognized CR-only files. A truly mixed file still
    normalizes to its dominant ending (the edit tools normalize→edit→restore a
    single ending; per-line fidelity for mixed files is out of scope)."""
    crlf = content.count("\r\n")
    lf = content.count("\n") - crlf      # lone LF (each \r\n contributes one \n)
    cr = content.count("\r") - crlf      # lone CR (each \r\n contributes one \r)
    if crlf >= lf and crlf >= cr and crlf > 0:
        return "\r\n"
    if cr > lf:
        return "\r"
    return "\n"


def _normalize_to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _restore_line_endings(text: str, ending: str) -> str:
    if ending == "\r\n":
        return text.replace("\n", "\r\n")
    if ending == "\r":
        return text.replace("\n", "\r")
    return text


def _split_bom(content: str) -> tuple[str, str]:
    if content.startswith("\ufeff"):
        return "\ufeff", content[1:]
    return "", content


def _normalized_for_diagnostic(text: str) -> str:
    result = _normalize_to_lf(text)
    result = re.sub(r"[\u2018\u2019\u201a\u201b]", "'", result)
    result = re.sub(r"[\u201c\u201d\u201e\u201f]", '"', result)
    result = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]", "-", result)
    result = re.sub(r"[\u00a0\u2002-\u200a\u202f\u205f\u3000]", " ", result)
    return result


def _line_numbers_for_offsets(content: str, needle: str, max_positions: int = 5) -> list[str]:
    positions: list[str] = []
    start = 0
    while len(positions) < max_positions:
        idx = content.find(needle, start)
        if idx == -1:
            break
        positions.append(str(content[:idx].count("\n") + 1))
        start = idx + max(1, len(needle))
    return positions


def _generate_diff(old_content: str, new_content: str, context: int = 3) -> str:
    diff = difflib.unified_diff(
        old_content.splitlines(),
        new_content.splitlines(),
        fromfile="before",
        tofile="after",
        lineterm="",
        n=context,
    )
    return "\n".join(diff)


def _is_hidden_path(path: Path, root: Path) -> bool:
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        rel_parts = path.parts
    return any(part.startswith(".") and part not in (".", "..") for part in rel_parts)


def _pattern_mentions_hidden(pattern: str) -> bool:
    return any(part.startswith(".") for part in Path(pattern).parts)


def _should_skip_dir(path: Path, root: Path, include_hidden: bool, pattern: str = "") -> bool:
    name = path.name
    if name in _COMMON_SKIP_DIRS:
        return True
    return not include_hidden and not _pattern_mentions_hidden(pattern) and _is_hidden_path(path, root)


def _safe_relative_for_subprocess(path: Path) -> str:
    # Resolve the workspace too (see safe_path): comparing a resolved candidate
    # against an unresolved/symlinked workspace_dir would wrongly fall through to
    # the absolute path for an in-workspace target.
    workspace_dir = get_runtime_env().require_workspace_dir().resolve()
    resolved = path.resolve()
    if resolved.is_relative_to(workspace_dir):
        rel = resolved.relative_to(workspace_dir)
        return "." if str(rel) == "." else rel.as_posix()
    return str(resolved)


_BASH_WRITE_HINTS = (
    " >",
    ">>",
    " tee ",
    " sed -i",
    " rm ",
    " mv ",
    " cp ",
    " touch ",
    " mkdir ",
)
_BASH_READ_HINTS = (
    " cat ",
    " less ",
    " head ",
    " tail ",
    " grep ",
    " rg ",
    " find ",
)


_BASH_PATH_STOP = " \t\n\r'\"`;:|&()<>"
_BASH_WORD_STOP = " \t\n\r`;:|&()<>"
_BASH_PATH_BOUNDARY = "/\\" + _BASH_PATH_STOP
_POWER_LOOP_HOME_COMPLEX_VAR_RE = re.compile(r"\$\{POWER_LOOP_HOME(?![A-Za-z0-9_}])[^}]+\}")
_POWER_LOOP_HOME_VAR_RE = re.compile(r"\$\{POWER_LOOP_HOME\}|\$POWER_LOOP_HOME(?![A-Za-z0-9_])")


def _norm_bash_path(path_text: str) -> str:
    import posixpath

    normalized = path_text.replace("\\", "/")
    collapsed = posixpath.normpath(normalized)
    return collapsed.lower() if os.name == "nt" else collapsed


def _path_referenced(haystack_lower: str, target_lower: str) -> bool:
    """True iff ``target_lower`` appears in ``haystack_lower`` as a PATH — itself or ``target/<sub>``
    — not merely as a substring of a longer path component (default-tools-3): home ``/var/lib/agent``
    must NOT match a sibling dir ``/var/lib/agent-extra``. A match requires the next char to be a
    path separator or a shell delimiter (or end-of-string)."""
    if not target_lower:
        return False
    idx = haystack_lower.find(target_lower)
    while idx != -1:
        after = haystack_lower[idx + len(target_lower): idx + len(target_lower) + 1]
        if after == "" or after in _BASH_PATH_BOUNDARY:
            return True
        idx = haystack_lower.find(target_lower, idx + 1)
    return False


def _is_agent_path_allowed_for_bash(command: str) -> bool:
    runtime_env = get_runtime_env()
    if runtime_env.home_dir is None:
        return True
    command = re.sub(r"\\\r?\n", "", command)
    if _POWER_LOOP_HOME_COMPLEX_VAR_RE.search(command):
        return False

    home_raw = str(runtime_env.home_dir)
    home_resolved = str(runtime_env.home_dir.resolve())
    expanded = _POWER_LOOP_HOME_VAR_RE.sub(lambda _: home_raw, command)
    haystack = expanded.lower() if os.name == "nt" else expanded

    home_roots = list(dict.fromkeys(_norm_bash_path(p) for p in (home_raw, home_resolved)))
    allow_roots = tuple(
        dict.fromkeys(
            _norm_bash_path(str(p))
            for root in runtime_env.home_rw_allowlist
            for p in (root, root.resolve())
        )
    )

    for home_root in home_roots:
        if not home_root:
            continue
        idx = haystack.find(home_root)
        while idx != -1:
            end_home = idx + len(home_root)
            after = haystack[end_home : end_home + 1]
            if after == "" or after in _BASH_PATH_BOUNDARY:
                end = end_home
                raw_chars: list[str] = []
                while end < len(haystack) and haystack[end] not in _BASH_WORD_STOP:
                    ch = haystack[end]
                    if ch in ("'", '"'):
                        # Adjacent/inline quotes within one shell word concatenate into a single
                        # path (e.g. "$POWER_LOOP_HOME/skills/"../secret or "$POWER_LOOP_HOME/skills"'/../secret'),
                        # so strip the quote boundary and keep scanning the full shell word.
                        end += 1
                        continue
                    if os.name != "nt" and ch == "\\" and end + 1 < len(haystack):
                        end += 1
                        raw_chars.append(haystack[end])
                        end += 1
                        continue
                    raw_chars.append(ch)
                    end += 1
                candidate = _norm_bash_path(haystack[idx:end_home] + "".join(raw_chars))
                if not any(
                    candidate == allow or candidate.startswith(allow + "/")
                    for allow in allow_roots
                ):
                    return False
            idx = haystack.find(home_root, idx + 1)
    return True


def _validate_bash_command_scope(command: str) -> str | None:
    runtime_env = get_runtime_env()
    if runtime_env.home_dir is None:
        return None
    if _is_agent_path_allowed_for_bash(command):
        return None
    lowered = f" {command.lower()} "

    if any(hint in lowered for hint in _BASH_WRITE_HINTS):
        return (
            "Error: Writing under POWER_LOOP_HOME is blocked outside allowlisted paths (.cache/logs/skills). "
            "Use workspace files or allowlisted agent paths only."
        )
    if any(hint in lowered for hint in _BASH_READ_HINTS):
        return (
            "Error: Reading agent-home internals is blocked outside allowlisted paths (.cache/logs/skills). "
            "Use load_skill(name) for skill content instead of direct file reads."
        )
    # DEFAULT-DENY: the command references POWER_LOOP_HOME, is NOT under an allowlisted path, and
    # matched none of the verb hints above — but the hint lists are not exhaustive (awk / base64 / od
    # / python -c / dd of= / truncate / ln -s all reach agent-home undetected). Refuse rather than
    # fall through to "allow", since the resolved target is provably an un-allowlisted home path.
    return (
        "Error: Accessing POWER_LOOP_HOME is blocked outside allowlisted paths (.cache/logs/skills). "
        "Use workspace files or allowlisted agent paths only."
    )


def _dangerous_command_reason(command: str, rules: CommandRules | None = None) -> str | None:
    """Absolute deny-list (6.42.0: data in ``command_rules``; ``rules=None`` = built-in, unchanged)."""
    return dangerous_command_reason(command, rules)


class BashSession:
    """Persistent bash process with stdout/stderr merged through a pty.

    How the shell process is launched is delegated to a ``ShellBackend`` so a
    host can route execution into a sandbox; the default backend runs an
    in-process ``/bin/bash`` in ``cwd`` (original behavior).
    """

    def __init__(self, cwd: Path, backend: ShellBackend | None = None):
        self._cwd = cwd
        self._backend: ShellBackend = backend or DEFAULT_SHELL_BACKEND
        self._proc: subprocess.Popen[str] | None = None
        self._q: queue.Queue[str] = queue.Queue(maxsize=_BASH_QUEUE_MAXSIZE)
        self._reader_stop = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._master_fd: int | None = None
        self._lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        import pty

        master_fd, slave_fd = pty.openpty()
        try:
            import termios

            attrs = termios.tcgetattr(master_fd)
            attrs[3] &= ~termios.ECHO
            termios.tcsetattr(master_fd, termios.TCSANOW, attrs)
        except Exception:
            pass

        try:
            env = self._backend.launch_env(self._cwd)
            argv = self._backend.launch_argv(self._cwd)
            cwd = self._backend.launch_cwd(self._cwd)
            self._control_target = bind_shell_control(self._backend, self._cwd,
                argv=argv, cwd=cwd, env=env, factory=get_runtime_env().process_control)

            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=slave_fd,
                stderr=slave_fd,
                text=True,
                bufsize=0,
                cwd=cwd,
                env=env,
            )
        except BaseException:
            os.close(master_fd)
            os.close(slave_fd)
            raise
        os.close(slave_fd)
        self._master_fd = master_fd
        self._q = queue.Queue(maxsize=_BASH_QUEUE_MAXSIZE)
        self._reader_stop = threading.Event()
        reader_thread = threading.Thread(
            target=self._reader,
            args=(master_fd, self._q, self._reader_stop),
            daemon=True,
        )
        self._reader_thread = reader_thread
        reader_thread.start()

    @staticmethod
    def _utf8_split_index(buf: bytes | bytearray, max_bytes: int, *, final: bool = False) -> int:
        """Largest byte offset ``<= max_bytes`` that does not split a multi-byte UTF-8 character."""
        total = len(buf)
        if final and total <= max_bytes:
            return total
        end = min(total, max_bytes)
        if end < total:
            # Step back over continuation bytes (10xxxxxx) at the boundary.
            while end > 0 and (buf[end] & 0xC0) == 0x80:
                end -= 1
        # Verify the last codepoint starting before ``end`` is complete within ``buf[:end]``.
        if end > 0:
            lead = end - 1
            steps = 0
            while lead > 0 and steps < 3 and (buf[lead] & 0xC0) == 0x80:
                lead -= 1
                steps += 1
            first = buf[lead]
            if first < 0x80:
                expected = 1
            elif 0xC0 <= first < 0xE0:
                expected = 2
            elif 0xE0 <= first < 0xF0:
                expected = 3
            elif 0xF0 <= first < 0xF8:
                expected = 4
            else:
                expected = 1
            if lead + expected > end:
                end = lead
        if end == 0:
            # Defensive fallback for malformed leading bytes when max_bytes is tiny.
            return min(total, max_bytes)
        return end

    @classmethod
    def _enqueue_line(cls, q: queue.Queue[str], line: str, stop_event: threading.Event) -> None:
        if not line:
            return
        if len(line) * 4 <= _BASH_READER_MAX_LINE_BYTES:
            chunks = [line]
        else:
            encoded = line.encode("utf-8", errors="replace")
            if len(encoded) <= _BASH_READER_MAX_LINE_BYTES:
                chunks = [line]
            else:
                chunks = []
                start = 0
                total = len(encoded)
                while start < total:
                    window = encoded[start : start + _BASH_READER_MAX_LINE_BYTES + 4]
                    step = cls._utf8_split_index(window, _BASH_READER_MAX_LINE_BYTES, final=True)
                    chunks.append(encoded[start : start + step].decode("utf-8"))
                    start += step
        for chunk in chunks:
            while not stop_event.is_set():
                try:
                    q.put(chunk, timeout=0.05)
                    break
                except queue.Full:
                    continue
            if stop_event.is_set():
                return

    def _reader(
        self,
        fd: int | None = None,
        q: queue.Queue[str] | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        buf = bytearray()
        fd = self._master_fd if fd is None else fd
        q = self._q if q is None else q
        stop_event = self._reader_stop if stop_event is None else stop_event
        if fd is None:
            return
        try:
            while not stop_event.is_set():
                try:
                    ready, _, _ = select.select([fd], [], [], 0.1)
                except (OSError, ValueError):
                    break
                if not ready:
                    continue
                try:
                    data = os.read(fd, 4096)
                except OSError:
                    break
                if not data:
                    break
                buf.extend(data)
                while not stop_event.is_set():
                    idx_n = buf.find(b"\n")
                    idx_r = buf.find(b"\r")
                    if idx_n == -1 and idx_r == -1:
                        break
                    cut = min(i for i in (idx_n, idx_r) if i != -1)
                    raw_line = bytes(buf[:cut])
                    del buf[: cut + 1]
                    if raw_line:
                        self._enqueue_line(q, raw_line.decode("utf-8", errors="replace"), stop_event)
                while len(buf) >= _BASH_READER_MAX_LINE_BYTES and not stop_event.is_set():
                    cut = self._utf8_split_index(buf, _BASH_READER_MAX_LINE_BYTES)
                    raw_chunk = bytes(buf[:cut])
                    del buf[:cut]
                    if raw_chunk:
                        self._enqueue_line(q, raw_chunk.decode("utf-8", errors="replace"), stop_event)
            if buf and not stop_event.is_set():
                self._enqueue_line(q, bytes(buf).decode("utf-8", errors="replace"), stop_event)
        except Exception:
            pass

    def _drain_until(
        self,
        sentinel: str,
        timeout: int,
        idle_timeout: float = 5.0,
        cancel_token: Any = None,
    ) -> tuple[list[str], str | None, bool]:
        # Bound in-memory accumulation (default-tools-4 / P1-21): keep head+tail within both
        # line and byte caps so multi-MB single-line or multi-million-line outputs stay bounded.
        from power_loop.runtime.bash_capture import current_bash_capture

        capture = current_bash_capture.get()
        head: list[str] = []
        head_bytes = 0
        tail: deque[tuple[str, int]] = deque()
        tail_bytes = 0
        dropped = 0
        exit_code: str | None = None
        cancelled = False
        deadline = time.monotonic() + timeout

        def _accumulate(line: str) -> None:
            nonlocal dropped, head_bytes, tail_bytes
            if capture is not None:
                capture.write_line(line)
            line_bytes = len(line.encode("utf-8", errors="replace"))
            if len(head) < _BASH_HEAD_KEEP and head_bytes + line_bytes <= _BASH_HEAD_MAX_BYTES:
                head.append(line)
                head_bytes += line_bytes
                return
            if len(tail) >= _BASH_TAIL_KEEP:
                _, evicted_bytes = tail.popleft()
                tail_bytes -= evicted_bytes
                dropped += 1
            tail.append((line, line_bytes))
            tail_bytes += line_bytes
            while tail_bytes > _BASH_TAIL_MAX_BYTES and len(tail) > 1:
                _, evicted_bytes = tail.popleft()
                tail_bytes -= evicted_bytes
                dropped += 1

        while True:
            if cancel_token is not None and cancel_token.is_cancelled():
                cancelled = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            wait = min(remaining, idle_timeout, _BASH_CANCEL_POLL_S)
            try:
                raw_line = self._q.get(timeout=wait)
            except queue.Empty:
                if self._proc is not None and self._proc.poll() is not None:
                    break
                continue

            line = _clean_terminal_line(raw_line)
            if sentinel in line:
                match = re.search(re.escape(sentinel) + r"\s+(-?\d+)", line)
                if match:
                    exit_code = match.group(1)
                break
            _accumulate(line)

        while not cancelled and not self._q.empty() and exit_code is None:
            if cancel_token is not None and cancel_token.is_cancelled():
                cancelled = True
                break
            try:
                line = _clean_terminal_line(self._q.get_nowait())
            except queue.Empty:
                break
            if sentinel in line:
                match = re.search(re.escape(sentinel) + r"\s+(-?\d+)", line)
                if match:
                    exit_code = match.group(1)
                break
            _accumulate(line)

        middle = [f"... ({dropped} line(s) omitted) ..."] if dropped else []
        return head + middle + [line for line, _ in tail], exit_code, cancelled

    def execute(self, command: str, timeout: int = 120) -> str:
        env = get_runtime_env()
        reason = _dangerous_command_reason(command, env.command_rules)
        if reason:
            return f"Error: Dangerous command blocked ({reason}). Run it manually if you really intend it."
        policy_err = command_policy_reason(command, env.blocked_command_categories, env.command_rules)
        if policy_err:
            return policy_err

        cancel_token = get_current_cancel_token()
        if cancel_token is not None and cancel_token.is_cancelled():
            return "exit_code=? (cancelled)\n(no output)"

        touch = getattr(self._backend, "touch", None)
        if touch is not None:
            try:
                touch(self._cwd)
            except Exception:  # noqa: BLE001 — a liveness hint, never a reason to fail the command
                logger.warning("shell backend touch failed", exc_info=True)

        with self._lock:
            if cancel_token is not None and cancel_token.is_cancelled():
                return "exit_code=? (cancelled)\n(no output)"
            if self._proc is None or self._proc.poll() is not None:
                self._start()

            assert self._proc is not None and self._proc.stdin is not None
            sentinel = f"{SENTINEL_PREFIX}{uuid.uuid4().hex}___"
            # Tag every process this command starts (children inherit the env, the shell itself
            # doesn't), so a timeout or cancellation can kill them where they run. Killing only
            # the local client is not enough under a sandbox backend.
            tag = uuid.uuid4().hex
            full_cmd = f"export {_FG_TAG_VAR}={tag}\n{command}\nprintf '\\n{sentinel} %s\\n' $?\n"
            try:
                self._proc.stdin.write(full_cmd)
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self._restart_locked()
                return "Error: Bash session crashed and was restarted. Please retry the command."

            lines, exit_code, cancelled = self._drain_until(sentinel, timeout=timeout, cancel_token=cancel_token)
            timed_out = exit_code is None and not cancelled
            if cancelled or timed_out:
                stopped = stop_shell_target(self._control_target, tag, variable=_FG_TAG_VAR, grace_s=0)
                if not stopped.confirmed:
                    lines.append("Process stop unconfirmed: " + str(stopped.error))
                self._restart_locked()

        header = f"exit_code={exit_code or '?'}"
        if cancelled:
            header += " (cancelled; bash session was restarted)"
        elif timed_out:
            header += f" (timed out after {timeout}s; bash session was restarted)"
        body = _truncate_lines(lines) if lines else "(no output)"
        return _truncate_chars(f"{header}\n{body}")

    def _stop_proc_locked(self) -> None:
        self._reader_stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        pass
        reader = self._reader_thread
        self._reader_thread = None
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1.0)
        if self._master_fd is not None:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = None

    def _restart_locked(self) -> None:
        self._stop_proc_locked()
        self._start()

    def restart(self) -> str:
        with self._lock:
            self._restart_locked()
        return "Bash session restarted."

    @property
    def backend(self) -> ShellBackend:
        return self._backend

    def close(self) -> None:
        with self._lock:
            self._stop_proc_locked()


# Process-global cache of persistent shells, keyed by backend.session_key. Bounded
# (LRU) and lock-guarded: sync tool handlers run under asyncio.to_thread, so without
# the lock concurrent calls for one key would each spawn a BashSession and orphan all
# but the last (C8); without the bound, many distinct workspaces would leak processes/
# threads/fds without limit (C9). Evicting a session closes its process+thread+fd.
_MAX_BASH_SESSIONS = 64
_BASH_SESSIONS: OrderedDict[Any, BashSession] = OrderedDict()
_BASH_SESSIONS_LOCK = threading.Lock()


def _bash_for_current_workspace() -> BashSession:
    env = get_runtime_env()
    workspace_dir = env.require_workspace_dir()
    backend = env.shell_backend or DEFAULT_SHELL_BACKEND
    # Key by the backend's session_key: same execution target (workspace +
    # backend, e.g. a specific sandbox container) reuses one persistent shell;
    # different targets get distinct sessions.
    key = backend.session_key(workspace_dir)
    # Double-checked, lock-guarded get-or-create: exactly one session per key is ever
    # constructed even under concurrent to_thread calls (C8). Creation holds the lock
    # (it spawns a subprocess) — rare enough that serializing it is fine.
    with _BASH_SESSIONS_LOCK:
        session = _BASH_SESSIONS.get(key)
        if session is not None:
            _BASH_SESSIONS.move_to_end(key)  # mark most-recently-used
            return session
        session = BashSession(workspace_dir, backend)
        _BASH_SESSIONS[key] = session
        while len(_BASH_SESSIONS) > _MAX_BASH_SESSIONS:
            _, evicted = _BASH_SESSIONS.popitem(last=False)  # drop least-recently-used
            try:
                evicted.close()
            except Exception:
                pass
        return session


def close_all_bash_sessions() -> None:
    """Close and drop every cached persistent bash session (each owns a subprocess +
    reader thread + pty fd). A host can call this on shutdown to reclaim resources;
    the next bash call lazily recreates whatever it needs."""
    with _BASH_SESSIONS_LOCK:
        for session in list(_BASH_SESSIONS.values()):
            try:
                session.close()
            except Exception:
                pass
        _BASH_SESSIONS.clear()


def run_bash(command: str | None = None, restart: bool = False, timeout: int = 120,
             description: str | None = None, context_policy: str = "retire") -> str:
    bash = _bash_for_current_workspace()
    if restart:
        return bash.restart()
    if not command or not command.strip():
        return "Error: command is required (or set restart=true)."
    timeout = _clamp_int(timeout, 120, 1, 600)
    scope_err = _validate_bash_command_scope(command)
    if scope_err:
        return scope_err
    from power_loop.runtime.tool_context import active_engine
    engine = active_engine.get()
    if engine is not None:
        if not isinstance(description, str) or not description.strip() or len(description) > 1000:
            return 'Error: bash description is required (1–1000 characters). Command was not executed.'
        if context_policy not in ('retire', 'keep'):
            return 'Error: context_policy must be retire or keep. Command was not executed.'
        import tempfile

        from power_loop.runtime.bash_capture import BashOutputCapture
        with tempfile.TemporaryDirectory(prefix='power-loop-bash-') as folder:
            capture = BashOutputCapture(Path(folder) / 'output.txt')
            with capture:
                result = bash.execute(command, timeout=timeout)
            if capture.error:
                return f'Error: complete bash capture failed ({capture.error}); command may have executed.\n{result}'
            if capture.lines:
                return result.split('\n', 1)[0] + '\n' + capture.read_text()
            return result
    return bash.execute(command, timeout=timeout)


def _list_directory(dp: Path, limit: int = 200) -> str:
    remote = _active_remote_file_backend()
    if remote is not None:
        env = get_runtime_env()
        target = remote.resolve_target(str(dp), env, "read")
        entries = sorted(remote.readdir(target), key=lambda e: (not e.is_dir, e.name.lower()))
        lines = [f"Directory: {_display_path(dp)}/"]
        for entry in entries[:limit]:
            prefix = "d " if entry.is_dir else "f "
            size = ""
            if entry.is_file:
                child_rel = f"{target.rel_path}/{entry.name}" if target.rel_path else entry.name
                child_t = ResolvedFileTarget(
                    root_kind=target.root_kind, root_path=target.root_path, rel_path=child_rel
                )
                try:
                    st = remote.stat(child_t)
                    size = f" ({st.size} bytes)" if st is not None else " (size unavailable)"
                except Exception:
                    size = " (size unavailable)"
            lines.append(f"  {prefix}{entry.name}{size}")
        if len(entries) > limit:
            lines.append(f"  ... and {len(entries) - limit} more entries")
        return "\n".join(lines)

    local_entries = sorted(dp.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    lines = [f"Directory: {_display_path(dp)}/"]
    for local_entry in local_entries[:limit]:
        prefix = "d " if local_entry.is_dir() else "f "
        size = ""
        if local_entry.is_file():
            try:
                size = f" ({local_entry.stat().st_size} bytes)"
            except OSError:
                size = " (size unavailable)"
        lines.append(f"  {prefix}{local_entry.name}{size}")
    if len(local_entries) > limit:
        lines.append(f"  ... and {len(local_entries) - limit} more entries")
    return "\n".join(lines)


def run_read(path: str, offset: int | None = None, limit: int | None = None) -> str:
    try:
        fp = safe_path(path, "r")
        remote = _active_remote_file_backend()
        if remote is not None:
            env = get_runtime_env()
            st = remote.stat(remote.resolve_target(str(fp), env, "read"))
            if st is None:
                raise FileNotFoundError(fp)
            if st.is_dir:
                return _list_directory(fp)
        elif fp.is_dir():
            return _list_directory(fp)

        # Always enforce the size cap (M-default-tools-1): passing a `limit` used to disable it
        # (max_bytes=None), so paging a multi-GB file read the WHOLE file into memory. offset/limit
        # page OUTPUT within a readable (<=cap) text file; files past the cap use grep/glob.
        text = _read_text(fp, max_bytes=TEXT_FILE_MAX_BYTES)
        all_lines = text.splitlines()
        total = len(all_lines)
        start = max(0, (offset or 1) - 1)
        page_limit = _clamp_int(limit, READ_DEFAULT_LIMIT, 1, READ_MAX_LIMIT) if limit is not None else READ_DEFAULT_LIMIT
        end = min(total, start + page_limit)
        selected = all_lines[start:end]
        numbered = [f"{start + i + 1:>6}|{line}" for i, line in enumerate(selected)]
        header = f"({_display_path(fp)}: showing lines {start + 1}-{end} of {total})"
        if end < total:
            header += f" Use offset={end + 1} to continue."
        _remember_read(fp)
        return _truncate_chars(header + ("\n" + "\n".join(numbered) if numbered else "\n(empty file)"))
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str, overwrite: bool = True) -> str:
    try:
        fp = safe_path(path)
        remote = _active_remote_file_backend()
        if remote is not None:
            env = get_runtime_env()
            target = remote.resolve_target(str(fp), env, "write")
            st = remote.stat(target)
            if st is not None and st.is_dir:
                return f"Error: Cannot write file because path is a directory: {_display_path(fp)}"
            existed = st is not None
            if existed and not overwrite:
                return f"Error: File already exists and overwrite=false: {_display_path(fp)}"
            old_size = st.size if (existed and st is not None) else 0
            _atomic_write_text(fp, content)
            _remember_read(fp)
            line_count = len(content.splitlines()) if content else 0
            byte_count = len(content.encode("utf-8"))
            display = _display_path(fp)
            if existed:
                return f"Wrote {byte_count} bytes ({line_count} lines) to {display} (overwritten, was {old_size} bytes)"
            return f"Wrote {byte_count} bytes ({line_count} lines) to {display} (new file)"

        if fp.exists() and fp.is_dir():
            return f"Error: Cannot write file because path is a directory: {_display_path(fp)}"
        existed = fp.exists()
        if existed and not overwrite:
            return f"Error: File already exists and overwrite=false: {_display_path(fp)}"

        fp.parent.mkdir(parents=True, exist_ok=True)
        old_size = fp.stat().st_size if existed else 0
        _atomic_write_text(fp, content)
        _remember_read(fp)
        line_count = len(content.splitlines()) if content else 0
        byte_count = len(content.encode("utf-8"))
        display = _display_path(fp)
        if existed:
            return f"Wrote {byte_count} bytes ({line_count} lines) to {display} (overwritten, was {old_size} bytes)"
        return f"Wrote {byte_count} bytes ({line_count} lines) to {display} (new file)"
    except Exception as e:
        return f"Error: {e}"


def _find_unique_edit_span(content: str, old_text: str, path: str, replace_all: bool) -> tuple[int, int, int] | str:
    if old_text == "":
        return "Error: old_text must not be empty."
    count = content.count(old_text)
    if count == 0:
        diagnostic_content = _normalized_for_diagnostic(content)
        diagnostic_old = _normalized_for_diagnostic(old_text)
        if diagnostic_old and diagnostic_content.count(diagnostic_old) > 0:
            return (
                f"Error: Text was only found after fuzzy normalization in {path}. "
                "Use read_file and provide the exact current text to avoid unintended edits."
            )
        return f"Error: Text not found in {path}. Use read_file and provide a larger exact snippet."
    if not replace_all and count > 1:
        lines = ", ".join(_line_numbers_for_offsets(content, old_text))
        return (
            f"Error: old_text matches {count} locations in {path} (first lines: {lines}). "
            "Provide more surrounding context to make it unique, or set replace_all=true."
        )
    start = content.find(old_text)
    return start, start + len(old_text), count


def run_edit(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    try:
        fp = safe_path(path)
        kind = _read_state_kind(fp)
        raw_content = _read_text(fp, max_bytes=TEXT_FILE_MAX_BYTES)
        stale_note = (
            "\n这个文件在你上次读过之后**被改动过**（不是你改的）。old_text 仍然命中，"
            "所以这次替换照做了；但你手里那份内容已经不是最新的——接着改之前先重读一遍。"
            if kind == "stale"
            else ""
        )
        bom, content = _split_bom(raw_content)
        original_ending = _detect_line_ending(content)
        normalized = _normalize_to_lf(content)
        norm_old = _normalize_to_lf(old_text)
        norm_new = _normalize_to_lf(new_text)

        if norm_old == norm_new:
            # 新旧完全相同 = 这次编辑本来就什么都不做。报错换来的是「模型重发一遍」，
            # 而它已经处在想要的状态了——如实说一声就够，不该白烧一轮（30 天 10 次）。
            return (f"No change: old_text 与 new_text 完全相同，{_display_path(fp)} 未改动"
                    "（它已经是你想要的样子了；如果你想改的是别处，换一个 old_text）。")

        span_or_error = _find_unique_edit_span(normalized, norm_old, path, replace_all)
        if isinstance(span_or_error, str):
            return span_or_error
        start, end, count = span_or_error

        if replace_all:
            updated = normalized.replace(norm_old, norm_new)
        else:
            updated = normalized[:start] + norm_new + normalized[end:]

        final = bom + _restore_line_endings(updated, original_ending)
        _atomic_write_text(fp, final)
        _remember_read(fp)
        label = "replace_all" if replace_all else "exact"
        diff_output = _generate_diff(normalized, updated)
        return (
            f"Edited {_display_path(fp)} ({label}, {count} replacement{'s' if count != 1 else ''})"
            + stale_note
            + _json_syntax_warning(fp, updated)
            + (f"\n{diff_output}" if diff_output else "")
        )
    except Exception as e:
        return f"Error: {e}"


def _json_syntax_warning(fp: Path, updated: str) -> str:
    """Post-edit syntax check for .json files.

    A patch/edit that leaves a dangling comma silently corrupts the file; the
    agent then burns rounds diagnosing a downstream "not valid JSON" error.
    The write is kept (the agent may be mid-way through multi-step edits) but
    the result carries a loud, positioned warning. Empty string when fine.
    """
    if fp.suffix.lower() != ".json":
        return ""
    import json as _json

    try:
        _json.loads(updated)
        return ""
    except ValueError as exc:
        return (
            f"\nWARNING: {_display_path(fp)} is NOT valid JSON after this change "
            f"({exc}). The file was written anyway — fix the syntax before using it."
        )


@dataclass
class PatchHunk:
    changes: list[tuple[str, str]]
    old_start: int | None = None
    anchor: str | None = None


_UNIFIED_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,\d+)?\s+\+(\d+)(?:,\d+)?\s+@@(?:\s*(.*))?$")


def _parse_patch(patch_text: str) -> list[PatchHunk]:
    hunks: list[PatchHunk] = []
    current: PatchHunk | None = None

    for raw_line in patch_text.splitlines():
        if raw_line.startswith(("--- ", "+++ ", "diff --git ", "index ", "new file mode ", "deleted file mode ")):
            continue
        if raw_line.startswith("@@"):
            if current is not None:
                hunks.append(current)
            match = _UNIFIED_HEADER_RE.match(raw_line)
            if match:
                current = PatchHunk(changes=[], old_start=int(match.group(1)))
            else:
                anchor = raw_line[2:].strip()
                current = PatchHunk(changes=[], anchor=anchor or None)
            continue
        if current is None:
            continue
        if raw_line.startswith(("+", "-", " ")):
            current.changes.append((raw_line[0], raw_line[1:]))
        elif raw_line == r"\ No newline at end of file":
            continue

    if current is not None:
        hunks.append(current)
    return [hunk for hunk in hunks if hunk.changes]


def _line_matches(file_line: str, patch_line: str) -> bool:
    return file_line == patch_line or file_line.rstrip() == patch_line.rstrip()


def _find_sequence(lines: list[str], sequence: list[str], start: int = 0) -> tuple[int | None, bool]:
    if not sequence:
        return start, False
    positions: list[int] = []
    max_start = len(lines) - len(sequence)
    for idx in range(max(0, start), max_start + 1):
        if all(_line_matches(lines[idx + j], expected) for j, expected in enumerate(sequence)):
            positions.append(idx)
            if len(positions) > 1:
                return positions[0], True
    if positions:
        return positions[0], False
    return None, False


def _apply_hunks(lines: list[str], hunks: list[PatchHunk], path: str) -> list[str] | str:
    cursor = 0
    for index, hunk in enumerate(hunks, 1):
        old_sequence = [text for op, text in hunk.changes if op in (" ", "-")]

        search_from = cursor
        if hunk.old_start is not None:
            search_from = max(0, hunk.old_start - 1)
        if hunk.anchor and not old_sequence:
            anchor_pos, ambiguous = _find_sequence(lines, [hunk.anchor], cursor)
            if anchor_pos is None:
                return f"Error: Could not locate anchor for hunk {index} in {path}: {hunk.anchor!r}"
            if ambiguous:
                return f"Error: Anchor for hunk {index} is ambiguous in {path}: {hunk.anchor!r}"
            search_from = anchor_pos + 1

        pos, ambiguous = _find_sequence(lines, old_sequence, search_from)
        if pos is None and hunk.old_start is not None:
            pos, ambiguous = _find_sequence(lines, old_sequence, cursor)
        if pos is None:
            preview = "\\n".join(old_sequence[:5])
            return f"Error: Could not locate original lines for hunk {index} in {path}. First expected lines:\n{preview}"
        if ambiguous:
            return f"Error: Hunk {index} matches multiple locations in {path}. Add more context lines."

        # Build the replacement from the FILE's actual matched lines for context
        # (' ') positions — not the patch's rendering. The match may be fuzzy
        # (rstrip-equal, see _line_matches), so reusing the patch text for context
        # lines would silently rewrite untouched lines (e.g. strip trailing
        # whitespace). Only '+' lines come from the patch; '-' lines are dropped.
        matched = lines[pos : pos + len(old_sequence)]
        replacement: list[str] = []
        fi = 0
        for op, text in hunk.changes:
            if op == " ":
                replacement.append(matched[fi])
                fi += 1
            elif op == "-":
                fi += 1
            elif op == "+":
                replacement.append(text)
        lines[pos : pos + len(old_sequence)] = replacement
        cursor = pos + len(replacement)
    return lines


def run_apply_patch(path: str, patch: str) -> str:
    try:
        fp = safe_path(path)
        raw_content = _read_text(fp, max_bytes=TEXT_FILE_MAX_BYTES)
        bom, content = _split_bom(raw_content)
        original_ending = _detect_line_ending(content)
        normalized = _normalize_to_lf(content)
        lines = normalized.split("\n")

        hunks = _parse_patch(patch)
        if not hunks:
            return (
                "Error: No valid hunks found. Use unified diff hunks like "
                "'@@ -1,2 +1,2 @@' with space/context, -delete, and +add lines."
            )

        result = _apply_hunks(list(lines), hunks, path)
        if isinstance(result, str):
            return result
        updated = "\n".join(result)
        if updated == normalized:
            return f"No changes applied to {_display_path(fp)}."

        final = bom + _restore_line_endings(updated, original_ending)
        _atomic_write_text(fp, final)
        _remember_read(fp)
        diff_output = _generate_diff(normalized, updated)
        return (
            f"Patched {_display_path(fp)} ({len(hunks)} hunk{'s' if len(hunks) != 1 else ''})"
            f"{_json_syntax_warning(fp, updated)}\n{diff_output}"
        )
    except Exception as e:
        return f"Error: {e}"


def _iter_files_for_glob(
    base: Path,
    pattern: str,
    include_hidden: bool,
    *,
    scope_root: Path | None = None,
) -> list[Path]:
    matches: list[Path] = []
    effective_root = (scope_root if scope_root is not None else _grep_scope_root(base) or base).resolve()
    patterns = [pattern]
    if pattern.startswith("**/"):
        patterns.append(pattern[3:])

    def _within_scope(candidate: Path) -> bool:
        try:
            return candidate.resolve().is_relative_to(effective_root)
        except OSError:
            return False

    if "**" in pattern:
        for root, dirs, files in os.walk(base):
            root_path = Path(root)
            dirs[:] = [
                d
                for d in dirs
                if not _should_skip_dir(root_path / d, base, include_hidden, pattern)
                and _within_scope(root_path / d)
            ]
            names = files + dirs
            for name in names:
                candidate = root_path / name
                if not _within_scope(candidate):
                    continue
                if not include_hidden and not _pattern_mentions_hidden(pattern) and _is_hidden_path(candidate, base):
                    continue
                rel = candidate.relative_to(base).as_posix()
                if any(fnmatch.fnmatch(rel, candidate_pattern) for candidate_pattern in patterns):
                    matches.append(candidate)
    else:
        for candidate in base.glob(pattern):
            # Mirror the ** branch's whole-directory pruning and scope containment (F-PY-P0-14):
            # reject any candidate whose resolved path escapes scope_root (e.g. directory symlinks)
            # or whose relative path traverses skipped directories.
            if not _within_scope(candidate):
                continue
            try:
                rel_parts = candidate.relative_to(base).parts
            except ValueError:
                continue
            if any(part in _COMMON_SKIP_DIRS for part in rel_parts):
                continue
            if not include_hidden and not _pattern_mentions_hidden(pattern) and _is_hidden_path(candidate, base):
                continue
            matches.append(candidate)
    return matches


_REMOTE_MAX_GLOB_ENTRIES = 10_000
_REMOTE_MAX_GREP_FILES = 2_000


def _remote_walk_files(
    remote: FileBackend,
    base_target: ResolvedFileTarget,
    include_hidden: bool,
    pattern: str = "",
    *,
    max_entries: int = _REMOTE_MAX_GLOB_ENTRIES,
) -> list[tuple[ResolvedFileTarget, str, int]]:
    """Bounded breadth-first walk of a remote FileBackend directory (skipping _COMMON_SKIP_DIRS & hidden)."""
    results: list[tuple[ResolvedFileTarget, str, int]] = []
    queue_dirs: deque[tuple[ResolvedFileTarget, str]] = deque([(base_target, "")])
    allow_hidden = include_hidden or _pattern_mentions_hidden(pattern)
    visited = 0
    while queue_dirs and visited < max_entries:
        cur_target, rel_prefix = queue_dirs.popleft()
        try:
            entries = remote.readdir(cur_target)
        except Exception:
            continue
        for entry in entries:
            if visited >= max_entries:
                break
            if entry.is_symlink:
                continue
            if not allow_hidden and entry.name.startswith("."):
                continue
            visited += 1
            child_rel_from_base = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            child_rel_from_root = f"{cur_target.rel_path}/{entry.name}" if cur_target.rel_path else entry.name
            child_target = ResolvedFileTarget(
                root_kind=cur_target.root_kind,
                root_path=cur_target.root_path,
                rel_path=child_rel_from_root,
            )
            if entry.is_dir:
                if entry.name in _COMMON_SKIP_DIRS:
                    continue
                queue_dirs.append((child_target, child_rel_from_base))
            elif entry.is_file:
                st = remote.lstat(child_target)
                mtime_ns = st.mtime_ns if st is not None else 0
                results.append((child_target, child_rel_from_base, mtime_ns))
    return results


def run_glob(pattern: str, path: str = ".", max_results: int = 100, include_hidden: bool = False) -> str:
    try:
        raw_pattern = pattern.strip()
        if not raw_pattern:
            return "Error: pattern is required"
        posix_parts = PurePosixPath(raw_pattern.replace("\\", "/")).parts
        if (
            os.path.isabs(raw_pattern)
            or raw_pattern.startswith(("/", "\\", "~"))
            or any(part == ".." for part in posix_parts)
        ):
            return "Error: Invalid glob pattern: absolute paths and '..' traversal are not allowed"
        max_results = _clamp_int(max_results, 100, 1, GLOB_MAX_RESULTS)
        search_pattern = raw_pattern if raw_pattern.startswith("**/") or "/" in raw_pattern else f"**/{raw_pattern}"

        remote = _active_remote_file_backend()
        if remote is not None:
            env = get_runtime_env()
            base_target = remote.resolve_target(path, env, "read")
            base_path = target_to_logical_path(base_target)
            st = remote.stat(base_target)
            if st is None or not st.is_dir:
                return f"Error: {path} is not a directory"
            pushdown = getattr(remote, "glob", None)
            if callable(pushdown):
                rel_matches = list(pushdown(base_target, pattern=search_pattern, limit=max_results + 1))
                if not rel_matches:
                    return f"No files matching '{search_pattern}' in {_display_path(base_path)}"
                limited = rel_matches[:max_results]
                lines = [f"[searched in: {_display_path(base_path)}]"] + [
                    _display_path(base_path / m) for m in limited
                ]
                if len(rel_matches) > max_results:
                    lines.append(f"... and {len(rel_matches) - max_results} more")
                return "\n".join(lines)
            patterns = [search_pattern]
            if search_pattern.startswith("**/"):
                patterns.append(search_pattern[3:])
            walked = _remote_walk_files(remote, base_target, include_hidden, search_pattern)
            matched: list[tuple[Path, int]] = []
            for child_target, rel_from_base, mtime_ns in walked:
                if any(fnmatch.fnmatch(rel_from_base, p) for p in patterns):
                    matched.append((target_to_logical_path(child_target), mtime_ns))
            matched.sort(key=lambda item: item[1], reverse=True)
            if not matched:
                return f"No files matching '{search_pattern}' in {_display_path(base_path)}"
            limited_paths = [p for p, _ in matched[:max_results]]
            lines = [f"[searched in: {_display_path(base_path)}]"] + [_display_path(p) for p in limited_paths]
            if len(matched) > max_results:
                lines.append(f"... and {len(matched) - max_results} more")
            return "\n".join(lines)

        base = safe_path(path, "r")
        if not base.is_dir():
            return f"Error: {path} is not a directory"
        lexical_base = _lexical_grep_target(path)
        scope_root = _grep_scope_root(lexical_base)
        if scope_root is None or not base.is_relative_to(scope_root):
            return f"No files matching '{raw_pattern}' in {path}"
        matches = _iter_files_for_glob(base, search_pattern, include_hidden, scope_root=scope_root)
        matches = sorted(
            set(matches),
            key=lambda p: p.stat().st_mtime_ns if p.exists() else 0,
            reverse=True,
        )
        if not matches:
            return f"No files matching '{search_pattern}' in {_display_path(base)}"
        limited = matches[:max_results]
        lines = [f"[searched in: {_display_path(base)}]"] + [_display_path(match) for match in limited]
        if len(matches) > max_results:
            lines.append(f"... and {len(matches) - max_results} more")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def _normalize_root_prefix(path: Path) -> Path:
    """Normalize a configured root prefix without resolving symlinks inside that root."""
    runtime_env = get_runtime_env()
    lexical = Path(os.path.normpath(str(path)))
    pairs: list[tuple[Path, Path]] = []
    for root in runtime_env.read_only_roots:
        pairs.append((Path(os.path.normpath(str(root))), root.resolve()))
    if runtime_env.workspace_dir is not None:
        pairs.append((Path(os.path.normpath(str(runtime_env.workspace_dir))), runtime_env.workspace_dir.resolve()))
    if runtime_env.home_dir is not None:
        for root in runtime_env.home_rw_allowlist:
            pairs.append((Path(os.path.normpath(str(root))), root.resolve()))
        pairs.append((Path(os.path.normpath(str(runtime_env.home_dir))), runtime_env.home_dir.resolve()))
    for raw_root, resolved_root in sorted(pairs, key=lambda item: len(item[0].parts), reverse=True):
        if lexical.is_relative_to(raw_root):
            return Path(os.path.normpath(str(resolved_root / lexical.relative_to(raw_root))))
    return lexical


def _lexical_grep_target(raw_path: str) -> Path:
    """Resolve user-supplied grep ``path`` against root prefixes WITHOUT following target symlinks."""
    runtime_env = get_runtime_env()
    workspace_dir = runtime_env.require_workspace_dir().resolve()
    raw_input = (raw_path or "").strip()
    if raw_input.startswith("@workspace/"):
        joined = workspace_dir / raw_input[len("@workspace/") :]
    elif raw_input.startswith("@home/"):
        joined = runtime_env.require_home_dir().resolve() / raw_input[len("@home/") :]
    else:
        p = Path(raw_input).expanduser()
        joined = _normalize_root_prefix(p) if p.is_absolute() else (workspace_dir / p)
    return Path(os.path.normpath(str(joined)))


def _grep_scope_root(base: Path) -> Path | None:
    """Return the single authorized root that ``_grep_with_python`` must stay within.

    Searching inside ``workspace_dir`` stays strictly within ``workspace_dir`` (symlinks
    pointing into another authorized root such as ``read_only_roots`` or ``home_rw_allowlist``
    are NOT followed). Explicitly targeting an authorized ``read_only_root`` or
    ``home_rw_allowlist`` entry scopes the search to that specific root.
    """
    runtime_env = get_runtime_env()
    lexical = _normalize_root_prefix(base)
    if runtime_env.workspace_dir is None:
        anchor = base.parent.resolve() if base.is_symlink() else base.resolve()
        return anchor.parent if (not base.is_symlink() and base.is_file()) else anchor

    candidates: list[Path] = []
    for root in runtime_env.read_only_roots:
        candidates.append(root.resolve())
    candidates.append(runtime_env.workspace_dir.resolve())
    if runtime_env.home_dir is not None:
        for root in runtime_env.home_rw_allowlist:
            candidates.append(root.resolve())

    matching = [root for root in dict.fromkeys(candidates) if lexical.is_relative_to(root)]
    if not matching:
        return None
    return max(matching, key=lambda root: len(root.parts))


def _grep_with_python(
    pattern: str,
    base: Path,
    include: str | None,
    max_results: int,
    literal: bool,
    case_sensitive: bool,
    include_hidden: bool,
    *,
    scope_root: Path | None = None,
) -> str:
    flags = 0 if case_sensitive else re.IGNORECASE
    compiled = re.compile(re.escape(pattern) if literal else pattern, flags)
    effective_root = scope_root if scope_root is not None else _grep_scope_root(base)
    if effective_root is None:
        return ""
    roots = [base] if base.is_file() else []
    if base.is_dir():
        for root, dirs, files in os.walk(base):
            root_path = Path(root)
            dirs[:] = [d for d in dirs if not _should_skip_dir(root_path / d, base, include_hidden)]
            for filename in files:
                fp = root_path / filename
                if include and not fnmatch.fnmatch(fp.relative_to(base).as_posix(), include):
                    continue
                if not include_hidden and _is_hidden_path(fp, base):
                    continue
                roots.append(fp)

    results: list[str] = []
    for fp in roots:
        try:
            resolved = fp.resolve()
            if not resolved.is_relative_to(effective_root):
                continue
            st = resolved.stat()
            if not stat.S_ISREG(st.st_mode) or st.st_size > TEXT_FILE_MAX_BYTES:
                continue
            with resolved.open("rb") as fh:
                data = fh.read(TEXT_FILE_MAX_BYTES + 1)
            if len(data) > TEXT_FILE_MAX_BYTES or _looks_binary(data):
                continue
            text = data.decode("utf-8", errors="replace")
        except (OSError, UnicodeDecodeError):
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            if compiled.search(line):
                if len(results) >= max_results:
                    # One more match than we'll show → results were truncated. Emit
                    # the same notice the rg path appends so output doesn't silently
                    # differ by whether ripgrep happens to be installed.
                    results.append(f"... results truncated at {max_results}")
                    return "\n".join(results)
                results.append(f"{_display_path(fp)}:{line_no}:{line.rstrip()}")
    return "\n".join(results)


def run_grep(
    pattern: str,
    path: str = ".",
    include: str | None = None,
    max_results: int = 50,
    literal: bool = False,
    case_sensitive: bool = True,
    include_hidden: bool = False,
) -> str:
    try:
        if not pattern:
            return "Error: pattern is required"
        max_results = _clamp_int(max_results, 50, 1, SEARCH_MAX_RESULTS)
        remote = _active_remote_file_backend()
        if remote is not None:
            env = get_runtime_env()
            base_target = remote.resolve_target(path, env, "read")
            base_path = target_to_logical_path(base_target)
            st = remote.stat(base_target)
            if st is None:
                return f"Error: path does not exist: {path}"
            pushdown = getattr(remote, "grep", None)
            if callable(pushdown):
                import inspect as _inspect

                grep_kw: dict[str, Any] = {
                    "pattern": re.escape(pattern) if literal else pattern,
                    "glob": include,
                    "case_insensitive": not case_sensitive,
                    "max_matches": max_results + 1,
                }
                if "include_hidden" in _inspect.signature(pushdown).parameters:
                    grep_kw["include_hidden"] = include_hidden
                raw_hits = list(pushdown(base_target, **grep_kw))
                hits = []
                for h in raw_hits:
                    rel = str(h["path"] if isinstance(h, dict) else getattr(h, "path", ""))
                    if not include_hidden and any(
                        seg.startswith(".") and seg not in (".", "..") for seg in rel.split("/")
                    ):
                        continue
                    hits.append(h)
                if not hits:
                    return f"No matches for '{pattern}' in {_display_path(base_path)}"
                out_lines: list[str] = []
                for h in hits[:max_results]:
                    rel = h["path"] if isinstance(h, dict) else getattr(h, "path", "")
                    line_no = h["line"] if isinstance(h, dict) else getattr(h, "line", 0)
                    text = h["text"] if isinstance(h, dict) else getattr(h, "text", "")
                    disp = _display_path(base_path / rel) if rel else _display_path(base_path)
                    out_lines.append(f"{disp}:{line_no}:{str(text).rstrip()}")
                if len(hits) > max_results:
                    out_lines.append(f"... results truncated at {max_results}")
                return _truncate_chars("\n".join(out_lines))

            flags = 0 if case_sensitive else re.IGNORECASE
            compiled = re.compile(re.escape(pattern) if literal else pattern, flags)
            targets: list[tuple[ResolvedFileTarget, str]] = []
            if st.is_file:
                targets.append((base_target, base_path.name))
            elif st.is_dir:
                for ct, rel_from_base, _ in _remote_walk_files(
                    remote, base_target, include_hidden, max_entries=_REMOTE_MAX_GREP_FILES
                ):
                    if include and not fnmatch.fnmatch(rel_from_base, include):
                        continue
                    targets.append((ct, rel_from_base))
            results: list[str] = []
            for ct, _rel in targets:
                try:
                    cst = remote.lstat(ct)
                    if cst is None or not cst.is_file or cst.size > TEXT_FILE_MAX_BYTES:
                        continue
                    data = remote.read_bytes(ct, max_bytes=TEXT_FILE_MAX_BYTES + 1)
                    if len(data) > TEXT_FILE_MAX_BYTES or _looks_binary(data):
                        continue
                    text = data.decode("utf-8", errors="replace")
                except Exception:
                    continue
                disp = _display_path(target_to_logical_path(ct))
                for line_no, line in enumerate(text.splitlines(), 1):
                    if compiled.search(line):
                        if len(results) >= max_results:
                            results.append(f"... results truncated at {max_results}")
                            return _truncate_chars("\n".join(results))
                        results.append(f"{disp}:{line_no}:{line.rstrip()}")
            if not results:
                return f"No matches for '{pattern}' in {_display_path(base_path)}"
            return _truncate_chars("\n".join(results))

        base = safe_path(path, "r")
        if not base.exists():
            return f"Error: path does not exist: {path}"
        lexical_base = _lexical_grep_target(path)
        scope_root = _grep_scope_root(lexical_base)
        if scope_root is None or not base.is_relative_to(scope_root):
            return f"No matches for '{pattern}' in {path}"

        rg_cmd = [
            "rg",
            "--no-heading",
            "--line-number",
            "--with-filename",
            "--color=never",
            "--max-filesize",
            "5M",
        ]
        if include_hidden:
            rg_cmd.append("--hidden")
        if literal:
            rg_cmd.append("--fixed-strings")
        if not case_sensitive:
            rg_cmd.append("--ignore-case")
        if include:
            rg_cmd.extend(["--glob", include])
        # Exclude the same directories the Python fallback prunes
        # (_COMMON_SKIP_DIRS), at ANY depth, and AFTER the include glob so the
        # exclusion wins (rg uses last-glob-wins precedence). The old root-
        # anchored "!node_modules/**" globs missed nested copies and could be
        # overridden by a later include, so results diverged depending on
        # whether rg or the Python fallback ran. "**/" matches zero or more
        # leading dirs, so this covers both top-level and nested matches.
        for skip in sorted(_COMMON_SKIP_DIRS):
            rg_cmd.extend(["--glob", f"!**/{skip}/**"])
        if not include_hidden:
            rg_cmd.extend(["--glob", "!.*", "--glob", "!**/.*"])
        rg_cmd.extend(["--", pattern, _safe_relative_for_subprocess(base)])

        try:
            workspace_dir = get_runtime_env().require_workspace_dir()
            proc = subprocess.Popen(
                rg_cmd,
                cwd=str(workspace_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            lines: list[str] = []
            err_buf = bytearray()
            truncated = False
            timed_out = False
            deadline = time.monotonic() + 30.0
            try:
                assert proc.stdout is not None and proc.stderr is not None
                out_fd = proc.stdout.fileno()
                err_fd = proc.stderr.fileno()
                open_fds = [out_fd, err_fd]
                buf = b""
                while open_fds:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        timed_out = True
                        break
                    ready, _, _ = select.select(open_fds, [], [], min(rem, 0.25))
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    # Drain stderr concurrently so >64 KiB of rg warnings can never deadlock the pipe.
                    if err_fd in ready:
                        err_chunk = os.read(err_fd, 65536)
                        if not err_chunk:
                            open_fds.remove(err_fd)
                        elif len(err_buf) < 8192:
                            err_buf.extend(err_chunk[: 8192 - len(err_buf)])
                    if out_fd in ready:
                        chunk = os.read(out_fd, 65536)
                        if not chunk:
                            open_fds.remove(out_fd)
                        else:
                            buf += chunk
                            while b"\n" in buf:
                                raw_line, buf = buf.split(b"\n", 1)
                                line = raw_line.rstrip(b"\r").decode("utf-8", errors="replace")
                                if not line:
                                    continue
                                if len(lines) >= max_results:
                                    truncated = True
                                    break
                                lines.append(line)
                            if truncated:
                                break
                if not truncated and not timed_out and buf.strip():
                    for tail_raw in buf.splitlines():
                        tail_line = tail_raw.decode("utf-8", errors="replace")
                        if not tail_line:
                            continue
                        if len(lines) >= max_results:
                            truncated = True
                            break
                        lines.append(tail_line)
            finally:
                if truncated or timed_out or proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
                stderr_text = bytes(err_buf).decode("utf-8", errors="replace")
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
            if timed_out:
                return "Error: grep timed out after 30s"
            if not truncated and proc.returncode is not None and proc.returncode > 1:
                return f"Error: {stderr_text.strip() or 'rg failed'}"
            if not lines:
                return f"No matches for '{pattern}' in {_display_path(base)}"
            if truncated:
                lines.append(f"... results truncated at {max_results}")
            return "\n".join(lines)
        except FileNotFoundError:
            output = _grep_with_python(
                pattern,
                base,
                include,
                max_results,
                literal,
                case_sensitive,
                include_hidden,
                scope_root=scope_root,
            )
            return output if output else f"No matches for '{pattern}' in {_display_path(base)}"
    except re.error as e:
        return f"Error: Invalid regex: {e}"
    except Exception as e:
        return f"Error: {e}"


def _session_allowed_skills(runtime_ctx: Any) -> set[str] | None:
    from collections.abc import Mapping

    loop = getattr(runtime_ctx, "loop", None)
    if loop is None:
        return None
    wctx = getattr(loop, "_runtime_worker_context", None)
    desc = getattr(wctx, "descriptor", None) if wctx is not None else None
    cfg = getattr(desc, "config", None) if desc is not None else None
    raw_skills = None
    if isinstance(cfg, Mapping):
        raw_skills = cfg.get("skills")
        if raw_skills is None and isinstance(cfg.get("child_spec"), Mapping):
            raw_skills = cfg["child_spec"].get("skills")
    if isinstance(raw_skills, (list, tuple)):
        return {s.strip() for s in raw_skills if isinstance(s, str) and s.strip()}
    return None


def run_load_skill(name: str) -> str:
    clean_name = (name or "").strip()
    runtime_ctx = get_tool_runtime_context()
    allowed_skills = _session_allowed_skills(runtime_ctx)
    if allowed_skills is not None and clean_name not in allowed_skills:
        return f"Error: Skill '{clean_name}' is not allowed in this session."
    skills_dir = getattr(runtime_ctx.config, "skills_dir", None) if runtime_ctx.config is not None else None
    if skills_dir:
        from power_loop.runtime.skills import SkillLoader

        return SkillLoader(skills_dir).get_content(clean_name)
    return get_default_loader().get_content(clean_name)


#: same for one foreground ``bash`` command (6.44.0): a timeout kills what it started
_FG_TAG_VAR = "PL_FG_TAG"


def _current_store_and_session() -> tuple[Any | None, str | None]:
    runtime_ctx = get_tool_runtime_context()
    return runtime_ctx.store, runtime_ctx.session_id


# 6.16.0：校验与渲染收敛到 runtime/todos.py 一处——这两个函数原来在 core/state.py 里
# 还有一份**逐字重复**的实现，改一处漏一处就是清单在工具层和上下文层各说各话。
from power_loop.runtime.todos import render_todos as _render_todos  # noqa: E402
from power_loop.runtime.todos import todo_counts as _todo_counts  # noqa: E402
from power_loop.runtime.todos import validate_todos as _validate_todos  # noqa: E402


async def run_background(
    action: str, command: str | None = None, task_id: str | None = None,
    tool: str | None = None, args: dict[str, Any] | None = None,
    task_ids: list[str] | None = None, timeout_s: float | None = None,
) -> str:
    from power_loop.core.agent_context import get_current_loop
    from power_loop.runtime.background_execution import action as run_action
    return await run_action(get_current_loop(), action, command=command, task_id=task_id,
                            tool=tool, args=args, task_ids=task_ids, timeout_s=timeout_s)


async def run_todo(items: list[dict[str, Any]]) -> str:
    validated = _validate_todos(items)
    store, sid = _current_store_and_session()
    if store is not None and sid is not None:
        rendered = _render_todos(validated)
        await store.set_runtime_state(
            sid,
            "todo",
            {"items": validated, "rendered": rendered, "counts": _todo_counts(validated)},
        )
        # Keep the in-process context warm for UI/event compatibility.
        get_ctx().todo.update(validated)
        return rendered
    return get_ctx().todo.update(validated)


def _notes_policy() -> Any:
    """Resolve the active NotesPolicy: loop config override or the default."""
    from power_loop.runtime.notes import DEFAULT_NOTES_POLICY

    runtime_ctx = get_tool_runtime_context()
    policy = getattr(runtime_ctx.config, "notes_policy", None) if runtime_ctx.config else None
    return policy or DEFAULT_NOTES_POLICY


def _notes_store_and_session() -> tuple[Any, str]:
    store, sid = _current_store_and_session()
    if store is None or sid is None:
        raise RuntimeError("note tool needs an active session (StatefulAgentLoop)")
    return store, sid


async def run_note(
    action: str,
    note_id: int | None = None,
    content: str | None = None,
    pinned: bool | None = None,
    key: str | None = None,
    ttl_minutes: int | None = None,
) -> str:
    """Execute one action of the model-facing persistent-note tool."""
    from power_loop.runtime.notes import add_note_checked, render_notes, update_note_checked

    operation = str(action or "").strip().lower()
    store, sid = _notes_store_and_session()
    policy = _notes_policy()

    def _tag_str(row_key: str | None, ttl_m: int | None) -> str:
        parts: list[str] = []
        if row_key:
            parts.append(f"[key={row_key}]")
        if ttl_m is not None and ttl_m > 0:
            parts.append(f"[ttl={ttl_m}m]")
        return (" " + " ".join(parts)) if parts else ""

    if operation == "add":
        if content is None:
            raise ValueError("note action=add requires content")
        row = await add_note_checked(
            store, sid, content, pinned=bool(pinned), key=key, ttl_minutes=ttl_minutes, policy=policy
        )
        count = await store.count_notes(sid)
        return f"noted as #{row.note_id}{_tag_str(row.key, ttl_minutes)} ({count}/{policy.max_notes} notes used)"
    if operation == "update":
        if note_id is None and isinstance(key, str) and key.strip():
            norm_k = key.strip()
            existing = next((n for n in await store.list_notes(sid) if n.key == norm_k), None)
            if existing is not None:
                await update_note_checked(
                    store,
                    sid,
                    existing.note_id,
                    content=content,
                    pinned=pinned,
                    ttl_minutes=ttl_minutes,
                    policy=policy,
                )
                return f"note #{existing.note_id}{_tag_str(existing.key, ttl_minutes)} updated"
            if content is None or not str(content).strip():
                raise ValueError(f"note with key '{norm_k}' does not exist; pass content to create it")
            row = await add_note_checked(
                store, sid, content, pinned=bool(pinned), key=norm_k, ttl_minutes=ttl_minutes, policy=policy
            )
            count = await store.count_notes(sid)
            return f"noted as #{row.note_id}{_tag_str(row.key, ttl_minutes)} ({count}/{policy.max_notes} notes used)"
        if note_id is None:
            # 6.22.0: update without an id used to raise; the model routinely ignored the error and the
            # memory was lost. Record it as a new note and say so — the id comes back in the receipt.
            if content is None or not str(content).strip():
                raise ValueError("note action=update without note_id or key needs content (or use action=list to find the #id)")
            row = await add_note_checked(
                store, sid, content, pinned=bool(pinned), key=key, ttl_minutes=ttl_minutes, policy=policy
            )
            count = await store.count_notes(sid)
            return (
                f"warning: update had no note_id, so this was recorded as a NEW note #{row.note_id} "
                f"({count}/{policy.max_notes} used). Pass note_id=#{row.note_id} or a semantic key to update in-place; "
                "if you meant an older note, list notes, update that one and delete this duplicate."
            )
        await update_note_checked(
            store,
            sid,
            int(note_id),
            content=content,
            pinned=pinned,
            key=key,
            ttl_minutes=ttl_minutes,
            policy=policy,
        )
        return f"note #{note_id}{_tag_str(key.strip() if isinstance(key, str) and key.strip() else None, ttl_minutes)} updated"
    if operation == "delete":
        if note_id is None and isinstance(key, str) and key.strip():
            deleted = await store.delete_note_by_key(sid, key)
            if deleted is None:
                raise ValueError(f"note with key '{key.strip()}' does not exist")
            return f"note #{deleted.note_id} [key={deleted.key}] deleted ({await store.count_notes(sid)} remaining)"
        if note_id is None:
            raise ValueError("note action=delete requires note_id or key")
        if not await store.delete_note(sid, int(note_id)):
            raise ValueError(f"note #{note_id} does not exist")
        return f"note #{note_id} deleted ({await store.count_notes(sid)} remaining)"
    if operation == "list":
        notes = await store.list_notes(sid)
        if not notes:
            return "(no notes yet — use note(action=add, key=..., content=...) to remember durable facts)"
        return render_notes(notes, policy=policy)
    raise ValueError("note action must be one of: add, update, delete, list")


def _timers_store_and_session() -> tuple[Any, str]:
    store, sid = _current_store_and_session()
    if store is None or sid is None:
        raise RuntimeError("wakeup tools need an active session (StatefulAgentLoop)")
    return store, sid


WAKEUP_MIN_DELAY_S = 5
WAKEUP_MAX_DELAY_S = 30 * 86400
WAKEUP_MAX_LIVE = 10  # live (armed) timers per session


async def run_schedule_wakeup(
    action: str | None = None,
    delay_seconds: int | None = None,
    note: str | None = None,
    every_seconds: int | None = None,
    timer_id: int | None = None,
    after_delivery: bool = False,
) -> str:
    """Execute one action of the merged ``schedule_wakeup`` tool.

    ``action`` 可省略（6.13.0）：按参数形状推断——有 delay_seconds 就是 schedule，只有 timer_id
    就是 cancel，什么都没有就是 list。省略 action 是模型的高频写法（与同族 schedule_followup 的
    ``operation='schedule' (default)`` 一致），此前被必填校验硬拒，每次多烧一轮。"""
    operation = str(action or "").strip().lower()
    if not operation:
        if delay_seconds is not None:
            operation = "schedule"
        elif timer_id is not None:
            operation = "cancel"
        else:
            operation = "list"
    if operation == "schedule":
        if delay_seconds is None:
            raise ValueError("schedule_wakeup action=schedule requires delay_seconds")
        if note is None:
            raise ValueError("schedule_wakeup action=schedule requires note")
        if isinstance(after_delivery, bool):
            ad_flag = after_delivery
        elif after_delivery is None:
            ad_flag = False
        else:
            raise ValueError("schedule_wakeup after_delivery must be a boolean")
        return await _schedule_wakeup(int(delay_seconds), note, every_seconds, after_delivery=ad_flag)
    if operation == "list":
        return await _list_wakeups()
    if operation == "cancel":
        if timer_id is None:
            raise ValueError("schedule_wakeup action=cancel requires timer_id")
        return await _cancel_wakeup(int(timer_id))
    raise ValueError("schedule_wakeup action must be one of: schedule, list, cancel")


async def _schedule_wakeup(
    delay_seconds: int,
    note: str,
    every_seconds: int | None = None,
    *,
    after_delivery: bool = False,
) -> str:
    from power_loop.core.agent_context import get_current_loop
    from power_loop.runtime.execution_roles import require_timer_creation
    from power_loop.runtime.timer_backend import backend_for, timer_context

    await require_timer_creation(get_current_loop())

    store, sid = _timers_store_and_session()
    delay = int(delay_seconds)
    if not (WAKEUP_MIN_DELAY_S <= delay <= WAKEUP_MAX_DELAY_S):
        raise ValueError(
            f"delay_seconds must be between {WAKEUP_MIN_DELAY_S} and {WAKEUP_MAX_DELAY_S}"
        )
    interval = int(every_seconds) if every_seconds else None
    if interval is not None and not (WAKEUP_MIN_DELAY_S <= interval <= WAKEUP_MAX_DELAY_S):
        raise ValueError(
            f"every_seconds must be between {WAKEUP_MIN_DELAY_S} and {WAKEUP_MAX_DELAY_S}"
        )
    if not (note or "").strip():
        raise ValueError("note is required — write what future-you should do")
    backend = backend_for(get_current_loop(), store)
    create_kw: dict[str, Any] = {
        "delay_s": delay,
        "due_at_ms": None,
        "note": note.strip(),
        "interval_s": interval,
    }
    if after_delivery:
        create_kw["after_delivery"] = True
    timer = await backend.create(await timer_context(), **create_kw)
    if interval:
        suffix = " (after_delivery=true: does not block current task delivery)" if after_delivery else ""
        return (
            f"Recurring wake-up #{timer.timer_id} scheduled: first in {delay}s, "
            f"then every {interval}s until you cancel it{suffix}."
        )
    if after_delivery:
        return (
            f"Post-delivery wake-up #{timer.timer_id} scheduled in {delay}s "
            "(after_delivery=true: will not block current task delivery; fires after completion)."
        )
    return f"Wake-up #{timer.timer_id} scheduled in {delay}s. You'll receive your note."


async def _list_wakeups() -> str:
    import time as _time

    store, sid = _timers_store_and_session()
    from power_loop.core.agent_context import get_current_loop
    from power_loop.runtime.timer_backend import backend_for, timer_context
    timers = await backend_for(get_current_loop(), store).list(await timer_context(), statuses=("armed", "firing"))
    if not timers:
        return "No wake-ups scheduled."
    now = _time.time() * 1000
    lines = [
        f"#{t.timer_id} in {max(0, int((t.due_at - now) / 1000))}s"
        + (f" (every {t.interval_s}s, fired {t.fire_count}x)" if t.interval_s else "")
        + (" [after_delivery]" if getattr(t, "after_delivery", False) else "")
        + f" ({t.status}): {t.note}"
        for t in timers
    ]
    return "\n".join(lines)


async def _cancel_wakeup(timer_id: int) -> str:
    store, sid = _timers_store_and_session()
    from power_loop.core.agent_context import get_current_loop
    from power_loop.runtime.timer_backend import backend_for, timer_context
    loop = get_current_loop()
    if await backend_for(loop, store).cancel(await timer_context(), int(timer_id)):
        return f"Wake-up #{timer_id} cancelled."
    return f"Wake-up #{timer_id} not found or already fired."


def run_current_time() -> str:
    import datetime as _dt

    now = _dt.datetime.now(_dt.UTC).astimezone()
    return now.strftime("%Y-%m-%d %H:%M:%S %Z (%A)")


# ── recall_compacted: pull back detail that compaction folded out ──────────

RECALL_COMPACTED_MAX_LIMIT = 50
RECALL_COMPACTED_CONTENT_CHARS = 2000


async def run_recall_compacted(
    query: str | None = None,
    from_seq: int | None = None,
    to_seq: int | None = None,
    limit: int = 20,
) -> str:
    """Surface THIS session's compacted-out (folded) messages on demand.

    Compaction summarizes old turns into a ``compact_note`` and marks the originals
    ``compacted_out`` — they leave the active window but are NOT deleted. When the
    note isn't enough, this retrieves the originals (read-only, current session only),
    filtered by keyword (``query``, case-insensitive substring) and/or seq range.
    """
    from power_loop.runtime.store.types import MessageState

    ctx = get_tool_runtime_context(required=True)
    store, sid = ctx.store, ctx.session_id
    assert store is not None and sid is not None  # required=True guarantees this

    limit = max(1, min(int(limit or 20), RECALL_COMPACTED_MAX_LIMIT))
    rows = [r for r in await store.load_all_messages(sid) if r.state is MessageState.COMPACTED_OUT]
    if from_seq is not None:
        rows = [r for r in rows if r.seq >= int(from_seq)]
    if to_seq is not None:
        rows = [r for r in rows if r.seq <= int(to_seq)]
    if query and query.strip():
        q = query.strip().lower()
        rows = [r for r in rows if q in (r.content or "").lower()]

    total = len(rows)
    if total == 0:
        return "No compacted (folded-out) messages match this query/range."

    shown = rows[-limit:]  # rows are seq-ascending → most recent matches
    blocks: list[str] = []
    for r in shown:
        body = r.content or ""
        if len(body) > RECALL_COMPACTED_CONTENT_CHARS:
            body = body[:RECALL_COMPACTED_CONTENT_CHARS] + " …[truncated]"
        head = f"[seq {r.seq} · {r.role}"
        if r.round_index is not None:
            head += f" · round {r.round_index}"
        head += "]"
        blocks.append(f"{head}\n{body}")

    header = f"{len(shown)} of {total} compacted message(s)"
    if total > len(shown):
        header += f" (showing the {len(shown)} most recent; narrow with query/from_seq/to_seq)"
    return header + ":\n\n" + "\n\n".join(blocks)


# ── recall_send: re-expand a send the projection layer summarized ──────────────

RECALL_SEND_CONTENT_CHARS = 2000
# Single-row recall (``recall_send(send_index, seq=…)``) returns the ORIGINAL body — a skill file,
# a read file, a vision answer — so its cap is generous. The send-level view keeps the small cap
# because it lists every row of the send.
RECALL_SEND_ROW_CHARS = 40_000
# The send-level listing is a MAP, not a payload. Real logs: no-seq calls averaged ~31.5K chars
# against ~1.5K for seq'd ones — a listing of a tool-heavy send costs more context than the thing
# the model was trying to find. So the whole listing lives inside one budget: every row still
# appears (with its «sS» coordinate and its true size), bodies shrink together until they fit.
RECALL_SEND_TOTAL_CHARS = 12_000
RECALL_SEND_MIN_ROW_CHARS = 240


async def run_recall_send(send_index: int | None = None, seq: int | None = None, *, sub_session: str | None = None,
                          source: str = "messages", ids: list[int] | None = None, id: int | None = None,
                          cursor: str | None = None, output_file: str | None = None, group_id: str | None = None,
                          offset: int = 0, limit: int = 20, item: int | None = None,
                          char_offset: int | None = None, char_limit: int | None = None) -> str:
    """Re-expand one past send the send-context projection summarized.

    When ``AgentLoopConfig.representation`` projects finished sends into terse summaries,
    compact projected summary while their FULL detail stays in ``pl_messages`` (the immutable
    audit). This returns that send's original messages — assistant text, tool calls (by name)
    and their results — read-only, current session, by the ``send_index`` (the ``#N`` the
    summary shows). With ``seq`` it returns just THAT row (the ``sS`` coordinate a projected
    tool line carries) with a much larger body cap — plus the assistant call that produced it.
    """
    ctx = get_tool_runtime_context(required=True)
    store, sid = ctx.store, ctx.session_id
    assert store is not None and sid is not None  # required=True guarantees this

    if group_id is not None and (source != "messages" or ids is not None or id is not None
                                 or cursor is not None or output_file is not None):
        return "Error: group_id requires messages/send_index; use record ids for export or projection."
    if group_id is None and (sub_session is not None or source != "messages" or ids is not None
                             or id is not None or send_index is None or cursor or output_file):
        from power_loop.runtime.recall import recall
        return await recall(store, sid, sub_session=sub_session, source=source, ids=ids, seq=seq,
                            id=id, send_index=send_index, cursor=cursor, limit=limit,
                            char_offset=char_offset, char_limit=char_limit, output_file=output_file)
    if sub_session is not None:
        from power_loop.runtime.recall import authorize
        try:
            sid, unavailable = await authorize(store, sid, sub_session)
            if unavailable:
                return json.dumps({"status": "unavailable", "reason": unavailable})
        except ValueError as exc:
            return json.dumps({"status": "error", "error": str(exc)})
    char_offset = char_offset or 0
    char_limit = 8000 if char_limit is None else char_limit
    if char_offset < 0 or not 256 <= char_limit <= 32000 or not 1 <= limit <= 100:
        return "Error: invalid pagination (limit 1–100; char_limit 256–32000; offset >= 0)."

    if send_index is None:
        return f"Invalid send_index: {send_index!r} (expected an integer)."
    try:
        target = int(send_index)
    except (TypeError, ValueError):
        return f"Invalid send_index: {send_index!r} (expected an integer)."

    if group_id is not None:
        from power_loop.runtime.tool_archive import recall_group
        return await recall_group(store, sid, target, group_id, offset, limit, item, char_offset, char_limit)

    if seq is not None:
        try:
            want = int(seq)
        except (TypeError, ValueError):
            return f"Invalid seq: {seq!r} (expected an integer)."
        hit = await store.get_message(sid, want)
        if hit is None or hit.send_index != target:
            bounds = await store.history_bounds(sid, send_index=target)
            if bounds is None:
                return f"No messages found for send #{target} in this session."
            lo, hi = bounds
            return (f"No row seq {want} in send #{target} (its rows span seq {lo}–{hi}). "
                    "Use the exact «sS» coordinate from the summary line, or omit seq to list the whole send.")
        from power_loop.runtime.tool_context import active_engine
        engine = active_engine.get()
        if char_offset or engine is not None:
            from power_loop.runtime.tool_archive import recall_original
            return await recall_original(store, sid, target, hit, char_offset, char_limit)
        from power_loop.runtime.tool_archive import original_call
        source_call = await original_call(store, sid, target, hit)
        return _render_recall_row(hit, source_call, cap=min(char_limit, RECALL_SEND_ROW_CHARS), head=f"send #{target} · seq {want}")

    rows = [MessageRow(**row) for row in await store.history_records(
        sid, send_index=target, limit=limit + 1,
    )]
    if not rows:
        return f"No messages found for send #{target} in this session."
    if len(rows) > limit or sum(len(str(r.content or "")) for r in rows) > char_limit:
        from power_loop.runtime.recall import recall
        return await recall(store, sid, send_index=target, limit=limit, char_limit=char_limit)

    def _tc_name(tc: dict[str, Any]) -> str:
        # ``function`` is normally a dict, but a malformed/imported tool_call can carry a
        # non-dict (e.g. a bare string); guard so name extraction never raises (the tool
        # must always return a string).
        fn = tc.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        return str(name or tc.get("name") or "?")

    # 蒸馏（而不是原样吐 content）：多模态行的 content 是 JSON，原样返回等于把序列化的
    # 块列表——内联 data URL 的话就是整个 base64——塞给模型。列整个 send 时不注入图片：
    # 一次注入十几张会失控；要看某一行，recall 那一行（带 seq）。
    bodies = [_recall_row_body(r)[0] for r in rows]
    # One budget for the whole listing: rows all stay visible, bodies shrink together to fit.
    cap = RECALL_SEND_CONTENT_CHARS
    if sum(min(len(b), cap) for b in bodies) > RECALL_SEND_TOTAL_CHARS:
        cap = max(RECALL_SEND_MIN_ROW_CHARS, RECALL_SEND_TOTAL_CHARS // max(1, len(rows)))
    blocks: list[str] = []
    trimmed = 0
    for r, body in zip(rows, bodies, strict=True):
        suffix = ""
        if r.tool_calls:
            names = ", ".join(_tc_name(tc) for tc in r.tool_calls)
            suffix = f"[tool_calls: {names}]"
        full = len(body)
        # Truncate the CONTENT first (the body is the unbounded part), THEN append the
        # tool-calls suffix — otherwise a ~2000-char message would have its suffix cut, making
        # a tool-bearing send look tool-free in the inspector.
        if full > cap:
            trimmed += 1
            body = body[:cap] + f" …[truncated: {full} chars — recall_send(send_index={target}, seq={r.seq}) for the original]"
        if suffix:
            body = f"{body}\n{suffix}" if body else suffix
        head = f"[seq {r.seq} · {r.role}"
        if r.name:
            head += f" · {r.name}"
        if r.round_index is not None:
            head += f" · round {r.round_index}"
        head += "]"
        blocks.append(f"{head}\n{body}")
    header = f"send #{target} — {len(rows)} message(s)"
    if trimmed:
        header += (f"; {trimmed} body(ies) trimmed to {cap} chars to keep this listing small. "
                   f"This is a MAP — for one original, call recall_send(send_index={target}, seq=S) "
                   "with the seq you want (returns that row in full).")
    return f"{header}:\n\n" + "\n\n".join(blocks)


def _recall_row_body(row: Any) -> tuple[str, list[tuple[str, str]]]:
    """One stored row → (text a tool may return, ``[(path, ref)]`` of any images in it).

    A multimodal row's ``content`` column holds JSON, and returning it raw hands the model a
    serialized block list — with an inlined data URL that is the whole base64 payload. So the
    text side is DISTILLED (same helper the projection uses), and the images are reported
    separately for the caller to put back in front of the model.
    """
    from power_loop.runtime.representation import distill_multimodal_text
    from power_loop.runtime.store.types import decode_row_content

    text = distill_multimodal_text(getattr(row, "content", None), getattr(row, "meta", None)) or ""
    decoded = decode_row_content(getattr(row, "content", None), getattr(row, "meta", None))
    images: list[tuple[str, str]] = []
    if isinstance(decoded, list):
        for block in decoded:
            if not isinstance(block, dict) or block.get("type") != "attachment":
                continue
            att = block.get("attachment") or {}
            if att.get("kind") == "image" and att.get("path"):
                images.append((str(att["path"]), str(att.get("ref") or "")))
    return text, images


def _render_recall_row(hit: Any, source_call: tuple[int, dict] | None, *, cap: int, head: str) -> str:
    """One original row in full (capped at ``cap`` chars, remainder counted), preceded by the
    assistant call that produced it when the row is a tool result."""
    blocks: list[str] = []
    if hit.role == "tool":
        if source_call is None:
            blocks.append("Original call arguments unavailable.")
        else:
            assistant_seq, tc = source_call
            fn = tc.get("function")
            fn = fn if isinstance(fn, dict) else {}
            blocks.append(
                f"[seq {assistant_seq} · assistant call · {fn.get('name') or tc.get('name') or '?'}]\n"
                f"{fn.get('arguments') or ''}"
            )
    body, row_images = _recall_row_body(hit)
    total = len(body)
    if total > cap:
        body = body[:cap] + f" …[truncated: {total - cap} more chars of {total}]"
    label = f"[seq {hit.seq} · {hit.role}" + (f" · {hit.name}" if hit.name else "") + "]"
    blocks.append(f"{label}\n{body}")
    # This row held image(s): put them back in front of the model for ONE round. A tool result
    # cannot carry an image (OpenAI-compatible `tool` messages are text-only), so the picture
    # arrives as its own user message and this text just says it is there.
    if row_images:
        from power_loop.core.agent_context import get_session_id
        from power_loop.runtime.image_recall import (
            current_model_sees_images,
            queue_image_for_next_round,
        )

        if current_model_sees_images() is False:
            # Queuing would put a "you did not see this" placeholder right under a line claiming
            # the picture is in front of the model. Say what is true instead, with the coordinates.
            where = "；".join(
                f"{Path(path).name}" + (f" · {ref}" if ref else "") for path, ref in row_images
            )
            blocks.append(
                f"[这一行有 {len(row_images)} 张图（{where}），当前模型看不了图片，没有放进上下文。"
                "不要凭空描述它们；需要知道内容就用能看图的工具去看。]"
            )
            return f"{head} — original row ({total} chars):\n\n" + "\n\n".join(blocks)

        sid = get_session_id()
        shown = [
            path for path, ref in row_images
            if queue_image_for_next_round(
                sid, path=path, ref=ref, note=f"（{head} 里的图，已放回你眼前）"
            )
        ]
        if shown:
            blocks.append(
                f"[{len(shown)} 张图已放到你眼前——它们只在这一轮可见，看完就没了；"
                "还要再看就再 recall 一次。]"
            )
        else:
            blocks.append(
                "[这一行有图，但没能放进上下文（会话不可用或本轮排队已满）；"
                "可以按原路径使用可用的图片查看工具。]"
            )
    return f"{head} — original row ({total} chars):\n\n" + "\n\n".join(blocks)


#: What view_image hands to the renderer. No SVG: models take raster images only (a host that
#: wants SVG rasterizes first).
_VIEW_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})


def run_view_image(path: str, question: str = "") -> str:
    """Queue one workspace image for the next round (design/125 §10).

    The generic way for a loop to look at a picture by path — the one a subprocess workflow leaf
    has, since host tools do not cross the process boundary. Asks the current model FIRST: a
    model that cannot see gets a plain "cannot see images", not a queued placeholder next to a
    reply claiming the picture is in front of it.
    """
    from power_loop.core.agent_context import get_session_id
    from power_loop.runtime.image_recall import (
        current_model_sees_images,
        queue_image_for_next_round,
    )

    try:
        fp = safe_path(path, "r")
    except Exception as e:
        return f"Error: {e}"
    remote = _active_remote_file_backend()
    if remote is not None:
        env = get_runtime_env()
        st = remote.stat(remote.resolve_target(str(fp), env, "read"))
        if st is None or not st.is_file:
            return f"Error: {path} 不是文件，或不存在。"
    elif not fp.is_file():
        return f"Error: {path} 不是文件，或不存在。"
    if fp.suffix.lower() not in _VIEW_IMAGE_EXTS:
        return (f"Error: {fp.name} 不是能直接看的图片（支持 png / jpg / webp / gif / bmp）；"
                "SVG 等矢量图先转成位图。")
    shown = _display_path(fp)
    if current_model_sees_images() is False:
        return (f"当前模型看不了图片，{shown} 没有放进上下文。不要凭空描述它；"
                "需要知道图里有什么，就换能看图的模型，或请能看图的一方描述。")
    note = (question or "").strip() or f"（你要看的图：{shown}）"
    if not queue_image_for_next_round(get_session_id(), path=str(fp), note=note, ref=shown):
        return "图没能放进上下文（会话不可用或本轮排队已满）。"
    return f"{shown} 已放到你眼前——下一步直接看图作答。"


# Async tool handlers are registered as ``async def`` adapters (NOT sync lambdas that
# merely return a coroutine): the registry uses ``inspect.iscoroutinefunction`` to decide
# sync-vs-async dispatch and to keep the per-call ``runtime_env_context`` held across the
# await — a sync lambda returning a coroutine would let the env reset before the body runs.
async def _h_todo(**kw: Any) -> Any:
    return await run_todo(kw["items"])


async def _h_note(**kw: Any) -> Any:
    return await run_note(
        kw["action"],
        kw.get("note_id"),
        kw.get("content"),
        kw.get("pinned"),
        key=kw.get("key"),
        ttl_minutes=kw.get("ttl_minutes"),
    )


async def _h_schedule_wakeup(**kw: Any) -> Any:
    return await run_schedule_wakeup(
        kw.get("action"),
        kw.get("delay_seconds"),
        kw.get("note"),
        kw.get("every_seconds"),
        kw.get("timer_id"),
        bool(kw.get("after_delivery", False)) if kw.get("after_delivery") is not None else False,
    )


async def _h_recall_compacted(**kw: Any) -> Any:
    return await run_recall_compacted(
        kw.get("query"), kw.get("from_seq"), kw.get("to_seq"), kw.get("limit", 20)
    )


async def _h_recall_send(**kw: Any) -> Any:
    return await run_recall_send(**kw)


async def _h_background_run(**kw: Any) -> Any:
    return await run_background(kw["action"], kw.get("command"), kw.get("task_id"),
                                kw.get("tool"), kw.get("args"), kw.get("task_ids"), kw.get("timeout_s"))




_h_recall_send = FunctionRuntimeTool(
    _h_recall_send, ToolRuntimeContract("sdk.recall"),
    policy=lambda arguments: ToolDispatchPolicy(native_admitted=True),
)

_h_todo = FunctionRuntimeTool(
    _h_todo, ToolRuntimeContract("sdk.progress", capabilities=("task.progress.v1",)),
)

_h_background_run = BackgroundTool(_h_background_run)
_h_schedule_wakeup = FunctionRuntimeTool(
    _h_schedule_wakeup, ToolRuntimeContract("sdk.timer", allowed_roles=("main", "subagent")),
)


DEFAULT_TOOL_HANDLERS: dict[str, Any] = {
    "bash": ShellTool(lambda **kw: run_bash(kw.get("command"), kw.get("restart", False), kw.get("timeout", 120), kw.get("description"), kw.get("context_policy", "retire"))),
    "read_file": lambda **kw: run_read(kw["path"], kw.get("offset"), kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"], kw.get("overwrite", True)),
    "edit_file": lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"], kw.get("replace_all", False)),
    "apply_patch": lambda **kw: run_apply_patch(kw["path"], kw["patch"]),
    "glob": lambda **kw: run_glob(
        kw["pattern"],
        kw.get("path", "."),
        kw.get("max_results", 100),
        kw.get("include_hidden", False),
    ),
    "grep": lambda **kw: run_grep(
        kw["pattern"],
        kw.get("path", "."),
        kw.get("include"),
        kw.get("max_results", 50),
        kw.get("literal", False),
        kw.get("case_sensitive", True),
        kw.get("include_hidden", False),
    ),
    "load_skill": SkillTool(lambda **kw: run_load_skill(kw["name"])),
    "todo": _h_todo,
    "note": _h_note,
    "schedule_wakeup": _h_schedule_wakeup,
    "current_time": lambda **kw: run_current_time(),
    "recall_compacted": _h_recall_compacted,
    "recall_send": _h_recall_send,
    "view_image": lambda **kw: run_view_image(kw["path"], kw.get("question") or ""),
    "background_run": _h_background_run,
}
