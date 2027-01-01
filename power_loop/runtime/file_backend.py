"""Pluggable filesystem backend abstraction for diskless / remote-sandbox agents.

Mirrors the TypeScript ``FileBackend`` contract in ``power-loop-spec/spec/07-file-backend-and-attachments.md``.
When ``RuntimeEnv.file_backend`` is omitted (or a ``LocalFileBackend``), all built-in tools
continue using direct host filesystem operations with zero behavioral change. When a remote
``FileBackend`` is injected, path resolution is purely lexical (zero host ``stat``/``realpath``)
and all file, search, skill, and multimodal attachment reads route through the backend.
"""

from __future__ import annotations

import os
import shutil
import stat as stat_mod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from power_loop.runtime.env import RuntimeEnv

FileRootKind = Literal["workspace", "skills", "readonly"]


@dataclass(frozen=True)
class ResolvedFileTarget:
    root_kind: FileRootKind
    root_path: str
    rel_path: str  # Normalized POSIX relative path (never leading '/', never '..')


@dataclass(frozen=True)
class FileStat:
    is_file: bool
    is_dir: bool
    is_symlink: bool
    size: int
    mtime_ns: int
    mode: int


@dataclass(frozen=True)
class DirEntry:
    name: str
    is_file: bool
    is_dir: bool
    is_symlink: bool


@runtime_checkable
class FileBackend(Protocol):
    def resolve_target(
        self,
        raw_path: str,
        env: RuntimeEnv,
        access: Literal["read", "write"] = "read",
    ) -> ResolvedFileTarget: ...

    def read_bytes(
        self,
        target: ResolvedFileTarget,
        *,
        offset: int = 0,
        max_bytes: int | None = None,
    ) -> bytes: ...

    def write_bytes(
        self,
        target: ResolvedFileTarget,
        data: bytes,
        *,
        mode: int | None = None,
        mkdirp: bool = True,
    ) -> None: ...

    def append_bytes(
        self,
        target: ResolvedFileTarget,
        data: bytes,
        *,
        mkdirp: bool = True,
    ) -> None: ...

    def stat(self, target: ResolvedFileTarget) -> FileStat | None: ...

    def lstat(self, target: ResolvedFileTarget) -> FileStat | None: ...

    def readdir(self, target: ResolvedFileTarget) -> list[DirEntry]: ...

    def mkdir(self, target: ResolvedFileTarget, *, recursive: bool = True) -> None: ...

    def rm(self, target: ResolvedFileTarget, *, recursive: bool = False, force: bool = True) -> None: ...

    def chmod(self, target: ResolvedFileTarget, mode: int) -> None: ...


def _assert_clean_raw_path(raw_path: str) -> None:
    if "\x00" in raw_path:
        raise ValueError("Path contains forbidden NUL byte")
    if os.sep == "/" and "\\" in raw_path:
        raise ValueError(f"Path contains forbidden backslash: {raw_path}")


def lexical_canonicalize_path(p: str | Path) -> Path:
    """Pure lexical path normalization (zero host filesystem syscalls)."""
    raw = str(p)
    _assert_clean_raw_path(raw)
    expanded = os.path.expanduser(raw)
    return Path(os.path.normpath(os.path.abspath(expanded)))


def _to_posix_rel_path(root: Path, candidate: Path) -> str:
    try:
        rel = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Path escapes root {root}: {candidate}") from exc
    posix = rel.as_posix()
    if posix in ("", "."):
        return ""
    for seg in posix.split("/"):
        if seg == "..":
            raise ValueError(f"Path contains forbidden '..' segment: {candidate}")
    return posix


def target_to_logical_path(target: ResolvedFileTarget) -> Path:
    root = Path(target.root_path)
    if not target.rel_path:
        return root
    return root.joinpath(*target.rel_path.split("/"))


def lexical_resolve_target(
    raw_path: str,
    env: RuntimeEnv,
    access: Literal["read", "write"] = "read",
) -> ResolvedFileTarget:
    """Pure lexical multi-root resolver (readonly -> skills -> workspace -> @home allowlist).

    Performs ZERO host filesystem syscalls, making it safe for diskless remote workers.
    """
    raw_input = (raw_path or "").strip()
    if not raw_input:
        raise ValueError("Path is required")
    _assert_clean_raw_path(raw_input)

    workspace_dir = lexical_canonicalize_path(env.require_workspace_dir())
    home_dir = lexical_canonicalize_path(env.home_dir) if env.home_dir is not None else None
    skills_dir = lexical_canonicalize_path(env.skills_dir) if env.skills_dir is not None else None

    if raw_input.startswith("@workspace/"):
        candidate = lexical_canonicalize_path(workspace_dir / raw_input[len("@workspace/") :])
    elif raw_input == "@workspace":
        candidate = workspace_dir
    elif raw_input.startswith("@home/"):
        h = lexical_canonicalize_path(env.require_home_dir())
        candidate = lexical_canonicalize_path(h / raw_input[len("@home/") :])
    elif raw_input == "@home":
        candidate = lexical_canonicalize_path(env.require_home_dir())
    else:
        expanded = Path(os.path.expanduser(raw_input))
        if expanded.is_absolute():
            candidate = lexical_canonicalize_path(expanded)
        else:
            candidate = lexical_canonicalize_path(workspace_dir / expanded)

    # 1. Read-only roots take precedence (even if nested inside workspace/home).
    for ro_raw in env.read_only_roots:
        ro = lexical_canonicalize_path(ro_raw)
        if candidate.is_relative_to(ro):
            if access == "read":
                return ResolvedFileTarget(
                    root_kind="readonly",
                    root_path=str(ro),
                    rel_path=_to_posix_rel_path(ro, candidate),
                )
            raise ValueError(
                f"{raw_path} is under a read-only directory ({ro}): it can be read, not written. "
                "Write your own files in the workspace instead."
            )

    # 2. Skills root (read-only via file tools unless also under workspace).
    if skills_dir is not None and candidate.is_relative_to(skills_dir) and not candidate.is_relative_to(workspace_dir):
        if access == "read":
            return ResolvedFileTarget(
                root_kind="skills",
                root_path=str(skills_dir),
                rel_path=_to_posix_rel_path(skills_dir, candidate),
            )
        raise ValueError(
            f"{raw_path} is under the skills directory ({skills_dir}): it can be read, not written."
        )

    # 3. Workspace root.
    if candidate.is_relative_to(workspace_dir):
        return ResolvedFileTarget(
            root_kind="workspace",
            root_path=str(workspace_dir),
            rel_path=_to_posix_rel_path(workspace_dir, candidate),
        )

    # 4. Allowlisted home subdirectories (.cache, logs, skills).
    if home_dir is not None and candidate.is_relative_to(home_dir):
        allowlist = [home_dir / ".cache", home_dir / "logs"]
        if skills_dir is not None:
            allowlist.append(skills_dir)
        for allowed in allowlist:
            allowed_norm = lexical_canonicalize_path(allowed)
            if candidate.is_relative_to(allowed_norm):
                if skills_dir is not None and allowed_norm == skills_dir:
                    if access != "read":
                        raise ValueError(
                            f"{raw_path} is under the skills directory ({skills_dir}): it can be read, not written."
                        )
                    return ResolvedFileTarget(
                        root_kind="skills",
                        root_path=str(skills_dir),
                        rel_path=_to_posix_rel_path(skills_dir, candidate),
                    )
                return ResolvedFileTarget(
                    root_kind="workspace",
                    root_path=str(allowed_norm),
                    rel_path=_to_posix_rel_path(allowed_norm, candidate),
                )
        raise ValueError(
            f"Access to POWER_LOOP_HOME is restricted. Workspace is at {workspace_dir}, "
            f"home is at {env.home_dir}. Use relative paths, @workspace/<path>, "
            "or an allowlisted @home/.cache, @home/logs, or skills path."
        )

    raise ValueError(
        f"Path escapes allowed directories: {raw_path}. "
        f"Workspace: {workspace_dir}. Use relative paths or @workspace/<path>."
    )


def _stat_result_to_file_stat(st: os.stat_result) -> FileStat:
    return FileStat(
        is_file=stat_mod.S_ISREG(st.st_mode),
        is_dir=stat_mod.S_ISDIR(st.st_mode),
        is_symlink=stat_mod.S_ISLNK(st.st_mode),
        size=st.st_size,
        mtime_ns=st.st_mtime_ns,
        mode=stat_mod.S_IMODE(st.st_mode),
    )


class LocalFileBackend:
    """Default local host filesystem backend."""

    def resolve_target(
        self,
        raw_path: str,
        env: RuntimeEnv,
        access: Literal["read", "write"] = "read",
    ) -> ResolvedFileTarget:
        raw_input = (raw_path or "").strip()
        if not raw_input:
            raise ValueError("Path is required")
        _assert_clean_raw_path(raw_input)

        workspace_dir = env.require_workspace_dir().resolve()
        home_dir = env.home_dir.resolve() if env.home_dir is not None else None
        skills_dir = env.skills_dir.resolve() if env.skills_dir is not None else None

        if raw_input.startswith("@workspace/"):
            candidate = (workspace_dir / raw_input[len("@workspace/") :]).resolve()
        elif raw_input == "@workspace":
            candidate = workspace_dir
        elif raw_input.startswith("@home/"):
            candidate = (env.require_home_dir().resolve() / raw_input[len("@home/") :]).resolve()
        elif raw_input == "@home":
            candidate = env.require_home_dir().resolve()
        else:
            raw = Path(raw_input).expanduser()
            candidate = raw.resolve() if raw.is_absolute() else (workspace_dir / raw).resolve()

        # 1. Read-only roots take precedence (even if nested inside workspace/home).
        for ro_raw in env.read_only_roots:
            ro = ro_raw.resolve()
            if candidate.is_relative_to(ro):
                if access == "read":
                    return ResolvedFileTarget(
                        root_kind="readonly",
                        root_path=str(ro),
                        rel_path=_to_posix_rel_path(ro, candidate),
                    )
                raise ValueError(
                    f"{raw_path} is under a read-only directory ({ro}): it can be read, not written. "
                    "Write your own files in the workspace instead."
                )

        # 2. Skills root (read-only via file tools unless also under workspace).
        if skills_dir is not None and candidate.is_relative_to(skills_dir) and not candidate.is_relative_to(workspace_dir):
            if access == "read":
                return ResolvedFileTarget(
                    root_kind="skills",
                    root_path=str(skills_dir),
                    rel_path=_to_posix_rel_path(skills_dir, candidate),
                )
            raise ValueError(
                f"{raw_path} is under the skills directory ({skills_dir}): it can be read, not written."
            )

        # 3. Workspace root.
        if candidate.is_relative_to(workspace_dir):
            return ResolvedFileTarget(
                root_kind="workspace",
                root_path=str(workspace_dir),
                rel_path=_to_posix_rel_path(workspace_dir, candidate),
            )

        # 4. Allowlisted home subdirectories (.cache, logs -> rw; skills -> read only).
        if home_dir is not None and candidate.is_relative_to(home_dir):
            for allowed in env.home_rw_allowlist:
                allowed_res = allowed.resolve()
                if candidate.is_relative_to(allowed_res):
                    if skills_dir is not None and allowed_res == skills_dir:
                        if access != "read":
                            raise ValueError(
                                f"{raw_path} is under the skills directory ({skills_dir}): it can be read, not written."
                            )
                        return ResolvedFileTarget(
                            root_kind="skills",
                            root_path=str(skills_dir),
                            rel_path=_to_posix_rel_path(skills_dir, candidate),
                        )
                    return ResolvedFileTarget(
                        root_kind="workspace",
                        root_path=str(allowed_res),
                        rel_path=_to_posix_rel_path(allowed_res, candidate),
                    )
            raise ValueError(
                f"Access to POWER_LOOP_HOME is restricted. Workspace is at {workspace_dir}, "
                f"home is at {env.home_dir}. Use relative paths, @workspace/<path>, "
                "or an allowlisted @home/.cache, @home/logs, or skills path."
            )

        raise ValueError(
            f"Path escapes allowed directories: {raw_path}. "
            f"Workspace: {workspace_dir}. Use relative paths or @workspace/<path>."
        )

    def read_bytes(
        self,
        target: ResolvedFileTarget,
        *,
        offset: int = 0,
        max_bytes: int | None = None,
    ) -> bytes:
        fp = target_to_logical_path(target)
        with fp.open("rb") as fh:
            if offset > 0:
                fh.seek(offset)
            if max_bytes is not None:
                if max_bytes <= 0:
                    return b""
                return fh.read(max_bytes)
            return fh.read()

    def write_bytes(
        self,
        target: ResolvedFileTarget,
        data: bytes,
        *,
        mode: int | None = None,
        mkdirp: bool = True,
    ) -> None:
        fp = target_to_logical_path(target)
        if mkdirp:
            fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(data)
        if mode is not None:
            os.chmod(fp, mode)

    def append_bytes(
        self,
        target: ResolvedFileTarget,
        data: bytes,
        *,
        mkdirp: bool = True,
    ) -> None:
        fp = target_to_logical_path(target)
        if mkdirp:
            fp.parent.mkdir(parents=True, exist_ok=True)
        with fp.open("ab") as fh:
            fh.write(data)

    def stat(self, target: ResolvedFileTarget) -> FileStat | None:
        fp = target_to_logical_path(target)
        try:
            return _stat_result_to_file_stat(os.stat(fp))
        except FileNotFoundError:
            return None

    def lstat(self, target: ResolvedFileTarget) -> FileStat | None:
        fp = target_to_logical_path(target)
        try:
            return _stat_result_to_file_stat(os.lstat(fp))
        except FileNotFoundError:
            return None

    def readdir(self, target: ResolvedFileTarget) -> list[DirEntry]:
        fp = target_to_logical_path(target)
        entries: list[DirEntry] = []
        with os.scandir(fp) as it:
            for entry in it:
                entries.append(
                    DirEntry(
                        name=entry.name,
                        is_file=entry.is_file(follow_symlinks=False),
                        is_dir=entry.is_dir(follow_symlinks=False),
                        is_symlink=entry.is_symlink(),
                    )
                )
        return entries

    def mkdir(self, target: ResolvedFileTarget, *, recursive: bool = True) -> None:
        fp = target_to_logical_path(target)
        fp.mkdir(parents=recursive, exist_ok=True)

    def rm(self, target: ResolvedFileTarget, *, recursive: bool = False, force: bool = True) -> None:
        fp = target_to_logical_path(target)
        try:
            if recursive and fp.is_dir() and not fp.is_symlink():
                shutil.rmtree(fp)
            else:
                fp.unlink()
        except FileNotFoundError:
            if not force:
                raise

    def chmod(self, target: ResolvedFileTarget, mode: int) -> None:
        os.chmod(target_to_logical_path(target), mode)


DEFAULT_FILE_BACKEND: LocalFileBackend = LocalFileBackend()


def is_local_file_backend(backend: FileBackend | None) -> bool:
    return backend is None or isinstance(backend, LocalFileBackend)


__all__ = [
    "DEFAULT_FILE_BACKEND",
    "DirEntry",
    "FileBackend",
    "FileRootKind",
    "FileStat",
    "LocalFileBackend",
    "ResolvedFileTarget",
    "is_local_file_backend",
    "lexical_canonicalize_path",
    "lexical_resolve_target",
    "target_to_logical_path",
]
