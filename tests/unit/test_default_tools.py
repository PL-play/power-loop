from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from power_loop import create_default_tool_registry
from power_loop.runtime.env import RuntimeEnvError
from power_loop.tools.default_tools import FILE_READ_STATE


def _sandbox(workspace: Path) -> Path:
    path = workspace / ".tmp-default-tools" / uuid.uuid4().hex
    path.mkdir(parents=True)
    return path


def test_workspace_tools_require_explicit_workspace() -> None:
    with pytest.raises(RuntimeEnvError, match="POWER_LOOP_WORKSPACE"):
        create_default_tool_registry(include=["read_file"])


def test_write_read_and_overwrite_guard(tmp_path: Path) -> None:
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()

    created = registry.invoke("write_file", {"path": f"{rel}/note.txt", "content": "alpha\nbeta\n"})
    assert "new file" in str(created)

    read = registry.invoke("read_file", {"path": f"{rel}/note.txt"})
    assert "1|alpha" in str(read)
    assert "2|beta" in str(read)

    # overwrite=False still refuses to clobber an existing file.
    blocked = registry.invoke("write_file", {"path": f"{rel}/note.txt", "content": "nope\n", "overwrite": False})
    assert "overwrite=false" in str(blocked).lower()

    # Default overwrite=True succeeds even after external modification without re-reading.
    (root / "note.txt").write_text("changed outside\n", encoding="utf-8")
    overwritten = registry.invoke("write_file", {"path": f"{rel}/note.txt", "content": "overwrite\n"})
    assert "overwritten" in str(overwritten)
    assert (root / "note.txt").read_text(encoding="utf-8") == "overwrite\n"


def test_edit_requires_unique_exact_text_and_returns_diff(tmp_path: Path) -> None:
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/edit.txt"
    registry.invoke("write_file", {"path": target, "content": "one\ntwo\nthree\ntwo\n"})
    registry.invoke("read_file", {"path": target})

    ambiguous = registry.invoke("edit_file", {"path": target, "old_text": "two", "new_text": "TWO"})
    assert "matches 2 locations" in str(ambiguous)

    edited = registry.invoke(
        "edit_file",
        {"path": target, "old_text": "one\ntwo\nthree", "new_text": "one\nTWO\nthree"},
    )
    assert "Edited" in str(edited)
    assert "-two" in str(edited)
    assert "+TWO" in str(edited)
    assert (root / "edit.txt").read_text(encoding="utf-8") == "one\nTWO\nthree\ntwo\n"


def test_apply_patch_accepts_unified_hunks(tmp_path: Path) -> None:
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/patch.txt"
    registry.invoke("write_file", {"path": target, "content": "red\ngreen\nblue\n"})
    registry.invoke("read_file", {"path": target})

    result = registry.invoke(
        "apply_patch",
        {
            "path": target,
            "patch": """@@ -1,3 +1,4 @@
 red
-green
+emerald
 blue
+violet""",
        },
    )
    assert "Patched" in str(result)
    assert (root / "patch.txt").read_text(encoding="utf-8") == "red\nemerald\nblue\nviolet\n"


def test_glob_and_grep_are_scoped_and_capped(tmp_path: Path) -> None:
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    (root / "a.py").write_text("needle = 1\n", encoding="utf-8")
    (root / "b.txt").write_text("needle = 2\n", encoding="utf-8")
    (root / ".hidden.py").write_text("needle = 3\n", encoding="utf-8")

    globbed = registry.invoke("glob", {"path": rel, "pattern": "*.py"})
    assert "a.py" in str(globbed)
    assert ".hidden.py" not in str(globbed)

    hidden = registry.invoke("glob", {"path": rel, "pattern": "*.py", "include_hidden": True})
    assert ".hidden.py" in str(hidden)

    grep = registry.invoke("grep", {"path": rel, "pattern": "needle", "include": "*.py", "max_results": 1})
    assert "a.py:1:needle" in str(grep)
    assert "b.txt" not in str(grep)


def _grep_matched_files(output: str) -> set[str]:
    """Filenames from grep output lines (``path:line:text``), env-independent."""
    files: set[str] = set()
    for line in output.splitlines():
        if line.startswith("...") or ":" not in line:
            continue
        files.add(line.split(":", 1)[0].lstrip("./"))
    return files


def test_grep_rg_command_excludes_all_common_skip_dirs_after_include(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rg command must carry a ``!**/<dir>/**`` exclusion for EVERY
    _COMMON_SKIP_DIRS entry (matches at any depth) placed AFTER the include
    glob, so rg's last-glob-wins precedence lets the exclusion win — matching
    the Python fallback, which prunes those dirs unconditionally. Hermetic: we
    capture the argv instead of depending on a real rg binary (rg may be a
    shell alias, not on PATH for subprocess)."""
    import os as _os

    import power_loop.tools.default_tools as dt
    from power_loop.tools.default_tools import _COMMON_SKIP_DIRS

    captured: dict[str, list[str]] = {}

    class _FakeProc:
        def __init__(self, cmd, **kw):  # noqa: ANN001, ANN003
            captured["argv"] = list(cmd)
            r_fd, w_fd = _os.pipe()
            _os.close(w_fd)
            self.stdout = _os.fdopen(r_fd, "rb")
            r_err, w_err = _os.pipe()
            _os.close(w_err)
            self.stderr = _os.fdopen(r_err, "rb")
            self.returncode = 1

        def poll(self):  # noqa: ANN202
            return self.returncode

        def wait(self, timeout=None):  # noqa: ANN001, ANN202
            return self.returncode

        def terminate(self):  # noqa: ANN202
            pass

        def kill(self):  # noqa: ANN202
            pass

    monkeypatch.setattr(dt.subprocess, "Popen", _FakeProc)
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    registry.invoke("grep", {"path": ".", "pattern": "NEEDLE", "include": "*.py"})

    argv = captured["argv"]
    for d in _COMMON_SKIP_DIRS:
        assert f"!**/{d}/**" in argv, f"missing exclusion for {d}: {argv}"
    # Exclusions must come AFTER the include glob (last-glob-wins → exclusion wins).
    inc_idx = argv.index("*.py")
    first_skip_idx = min(argv.index(f"!**/{d}/**") for d in _COMMON_SKIP_DIRS)
    assert inc_idx < first_skip_idx, f"include must precede skip-dir globs: {argv}"


def test_grep_python_fallback_prunes_common_skip_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python fallback (rg unavailable) must prune _COMMON_SKIP_DIRS at any
    depth — the contract the rg globs above are kept in parity with."""
    import power_loop.tools.default_tools as dt

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "keep.py").write_text("NEEDLE = 1\n", encoding="utf-8")
    for d in ("__pycache__", "node_modules", "target", "vendor", ".venv"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "skip.py").write_text("NEEDLE = 2\n", encoding="utf-8")
    (tmp_path / "pkg" / "__pycache__").mkdir()  # nested skip dir
    (tmp_path / "pkg" / "__pycache__" / "skip.py").write_text("NEEDLE = 3\n", encoding="utf-8")

    def _no_rg(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise FileNotFoundError("rg not installed")

    monkeypatch.setattr(dt.subprocess, "Popen", _no_rg)
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    out = str(registry.invoke("grep", {"path": ".", "pattern": "NEEDLE", "max_results": 50}))

    assert _grep_matched_files(out) == {"pkg/keep.py"}, out
    for leaked in ("__pycache__", "node_modules", "target", "vendor", ".venv"):
        assert leaked not in out, f"fallback leaked {leaked}: {out}"


def test_bash_runs_and_blocks_obvious_danger(tmp_path: Path) -> None:
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    ok = registry.invoke("bash", {"command": "printf 'hello-tools\\n'", "timeout": 5})
    assert "exit_code=0" in str(ok)
    assert "hello-tools" in str(ok)

    blocked = registry.invoke("bash", {"command": "sudo whoami"})
    assert "Dangerous command blocked" in str(blocked)


async def test_default_registry_contains_all_manifest_tools(tmp_path: Path) -> None:
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    registry = create_default_tool_registry(preset="full", workspace_dir=tmp_path, skills_dir=skills_root)

    todo = await registry.invoke_async(
        "todo",
        {
            "items": [
                {"id": "read", "text": "Read the file", "status": "completed"},
                {"id": "write", "text": "Write the patch", "status": "in_progress"},
            ]
        },
    )
    assert "write" in str(todo)

    skill = await registry.invoke_async("load_skill", {"name": "missing-skill-for-test"})
    assert "Unknown skill" in str(skill)

    import json

    from power_loop import InputRef
    from power_loop.agent.runtime_store import now_ms
    from power_loop.runtime.store.factory import open_store
    from tests.runtime_fixture import RunningAgent

    from .test_timers import _Scripted, _tool_resp
    store = await open_store(str(tmp_path / "tools.sqlite"), schema="tasks")
    model = _Scripted([_tool_resp("background", "background_run", json.dumps({
        "action": "run", "command": "printf 'background-ok\\n'"}))])
    agent = await RunningAgent(store, model, registry).start()
    try:
        assert (await agent.send("run shell")).status == "completed"
        started = json.loads(next(row.content for row in await store.load_all_messages(agent.target.session_id)
                                 if row.role == "tool" and row.tool_call_id == "background"))
        checked = await agent.runtime.client.wait(InputRef(**started["input_ref"]), actor=agent.actor,
                                                  deadline_ms=now_ms()+10000)
        assert checked.status == "completed" and "background-ok" in checked.final_text
        await agent.drain()
    finally:
        await agent.aclose()
        await store.close()
    registry.invoke("write_file", {"path": "read-state.txt", "content": "tracked"})
    registry.invoke("read_file", {"path": "read-state.txt"})
    assert FILE_READ_STATE



def test_looks_binary_accepts_utf8_cjk_and_flags_real_binary():
    """Regression: read_file must not refuse valid UTF-8 / CJK / emoji text as 'binary'.
    A Chinese file's bytes are mostly >126 (each char is 3 UTF-8 bytes); the old ASCII-ratio
    heuristic wrongly flagged it, so agents couldn't read_file the (Chinese) skill references."""
    from power_loop.tools.default_tools import _looks_binary

    cjk = ("你好，世界！这是一份中文 Markdown。\n# 全局观\n含标点、emoji ✨ 和 JSON 片段。\n").encode("utf-8") * 30
    assert _looks_binary(cjk) is False
    assert _looks_binary("✨🎉📋 全是 emoji 和中文".encode("utf-8") * 50) is False
    assert _looks_binary(b"plain ascii text\nmore\n" * 50) is False
    # Real binary still rejected.
    assert _looks_binary(b"\x00\x01\x02 stuff") is True
    assert _looks_binary(bytes(range(1, 32)) * 200) is True


def test_identical_edit_is_a_no_op_not_an_error(tmp_path: Path) -> None:
    """新旧完全相同 = 这次编辑本来就什么都不做。报错换来的只是「模型重发一遍」，
    而它已经处在想要的状态了——如实说一声就够（真实日志 30 天 10 次）。"""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/same.txt"
    registry.invoke("write_file", {"path": target, "content": "alpha\nbeta\n"})
    registry.invoke("read_file", {"path": target})

    out = str(registry.invoke("edit_file", {"path": target, "old_text": "beta", "new_text": "beta"}))
    assert not out.startswith("Error")
    assert "未改动" in out
    assert (root / "same.txt").read_text() == "alpha\nbeta\n"   # 文件真的没被动


def test_unread_write_edit_and_patch_succeed_without_prior_read(tmp_path: Path) -> None:
    """Unread files can be overwritten, edited, and patched directly without a prior read_file."""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/fresh.txt"
    (root / "fresh.txt").write_text("head line\nANCHOR HERE\ntail line\n", encoding="utf-8")

    # ① Unread edit_file succeeds when old_text matches uniquely
    edited = str(registry.invoke("edit_file", {"path": target, "old_text": "ANCHOR HERE", "new_text": "UPDATED"}))
    assert edited.startswith("Edited ")
    assert (root / "fresh.txt").read_text(encoding="utf-8") == "head line\nUPDATED\ntail line\n"

    # ② Unread apply_patch succeeds when context hunks match uniquely
    FILE_READ_STATE.clear()
    patched = str(
        registry.invoke(
            "apply_patch",
            {
                "path": target,
                "patch": "@@ -1,3 +1,3 @@\n head line\n-UPDATED\n+PATCHED\n tail line",
            },
        )
    )
    assert patched.startswith("Patched ")
    assert (root / "fresh.txt").read_text(encoding="utf-8") == "head line\nPATCHED\ntail line\n"

    # ③ Unread write_file overwrites cleanly by default
    FILE_READ_STATE.clear()
    written = str(registry.invoke("write_file", {"path": target, "content": "brand new\n"}))
    assert "overwritten" in written
    assert (root / "fresh.txt").read_text(encoding="utf-8") == "brand new\n"


def test_stale_edit_goes_through_when_the_anchor_still_matches_uniquely(tmp_path: Path) -> None:
    """When a previously read file changed externally, edit_file succeeds and includes a non-blocking notice."""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/stale.txt"
    (root / "stale.txt").write_text("head\nANCHOR\ntail\n", encoding="utf-8")
    registry.invoke("read_file", {"path": target})

    # 别人动了这个文件的**别处**
    (root / "stale.txt").write_text("head\nANCHOR\nDIFFERENT TAIL\n", encoding="utf-8")
    out = str(registry.invoke("edit_file",
                              {"path": target, "old_text": "ANCHOR", "new_text": "REPLACED"}))
    assert not out.startswith("Error")
    assert "被改动过" in out          # 必须明说：别让它以为手里那份还是最新的
    text = (root / "stale.txt").read_text()
    assert "REPLACED" in text and "DIFFERENT TAIL" in text   # 别人的改动没被覆盖


def test_edit_still_rejects_ambiguous_or_missing_anchor_on_unread_and_stale_files(tmp_path: Path) -> None:
    """Without a read-before-edit gate, exact/unique matching still guards against missing or ambiguous edits."""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/amb.txt"

    # ① Ambiguous anchor -> rejected with location count
    (root / "amb.txt").write_text("A\nX\nA\n", encoding="utf-8")
    out = str(registry.invoke("edit_file", {"path": target, "old_text": "A", "new_text": "B"}))
    assert out.startswith("Error") and "matches 2 locations" in out

    # ② Missing anchor -> rejected with Text not found
    (root / "amb.txt").write_text("totally different\n", encoding="utf-8")
    out = str(registry.invoke("edit_file", {"path": target, "old_text": "A", "new_text": "B"}))
    assert out.startswith("Error") and "Text not found" in out


def test_stale_replace_all_succeeds_with_notice(tmp_path: Path) -> None:
    """replace_all on an externally modified file succeeds and carries the stale notice."""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/ra.txt"
    (root / "ra.txt").write_text("k\n", encoding="utf-8")
    registry.invoke("read_file", {"path": target})
    (root / "ra.txt").write_text("k\nnew line\nk\n", encoding="utf-8")
    out = str(registry.invoke("edit_file",
                              {"path": target, "old_text": "k", "new_text": "K", "replace_all": True}))
    assert out.startswith("Edited ") and "replace_all, 2 replacements" in out
    assert "被改动过" in out
    assert (root / "ra.txt").read_text(encoding="utf-8") == "K\nnew line\nK\n"
