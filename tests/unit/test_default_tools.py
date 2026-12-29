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

    # External modification invalidates the optimistic read stamp.
    (root / "note.txt").write_text("changed outside\n", encoding="utf-8")
    blocked = registry.invoke("write_file", {"path": f"{rel}/note.txt", "content": "overwrite\n"})
    assert "changed since last read" in str(blocked).lower()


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


def test_read_guard_errors_carry_the_current_region(tmp_path: Path) -> None:
    """闸原来只说「去重读一遍再来」——一件事花两轮（read 一轮、重发编辑一轮）。
    真实日志里这两条闸 30 天拦了 70 次 = 70 个白烧的往返。内容就在手边，直接给出来
    就能一轮做完。**守卫不变**：该拦的照样拦，只是把出路一并给了。"""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/guard.txt"
    (root / "guard.txt").write_text("head line\nANCHOR HERE\ntail line\n", encoding="utf-8")

    # ① 从没读过：照样拦，但把现场带上
    never = str(registry.invoke("edit_file",
                                {"path": target, "old_text": "ANCHOR HERE", "new_text": "X"}))
    assert never.startswith("Error") and "has not been read" in never
    assert "ANCHOR HERE" in never and "old_text 仍然命中" in never

    # ② 读过之后被外部改动、且锚点变得有歧义：仍然拦 + 带现场
    #    （锚点仍唯一命中的那一类已在 6.19.0 放行，见 test_stale_edit_goes_through_...）
    registry.invoke("read_file", {"path": target})
    (root / "guard.txt").write_text("head line\nANCHOR HERE\nANCHOR HERE\n", encoding="utf-8")
    stale = str(registry.invoke("edit_file",
                                {"path": target, "old_text": "ANCHOR HERE", "new_text": "X"}))
    assert stale.startswith("Error") and "changed since last read" in stale
    assert "ANCHOR HERE" in stale        # 带回的是**当前**内容，不是它读过的旧版

    # ③ 闸拦下、且锚点在当前文件里根本找不到：退回给文件开头，让它对照着改锚点
    #    （用一个从没读过的新文件——读过之后状态就干净了，走不到闸）
    (root / "other.txt").write_text("some other head\nbody\n", encoding="utf-8")
    gone = str(registry.invoke("edit_file", {"path": f"{rel}/other.txt",
                                             "old_text": "NOT THERE", "new_text": "X"}))
    assert gone.startswith("Error") and "old_text 没命中" in gone
    assert "some other head" in gone


def test_stale_edit_goes_through_when_the_anchor_still_matches_uniquely(tmp_path: Path) -> None:
    """「读过、但文件后来变了」不再一律拦（6.19.0）。

    old_text 在**当前**内容里仍然唯一命中 = 你要替换的那段原文还在原地，这次编辑无歧义。
    真实日志里这条闸 30 天拦了 35 次，每次都要模型重读整份文件再重发（两轮 + 一次整文件回执）。
    """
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


def test_stale_edit_is_still_blocked_when_the_anchor_is_ambiguous_or_gone(tmp_path: Path) -> None:
    """放松只放这一类。命中 0 次或 ≥2 次，才是「依据真的过期了」。"""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/amb.txt"

    # ① 锚点在新内容里出现了两次 → 拦
    (root / "amb.txt").write_text("A\nX\n", encoding="utf-8")
    registry.invoke("read_file", {"path": target})
    (root / "amb.txt").write_text("A\nX\nA\n", encoding="utf-8")
    out = str(registry.invoke("edit_file", {"path": target, "old_text": "A", "new_text": "B"}))
    assert out.startswith("Error") and "changed since last read" in out

    # ② 锚点没了 → 拦
    (root / "amb.txt").write_text("A\n", encoding="utf-8")
    registry.invoke("read_file", {"path": target})
    (root / "amb.txt").write_text("totally different\n", encoding="utf-8")
    out = str(registry.invoke("edit_file", {"path": target, "old_text": "A", "new_text": "B"}))
    assert out.startswith("Error") and "changed since last read" in out


def test_stale_replace_all_is_never_relaxed(tmp_path: Path) -> None:
    """replace_all 要替换的是「每一处」，而文件变了之后那个集合可能已经不同——不放。"""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    target = f"{rel}/ra.txt"
    (root / "ra.txt").write_text("k\n", encoding="utf-8")
    registry.invoke("read_file", {"path": target})
    (root / "ra.txt").write_text("k\nnew line\n", encoding="utf-8")   # 唯一命中，但 replace_all
    out = str(registry.invoke("edit_file",
                              {"path": target, "old_text": "k", "new_text": "K", "replace_all": True}))
    assert out.startswith("Error") and "changed since last read" in out


def test_never_read_is_still_blocked_even_with_a_unique_anchor(tmp_path: Path) -> None:
    """从没读过 = 对这个文件没有任何依据，没得救——唯一命中也不放。"""
    registry = create_default_tool_registry(workspace_dir=tmp_path)
    root = _sandbox(tmp_path)
    rel = root.relative_to(tmp_path).as_posix()
    (root / "fresh.txt").write_text("only once here\n", encoding="utf-8")
    out = str(registry.invoke("edit_file", {"path": f"{rel}/fresh.txt",
                                            "old_text": "only once here", "new_text": "X"}))
    assert out.startswith("Error") and "has not been read" in out
