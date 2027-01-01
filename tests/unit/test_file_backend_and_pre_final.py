from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any

import pytest

from power_loop import (
    AgentLoopConfig,
    AttachmentReader,
    DirEntry,
    ExecutionEnvironment,
    FileStat,
    LLMProviderConfig,
    LLMRequest,
    LLMResponse,
    LLMService,
    LLMStreamChunk,
    LocalFileBackend,
    ModelCapabilities,
    RegistryRuntimeFactory,
    ResolvedFileTarget,
    Runtime,
    RuntimeDescriptor,
    RuntimeEnv,
    TrustedActor,
    create_attachment_ref,
    create_default_tool_registry,
    lexical_resolve_target,
    open_store,
    runtime_env_context,
)
from power_loop._vendor.llm_client.anthropic_factory import AnthropicMessagesLLMService
from power_loop._vendor.llm_client.multimodal import (
    MAX_ATTACHMENT_BYTES,
    prepare_attachment,
    render_message_content,
)
from power_loop.core.agent_context import set_session_id
from power_loop.runtime.env import safe_path
from power_loop.runtime.image_recall import drain_queued_images
from power_loop.tools.default_tools import (
    FILE_READ_STATE,
    run_apply_patch,
    run_edit,
    run_glob,
    run_grep,
    run_load_skill,
    run_read,
    run_view_image,
    run_write,
)

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

VIRTUAL_WS = "/virtual/nonexistent-ws-py-d294"
VIRTUAL_HOME = "/virtual/nonexistent-home-py-d294"
VIRTUAL_SKILLS = "/virtual/nonexistent-skills-py-d294"
VIRTUAL_RO = "/virtual/nonexistent-ro-py-d294"


class MemoryFileBackend:
    """Pure in-memory diskless FileBackend that never touches host filesystem."""

    def __init__(self, *, enable_pushdown: bool = False) -> None:
        self.files: dict[str, tuple[bytes, int, int]] = {}
        self.dirs: set[str] = {"workspace:", "skills:", "readonly:"}
        self.non_regular: set[str] = set()
        self._tick = 1_000_000_000
        self.glob_pushdown_calls = 0
        self.grep_pushdown_calls = 0
        if enable_pushdown:
            self.glob = self._pushdown_glob  # type: ignore[method-assign]
            self.grep = self._pushdown_grep  # type: ignore[method-assign]

    def _key(self, target: ResolvedFileTarget) -> str:
        return f"{target.root_kind}:{target.rel_path}"

    def _next_mtime(self) -> int:
        self._tick += 1_000_000
        return self._tick

    def seed_file(self, root_kind: str, rel_path: str, data: str | bytes) -> None:
        clean = rel_path.strip("/")
        parts = clean.split("/")
        for i in range(1, len(parts)):
            self.dirs.add(f"{root_kind}:{'/'.join(parts[:i])}")
        raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self.files[f"{root_kind}:{clean}"] = (raw, self._next_mtime(), 0o644)

    def seed_non_regular(self, root_kind: str, rel_path: str) -> None:
        self.non_regular.add(f"{root_kind}:{rel_path.strip('/')}")

    def resolve_target(self, raw_path: str, env: RuntimeEnv, access: str = "read") -> ResolvedFileTarget:
        return lexical_resolve_target(raw_path, env, access)  # type: ignore[arg-type]

    def read_bytes(
        self, target: ResolvedFileTarget, *, offset: int = 0, max_bytes: int | None = None
    ) -> bytes:
        entry = self.files.get(self._key(target))
        if entry is None:
            raise FileNotFoundError(target.rel_path)
        data = entry[0][offset:]
        if max_bytes is not None:
            return data[: max(0, max_bytes)]
        return data

    def write_bytes(
        self,
        target: ResolvedFileTarget,
        data: bytes,
        *,
        mode: int | None = None,
        mkdirp: bool = True,
    ) -> None:
        if target.root_kind == "readonly":
            raise PermissionError("read-only target")
        if mkdirp:
            parts = [p for p in target.rel_path.split("/") if p]
            for i in range(1, len(parts)):
                self.dirs.add(f"{target.root_kind}:{'/'.join(parts[:i])}")
        self.files[self._key(target)] = (bytes(data), self._next_mtime(), mode if mode is not None else 0o644)

    def append_bytes(self, target: ResolvedFileTarget, data: bytes, *, mkdirp: bool = True) -> None:
        existing = self.files.get(self._key(target))
        merged = (existing[0] + bytes(data)) if existing is not None else bytes(data)
        self.write_bytes(target, merged, mkdirp=mkdirp)

    def stat(self, target: ResolvedFileTarget) -> FileStat | None:
        k = self._key(target)
        if k in self.non_regular:
            return FileStat(is_file=False, is_dir=False, is_symlink=False, size=0, mtime_ns=self._tick, mode=0o010644)
        f = self.files.get(k)
        if f is not None:
            return FileStat(is_file=True, is_dir=False, is_symlink=False, size=len(f[0]), mtime_ns=f[1], mode=f[2])
        if k in self.dirs:
            return FileStat(is_file=False, is_dir=True, is_symlink=False, size=0, mtime_ns=self._tick, mode=0o755)
        return None

    def lstat(self, target: ResolvedFileTarget) -> FileStat | None:
        return self.stat(target)

    def readdir(self, target: ResolvedFileTarget) -> list[DirEntry]:
        prefix = f"{target.rel_path}/" if target.rel_path else ""
        root_prefix = f"{target.root_kind}:"
        seen: dict[str, DirEntry] = {}
        for k in self.dirs:
            if not k.startswith(root_prefix):
                continue
            rel = k[len(root_prefix) :]
            if not rel or not rel.startswith(prefix):
                continue
            rest = rel[len(prefix) :]
            if not rest or "/" in rest:
                continue
            seen[rest] = DirEntry(name=rest, is_file=False, is_dir=True, is_symlink=False)
        for k in self.files:
            if not k.startswith(root_prefix):
                continue
            rel = k[len(root_prefix) :]
            if not rel.startswith(prefix):
                continue
            rest = rel[len(prefix) :]
            if not rest or "/" in rest:
                continue
            seen[rest] = DirEntry(name=rest, is_file=True, is_dir=False, is_symlink=False)
        return sorted(seen.values(), key=lambda e: e.name)

    def mkdir(self, target: ResolvedFileTarget, *, recursive: bool = True) -> None:
        parts = [p for p in target.rel_path.split("/") if p]
        for i in range(1, len(parts) + 1):
            self.dirs.add(f"{target.root_kind}:{'/'.join(parts[:i])}")

    def rm(self, target: ResolvedFileTarget, *, recursive: bool = False, force: bool = True) -> None:
        k = self._key(target)
        self.files.pop(k, None)
        if recursive:
            pfx = f"{k}/"
            for fk in list(self.files):
                if fk.startswith(pfx):
                    del self.files[fk]
            self.dirs = {dk for dk in self.dirs if dk != k and not dk.startswith(pfx)}
        else:
            self.dirs.discard(k)

    def chmod(self, target: ResolvedFileTarget, mode: int) -> None:
        k = self._key(target)
        if k in self.files:
            data, mtime_ns, _ = self.files[k]
            self.files[k] = (data, mtime_ns, mode)

    def _pushdown_glob(self, base: ResolvedFileTarget, *, pattern: str, limit: int = 100) -> list[str]:
        self.glob_pushdown_calls += 1
        prefix = f"{base.rel_path}/" if base.rel_path else ""
        root_prefix = f"{base.root_kind}:"
        out: list[str] = []
        for k in sorted(self.files):
            if not k.startswith(root_prefix):
                continue
            rel = k[len(root_prefix) :]
            if not rel.startswith(prefix):
                continue
            sub = rel[len(prefix) :]
            if pattern.endswith("*.py") and sub.endswith(".py"):
                out.append(sub)
        return out[:limit]

    def _pushdown_grep(
        self,
        base: ResolvedFileTarget,
        *,
        pattern: str,
        glob: str | None = None,
        case_insensitive: bool = False,
        max_matches: int = 50,
    ) -> list[dict[str, Any]]:
        self.grep_pushdown_calls += 1
        prefix = f"{base.rel_path}/" if base.rel_path else ""
        root_prefix = f"{base.root_kind}:"
        needle = pattern.lower() if case_insensitive else pattern
        hits: list[dict[str, Any]] = []
        for k, (raw, _, _) in sorted(self.files.items()):
            if not k.startswith(root_prefix):
                continue
            rel = k[len(root_prefix) :]
            if not rel.startswith(prefix):
                continue
            sub = rel[len(prefix) :]
            if glob == "*.py" and not sub.endswith(".py"):
                continue
            for idx, line in enumerate(raw.decode("utf-8").splitlines(), 1):
                hay = line.lower() if case_insensitive else line
                if needle in hay:
                    hits.append({"path": sub, "line": idx, "text": line})
        return hits[:max_matches]


def test_diskless_file_backend_full_tool_suite() -> None:
    assert not Path(VIRTUAL_WS).exists()
    assert not Path(VIRTUAL_SKILLS).exists()
    assert not Path(VIRTUAL_RO).exists()

    backend = MemoryFileBackend(enable_pushdown=False)
    backend.seed_file("readonly", "guide.md", "READONLY_GUIDE_LINE\n")
    backend.seed_file(
        "skills",
        "diskless-skill/SKILL.md",
        "---\ndescription: virtual skill\n---\nDISKLESS_SKILL_BODY\n",
    )
    backend.seed_file("workspace", "assets/icon.png", TINY_PNG)
    backend.seed_non_regular("workspace", "assets/trap.png")

    env = RuntimeEnv(
        workspace_dir=Path(VIRTUAL_WS),
        home_dir=Path(VIRTUAL_HOME),
        skills_dir=Path(VIRTUAL_SKILLS),
        read_only_roots=(Path(VIRTUAL_RO),),
        file_backend=backend,
    )

    assert safe_path("src/app.py", "rw", env=env) == Path(f"{VIRTUAL_WS}/src/app.py")
    assert safe_path(f"{VIRTUAL_RO}/guide.md", "r", env=env) == Path(f"{VIRTUAL_RO}/guide.md")
    with pytest.raises(ValueError, match="read-only"):
        safe_path(f"{VIRTUAL_RO}/guide.md", "rw", env=env)
    with pytest.raises(ValueError, match="escapes allowed directories"):
        safe_path("../escape.txt", "r", env=env)

    FILE_READ_STATE.clear()
    with runtime_env_context(env):
        # write_file + read_file + dir listing + binary rejection
        assert "(new file)" in run_write("src/app.py", "x = 1\ny = 2\n")
        assert "     1|x = 1" in run_read("src/app.py")
        assert "f app.py" in run_read("src")
        backend.seed_file("workspace", "raw.bin", b"\x00\x01\x02\x03")
        assert "binary-looking" in run_read("raw.bin")

        # readonly root read ok, write rejected
        assert "READONLY_GUIDE_LINE" in run_read(f"{VIRTUAL_RO}/guide.md")
        assert "read-only" in run_write(f"{VIRTUAL_RO}/guide.md", "hack")

        # edit_file with mtime_ns external-change stale notice
        backend.seed_file("workspace", "src/app.py", "x = 100\ny = 2\n")
        edit_res = run_edit("src/app.py", "y = 2", "y = 20")
        assert "Edited src/app.py (exact, 1 replacement)" in edit_res
        assert "被改动过" in edit_res

        # apply_patch
        patch_res = run_apply_patch("src/app.py", "@@ -1,2 +1,2 @@\n-x = 100\n+x = 200\n y = 20\n")
        assert "Patched src/app.py (1 hunk)" in patch_res
        assert "x = 200" in run_read("src/app.py")

        # walker glob & grep (skipping hidden)
        backend.seed_file("workspace", "src/.secret.py", "hidden = 'NEEDLE'\n")
        backend.seed_file("workspace", "src/other.py", "vis = 'NEEDLE'\n")
        glob_out = run_glob("**/*.py")
        assert "src/app.py" in glob_out
        assert "src/other.py" in glob_out
        assert ".secret.py" not in glob_out
        grep_out = run_grep("NEEDLE")
        assert "src/other.py:1:" in grep_out
        assert ".secret.py" not in grep_out

        # load_skill via FileBackend root_kind="skills"
        skill_out = run_load_skill("diskless-skill")
        assert "DISKLESS_SKILL_BODY" in skill_out
        assert VIRTUAL_SKILLS in skill_out

        # view_image via FileBackend stat + non-regular rejection
        set_session_id("sess_diskless_py")
        try:
            ok_img = run_view_image("assets/icon.png")
            assert "已放到你眼前" in ok_img
            trap_img = run_view_image("assets/trap.png")
            assert "Error:" in trap_img
            durable, _ = drain_queued_images("sess_diskless_py")
            assert len(durable) == 1
            att_blocks = [b for b in durable[0]["content"] if isinstance(b, dict) and b.get("type") == "attachment"]
            assert att_blocks[0]["attachment"]["path"] == f"{VIRTUAL_WS}/assets/icon.png"
        finally:
            set_session_id(None)

    # Pushdown glob/grep + create_default_tool_registry integration
    pushdown = MemoryFileBackend(enable_pushdown=True)
    pushdown.seed_file("workspace", "pkg/mod.py", "TOKEN = 'PUSHDOWN_HIT'\n")
    reg = create_default_tool_registry(
        include=["read_file", "write_file", "glob", "grep"],
        workspace_dir=VIRTUAL_WS,
        file_backend=pushdown,
    )
    assert "pkg/mod.py" in reg.invoke("glob", {"pattern": "**/*.py"})
    assert pushdown.glob_pushdown_calls == 1
    assert "pkg/mod.py:1:" in reg.invoke("grep", {"pattern": "PUSHDOWN_HIT", "include": "*.py"})
    assert pushdown.grep_pushdown_calls == 1

    # Confirm zero host disk directories created
    assert not Path(VIRTUAL_WS).exists()
    assert not Path(VIRTUAL_SKILLS).exists()


def test_diskless_multimodal_attachments_openai_and_anthropic() -> None:
    backend = MemoryFileBackend()
    backend.seed_file("workspace", "shots/pic.png", TINY_PNG)
    backend.seed_file("workspace", "shots/huge.png", b"A" * (MAX_ATTACHMENT_BYTES + 10))
    env = RuntimeEnv(workspace_dir=Path(VIRTUAL_WS), file_backend=backend)
    vision_caps = ModelCapabilities(model="vision-test", supports_image_input=True)
    expected_b64 = base64.b64encode(TINY_PNG).decode("ascii")

    # 1. Implicit lookup via RuntimeEnv.file_backend
    with runtime_env_context(env):
        rendered = render_message_content(
            [
                {"type": "text", "text": "inspect"},
                {
                    "type": "attachment",
                    "attachment": {
                        "path": f"{VIRTUAL_WS}/shots/pic.png",
                        "filename": "pic.png",
                        "mime_type": "image/png",
                        "kind": "image",
                        "ref": "cos://shots/pic.png",
                    },
                },
            ],
            role="user",
            capabilities=vision_caps,
        )
        assert isinstance(rendered, list)
        assert rendered[1]["type"] == "image_url"
        assert rendered[1]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"

        huge = prepare_attachment(
            {
                "path": f"{VIRTUAL_WS}/shots/huge.png",
                "filename": "huge.png",
                "mime_type": "image/png",
                "kind": "image",
                "ref": "cos://shots/huge.png",
            },
            vision_caps,
        )
        assert huge.strategy == "image-unreadable"

    # 2. Explicit attachment_reader through LLMRequest.to_messages + LLMProviderConfig + AnthropicChatService
    def reader(ref: Any) -> bytes | None:
        target = backend.resolve_target(ref.path, env, "read")
        data = backend.read_bytes(target, max_bytes=MAX_ATTACHMENT_BYTES + 1)
        if len(data) > MAX_ATTACHMENT_BYTES:
            raise OSError(f"exceeds {MAX_ATTACHMENT_BYTES}")
        return data

    req = LLMRequest(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "attachment",
                        "attachment": {
                            "path": f"{VIRTUAL_WS}/shots/pic.png",
                            "filename": "pic.png",
                            "mime_type": "image/png",
                            "kind": "image",
                            "ref": "virtual-ref-py",
                        },
                    },
                ],
            }
        ]
    )

    oa_msgs = req.to_messages({"supports_image_input": True}, attachment_reader=reader)
    assert oa_msgs[0]["content"][1]["image_url"]["url"] == f"data:image/png;base64,{expected_b64}"

    prov = LLMProviderConfig(
        base_url="https://mock.anthropic.local",
        api_key="test-key",
        model="claude-3-7-sonnet",
        provider="anthropic",
        capabilities={"supports_image_input": True},
        attachment_reader=reader,
    )
    ant_svc = AnthropicMessagesLLMService(prov.to_anthropic())
    _, ant_msgs = ant_svc._system_and_messages(req)
    img_block = ant_msgs[0]["content"][1]
    assert img_block["type"] == "image"
    assert img_block["source"]["type"] == "base64"
    assert img_block["source"]["media_type"] == "image/png"
    assert img_block["source"]["data"] == expected_b64


class _ScriptedLLM(LLMService):
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self._capabilities = ModelCapabilities()

    @property
    def capabilities(self) -> ModelCapabilities:
        return self._capabilities

    async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
        return self._fn(request)

    def stream(self, request: LLMRequest) -> Any:
        async def _empty() -> Any:
            if False:
                yield LLMStreamChunk()

        return _empty()

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
async def test_execution_environment_on_before_final_ordering_and_failure() -> None:
    actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)

    def _make_desc() -> RuntimeDescriptor:
        return RuntimeDescriptor(
            schema_version=2,
            kind="agent",
            definition_ref="agent@215",
            model_profile_ref=None,
            tool_profile_ref="builtin.none@215",
            hook_profile_ref="builtin.none@215",
            resource_profile_ref="builtin.none@215",
            config={},
            host_context={},
        )

    # Case 1: Normal completion — llm -> on_before_final -> inputs.final:completed -> aclose
    events: list[str] = []
    store = await open_store(":memory:")

    class _ClosingResources:
        async def aclose(self) -> None:
            events.append("aclose")

    async def _before_final_ok() -> None:
        events.append("on_before_final")

    async def _build_ok(desc: Any, ctx: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=_ScriptedLLM(
                lambda req: (events.append("llm"), LLMResponse(raw_text="ok"))[1]
            ),
            tool_registry=None,
            config=AgentLoopConfig(),
            resources=_ClosingResources(),
            on_before_final=_before_final_ok,
        )

    factory = RegistryRuntimeFactory()
    factory.register("agent@215", _build_ok)
    rt = Runtime(store=store, factory=factory, node_id="n_py_obf_ok", timers_enabled=False, recovery_interval_s=None)
    orig_final = rt.worker.inputs.final

    async def _wrapped_final(batch: Any, **kw: Any) -> Any:
        events.append(f"inputs.final:{kw.get('status')}")
        return await orig_final(batch, **kw)

    rt.worker.inputs.final = _wrapped_final  # type: ignore[method-assign]
    await rt.worker.start()
    try:
        target = await rt.open_session(_make_desc(), actor=actor)
        rcpt = await rt.client.send(target, "hello", message_id="m_ok", actor=actor)
        res = await rt.client.wait(rcpt.input_ref, actor=actor, deadline_ms=int(time.time() * 1000) + 5000)
        assert res.status == "completed"
        assert res.final_text == "ok"
        await asyncio.sleep(0.05)
        assert events == ["llm", "on_before_final", "inputs.final:completed", "aclose"]
    finally:
        await rt.aclose()
        await store.close()

    # Case 2: on_before_final raises — MUST NOT commit completed, runs once, surfaces failed, still calls aclose
    events2: list[str] = []
    bf_calls = 0
    store2 = await open_store(":memory:")

    class _ClosingResources2:
        async def aclose(self) -> None:
            events2.append("aclose")

    async def _before_final_fail() -> None:
        nonlocal bf_calls
        bf_calls += 1
        events2.append("on_before_final_throw")
        raise RuntimeError("dehydrate sync failed: lease_rev conflict")

    async def _build_fail(desc: Any, ctx: Any) -> ExecutionEnvironment:
        return ExecutionEnvironment(
            llm=_ScriptedLLM(
                lambda req: (events2.append("llm"), LLMResponse(raw_text="never_commit"))[1]
            ),
            tool_registry=None,
            config=AgentLoopConfig(),
            resources=_ClosingResources2(),
            on_before_final=_before_final_fail,
        )

    factory2 = RegistryRuntimeFactory()
    factory2.register("agent@215", _build_fail)
    rt2 = Runtime(store=store2, factory=factory2, node_id="n_py_obf_fail", timers_enabled=False, recovery_interval_s=None)
    orig_final2 = rt2.worker.inputs.final

    async def _wrapped_final2(batch: Any, **kw: Any) -> Any:
        events2.append(f"inputs.final:{kw.get('status')}")
        return await orig_final2(batch, **kw)

    rt2.worker.inputs.final = _wrapped_final2  # type: ignore[method-assign]
    await rt2.worker.start()
    try:
        target2 = await rt2.open_session(_make_desc(), actor=actor)
        rcpt2 = await rt2.client.send(target2, "hello", message_id="m_fail", actor=actor)
        res2 = await rt2.client.wait(rcpt2.input_ref, actor=actor, deadline_ms=int(time.time() * 1000) + 5000)
        assert res2.status == "failed"
        assert "dehydrate sync failed" in (res2.error or "")
        assert bf_calls == 1
        await asyncio.sleep(0.05)
        assert events2 == ["llm", "on_before_final_throw", "inputs.final:failed", "aclose"]
    finally:
        await rt2.aclose()
        await store2.close()


@pytest.mark.asyncio
async def test_round1_security_and_contract_regressions(tmp_path: Path) -> None:
    # 1. W1-P1-4: AttachmentReader exported at package root
    assert AttachmentReader is not None

    # 2. W1-P0-2: LocalFileBackend + safe_path enforce skills write-deny, standalone skills read, & nesting
    ws_local = tmp_path / "ws"
    home_local = tmp_path / "home"
    home_skills = home_local / "skills"
    standalone_skills = tmp_path / "external_skills"
    ws_local.mkdir()
    home_skills.mkdir(parents=True)
    standalone_skills.mkdir()

    env_home_skills = RuntimeEnv(workspace_dir=ws_local, home_dir=home_local, skills_dir=home_skills)
    local_be = LocalFileBackend()
    assert local_be.resolve_target("@home/skills/a/SKILL.md", env_home_skills, "read").root_kind == "skills"
    with pytest.raises(ValueError, match="skills directory"):
        local_be.resolve_target("@home/skills/a/SKILL.md", env_home_skills, "write")
    with pytest.raises(ValueError, match="skills directory"):
        safe_path("@home/skills/a/SKILL.md", "rw", env=env_home_skills)

    env_ext_skills = RuntimeEnv(workspace_dir=ws_local, skills_dir=standalone_skills)
    assert local_be.resolve_target(str(standalone_skills / "s1/SKILL.md"), env_ext_skills, "read").root_kind == "skills"
    with pytest.raises(ValueError, match="skills directory"):
        local_be.resolve_target(str(standalone_skills / "s1/SKILL.md"), env_ext_skills, "write")

    # 3. W1-P1-1: NUL byte & POSIX backslash rejection
    with pytest.raises(ValueError, match="NUL"):
        lexical_resolve_target("foo\x00bar", env_home_skills, "read")
    with pytest.raises(ValueError, match="backslash"):
        lexical_resolve_target("sub\\bar", env_home_skills, "read")
    with pytest.raises(ValueError, match="backslash"):
        local_be.resolve_target("sub\\bar", env_home_skills, "read")

    # 4. W1-P1-3: LocalFileBackend.read_bytes truncates cleanly (does not throw); caller +1 catches oversize; walk cap
    big_file = ws_local / "ten.txt"
    big_file.write_bytes(b"0123456789")
    t_big = local_be.resolve_target("ten.txt", env_home_skills, "read")
    assert local_be.read_bytes(t_big, max_bytes=4) == b"0123"

    from power_loop.tools.default_tools import _remote_walk_files

    cap_backend = MemoryFileBackend()
    for idx in range(20):
        cap_backend.seed_file("workspace", f"f{idx:02d}.txt", "x")
    walked = _remote_walk_files(
        cap_backend,
        ResolvedFileTarget(root_kind="workspace", root_path=VIRTUAL_WS, rel_path=""),
        include_hidden=False,
        max_entries=5,
    )
    assert len(walked) <= 5

    # 5. P2-3 & P2-4: @workspace attachment ref preserved; run_write reports UTF-8 bytes
    assert create_attachment_ref("@workspace/a/b.png")["path"] == "@workspace/a/b.png"
    env_remote = RuntimeEnv(workspace_dir=Path(VIRTUAL_WS), file_backend=cap_backend)
    with runtime_env_context(env_remote):
        w_res = run_write("cjk.txt", "你好")
        assert "Wrote 6 bytes" in w_res

    # 6. W1-P0-3: ownership.lost before on_before_final -> skip on_before_final and skip inputs.final!
    actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
    store = await open_store(":memory:")
    bf_calls = 0
    final_calls = 0
    worker_holder: list[Any] = []
    sid_holder: list[str] = []

    async def _bf() -> None:
        nonlocal bf_calls
        bf_calls += 1

    async def _build_lost(desc: Any, ctx: Any) -> ExecutionEnvironment:
        def _llm_fn(req: Any) -> LLMResponse:
            active_ctx = worker_holder[0]._active.get(sid_holder[0])
            if active_ctx is not None and active_ctx.ownership is not None:
                active_ctx.ownership.lose()
            return LLMResponse(raw_text="stale")

        return ExecutionEnvironment(
            llm=_ScriptedLLM(_llm_fn),
            tool_registry=None,
            config=AgentLoopConfig(),
            on_before_final=_bf,
        )

    factory = RegistryRuntimeFactory()
    factory.register("agent@215", _build_lost)
    rt = Runtime(store=store, factory=factory, node_id="n_py_lost", timers_enabled=False, recovery_interval_s=None)
    worker_holder.append(rt.worker)
    orig_final = rt.worker.inputs.final

    async def _count_final(batch: Any, **kw: Any) -> Any:
        nonlocal final_calls
        final_calls += 1
        return await orig_final(batch, **kw)

    rt.worker.inputs.final = _count_final  # type: ignore[method-assign]
    await rt.worker.start()
    try:
        desc = RuntimeDescriptor(
            schema_version=2,
            kind="agent",
            definition_ref="agent@215",
            model_profile_ref=None,
            tool_profile_ref="builtin.none@215",
            hook_profile_ref="builtin.none@215",
            resource_profile_ref="builtin.none@215",
            config={},
            host_context={},
        )
        target = await rt.open_session(desc, actor=actor)
        sid_holder.append(target.session_id)
        await rt.client.send(target, "race lease loss", message_id="m_py_lost", actor=actor)
        await asyncio.sleep(0.15)
        assert bf_calls == 0
        assert final_calls == 0
    finally:
        await rt.aclose()
        await store.close()
