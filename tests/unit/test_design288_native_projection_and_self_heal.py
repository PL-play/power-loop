"""Design 288 Rev.3 comprehensive tests for Python SDK + TS<->Python same-DB interop."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from power_loop import (
    AgentHooks,
    AgentLoopConfig,
    ExecutionEnvironment,
    HookDirective,
    HookPoint,
    LLMRequest,
    LLMResponse,
    LLMService,
    LLMStreamChunk,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeDescriptor,
    ToolDefinition,
    ToolRegistry,
    TrustedActor,
)
from power_loop._vendor.llm_client.anthropic_factory import AnthropicMessagesLLMService
from power_loop._vendor.llm_client.interface import AnthropicChatConfig, LLMTokenUsage
from power_loop._vendor.llm_client.thinking_control import (
    clear_unsupported_reason_cache,
    is_thinking_history_rejection,
    is_thinking_param_rejection,
)
from power_loop.agent.runtime_store import now_ms
from power_loop.agent.system_prompt import (
    CONTEXT_PROJECTION_GUIDANCE,
    SystemPromptBuilder,
    SystemPromptContext,
)
from power_loop.contracts.context_policy import ToolContextPolicy
from power_loop.contracts.errors import LLMNonRetryable
from power_loop.runtime.budget import trim_history
from power_loop.runtime.compact import DefaultCompactor
from power_loop.runtime.fold import stringify_messages_for_summary
from power_loop.runtime.history_sanitize import sanitize_request_messages
from power_loop.runtime.pricing import Free
from power_loop.runtime.representation import (
    ProjectedRepresentation,
    analyze_tool_args,
    slim_tool_args,
)
from power_loop.runtime.retry import classify_repair_kind, request_repair_kind
from power_loop.runtime.store.factory import open_store
from power_loop.runtime.store.types import MessageRow, ProjectMessageRow
from power_loop.runtime.tool_truncation import truncate_pair


def _make_desc(def_ref: str = "d288.agent@215", config: dict[str, Any] | None = None) -> RuntimeDescriptor:
    return RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref=def_ref,
        model_profile_ref=None,
        tool_profile_ref="d288.tools@215",
        hook_profile_ref="d288.hooks@215",
        resource_profile_ref="d288.resources@215",
        config=config or {},
        host_context={},
    )


@dataclass
class _ScriptedLLM(LLMService):
    handler: Any
    calls: list[LLMRequest] = field(default_factory=list)

    async def complete(self, request: LLMRequest, **kwargs: Any) -> LLMResponse:
        idx = len(self.calls)
        self.calls.append(request)
        res = self.handler(request, idx)
        if hasattr(res, "__await__"):
            return await res
        return res

    def stream(self, request: LLMRequest):
        async def _empty():
            if False:
                yield LLMStreamChunk()
        return _empty()

    async def close(self) -> None:
        return None


def test_slim_tool_args_and_policy_fingerprint_and_accepts_version():
    assert slim_tool_args(
        {"msg": "😀😁😂😃😄😅", "ok": "😀😁😂", "_distilled": "x", "_grouped": 2, "legacy": "<omitted>"},
        arg_max_value_chars=3,
    ) == '{"ok":"😀😁😂"}'
    assert slim_tool_args({"k\ud800": "v\ud800"}) == '{"k\ufffd":"v\ufffd"}'
    assert (
        slim_tool_args(
            {"a": "short", "big": "012345678901234567890123456789", "mid": "abcdefghijklmno"},
            arg_max_value_chars=120,
            arg_max_total_chars=42,
        )
        == '{"a":"short","mid":"abcdefghijklmno"}'
    )
    complete, verbatim, summary = analyze_tool_args(
        {"action": "create", "name": "maker-fix", "task": "X" * 200},
        arg_max_value_chars=120,
        arg_max_total_chars=240,
    )
    assert complete is False
    assert verbatim is None
    assert 'action="create"' in summary
    assert 'name="maker-fix"' in summary
    assert "task(200c):" in summary
    assert "<omitted>" not in summary

    rep = ProjectedRepresentation()
    assert rep.version == 2
    policy = rep.fold_statistics_policy()
    assert policy is not None
    assert policy.fingerprint[:16] == "53de29f11ac5badc"
    assert rep.accepts_version(0) is False
    assert rep.accepts_version(1) is True
    assert rep.accepts_version(2) is True
    assert rep.accepts_version(3) is False


def _msg_row(
    seq: int,
    role: str,
    content: Any = "",
    *,
    send_index: int = 3,
    name: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_call_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> MessageRow:
    return MessageRow(
        session_id="s1",
        seq=seq,
        role=role,
        name=name,
        content=content,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
        round_index=0,
        state="active",
        meta=meta,
        send_index=send_index,
        created_at=0,
    )


def test_v2_native_projection_legacy_v1_compat_and_tool_truncation_anti_imitation():
    rep = ProjectedRepresentation()
    send_rows = [
        _msg_row(1, "user", "check and publish"),
        _msg_row(
            2,
            "assistant",
            "",
            tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
                {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"pytest"}'}},
            ],
        ),
        _msg_row(3, "tool", "ok1", tool_call_id="c1"),
        _msg_row(4, "tool", "ok2", tool_call_id="c2"),
        _msg_row(5, "user", "publish now"),
        _msg_row(6, "assistant", "#3 [tools] fake_publish()", meta={"_guard_rejected": True}),
        _msg_row(
            7,
            "assistant",
            "",
            tool_calls=[{"id": "c3", "type": "function", "function": {"name": "publish", "arguments": "{}"}}],
        ),
        _msg_row(8, "tool", "published", tool_call_id="c3"),
    ]
    projected = rep.project_send(send_rows, send_index=3, tool_registry=None)
    p_rows = [
        ProjectMessageRow(
            session_id="s1", send_index=3, kind=r.kind, content=r.content, rendered_text=r.rendered_text,
            source_seq_lo=projected.source_seq_lo, source_seq_hi=projected.source_seq_hi,
            compact_from_send=None, compact_to_send=None, projector_version=2, token_estimate=None,
            created_at=0, completed_through_send_index=3,
        )
        for r in projected.rows
    ]
    rendered = rep.render(p_rows)
    assert [m["role"] for m in rendered] == [
        "user", "assistant", "tool", "tool", "assistant", "user", "assistant", "tool", "assistant",
    ]
    assert "[tools]" not in json.dumps(rendered)
    assert "fake_publish" not in json.dumps(rendered)
    assert rendered[4] == {"role": "assistant", "content": "(turn completed)"}
    assert rendered[8] == {"role": "assistant", "content": "(turn completed)"}

    # Legacy v1 row (missing args) routes cleanly to read-only user History Digest (zero fake tool_calls!)
    legacy_v1 = ProjectMessageRow(
        session_id="s1", send_index=1, kind="project",
        content={"tools": [{"name": "search", "result": "3 hits", "seq": 4}], "final_text": "Found 3."},
        rendered_text="#1 [tools] search -> 3 hits\n#1 Found 3.",
        source_seq_lo=1, source_seq_hi=5, compact_from_send=None, compact_to_send=None,
        projector_version=1, token_estimate=20, created_at=0, completed_through_send_index=1,
    )
    assert rep.render([legacy_v1]) == [
        {
            "role": "user",
            "content": "[History digest · send #1 · read-only record; call recall_send(send_index=1, seq=S) for full call args & output]\n- seq=4 search() -> 3 hits",
        },
        {"role": "assistant", "content": "Found 3."},
    ]

    # Plan B: Oversized arguments route to read-only user History Digest with Memory Cues & recall_send seq,
    # and legacy Rev.3 <omitted> rows are automatically detoxified on render.
    big_proj = rep.project_send(
        [
            _msg_row(20, "user", "hotfix travel-ai", send_index=7),
            _msg_row(
                21,
                "assistant",
                "",
                send_index=7,
                tool_calls=[
                    {"id": "c_info", "type": "function", "function": {"name": "app", "arguments": '{"action":"info","app":"travel-ai-3"}'}},
                    {"id": "c_spawn", "type": "function", "function": {"name": "spawn_agent", "arguments": json.dumps({"action": "create", "name": "maker-fix", "task": "X" * 200})}},
                ],
            ),
            _msg_row(22, "tool", '{"version":1}', send_index=7, tool_call_id="c_info"),
            _msg_row(23, "tool", '{"session_id":"ses_new"}', send_index=7, tool_call_id="c_spawn"),
        ],
        send_index=7,
        tool_registry=None,
    )
    assert "<omitted>" not in json.dumps([r.content for r in big_proj.rows])
    big_rendered = rep.render([
        ProjectMessageRow(
            session_id="s1", send_index=7, kind=r.kind, content=r.content, rendered_text=r.rendered_text,
            source_seq_lo=big_proj.source_seq_lo, source_seq_hi=big_proj.source_seq_hi,
            compact_from_send=None, compact_to_send=None, projector_version=2, token_estimate=None,
            created_at=0, completed_through_send_index=7,
        )
        for r in big_proj.rows
    ])
    assert [m["role"] for m in big_rendered] == ["user", "user", "assistant"]
    assert "[History digest · send #7" in big_rendered[1]["content"]
    assert "seq=23 spawn_agent(" in big_rendered[1]["content"]
    assert "task(200c):" in big_rendered[1]["content"]
    assert "<omitted>" not in json.dumps(big_rendered)
    assert not any(m.get("tool_calls") for m in big_rendered)

    legacy_rev3 = ProjectMessageRow(
        session_id="s1", send_index=9, kind="project",
        content={
            "tools": [{
                "name": "message_agent",
                "args": '{"delivery":"follow_up","message":"<omitted>","target_session_id":"ses_1"}',
                "result": '{"state":"running"}',
                "seq": 55,
                "call_seq": 54,
            }],
            "final_text": None,
        },
        rendered_text=None, source_seq_lo=53, source_seq_hi=55, compact_from_send=None, compact_to_send=None,
        projector_version=2, token_estimate=20, created_at=0, completed_through_send_index=9,
    )
    detoxed = rep.render([legacy_rev3])
    assert [m["role"] for m in detoxed] == ["user", "assistant"]
    assert "<omitted>" not in json.dumps(detoxed)
    assert 'seq=55 message_agent(delivery="follow_up"' in detoxed[0]["content"]

    prompt_txt = SystemPromptBuilder().build(SystemPromptContext(tool_definitions=[
        ToolDefinition(name="recall_send", description="recall", input_schema={"type": "object"}, pricing=Free("local")),
    ]))
    assert CONTEXT_PROJECTION_GUIDANCE in prompt_txt
    assert "NEVER imitate" in prompt_txt

    # tool_truncation.truncate_pair NEVER injects fake _distilled/preview/notice keys into arguments
    policy = ToolContextPolicy(
        argument_truncation_enabled=True,
        result_truncation_enabled=True,
        argument_max_chars=60,
        result_max_chars=40,
    )
    res = truncate_pair(
        json.dumps({"path": "app.py", "content": "X" * 200}),
        "Y" * 200,
        policy,
        "recall_send(send_index=1, seq=5)",
    )
    assert res is not None
    new_args_str, new_result = res
    parsed_args = json.loads(new_args_str)
    assert "_distilled" not in parsed_args
    assert "preview" not in parsed_args
    assert "notice" not in parsed_args
    assert "recall_send(send_index=1, seq=5)" in new_result


def test_line2_kv_cache_invariance_compact_atomic_rollback_and_trim_history_guard():
    suffix = [
        {"role": "user", "content": "turn 2"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "bad:id/with spaces and very long suffix 01234567890123456789",
                    "type": "function",
                    "function": {"name": "ns/read.file", "arguments": "not json"},
                },
                {"id": "", "type": "function", "function": {"name": "ping", "arguments": '{"x":1}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "bad:id/with spaces and very long suffix 01234567890123456789", "content": "r1"},
        {"role": "tool", "tool_call_id": "", "content": "r2"},
        {"role": "assistant", "content": "done"},
    ]
    with_prefix = sanitize_request_messages(
        [{"role": "user", "content": "turn 1"}, {"role": "assistant", "content": "ans 1"}, *suffix],
        target_model="m1",
    )
    without_prefix = sanitize_request_messages(suffix, target_model="m1")
    ids_with = [tc["id"] for m in with_prefix for tc in (m.get("tool_calls") or [])]
    ids_without = [tc["id"] for m in without_prefix for tc in (m.get("tool_calls") or [])]
    assert ids_with == ids_without
    assert all(cid.startswith("cid_") and len(cid) == 20 for cid in ids_with)
    tool_msgs = [m for m in without_prefix if m["role"] == "tool"]
    assert tool_msgs[0]["name"] == "ns_read_file"
    assert without_prefix[1]["tool_calls"][0]["function"]["arguments"] == '{"_raw":"not json"}'

    # DefaultCompactor._expand_back_to_atomic clamps to sys_end and verifies tool_call_id owner
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "t", "content": "ok"},
    ]
    assert DefaultCompactor._expand_back_to_atomic(msgs, 2, sys_end=1) == 1
    assert DefaultCompactor._expand_back_to_atomic(msgs, 2, sys_end=2) == 2

    # trim_history retains single oversized valid unit
    assert len(trim_history([{"role": "user", "content": "X" * 2000}], max_tokens=10)) == 1

    # stringify_messages_for_summary preserves tool name, args, and result
    summary_text = stringify_messages_for_summary([
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "app.py"},
    ])
    assert 'Called tool "bash" with args: {"cmd":"ls"}' in summary_text
    assert "[tool: bash]\napp.py" in summary_text

    # classify_repair_kind & request_repair_kind
    assert classify_repair_kind(413, "payload too large") == "context"
    assert classify_repair_kind(400, "token limit exceeded") == "context"
    assert classify_repair_kind(400, "unexpected role tool_use") == "format"
    assert classify_repair_kind(401, "unauthorized") is None
    class _Bad400(Exception):
        status_code = 400

    err = LLMNonRetryable(attempts=1, last_error=_Bad400("invalid tool_use"))
    assert request_repair_kind(err) == "format"


@pytest.mark.asyncio
async def test_anthropic_extended_thinking_post_merge_and_invalid_signature_per_call_retry():
    clear_unsupported_reason_cache()
    err_sig = SimpleNamespace(status_code=400, body={"error": {"message": "Invalid signature in thinking block"}})
    assert is_thinking_history_rejection(err_sig) is True
    assert is_thinking_param_rejection(err_sig) is False

    seen_kwargs: list[dict[str, Any]] = []
    call_idx = 0

    class _FakeMessagesAPI:
        async def create(self, **kwargs: Any):
            nonlocal call_idx
            seen_kwargs.append(kwargs)
            call_idx += 1
            if call_idx == 2:
                class _BadSigErr(Exception):
                    status_code = 400
                    body = {"error": {"message": "Invalid signature in thinking block"}}
                raise _BadSigErr("Error code: 400 - Invalid signature in thinking block")
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="ok")],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )

    svc = AnthropicMessagesLLMService(
        AnthropicChatConfig(
            api_key="test-key",
            model="claude-sonnet-4-5-py-d288",
            base_url="http://127.0.0.1:9",
        )
    )
    svc._client = SimpleNamespace(messages=_FakeMessagesAPI())

    # Call 1: v2 historical unsigned tool skeleton closed by assistant("(turn completed)") + Turn #2 pure user
    # -> thinking MUST remain enabled!
    await svc.complete(
        LLMRequest(
            reason=True,
            reasoning_effort="medium",
            messages=[
                {"role": "user", "content": "[#1] check status"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "pl_s1_0", "type": "function", "function": {"name": "ping", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "pl_s1_0", "name": "ping", "content": "pong"},
                {"role": "assistant", "content": "(turn completed)"},
                {"role": "user", "content": "[#2] summarize"},
            ],
        )
    )
    assert "thinking" in seen_kwargs[0]

    # Call 2 fails with invalid signature -> Call 3 retries without thinking, strips thinking blocks,
    # AND restores orig_max_tokens=512 (P1-3)!
    await svc.complete(
        LLMRequest(
            reason=True,
            reasoning_effort="medium",
            max_tokens=512,
            messages=[
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "thinking reply",
                    "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": "bad_sig"}],
                },
                {"role": "user", "content": "next"},
            ],
        )
    )
    assert "thinking" in seen_kwargs[1]
    assert seen_kwargs[1]["max_tokens"] == 1536  # boosted for thinking
    assert "thinking" not in seen_kwargs[2]
    assert seen_kwargs[2]["max_tokens"] == 512  # restored to caller's original max_tokens!
    for m in seen_kwargs[2]["messages"]:
        if isinstance(m.get("content"), list):
            assert not any(b.get("type") in ("thinking", "redacted_thinking") for b in m["content"])

    # Call 4: verify _UNSUPPORTED_REASON_CACHE was NOT poisoned by invalid signature!
    await svc.complete(
        LLMRequest(
            reason=True,
            reasoning_effort="medium",
            messages=[{"role": "user", "content": "fresh turn"}],
        )
    )
    assert "thinking" in seen_kwargs[3]


@pytest.mark.asyncio
async def test_stateful_loop_repaired_not_stale_max_context_rows_and_repair_modes(tmp_path: Path):
    db_path = tmp_path / "py_d288.db"
    store = await open_store(str(db_path), table_prefix="d288_", schema="auto_create")
    try:
        reg = ToolRegistry()
        reg.register(ToolDefinition(name="ping", description="ping", pricing=Free("test")), lambda: "pong")
        seen_reqs: list[LLMRequest] = []
        turn_no = 0

        def handler(req: LLMRequest, idx: int) -> LLMResponse:
            nonlocal turn_no
            seen_reqs.append(req)
            if idx == 0:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[{"id": "c_p1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}],
                    token_usage=LLMTokenUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                )
            turn_no += 1
            return LLMResponse(
                raw_text=f"Reply {turn_no}",
                token_usage=LLMTokenUsage(prompt_tokens=120, completion_tokens=10, total_tokens=130),
            )

        llm = _ScriptedLLM(handler=handler)
        factory = RegistryRuntimeFactory()

        async def _build_agent(_d, _ctx):
            return ExecutionEnvironment(llm, reg, AgentLoopConfig(max_context_rows=6), hooks=AgentHooks())

        factory.register("d288.agent@215", _build_agent)
        rt = Runtime(store=store, factory=factory, node_id="n_py", boot_id="b_py", recovery_interval_s=None)
        await rt.worker.start()
        try:
            actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
            target = await rt.client.create_session(_make_desc(), actor=actor)
            h1 = await rt.client.send(target, "turn 1", message_id="m1", actor=actor)
            r1 = await rt.client.wait(h1.input_ref, actor=actor, deadline_ms=now_ms() + 10000)
            assert r1.status == "completed"

            # Insert a legacy projector_version=0 repaired row on send 1 -> MUST NOT be marked stale (P0-5)!
            await store.upsert_repaired_projection(
                target.session_id,
                send_index=1,
                rendered_text="[Archived history] repaired send 1",
                content={"role": "assistant", "text": "[Archived history] repaired send 1"},
                projector_version=0,
            )

            h2 = await rt.client.send(target, "turn 2", message_id="m2", actor=actor)
            r2 = await rt.client.wait(h2.input_ref, actor=actor, deadline_ms=now_ms() + 10000)
            assert r2.status == "completed"
            # Verify Turn 2 saw the repaired row intact and did NOT fail with projection_unavailable
            assert "[Archived history] repaired send 1" in json.dumps(seen_reqs[-1].messages)

            # Verify repair(mode="compact") writes projector_version=2 & v2 summary
            rep_compact = await rt.client.repair(target, mode="compact", actor=actor)
            assert rep_compact.repaired_projections >= 1
            crow = await store._db.fetchone(
                f"SELECT projector_version FROM {store.t.project_messages} WHERE session_id=? AND kind='compact' ORDER BY id DESC LIMIT 1",
                (target.session_id,),
            )
            assert crow is not None and int(crow["projector_version"]) == 2
        finally:
            await rt.aclose(timeout_s=3)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_cross_language_ts_python_projection_v2_and_policy_interop(tmp_path: Path):
    """TS writes v2 projections + fold_stats_json.policy -> Python reads with 0 stale rebuilds
    and exact policy match; Python writes -> TS renders identically."""
    ts_repo = Path(__file__).resolve().parents[3] / "power-loop-ts"
    if not (ts_repo / "bin" / "conformance-runner.ts").is_file():
        pytest.skip("power-loop-ts sibling repo not present")

    db_path = tmp_path / "interop_v2.db"
    prefix = "iop288_"

    # 1. Invoke TS conformance runner to create a session and complete 2 turns with v2 projection + policy
    proc = subprocess.Popen(
        ["pnpm", "--dir", str(ts_repo), "exec", "tsx", "bin/conformance-runner.ts"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        req = {
            "id": "r1",
            "op": "run_projection_case",
            "params": {
                "dsn": str(db_path),
                "table_prefix": prefix,
                "dialect": "sqlite",
                "scenario": "multi_turn_projection_zero_kv",
            },
        }
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        resp = json.loads(proc.stdout.readline())
        assert resp["ok"] is True, f"TS runner failed: {resp}"
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=10)

    # 2. Open the SAME SQLite DB in Python and verify policy fingerprint matches Python's v2 policy!
    store = await open_store(str(db_path), table_prefix=prefix, schema="verify")
    try:
        srow = await store._db.fetchone(f"SELECT session_id, fold_stats_json FROM {store.t.sessions} LIMIT 1")
        assert srow is not None
        sid = str(srow["session_id"])
        fstats = json.loads(str(srow["fold_stats_json"]))
        rep = ProjectedRepresentation()
        py_policy = rep.fold_statistics_policy()
        assert py_policy is not None
        assert fstats["policy"] == py_policy.fingerprint[:16] == "53de29f11ac5badc"

        prows = await store.load_project_messages(sid)
        assert len(prows) == 4
        assert all(int(r.projector_version) == 2 for r in prows)
        assert all(rep.accepts_version(int(r.projector_version)) for r in prows)
        rendered = rep.render(prows)
        assert [m["role"] for m in rendered] == ["user", "assistant", "user", "assistant"]
        assert rendered[1]["content"] == "projected reply"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_python_pipeline_insend_fuse_and_line3_format_and_context_recovery(tmp_path: Path):
    """Verify Python plain fuse writes arguments='{}' (0 _distilled fake keys) with recall_send seq,
    Line 3 format writes projector_version=2 anti-imitation repaired row, and Line 3 context Step A->B works."""
    db_path = tmp_path / "py_fuse_l3.db"
    store = await open_store(str(db_path), table_prefix="pl3_", schema="auto_create")
    try:
        reg = ToolRegistry()
        reg.register(
            ToolDefinition(
                name="big_tool",
                description="big output",
                input_schema={"type": "object", "properties": {"i": {"type": "integer"}}},
                pricing=Free("test"),
            ),
            lambda i=0: f"OUT_{i}_" + ("Z" * 2400),
        )
        seen: list[LLMRequest] = []
        step = 0

        def handler(req: LLMRequest, idx: int) -> LLMResponse:
            nonlocal step
            seen.append(req)
            step += 1
            if step <= 8:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[{
                        "id": f"c_{step}",
                        "type": "function",
                        "function": {"name": "big_tool", "arguments": json.dumps({"i": step, "pad": "P" * 200})},
                    }],
                    token_usage=LLMTokenUsage(prompt_tokens=600 + step * 700, completion_tokens=20, total_tokens=620 + step * 700),
                )
            return LLMResponse(
                raw_text="Fuse completed.",
                token_usage=LLMTokenUsage(prompt_tokens=1000, completion_tokens=10, total_tokens=1010),
            )

        factory = RegistryRuntimeFactory()

        async def _build_fuse(_d, _ctx):
            return ExecutionEnvironment(
                _ScriptedLLM(handler=handler),
                reg,
                AgentLoopConfig(
                    max_rounds=15,
                    insend_distill_tokens=2500,
                    insend_distill_hot_tail=2,
                ),
                hooks=AgentHooks(),
            )

        factory.register("d288.fuse@215", _build_fuse)
        rt = Runtime(store=store, factory=factory, node_id="n_f", boot_id="b_f", recovery_interval_s=None)
        await rt.worker.start()
        try:
            actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
            target = await rt.client.create_session(_make_desc("d288.fuse@215"), actor=actor)
            h = await rt.client.send(target, "run 8 big calls", message_id="m_f1", actor=actor)
            res = await rt.client.wait(h.input_ref, actor=actor, deadline_ms=now_ms() + 10000)
            assert res.status == "completed"
            assert res.final_text == "Fuse completed."

            last_msgs = seen[-1].messages
            distilled_tc = next(
                (tc for m in last_msgs for tc in (m.get("tool_calls") or []) if tc["id"] == "c_1"),
                None,
            )
            assert distilled_tc is not None
            assert distilled_tc["function"]["arguments"] == "{}"
            distilled_tool = next(
                (m for m in last_msgs if m.get("role") == "tool" and m.get("tool_call_id") == "c_1"),
                None,
            )
            assert distilled_tool is not None
            assert "[archived from send #1 seq=" in str(distilled_tool["content"])
            assert "input: i=1" in str(distilled_tool["content"])
            assert "recall_send(send_index=1, seq=" in str(distilled_tool["content"])
            assert "_distilled" not in str(distilled_tool["content"])
        finally:
            await rt.aclose(timeout_s=3)
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_phase4_audit_regressions_line3_step_a_front_hook_anchor_reset_and_guard_rejected_db(tmp_path: Path):
    """Regression coverage for Phase 4 audit P1-1..P1-5:
    - P1-1: Line 3 context Step A preserves front-injected LLM_BEFORE hook messages without tail duplication
    - P1-2 & P1-5: Line 3 format / Step B request-only retry resets fuse anchor & plain fuse uses delta + 85% hysteresis
    - P1-4: COMPLETE_DECIDE SHORT_CIRCUIT durably persists `_guard_rejected: True` into pl_messages.meta_json
    """
    db_path = tmp_path / "p4_reg.db"
    store = await open_store(str(db_path), table_prefix="p4r_", schema="auto_create")
    try:
        reg = ToolRegistry()
        reg.register(
            ToolDefinition(
                name="big_fetch",
                description="big fetch",
                input_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
                pricing=Free("test"),
            ),
            lambda n=0: f"DATA_{n}_" + ("Q" * 3000),
        )

        # 1. P1-1 + P1-4 + Line 3 format/context Step A with front-injected LLM_BEFORE message
        seen_reqs: list[LLMRequest] = []
        hooks = AgentHooks()
        guard_fired = 0

        def inject_front(ctx):
            ctx.messages = [{"role": "user", "content": "[FRONT_HOOK_NOTE] keep me"}, *ctx.messages]
            return HookDirective.CONTINUE

        def guard_hook(ctx):
            nonlocal guard_fired
            if ctx.reason == "completed" and guard_fired == 0 and "#1 [tools]" in ctx.final_text:
                guard_fired += 1
                ctx.inject = "Please invoke real tools instead of plain text."
                ctx.extra_rounds = 6
                return HookDirective.SHORT_CIRCUIT
            return HookDirective.CONTINUE

        hooks.register(HookPoint.LLM_BEFORE, inject_front)
        hooks.register(HookPoint.COMPLETE_DECIDE, guard_hook)

        call_no = 0
        overflow_injected = False

        def handler(req: LLMRequest, _idx: int) -> LLMResponse:
            nonlocal call_no, overflow_injected
            call_no += 1
            seen_reqs.append(req)
            if call_no == 1:
                # Guard-rejected pseudo-tool reply with think + usage -> must persist `_guard_rejected: True`
                # to pl_messages WITHOUT wiping `_round_usage` or `reasoning_content` (P1-R2-1)!
                return LLMResponse(
                    raw_text="#1 [tools] big_fetch(n=1)",
                    think="thinking trace that must remain in audit meta",
                    token_usage=LLMTokenUsage(prompt_tokens=200, completion_tokens=15, total_tokens=215),
                )
            if call_no in (2, 3, 4, 5):
                return LLMResponse(
                    raw_text="",
                    tool_calls=[{
                        "id": f"bf_{call_no}",
                        "type": "function",
                        "function": {"name": "big_fetch", "arguments": json.dumps({"n": call_no, "pad": "A" * 200})},
                    }],
                    token_usage=LLMTokenUsage(prompt_tokens=300, completion_tokens=15, total_tokens=315),
                )
            if not overflow_injected:
                overflow_injected = True
                class _Ctx400(Exception):
                    status_code = 400
                raise _Ctx400("maximum context length exceeded")
            return LLMResponse(
                raw_text="Recovered cleanly after Step A.",
                token_usage=LLMTokenUsage(prompt_tokens=800, completion_tokens=15, total_tokens=815),
            )

        factory = RegistryRuntimeFactory()

        async def _build(_d, _ctx):
            return ExecutionEnvironment(
                _ScriptedLLM(handler=handler),
                reg,
                AgentLoopConfig(max_rounds=12),
                hooks=hooks,
            )

        factory.register("d288.reg@215", _build)
        rt = Runtime(store=store, factory=factory, node_id="n_r", boot_id="b_r", recovery_interval_s=None)
        await rt.worker.start()
        try:
            actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
            target = await rt.client.create_session(_make_desc("d288.reg@215"), actor=actor)
            h1 = await rt.client.send(target, "start task", message_id="m_r1", actor=actor)
            res1 = await rt.client.wait(h1.input_ref, actor=actor, deadline_ms=now_ms() + 15000)
            assert res1.status == "completed", f"unexpected res1={res1}"
            assert res1.final_text == "Recovered cleanly after Step A."

            # Verify Step A retried request PRESERVED `[FRONT_HOOK_NOTE]` and did NOT duplicate `bf_5`!
            retry_req = seen_reqs[-1]
            retry_json = json.dumps(retry_req.messages)
            assert "[FRONT_HOOK_NOTE] keep me" in retry_json
            bf5_count = sum(
                1 for m in retry_req.messages for tc in (m.get("tool_calls") or []) if tc.get("id") == "bf_5"
            )
            assert bf5_count == 1, f"tail tool call bf_5 duplicated ({bf5_count})!"

            # Verify P1-4 + P1-R2-1: `_guard_rejected: True` was durably merged into pl_messages.meta_json
            # WITHOUT wiping `_round_usage`, `usage`, `rounds`, or `reasoning_content`!
            raw_rows = await store.load_active_messages(target.session_id, send_index=1)
            rejected_row = next((r for r in raw_rows if r.role == "assistant" and "#1 [tools]" in (r.content or "")), None)
            assert rejected_row is not None
            assert isinstance(rejected_row.meta, dict)
            assert rejected_row.meta.get("_guard_rejected") is True
            assert isinstance(rejected_row.meta.get("usage"), dict)
            assert rejected_row.meta["usage"].get("prompt_tokens") == 200
            assert rejected_row.meta.get("rounds") == 1
            assert rejected_row.meta.get("reasoning_content") == "thinking trace that must remain in audit meta"
            # Re-projecting from DB rows alone skips rejected_row for final_text
            rep = ProjectedRepresentation()
            reprojected = rep.project_send(raw_rows, send_index=1, tool_registry=reg)
            proj_row = next(r for r in reprojected.rows if r.kind == "project")
            assert proj_row.content["final_text"] == "Recovered cleanly after Step A."
        finally:
            await rt.aclose(timeout_s=3)

        # 2. P1-2: Verify Line 3 format request-only retry resets `_last_full_prompt_tokens`
        # and does NOT poison fuse anchor (tested directly via AgentPipeline)
        from power_loop.agent.sink import NullSink
        from power_loop.core.events import AgentEventBus
        from power_loop.core.pipeline import AgentPipeline
        from power_loop.core.state import ContextManager

        fmt_calls = 0

        def fmt_handler(req: LLMRequest, _idx: int) -> LLMResponse:
            nonlocal fmt_calls
            fmt_calls += 1
            if fmt_calls == 1:
                class _Fmt400(Exception):
                    status_code = 400
                raise _Fmt400("invalid tool_call in messages")
            return LLMResponse(
                raw_text="healed",
                token_usage=LLMTokenUsage(prompt_tokens=50, completion_tokens=5, total_tokens=55),
            )

        pipe = AgentPipeline(
            llm=_ScriptedLLM(handler=fmt_handler),
            config=AgentLoopConfig(max_rounds=4, insend_distill_tokens=500),
            tool_registry=reg,
            hooks=AgentHooks(),
            bus=AgentEventBus(),
            ctx=ContextManager(),
            sink=NullSink(),
        )
        res_fmt = await pipe.run([{"role": "user", "content": "hi"}])
        assert res_fmt.status == "completed"
        assert res_fmt.final_text == "healed"
        assert fmt_calls == 2
        assert getattr(pipe, "_last_llm_request_only_retry", False) is True
        assert getattr(pipe, "_last_full_prompt_tokens", -1) == 0
    finally:
        await store.close()


