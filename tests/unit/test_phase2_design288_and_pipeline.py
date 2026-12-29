from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from power_loop._vendor.llm_client.interface import LLMRequest, LLMResponse
from power_loop.agent.stateful_loop import _row_to_loop_message
from power_loop.agent.system_prompt import (
    CONTEXT_PROJECTION_GUIDANCE,
    SystemPromptBuilder,
    SystemPromptContext,
)
from power_loop.agent.types import AgentLoopConfig
from power_loop.contracts.context_policy import ToolContextPolicy
from power_loop.contracts.hooks import HookDirective, HookPoint
from power_loop.contracts.tools import ToolDefinition
from power_loop.core.events import AgentEventBus
from power_loop.core.hooks import AgentHooks
from power_loop.core.pipeline import AgentPipeline
from power_loop.core.state import ContextManager
from power_loop.runtime.compact import DefaultCompactor
from power_loop.runtime.fold import FoldContext, LLMSummaryFold
from power_loop.runtime.history_sanitize import sanitize_request_messages
from power_loop.runtime.pricing import Free
from power_loop.runtime.representation import (
    ProjectedRepresentation,
    analyze_tool_args,
    has_legacy_placeholder,
)
from power_loop.runtime.store.factory import open_store
from power_loop.runtime.store.projection_fold import (
    ProjectionFoldSnapshot,
    _rebuild,
    update_fold_stats,
)
from power_loop.runtime.store.types import MessageRow, ProjectMessageRow
from power_loop.runtime.tool_archive import archive_label
from power_loop.runtime.tool_context import ToolSource
from power_loop.runtime.tool_truncation import truncate_bash, truncate_pair
from power_loop.tools.registry import ToolRegistry
from power_loop.tools.shell_contract import ShellTool


class _ScriptedLLM:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[LLMRequest] = []

    async def complete(self, request: LLMRequest, **_kwargs: Any) -> LLMResponse:
        self.calls.append(request)
        res = self._handler(len(self.calls), request)
        if asyncio.iscoroutine(res):
            return await res
        return res


def test_phase2_projection_fake_keys_grouped_digest_mid_user_seq_and_render_row():
    # INC-P1-2: has_legacy_placeholder catches fake keys even before cleaning
    assert has_legacy_placeholder({"_distilled": "recall_send(send_index=1, seq=2)"}) is True
    assert has_legacy_placeholder({"_grouped": "g1"}) is True
    complete, verb, summary = analyze_tool_args({"_distilled": "x", "path": "a.py"})
    assert complete is False
    assert verb is None
    assert 'path="a.py"' in summary and "(condensed)" in summary

    rep = ProjectedRepresentation(max_chars=40, arg_max_value_chars=20, arg_max_total_chars=40)
    # String args exceeding budget must downgrade to digest, not stay verbatim
    oversized_str_row = ProjectMessageRow(
        id=1,
        session_id="s1",
        send_index=3,
        kind="project",
        content={
            "tools": [
                {
                    "name": "write_file",
                    "args": json.dumps({"content": "Z" * 100}),
                    "result": "ok",
                    "seq": 8,
                    "call_seq": 7,
                }
            ],
            "final_text": "Saved.",
        },
        rendered_text=None,
        source_seq_lo=7,
        source_seq_hi=8,
        compact_from_send=None,
        compact_to_send=None,
        projector_version=2,
        token_estimate=20,
        created_at=0,
        completed_through_send_index=3,
    )
    rendered_over = rep.render_row_messages(oversized_str_row)
    assert [m["role"] for m in rendered_over] == ["user", "assistant"]
    assert "[History digest · send #3" in rendered_over[0]["content"]

    # INC-P2-2: grouped digest truncates raw body BEFORE appending recall_send; __user__ includes seq
    grouped_row = ProjectMessageRow(
        id=2,
        session_id="s1",
        send_index=7,
        kind="project",
        content={
            "tools": [
                {"name": "bash", "group_id": "g_long", "n": 4, "s": "A" * 150},
                {"name": "__user__", "text": "follow up note", "seq": 25},
            ],
            "final_text": "Done.",
        },
        rendered_text=None,
        source_seq_lo=1,
        source_seq_hi=26,
        compact_from_send=None,
        compact_to_send=None,
        projector_version=2,
        token_estimate=20,
        created_at=0,
        completed_through_send_index=7,
    )
    msgs = rep.render_row_messages(grouped_row)
    digest = msgs[0]["content"]
    assert '[grouped 4 calls; recall_send(send_index=7, group_id="g_long")]' in digest
    assert "- [mid-send user · seq=25] follow up note" in digest

    # render_project_row returns closing assistant message, not the user History Digest
    assert rep.render_project_row(grouped_row) == {"role": "assistant", "content": "Done."}


def test_phase2_system_prompt_split_and_plan_b_tool_truncation_and_compact_digest_glue():
    # INC-P2-1: anti-imitation guidance emitted even without recall_send, without advertising recall_send
    without_recall = SystemPromptBuilder().build(
        SystemPromptContext(
            tool_definitions=[
                ToolDefinition(name="read_file", description="read", input_schema={"type": "object"}, pricing=Free("local"))
            ]
        )
    )
    assert "# Context Projection & Memory Recall" in without_recall
    assert "NEVER imitate" in without_recall
    assert "recall_send(send_index=N" not in without_recall

    with_recall = SystemPromptBuilder().build(
        SystemPromptContext(
            tool_definitions=[
                ToolDefinition(name="recall_send", description="recall", input_schema={"type": "object"}, pricing=Free("local"))
            ]
        )
    )
    assert CONTEXT_PROJECTION_GUIDANCE in with_recall

    # INC-P2-3 (Plan B): truncate_pair / truncate_bash / ShellTool.context_presentation emit "{}" when clipped
    policy = ToolContextPolicy(
        argument_truncation_enabled=True,
        result_truncation_enabled=True,
        argument_max_chars=20,
        result_max_chars=30,
    )
    pair_res = truncate_pair(
        json.dumps({"path": "app.py", "content": "X" * 100}),
        "Y" * 100,
        policy,
        "recall_send(send_index=1, seq=2)",
    )
    assert pair_res is not None
    assert pair_res[0] == "{}"
    assert 'path="app.py"' in pair_res[1]
    assert "recall_send(send_index=1, seq=2)" in pair_res[1]

    bash_res = truncate_bash(
        {"description": "run tests", "command": "pytest " + "a" * 80},
        "exit_code=0\n" + "ok\n" * 50,
        policy,
        "recall_send(send_index=1, seq=3)",
    )
    assert bash_res is not None
    assert bash_res[0] == "{}"
    assert "run tests" in bash_res[1]
    assert "command archived" in bash_res[1]

    shell_tool = ShellTool(handler=lambda **_: "ok")
    src = ToolSource(
        session_id="s1",
        send_index=1,
        seq=3,
        call_id="c1",
        name="bash",
        arguments={"description": "check git", "command": "git status"},
        result="exit_code=0\nclean",
    )
    pres = shell_tool.context_presentation(src)
    assert pres.archive_arguments == "{}"
    assert "check git" in (pres.archive_label or "")

    lbl_src = ToolSource(
        session_id="s1",
        send_index=1,
        seq=4,
        call_id="c2",
        name="custom",
        arguments={"_grouped": "g1", "_distilled": "x", "path": "f.txt"},
        result="ok",
    )
    lbl = archive_label(lbl_src)
    assert "_grouped" not in lbl and "_distilled" not in lbl and "f.txt" in lbl

    # INC-P1-4: DefaultCompactor keeps [History digest · glued to its preceding user message
    compactor = DefaultCompactor(keep_last_n=1)
    msgs = [
        {"role": "user", "content": "[#1] first"},
        {"role": "assistant", "content": "first ans"},
        {"role": "user", "content": "[#2] second"},
        {"role": "user", "content": "[History digest · send #2 · read-only record]\n- seq=4 bash() -> ok"},
        {"role": "assistant", "content": "second ans"},
    ]
    span = compactor._compactable_span(msgs)
    assert span == (0, 1)


@pytest.mark.asyncio
async def test_phase2_fold_arbitration_rebuild_and_stats_drift_and_reasoning_model_compat():
    # F-PY-P0-07: update_fold_stats marks invalid on drift
    base = update_fold_stats(None, send_index=1, token_delta=100, row_delta=2, store_id="st1", policy="p1")
    assert base.get("invalid") is None
    drifted = update_fold_stats(base, send_index=2, token_delta=50, store_id="st1", policy="p2")
    assert drifted.get("invalid") is True

    # LLMSummaryFold arbitrates via resolve_send_projections (includes repaired, skips superseded project)
    rep = ProjectedRepresentation()
    seen_prompts: list[str] = []
    llm = _ScriptedLLM(
        lambda _n, req: (
            seen_prompts.append(str(req.messages[0]["content"])),
            LLMResponse(raw_text="<summary>ok</summary>"),
        )[1]
    )
    rows = [
        ProjectMessageRow(
            id=1, session_id="s1", send_index=1, kind="user", content={"input": ["hi"]},
            rendered_text=None, source_seq_lo=1, source_seq_hi=2, compact_from_send=None,
            compact_to_send=None, projector_version=2, token_estimate=5, created_at=0,
            completed_through_send_index=1,
        ),
        ProjectMessageRow(
            id=2, session_id="s1", send_index=1, kind="project", content={"tools": [], "final_text": "STALE_PROJ"},
            rendered_text=None, source_seq_lo=1, source_seq_hi=2, compact_from_send=None,
            compact_to_send=None, projector_version=2, token_estimate=50, created_at=0,
            completed_through_send_index=1,
        ),
        ProjectMessageRow(
            id=3, session_id="s1", send_index=1, kind="repaired",
            content={"role": "assistant", "text": "WINNING_REPAIRED"},
            rendered_text="WINNING_REPAIRED", source_seq_lo=1, source_seq_hi=3, compact_from_send=None,
            compact_to_send=None, projector_version=2, token_estimate=10, created_at=0,
            completed_through_send_index=1,
        ),
        ProjectMessageRow(
            id=4, session_id="s1", send_index=2, kind="repaired",
            content={"replace_turn": True, "role": "assistant", "text": "SEND2_REPAIRED_ONLY"},
            rendered_text="SEND2_REPAIRED_ONLY", source_seq_lo=4, source_seq_hi=5, compact_from_send=None,
            compact_to_send=None, projector_version=2, token_estimate=10, created_at=0,
            completed_through_send_index=2,
        ),
    ]
    fold = LLMSummaryFold(keep_last_sends=1)
    fr = await fold.fold(rows, context=FoldContext(session_id="s1", round_index=0, representation=rep, llm=llm))
    assert fr is not None
    assert fr.folded_to_send == 2
    assert "WINNING_REPAIRED" in seen_prompts[0]
    assert "SEND2_REPAIRED_ONLY" in seen_prompts[0]
    assert "STALE_PROJ" not in seen_prompts[0]

    # projection_fold._rebuild arbitrates via resolve_send_projections (does not double-count superseded project)
    store = await open_store(":memory:", table_prefix="p2rb_")
    try:
        from power_loop import RuntimeDescriptor, TrustedActor
        sid = await store.create_session(
            RuntimeDescriptor(
                schema_version=2, kind="agent", definition_ref="a@215", model_profile_ref=None,
                tool_profile_ref="t@215", hook_profile_ref="h@215", resource_profile_ref="r@215",
                config={}, host_context={},
            ),
            actor=TrustedActor("t1", "u1", None),
        )
        policy = rep.fold_statistics_policy()
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET fold_stats_json=? WHERE session_id=?",
            (json.dumps({"v": 3, "revision": "rev1", "invalid": True}), sid),
        )
        snap = ProjectionFoldSnapshot(prior=None, rows=rows, revision="rev1")
        rebuilt = await _rebuild(store, sid, rep, policy, snap)
        assert rebuilt is not None
        assert rebuilt["sends"] == 2
        assert rebuilt["rows"] == 3  # send1(user+repaired) + send2(repaired), NOT 4!
    finally:
        await store.close()

    # _row_to_loop_message reads both reasoning_model and legacy _reasoning_model
    legacy_row = MessageRow(
        session_id="s1",
        seq=1, role="assistant", content="hi", name=None, tool_calls=None, tool_call_id=None,
        round_index=0, state="active", meta={"thinking_blocks": [{"type": "thinking", "thinking": "x"}], "_reasoning_model": "claude-sonnet-4"},
        created_at=0, send_index=1,
    )
    m = _row_to_loop_message(legacy_row)
    assert m["_reasoning_model"] == "claude-sonnet-4"


@pytest.mark.asyncio
async def test_phase2_pipeline_step_b_tail_peel_format_strip_reasoning_complete_decide_and_barrier():
    # F-PY-P0-08: _compact_rejected_request peels trailing [Recalled Memory] / [System Context]
    # and preserves the active user question + tool call + tool result!
    seen_summary_inputs: list[str] = []
    llm = _ScriptedLLM(
        lambda _n, req: (
            seen_summary_inputs.append(str(req.messages[0]["content"])),
            LLMResponse(raw_text="<summary>old summary</summary>"),
        )[1]
    )
    pipe = AgentPipeline(
        llm=llm, config=AgentLoopConfig(max_rounds=10), hooks=AgentHooks(), bus=AgentEventBus(), ctx=ContextManager(),
    )
    msgs = [
        {"role": "user", "content": "OLD QUESTION " + "A" * 400},
        {"role": "assistant", "content": "OLD ANSWER " + "B" * 400},
        {"role": "user", "content": "CURRENT ACTIVE QUESTION"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc1", "name": "read", "content": "ACTIVE TOOL RESULT"},
        {"role": "user", "name": "memory_recall", "content": "[Recalled Memory]\nremember X"},
        {"role": "user", "name": "runtime_todo", "content": "[System Context]\ntodo list"},
    ]
    compacted = await pipe._compact_rejected_request(msgs)
    joined = json.dumps(compacted, ensure_ascii=False)
    assert "CURRENT ACTIVE QUESTION" in joined
    assert "ACTIVE TOOL RESULT" in joined
    assert "[Recalled Memory]" in joined
    assert "OLD QUESTION" in seen_summary_inputs[0]
    assert "CURRENT ACTIVE QUESTION" not in seen_summary_inputs[0]

    # PY-P1-1: sanitize_request_messages(strip_reasoning=True) strips reasoning even without _reasoning_model
    san = sanitize_request_messages(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "ans",
                "reasoning_content": "secret",
                "thinking_blocks": [{"type": "thinking", "thinking": "secret", "signature": "s"}],
            },
        ],
        strip_reasoning=True,
    )
    assert "reasoning_content" not in san[1]
    assert "thinking_blocks" not in san[1]

    # PY-P1-2: _complete_decide(reason="completed") preserves max_rounds & does NOT set _terminal_grace_active
    hooks = AgentHooks()

    async def _reject_once(ctx: Any) -> None:
        if ctx.reason == "completed" and ctx.fire_count == 0:
            ctx.directive = HookDirective.SHORT_CIRCUIT
            ctx.inject = "Please actually run the tool."
            ctx.extra_rounds = 1

    hooks.register(HookPoint.COMPLETE_DECIDE, _reject_once)
    p2 = AgentPipeline(
        llm=llm, config=AgentLoopConfig(max_rounds=20), hooks=hooks, bus=AgentEventBus(), ctx=ContextManager(),
    )
    p2._round_limit = 20
    p2._complete_decide_fires = 0
    p2._terminal_grace_active = False
    p2.history = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "fake"}]
    continued = await p2._complete_decide(reason="completed", round_idx=1, final_text="fake", next_round=2)
    assert continued is True
    assert p2._round_limit == 20
    assert p2._terminal_grace_active is False

    # PY-P1-3: CompactionFailed degrades cleanly instead of crashing pipeline.run()
    class _CtxTooLong(Exception):
        status_code = 400

    async def _always_ctx_err(_n: int, req: LLMRequest) -> LLMResponse:
        raise _CtxTooLong("maximum context length exceeded")

    p3 = AgentPipeline(
        llm=_ScriptedLLM(_always_ctx_err), config=AgentLoopConfig(max_rounds=3),
        hooks=AgentHooks(), bus=AgentEventBus(), ctx=ContextManager(),
    )
    res3 = await p3.run([{"role": "user", "content": "only single turn"}])
    assert res3.status == "degraded"
    assert "compaction_failed" in res3.final_text

    # PY-P1-5: Contiguous async hoisting never jumps over a non-async barrier tool
    order: list[str] = []
    reg = ToolRegistry()

    async def _async_read(tag: str) -> str:
        order.append(f"start:{tag}")
        await asyncio.sleep(0.02)
        order.append(f"end:{tag}")
        return tag

    def _sync_write(tag: str) -> str:
        order.append(f"write:{tag}")
        return tag

    reg.register(
        ToolDefinition(name="aread", description="r", input_schema={"type": "object", "properties": {"tag": {"type": "string"}}}, pricing=Free("local"), async_capable=True),
        _async_read,
    )
    reg.register(
        ToolDefinition(name="swrite", description="w", input_schema={"type": "object", "properties": {"tag": {"type": "string"}}}, pricing=Free("local"), async_capable=False),
        _sync_write,
    )

    def _barrier_llm(n: int, _req: LLMRequest) -> LLMResponse:
        if n == 1:
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "aread", "arguments": '{"tag":"a1"}'}},
                    {"id": "c2", "type": "function", "function": {"name": "swrite", "arguments": '{"tag":"w1"}'}},
                    {"id": "c3", "type": "function", "function": {"name": "aread", "arguments": '{"tag":"a2"}'}},
                    {"id": "c4", "type": "function", "function": {"name": "aread", "arguments": '{"tag":"a3"}'}},
                ],
            )
        return LLMResponse(raw_text="done")

    p5 = AgentPipeline(
        llm=_ScriptedLLM(_barrier_llm),
        config=AgentLoopConfig(max_rounds=3, tool_batch_concurrency=4),
        tool_registry=reg,
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    res5 = await p5.run([{"role": "user", "content": "run batch"}])
    assert res5.status == "completed"
    # a1 MUST finish before w1 starts, and a2/a3 MUST NOT start before w1!
    assert order.index("end:a1") < order.index("write:w1")
    assert order.index("write:w1") < order.index("start:a2")
    assert order.index("write:w1") < order.index("start:a3")

    # PY-P1-4 & PY-P1-7: _send_start_len uses _historical_end_idx, FIFO duplicate tool_call_id, turn-1 image registered
    p4 = AgentPipeline(
        llm=_ScriptedLLM(lambda _n, _r: LLMResponse(raw_text="ok")),
        config=AgentLoopConfig(max_rounds=2),
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    p4._historical_end_idx = 2
    img_msg = {"role": "user", "content": [{"type": "attachment", "attachment": {"kind": "image", "path": "/tmp/a.png"}}]}
    await p4.run([
        {"role": "user", "content": "hist 1"},
        {"role": "assistant", "content": "hist 2"},
        img_msg,
    ])
    assert p4._send_start_len == 2
    assert any(v == 0 for v in p4._image_rounds.values())

    # Blocking #2: standalone AgentPipeline.run() (without setting _historical_end_idx) leaves _send_start_len == len(prior)
    # so _distill_oldest_tool_rows never clobbers pre-existing prior-turn tool calls passed into run()
    p_standalone = AgentPipeline(
        llm=_ScriptedLLM(lambda _n, _r: LLMResponse(raw_text="ok")),
        config=AgentLoopConfig(max_rounds=2),
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    prior_hist = [
        {"role": "user", "content": "prior q"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "prior_tc", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "a.py", "blob": "X" * 200})}}
            ],
        },
        {"role": "tool", "tool_call_id": "prior_tc", "name": "read", "content": "PRIOR_TOOL_OUTPUT " + "Y" * 400},
        {"role": "user", "content": "current q"},
    ]
    await p_standalone.run(prior_hist)
    assert p_standalone._historical_end_idx is None
    assert p_standalone._send_start_len == 4
    freed = p_standalone._distill_oldest_tool_rows(0, hot_tail=0)
    assert freed == 0
    assert "PRIOR_TOOL_OUTPUT" in str(p_standalone.history[2]["content"])


@pytest.mark.asyncio
async def test_phase2_call_llm_step_b_peels_untagged_and_tagged_ephemeral_tail_and_tool_archive_plan_b():
    # Blocking #3: end-to-end call_llm Step B overflow peels _ephemeral_tail BEFORE sanitize_request_messages
    class _CtxOverflow(Exception):
        status_code = 400

    seen_retry_reqs: list[list[dict[str, Any]]] = []
    seen_summary_prompt: list[str] = []
    call_count = 0

    def _step_b_handler(_n: int, req: LLMRequest) -> LLMResponse:
        nonlocal call_count
        call_count += 1
        first_txt = str(req.messages[0].get("content") or "") if req.messages else ""
        if "conversation summarizer" in first_txt:
            seen_summary_prompt.append(first_txt)
            return LLMResponse(raw_text="<summary>compact old turn</summary>")
        if call_count == 1:
            raise _CtxOverflow("maximum context length exceeded")
        seen_retry_reqs.append(list(req.messages))
        return LLMResponse(raw_text="recovered answer")

    pipe = AgentPipeline(
        llm=_ScriptedLLM(_step_b_handler),
        config=AgentLoopConfig(max_rounds=3),
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    raw_messages = [
        {"role": "user", "content": "ANCIENT TURN " + "A" * 500},
        {"role": "assistant", "content": "ANCIENT REPLY " + "B" * 500},
        {"role": "user", "content": "LIVE USER QUESTION"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "tc_live", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc_live", "name": "read", "content": "LIVE TOOL RESULT"},
        # Untagged custom ephemeral tail (e.g. no-store todo / ephemeral image) tagged ONLY with _ephemeral_tail=True
        {"role": "user", "content": "<current_todos>\n- [in_progress] task 1\n</current_todos>", "_ephemeral_tail": True},
        {"role": "system", "name": "memory_recall", "content": "user likes dark mode", "_ephemeral_tail": True},
    ]
    resp = await pipe.call_llm(
        0, messages=raw_messages, system_prompt="sys", tools=None, max_tokens=1000, temperature=0.0,
    )
    assert resp.raw_text == "recovered answer"
    assert seen_summary_prompt and "ANCIENT TURN" in seen_summary_prompt[0]
    assert "LIVE USER QUESTION" not in seen_summary_prompt[0]
    retried_json = json.dumps(seen_retry_reqs[0], ensure_ascii=False)
    assert "LIVE USER QUESTION" in retried_json
    assert "LIVE TOOL RESULT" in retried_json
    assert "task 1" in retried_json
    assert "dark mode" in retried_json
    assert "_ephemeral_tail" not in retried_json

    # Blocking #4: tool_archive.prepare_projection emits args_condensed=True + arg_summary (never bare args='{}')
    from power_loop.runtime.tool_archive import prepare_projection
    from power_loop.runtime.tool_context import ToolContextConfig, ToolContextEngine

    store = await open_store(":memory:", table_prefix="p2ta_")
    try:
        from power_loop import RuntimeDescriptor, TrustedActor
        sid = await store.create_session(
            RuntimeDescriptor(
                schema_version=2, kind="agent", definition_ref="a@215", model_profile_ref=None,
                tool_profile_ref="t@215", hook_profile_ref="h@215", resource_profile_ref="r@215",
                config={}, host_context={},
            ),
            actor=TrustedActor("t1", "u1", None),
        )
        reg = ToolRegistry()
        reg.register(
            ToolDefinition(name="bash", description="shell", input_schema={"type": "object"}, pricing=Free("local")),
            ShellTool(handler=lambda **_: "ok"),
        )
        cfg = ToolContextConfig(
            overrides={"bash": {"general": "archive"}},
            merge_consecutive=False,
        )
        engine = ToolContextEngine(
            config=cfg,
            store=store,
            owner_session_id=sid,
            owner_send_index=1,
            llm=_ScriptedLLM(lambda _n, _r: LLMResponse(raw_text="ok")),
            model="test-model",
            registry=reg,
        )
        raw_rows = [
            MessageRow(
                session_id=sid, seq=1, role="user", name=None, content="check repo",
                tool_calls=None, tool_call_id=None, round_index=0, state="active", meta={}, created_at=0, send_index=1,
            ),
            MessageRow(
                session_id=sid, seq=2, role="assistant", name=None, content="",
                tool_calls=[{
                    "id": "call_b1",
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "arguments": json.dumps({"description": "check git", "command": "git status -sb"}),
                    },
                }],
                tool_call_id=None, round_index=0, state="active", meta={}, created_at=0, send_index=1,
            ),
            MessageRow(
                session_id=sid, seq=3, role="tool", name="bash", content="exit_code=0\n## main",
                tool_calls=None, tool_call_id="call_b1", round_index=0, state="active", meta={}, created_at=0, send_index=1,
            ),
            MessageRow(
                session_id=sid, seq=4, role="assistant", name=None, content="Repo is clean.",
                tool_calls=None, tool_call_id=None, round_index=1, state="active", meta={}, created_at=0, send_index=1,
            ),
        ]
        rep = ProjectedRepresentation()
        projected = rep.project_send(raw_rows, send_index=1, tool_registry=reg)
        archived_proj = await prepare_projection(engine, projected, raw_rows, 1)
        proj_entry = next(r for r in archived_proj.rows if r.kind == "project")
        tool_item = proj_entry.content["tools"][0]
        assert tool_item.get("args_condensed") is True
        assert "args" not in tool_item
        assert "git status" in str(tool_item.get("arg_summary") or "")

        rendered = rep.render_row_messages(
            ProjectMessageRow(
                id=10, session_id=sid, send_index=1, kind="project", content=proj_entry.content,
                rendered_text=None, source_seq_lo=1, source_seq_hi=4, compact_from_send=None,
                compact_to_send=None, projector_version=2, token_estimate=20, created_at=0,
                completed_through_send_index=1,
            )
        )
        assert [m["role"] for m in rendered] == ["user", "assistant"]
        assert "[History digest · send #1" in rendered[0]["content"]
        assert not any(m.get("tool_calls") for m in rendered)
    finally:
        await store.close()
