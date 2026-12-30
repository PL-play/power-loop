"""Wave 2 regression tests: P1-1, P1-2, P1-4, P1-11, P1-12, P1-13, P1-16, P1-17."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import pytest

from power_loop import LLMResponse, LLMService
from power_loop.agent.runtime import ExecutionEnvironment, RegistryRuntimeFactory, Runtime
from power_loop.agent.runtime_types import RuntimeDescriptor, TargetRef, TrustedActor
from power_loop.agent.types import AgentLoopConfig
from power_loop.contracts.errors import CompactionFailed
from power_loop.contracts.hooks import HookDirective, HookPoint
from power_loop.contracts.tools import ToolDefinition
from power_loop.core.events import AgentEventBus
from power_loop.core.hooks import AgentHooks
from power_loop.core.pipeline import AgentPipeline
from power_loop.core.state import ContextManager
from power_loop.llm_metrics import DefaultTokenUsageExtractor
from power_loop.runtime.pricing import Free
from power_loop.runtime.store.closing import close_if_idle
from power_loop.runtime.store.factory import open_store
from power_loop.runtime.store.store import _dumps
from power_loop.runtime.timers import TimerRunner
from power_loop.tools.registry import ToolRegistry


def test_p1_2_dumps_strips_nul_deeply_preventing_pg_jsonb_u0000() -> None:
    """P1-2: _dumps strips \\x00 recursively before json.dumps so \\u0000 never enters PG JSONB."""
    encoded = _dumps({"note": "hi\x00there", "nested": ["a\x00b", {"k\x00": "v\x00"}]})
    assert encoded is not None
    assert "\x00" not in encoded
    assert "\\u0000" not in encoded
    parsed = json.loads(encoded)
    assert parsed == {"note": "hithere", "nested": ["ab", {"k": "v"}]}


@pytest.mark.asyncio
async def test_p1_4_closing_close_recover_and_suspended_timers() -> None:
    """P1-4: close_if_idle strips rewake_quota & cancels timers; close() cancels timers;
    due_timers() skips suspended sessions; TimerRunner defers suspended timers."""
    store = await open_store("sqlite+aiosqlite:///:memory:")
    try:
        factory = RegistryRuntimeFactory()
        rt = Runtime(store=store, factory=factory, node_id="n1", timers_enabled=False)
        actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
        desc = RuntimeDescriptor(
            schema_version=2,
            kind="agent",
            definition_ref="t.agent@215",
            model_profile_ref=None,
            tool_profile_ref="tools@215",
            hook_profile_ref="hooks@215",
            resource_profile_ref="res@215",
            config={},
            host_context={},
        )

        # 1. close() cancels armed timers
        s_close = await rt.worker.inputs.create_session(desc, actor=actor)
        await store.create_timer(s_close.session_id, due_at=int(time.time() * 1000) + 60_000, note="a\x00b")
        assert len(await store.list_timers(s_close.session_id)) == 1
        await rt.worker.inputs.close(s_close, actor=actor)
        assert len(await store.list_timers(s_close.session_id)) == 0

        # 2. close_if_idle strips rewake_quota on closed rows & cancels timers on open rows
        s_closed_rq = await rt.worker.inputs.create_session(desc, actor=actor)
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET lifecycle='closed', result_route_json=? WHERE session_id=?",
            (json.dumps({"target": {"store_id": store.store_id, "session_id": "p"}, "rewake_quota": 1}), s_closed_rq.session_id),
        )
        s_open_t = await rt.worker.inputs.create_session(desc, actor=actor)
        await store.create_timer(s_open_t.session_id, due_at=int(time.time() * 1000) + 60_000, note="ping")
        status = await close_if_idle(store, [s_closed_rq.session_id, s_open_t.session_id])
        assert status == "closed"
        rq_row = await store._db.fetchone(
            f"SELECT result_route_json FROM {store.t.sessions} WHERE session_id=?",
            (s_closed_rq.session_id,),
        )
        assert "rewake_quota" not in str(rq_row["result_route_json"])
        assert len(await store.list_timers(s_open_t.session_id)) == 0

        # 3. due_timers() excludes suspended sessions; TimerRunner._deliver defers instead of cancelling
        s_susp = await rt.worker.inputs.create_session(desc, actor=actor)
        past_ms = int(time.time() * 1000) - 5_000
        t_row = await store.create_timer(s_susp.session_id, due_at=past_ms, note="resume later")
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET lifecycle='suspended' WHERE session_id=?",
            (s_susp.session_id,),
        )
        due = await store.due_timers(now=int(time.time() * 1000))
        assert all(d.session_id != s_susp.session_id for d in due)

        # Even if already transitioned to firing, _deliver defers back to 'armed'
        await store.transition_timer(s_susp.session_id, t_row.timer_id, from_status="armed", to_status="firing")
        runner = TimerRunner(store=store, client=rt.client)
        await runner._deliver(t_row)
        after_t = await store.get_timer(s_susp.session_id, t_row.timer_id)
        assert after_t is not None and after_t.status == "armed"

        await rt.client.aclose()
        await rt.transport.aclose()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_p1_1_post_final_auto_close_preserves_independent_and_active_descendants() -> None:
    """P1-1: set_lifecycle(..., subtree='linked', preserve_target_rewake_quota=True) never closes
    independent descendants or active/queued linked descendants."""
    store = await open_store("sqlite+aiosqlite:///:memory:")
    try:
        factory = RegistryRuntimeFactory()
        rt = Runtime(store=store, factory=factory, node_id="n1", timers_enabled=False)
        actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
        desc = RuntimeDescriptor(
            schema_version=2,
            kind="agent",
            definition_ref="p11.agent@215",
            model_profile_ref=None,
            tool_profile_ref="tools@215",
            hook_profile_ref="hooks@215",
            resource_profile_ref="res@215",
            config={"max_agent_depth": 3},
            host_context={},
        )
        parent = await rt.worker.inputs.create_session(desc, actor=actor)
        # Create an independent child and a queued linked child
        indep_sid = "sess_indep_p11"
        active_linked_sid = "sess_active_linked_p11"
        idle_linked_sid = "sess_idle_linked_p11"
        now_ms = int(time.time() * 1000)
        desc_json = json.dumps(
            {
                "schema_version": 2,
                "kind": "agent",
                "definition_ref": "p11.agent@215",
                "model_profile_ref": None,
                "tool_profile_ref": "tools@215",
                "hook_profile_ref": "hooks@215",
                "resource_profile_ref": "res@215",
                "config": {},
                "host_context": {},
            }
        )
        for idx, (sid, prop, ex_state) in enumerate(
            (
                (indep_sid, "independent", "idle"),
                (active_linked_sid, "linked", "queued"),
                (idle_linked_sid, "linked", "idle"),
            )
        ):
            await store._db.execute(
                f"INSERT INTO {store.t.sessions} "
                "(session_id,parent_session_id,created_by_session_id,root_session_id,depth,"
                "session_kind,descriptor_json,descriptor_hash,creation_identity_hash,tenant_id,principal_id,"
                "cancel_propagation,lifecycle,execution_state,created_at,updated_at) "
                "VALUES (?,?,?,?,1,'agent',?,?,?,?,?,?,'open',?,?,?)",
                (
                    sid,
                    parent.session_id,
                    parent.session_id,
                    parent.session_id,
                    desc_json,
                    "h" * 64,
                    f"{idx}" + "0" * 63,
                    "t1",
                    "u1",
                    prop,
                    ex_state,
                    now_ms,
                    now_ms,
                ),
            )
        # Attach a pending follow_up_queue row AND armed timer to active_linked_sid:
        # spared descendant's inbox & timer must NOT be wiped by post-final auto_close!
        await store._db.execute(
            f"INSERT INTO {store.t.follow_up_queue} "
            "(session_id,item_id,inbox_version,kind,priority,wake,status,"
            "content_json,content_bytes,meta_json,request_hash,created_at) "
            "VALUES (?,'q_keep',1,'user','normal',1,'pending','\"hi\"',4,'{}',?,?)",
            (active_linked_sid, "a" * 64, now_ms),
        )
        await store.create_timer(active_linked_sid, due_at=now_ms + 60_000, note="keep_me")

        # Mark parent closed (as if post-final auto_close just committed)
        await store._db.execute(
            f"UPDATE {store.t.sessions} SET lifecycle='closed' WHERE session_id=?",
            (parent.session_id,),
        )

        await rt.worker.inputs.set_lifecycle(
            parent,
            "closed",
            actor=actor,
            inflight="drain",
            subtree="linked",
            close_descendants=True,
            reason="auto_close",
            preserve_target_rewake_quota=True,
        )

        indep_row = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", (indep_sid,))
        active_row = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", (active_linked_sid,))
        idle_row = await store._db.fetchone(f"SELECT lifecycle FROM {store.t.sessions} WHERE session_id=?", (idle_linked_sid,))
        q_row = await store._db.fetchone(
            f"SELECT status FROM {store.t.follow_up_queue} WHERE session_id=? AND item_id='q_keep'",
            (active_linked_sid,),
        )
        assert indep_row["lifecycle"] == "open"
        assert active_row["lifecycle"] == "open"
        assert idle_row["lifecycle"] == "closed"
        assert q_row is not None and q_row["status"] == "pending"
        assert len(await store.list_timers(active_linked_sid, statuses=("armed",))) == 1

        await rt.client.aclose()
        await rt.transport.aclose()
    finally:
        await store.close()


def test_p1_11_hooks_preserve_directive_and_snapshot_iteration() -> None:
    """P1-11: Later CONTINUE never clobbers earlier BREAK/SKIP; mutating handlers mid-iteration is safe."""
    hooks = AgentHooks()
    called: list[str] = []

    def h1(ctx: Any) -> HookDirective:
        called.append("h1")
        hooks.remove("h1")
        return HookDirective.BREAK

    def h2(ctx: Any) -> HookDirective:
        called.append("h2")
        return HookDirective.CONTINUE

    hooks.register(HookPoint.ROUND_DECIDE, h1, name="h1")
    hooks.register(HookPoint.ROUND_DECIDE, h2, name="h2")

    class _Ctx:
        directive = HookDirective.CONTINUE

    ctx = _Ctx()
    hooks.run_typed(HookPoint.ROUND_DECIDE, ctx)
    assert called == ["h1", "h2"]
    assert ctx.directive == HookDirective.BREAK


@pytest.mark.asyncio
async def test_p1_12_hook_round_decide_break_skip_and_tools_batch_before() -> None:
    """P1-12: ROUND_DECIDE BREAK resolves dangling tool_calls; SKIP emits ROUND_END;
    TOOLS_BATCH_BEFORE honors BREAK & tool_calls mutation."""
    # 1. ROUND_DECIDE BREAK -> no dangling tool_calls
    class _ToolLlm(LLMService):
        async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                raw_text="calling tool",
                tool_calls=[{"id": "tc_1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}],
            )

        async def close(self) -> None:
            pass

    reg = ToolRegistry()
    reg.register(ToolDefinition(name="echo", description="echo", pricing=Free("local")), lambda: "echoed")

    hooks_break = AgentHooks()
    hooks_break.register(HookPoint.ROUND_DECIDE, lambda ctx: HookDirective.BREAK)
    pipe_break = AgentPipeline(
        llm=_ToolLlm(),
        config=AgentLoopConfig(system_prompt="sys", max_rounds=3),
        tool_registry=reg,
        hooks=hooks_break,
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    res_break = await pipe_break.run([{"role": "user", "content": "hi"}])
    assert res_break.status == "completed"
    tool_msgs = [m for m in pipe_break.history if m.get("role") == "tool" and m.get("tool_call_id") == "tc_1"]
    assert len(tool_msgs) == 1

    # 2. ROUND_DECIDE SKIP -> emits ROUND_END
    round_ends: list[int] = []

    class _TwoRoundLlm(LLMService):
        def __init__(self) -> None:
            self.n = 0

        async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[{"id": "tc_skip", "type": "function", "function": {"name": "echo", "arguments": "{}"}}],
                )
            return LLMResponse(raw_text="after skip")

        async def close(self) -> None:
            pass

    hooks_skip = AgentHooks()
    hooks_skip.register(HookPoint.ROUND_DECIDE, lambda ctx: (setattr(ctx, "output", "skipped_out"), HookDirective.SKIP)[1])
    hooks_skip.register(HookPoint.ROUND_END, lambda ctx: round_ends.append(ctx.round_index))
    pipe_skip = AgentPipeline(
        llm=_TwoRoundLlm(),
        config=AgentLoopConfig(system_prompt="sys", max_rounds=3),
        tool_registry=reg,
        hooks=hooks_skip,
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    res_skip = await pipe_skip.run([{"role": "user", "content": "hi"}])
    assert res_skip.final_text == "after skip"
    assert 0 in round_ends

    # 3. TOOLS_BATCH_BEFORE BREAK -> stops and resolves tool_calls
    hooks_tb = AgentHooks()
    hooks_tb.register(HookPoint.TOOLS_BATCH_BEFORE, lambda ctx: HookDirective.BREAK)
    pipe_tb = AgentPipeline(
        llm=_ToolLlm(),
        config=AgentLoopConfig(system_prompt="sys", max_rounds=3),
        tool_registry=reg,
        hooks=hooks_tb,
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    res_tb = await pipe_tb.run([{"role": "user", "content": "hi"}])
    assert res_tb.status == "completed"
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "tc_1" for m in pipe_tb.history)


@pytest.mark.asyncio
async def test_p1_13_worker_shutdown_bounded_when_tool_swallows_cancelled_error() -> None:
    """P1-13: shutdown() must not hang indefinitely if a task ignores CancelledError."""
    store = await open_store("sqlite+aiosqlite:///:memory:")
    try:
        started = asyncio.Event()
        release = asyncio.Event()

        async def _stubborn_tool() -> str:
            started.set()
            while not release.is_set():
                try:
                    await asyncio.sleep(0.05)
                except asyncio.CancelledError:
                    # Intentionally swallow CancelledError to simulate uncooperative tool
                    continue
            return "done"

        class _CallStubbornLlm(LLMService):
            async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[{"id": "tc_s", "type": "function", "function": {"name": "stubborn", "arguments": "{}"}}],
                )

            async def close(self) -> None:
                pass

        factory = RegistryRuntimeFactory()

        async def _build_env(desc: RuntimeDescriptor, ctx: Any) -> ExecutionEnvironment:
            r = ToolRegistry()
            r.register(ToolDefinition(name="stubborn", description="s", pricing=Free("local")), _stubborn_tool)
            return ExecutionEnvironment(
                llm=_CallStubbornLlm(),
                tool_registry=r,
                config=AgentLoopConfig(system_prompt="sys", max_rounds=2),
                owns_llm=False,
            )

        factory.register("stub.agent@215", _build_env)
        rt = Runtime(store=store, factory=factory, node_id="n1", timers_enabled=False)
        await rt.worker.start()
        actor = TrustedActor(tenant_id="t1", principal_id="u1", session_id=None)
        desc = RuntimeDescriptor(
            schema_version=2,
            kind="agent",
            definition_ref="stub.agent@215",
            model_profile_ref=None,
            tool_profile_ref="tools@215",
            hook_profile_ref="hooks@215",
            resource_profile_ref="res@215",
            config={},
            host_context={},
        )
        t = await rt.open_session(desc, actor=actor)
        await rt.client.send(t, "go", message_id="m_stub", actor=actor)
        await asyncio.wait_for(started.wait(), timeout=3.0)

        t0 = time.monotonic()
        await asyncio.wait_for(rt.worker.shutdown(timeout_s=0.3, cancel_running=True), timeout=3.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 2.5
        release.set()
        await rt.client.aclose()
        await rt.transport.aclose()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_p1_16_compaction_failed_caught_on_hit_round_limit_wrapup() -> None:
    """P1-16: CompactionFailed on the hit_round_limit wrap-up call degrades cleanly."""
    class _WrapupCompactionFailLlm(LLMService):
        def __init__(self) -> None:
            self.n = 0

        async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                return LLMResponse(
                    raw_text="",
                    tool_calls=[{"id": "tc_1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}],
                )
            raise CompactionFailed("wrap-up context overflow")

        async def close(self) -> None:
            pass

    reg = ToolRegistry()
    reg.register(ToolDefinition(name="noop", description="n", pricing=Free("local")), lambda: "ok")
    pipe = AgentPipeline(
        llm=_WrapupCompactionFailLlm(),
        config=AgentLoopConfig(system_prompt="sys", max_rounds=1),
        tool_registry=reg,
        hooks=AgentHooks(),
        bus=AgentEventBus(),
        ctx=ContextManager(),
    )
    res = await pipe.run([{"role": "user", "content": "hi"}])
    assert res.status == "degraded"
    assert "compaction_failed" in res.final_text


def test_p1_17_anthropic_cache_creation_input_tokens_preserved() -> None:
    """P1-17: Anthropic cache_creation_input_tokens flows into LLMTokenUsage and AgentState totals."""
    extractor = DefaultTokenUsageExtractor()
    raw_resp = {
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 300,
            "cache_creation_input_tokens": 200,
        }
    }
    tu = extractor.extract(raw_resp)
    assert tu is not None
    assert tu.prompt_tokens == 600
    assert tu.prompt_cached_tokens == 300
    assert tu.prompt_cache_creation_tokens == 200
    assert tu.completion_tokens == 50

    state = ContextManager()
    out = state.update_usage(LLMResponse(raw_text="hi", token_usage=tu))
    assert out["cache_creation_tokens"] == 200
    assert out["cache_creation"] == 200
    assert state.usage_totals["cache_creation_tokens"] == 200
