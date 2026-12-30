"""AgentPipeline — the core agent loop refactored into discrete, hookable phases.

Phase methods (``prepare_round``, ``call_llm``, ``execute_tool``) are pure
business logic with explicit parameters and return types.  All hook
orchestration, directive checks, and event publishing live in ``run()``.

The old ``agent_loop_async`` function is preserved in ``agent.py`` as a thin
wrapper that delegates to ``AgentPipeline.run()``.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Never, cast

from power_loop._vendor.llm_client.interface import (
    LLMRequest,
    LLMResponse,
    LLMService,
    LLMTokenUsage,
)
from power_loop.agent.runtime_types import plain
from power_loop.agent.sink import MessageSink, NullSink
from power_loop.agent.system_prompt import resolve_runtime_system_prompt
from power_loop.agent.types import AgentLoopConfig, AgentLoopResult, LoopMessage
from power_loop.contracts.errors import (
    CancellationRequested,
    CompactionFailed,
    InboxClaimChanged,
    LLMNonRetryable,
    LLMRetryExhausted,
    LLMTimeout,
    ToolNotFound,
    ToolValidationError,
)
from power_loop.contracts.event_payloads import (
    AgentErrorPayload,
    BaseEventPayload,
    BudgetExceededStatusPayload,
    ContextCheckpointStatusPayload,
    HitRoundLimitStatusPayload,
    LlmCallCompletedPayload,
    LlmCallStartedPayload,
    LlmDegradedPayload,
    LlmResponseReceivedPayload,
    LlmRetryAttemptedPayload,
    LoopCancelledPayload,
    MemoryFailedPayload,
    RoundCompletedPayload,
    RoundStartedPayload,
    RoundToolsPresentPayload,
    RoundUsageStatusPayload,
    SessionEndedPayload,
    SessionStartedPayload,
    SteerInterruptedPayload,
    StreamCompletedPayload,
    StreamDeltaPayload,
    StreamStartedPayload,
    ToolCallCompletedPayload,
    ToolCallFailedPayload,
    ToolCallStartedPayload,
    UsageUpdatedPayload,
)
from power_loop.contracts.events import AgentEvent, AgentEventType
from power_loop.contracts.hook_contexts import (
    CompleteDecideCtx,
    LlmAfterCtx,
    LlmBeforeCtx,
    MessageAppendCtx,
    RoundDecideCtx,
    RoundEndCtx,
    RoundStartCtx,
    SessionEndCtx,
    SessionStartCtx,
    ToolAfterCtx,
    ToolBeforeCtx,
    ToolErrorCtx,
    ToolsBatchAfterCtx,
    ToolsBatchBeforeCtx,
)
from power_loop.contracts.hooks import HookDirective, HookPoint
from power_loop.core.agent_context import (
    reset_current_cancel_token,
    set_current_cancel_token,
)
from power_loop.core.control import ControlledLoopStop
from power_loop.core.events import AgentEventBus
from power_loop.core.hooks import AgentHooks
from power_loop.core.state import ContextManager
from power_loop.runtime.budget import estimate_message_tokens, estimate_tokens
from power_loop.runtime.cancellation import CancellationLike, CancellationToken
from power_loop.runtime.image_recall import drain_queued_images
from power_loop.runtime.memory import MemorySnapshot
from power_loop.runtime.retry import _status_of, with_retry
from power_loop.runtime.usage_estimate import (
    estimate_completion_tokens,
    estimate_prompt_tokens,
)
from power_loop.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _persist_key(msg: Mapping[str, Any]) -> str:
    """Identity of a durable LLM_BEFORE injection (role + name + content), for Z8 dedupe."""
    try:
        body = json.dumps(msg.get("content"), ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        body = str(msg.get("content"))
    return f"{msg.get('role')}|{msg.get('name') or ''}|{body}"


def _failure_outcome(exc: BaseException) -> str:
    """How an LLM attempt ended, for the usage record: ``aborted`` (the call's task was
    cancelled — a retry deadline, steering, a stop), ``timeout`` (the transport gave up), or
    ``error``."""
    if isinstance(exc, asyncio.CancelledError):
        return "aborted"
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
        return "timeout"
    return "error"

# How many consecutive empty LLM responses (no text, no tool call) to retry before giving up.
# An empty turn is a provider hiccup, not a completion signal; a couple of retries clears a
# transient blank, while the cap keeps a persistently-broken provider from spinning to max_rounds.
_EMPTY_RESPONSE_MAX_RETRIES = 3

# 截断（provider 因 max_tokens 硬切）与「空响应打嗝」是两回事，处置也必须不同：
# 打嗝重试一次就好了；截断**原样重试必然再次截断**——同一个 prompt、同一个模型、
# 同样写超。典型场景：模型一轮里写一个 25KB 的大文件，输出打到
# max_tokens=20000 被切在工具调用的 JSON 中间 → 解析不出工具调用、正文也是空的 →
# 被判成打嗝 → 重试 → 再截断。两轮各约 8 分钟、产出为零，用户看到的是 16 分钟沉默。
_TRUNCATED_MAX_RETRIES = 2
_TRUNCATION_FINISH_REASONS = frozenset({"length", "max_tokens", "model_length"})
_TRUNCATION_NOTICE = (
    "[系统] 你上一轮的输出**超过了单轮长度上限，被从中间截断了**——所以那一轮什么都没生效"
    "（工具调用的 JSON 断在半路，解析不出来）。原样再写一遍只会再被截断一次。\n"
    "把它拆小再来：一次只写一个文件；单个文件很大就先写骨架、再用 edit_file/apply_patch "
    "分几次补内容；不要在一轮里同时写多个大文件。"
)
#: 只有思考、没有正文也没有工具调用时的提示。与上面那条分开：这里不是「写太长」，
#: 而是「想太久，预算全花在思考上了」——让它直接给结论，别再展开想。
_THINK_ONLY_NOTICE = (
    "[系统] 你上一轮**只产出了思考、没有任何正文和工具调用**——那一轮对外什么都没发生。"
    "思考内容也算在单轮长度上限里，想得太久就没有余量写答案了。\n"
    "这一轮直接给结论或直接调工具：先写要做的那一步，别再展开推演；"
    "确实需要很多步的，就只做第一步，做完再想下一步。"
)


def _finish_reason(response: Any) -> str:
    """尽力从 provider 的原始响应里取 finish_reason（取不到就返回空串，绝不猜）。

    各家形状不同：OpenAI 兼容在 ``choices[0].finish_reason``，Anthropic 在
    ``stop_reason``（截断是 ``"max_tokens"``），流式聚合的放在最后一个 chunk 里。
    """
    for obj in (getattr(response, "raw_completion", None),
                getattr(response, "raw_message", None)):
        if obj is None:
            continue
        reason = getattr(obj, "stop_reason", None)
        if isinstance(reason, str) and reason:
            return reason.lower()
        choices = getattr(obj, "choices", None)
        if isinstance(choices, (list, tuple)) and choices:
            reason = getattr(choices[0], "finish_reason", None)
            if isinstance(reason, str) and reason:
                return reason.lower()
        if isinstance(obj, dict):
            reason = obj.get("stop_reason") or (
                (obj.get("choices") or [{}])[0].get("finish_reason")
                if isinstance(obj.get("choices"), list) and obj["choices"] else None
            )
            if isinstance(reason, str) and reason:
                return reason.lower()
    return ""

RESULT_MAX_CHARS = 20000


# ── Utility functions (unchanged from old agent.py) ──

def _llm_endpoint(llm: Any) -> str:
    """The base URL that serves this LLM (unwrapping retry / proxy wrappers), or ""."""
    for _ in range(5):
        if llm is None:
            break
        cfg = getattr(llm, "_cfg", None) or getattr(llm, "config", None)
        url = getattr(cfg, "base_url", None)
        if url:
            return str(url)
        llm = getattr(llm, "inner", None) or getattr(llm, "_inner", None) or getattr(llm, "llm", None)
    return ""


def _truncate_result(output: Any, limit: int | None = RESULT_MAX_CHARS) -> str:
    """Cap a tool result before it enters history and the audit log (None = no cap). Keeps the
    head and the tail: errors and summaries are usually at the end."""
    s = str(output)
    if limit is None or limit <= 0 or len(s) <= limit:
        return s
    note = f"\n\n... ({len(s) - limit} of {len(s)} chars omitted) ...\n\n"
    head = max(0, (limit - len(note)) // 2)
    tail = max(0, limit - len(note) - head)
    return s[:head] + note + (s[-tail:] if tail else "")


def _tool_call_name(tool_call: Mapping[str, Any]) -> str:
    fn = tool_call.get("function")
    if isinstance(fn, Mapping):
        return str(fn.get("name") or "unknown")
    return str(tool_call.get("name") or "unknown")


def _tool_call_args(tool_call: Mapping[str, Any]) -> dict[str, Any]:
    fn = tool_call.get("function")
    if not isinstance(fn, Mapping):
        return {}
    args = fn.get("arguments")
    if isinstance(args, Mapping):
        return dict(args)
    if not isinstance(args, str):
        return {}
    text = args.strip()
    if not text:
        return {}
    try:
        loaded = json.loads(text)
        return dict(loaded) if isinstance(loaded, Mapping) else {}
    except Exception:
        try:
            repaired = text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
            loaded = json.loads(repaired)
            return dict(loaded) if isinstance(loaded, Mapping) else {}
        except Exception:
            return {}


def _sanitize_tool_calls(
    tool_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """消毒后的 tool_calls + 「有参数解析不了」的标志。

    标志走**返回值**而不是塞进 call 里：这些 dict 会原样进 assistant 消息、下一轮发回给
    供应商，多一个非标准字段可能直接把请求打挂。
    """
    out: list[dict[str, Any]] = []
    unparseable = False
    for tc in tool_calls:
        tc2: dict[str, Any] = dict(tc)
        fn = tc2.get("function")
        if isinstance(fn, Mapping):
            fn2 = dict(fn)
            args = fn2.get("arguments")
            if isinstance(args, Mapping):
                fn2["arguments"] = json.dumps(dict(args), ensure_ascii=False)
            elif isinstance(args, str):
                try:
                    json.loads(args)
                except Exception:
                    try:
                        repaired = args.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
                        json.loads(repaired)
                        fn2["arguments"] = repaired
                    except Exception:
                        # 参数解析不了，最常见的原因是**输出超长被截断**（JSON 断在半路）。
                        # 这里不做 json 修复：补全出来的 `content` 就是那半个文件，
                        # write_file 会当成功写下去、agent 继续往前走，交付一份残缺的稿子——
                        # 那是静默损坏，比报错严重得多。降成 {} 让必填校验去报，
                        # 同时留个标记，管线据此告诉模型「你是被截断了」而不是「你忘了填参数」
                        # （实测一条 "missing required parameter" 背后常是
                        #  completion_tokens=20000 打满上限）。
                        fn2["arguments"] = "{}"
                        unparseable = True
            elif args is None:
                fn2["arguments"] = "{}"
            tc2["function"] = fn2
        out.append(tc2)
    return out, unparseable


def _is_cancelled(token: CancellationToken | None) -> bool:
    return bool(token is not None and token.is_cancelled())


def _round_usage_payload(*, round_index: int, max_rounds: int, usage: dict[str, Any]) -> RoundUsageStatusPayload:
    def _g(*keys: str) -> int | None:
        for k in keys:
            if k in usage and usage[k] is not None:
                return int(usage[k])
        return None
    return RoundUsageStatusPayload(
        time_iso=datetime.now().isoformat(timespec="seconds"),
        round_index=round_index,
        round_number=round_index + 1,
        max_rounds=max_rounds,
        prompt_tokens=_g("prompt_tokens", "input"),
        completion_tokens=_g("completion_tokens", "output"),
        cache_read_tokens=_g("cache_read_tokens", "cache_read"),
        reasoning_tokens=_g("reasoning_tokens", "reasoning"),
    )


_STEER_SKIPPED = object()


def _consume_task_exception(task: asyncio.Future[Any]) -> None:
    """Retrieve a finished task's exception so cancelled/timed-out cleanup errors never leak."""
    if not task.cancelled():
        try:
            task.exception()
        except BaseException:
            pass


@dataclass
class _ToolOutcome:
    output: str
    failed: bool
    returned: bool = False
    stop_note: str = ""


# ── AgentPipeline ──
class AgentPipeline:
    """Agent loop as a pipeline of hookable phases.

    Attributes set by the caller (or by ``from_context``):
        llm, config, tool_registry, hooks, bus, ctx, session_id, stop_event

    Mutable session state:
        history, rounds_since_todo, system_prompt, runtime_tools
    """

    def __init__(
        self,
        *,
        llm: LLMService,
        config: AgentLoopConfig,
        tool_registry: ToolRegistry | None = None,
        hooks: AgentHooks,
        bus: AgentEventBus,
        ctx: ContextManager,
        session_id: str | None = None,
        stop_event: CancellationLike = None,
        sink: MessageSink | None = None,
        store: Any | None = None,
        drain_follow_ups: Any | None = None,
        drain_follow_ups_final: Any | None = None,
        steer_event: asyncio.Event | None = None,
    ) -> None:
        self.llm = llm
        self.config = config
        # design/188：pass_turn 永远在（宿主可以用同名工具覆盖说明和处理）。
        # 没有工具表 = 工具全由宿主执行（调用原样交回，pending_tools）：那种模式不补，宿主自己处理
        from power_loop.core.pass_turn import ensure_pass_turn
        self.tool_registry = ensure_pass_turn(tool_registry) if tool_registry is not None else None
        self.hooks = hooks
        self.bus = bus
        self.ctx = ctx
        self.session_id = session_id
        # Normalise to CancellationToken once; pipeline only ever sees this shape.
        self.cancel_token: CancellationToken = CancellationToken.from_any(stop_event)
        # Legacy attribute kept for hook ctx fields (RoundStartCtx.stop_event etc.).
        self.stop_event = stop_event if isinstance(stop_event, threading.Event) else None
        self.sink: MessageSink = sink if sink is not None else NullSink()
        self.store = store
        self._drain_follow_ups = drain_follow_ups
        self._drain_follow_ups_final = drain_follow_ups_final or drain_follow_ups
        # Set while an urgent inbox item waits undelivered: the tool batch starts nothing new;
        # the next round's drain delivers the item (and clears it).
        self._steer_event = steer_event
        self._model_policy_due = asyncio.Event()
        # design/124 §8.2: each running tool call's own stop token (child of the run's).
        self._tool_tokens: dict[asyncio.Future, CancellationToken] = {}

        self.runtime_tools = tool_registry.to_openai_tools() if tool_registry is not None else None
        from power_loop.runtime.tool_context import active_engine
        effective_context = getattr(active_engine.get(), 'config', config.tool_context)
        # Registered implementations own any model-facing context schema changes.
        if effective_context is not None and self.tool_registry is not None:
            import copy
            self.runtime_tools = copy.deepcopy(self.runtime_tools)
            from power_loop.runtime.tool_contracts import context_spec
            for spec in self.runtime_tools or []:
                fn = spec.get('function', {})
                registered = self.tool_registry.get(fn.get('name'))
                if registered is not None:
                    spec.update(context_spec(registered, spec))
        # Auto-inject tool catalog + skill section (M1.10). Built ONCE here and
        # frozen into self.system_prompt (a plain string — NOT self.history, so
        # the compactor never touches it). The assembly is shared with
        # StatefulAgentLoop.resolve_system_prompt (the preview) via this helper
        # so the live prompt and the preview can never drift. The session-level
        # prompt override is already resolved into config.system_prompt upstream.
        self.system_prompt = resolve_runtime_system_prompt(
            config.system_prompt,
            inject_tool_descriptions=config.inject_tool_descriptions,
            tool_catalog_header=config.tool_catalog_header,
            tool_registry=tool_registry,
            skills_dir=config.skills_dir,
        )
        self.history: list[LoopMessage] = []
        self._send_start_len: int = 0          # 6.27.0 本 send 在 history 里的起点（run() 设）
        self._send_baseline_prompt: int | None = None  # 6.27.0 本 send 第一轮的真实 prompt_tokens
        self._historical_end_idx: int | None = None
        self._round_limit: int = int(config.max_rounds)
        self._initial_round_index: int = 0
        self._capacity_blocked: str | None = None
        self._complete_decide_fires: int = 0
        self._image_rounds: dict[int, int] = {}
        # Monotonic per-session SEND index, set by the loop before run() (None when
        # unset, e.g. in tests). Stamped into each appended row's PERSISTED meta only
        # (never the in-memory/LLM message) so the transcript can delimit sends
        # authoritatively instead of heuristically. See _append_message.
        self.send_index: int | None = None
        # SCALE-4: self-invalidating running token estimate of self.history.
        # ``_tok_len`` is the history length ``_tok_total`` was computed for, or -1 when
        # dirty. The append path bumps it incrementally (O(1)/round); every wholesale
        # reassignment invalidates it; _estimate_history_tokens recomputes on any
        # length mismatch — so it is always correct, just cheaper on the common path.
        self._tok_total = 0
        self._tok_len = -1
        self.rounds_since_todo = 0
        self._completed_rounds = 0
        # Terminal-event bookkeeping (H1.5): emit SESSION_ENDED at most once, and
        # only after SESSION_STARTED, so an error-path finalize can't double-fire
        # or strand subscribers.
        self._session_started = False
        self._finalized = False

    # ── Helper: emit event ──

    def _emit(self, event_type: AgentEventType, data: BaseEventPayload,
              *, round_index: int | None = None, stream_id: str | None = None) -> None:
        self.bus.publish(AgentEvent(
            type=event_type,
            data=data,
            session_id=self.session_id,
            round_index=round_index,
            stream_id=stream_id,
        ))

    # ── Helper: run a write-path sink call (offloaded for real persistence) ──

    async def _emit_sink(self, fn: Any, *args: Any, **kwargs: Any) -> None:
        """Invoke an async write-path sink callback. The sink delegates to the async
        store, whose backend offloads blocking I/O itself (SQLite → threadpool; PG/MySQL
        → real async), so the event loop is never stalled. Awaited, so per-session
        ordering is preserved; the loop runs other sessions during the I/O."""
        await fn(*args, **kwargs)

    # ── Helper: audit ephemeral LLM_BEFORE hook injections ──

    @staticmethod
    def _summarize_hook_injection(
        final_messages: list[Any], pre_hook_ids: set[int] | None, mode: str
    ) -> dict[str, Any] | None:
        """Diff the post-LLM_BEFORE message list against the pre-hook identity snapshot to recover
        exactly the messages a hook injected this round, and summarize them for the hook_events
        audit. Returns None when auditing is off or nothing was injected. ``mode``: ``metadata``
        (no text) or ``full`` (include injected ``content``). Identity-diff (not a tail slice) so it
        captures both tail- and front-positioned injection."""
        if mode not in ("metadata", "full") or pre_hook_ids is None:
            return None
        injected_idx = [i for i, m in enumerate(final_messages) if id(m) not in pre_hook_ids]
        if not injected_idx:
            return None
        injected_set = set(injected_idx)
        orig_idx = [i for i in range(len(final_messages)) if i not in injected_set]
        # Rebind fail-safe: an LLM_BEFORE hook may REPLACE all or PART of ctx.messages with fresh
        # copies (legal per LlmBeforeCtx, though the builtin memory hook mutates in place). Those
        # copies are id-novel, so the identity diff would mislabel pre-existing turns as "injected"
        # — in `full` mode that would dump the conversation into the audit. A genuine injection is a
        # small minority of the request; so treat it as a rebind (record a small truthful marker, no
        # content) when NOTHING survived id-stable OR the id-novel messages are an implausible
        # majority. The >3 floor keeps short, legitimately memory-heavy sends from tripping it.
        rebound = (not orig_idx) or (
            len(injected_idx) > len(final_messages) / 2 and len(injected_idx) > 3
        )
        if pre_hook_ids and rebound:
            return {
                "hook_point": "LLM_BEFORE", "hook": "llm_before", "position": "unknown",
                "kind": "inject_unresolved",
                "payload": {
                    "v": 1, "items": [], "item_count": len(injected_idx), "total_chars": 0,
                    "rebound": True,
                },
            }
        items: list[dict[str, Any]] = []
        sources: set[str] = set()
        for i in injected_idx:
            m = final_messages[i]
            name = m.get("name") if isinstance(m, dict) else None
            content = m.get("content") if isinstance(m, dict) else None
            text = content if isinstance(content, str) else ("" if content is None else str(content))
            source = "builtin.memory_recall" if str(name or "").startswith("memory_") else "llm_before"
            sources.add(source)
            item: dict[str, Any] = {
                "role": (m.get("role") if isinstance(m, dict) else None),
                "name": name, "source": source, "chars": len(text),
            }
            if mode == "full":
                item["content"] = text
            items.append(item)
        # Tail when every injected item sits after every pre-existing message; else front/mixed.
        position = "tail" if (not orig_idx or min(injected_idx) > max(orig_idx)) else "front"
        hook = next(iter(sources)) if len(sources) == 1 else "llm_before"
        return {
            "hook_point": "LLM_BEFORE", "hook": hook, "position": position, "kind": "inject",
            "payload": {
                "v": 1, "items": items, "item_count": len(items),
                "total_chars": sum(int(it["chars"]) for it in items),
            },
        }

    # ── Helper: append message (with MESSAGE_APPEND hook) ──

    @staticmethod
    def _assistant_message(response: LLMResponse, text: str) -> LoopMessage:
        message: LoopMessage = {"role": "assistant", "content": text}
        if response.think:
            message["reasoning_content"] = response.think
        tb = getattr(response, "thinking_blocks", None)
        if tb:
            message["thinking_blocks"] = list(tb)
        return message

    async def _append_message(
        self,
        msg: LoopMessage,
        *,
        round_index: int | None = None,
        hook_injected: dict[str, Any] | None = None,
        round_usage: dict[str, Any] | None = None,
        cumulative_usage: dict[str, Any] | None = None,
        executed_rounds: int | None = None,
    ) -> bool:
        # An inbox delivery (design/124 §6) arrives with a private ``_inbox`` marker naming the
        # claimed inbox rows it carries. Strip it BEFORE hooks/history — the history row is sent
        # verbatim to the provider — and hand it only to the sink, which marks those rows
        # delivered in the same transaction as this transcript row.
        message = dict(msg)
        inbox = message.pop("_inbox", None)
        persisted_seq = message.pop("_persisted_seq", None)
        if persisted_seq is not None:
            # design 215 §7.4: a batch follow-up was already written atomically by the
            # claim transaction (merged user message + delivered inputs). It enters the
            # in-memory history and the sink's seq/projection maps WITHOUT a second write.
            self.history.append(message)
            _pc = message.get("content")
            if isinstance(_pc, list) and any(isinstance(b, dict) and b.get("type") == "attachment" for b in _pc):
                self._image_rounds[id(message)] = int(round_index or 0)
            if self._tok_len == len(self.history) - 1:
                self._tok_total += estimate_message_tokens(message)
                self._tok_len = len(self.history)
            note = getattr(self.sink, "note_persisted", None)
            if note is not None:
                note(persisted_seq, message, round_index=round_index, send_index=self.send_index)
            return True
        ctx = MessageAppendCtx(
            round_index=round_index or 0,
            message=message,
            session_id=self.session_id,
        )
        await self.hooks.run_typed_async(HookPoint.MESSAGE_APPEND, ctx)
        sink_msg = ctx.message
        if sink_msg.get("reasoning_content") or sink_msg.get("thinking_blocks"):
            sink_msg = {**sink_msg, "_reasoning_model": self.config.model
                or getattr(getattr(self.llm, "capabilities", None), "model", None) or ""}
        if self.send_index is not None:
            sink_msg = {**sink_msg, "send_index": self.send_index}
        if hook_injected is not None:
            sink_msg = {**sink_msg, "hook_injected": hook_injected}
        if round_usage:
            sink_msg = {**sink_msg, "_round_usage": round_usage}
        if cumulative_usage is not None:
            sink_msg = {**sink_msg, "_cumulative_usage": cumulative_usage}
        if executed_rounds is not None:
            sink_msg = {**sink_msg, "_executed_rounds": int(executed_rounds)}
        if inbox is not None:
            sink_msg = {**sink_msg, "inbox": inbox}
            # Persist the claim before admitting any text/images/token estimates
            # to the in-memory request. Only a proven stale claim is retryable.
            try:
                await self._emit_sink(self.sink.on_message_appended, sink_msg, round_index=round_index)
            except InboxClaimChanged:
                return False
        self.history.append(ctx.message)
        # 6.12.0 图片保留：记下「这一行是第几轮入的图」（旁路表，按对象身份；history 行原样发给
        # 供应商，不能夹私货字段）。
        _c = ctx.message.get("content")
        if isinstance(_c, list) and any(isinstance(b, dict) and b.get("type") == "attachment" for b in _c):
            self._image_rounds[id(ctx.message)] = int(round_index or 0)
        # SCALE-4: keep the token estimate current incrementally on the hot append path
        # — only when the cache was already in sync (else leave it for a full recompute).
        if self._tok_len == len(self.history) - 1:
            self._tok_total += estimate_message_tokens(ctx.message)
            self._tok_len = len(self.history)
        # Carry the send_index (and hook-injection audit) to the sink — but ONLY on the copy handed
        # to the sink, never on ctx.message (which lives in self.history and is sent verbatim to the
        # LLM; an unknown field would leak / break the provider). The sink persists send_index into
        # the messages.send_index column and hook_injected into the hook_events table; neither
        # reaches the LLM.
        if inbox is None:
            await self._emit_sink(self.sink.on_message_appended, sink_msg, round_index=round_index)
        return True

    async def _append_drained(self, drained: list[LoopMessage], *, round_index: int) -> int:
        """Reclaim stale batches at most three times, without dispatching a model."""
        committed = 0
        for attempt in range(3):
            stale = False
            for msg in drained:
                if await self._append_message(msg, round_index=round_index):
                    committed += 1
                else:
                    stale = True
            if not stale or attempt == 2 or self._drain_follow_ups is None:
                break
            drained = await self._drain_follow_ups()
        return committed

    # ── Urgent messages ──

    STEER_SKIP_REASON = "为先处理用户的新消息，这个调用没有执行；需要的话重新调用"

    def _steer_pending(self) -> bool:
        ev = self._steer_event
        return ev is not None and ev.is_set()

    def _interrupt_mode(self, tool_name: str) -> str:
        reg = self.tool_registry
        rt = reg.get(tool_name) if reg is not None else None
        definition = getattr(rt, "definition", None) if rt is not None else None
        return str(getattr(definition, "interrupt", "finish") or "finish")

    async def _race(
        self, work: asyncio.Future, *, policy_deadline: bool = False,
        tool_stop: asyncio.Future[ControlledLoopStop] | None = None,
    ) -> tuple[Any, str]:
        """Await ``work`` unless a stop (or the policy deadline) arrives first.
        ``(result, "done")`` when it finished (its exception propagates); ``(None, "stop")`` /
        ``(None, "policy_deadline")`` otherwise. A sibling's controlled stop raises the
        original exception. On either kind of stop, the caller settles unfinished work."""
        waiters: dict[str, asyncio.Future] = {}
        if not self.cancel_token.is_never:
            waiters["stop"] = asyncio.ensure_future(self.cancel_token.wait())
        if policy_deadline:
            waiters["policy_deadline"] = asyncio.ensure_future(self._model_policy_due.wait())
        if not waiters and tool_stop is None:
            return await work, "done"
        waiting = {work, *waiters.values()}
        if tool_stop is not None:
            waiting.add(tool_stop)
        try:
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # We are being cancelled (a stop, shutdown): take the work down WITH us and let
            # it finish its own cleanup first — a model call records its (estimated) usage
            # and closes its stream in its cancel path; leaving that to run after we are gone
            # reorders events and can lose the accounting entirely.
            for w in waiters.values():
                w.cancel()
            work.cancel()
            done_cancel, _ = await asyncio.wait({work}, timeout=5)
            if work in done_cancel:
                _consume_task_exception(work)
            else:
                work.add_done_callback(_consume_task_exception)
            raise
        for w in waiters.values():
            if w not in done:
                w.cancel()
        if tool_stop is not None and tool_stop in done:
            raise tool_stop.result()
        if work in done:
            return work.result(), "done"
        if "stop" in waiters and waiters["stop"] in done:
            return None, "stop"
        return None, "policy_deadline"

    def _start_tool(
        self, tool_name: str, tool_args: dict[str, Any], sem: asyncio.Semaphore | None = None,
        *, tool_call_id: str | None = None, count: bool = True,
        tool_stop: asyncio.Future[ControlledLoopStop] | None = None,
        check_steer: bool = False,
        emit_started_round: int | None = None,
    ) -> asyncio.Future:
        """Run one tool call as its own task with its OWN stop token (a child of the run's —
        design/124 §8.2), exposed to the handler as the current cancel token. Stopping the run
        reaches it; stopping just this call leaves the run alone."""
        tok = self.cancel_token.child()
        assistant_seq = getattr(self.sink, "persisted_assistant_seq", None)

        async def invoke() -> Any:
            if tool_stop is not None and tool_stop.done():
                return None
            if check_steer and self._steer_pending():
                return _STEER_SKIPPED
            if emit_started_round is not None:
                self._emit(
                    AgentEventType.TOOL_CALL_STARTED,
                    ToolCallStartedPayload(
                        name=tool_name, tool_input=tool_args, tool_call_id=tool_call_id or "",
                    ),
                    round_index=emit_started_round,
                )
            task = asyncio.current_task()
            assert task is not None
            self._tool_tokens[task] = tok
            try:
                return await self.execute_tool(
                    tool_name, tool_args, count=count, cancel_token=tok,
                    tool_call_id=tool_call_id, assistant_seq=assistant_seq,
                )
            except ControlledLoopStop as stop:
                # Latch before releasing the semaphore so its waiters cannot start.
                if tool_stop is not None and not tool_stop.done():
                    tool_stop.set_result(stop)
                raise
            finally:
                self._tool_tokens.pop(task, None)

        async def _run() -> Any:
            if sem is None:
                return await invoke()
            async with sem:
                return await invoke()

        return asyncio.ensure_future(_run())

    async def _settle_stopped_tool(
        self, work: asyncio.Future, mode: str, *, controlled: ControlledLoopStop | None = None,
    ) -> _ToolOutcome:
        """The run was stopped while this tool ran (design/124 §8.4). Mechanical, bounded:
        ``abort`` → cancel now; a sub-task (``background``: its child token is already flipped,
        it winds itself down) → up to ``subtask_s``; ``finish`` → up to ``finish_tool_s`` for its
        real result. Past the limit the call is cancelled and the model is told so."""
        pol = self.config.stop_policy
        label = (f"执行停止（{controlled.reason}）" if controlled is not None
                 else f"用户要求停止（{self.cancel_token.reason}）")
        if mode == "abort":
            work.cancel()
            done, _ = await asyncio.wait({work}, timeout=pol.abort_tool_s)
            if work in done:
                _consume_task_exception(work)
            else:
                work.add_done_callback(_consume_task_exception)
            return _ToolOutcome(f"[stopped: {label}，这个调用已中止，结果没有产生。]", False)
        grace = pol.subtask_s if mode == "background" else pol.finish_tool_s
        done, _ = await asyncio.wait({work}, timeout=grace)
        if work in done and not work.cancelled():
            stop_note = f"[stopped: {label}；这个调用在停止前收了尾，下面是它交回的结果]\n"
            try:
                res = work.result()
            except Exception as exc:  # noqa: BLE001
                return _ToolOutcome(f"Error: {exc}", True, stop_note=stop_note)
            if res is None or res is _STEER_SKIPPED:
                return _ToolOutcome(f"[stopped: {label}，这个调用未启动。]", False)
            out, failed = res
            return _ToolOutcome(out, failed, returned=not failed, stop_note=stop_note)
        work.cancel()
        done_abort, _ = await asyncio.wait({work}, timeout=pol.abort_tool_s)
        if work in done_abort:
            _consume_task_exception(work)
        else:
            work.add_done_callback(_consume_task_exception)
        return _ToolOutcome(f"[stopped: {label}；这个调用 {grace:.0f} 秒内没有结束，已强制中止，"
                            "结果不完整或没有。]", False)

    async def _after_tool(
        self, call: dict[str, Any], before: ToolBeforeCtx, output: str, failed: bool, round_idx: int,
    ) -> ToolAfterCtx:
        ctx = ToolAfterCtx(
            round_index=round_idx, tool_call=call, tool_name=before.tool_name, tool_args=before.tool_args,
            output=output, failed=failed,
        )
        await self.hooks.run_typed_async(HookPoint.TOOL_AFTER, ctx)
        return ctx

    async def _record_tool_result(
        self, tool_call_id: str, ctx: ToolBeforeCtx, output: str, failed: bool, round_idx: int,
    ) -> None:
        from power_loop.runtime.tool_contracts import format_result

        if failed:
            self._emit(AgentEventType.TOOL_CALL_FAILED,
                       ToolCallFailedPayload(name=ctx.tool_name, output=output, tool_input=ctx.tool_args,
                                             tool_call_id=tool_call_id), round_index=round_idx)
        self._emit(AgentEventType.TOOL_CALL_COMPLETED,
                   ToolCallCompletedPayload(name=ctx.tool_name, output=output, tool_input=ctx.tool_args,
                                            tool_call_id=tool_call_id, failed=failed),
                   round_index=round_idx)
        stored_output = _truncate_result(output, self.config.tool_result_max_chars)
        reg_tool = self.tool_registry.get(ctx.tool_name) if self.tool_registry is not None else None
        stored_output = format_result(reg_tool, str(output),
            self.config.tool_result_max_chars or 20000) or stored_output
        await self._append_message(
            {"role": "tool", "tool_call_id": tool_call_id, "name": ctx.tool_name, "content": stored_output},
            round_index=round_idx,
        )

    async def _stop_tool_batch(
        self, calls: Sequence[dict[str, Any]], start: int,
        pending: dict[int, tuple[asyncio.Future | None, ToolBeforeCtx]],
        stop: ControlledLoopStop, round_idx: int,
        *, signal: asyncio.Future[ControlledLoopStop] | None = None,
    ) -> Never:
        if signal is not None:
            if not signal.done():
                signal.set_result(stop)
            stop = signal.result()

        async def settle(work: asyncio.Future | None, ctx: ToolBeforeCtx) -> _ToolOutcome | None:
            try:
                if work is None:
                    raise stop  # The serial call raised directly in the loop.
                if work.done():
                    result = None if work.cancelled() else work.result()
                    if result is None or result is _STEER_SKIPPED:
                        return None
                    output, failed = result
                    return _ToolOutcome(output, failed, returned=not failed)
                token = self._tool_tokens.get(work)
                if token is None:
                    work.cancel()  # Still waiting for a slot.
                    done_w, _ = await asyncio.wait({work}, timeout=self.config.stop_policy.abort_tool_s)
                    if work in done_w:
                        _consume_task_exception(work)
                    else:
                        work.add_done_callback(_consume_task_exception)
                    return None
                token.cancel(stop.reason)
                return await self._settle_stopped_tool(work, self._interrupt_mode(ctx.tool_name), controlled=stop)
            except ControlledLoopStop as rejected:
                return _ToolOutcome(f"[stopped: {rejected.reason}] {rejected.message}".rstrip(), True)
            except Exception as exc:  # noqa: BLE001 — preserve a completed sibling's failure
                return _ToolOutcome(f"Error: {exc}", True)

        remaining = {i: entry for i, entry in pending.items() if i >= start}
        results = await asyncio.gather(*(settle(*entry) for entry in remaining.values()))
        by_index = dict(zip(remaining, results, strict=True))
        for i, call in enumerate(calls[start:], start=start):
            outcome = by_index.get(i)
            if outcome is None:
                await self._resolve_skipped_tool_calls([call], reason=stop.reason, round_idx=round_idx)
            else:
                before = remaining[i][1]
                output, failed = outcome.output, outcome.failed
                if outcome.returned:
                    after = await self._after_tool(call, before, output, failed, round_idx)
                    output, failed = after.output, after.failed
                await self._record_tool_result(
                    str(call.get("id") or ""), before, outcome.stop_note + output, failed, round_idx,
                )
        self._completed_rounds = round_idx + 1
        raise stop

    async def _resolve_skipped_tool_calls(
        self, skipped: Sequence[Mapping[str, Any]], *, reason: str, round_idx: int
    ) -> None:
        """Append a synthetic ``tool`` message for each un-executed tool_call.

        When the tool loop exits early (TOOL_AFTER BREAK, or a user-input request
        batched before later tool_calls), the remaining tool_calls would otherwise
        be left without responses — a protocol-invalid sequence the provider
        rejects (and a session left wrongly 'pending'). This resolves them.
        """
        for tc in skipped:
            await self._append_message(
                {
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or ""),
                    "name": _tool_call_name(tc),
                    "content": f"[skipped: {reason}]",
                },
                round_index=round_idx,
            )

    # ── Helper: finalize session ──

    async def _finalize(self, reason: str, *, final_text: str | None = None,
                        rounds: int | None = None, remember: bool = True) -> None:
        if self._finalized:
            return  # idempotent: SESSION_ENDED fires exactly once per run
        self._finalized = True
        if rounds is not None:
            self._completed_rounds = rounds
        ctx = SessionEndCtx(
            scope="main", reason=reason,
            messages=self.history, final_text=final_text,
        )
        await self.hooks.run_typed_async(HookPoint.SESSION_END, ctx)
        self._emit(AgentEventType.SESSION_ENDED, SessionEndedPayload(reason=reason))
        if remember:
            await self._maybe_remember(reason=reason, final_text=final_text or "")

    async def _emit_error_terminal(self, exc: BaseException) -> None:
        """Emit the ``AGENT_ERROR`` channel + a terminal ``SESSION_ENDED`` after an
        unexpected exception escaped :meth:`run` (a raising hook, sink, prepare_round,
        store I/O …). Subscribers that saw ``SESSION_STARTED`` would otherwise be
        stranded with no terminal, and the documented ``AGENT_ERROR`` channel would
        stay dead code (H1.5).

        Best-effort and self-guarding: it must NEVER mask the original exception, so
        every step is wrapped and the caller re-raises ``exc`` after this returns.
        """
        try:
            self._emit(
                AgentEventType.AGENT_ERROR,
                AgentErrorPayload(error=str(exc), error_type=type(exc).__name__),
            )
        except Exception:  # noqa: BLE001
            logger.exception("AGENT_ERROR emit failed for session %s", self.session_id)
        if not self._session_started:
            return  # no start was observed → nothing to terminate
        try:
            await self._finalize("error")
        except Exception:  # noqa: BLE001 — a SESSION_END hook / remember may itself raise
            logger.exception("error-path finalize failed for session %s", self.session_id)
            # Guarantee a terminal event even if the SESSION_END hook raised before
            # _finalize could emit it.
            try:
                self._emit(AgentEventType.SESSION_ENDED, SessionEndedPayload(reason="error"))
            except Exception:  # noqa: BLE001
                pass

    # ── Memory: remember at end (M1.9) ──
    #
    # Recall is no longer a hardcoded step here. It is the built-in
    # ``MemoryRecallHook`` (an LLM_BEFORE hook registered by StatefulAgentLoop)
    # which injects recalled memory EPHEMERALLY at the per-call request tail —
    # never into ``self.history`` / the store — so the prompt prefix stays
    # append-only and prefix-cacheable, and there is no index↔seq realignment
    # (``sink.on_messages_inserted`` is therefore gone). See runtime.memory.

    async def _maybe_remember(self, *, reason: str, final_text: str) -> None:
        provider = self.config.memory
        if provider is None:
            return
        snapshot = MemorySnapshot(
            session_id=self.session_id or "",
            messages=list(self.history),
            final_text=final_text,
            rounds=self._completed_rounds,
            status=reason,
        )
        try:
            await provider.remember(snapshot=snapshot, session_id=self.session_id)
        except Exception as exc:
            self._emit(
                AgentEventType.MEMORY_FAILED,
                MemoryFailedPayload(
                    phase="remember", error_type=type(exc).__name__,
                    error_message=str(exc)[:500],
                ),
            )

    def _log_send_summary(self, status: str, rounds: int) -> None:
        """一个 send 跑完记一行：轮数、上下文从多大涨到多大、这一程重发了多少、大头是谁。

        为什么值得单独记：账单和体感都由「轮数 × 每轮上下文」决定，而这两个数过去哪个都不落日志。
        真实经历：一次排查里，要回答「这一程为什么烧了 900 万 token」，只能去 docker logs 里
        grep 每一轮的 token_usage 再手工求和——而那时候日志可能已经滚掉了。
        """
        try:
            usage = dict(self.ctx.usage_totals or {})
            total_in = int(usage.get("prompt_tokens", 0) or 0)
            real = int((self.ctx.token_usage or {}).get("prompt_tokens", 0) or 0)
            base = self._send_baseline_prompt
            start_i = min(int(getattr(self, "_send_start_len", 0) or 0), len(self.history))
            logger.info(
                "send done: %s in %d rounds (send %s) | 上下文 %s → %s | 本程累计重发 %d token"
                "（均 %d/轮）| 大头: %s",
                status, rounds, self.send_index,
                f"{int(base):,}" if base else "?", f"{real:,}" if real else "?",
                total_in, total_in // max(1, rounds), self._context_profile(start_i),
            )
        except Exception:  # noqa: BLE001 — 日志永远不该弄挂一次正常收尾
            logger.debug("send summary log failed", exc_info=True)

    def _make_result(self, status: str, *, final_text: str = "", rounds: int = 0,
                     pending_tool_calls: list | None = None) -> AgentLoopResult:
        self._completed_rounds = rounds  # for MemorySnapshot
        self._log_send_summary(status, rounds)
        st = getattr(self, "_pass_state", None) or {}
        texts = list(getattr(self, "_step_texts", []) or [])
        # Recover an earlier answer only within the latest input. A queued
        # correction followed by an empty pass must not reuse stale text.
        if st.get("passed") and not final_text and texts:
            for message in reversed(self.history):
                if message.get("role") == "user":
                    break
                content = message.get("content")
                if (
                    message.get("role") == "assistant"
                    and message.get("_guard_rejected") is not True
                    and isinstance(content, str)
                    and content.strip()
                ):
                    final_text = content.strip()
                    break
        return AgentLoopResult(
            status=status,  # type: ignore[arg-type]
            final_text=final_text,
            rounds=max(0, rounds - getattr(self, "_initial_round_index", 0)),
            pending_tool_calls=pending_tool_calls or [],
            messages=self.history,
            usage=dict(self.ctx.usage_totals),
            tool_calls=int(self.ctx.tool_calls),
            passed=bool(st.get("passed")),
            pass_reason=st.get("reason"),
            new_input_after_pass=bool(st.get("new_input_after_pass")),
            texts=texts,
        )

    # ══════════════════════════════════════════════════════════════
    # Phase methods — pure business logic with explicit parameters.
    # Hook orchestration is handled entirely by run().
    # ══════════════════════════════════════════════════════════════

    _IMAGE_RETIRED_MARK = "[image retired"

    def _retire_stale_images(self, round_index: int, keep_rounds: int) -> int:
        """把当前 send 里「入上下文已超过 keep_rounds 轮」的图片附件块在内存里换成占位文字。

        图片行是 user 行（图片工具 / 用户发图），带 ``round_index``（``_append_message`` 记的）。
        第 r 轮入的图在第 r+keep_rounds 轮之前都以原图参与请求，之后换成
        ``[image retired: <name> — 已看过；需要时按原坐标回取图片]``。不改 pl_messages、不改行数。
        返回替换了几个块。"""
        n = 0
        rounds = getattr(self, "_image_rounds", None) or {}
        if not rounds:
            return 0
        # A model that cannot see images was shown a "you did not see it" placeholder, not the
        # picture — retiring it as "已看过" would tell it the opposite. Unknown → the old wording.
        caps = getattr(self.llm, "capabilities", None)
        if caps is not None and hasattr(caps, "for_model"):
            caps = caps.for_model(self.config.model)
        blind = caps is not None and getattr(caps, "supports_image_input", None) is not True
        for m in self.history:
            mid = id(m)
            r = rounds.get(mid)
            if r is None:
                continue
            c = m.get("content")
            if not isinstance(c, list) or not any(isinstance(b, dict) and b.get("type") == "attachment" for b in c):
                rounds.pop(mid, None)
                continue
            if round_index - int(r) < keep_rounds:
                continue
            new_blocks = []
            for b in c:
                if isinstance(b, dict) and b.get("type") == "attachment":
                    raw_att = b.get("attachment")
                    att: dict[str, Any] = raw_att if isinstance(raw_att, dict) else {}
                    name = str(att.get("name") or att.get("filename") or att.get("path") or att.get("ref") or "image")
                    name = name.rsplit("/", 1)[-1]
                    # keep the host's recall coordinate (file_uuid=…) — it is how the image is fetched again
                    coord = f" · {att['ref']}" if att.get("ref") else ""
                    if blind and att.get("kind") == "image":
                        tail = "当前模型看不了图片，没看到过它的内容"
                    else:
                        tail = "已看过；需要时按原坐标回取图片"
                    new_blocks.append({"type": "text",
                                       "text": f"{self._IMAGE_RETIRED_MARK}: {name}{coord} — {tail}]"})
                    n += 1
                else:
                    new_blocks.append(b)
            m["content"] = new_blocks
            rounds.pop(mid, None)
        if n:
            logger.info("image retention: retired %d image block(s) older than %d round(s) (round %d)",
                        n, keep_rounds, round_index)
        return n

    _DISTILL_MARK = "[distilled #"

    def _context_profile(self, start: int, limit: int = 4) -> str:
        """本 send 的上下文被谁占着——`工具名:来源=字符数`，最大的几个。

        排查上下文暴涨时，第一个要问的问题是「大头在哪」，而这个问题过去只能靠事后翻
        pl_messages 手工统计（真实经历：一次排查里，答案是 write_file 的**调用参数**占了
        全部参数字符的 66%，而它的回执只有一句「Wrote 4628 bytes」——光看回执永远看不出来）。
        所以这里把两块分开算：`args` 是 assistant 的 tool_calls 参数，`res` 是工具回执。

        只在保险丝触发那一轮算一次，O(本 send 行数)，不进热路径。
        """
        buckets: dict[str, int] = {}
        for m in self.history[start:]:
            role = m.get("role")
            if role == "tool":
                name = str(m.get("name") or "tool")
                buckets[f"res:{name}"] = buckets.get(f"res:{name}", 0) + len(str(m.get("content") or ""))
            elif role == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = (tc or {}).get("function") or {}
                    raw = fn.get("arguments")
                    if isinstance(raw, str):
                        k = f"args:{fn.get('name') or 'tool'}"
                        buckets[k] = buckets.get(k, 0) + len(raw)
        top = sorted(buckets.items(), key=lambda kv: -kv[1])[:limit]
        return " ".join(f"{k}={v // 1000}K" for k, v in top if v >= 1000) or "(无大项)"

    def _distill_oldest_tool_rows(self, batch: int, hot_tail: int, *, target_tokens: int | None = None) -> int:
        """Distill complete calls oldest first; ``batch`` is ignored for compatibility.

        Protect invocation IDs, not result rows: parallel results may arrive out of order.
        Only replace in-memory copies, keeping persisted audit records and seq alignment intact.
        """
        rep = self.config.representation
        distill = getattr(rep, "distill_tool_call", None)
        if distill is None:
            return 0
        seqs = getattr(self.sink, "_history_seqs", None) or []
        start = min(int(getattr(self, "_send_start_len", 0) or 0), len(self.history))
        calls: list[tuple[str, int, int]] = []
        results: dict[str, deque[int]] = {}
        for i in range(start, len(self.history)):
            row = self.history[i]
            if row.get("role") == "assistant":
                for j, tc in enumerate(row.get("tool_calls") or []):
                    if tc.get("id"):
                        calls.append((str(tc["id"]), i, j))
            elif row.get("role") == "tool":
                results.setdefault(str(row.get("tool_call_id") or ""), deque()).append(i)
        protected = {cid for cid, _, _ in calls[-hot_tail:]} if hot_tail > 0 else set()
        # Optional host protection for individual calls (e.g. bash loading persistent skills).
        protected.update(getattr(self, "_context_protected_call_ids", ()))
        keep = set(self.config.insend_distill_keep_tools or ())
        freed_chars = 0
        for cid, i, j in calls:
            bucket = results.get(cid)
            if not bucket:
                continue
            ri = bucket.popleft()
            if cid in protected:
                continue
            content = self.history[ri].get("content")
            tc = self.history[i]["tool_calls"][j]
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            name = str(fn.get("name") or "tool")
            if (
                name in keep
                or not isinstance(content, str)
                or not isinstance(raw, str)
                or content.startswith(self._DISTILL_MARK)
                or content.startswith("[archived from ")
            ):
                continue
            from power_loop.contracts.context_policy import contains_preserve_marker
            from power_loop.runtime.representation import (
                _clean_args_dict,
                has_legacy_placeholder,
                summarize_tool_args,
            )

            if contains_preserve_marker(content):
                continue
            try:
                args = json.loads(raw) if raw.strip() else {}
                if name == "bash" and isinstance(args, dict) and args.get("context_policy") == "keep":
                    continue
                line = distill(name, args, content, getattr(self, "tool_registry", None))
            except Exception:  # a broken projector must not stop the run or starve later calls
                logger.warning("in-send distillation failed for %s", name, exc_info=True)
                continue
            clean_args = _clean_args_dict(args) if isinstance(args, dict) else {}
            safe_args = {k: v for k, v in clean_args.items() if not has_legacy_placeholder(v)}
            input_cue = (
                summarize_tool_args(safe_args, preview_chars=64, max_summary_chars=160)
                if safe_args
                else ""
            )
            input_part = f"; input: {input_cue}" if input_cue else ""
            # recall_send needs the result row; it includes the matching call arguments.
            seq = seqs[ri] if ri < len(seqs) else None
            if self.send_index is not None and seq is not None:
                header = (
                    f"[archived from send #{self.send_index} seq={seq}{input_part}; "
                    f"call recall_send(send_index={self.send_index}, seq={seq}) for full args & output]"
                )
            elif self.send_index is not None:
                header = (
                    f"[archived from send #{self.send_index}{input_part}; "
                    f"call recall_send(send_index={self.send_index}) for full args & output]"
                )
            else:
                header = f"[archived from current send{input_part}]" if input_part else "[archived from current send]"
            new_content = f"{header}\n{line}"
            # Anti-imitation (Design 288 §5.3): NEVER inject synthetic keys (_distilled) into arguments!
            new_raw = "{}"
            saved = len(raw) + len(content) - len(new_raw) - len(new_content)
            if saved <= 0:
                continue
            new_calls = list(self.history[i]["tool_calls"])
            new_calls[j] = {**tc, "function": {**fn, "arguments": new_raw}}
            self.history[i] = {**self.history[i], "tool_calls": new_calls}
            self.history[ri] = {**self.history[ri], "content": new_content}
            self._tok_len = -1
            freed_chars += saved
            if target_tokens is not None and freed_chars // 4 >= target_tokens:
                break
        return freed_chars // 4

    def _estimate_history_tokens(self) -> int:
        """Current history token estimate, maintained incrementally (SCALE-4).

        Returns the cached total when it is still in sync with ``self.history``
        (the append path keeps it current); otherwise recomputes from scratch — which
        covers folds, recall front-inserts, run-start, and any hook that replaced the
        list. Correct by construction: a stale cache is detected by the length check or
        an explicit invalidation, never trusted blindly.
        """
        if self._tok_len != len(self.history):
            self._tok_total = estimate_tokens(self.history)
            self._tok_len = len(self.history)
        return self._tok_total

    async def prepare_round(self, round_index: int) -> None:
        """Prepare a new round: todo reminders, then run the pluggable
        compactor if one is configured on the loop config."""
        # Microcompact (dump old large tool outputs to disk + leave a short
        # pointer — orthogonal to LLM-based compaction). OFF by default as of
        # 3.1.x; opt in via config.microcompact_enabled. See AgentLoopConfig.
        # ── 6.12.0 图片看过即撤：入上下文超过 image_retention_rounds 轮的 attachment 块换成占位文字 ──
        irr = self.config.image_retention_rounds
        if irr is not None and int(irr) > 0 and self._retire_stale_images(round_index, int(irr)):
            self._tok_len = -1

        from power_loop.runtime.tool_context import active_engine
        context_engine = active_engine.get()
        if context_engine is not None:
            retired = await context_engine.prepare_history(self, "age_retirement")
            if retired:
                self._tok_len = -1
            anchor = getattr(self, "_tool_context_prompt_anchor", None)
            if anchor is not None:
                self._context_prompt_tokens_estimate = max(
                    0, anchor[0] + self._estimate_history_tokens() - anchor[1])

        if context_engine is not None:
            # The in-send fuse (trigger/target, two levels). The only fuse when tool context is on.
            from power_loop.runtime.tool_archive import manage_capacity
            await manage_capacity(context_engine, self)

        # Without tool context: the plain fuse over total prompt size (fixed prompt + history).
        dt = self.config.insend_distill_tokens
        if context_engine is None and dt is not None and int(dt) > 0 and (
            round_index > 0 or getattr(self, "_context_prompt_tokens_estimate", None) is not None
        ):
            cur_hist_tok = self._estimate_history_tokens()
            anchored_prompt = int(getattr(self, "_last_full_prompt_tokens", 0) or 0)
            anchored_hist = int(getattr(self, "_last_full_history_tokens", 0) or 0)
            if anchored_prompt and self._send_baseline_prompt is None:
                self._send_baseline_prompt = anchored_prompt  # diagnostics only; never subtracted from trigger
            # Optional host estimate after context retirement. Never mutate provider
            # usage: the latter is billing evidence for the previous request.
            current_estimate = getattr(self, "_context_prompt_tokens_estimate", None)
            if current_estimate is not None:
                total = max(0, int(current_estimate))
            elif anchored_prompt > 0:
                total = max(0, anchored_prompt + (cur_hist_tok - anchored_hist))
            else:
                total = estimate_prompt_tokens(
                    messages=self.history,
                    system_prompt=self.system_prompt,
                    tools=getattr(self, "runtime_tools", None),
                )
            if total >= int(dt):
                # 15% hysteresis target (Spec 04 §1.5 / Design 288 §5.3) to protect KV cache
                target_tok = max(1, total - int(int(dt) * 0.85))
                freed = self._distill_oldest_tool_rows(
                    0, int(self.config.insend_distill_hot_tail or 0),
                    target_tokens=target_tok,
                )
                if freed:
                    self._tok_len = -1
                logger.info("insend distill: total prompt %d >= %d; freed ~%d tokens",
                            total, int(dt), freed)
        if self.config.microcompact_enabled:
            self.ctx.microcompact(
                self.history,
                size_limit=self.config.microcompact_size_limit,
                hot_tail=self.config.microcompact_hot_tail,
                spill_dir=self.config.microcompact_spill_dir,
            )
            # microcompact mutates message CONTENT in place (shrinks it) without
            # changing len(self.history), so the SCALE-4 incremental estimate would
            # stay stale-high and over-trigger LLM-summary compaction. Invalidate it.
            self._tok_len = -1

    async def _runtime_messages_for_round(self, round_index: int) -> list[LoopMessage]:
        """Build transient runtime-state messages for the next LLM call.

        Current state projections are ephemeral. Completed background tool results
        opt into durable history with ``_persist`` so later sends retain their
        original-tool summary after the notification is acknowledged.
        """
        if self.store is None or self.session_id is None:
            todo_snap = self.ctx.todo.snapshot_for_prompt()
            return [{"role": "user", "content": todo_snap, "_ephemeral_tail": True}] if todo_snap else []

        messages: list[LoopMessage] = []
        # A projection is only "consumed" once the model saw it: projectors hand back a private
        # ``_ack`` marker, stripped here and settled by _acknowledge_runtime() after a SUCCESSFUL
        # LLM call. A failed call leaves nothing acknowledged, so the next round re-projects.
        self._pending_acks = []
        for projector in self.config.runtime_projectors:
            projected = await projector.project(
                store=self.store,
                session_id=self.session_id,
                round_index=round_index,
                context=self.ctx,
            )
            for msg in projected:
                m = dict(msg)
                ack = m.pop("_ack", None)
                if ack is not None and hasattr(projector, "acknowledge"):
                    self._pending_acks.append((projector, ack))
                if m.pop("_persist", False):
                    if not any(_persist_key(old) == _persist_key(m) for old in self.history):
                        await self._append_message(m, round_index=round_index)
                else:
                    m["_ephemeral_tail"] = True
                    messages.append(m)
        self.store.note_model_versions(self.session_id)
        return messages

    async def _acknowledge_runtime(self) -> None:
        """Settle this round's projection acks (the model saw the projected state)."""
        pending, self._pending_acks = getattr(self, "_pending_acks", []), []
        for projector, ack in pending:
            try:
                await projector.acknowledge(store=self.store, session_id=self.session_id, ack=ack)
            except Exception:  # an ack failure only means the state is shown once more
                logger.warning("runtime projection ack failed", exc_info=True)

    async def _runtime_work_after_model(self):
        for projector in (self.config.runtime_projectors if self.store is not None else ()):
            recheck = getattr(projector, "requires_round", None)
            if recheck is not None and await recheck(store=self.store, session_id=self.session_id):
                return True
        return False

    async def call_llm(
        self,
        round_index: int,
        *,
        messages: list[LoopMessage],
        system_prompt: str,
        tools: list[dict[str, Any]] | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        """Call the LLM and return its response.

        If ``config.retry_policy`` is set, transient failures retry under
        :func:`with_retry`; exhaustion raises :class:`LLMRetryExhausted` /
        :class:`LLMTimeout`, which :meth:`run` catches and degrades from.
        Cancellation during retry sleep raises :class:`CancellationRequested`.
        """
        # What THIS attempt has streamed so far — the only record of billed output if the call
        # dies before its final (usage-carrying) chunk (design/124 §10). Reset per attempt.
        streamed: dict[str, list[str]] = {"text": [], "think": []}

        active_budget: list[asyncio.Timeout | None] = [None]

        def _disarm_stream_budget() -> None:
            b = active_budget[0]
            if b is not None:
                active_budget[0] = None
                try:
                    b.reschedule(None)
                except RuntimeError:
                    pass

        def _on_delta(text: str) -> None:
            if text:
                _disarm_stream_budget()
                streamed["text"].append(text)
                self._emit(AgentEventType.STREAM_DELTA,
                           StreamDeltaPayload(text=text, is_think=False),
                           round_index=round_index, stream_id="main")

        def _on_think(text: str) -> None:
            if text:
                _disarm_stream_budget()
                streamed["think"].append(text)
                self._emit(AgentEventType.STREAM_THINK_DELTA,
                           StreamDeltaPayload(text=text, is_think=True),
                           round_index=round_index, stream_id="main")

        from power_loop.runtime.history_sanitize import (
            fold_tool_rounds_with_messages,
            sanitize_request_messages,
        )
        from power_loop.runtime.retry import request_repair_kind
        model_name = (self.config.model
                      or getattr(getattr(self.llm, "capabilities", None), "model", None) or "")
        self._last_llm_request_only_retry = False
        orig_input_messages = list(messages)
        orig_system_prompt = system_prompt

        def _strip_mismatched_reasoning(raw_msgs: list[LoopMessage]) -> list[LoopMessage]:
            out_msgs: list[LoopMessage] = []
            for original in raw_msgs:
                message = dict(original)
                origin = message.pop("_reasoning_model", None)
                # Echo persisted reasoning only to the model that produced it.
                if origin is not None and (not origin or origin != model_name):
                    message.pop("reasoning_content", None)
                    message.pop("thinking_blocks", None)
                out_msgs.append(message)
            return out_msgs

        def _system_content_text(val: Any) -> str:
            if val is None:
                return ""
            if isinstance(val, str):
                return val
            if isinstance(val, list):
                parts: list[str] = []
                for blk in val:
                    if isinstance(blk, str):
                        parts.append(blk)
                    elif isinstance(blk, dict) and blk.get("type") == "text":
                        parts.append(str(blk.get("text") or ""))
                    elif blk is not None:
                        parts.append(str(blk))
                return "\n".join(p for p in parts if p)
            return str(val)

        def _peel_leading_system(
            base_prompt: str, msgs: list[LoopMessage],
        ) -> tuple[str, list[LoopMessage]]:
            sys_parts: list[str] = []
            if base_prompt:
                sys_parts.append(base_prompt)
            idx = 0
            while idx < len(msgs) and msgs[idx].get("role") == "system":
                txt = _system_content_text(msgs[idx].get("content"))
                if txt:
                    sys_parts.append(txt)
                idx += 1
            if idx == 0:
                return base_prompt, msgs
            return "\n\n".join(sys_parts), msgs[idx:]

        pre_sanitize_messages = _strip_mismatched_reasoning(orig_input_messages)
        messages = sanitize_request_messages(pre_sanitize_messages, target_model=model_name or None)
        system_prompt, messages = _peel_leading_system(orig_system_prompt, messages)
        request = LLMRequest(
            messages=messages,
            system_prompt=system_prompt,
            tools=tools,
            tool_choice="auto" if tools else None,  # DashScope rejects "auto" with no tools
            max_tokens=max_tokens,
            temperature=temperature,
            model=self.config.model,                 # per-loop model override (None = service default)
            reason=self.config.reason,               # per-loop thinking/CoT toggle (None = service default)
            reasoning_effort=self.config.reasoning_effort,  # per-loop thinking depth tier (None = service default)
            # Execution config stays frozen; providers receive ordinary JSON containers.
            response_format=plain(self.config.response_format),
        )

        # The model that actually served the call: the per-loop override if set, else the
        # service's own configured model (design/124 U6 — "" left 61% of usage rows unattributed).
        attempt_box = [0]

        async def _do_call() -> LLMResponse:
            from power_loop.workflow.admission import request_slot
            try:
                async with request_slot(self.cancel_token):
                    return await _perform_call()
            finally:
                active_budget[0] = None

        async def _perform_call() -> LLMResponse:
            # STREAM_STARTED/COMPLETED are emitted **per attempt** and paired in this call's own
            # finally (M-pipeline-runner-1): the terminal used to live in the OUTER finally, which
            # ran once, so N retry attempts emitted N STARTED but only 1 COMPLETED — unbalanced
            # stream events on any LLM retry. Each attempt now opens and closes exactly one stream.
            attempt_box[0] += 1
            attempt = attempt_box[0]
            call_id = f"r{round_index}.a{attempt}"
            from power_loop.runtime.model_attempts import response_observation
            streamed["text"].clear()
            streamed["think"].clear()
            self._emit(AgentEventType.STREAM_STARTED, StreamStartedPayload(),
                       round_index=round_index, stream_id="main")
            response_received = False
            try:
                # Per-call observability (H4.1): pair STARTED/COMPLETED by call_id so a
                # subscriber sees per-attempt latency + per-call (not cumulative) usage,
                # making retries individually visible.
                self._emit(
                    AgentEventType.LLM_CALL_STARTED,
                    LlmCallStartedPayload(call_id=call_id, round_index=round_index,
                                          attempt=attempt, model=model_name),
                    round_index=round_index, stream_id="main",
                )
                t0 = time.perf_counter()
                provider_started = False
                try:
                    from power_loop._vendor.llm_client.attempt_scope import single_attempt
                    attempt_token = single_attempt.set(True)
                    try:
                        provider_started = True
                        resp = await self.llm.complete(
                            request, on_chunk_delta_text=_on_delta, on_chunk_think=_on_think,
                        )
                        response_received = True
                    finally:
                        single_attempt.reset(attempt_token)
                except BaseException as exc:
                    # No usage chunk will ever come for this attempt, but it was billed: prompt
                    # in full once the provider started on it, plus what it streamed before the
                    # failure (design/124 §11.2). A request REJECTED with an HTTP status before any
                    # output (402, 401, 400…) was never processed → prompt 0.
                    outcome = _failure_outcome(exc)
                    produced = "".join(streamed["text"]), "".join(streamed["think"])
                    # A format/context rejection before any output did not run
                    # the model. Settle it at zero so a corrected request can run.
                    repair_kind = request_repair_kind(exc)
                    repairable = repair_kind is not None and not any(produced)
                    http_status = _status_of(exc)
                    rejected = not any(produced) and (repairable or (
                        http_status is not None and 400 <= http_status < 500))
                    p_est = 0 if rejected or not provider_started else estimate_prompt_tokens(
                        messages=messages, system_prompt=system_prompt, tools=tools)
                    c_est = estimate_completion_tokens(text=produced[0], think=produced[1])
                    self.ctx.add_unreported_usage(p_est, c_est)
                    self._emit(
                        AgentEventType.LLM_CALL_COMPLETED,
                        LlmCallCompletedPayload(
                            call_id=call_id, round_index=round_index, attempt=attempt,
                            model=model_name, duration_ms=(time.perf_counter() - t0) * 1000.0,
                            success=False, error_type=type(exc).__name__,
                            prompt_tokens=p_est, completion_tokens=c_est,
                            total_tokens=p_est + c_est, estimated=not repairable, outcome=outcome,
                            endpoint=_llm_endpoint(self.llm),
                            ),
                        round_index=round_index, stream_id="main",
                    )
                    if repair_kind is not None and isinstance(exc, Exception):
                        raise LLMNonRetryable(attempts=attempt, last_error=exc) from exc
                    raise
                usage = getattr(resp, "token_usage", None)
                reported = response_observation(usage, resp)
                try:
                    # Detached data: a telemetry subscriber cannot alter the
                    # captured evidence or the response used by the pipeline.
                    self._emit(AgentEventType.LLM_RESPONSE_RECEIVED,
                        LlmResponseReceivedPayload(call_id=call_id, round_index=round_index,
                            attempt=attempt, model=model_name, usage=dict(reported["usage"]),
                            cost_amount=reported["cost_amount"], response_id=reported["response_id"],
), round_index=round_index, stream_id="main")
                except Exception as exc:
                    logging.getLogger(__name__).warning("Response observer failed: %s", type(exc).__name__)
                estimated = usage is None or getattr(usage, "prompt_tokens", None) is None
                if estimated:
                    # The provider sent no usage for a call that completed (U1: we no longer
                    # borrow the service's previous call's numbers) — estimate and say so.
                    p_est = estimate_prompt_tokens(
                        messages=messages, system_prompt=system_prompt, tools=tools)
                    c_est = estimate_completion_tokens(
                        text=getattr(resp, "raw_text", "") or "",
                        think=getattr(resp, "think", "") or "",
                        tool_calls=getattr(resp, "tool_calls", None) or ())
                    usage = LLMTokenUsage(prompt_tokens=p_est, completion_tokens=c_est,
                                          total_tokens=p_est + c_est)
                    resp.token_usage = usage
                    self.ctx.note_estimated_call(p_est + c_est)
                from power_loop.llm_metrics import enforce_extraction_policy
                try:
                    enforce_extraction_policy(resp)
                except Exception as exc:
                    self._emit(
                        AgentEventType.LLM_CALL_COMPLETED,
                        LlmCallCompletedPayload(
                            call_id=call_id, round_index=round_index, attempt=attempt,
                            model=model_name, duration_ms=(time.perf_counter() - t0) * 1000.0,
                            success=False, error_type=type(exc).__name__,
                            outcome="extraction_failed",
                            prompt_tokens=getattr(usage, "prompt_tokens", None),
                            completion_tokens=getattr(usage, "completion_tokens", None),
                            total_tokens=getattr(usage, "total_tokens", None),
                            prompt_cached_tokens=getattr(usage, "prompt_cached_tokens", None),
                            prompt_cache_miss_tokens=getattr(usage, "prompt_cache_miss_tokens", None),
                            estimated=estimated,
                            endpoint=_llm_endpoint(self.llm),
                            provider_cost=getattr(getattr(resp, "provider_cost", None), "amount", None),
                            provider_cost_currency=getattr(getattr(resp, "provider_cost", None), "currency", None),
                            prompt_image_tokens=getattr(usage, "prompt_image_tokens", None),
                        ),
                        round_index=round_index, stream_id="main",
                    )
                    raise LLMNonRetryable(attempts=attempt, last_error=exc) from exc
                self._emit(
                    AgentEventType.LLM_CALL_COMPLETED,
                    LlmCallCompletedPayload(
                        call_id=call_id, round_index=round_index, attempt=attempt,
                        model=model_name, duration_ms=(time.perf_counter() - t0) * 1000.0,
                        success=True,
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None),
                        total_tokens=getattr(usage, "total_tokens", None),
                        prompt_cached_tokens=getattr(usage, "prompt_cached_tokens", None),
                        prompt_cache_miss_tokens=getattr(usage, "prompt_cache_miss_tokens", None),
                        estimated=estimated,
                        endpoint=_llm_endpoint(self.llm),
                        provider_cost=getattr(getattr(resp, "provider_cost", None), "amount", None),
                        provider_cost_currency=getattr(getattr(resp, "provider_cost", None), "currency", None),
                        prompt_image_tokens=getattr(usage, "prompt_image_tokens", None),
                    ),
                    round_index=round_index, stream_id="main",
                )
                return resp
            except Exception as exc:
                # Once the physical response returned, failure of capture,
                # observation or telemetry must never buy another model call.
                if response_received and not isinstance(exc, LLMNonRetryable):
                    raise LLMNonRetryable(attempts=attempt, last_error=exc) from exc
                raise
            finally:
                active_budget[0] = None
                try:
                    self._emit(AgentEventType.STREAM_COMPLETED, StreamCompletedPayload(),
                               round_index=round_index, stream_id="main")
                except Exception as exc:
                    logger.warning("Stream completion observer failed: %s", type(exc).__name__)

        async def _initial_call():
            policy = self.config.retry_policy
            if policy is None:
                return await _do_call()
            def _on_retry(attempt: int, exc: BaseException, sleep_s: float) -> None:
                self._emit(
                    AgentEventType.LLM_RETRY_ATTEMPTED,
                    LlmRetryAttemptedPayload(
                        attempt=attempt,
                        max_attempts=policy.max_attempts,
                        error_type=type(exc).__name__,
                        error_message=str(exc)[:500],
                        next_sleep_seconds=sleep_s,
                    ),
                    round_index=round_index,
                    stream_id="main",
                )

            return await with_retry(
                _do_call,
                policy=policy,
                token=self.cancel_token,
                on_retry=_on_retry,
                on_budget_created=lambda b: active_budget.__setitem__(0, b),
            )

        started = time.monotonic()
        total_timeout = self.config.retry_policy.total_timeout if self.config.retry_policy is not None else None

        def _check_recovery_budget() -> None:
            self.cancel_token.raise_if_cancelled()
            elapsed = time.monotonic() - started
            if total_timeout is not None and elapsed >= total_timeout:
                raise LLMTimeout(elapsed=elapsed, attempts=attempt_box[0], total_timeout=total_timeout)

        try:
            return await _initial_call()
        except Exception as exc:
            kind = request_repair_kind(exc)
            if kind is None or any(streamed["text"]) or any(streamed["think"]):
                raise
            _check_recovery_budget()
            # Initial attempts already used part of the budget. Summary and the
            # single repaired retry share only what remains, without resetting it.
            remaining = None if total_timeout is None else total_timeout - (time.monotonic() - started)
            recovery_clock = asyncio.timeout(remaining)
            try:
                async with recovery_clock:
                    retry_system_prompt = system_prompt
                    if kind == "format":
                        self._last_llm_request_only_retry = True
                        hist_end = getattr(self, "_historical_end_idx", None)
                        cur_si = int(self.send_index or 1)
                        folded_msgs, folded_by_send, folded_msgs_by_send, cur_folded = (
                            fold_tool_rounds_with_messages(
                                pre_sanitize_messages,
                                current_send_index=cur_si,
                                historical_end_idx=hist_end,
                            )
                        )
                        if self.store is not None and self.session_id:
                            from power_loop.runtime.session_ownership import current_ownership
                            reads_getter = getattr(self.store, "_reads_for", None)
                            holding = reads_getter(self.session_id) if reads_getter is not None else None
                            ownership = (
                                holding.ownership
                                if holding is not None and holding.ownership is not None
                                else current_ownership(self.store, self.session_id)
                            )
                            if folded_by_send:
                                for orig_si, f_text in sorted(folded_by_send.items()):
                                    rep_content: dict[str, Any] = {
                                        "folded_on_400": True,
                                        "scope": "historical",
                                        "orig_send_index": orig_si,
                                        "text": f_text,
                                    }
                                    turn_msgs = folded_msgs_by_send.get(orig_si)
                                    if turn_msgs:
                                        rep_content["messages"] = turn_msgs
                                    await self.store.upsert_repaired_projection(
                                        self.session_id,
                                        send_index=orig_si,
                                        rendered_text=f_text,
                                        content=rep_content,
                                        projector_version=int(getattr(self.config.representation, "version", 2)),
                                        ownership=ownership,
                                    )
                            elif cur_folded:
                                await self.store.upsert_repaired_projection(
                                    self.session_id,
                                    send_index=cur_si,
                                    rendered_text=cur_folded,
                                    content={
                                        "folded_on_400": True,
                                        "scope": "current_turn",
                                        "text": cur_folded,
                                    },
                                    projector_version=int(getattr(self.config.representation, "version", 2)),
                                    ownership=ownership,
                                )
                        if folded_by_send or cur_folded:
                            retry_system_prompt, messages = _peel_leading_system(orig_system_prompt, folded_msgs)
                        else:
                            messages = sanitize_request_messages(
                                messages,
                                strict=True,
                                target_model=model_name or None,
                                strip_reasoning=True,
                            )
                    else:
                        # Line 3 context recovery (Design 288 §6.3.1):
                        # Step A: 0-LLM in-send distillation; suffices ONLY when freed >= max(500, 15%).
                        # Step B: request-only summary stacking on top of Step A (never splices self.history).
                        est_tokens = max(
                            1,
                            estimate_prompt_tokens(
                                messages=messages, system_prompt=system_prompt, tools=tools,
                            ),
                        )
                        before_hist = list(self.history)
                        freed = self._distill_oldest_tool_rows(
                            0, hot_tail=2, target_tokens=max(1000, int(est_tokens * 0.35)),
                        )
                        post_step_a_messages = messages
                        raw_for_step_b = pre_sanitize_messages
                        if freed > 0:
                            # Map strictly by original object identity over `orig_input_messages`
                            # so front-injected / tail-injected / filtered LLM_BEFORE hook items stay intact.
                            orig_by_id = {
                                id(m): self.history[idx]
                                for idx, m in enumerate(before_hist)
                                if idx < len(self.history)
                            }
                            rebuilt_raw = [orig_by_id.get(id(orig), orig) for orig in orig_input_messages]
                            stripped_a = _strip_mismatched_reasoning(rebuilt_raw)
                            raw_for_step_b = stripped_a
                            sanitized_a = sanitize_request_messages(stripped_a, target_model=model_name or None)
                            retry_system_prompt, post_step_a_messages = _peel_leading_system(
                                orig_system_prompt, sanitized_a,
                            )
                        sufficient_threshold = max(500, int(est_tokens * 0.15))
                        if freed >= sufficient_threshold:
                            messages = post_step_a_messages
                        else:
                            self._last_llm_request_only_retry = True
                            peel_idx = len(raw_for_step_b)
                            while peel_idx > 0 and self._is_ephemeral_tail_message(raw_for_step_b[peel_idx - 1]):
                                peel_idx -= 1
                            core_raw_b = raw_for_step_b[:peel_idx]
                            tail_raw_b = raw_for_step_b[peel_idx:]
                            sanitized_core_b = sanitize_request_messages(
                                core_raw_b, target_model=model_name or None,
                            )
                            retry_system_prompt, core_msgs_b = _peel_leading_system(
                                orig_system_prompt, sanitized_core_b,
                            )
                            messages = await self._compact_rejected_request(
                                core_msgs_b,
                                ephemeral_tail=tail_raw_b,
                                baseline_messages=post_step_a_messages,
                                target_model=model_name or None,
                            )
                    request = replace(request, messages=messages, system_prompt=retry_system_prompt)
                    _check_recovery_budget()
                    # Exactly one repaired retry, independent of the transient retry policy.
                    # Wire recovery_clock so healthy long streams after first delta disarm it (B5).
                    active_budget[0] = recovery_clock
                    try:
                        return await _do_call()
                    except (CancellationRequested, LLMTimeout, LLMRetryExhausted):
                        raise
                    except Exception as retry_err:
                        if isinstance(exc, LLMNonRetryable):
                            raise LLMNonRetryable(attempts=attempt_box[0], last_error=retry_err) from retry_err
                        if isinstance(exc, LLMRetryExhausted):
                            raise LLMRetryExhausted(attempts=attempt_box[0], last_error=retry_err) from retry_err
                        raise
                    finally:
                        active_budget[0] = None
            except TimeoutError as failed:
                if not recovery_clock.expired():
                    raise
                raise LLMTimeout(elapsed=time.monotonic() - started, attempts=attempt_box[0],
                                 total_timeout=float(total_timeout) if total_timeout is not None else 0.0) from failed

    @staticmethod
    def _is_ephemeral_tail_message(msg: LoopMessage) -> bool:
        if msg.get("_ephemeral_tail") is True:
            return True
        role = msg.get("role")
        name = str(msg.get("name") or "")
        if role == "system" and name.startswith(("memory_", "runtime_")):
            return True
        if role == "user":
            if name.startswith(("memory_", "runtime_")):
                return True
            content = msg.get("content")
            if isinstance(content, str) and content.startswith(("[Recalled Memory]\n", "[System Context]\n")):
                return True
            if (
                isinstance(content, list)
                and content
                and isinstance(content[0], dict)
                and content[0].get("type") == "text"
                and str(content[0].get("text") or "").startswith(("[Recalled Memory]\n", "[System Context]\n"))
            ):
                return True
        return False

    async def _compact_rejected_request(
        self,
        messages: list[LoopMessage],
        *,
        ephemeral_tail: list[LoopMessage] | None = None,
        baseline_messages: list[LoopMessage] | None = None,
        target_model: str | None = None,
    ) -> list[LoopMessage]:
        """Force one request-only summary, preserving the latest user exchange and any ephemeral tail."""
        from power_loop.runtime.compact import DefaultCompactor
        from power_loop.runtime.history_sanitize import sanitize_request_messages
        from power_loop.runtime.task_runtime import current_session_send

        peel_idx = len(messages)
        while peel_idx > 0 and self._is_ephemeral_tail_message(messages[peel_idx - 1]):
            peel_idx -= 1
        core_messages = messages[:peel_idx]
        all_tail = [*messages[peel_idx:], *(ephemeral_tail or [])]

        compactor = DefaultCompactor(keep_last_n=1)
        span = compactor._compactable_span(core_messages)
        if span is None:
            raise CompactionFailed("Context too long; no older exchange can be compressed")
        start, end = span
        summary_llm = self.llm
        fold_calls = None
        if current_session_send(session_id=self.session_id) is not None:
            from power_loop.runtime.fold_calls import FoldCalls
            fold_calls = FoldCalls(session_id=self.session_id, bus=self.bus, cancel_token=self.cancel_token)
            summary_llm = fold_calls.wrap(summary_llm)
        summary = await compactor._summarize_async(core_messages[start:end + 1], llm=summary_llm)
        if fold_calls is not None:
            fold_calls.raise_if_cancelled()
        if not summary:
            raise CompactionFailed("Context too long; history summary failed") from (
                fold_calls.failure if fold_calls is not None else None)
        compacted = sanitize_request_messages(
            [
                *core_messages[:start],
                {"role": "user", "content": "[历史摘要]\n" + summary},
                *core_messages[end + 1:],
                *all_tail,
            ],
            target_model=target_model,
        )
        baseline = baseline_messages if baseline_messages is not None else messages
        if estimate_tokens(compacted) >= estimate_tokens(baseline):
            raise CompactionFailed("Context too long; history summary did not reduce the request")
        return compacted

    def _is_async_capable(self, tool_name: str, tool_args: Mapping[str, Any] | None = None) -> bool:
        # 6.15.0：async_capable 可以是一组 action 名，所以判定要带上这次调用的参数——
        # 同一个工具的 get 只读、freeze 要写，不能一刀切。
        from power_loop.tools.registry import async_capable_for

        reg = self.tool_registry
        rt = reg.get(tool_name) if reg is not None else None
        return bool(rt is not None and async_capable_for(rt.definition, tool_args))

    async def _cancel_pre_tasks(
        self, pre: dict[int, tuple[asyncio.Future | None, Any]],
    ) -> None:
        tasks: list[asyncio.Future] = []
        for task, _ in pre.values():
            if task is None:
                continue
            if not task.done():
                task.cancel()
            tasks.append(task)
        pre.clear()
        if tasks:
            timeout_s = max(0.05, float(self.config.stop_policy.abort_tool_s))
            done, pending_t = await asyncio.wait(tasks, timeout=timeout_s)
            for t in done:
                _consume_task_exception(t)
            for t in pending_t:
                t.add_done_callback(_consume_task_exception)

    async def execute_tool(
        self, tool_name: str, tool_args: dict[str, Any], *, count: bool = True,
        cancel_token: CancellationToken | None = None,
        tool_call_id: str | None = None, assistant_seq: int | None = None,
    ) -> tuple[str, bool]:
        """Execute a single tool and return ``(output_string, failed)``.

        Catches :class:`ToolNotFound` / :class:`ToolValidationError` from
        the registry and returns them as error strings (failed=True), making
        them visible to the LLM so it can self-correct.

        ``count`` increments ``ctx.tool_calls`` only for a real, validated
        dispatch. A rejected (unknown/invalid) call never ran, and the
        SHORT_CIRCUIT retry passes ``count=False`` so one logical tool call is
        not counted twice.
        """
        if self.tool_registry is None:
            return (f"Error: tool '{tool_name}' requested but no tool registry configured", True)
        try:
            validation_err = self.tool_registry.validate(tool_name, tool_args)
            if validation_err is not None:
                return (validation_err, True)

            if count:
                self.ctx.tool_calls += 1
            # design/124 §8.2: the handler sees this call's stop token (a sub-run it starts
            # derives from it). Default: a fresh child of the run's token.
            _ctok = set_current_cancel_token(cancel_token or self.cancel_token.child())
            try:
                from power_loop.runtime.invocation import invocation_context
                with invocation_context(self.session_id,
                        assistant_seq if assistant_seq is not None else getattr(self.sink, "persisted_assistant_seq", None),
                        tool_call_id, tool_name):
                    registered = self.tool_registry.get(tool_name)
                    from power_loop.runtime.tool_contracts import validate_registration
                    validate_registration(self.tool_registry, tool_name, registered)
                    from power_loop.runtime.background_execution import automatic, invoke_and_wait
                    independent = automatic(registered)
                    from power_loop.runtime.native_returns import invoke
                    result = await invoke(self, registered, tool_args,
                        dispatch=(lambda: invoke_and_wait(self, registered, tool_args)) if independent else None)
            finally:
                reset_current_cancel_token(_ctok)
        except (ToolNotFound, ToolValidationError) as exc:
            return (str(exc), True)
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False)
        return (str(result), False)

    # ══════════════════════════════════════════════════════════════
    # Main orchestrator — loop, hooks, directive checks, events
    # ══════════════════════════════════════════════════════════════

    async def _complete_decide(
        self, *, reason: str, round_idx: int, final_text: str, next_round: int,
    ) -> bool:
        """Consult COMPLETE_DECIDE hooks at a send's terminal boundary.

        Returns True when a hook SHORT_CIRCUITs with a non-empty ``inject``:
        the text is appended as a durable user message (same send) and the
        round budget is extended so at least ``extra_rounds`` more rounds run
        starting at ``next_round``. Returns False to end the send normally.
        """
        max_extra = getattr(self.config, "max_extra_rounds", 3)
        remaining_extra = (
            max(0, int(max_extra) - self._complete_decide_fires)
            if max_extra is not None
            else None
        )
        ctx = CompleteDecideCtx(
            round_index=round_idx, reason=reason, final_text=final_text,
            fire_count=self._complete_decide_fires,
            max_rounds=getattr(self, "_round_limit", getattr(self.config, "max_rounds", None)),
            remaining_extra_rounds=remaining_extra,
        )
        await self.hooks.run_typed_async(HookPoint.COMPLETE_DECIDE, ctx)
        inject = str(ctx.inject or "").strip()
        if ctx.directive != HookDirective.SHORT_CIRCUIT or not inject:
            return False
        if max_extra is not None and self._complete_decide_fires >= int(max_extra):
            return False
        self._complete_decide_fires += 1
        # Mark the rejected assistant message with `_guard_rejected: True` in memory AND in
        # `pl_messages.meta_json` (rare guard path; 0 SQL on normal sends) so crash takeover
        # and lazy projection rebuilds never promote rejected pseudo-tool text into `final_text`.
        if reason == "completed":
            if self.history and self.history[-1].get("role") == "assistant" and not self.history[-1].get("tool_calls"):
                self.history[-1]["_guard_rejected"] = True
            send_rows = getattr(self.sink, "send_rows", None)
            if isinstance(send_rows, list) and send_rows:
                last_sr = send_rows[-1]
                if getattr(last_sr, "role", None) == "assistant" and not getattr(last_sr, "tool_calls", None):
                    if last_sr.meta is None:
                        last_sr.meta = {"_guard_rejected": True}
                    elif isinstance(last_sr.meta, dict):
                        last_sr.meta["_guard_rejected"] = True
                    if getattr(self.sink, "last_assistant_seq", None) == getattr(last_sr, "seq", None):
                        last_meta = getattr(self.sink, "last_assistant_meta", None)
                        if isinstance(last_meta, dict):
                            last_meta["_guard_rejected"] = True
                        else:
                            cast(Any, self.sink).last_assistant_meta = dict(last_sr.meta)
                    if self.store is not None and self.session_id and getattr(last_sr, "seq", None) is not None:
                        from power_loop.runtime.session_ownership import current_ownership
                        reads_getter = getattr(self.store, "_reads_for", None)
                        holding = reads_getter(self.session_id) if reads_getter is not None else None
                        ownership = (
                            holding.ownership
                            if holding is not None and holding.ownership is not None
                            else current_ownership(self.store, self.session_id)
                        )
                        await self.store.patch_message_meta(
                            self.session_id,
                            int(last_sr.seq),
                            {"_guard_rejected": True},
                            ownership=ownership,
                        )
        await self._append_message({"role": "user", "content": inject}, round_index=round_idx)
        try:
            extra = max(1, int(ctx.extra_rounds))
        except (TypeError, ValueError):
            extra = 1
        if reason == "completed":
            # A completion-guard rejection (e.g. anti-hallucination retry) continues inside the
            # normal main-loop budget instead of cutting max_rounds or disabling token budgets.
            self._round_limit = max(self._round_limit, next_round + extra)
        else:
            # A terminal boundary injection owns a fresh, exact allowance. In particular,
            # budget-exceeded finalizers must not inherit all unused main-loop rounds, while
            # round-limit finalizers still extend past the old limit.
            self._round_limit = next_round + extra
            self._terminal_grace_active = True
        return True

    async def run(self, messages: list[LoopMessage]) -> AgentLoopResult:
        """Run the full agent loop. Returns when done, cancelled, or hit round limit."""
        from power_loop.core import pass_turn as _pass

        token = _pass.begin()          # pass_turn 的状态按 send 隔离（子 agent 内联跑也不串）
        self._pass_state = _pass.current()
        self._step_texts: list[dict[str, Any]] = []
        try:
            return await self._run(messages)
        except ControlledLoopStop as stop:
            await self._finalize(stop.reason, final_text=stop.message,
                                 rounds=self._completed_rounds, remember=False)
            return self._make_result(stop.status, final_text=stop.message,
                                     rounds=self._completed_rounds)
        finally:
            try:
                from power_loop.runtime.task_runtime import preserve_model_usage
                preserve_model_usage(self.session_id, self.ctx.usage_totals)
            finally:
                _pass.end(token)

    async def _run(self, messages: list[LoopMessage]) -> AgentLoopResult:
        self.history = [dict(m) for m in messages]
        self._image_rounds = {}   # 6.12.0：本 send 新入的图片行 id(row) → round_index
        self._tok_len = -1  # SCALE-4: wholesale (re)assignment invalidates the estimate
        # 6.27.0 send 内保险丝只管**本 send**：接管恢复时 _historical_end_idx 指向本 send 起点，
        # 避免盲区；普通场景退回进入 run 时的历史长度。
        _hist_end = getattr(self, "_historical_end_idx", None)
        _hist_end_int: int | None = (
            _hist_end if (isinstance(_hist_end, int) and not isinstance(_hist_end, bool)) else None
        )
        self._send_start_len = (
            min(max(0, _hist_end_int), len(self.history))
            if _hist_end_int is not None
            else len(self.history)
        )
        self._send_baseline_prompt = None
        self._last_llm_request_only_retry = False
        self._last_full_prompt_tokens = 0
        self._last_full_history_tokens = 0

        # ── Session start ──
        session_ctx = SessionStartCtx(
            scope="main", messages=self.history, stop_event=self.stop_event,
        )
        await self.hooks.run_typed_async(HookPoint.SESSION_START, session_ctx)
        if isinstance(session_ctx.messages, list):
            self.history = session_ctx.messages
            self._tok_len = -1  # a hook may have replaced history (even same-length)
            if _hist_end_int is not None:
                self._send_start_len = min(max(0, _hist_end_int), len(self.history))
            else:
                self._send_start_len = len(self.history)
        # Register initial current-send image attachments (turn-1 user images & reclaimed rows)
        # so image retention retires them on schedule instead of keeping them permanently.
        _scan_from = max(0, min(self._send_start_len, len(self.history) - 1)) if self.history else 0
        for _init_msg in self.history[_scan_from:]:
            _ic = _init_msg.get("content")
            if isinstance(_ic, list) and any(isinstance(b, dict) and b.get("type") == "attachment" for b in _ic):
                self._image_rounds[id(_init_msg)] = 0
        self._emit(AgentEventType.SESSION_STARTED, SessionStartedPayload(scope="main"))
        self._session_started = True

        # Memory recall happens per-round in the built-in MemoryRecallHook
        # (LLM_BEFORE), injected ephemerally into the request tail — see run()'s
        # LLM_BEFORE block and runtime.memory.MemoryRecallHook.

        # ── Round loop ──
        # The budget is DYNAMIC: a COMPLETE_DECIDE hook can extend it
        # (same-send injection — see _complete_decide), so this is a while
        # over an explicit limit rather than a range().
        self._round_limit = int(self.config.max_rounds)
        self._complete_decide_fires = 0
        self._terminal_grace_active = False
        # A provider hiccup — a round with NO text and NO tool call — is not a
        # completion signal (see the no-tools block below). Count consecutive
        # empties so we retry a bounded number of times before giving up.
        self._empty_response_streak = 0
        self._truncated_streak = 0
        round_idx = getattr(self, "_initial_round_index", 0) - 1
        while True:
            round_idx += 1
            from power_loop.agent.stateful_loop import take_round_bonus
            _bonus = take_round_bonus(self.session_id)
            if _bonus:
                self._round_limit += _bonus   # 宿主在运行中加了轮数（extend_rounds）
            if round_idx >= self._round_limit:
                # ── Hook: COMPLETE_DECIDE (round budget exhausted) ──
                # A SHORT_CIRCUIT with inject extends the budget and keeps
                # looping in the same send; otherwise fall through to the
                # forced wrap-up below.
                if await self._complete_decide(
                    reason="hit_round_limit", round_idx=round_idx, final_text="",
                    next_round=round_idx,
                ):
                    pass  # limit extended; run this round normally
                else:
                    break
            # Track for MemorySnapshot: how many round attempts we made.
            self._completed_rounds = round_idx
            if _is_cancelled(self.cancel_token):
                await self._finalize("cancelled")
                return self._make_result("cancelled", final_text="[cancelled by user]", rounds=round_idx)

            # ── Per-run token budget (round boundary: the round that crossed
            # the budget already finished cleanly, so no dangling tool_calls;
            # we stop before paying for the next LLM call). ──
            budget = self.config.max_tokens_per_run
            if (
                budget is not None
                and int(budget) > 0
                and round_idx > 0
                and not self._terminal_grace_active
            ):
                totals = self.ctx.usage_totals
                spent = int(totals.get("prompt_tokens", 0)) + int(totals.get("completion_tokens", 0))
                if spent >= int(budget):
                    self._emit(
                        AgentEventType.STATUS_CHANGED,
                        BudgetExceededStatusPayload(
                            budget_tokens=int(budget), spent_tokens=spent, rounds=round_idx,
                        ),
                        round_index=round_idx,
                    )
                    # COMPLETE_DECIDE gets first refusal at the same clean
                    # boundary as the terminal result. A hook injection grants
                    # a bounded finalization window in this send; with no hook,
                    # preserve the historical budget_exceeded behavior.
                    if not await self._complete_decide(
                        reason="budget_exceeded", round_idx=round_idx, final_text="",
                        next_round=round_idx,
                    ):
                        await self._finalize("budget_exceeded", rounds=round_idx)
                        return self._make_result(
                            "budget_exceeded",
                            final_text="[budget_exceeded]",
                            rounds=round_idx,
                        )

            # ── 6.10.0 上下文检查点（轮边界）：上一轮供应商返回的真实 prompt_tokens 就是当前上下文的
            # 真实大小。达到阈值 → 宿主 COMPLETE_DECIDE 先拿收尾窗口（总结做了什么/还剩什么），否则
            # 以 context_checkpoint 结束本 send → 正常投影 → 宿主续接机制在新 send 里接着干。
            # 与 max_tokens_per_run 不同：那是累计费用（Σ prompt+completion，随轮数平方增长），
            # 量不出「上下文有多大」；这里量的正是它。
            # Fuse and cut are exclusive: a running fuse (tool-context capacity or the plain
            # fuse) turns cut-send off.
            from power_loop.runtime.tool_context import active_engine as _cut_engine
            _fuse_engine = _cut_engine.get()
            ckpt = self.config.context_checkpoint_tokens
            if (
                ckpt is not None
                and not (_fuse_engine is not None and _fuse_engine.config.capacity_enabled)
                and (self.config.insend_distill_tokens or 0) <= 0
                and int(ckpt) > 0
                and round_idx > 0
                and not self._terminal_grace_active
            ):
                last_prompt = (
                    int(getattr(self, "_last_full_prompt_tokens", 0) or 0)
                    or self._estimate_history_tokens()
                )
                if last_prompt >= int(ckpt):
                    self._emit(
                        AgentEventType.STATUS_CHANGED,
                        ContextCheckpointStatusPayload(
                            budget_tokens=int(ckpt), spent_tokens=last_prompt, rounds=round_idx,
                        ),
                        round_index=round_idx,
                    )
                    if not await self._complete_decide(
                        reason="context_checkpoint", round_idx=round_idx, final_text="",
                        next_round=round_idx,
                    ):
                        await self._finalize("context_checkpoint", rounds=round_idx)
                        return self._make_result(
                            "context_checkpoint",
                            final_text="[context_checkpoint]",
                            rounds=round_idx,
                        )

            # ── In-flight steering: drain follow-up queue at round boundary ──
            # Runs BEFORE the ROUND_START hooks so (a) a break-deciding hook (host
            # pass_turn hard-stop) sees `drained_follow_ups` and can reconsider a
            # stale silence decision, and (b) a hook BREAK can never strand queued
            # steering that arrived during the previous round (the old ordering
            # silently dropped it — the drain sat after the break check).
            drained_count = 0
            if self._drain_follow_ups is not None:
                drain = (
                    self._drain_follow_ups_final
                    if self._pass_state and self._pass_state.get("passed") and self._drain_follow_ups_final is not None
                    else self._drain_follow_ups
                )
                drained = await drain()
                drained_count = await self._append_drained(drained, round_index=round_idx)

            # design 215 §7.4/§10.3: the boundary drain is the cancel checkpoint. If it
            # observed a matching cancel marker it cancelled the token; stop here BEFORE
            # the next model call (an instant provider must not race the stop waiter).
            if _is_cancelled(self.cancel_token):
                await self._finalize("cancelled")
                return self._make_result("cancelled", final_text=f"[cancelled: {self.cancel_token.reason}]",
                                         rounds=round_idx)

            # ── pass_turn：上一轮调了 → 这一轮开始前硬停（design/188，不再调模型）──
            if self._pass_state and self._pass_state.get("passed"):
                if drained_count or await self._runtime_work_after_model():
                    # 停的这一刻有刚折进来的新输入：不撤销停，留痕交给宿主（另起一轮处理）
                    self._pass_state["new_input_after_pass"] = True
                if _is_cancelled(self.cancel_token):
                    await self._finalize("cancelled")
                    return self._make_result("cancelled", final_text=f"[cancelled: {self.cancel_token.reason}]",
                                             rounds=round_idx)
                await self._finalize("pass_turn")
                return self._make_result("completed", rounds=round_idx)

            # ── Hook: ROUND_START ──
            round_ctx = RoundStartCtx(
                round_index=round_idx, messages=self.history,
                stop_event=self.stop_event,
                drained_follow_ups=drained_count,
            )
            await self.hooks.run_typed_async(HookPoint.ROUND_START, round_ctx)
            if round_ctx.directive == HookDirective.BREAK:
                await self._finalize(round_ctx.reason or "hook_break")
                return self._make_result("completed", rounds=round_idx)
            if round_ctx.directive == HookDirective.SKIP:
                continue

            # Apply hook-modified messages
            if isinstance(round_ctx.messages, list):
                self.history = round_ctx.messages
                self._tok_len = -1  # SCALE-4: a ROUND_START hook may have replaced history

            # ── Business logic: prepare round ──
            await self.prepare_round(round_idx)
            if self._capacity_blocked:
                await self._finalize('capacity_blocked', rounds=round_idx)
                return self._make_result('degraded', final_text=self._capacity_blocked, rounds=round_idx)

            await self._emit_sink(self.sink.on_round_started, round_idx)
            self._emit(AgentEventType.ROUND_STARTED, RoundStartedPayload(round_index=round_idx), round_index=round_idx)

            runtime_messages = await self._runtime_messages_for_round(round_idx)
            llm_messages = [*self.history, *runtime_messages]

            # Audit (opt-in): snapshot the message identities BEFORE LLM_BEFORE hooks run, so we can
            # later diff out exactly what they ephemerally injected (e.g. recalled memory) for this
            # round's LLM call — by identity, so it works regardless of inject position (tail/front).
            _hook_audit_mode = self.config.record_hook_events
            _pre_hook_ids = (
                {id(m) for m in llm_messages}
                if _hook_audit_mode in ("metadata", "full")
                else None
            )

            # ── Hook: LLM_BEFORE ──
            llm_before = LlmBeforeCtx(
                round_index=round_idx,
                messages=llm_messages,
                system_prompt=self.system_prompt,
                tools=self.runtime_tools,
                max_tokens=int(self.config.max_tokens or 8000),
                temperature=float(self.config.temperature or 0),
                session_id=self.session_id,
            )
            await self.hooks.run_typed_async(HookPoint.LLM_BEFORE, llm_before)
            hook_audit = self._summarize_hook_injection(
                llm_before.messages, _pre_hook_ids, _hook_audit_mode
            )

            # Durable LLM_BEFORE injections (persist_messages): unlike the ephemeral, request-only
            # edits to `messages` (captured by hook_audit above), each of these becomes a REAL turn —
            # persisted to history + store with the round's send_index via the loop's own append path
            # — and is added to this round's request tail. Used for injected turns that must survive
            # the send (e.g. a periodic "you haven't called X in N rounds" reminder). Computed AFTER
            # hook_audit so these durable rows don't get counted as ephemeral injections.
            for _pm in llm_before.persist_messages:
                await self._append_message(_pm, round_index=round_idx)
                llm_before.messages.append(dict(_pm))

            # Image recall: a tool (an image viewer / a recall tool / an image generator) can put
            # pictures in front of the model. DURABLE ones become real `user` rows — the image
            # stays in view for the rest of the send (cheap: it sits in the provider's cached
            # prefix) and is distilled to `[image: … · file_uuid=…]` across sends, so nothing
            # accumulates without bound. EPHEMERAL ones go into this request only.
            # Appended AFTER the hook's own persist_messages so a tool's picture lands below
            # the tool result that announced it — which is exactly where the model expects it.
            _durable_imgs, _ephemeral_imgs = drain_queued_images(self.session_id)
            for _img in _durable_imgs:
                await self._append_message(_img, round_index=round_idx)
                llm_before.messages.append(dict(_img))
            for _img in _ephemeral_imgs:
                llm_before.messages.append({**_img, "_ephemeral_tail": True})

            from power_loop.runtime.tool_context import active_engine
            _admission_engine = active_engine.get()
            if (_admission_engine is not None
                    and llm_before.directive not in (HookDirective.SHORT_CIRCUIT, HookDirective.BREAK)):
                from power_loop.runtime.tool_archive import admit_request
                if not await admit_request(_admission_engine, self, llm_before.messages,
                        llm_before.system_prompt, llm_before.tools, llm_before.max_tokens):
                    await self._finalize('capacity_blocked', rounds=round_idx)
                    return self._make_result('degraded', final_text=self._capacity_blocked or "", rounds=round_idx)

            if llm_before.directive == HookDirective.SHORT_CIRCUIT:
                response = llm_before.output
                if not isinstance(response, LLMResponse):
                    raise ValueError("LLM_BEFORE SHORT_CIRCUIT but no valid LLMResponse")
            elif llm_before.directive == HookDirective.BREAK:
                await self._finalize("hook_break")
                return self._make_result("completed", rounds=round_idx)
            else:
                # ── Business logic: call LLM (with retry/timeout/cancel) ──
                try:
                    _llm_call = self.call_llm(
                        round_idx,
                        messages=llm_before.messages,
                        system_prompt=llm_before.system_prompt,
                        tools=llm_before.tools,
                        max_tokens=llm_before.max_tokens,
                        temperature=llm_before.temperature,
                    )
                    # design/124 §8.4: a STOP interrupts the model call (immediately — its
                    # output is discarded, the run ends cancelled).
                    if not self.cancel_token.is_never:
                        _llm_work = asyncio.ensure_future(_llm_call)
                        response, _why = await self._race(_llm_work)
                        if _why != "done":
                            _llm_work.cancel()
                            with contextlib.suppress(BaseException):
                                await _llm_work
                            raise CancellationRequested(self.cancel_token.reason)
                    else:
                        response = await _llm_call
                    await self._acknowledge_runtime()
                except CancellationRequested as exc:
                    self._emit(
                        AgentEventType.LOOP_CANCELLED,
                        LoopCancelledPayload(reason=exc.reason, round_index=round_idx),
                        round_index=round_idx,
                    )
                    await self._finalize("cancelled")
                    return self._make_result(
                        "cancelled", final_text=f"[cancelled: {exc.reason}]", rounds=round_idx,
                    )
                except (LLMRetryExhausted, LLMTimeout, CompactionFailed) as exc:
                    if getattr(getattr(exc, "last_error", exc), "code", None) == "owner_wait_deadline_exceeded":
                        msg = "[timed out: original continuation policy deadline reached]"
                        await self._finalize("timed_out", final_text=msg, rounds=round_idx + 1)
                        return self._make_result("timed_out", final_text=msg, rounds=round_idx + 1)
                    reason = (
                        "compaction_failed" if isinstance(exc, CompactionFailed)
                        else "timeout" if isinstance(exc, LLMTimeout)
                        else "non_retryable" if isinstance(exc, LLMNonRetryable)
                        else "retry_exhausted"
                    )
                    inner = getattr(exc, "last_error", exc)
                    from power_loop.runtime.task_runtime import current_session_send
                    binding = current_session_send(session_id=self.session_id)
                    if binding is not None and getattr(inner, "code", None) is not None:
                        binding.error_code = inner.code
                    self._emit(
                        AgentEventType.LLM_DEGRADED,
                        LlmDegradedPayload(
                            reason=reason,
                            attempts=getattr(exc, "attempts", 0),
                            error_type=type(inner).__name__,
                            error_message=str(inner)[:500],
                        ),
                        round_index=round_idx,
                    )
                    msg = f"[degraded: LLM {reason} — {type(inner).__name__}: {str(inner)[:200]}]"
                    await self._append_message(
                        {"role": "assistant", "content": msg},
                        round_index=round_idx, hook_injected=hook_audit,
                    )
                    await self._finalize("degraded", final_text=msg, rounds=round_idx + 1)
                    return self._make_result("degraded", final_text=msg, rounds=round_idx + 1)

                # ── Hook: LLM_AFTER ──
                llm_after = LlmAfterCtx(
                    round_index=round_idx,
                    output=response,
                    messages=self.history,
                )
                await self.hooks.run_typed_async(HookPoint.LLM_AFTER, llm_after)
                if llm_after.directive == HookDirective.BREAK:
                    text = (getattr(response, "raw_text", "") or "").strip()
                    await self._append_message(
                        self._assistant_message(response, text),
                        round_index=round_idx, hook_injected=hook_audit,
                    )
                    await self._finalize("hook_break", final_text=text, rounds=round_idx + 1)
                    return self._make_result("completed", final_text=text, rounds=round_idx + 1)
                # After hook may replace the response
                if isinstance(llm_after.output, LLMResponse):
                    response = llm_after.output

            # ── Post-LLM processing ──
            usage = self.ctx.update_usage(response)
            if getattr(self, "_last_llm_request_only_retry", False):
                # Request-only Line 3 retry prompt_tokens reflects the temporary modified slice,
                # NOT full `self.history`. Reset fuse / tool_context anchors so next round re-estimates.
                self._last_full_prompt_tokens = 0
                self._last_full_history_tokens = 0
                self._tool_context_prompt_anchor = None
                self._context_prompt_tokens_estimate = None
            else:
                prompt = int((self.ctx.token_usage or {}).get("prompt_tokens", 0) or 0)
                cur_hist_tok = self._estimate_history_tokens()
                if prompt > 0:
                    self._last_full_prompt_tokens = prompt
                    self._last_full_history_tokens = cur_hist_tok
                if self.config.tool_context is not None:
                    self._tool_context_prompt_anchor = (prompt, cur_hist_tok) if prompt else None
                self._context_prompt_tokens_estimate = None
            self._emit(AgentEventType.STATUS_CHANGED, _round_usage_payload(
                round_index=round_idx, max_rounds=int(self.config.max_rounds), usage=usage,
            ), round_index=round_idx)
            self._emit(AgentEventType.USAGE_UPDATED, UsageUpdatedPayload(usage=usage), round_index=round_idx)

            assistant_text = (getattr(response, "raw_text", "") or getattr(response, "content_text", "") or "").strip()
            tool_calls = response.get_tool_calls()
            self._emit(AgentEventType.ROUND_TOOLS_PRESENT, RoundToolsPresentPayload(has_tools=bool(tool_calls)), round_index=round_idx)

            # 每一步的文字（design/188）：模型每一轮都可能写字，全部留着交给宿主（不只是最后一段）
            if assistant_text:
                self._step_texts.append({"step": round_idx + 1, "text": assistant_text,
                                         "tools": [_tool_call_name(tc) for tc in (tool_calls or [])]})
            from power_loop.core import pass_turn as _pass_state
            _pass_state.note_step(bool(assistant_text), [_tool_call_name(tc) for tc in (tool_calls or [])], registry=self.tool_registry)

            # Any productive round (said something OR called a tool) clears the empty streak.
            if assistant_text or tool_calls:
                self._empty_response_streak = 0
            if tool_calls:
                self._truncated_streak = 0

            # Append assistant message
            assistant_msg = self._assistant_message(response, assistant_text)
            # DeepSeek tool mode requires all previous assistant reasoning, verbatim.
            # See https://api-docs.deepseek.com/guides/thinking_mode/#tool-calls
            _think = response.think
            # 第二道：正文、工具调用、思考**三样都没有**的那一轮，历史里不要留这条空 assistant 行。
            # 它一个字的信息都不带，却会让下一次请求以一条空 assistant 消息结尾——在 DeepSeek 的
            # 思考模式下那是非法的（见上），别的供应商也只是白占一行。下面的空回复分支会重试这一轮。
            _skip_empty = not assistant_text and not tool_calls and not _think
            sanitized_tool_calls: list[dict[str, Any]] | None = None
            _args_cut = False
            if tool_calls:
                sanitized_tool_calls, _args_cut = _sanitize_tool_calls(tool_calls)
                assistant_msg["tool_calls"] = sanitized_tool_calls
            if not _skip_empty:
                await self._append_message(
                    assistant_msg,
                    round_index=round_idx,
                    hook_injected=hook_audit,
                    round_usage=usage,
                    cumulative_usage=(dict(self.ctx.usage_totals) if not tool_calls else None),
                    executed_rounds=(
                        max(0, round_idx + 1 - getattr(self, "_initial_round_index", 0))
                        if not tool_calls else None
                    ),
                )
            # 截断的第二种表现：工具调用本身在，但它的 arguments JSON 断在半路 → 降成 {} →
            # 必填校验报「缺参数」，模型据此以为自己忘了填，于是原样再写一遍、再被截断。
            # 一条 "missing required parameter" 背后可能是 max_tokens 输出截断。
            # 提示要补，但**不能在这里补**——见工具循环之后那一处。
            if sanitized_tool_calls and _args_cut:
                logger.warning(
                    "tool-call arguments were unparseable at round %d (likely truncation; "
                    "finish_reason=%r, completion_tokens=%s) — will tell the model to write smaller "
                    "after this round's tool results (session=%s)",
                    round_idx, _finish_reason(response),
                    (usage or {}).get("completion_tokens"), self.session_id,
                )
            # Mark pending IMMEDIATELY so a crash here leaves a recoverable state.
            if sanitized_tool_calls:
                assistant_seq = len(self.history)  # 1-based position in history
                await self._emit_sink(
                    self.sink.on_assistant_tool_calls,
                    assistant_seq=assistant_seq,
                    tool_calls=sanitized_tool_calls,
                    round_index=round_idx,
                )
            # ── 截断优先判定：它和「空响应打嗝」长得像，但重试方式必须相反 ──
            # provider 因 max_tokens 硬切时，工具调用的 JSON 断在半路 → 解析不出 tool_calls，
            # 正文往往也是空的（内容全在那段 JSON 里）。**原样重试必然再次截断**，
            # 避免连续多轮反复烧满 max_tokens 而产出为零。
            # 所以这里不重试，而是把「你被截断了，拆小再来」作为一条 user 消息落进历史——
            # 改变了输入，模型才有可能给出不一样的输出。
            truncated = False
            if not tool_calls:
                reason = _finish_reason(response)
                cap = self.config.max_tokens
                out_tokens = int((usage or {}).get("completion_tokens") or 0)
                # 🔴 第三条判据：**有思考、却没正文也没工具调用**。
                # 开了思考的模型把整轮预算花在思考上就是这个样子，而流式响应里 finish_reason 与
                # usage 常常都取不到（真实事故：子 agent cap=3000，上面两条判据双双落空，
                # 于是被当成「打嗝」原样重试——重试当然又是一轮只有思考的空回复）。
                # 无论是不是真被 max_tokens 切的，结论一样：**输入不变，输出不会变**，
                # 所以走「改变输入」这条路，而不是重试。
                think_only = bool(_think) and not assistant_text
                truncated = (reason in _TRUNCATION_FINISH_REASONS
                             or (cap is not None and cap > 0 and out_tokens >= int(cap))
                             or think_only)
                if assistant_text and not truncated:
                    self._truncated_streak = 0
                if truncated:
                    if self._truncated_streak < _TRUNCATED_MAX_RETRIES:
                        self._truncated_streak += 1
                        logger.warning(
                            "%s at round %d (finish_reason=%r, "
                            "completion_tokens=%d/%s) streak=%d/%d — nudging to write smaller "
                            "(session=%s)",
                            "think-only response (no text, no tool call)" if think_only
                            else "truncated LLM response",
                            round_idx, reason, out_tokens, cap, self._truncated_streak,
                            _TRUNCATED_MAX_RETRIES, self.session_id,
                        )
                        await self._append_message(
                            {"role": "user",
                             "content": _THINK_ONLY_NOTICE if think_only else _TRUNCATION_NOTICE},
                            round_index=round_idx)
                        self._emit(AgentEventType.ROUND_COMPLETED,
                                   RoundCompletedPayload(round_index=round_idx, has_tools=False),
                                   round_index=round_idx)
                        await self.hooks.run_typed_async(HookPoint.ROUND_END, RoundEndCtx(
                            round_index=round_idx, messages=self.history,
                            has_tools=False, response_text=assistant_text))
                        await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                        continue
                    logger.warning(
                        "%s persisted after %d retries at round %d — closing send (session=%s)",
                        "think-only response (no text, no tool call)" if think_only
                        else "truncated LLM response",
                        self._truncated_streak, round_idx, self.session_id,
                    )

            # ── No tools → completed (unless a follow-up is waiting) ──
            if not tool_calls:
                # A round with NO text AND NO tool call is a provider hiccup, not a
                # completion signal. A finishing agent either says something (non-empty
                # text, handled below) or calls a terminal tool (pass_turn → tool_calls).
                # A truly empty turn means the model produced nothing; treating it as
                # "done" silently discards the send — observed in production as 29 rounds
                # of real work collapsing to a blank final answer. Retry a bounded number
                # of times (each retry advances round_idx, so max_rounds still caps it),
                # then fall through to close the send rather than spin.
                # Note: truncated / think-only exhaustion is handled above and must NOT
                # cascade into empty-response retries.
                if not assistant_text and not truncated:
                    self._empty_response_streak += 1
                    if self._empty_response_streak <= _EMPTY_RESPONSE_MAX_RETRIES:
                        logger.warning(
                            "empty LLM response (no text, no tool call) at round %d "
                            "streak=%d/%d — retrying (session=%s)",
                            round_idx, self._empty_response_streak,
                            _EMPTY_RESPONSE_MAX_RETRIES, self.session_id,
                        )
                        # Close this round's stream/usage bookkeeping before looping again,
                        # mirroring the follow-up drain path — else the round is left
                        # unterminated and its per-round usage row is never written.
                        self._emit(AgentEventType.ROUND_COMPLETED,
                                   RoundCompletedPayload(round_index=round_idx, has_tools=False),
                                   round_index=round_idx)
                        await self.hooks.run_typed_async(HookPoint.ROUND_END, RoundEndCtx(
                            round_index=round_idx, messages=self.history,
                            has_tools=False, response_text=""))
                        await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                        continue
                    # Streak exhausted: stop retrying and let the normal completion path
                    # below close the send. final_text stays "" — but now it's an explicit
                    # give-up after N retries, not a silent first-empty completion.
                    logger.warning(
                        "empty LLM response persisted %d rounds — closing send (session=%s)",
                        self._empty_response_streak, self.session_id,
                    )
                # A terminal response still consumes freshly committed follow-ups. Items
                # arriving after this drain stay in the durable inbox for a later flush;
                # a withdrawn claim must not create a new paid round or a duplicate end.
                round_ended = False
                if self._drain_follow_ups_final is not None:
                    drained = await self._drain_follow_ups_final()
                    if _is_cancelled(self.cancel_token):
                        await self._finalize("cancelled")
                        return self._make_result(
                            "cancelled", final_text=f"[cancelled: {self.cancel_token.reason}]", rounds=round_idx,
                        )
                    if drained:
                        # Close THIS (no-tools) round in the event stream + usage before steering
                        # reopens the loop — else the round is left unterminated and its per-round
                        # usage row is never written (pipeline-runner-3). Mirrors the terminal block.
                        self._emit(AgentEventType.ROUND_COMPLETED,
                                   RoundCompletedPayload(round_index=round_idx, has_tools=False),
                                   round_index=round_idx)
                        await self.hooks.run_typed_async(HookPoint.ROUND_END, RoundEndCtx(
                            round_index=round_idx, messages=self.history,
                            has_tools=False, response_text=assistant_text))
                        await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                        round_ended = True
                        if await self._append_drained(drained, round_index=round_idx):
                            if _is_cancelled(self.cancel_token):
                                await self._finalize("cancelled")
                                return self._make_result(
                                    "cancelled", final_text=f"[cancelled: {self.cancel_token.reason}]",
                                    rounds=round_idx,
                                )
                            continue
                if not round_ended:
                    self._emit(AgentEventType.ROUND_COMPLETED,
                               RoundCompletedPayload(round_index=round_idx, has_tools=False), round_index=round_idx)
                    round_end = RoundEndCtx(
                        round_index=round_idx, messages=self.history,
                        has_tools=False, response_text=assistant_text,
                    )
                    await self.hooks.run_typed_async(HookPoint.ROUND_END, round_end)
                    await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                # ── Hook: COMPLETE_DECIDE (natural completion) ──
                if await self._runtime_work_after_model():
                    continue
                if await self._complete_decide(
                    reason="completed", round_idx=round_idx, final_text=assistant_text,
                    next_round=round_idx + 1,
                ):
                    continue
                await self._finalize("completed", final_text=assistant_text, rounds=round_idx + 1)
                return self._make_result("completed", final_text=assistant_text, rounds=round_idx + 1)

            # ── Hook: ROUND_DECIDE ──
            decide_ctx = RoundDecideCtx(
                round_index=round_idx, messages=self.history,
                tool_calls=tool_calls, assistant_text=assistant_text,
            )
            await self.hooks.run_typed_async(HookPoint.ROUND_DECIDE, decide_ctx)
            if decide_ctx.directive == HookDirective.BREAK:
                await self._resolve_skipped_tool_calls(
                    tool_calls, reason="hook_break", round_idx=round_idx,
                )
                self._emit(
                    AgentEventType.ROUND_COMPLETED,
                    RoundCompletedPayload(round_index=round_idx, has_tools=True, used_todo=False),
                    round_index=round_idx,
                )
                await self.hooks.run_typed_async(
                    HookPoint.ROUND_END,
                    RoundEndCtx(round_index=round_idx, messages=self.history, has_tools=True, used_todo=False),
                )
                await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                await self._finalize("hook_break", final_text=assistant_text, rounds=round_idx + 1)
                return self._make_result("completed", final_text=assistant_text, rounds=round_idx + 1)
            if decide_ctx.directive == HookDirective.SKIP:
                for tc in tool_calls:
                    cid = str(tc.get("id") or "")
                    tname = _tool_call_name(tc)
                    await self._append_message(
                        {"role": "tool", "tool_call_id": cid, "name": tname, "content": decide_ctx.output},
                        round_index=round_idx,
                    )
                self._emit(
                    AgentEventType.ROUND_COMPLETED,
                    RoundCompletedPayload(round_index=round_idx, has_tools=True, used_todo=False),
                    round_index=round_idx,
                )
                await self.hooks.run_typed_async(
                    HookPoint.ROUND_END,
                    RoundEndCtx(round_index=round_idx, messages=self.history, has_tools=True, used_todo=False),
                )
                await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                continue

            if self.tool_registry is None:
                # Drive the terminal lifecycle before returning: every other terminal
                # return funnels through _finalize (SESSION_ENDED after SESSION_STARTED
                # + the end-of-run memory snapshot). Skipping it here stranded any
                # event subscriber and dropped the memory snapshot. _finalize is
                # idempotent, so this is safe.
                await self._finalize("pending_tools", final_text=assistant_text,
                                     rounds=round_idx + 1)
                return self._make_result("pending_tools", final_text=assistant_text,
                                         rounds=round_idx + 1, pending_tool_calls=tool_calls)

            # ── Hook: TOOLS_BATCH_BEFORE ──
            batch_ctx = ToolsBatchBeforeCtx(
                round_index=round_idx,
                messages=self.history,
                tool_calls=list(tool_calls),
            )
            await self.hooks.run_typed_async(HookPoint.TOOLS_BATCH_BEFORE, batch_ctx)
            if batch_ctx.directive == HookDirective.BREAK:
                await self._resolve_skipped_tool_calls(
                    tool_calls, reason="hook_break", round_idx=round_idx,
                )
                self._emit(
                    AgentEventType.ROUND_COMPLETED,
                    RoundCompletedPayload(round_index=round_idx, has_tools=True, used_todo=False),
                    round_index=round_idx,
                )
                await self.hooks.run_typed_async(
                    HookPoint.ROUND_END,
                    RoundEndCtx(round_index=round_idx, messages=self.history, has_tools=True, used_todo=False),
                )
                await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)
                await self._finalize("hook_break", final_text=assistant_text, rounds=round_idx + 1)
                return self._make_result("completed", final_text=assistant_text, rounds=round_idx + 1)
            if isinstance(batch_ctx.tool_calls, list):
                mutated_ids = {str(tc.get("id") or "") for tc in batch_ctx.tool_calls}
                removed_calls = [tc for tc in tool_calls if str(tc.get("id") or "") not in mutated_ids]
                if removed_calls:
                    await self._resolve_skipped_tool_calls(
                        removed_calls, reason="removed_by_hook", round_idx=round_idx,
                    )
                tool_calls = list(batch_ctx.tool_calls)
            skip_batch = batch_ctx.directive == HookDirective.SKIP

            # ── Execute tools ──
            # A batch may contain multiple independent calls. Run at least two
            # async-capable calls concurrently, up to the configured limit.
            # 不变量：TOOL_BEFORE 仍按原顺序先跑（闸类 hook 语义不变）；结果按原顺序回填；
            # TOOL_AFTER / 事件 / 落库全部串行；非 async_capable 工具永远串行。
            used_todo = False
            _conc = int(self.config.tool_batch_concurrency or 0)
            _eligible: list[int] = (
                [j for j, tc in enumerate(tool_calls)
                 if self._is_async_capable(_tool_call_name(tc), _tool_call_args(tc))]
                if (_conc > 1 and not skip_batch) else []
            )
            if len(_eligible) < 2:
                _eligible = []
            _tool_stop: asyncio.Future[ControlledLoopStop] | None = (
                asyncio.get_running_loop().create_future() if _eligible else None
            )
            _pre: dict[int, tuple[asyncio.Future | None, ToolBeforeCtx]] = {}
            _pre_skip: dict[int, Any] = {}                       # TOOL_BEFORE 判 SKIP 的 hoisted 调用
            _pre_sem: asyncio.Semaphore | None = None
            _active_work: asyncio.Future | None = None
            try:
                for i, tool_call in enumerate(tool_calls):
                    _active_work = None
                    if _tool_stop is not None and _tool_stop.done():
                        await self._stop_tool_batch(tool_calls, i, _pre, _tool_stop.result(), round_idx)
                    if _is_cancelled(self.cancel_token):
                        await self._cancel_pre_tasks(_pre)
                        await self._finalize("cancelled")
                        return self._make_result("cancelled", final_text="[cancelled by user]", rounds=round_idx + 1)

                    call_id = str(tool_call.get("id") or "")
                    tool_name = _tool_call_name(tool_call)
                    tool_args = _tool_call_args(tool_call)

                    # An urgent message is waiting → don't START anything new this batch. Calls
                    # already running finish normally; the next round's drain delivers the message.
                    if self._steer_pending() and i not in _pre and i not in _pre_skip and not skip_batch:
                        await self._resolve_skipped_tool_calls(
                            [tool_call], reason=self.STEER_SKIP_REASON, round_idx=round_idx)
                        self._emit(AgentEventType.STEER_INTERRUPTED, SteerInterruptedPayload(
                            where="between_tools", action="skip", round_index=round_idx,
                            tool_name=tool_name, tool_call_id=call_id, skipped=1),
                            round_index=round_idx)
                        continue

                    # Batch skip
                    if skip_batch:
                        await self._append_message(
                            {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": batch_ctx.output},
                            round_index=round_idx,
                        )
                        continue

                    pre_task: asyncio.Future | None = None
                    if i in _pre_skip:
                        tb_ctx = _pre_skip.pop(i)
                        await self._append_message(
                            {"role": "tool", "tool_call_id": call_id, "name": tb_ctx.tool_name,
                             "content": tb_ctx.output},
                            round_index=round_idx,
                        )
                        continue
                    if i in _pre:
                        pre_task, tb_ctx = _pre.pop(i)
                        _active_work = pre_task
                        tool_name = tb_ctx.tool_name
                        tool_args = tb_ctx.tool_args
                    else:
                        # ── Hook: TOOL_BEFORE ──
                        tb_ctx = ToolBeforeCtx(
                            round_index=round_idx,
                            tool_call=tool_call,
                            tool_name=tool_name,
                            tool_args=tool_args,
                        )
                        try:
                            await self.hooks.run_typed_async(HookPoint.TOOL_BEFORE, tb_ctx)
                        except ControlledLoopStop as stop:
                            await self._stop_tool_batch(tool_calls, i, _pre, stop, round_idx, signal=_tool_stop)
                        tool_name = tb_ctx.tool_name
                        tool_args = tb_ctx.tool_args
                        if _tool_stop is not None and _tool_stop.done():
                            await self._stop_tool_batch(tool_calls, i, _pre, _tool_stop.result(), round_idx)

                        if tb_ctx.directive == HookDirective.SKIP:
                            await self._append_message(
                                {"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": tb_ctx.output},
                                round_index=round_idx,
                            )
                            continue

                        if self._steer_pending():
                            await self._resolve_skipped_tool_calls(
                                [tool_call], reason=self.STEER_SKIP_REASON, round_idx=round_idx,
                            )
                            self._emit(
                                AgentEventType.STEER_INTERRUPTED,
                                SteerInterruptedPayload(
                                    where="between_tools", action="skip", round_index=round_idx,
                                    tool_name=tool_name, tool_call_id=call_id, skipped=1,
                                ),
                                round_index=round_idx,
                            )
                            continue

                        _eligible_set = set(_eligible)
                        _contiguous_tail: list[int] = []
                        if i in _eligible_set:
                            _k = i + 1
                            while _k < len(tool_calls) and _k in _eligible_set:
                                _contiguous_tail.append(_k)
                                _k += 1
                        if _contiguous_tail:
                            # 起批：仅提升紧邻 i 的连续 async-capable 段，绝不越过中间的非 async 栅栏工具。
                            # 后者的 TOOL_BEFORE 按序先跑（保序），判 SKIP 的不起任务，轮到它时直接落 SKIP 结果。
                            _pre_sem = _pre_sem or asyncio.Semaphore(_conc)
                            pre_task = self._start_tool(
                                tool_name, tool_args, _pre_sem,
                                tool_call_id=call_id, tool_stop=_tool_stop,
                                check_steer=True, emit_started_round=round_idx,
                            )
                            _active_work = pre_task
                            for j in _contiguous_tail:
                                if _tool_stop is not None and _tool_stop.done():
                                    break
                                if self._steer_pending():
                                    break
                                if j in _pre or j in _pre_skip:
                                    continue
                                tc_j = tool_calls[j]
                                tb_j = ToolBeforeCtx(
                                    round_index=round_idx, tool_call=tc_j,
                                    tool_name=_tool_call_name(tc_j), tool_args=_tool_call_args(tc_j),
                                )
                                try:
                                    await self.hooks.run_typed_async(HookPoint.TOOL_BEFORE, tb_j)
                                except ControlledLoopStop as stop:
                                    _pre[i] = (pre_task, tb_ctx)
                                    _active_work = None
                                    await self._stop_tool_batch(tool_calls, i, _pre, stop, round_idx, signal=_tool_stop)
                                if _tool_stop is not None and _tool_stop.done():
                                    break
                                if self._steer_pending():
                                    break
                                if tb_j.directive == HookDirective.SKIP:
                                    _pre_skip[j] = tb_j
                                    continue
                                _pre[j] = (self._start_tool(
                                    tb_j.tool_name, tb_j.tool_args, _pre_sem,
                                    tool_call_id=str(tc_j.get("id") or ""),
                                    tool_stop=_tool_stop, check_steer=True,
                                    emit_started_round=round_idx,
                                ), tb_j)

                    # ── Business logic: execute tool ──
                    failed = False
                    _stopped = False
                    _steer_skipped = False
                    _work = pre_task
                    _active_work = _work
                    try:
                        if not self.cancel_token.is_never or _tool_stop is not None:
                            # design/124 §8.4: race the call against a stop.
                            if _work is None:
                                _work = self._start_tool(
                                    tool_name, tool_args,
                                    tool_call_id=call_id, tool_stop=_tool_stop,
                                    check_steer=True, emit_started_round=round_idx,
                                )
                                _active_work = _work
                            _res, _why = await self._race(_work, tool_stop=_tool_stop)
                            if _why == "done":
                                if _res is _STEER_SKIPPED:
                                    _steer_skipped = True
                                else:
                                    output, failed = _res
                            else:
                                outcome = await self._settle_stopped_tool(_work, self._interrupt_mode(tool_name))
                                output, failed = outcome.stop_note + outcome.output, outcome.failed
                                _stopped = True
                        else:
                            self._emit(
                                AgentEventType.TOOL_CALL_STARTED,
                                ToolCallStartedPayload(name=tool_name, tool_input=tool_args, tool_call_id=call_id),
                                round_index=round_idx,
                            )
                            output, failed = await self.execute_tool(tool_name, tool_args, tool_call_id=call_id)
                    except ControlledLoopStop as stop:
                        _pre[i] = (_work, tb_ctx)
                        _active_work = None
                        await self._stop_tool_batch(tool_calls, i, _pre, stop, round_idx)
                    except Exception as exc:
                        # ── Hook: TOOL_ERROR ──
                        from power_loop.contracts.errors import SessionBusy, SessionLeaseLost
                        from power_loop.runtime.native_returns import NativeReturnPending
                        if isinstance(exc, (NativeReturnPending, SessionLeaseLost, SessionBusy, CancellationRequested)):
                            raise
                        err_ctx = ToolErrorCtx(
                            round_index=round_idx,
                            tool_call=tool_call,
                            tool_name=tool_name,
                            tool_args=tool_args,
                            error=exc,
                            error_message=str(exc),
                        )
                        await self.hooks.run_typed_async(HookPoint.TOOL_ERROR, err_ctx)
                        if err_ctx.directive == HookDirective.SKIP:
                            output = err_ctx.output or f"Error: {exc}"
                        elif err_ctx.directive == HookDirective.SHORT_CIRCUIT:
                            try:
                                # count=False: this is a retry of the SAME logical tool
                                # call, already counted on the first dispatch.
                                if not self.cancel_token.is_never or _tool_stop is not None:
                                    if _is_cancelled(self.cancel_token):
                                        _work = None
                                        _active_work = None
                                        output = (
                                            f"[stopped: 用户要求停止（{self.cancel_token.reason}），"
                                            "重试调用已中止。]"
                                        )
                                        failed = False
                                        _stopped = True
                                    else:
                                        _work = self._start_tool(tool_name, tool_args, count=False,
                                                                 tool_call_id=call_id, tool_stop=_tool_stop)
                                        _active_work = _work
                                        _res, _why = await self._race(_work, tool_stop=_tool_stop)
                                        if _why == "done":
                                            output, failed = _res
                                        else:
                                            outcome = await self._settle_stopped_tool(
                                                _work, self._interrupt_mode(tool_name))
                                            output, failed = outcome.stop_note + outcome.output, outcome.failed
                                            _stopped = True
                                else:
                                    _work = None
                                    _active_work = None
                                    output, failed = await self.execute_tool(
                                        tool_name, tool_args, count=False, tool_call_id=call_id
                                    )
                            except ControlledLoopStop as stop:
                                _pre[i] = (_work, tb_ctx)
                                _active_work = None
                                await self._stop_tool_batch(tool_calls, i, _pre, stop, round_idx)
                            except Exception as retry_exc:
                                if isinstance(
                                    retry_exc,
                                    (NativeReturnPending, SessionLeaseLost, SessionBusy, CancellationRequested),
                                ):
                                    raise
                                output = f"Error (retry failed): {retry_exc}"
                                failed = True
                        else:
                            output = f"Error: {exc}"
                            failed = True
                    finally:
                        if _active_work is not None and _active_work.done():
                            _active_work = None

                    if _steer_skipped:
                        await self._resolve_skipped_tool_calls(
                            [tool_call], reason=self.STEER_SKIP_REASON, round_idx=round_idx,
                        )
                        self._emit(
                            AgentEventType.STEER_INTERRUPTED,
                            SteerInterruptedPayload(
                                where="between_tools", action="skip", round_index=round_idx,
                                tool_name=tool_name, tool_call_id=call_id, skipped=1,
                            ),
                            round_index=round_idx,
                        )
                        continue

                    # ── Hook: TOOL_AFTER ──
                    ta_ctx = await self._after_tool(tool_call, tb_ctx, output, failed, round_idx)
                    output = ta_ctx.output
                    failed = ta_ctx.failed

                    from power_loop.runtime.tool_contracts import has_capability
                    if not failed and has_capability(self.tool_registry.get(tool_name), "task.progress.v1"):
                        used_todo = True
                        self.rounds_since_todo = 0

                    await self._record_tool_result(call_id, tb_ctx, output, failed, round_idx)
                    if _tool_stop is not None and _tool_stop.done():
                        await self._stop_tool_batch(tool_calls, i + 1, _pre, _tool_stop.result(), round_idx)

                    if _stopped:
                        # design/124 §8.4: the run was stopped mid-tool — this call is settled; the
                        # rest of the batch never starts (the host's abort_pending resolves them),
                        # concurrent siblings are cancelled, the run ends cancelled.
                        await self._cancel_pre_tasks(_pre)
                        self._emit(AgentEventType.LOOP_CANCELLED,
                                   LoopCancelledPayload(reason=self.cancel_token.reason,
                                                        round_index=round_idx),
                                   round_index=round_idx)
                        await self._finalize("cancelled")
                        return self._make_result(
                            "cancelled", final_text=f"[cancelled: {self.cancel_token.reason}]",
                            rounds=round_idx + 1)

                    # TOOL_AFTER BREAK → stop remaining tools. Still resolve them so
                    # the next round's request isn't an invalid sequence (assistant
                    # with tool_calls that have no matching tool responses).
                    if ta_ctx.directive == HookDirective.BREAK:
                        await self._cancel_pre_tasks(_pre)
                        await self._resolve_skipped_tool_calls(
                            tool_calls[i + 1 :], reason="tool.after hook stopped the batch",
                            round_idx=round_idx,
                        )
                        break
            finally:
                if _active_work is not None:
                    _pre[-1] = (_active_work, None)  # type: ignore[assignment]
                if _pre:
                    await self._cancel_pre_tasks(_pre)

            # 🔴 截断提示只能补在**所有 tool 结果都落完之后**。
            # 补在 assistant(tool_calls) 与它的 tool 结果之间，会造出
            # `assistant(tool_calls) → user → tool` 这种非法序列，下一次请求直接 400：
            # "An assistant message with 'tool_calls' must be followed by tool messages
            #  responding to each 'tool_call_id'" → 重试耗尽 → 整个 run 降级。
            # 避免提示位置错误导致工具调用死循环。
            # 同一条不变量在上面 TOOL_AFTER BREAK 处也写着——那里守住了，这里当初漏了。
            if _args_cut:
                await self._append_message(
                    {"role": "user", "content": _TRUNCATION_NOTICE}, round_index=round_idx)

            # ── Hook: TOOLS_BATCH_AFTER ──
            batch_after_ctx = ToolsBatchAfterCtx(
                round_index=round_idx,
                messages=self.history,
                used_todo=used_todo,
            )
            await self.hooks.run_typed_async(HookPoint.TOOLS_BATCH_AFTER, batch_after_ctx)

            self._emit(AgentEventType.ROUND_COMPLETED,
                       RoundCompletedPayload(round_index=round_idx, has_tools=True, used_todo=used_todo),
                       round_index=round_idx)
            round_end = RoundEndCtx(
                round_index=round_idx,
                messages=self.history,
                has_tools=True,
                used_todo=used_todo,
            )
            await self.hooks.run_typed_async(HookPoint.ROUND_END, round_end)
            # Per-round usage row for TOOL rounds too. This was only emitted on the
            # no-tools paths above, so an agent session (where nearly every round calls
            # tools) persisted usage for just its final round — a 34-round leaf showed
            # exactly one usage_rounds row. Totals were never wrong (session_stats bumps
            # from the run's in-memory aggregate at end-of-send); what was missing is the
            # per-round breakdown this table exists for.
            await self._emit_sink(self.sink.on_round_ended, round_idx, usage=usage)

            if not used_todo:
                self.rounds_since_todo += 1

        # ── Hit max rounds ──
        await self._append_message({
            "role": "user",
            "content": f"You have reached the maximum of {round_idx} rounds. "
                       f"Summarize what you accomplished and what remains.",
        }, round_index=round_idx)
        self._emit(
            AgentEventType.STATUS_CHANGED,
            HitRoundLimitStatusPayload(max_rounds=round_idx),
            round_index=round_idx,
        )

        # Honor cancellation before the (billable) summary call.
        if _is_cancelled(self.cancel_token):
            await self._finalize("cancelled", rounds=round_idx)
            return self._make_result("cancelled", final_text="[cancelled by user]", rounds=round_idx)
        # Route through call_llm so the final summary gets the same retry / timeout /
        # cancellation handling, per-loop model, and stream events as every other
        # call — instead of an unguarded llm.complete that could hang, ignore a
        # cancel, or crash the run on a transient error.
        try:
            _summary_call = self.call_llm(
                round_idx,
                messages=self.history,
                system_prompt=self.system_prompt,
                tools=None,
                max_tokens=int(self.config.max_tokens or 8000),
                temperature=float(self.config.temperature or 0),
            )
            if not self.cancel_token.is_never:
                _summary_work = asyncio.ensure_future(_summary_call)
                final_resp, _why = await self._race(_summary_work)
                if _why != "done":
                    _summary_work.cancel()
                    with contextlib.suppress(BaseException):
                        await _summary_work
                    raise CancellationRequested(self.cancel_token.reason)
            else:
                final_resp = await _summary_call
        except CancellationRequested as exc:
            self._emit(
                AgentEventType.LOOP_CANCELLED,
                LoopCancelledPayload(reason=exc.reason, round_index=round_idx),
                round_index=round_idx,
            )
            await self._finalize("cancelled", rounds=round_idx)
            return self._make_result("cancelled", final_text=f"[cancelled: {exc.reason}]", rounds=round_idx)
        except (LLMRetryExhausted, LLMTimeout, CompactionFailed) as exc:
            reason = (
                "compaction_failed" if isinstance(exc, CompactionFailed)
                else "timeout" if isinstance(exc, LLMTimeout)
                else "non_retryable" if isinstance(exc, LLMNonRetryable)
                else "retry_exhausted"
            )
            inner = getattr(exc, "last_error", exc)
            from power_loop.runtime.task_runtime import current_session_send
            binding = current_session_send(session_id=self.session_id)
            if binding is not None and getattr(inner, "code", None) is not None:
                binding.error_code = inner.code
            self._emit(AgentEventType.LLM_DEGRADED, LlmDegradedPayload(
                reason=reason, attempts=getattr(exc, "attempts", 0),
                error_type=type(inner).__name__, error_message=str(inner)[:500]),
                round_index=round_idx)
            msg = f"[degraded: LLM {reason} — {type(inner).__name__}: {str(inner)[:200]}]"
            await self._append_message({"role": "assistant", "content": msg}, round_index=round_idx)
            await self._finalize("degraded", final_text=msg, rounds=round_idx)
            return self._make_result("degraded", final_text=msg, rounds=round_idx)
        final_text = (getattr(final_resp, "raw_text", "") or getattr(final_resp, "content_text", "") or "").strip()
        self._emit(
            AgentEventType.USAGE_UPDATED,
            UsageUpdatedPayload(usage=self.ctx.update_usage(final_resp)),
            round_index=round_idx,
        )
        # Persist the wrap-up summary as the assistant turn before finalizing (M-stateful-loop-2):
        # the success branch returned it to the caller but never recorded it, so the next send's
        # history had a dangling "summarize…" user prompt with no answer. Mirrors the degraded branch.
        if final_text:
            await self._append_message(
                self._assistant_message(final_resp, final_text),
                round_index=round_idx,
                executed_rounds=max(0, round_idx - getattr(self, "_initial_round_index", 0)),
            )
        await self._finalize("hit_round_limit", final_text=f"[hit_round_limit]\n{final_text}",
                             rounds=round_idx)
        return self._make_result("hit_round_limit", final_text=f"[hit_round_limit]\n{final_text}",
                                 rounds=round_idx)
