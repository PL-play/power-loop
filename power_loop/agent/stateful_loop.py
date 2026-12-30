"""StatefulAgentLoop — the single public entry point for power-loop.

Owns a :class:`SessionStore` and gives callers a stateful,
``new_session()`` + ``send(user_input, session_id=...)`` interface, plus
:meth:`follow_up` for steering an in-flight loop without blocking.
Everything else — pipeline orchestration, hooks, events, tool invocation,
persistence, pending-state machine — is wired up internally.

Failure model
-------------
* If a session has unresolved tool_calls from a previous run, :meth:`send`
  records interrupted/unknown results and continues with the new input.
  :meth:`abort_pending` records aborted results for the remaining calls.
* :meth:`close_session` physically deletes the session and its data.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from power_loop._vendor.llm_client.interface import LLMService
from power_loop.agent.runtime_types import RuntimeRequestError
from power_loop.agent.sink import (
    CONTENT_ENCODING_JSON,
    CONTENT_ENCODING_META_KEY,
    SQLiteSink,
)
from power_loop.agent.types import AgentLoopConfig, AgentLoopResult, LoopMessage
from power_loop.contracts.errors import (
    CancellationRequested,
    SessionLeaseLost,
)
from power_loop.core.agent_context import (
    get_ctx,
    reset_current_loop,
    reset_effective_tools,
    set_current_loop,
    set_effective_tools,
)
from power_loop.core.events import AgentEventBus
from power_loop.core.hooks import AgentHooks
from power_loop.core.pipeline import AgentPipeline
from power_loop.core.runner import AgentRunner
from power_loop.runtime.budget import estimate_tokens
from power_loop.runtime.cancellation import CancellationLike, CancellationToken
from power_loop.runtime.history_sanitize import align_tool_calls
from power_loop.runtime.store.schema import SchemaPolicy
from power_loop.runtime.store.store import (
    DEFAULT_DB_PATH,
    DEFAULT_TABLE_PREFIX,
    MAX_SPAWN_DEPTH,
    SessionStore,
)
from power_loop.runtime.store.types import (
    MessageRow,
    MessageState,
    ProjectMessageRow,
)
from power_loop.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from power_loop.runtime.representation import Representation

logger = logging.getLogger(__name__)


@dataclass
class StatefulResult:
    """Result of a single :meth:`StatefulAgentLoop.send` call."""

    session_id: str
    status: str
    final_text: str = ""
    rounds: int = 0
    pending_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    #: Cumulative token usage for this send (summed over every LLM call):
    #: {prompt_tokens, completion_tokens, cache_read_tokens, reasoning_tokens,
    #:  total_tokens, calls}. Empty when the run never reached the LLM.
    usage: dict[str, int] = field(default_factory=dict)
    #: Tool invocations executed during this send.
    tool_calls: int = 0
    #: design/188：调 pass_turn 明确结束的、理由；停的那一刻有没有刚折进来的新输入。
    passed: bool = False
    pass_reason: str | None = None
    new_input_after_pass: bool = False
    #: 每一步写的文字：[{step, text, tools}]，按顺序（不只是最后一段）。
    texts: list[dict[str, Any]] = field(default_factory=list)
    #: design 215: seq of this send's last assistant row — the result message final() stamps.
    result_seq: int | None = None
    #: The exact meta persisted for that assistant row (reasoning, round usage). final()
    #: merges the result fields into it instead of reading the row back.
    result_meta: dict[str, Any] | None = None
    #: design 217: highest next_seq reached during this send (persisted back in Final).
    next_seq: int | None = None
    #: design 217 M1b: deferred double-row ('user'+'project') projection + inline fold_stats_json for Final.
    pending_projection: Any = None


@dataclass
class _SessionSync:
    """The concurrency primitives for ONE session_id, shared by every loop driving it.

    ``users`` includes lock waiters. Once the last operation exits and the inbox
    is drained, release the entry and every loop's reference to it.
    """

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Serializes this process's inbox claims for the session (the claim itself is atomic in the
    # store; this just avoids two same-process drains racing for nothing).
    queue_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # In-process HINT of undelivered inbox items this process accepted (+ on accept, − on claim,
    # + on release). The store is the truth (``inbox_counts``); this only backs the sync
    # ``pending_follow_up_count`` and registry cleanup.
    pending_hint: int = 0
    refs: weakref.WeakValueDictionary = field(default_factory=weakref.WeakValueDictionary)
    users: int = 0
    # 运行中追加的轮数（6.46，extend_rounds）：正在跑的这个 send 在下一轮开始时把它加到轮数上限上。
    round_bonus: int = 0


# session_id -> _SessionSync. PROCESS-GLOBAL and deliberately NOT per-instance state.
#
# "Sends to a session are serialized" is an API promise. It must not silently depend on how many
# StatefulAgentLoop OBJECTS the host happens to have built: with per-instance locks, two loops over
# one session_id take two DIFFERENT locks, so the mutual exclusion evaporates and both drive the
# same session concurrently — interleaved rounds, an interleaved workspace, and (because
# ``follow_up`` decides to fold by testing ``lock.locked()``) a second OWNER run instead of a fold.
# A host hits this simply by replacing a cached loop while a run is in flight, which is a legitimate
# thing to do (config edit) and is invisible from here. Keying the primitives on the session — the
# thing being protected — makes the guarantee hold no matter how the host manages objects.
#
# The follow-up queue is global for the same reason, and it is NOT optional: globalizing only the
# lock would make the second loop enqueue into a queue that the loop actually running the session
# never drains, turning concurrent corruption into silently stranded steering.
#
# Not keyed on the event loop: an ``asyncio.Lock`` binds to the loop that first awaits it, so a
# session driven from two event loops (e.g. mixing the sync API's runner thread with direct async
# calls) is already broken today with per-instance locks. This changes nothing there.
_SESSION_SYNC: dict[str, _SessionSync] = {}


def take_round_bonus(session_id: str | None) -> int:
    """取走这个会话运行中追加的轮数（6.46，extend_rounds）；流水线每轮开始时调。"""
    if not session_id:
        return 0
    entry = _SESSION_SYNC.get(session_id)
    if entry is None or entry.round_bonus <= 0:
        return 0
    n, entry.round_bonus = entry.round_bonus, 0
    return n
# Guards only registry mutation (dict insert/delete) — instances may be constructed from several
# threads. Never held across an await.
_SESSION_SYNC_GUARD = threading.Lock()


def _session_sync(sid: str, *, owner: StatefulAgentLoop | None = None) -> _SessionSync:
    """Fetch (or create) the shared primitives for ``sid``, registering ``owner`` as a user.

    Registry lookup and reference updates do not await. Only creation needs
    the thread guard; acquisition and idle cleanup happen in the session guard.
    """
    entry = _SESSION_SYNC.get(sid)
    if entry is None:
        with _SESSION_SYNC_GUARD:
            entry = _SESSION_SYNC.get(sid)
            if entry is None:
                entry = _SessionSync()
                _SESSION_SYNC[sid] = entry
    if owner is not None:
        entry.refs[id(owner)] = owner
    return entry


class _ExecutionLoop:
    """Private executor constructed by RuntimeWorker after a session claim.

    A single instance can drive any number of sessions concurrently on one event
    loop: the store is async, and its SQLite backend runs every statement in a worker
    thread (``asyncio.to_thread``) under a single writer lock, so one session's
    contended write does not freeze the loop and stall the others. PostgreSQL/MySQL
    backends are natively async. The store is owned by the loop (opened lazily on first
    async use); callers may share an already-opened store across multiple
    StatefulAgentLoop instances if they need different configs.
    """

    def __init__(
        self,
        *,
        llm: LLMService,
        store: SessionStore | None = None,
        db_path: str | None = None,
        dsn: str | None = None,
        table_prefix: str | None = None,
        schema: SchemaPolicy | str | None = None,
        config: AgentLoopConfig | None = None,
        tool_registry: ToolRegistry | None = None,
        hooks: AgentHooks | None = None,
        event_bus: AgentEventBus | None = None,
        max_spawn_depth: int | None = None,
        session_cache_size: int = 256,
        timer_backend: Any = None,
    ) -> None:
        """Bind the loop to a store. Pass EITHER a pre-opened ``store=`` (e.g. shared across
        loops) OR a store config to lazily open one: ``dsn=`` (a DSN or sqlite path; ``db_path``
        is an accepted alias) + ``table_prefix=`` + ``schema=`` (a :class:`SchemaPolicy`). The
        loop holds no authoritative session state — it can be freely (re)created to resume any
        session by id: ``send(user_input, session_id=sid)`` loads that session from the store.

        ``session_cache_size`` bounds an LRU of per-session active-window caches (0 disables);
        the cache only accelerates long-lived multi-send loops and is always a rebuildable
        accelerator, never a source of truth.
        """
        self.llm = llm
        if store is not None and any(x is not None for x in (db_path, dsn, table_prefix, schema)):
            raise ValueError(
                "pass EITHER store= (a pre-opened store) OR store-config "
                "(dsn=/db_path=/table_prefix=/schema=) — not both"
            )
        # The store is async (``await open_store(...)``) but construction is sync, so an owned
        # store is opened LAZILY on first async use via :meth:`_ensure_store`. A passed store is
        # already open.
        if store is None:
            raise ValueError("a pre-opened authoritative store is required")
        self.store: SessionStore = store
        self._runtime_worker: Any = None
        self._runtime_worker_context: Any = None
        from power_loop.runtime.timer_backend import TimerBackend
        if timer_backend is not None and not isinstance(timer_backend, TimerBackend):
            raise ValueError('timer_backend must implement create/list/cancel')
        self.timer_backend = timer_backend
        self._dsn = dsn if dsn is not None else (db_path if db_path is not None else DEFAULT_DB_PATH)
        self._table_prefix = table_prefix if table_prefix is not None else DEFAULT_TABLE_PREFIX
        self._schema = schema
        self._explicit_max_spawn_depth = max_spawn_depth
        if store is not None and max_spawn_depth is not None:
            # An explicit limit overrides the (possibly shared) store's setting.
            store.max_spawn_depth = max_spawn_depth
        self._owns_store = store is None
        self._store_open_lock = asyncio.Lock()
        self.config = config if config is not None else AgentLoopConfig()
        if self.config.delegation_policy not in ("single_level", "bounded_depth"):
            raise ValueError("session runtime requires single_level or bounded_depth delegation")
        self.tool_registry = tool_registry
        # Own a FRESH AgentHooks when the caller supplies none — NOT the shared
        # module-level DEFAULT_HOOKS singleton — so per-loop built-in hooks (e.g.
        # the memory recall hook) don't stack across loops or leak config.
        self._runner = AgentRunner(
            event_bus=event_bus, hooks=hooks if hooks is not None else AgentHooks()
        )
        self._register_builtin_hooks()
        self._sync_sids: set[str] = set()

    def _register_builtin_hooks(self) -> None:
        """Register power-loop's default functional hooks on this loop's own
        AgentHooks. They carry a ``builtin.*`` name so a host can override them
        (``hooks.replace(..., name=...)``) or disable them (``hooks.remove(...)``).
        """
        cfg = self.config
        if cfg.memory is not None and getattr(cfg, "builtin_memory_hook", True):
            from power_loop.contracts.hooks import HookPoint
            from power_loop.runtime.memory import MemoryRecallHook

            hook = MemoryRecallHook(
                cfg.memory,
                budget_tokens=int(cfg.memory_budget_tokens or 0),
                position=getattr(cfg, "memory_position", "tail"),
                hooks=self._runner.hooks,
                event_bus=self._runner.event_bus,
            )
            # order=100 → runs AFTER host LLM_BEFORE hooks (default order 0) so
            # memory lands at the true request tail. Skip if the host already
            # registered one under this name (their override wins); a host can
            # also override/disable post-construction via loop.hooks.replace /
            # .remove(MemoryRecallHook.NAME).
            if not self._runner.hooks.has(MemoryRecallHook.NAME):
                self._runner.hooks.register(
                    HookPoint.LLM_BEFORE, hook, order=100, name=MemoryRecallHook.NAME,
                )

    async def ensure_store(self) -> SessionStore:
        """Public accessor: return this loop's store, opening an owned one on first use.

        Construction is sync but the store opens lazily on first async use, so ``loop.store``
        is ``None`` until then. Host integrations that need the store up front — e.g. building
        a :class:`~power_loop.runtime.blackboard.StoreBlackboard` to share with the loop —
        must ``await loop.ensure_store()`` rather than reading ``loop.store`` directly (which
        would capture ``None``).
        """
        return await self._ensure_store()

    async def _ensure_store(self) -> SessionStore:
        """Return the loop's store, opening an owned one on first use.

        Construction is sync but the store is async, so the backend (SQLite/PG/MySQL, by DSN
        scheme) and its schema are opened the first time any async method needs it, routed
        through :func:`power_loop.runtime.store.factory.open_store`. A supplied store is
        returned unchanged.
        """
        if self.store is not None:
            return self.store
        async with self._store_open_lock:
            if self.store is None:
                from power_loop.runtime.store.factory import open_store

                self.store = await open_store(
                    self._dsn,
                    max_spawn_depth=(
                        MAX_SPAWN_DEPTH if self._explicit_max_spawn_depth is None
                        else self._explicit_max_spawn_depth
                    ),
                    table_prefix=self._table_prefix,
                    schema=self._schema,
                )
        return self.store

    def extend_rounds(self, session_id: str, rounds: int) -> bool:
        """给**正在跑**的会话加轮数：它在下一轮开始时把轮数上限加上 ``rounds``。
        会话没在跑（锁没被占）返回 False——空闲的会话用 follow_up / send 的 max_rounds。"""
        entry = _SESSION_SYNC.get(session_id)
        if entry is None or not entry.lock.locked() or int(rounds) <= 0:
            return False
        entry.round_bonus += int(rounds)
        return True

    @property
    def hooks(self):
        return self._runner.hooks

    @property
    def event_bus(self):
        return self._runner.event_bus

    @staticmethod
    def _session_busy(sid: str) -> bool:
        entry = _SESSION_SYNC.get(sid)
        return entry is not None and entry.lock.locked()

    @staticmethod
    def _release_idle_sync(sid: str) -> None:
        with _SESSION_SYNC_GUARD:
            entry = _SESSION_SYNC.get(sid)
            if (entry is None or entry.users or entry.lock.locked()
                    or entry.queue_lock.locked() or entry.pending_hint > 0):
                return
            for loop in list(entry.refs.values()):
                loop._sync_sids.discard(sid)
            del _SESSION_SYNC[sid]

    def _resolve_registry(
        self, tools: Sequence[str] | ToolRegistry | None
    ) -> ToolRegistry | None:
        if tools is None:
            return self.tool_registry
        if isinstance(tools, ToolRegistry):
            return tools
        if self.tool_registry is None:
            return None
        return self.tool_registry.subset(tools)

    async def _run_session_send(
        self, sid: str, *, batch, ownership, config: AgentLoopConfig,
        tool_registry: ToolRegistry | None, hooks: AgentHooks, event_bus: AgentEventBus,
        stop_event: CancellationLike, system_prompt: str | None = None,
        max_rounds: int | None = None, response_format: dict[str, Any] | None = None,
        with_history: bool = True, boundary=None,
        effective_tools: frozenset[str] | None = None,
    ) -> StatefulResult:
        """Run one claimed send on the session-native boundary (design 215 §7–§8).

        The claim transaction already wrote the merged user message and installed the
        owner fence. This method reads history ONCE, appends every model/tool/follow-up
        row to memory and the store together, and builds the end-of-send projection from
        the in-memory rows. The caller (worker) writes the result message + input terminal
        states through ``RuntimeInputStore.final``.
        """
        from power_loop.runtime.task_runtime import _SESSION_SEND, SessionSend
        store = await self._ensure_store()
        send = SessionSend(store=store, target=batch.target, batch=batch, ownership=ownership)
        token = _SESSION_SEND.set(send)
        try:
            async with store.send_read_scope(sid, ownership=ownership) as reads:
                reads.runtime["send_index"] = batch.send_index
                reads.assistant_send_index = batch.send_index
                reads.assistant_ref = None
                # The claim already wrote the merged user message at batch.message_seq;
                # seed the cursor and piggyback boundary markers (design 217).
                reads.next_seq = batch.message_seq + 1
                reads.wake_inbox_seq = batch.wake_inbox_seq
                reads.cancel_seq = batch.cancel_seq
                reads.background_version = batch.background_version
                reads.runtime_version = batch.runtime_version
                # The claim's post-lock session row already tells us when the session was last
                # active. Seed the existing touch throttle with that fact; a scope holding a
                # newer value keeps it. No extra read/cache: the claim write fence still runs.
                reads.touched = max(reads.touched, batch.session_updated_at)
                res = await self._run_session_send_impl(
                    sid, batch=batch, ownership=ownership, send=send, config=config,
                    tool_registry=tool_registry, hooks=hooks, event_bus=event_bus,
                    stop_event=stop_event, system_prompt=system_prompt, max_rounds=max_rounds,
                    response_format=response_format, with_history=with_history, boundary=boundary,
                    effective_tools=effective_tools,
                )
                res.next_seq = reads.next_seq
                return res
        finally:
            _SESSION_SEND.reset(token)

    async def _run_session_send_impl(
        self, sid: str, *, batch, ownership, send, config, tool_registry, hooks, event_bus,
        stop_event, system_prompt, max_rounds, response_format, with_history, boundary=None,
        effective_tools: frozenset[str] | None = None,
    ) -> StatefulResult:
        store = self.store
        projector = config.representation
        current_send_index = batch.send_index
        sink = SQLiteSink(store, sid)
        sink.send_index = current_send_index

        # ── ONE bounded entry read from the projection layer (design 216 §7.4). Past sends
        # reach the model only through their stored projections; the current send's raw rows
        # are the claim's merged user message plus everything appended in memory below. ──
        # The claim already returned the merged user row it wrote in this send's transaction
        # (content, seq, send_index, meta). Seed it instead of selecting the row back.
        claim_row = batch.user_row
        is_reclaimed_resume = bool(
            getattr(batch, "is_reclaimed", False) and getattr(batch, "reclaimed_has_assistant", False)
        )
        if is_reclaimed_resume:
            reclaimed_rows = await store.load_active_messages(sid, send_index=current_send_index)
            current_raw_rows: list[Any] = list(reclaimed_rows) if reclaimed_rows else [claim_row]
        else:
            current_raw_rows = [claim_row]
        historical_end_idx = 0
        window = None
        if not with_history:
            history = [_row_to_loop_message(r) for r in current_raw_rows]
            hist_seqs: list[int | None] = [r.seq for r in current_raw_rows]
            hist_ords: list[int | None] = list(hist_seqs)
        else:
            from power_loop.runtime.representation import resolve_send_projections

            version = int(getattr(projector, "version", 0) or 0)
            cap = getattr(config, "max_context_rows", None)
            send_limit = int(cap) + 1 if cap and int(cap) > 0 else None
            include_seed = (
                current_send_index == 1
                and int(getattr(batch, "inbox_version", 0) or 0) > len(batch.input_refs)
            )
            window = await store.load_projection_window(
                sid, current_send_index=current_send_index, send_limit=send_limit,
                include_seed=include_seed, fold_stats_json=getattr(batch, "fold_stats_json", None),
            )
            compact = window.compact
            cutoff = (compact.compact_to_send or 0) if compact is not None else 0
            # Group window rows by send_index with 'repaired' id-based arbitration (Design 217 §5.1).
            _res_compact, by_send = resolve_send_projections(
                ([compact] if compact is not None else []) + list(window.rows),
                before_send_index=current_send_index,
            )
            if _res_compact is not None:
                compact = _res_compact
                cutoff = compact.compact_to_send if compact.compact_to_send is not None else cutoff
            for si in range(max(1, int(window.window_lo)), current_send_index):
                rows = by_send.get(si, [])
                if rows and all(r.kind in ("seed", "repaired") for r in rows):
                    continue
                accepts = getattr(projector, "accepts_version", None)
                current_rows = [
                    r for r in rows
                    if r.kind in ("seed", "repaired")
                    or (accepts(int(r.projector_version or 0)) if callable(accepts) else int(r.projector_version or 0) == version)
                ]
                stale = len(current_rows) != len(rows)  # at least one stale/other-version row
                if current_rows and not stale:
                    continue
                # A send with any stale row must be rebuilt even if a sibling row is current;
                # a send with no rows at all is only rebuilt when original audit rows exist.
                raw = [r for r in await store.load_active_messages(sid, send_index=si)
                       if r.name != "compact_note"]
                if not raw:
                    if stale:
                        raise RuntimeRequestError(
                            "projection_unavailable",
                            f"send {si}: stale projection has no active audit rows to rebuild it",
                        )
                    continue  # truly empty index: no projection and no raw history
                try:
                    repaired = await self._heal_send_projection(
                        store, sid, send_index=si, rows=raw, projector=projector,
                        ownership=ownership)
                except Exception as exc:
                    raise RuntimeRequestError(
                        "projection_unavailable",
                        f"send {si}: projection repair failed: {exc}",
                    ) from exc
                if not repaired:
                    raise RuntimeRequestError(
                        "projection_unavailable",
                        f"send {si}: projection repair produced no rows",
                    )
                # Heal wrote projections/statistics after the window snapshot. Keep repaired
                # rows for model assembly, but discard the old facts used by the later save.
                window = None
                by_send[si] = list(repaired)
            eligible_sends = [
                si2 for si2 in sorted(by_send)
                if si2 < current_send_index and (si2 == 0 or si2 > cutoff)
            ]
            flat_rows = [r for si2 in eligible_sends for r in by_send[si2]]
            if hasattr(projector, "stamp_render_context"):
                projector.stamp_render_context(flat_rows, current_send_index)
            compact_msgs: list[LoopMessage] = []
            if compact is not None:
                compact_msgs.extend(projector.render([compact]))
            send_chunks: list[tuple[int, list[LoopMessage]]] = []
            for si2 in eligible_sends:
                rendered_chunk = [
                    {"_source_send_index": si2, **m} if isinstance(m, dict) else m
                    for m in projector.render(by_send[si2])
                ]
                send_chunks.append((len(by_send[si2]), rendered_chunk))
            current_msgs = [_row_to_loop_message(r) for r in current_raw_rows]
            if cap and int(cap) > 0:
                # Count `pl_project_messages` rows (consistent with fold_stats_json.rows and
                # load_projection_window(send_limit=cap+1)), dropping whole sends from oldest end.
                total_rows = (1 if compact is not None else 0) + sum(rc for rc, _ in send_chunks)
                drop = 0
                while drop < len(send_chunks) and total_rows > int(cap):
                    total_rows -= send_chunks[drop][0]
                    drop += 1
                if drop:
                    send_chunks = send_chunks[drop:]
            prefix_msgs = [m for _, chunk in send_chunks for m in chunk]
            historical_end_idx = len(compact_msgs) + len(prefix_msgs)
            history = compact_msgs + prefix_msgs + current_msgs
            hist_seqs = ([None] * historical_end_idx + [r.seq for r in current_raw_rows])
            hist_ords = list(hist_seqs)

        current_raw_rows = [_render_batch_row(r) for r in current_raw_rows]
        history = _render_batch_history(history)
        history, hist_seqs, hist_ords, dropped_seqs, synthesized = align_tool_calls(
            history, hist_seqs, hist_ords)
        if with_history:
            historical_end_idx = next(
                (idx for idx, s in enumerate(hist_seqs) if s is not None),
                len(history),
            )
        if dropped_seqs and config.repair_corrupt_history:
            await store.deactivate_messages(sid, dropped_seqs)
        sink.init_history_seqs(hist_seqs, hist_ords)
        sink.send_rows = list(current_raw_rows)
        for row in current_raw_rows:
            sink.remember_input(row.seq, row.role, row.content, row.meta)

        effective_sp = system_prompt if system_prompt is not None else config.system_prompt
        _overrides: dict[str, Any] = {}
        if effective_sp is not None and effective_sp != config.system_prompt:
            _overrides["system_prompt"] = effective_sp
        if max_rounds is not None and int(max_rounds) != config.max_rounds:
            _overrides["max_rounds"] = max(1, int(max_rounds))
        if response_format is not None and response_format != config.response_format:
            _overrides["response_format"] = response_format
        runtime_config = replace(config, **_overrides) if _overrides else config
        effective_registry = self._resolve_registry(tool_registry)
        _eff_tools = effective_tools

        stop = CancellationToken.from_any(stop_event).child()
        send.stop_renewal = stop
        async with self._runner.session_async(session_id=sid):
            loop_token = set_current_loop(self)
            tools_token = set_effective_tools(_eff_tools)
            changes, changes_token = store.begin_polling(sid)
            changes.versions = (
                batch.inbox_version, batch.background_version, batch.runtime_version,
            )
            try:
                async def _drain(*, force=False):
                    if boundary is None:
                        return []
                    return await boundary(final=force)

                worker_ctx = getattr(self, "_runtime_worker_context", None)
                steer_event = (
                    getattr(worker_ctx, "urgent_event", None)
                    if worker_ctx is not None
                    else None
                )
                pipeline = AgentPipeline(
                    llm=self.llm, config=runtime_config, tool_registry=effective_registry,
                    hooks=self._runner.hooks, bus=self._runner.event_bus, ctx=get_ctx(),
                    session_id=sid, stop_event=stop,
                    sink=sink, store=store, drain_follow_ups=_drain,
                    drain_follow_ups_final=lambda: _drain(force=True),
                    steer_event=steer_event,
                )
                pipeline.send_index = current_send_index
                pipeline._historical_end_idx = historical_end_idx
                if is_reclaimed_resume:
                    pipeline._initial_round_index = int(
                        getattr(batch, "reclaimed_next_round_index", 0) or 0
                    )
                try:
                    result: AgentLoopResult = await pipeline.run(history)
                except Exception as exc:
                    await pipeline._emit_error_terminal(exc)
                    raise
            finally:
                store.end_polling(changes_token)
                reset_effective_tools(tools_token)
                reset_current_loop(loop_token)

        # ── End-of-send projection FROM MEMORY (design 217 §5.1 / M1b):
        # On the healthy non-fold fast path, compute double-row ('user'+'project') + inline
        # fold_stats_json in memory and return PendingProjection so Final writes BOTH in its
        # single atomic transaction (0 extra tx, 0 extra control SQL, 0 KV SQL!).
        # Only when a fold is due or statistics require a cold rebuild do we write eagerly.
        pending_projection = None
        if with_history:
            try:
                pending_projection = await self._prepare_or_write_session_projection(
                    store, sid, send_index=current_send_index, rows=sink.send_rows,
                    status=result.status, projector=projector, tool_registry=effective_registry,
                    ownership=ownership, stop_event=stop, window=window,
                    existing_fold_stats_json=getattr(batch, "fold_stats_json", None),
                )
            except (CancellationRequested, SessionLeaseLost):
                raise
            except Exception:
                logger.exception("session projection write failed for %s (continuing)", sid)
        return StatefulResult(
            session_id=sid, status=result.status, final_text=result.final_text, rounds=result.rounds,
            pending_tool_calls=result.pending_tool_calls, usage=result.usage, tool_calls=result.tool_calls,
            passed=result.passed, pass_reason=result.pass_reason,
            new_input_after_pass=result.new_input_after_pass, texts=result.texts,
            result_seq=sink.last_assistant_seq, result_meta=sink.last_assistant_meta,
            pending_projection=pending_projection,
        )

    async def _prepare_or_write_session_projection(
        self, store, sid, *, send_index, rows, status, projector, tool_registry, ownership,
        stop_event, window=None, existing_fold_stats_json=None,
    ):
        """Build double-row projection + inline fold_stats_json in memory; defer to Final unless folding."""
        if status == "pending_tools" or not rows:
            return None
        projected = projector.project_send(rows, send_index=send_index, tool_registry=tool_registry)
        from power_loop.runtime.tool_context import active_engine
        engine = active_engine.get()
        if engine is not None:
            projected = await engine.prepare_projection(projected, rows, send_index)
        if not projected.rows:
            return None
        version = int(getattr(projector, "version", 0) or 0)
        proj_rows_to_write = tuple(
            (pr.kind, pr.content, pr.rendered_text) for pr in projected.rows
        )
        strategy = self.config.fold_strategy
        keep = int(getattr(strategy, "keep_last_sends", 0) or 0)
        ratio = float(getattr(strategy, "trigger_ratio", 0.75) or 0.75)
        threshold = int((self.config.effective_context_budget() or 8000) * ratio)
        cap = self.config.max_context_rows
        row_threshold = cap * ratio if cap and cap > 0 else None

        from power_loop.agent.runtime_store import PendingProjection
        from power_loop.runtime.fold import fold_due
        from power_loop.runtime.store.projection_fold import (
            _encode_state,
            compute_inline_fold_stats,
        )

        provider = getattr(projector, "fold_statistics_policy", None)
        policy = provider() if provider is not None else None
        new_row_objs = [
            ProjectMessageRow(
                session_id=sid, send_index=int(send_index), kind=kind, content=content,
                rendered_text=rendered_text, source_seq_lo=projected.source_seq_lo,
                source_seq_hi=projected.source_seq_hi, compact_from_send=None,
                compact_to_send=None, projector_version=version, token_estimate=None,
                created_at=0, completed_through_send_index=int(send_index),
            )
            for kind, content, rendered_text in proj_rows_to_write
        ]
        # Only attempt inline deferral when status == "completed" (final() writes projection on completed).
        if status == "completed" and window is not None:
            if policy is not None:
                updated_stats, needs_fallback = compute_inline_fold_stats(
                    store, sid,
                    existing_raw=existing_fold_stats_json,
                    projector=projector,
                    policy=policy,
                    new_rows=new_row_objs,
                    send_index=int(send_index),
                    window=window,
                )
                if not needs_fallback and updated_stats is not None:
                    will_fold = (
                        keep > 0
                        and updated_stats["sends"] > keep
                        and fold_due(
                            updated_stats["tokens"], threshold,
                            updated_stats["rows"], row_threshold,
                        )
                    )
                    if not will_fold:
                        return PendingProjection(
                            rows=proj_rows_to_write,
                            source_seq_lo=projected.source_seq_lo,
                            source_seq_hi=projected.source_seq_hi,
                            projector_version=version,
                            fold_stats_json=_encode_state(updated_stats),
                            expected_fold_stats_json=existing_fold_stats_json,
                            projector=projector,
                            policy=policy,
                        )
            elif keep <= 0:
                return PendingProjection(
                    rows=proj_rows_to_write,
                    source_seq_lo=projected.source_seq_lo,
                    source_seq_hi=projected.source_seq_hi,
                    projector_version=version,
                    fold_stats_json=None,
                    projector=projector,
                )

        # Fallback: write eagerly + run fold if triggered (cold rebuild / fold due / non-completed).
        await self._write_session_projection(
            store, sid, send_index=send_index, rows=rows, status=status,
            projector=projector, tool_registry=tool_registry, ownership=ownership,
            stop_event=stop_event, window=window, projected=projected,
        )
        return None

    async def _write_session_projection(
        self, store, sid, *, send_index, rows, status, projector, tool_registry, ownership, stop_event,
        window=None, projected=None,
    ) -> None:
        """Project the finished send from its in-memory raw rows, fenced by the owner."""
        if status == "pending_tools" or not rows:
            return
        if projected is None:
            projected = projector.project_send(rows, send_index=send_index, tool_registry=tool_registry)
            from power_loop.runtime.tool_context import active_engine
            engine = active_engine.get()
            if engine is not None:
                projected = await engine.prepare_projection(projected, rows, send_index)
        version = int(getattr(projector, "version", 0) or 0)
        proj_rows_to_write = [(pr.kind, pr.content, pr.rendered_text) for pr in projected.rows]
        strategy = self.config.fold_strategy
        keep = int(getattr(strategy, "keep_last_sends", 0) or 0)
        ratio = float(getattr(strategy, "trigger_ratio", 0.75) or 0.75)
        threshold = int((self.config.effective_context_budget() or 8000) * ratio)
        cap = self.config.max_context_rows
        row_threshold = cap * ratio if cap and cap > 0 else None
        candidate = await store.prepare_send_projection_fold(
            sid, send_index=send_index, rows=proj_rows_to_write,
            source_seq_lo=projected.source_seq_lo, source_seq_hi=projected.source_seq_hi,
            projector_version=version, projector=projector, keep_last_sends=keep, threshold=threshold,
            row_threshold=row_threshold, ownership=ownership, window=window,
        )
        if candidate is None:
            return
        prior, snapshot = candidate.prior, candidate.rows
        plan, note_ops = await self._plan_and_run_projection_fold(
            sid, projector, prior, snapshot, stop_event=stop_event)
        if plan is None:
            return
        content, rendered_text, from_send, to_send = plan
        committed = await store.commit_projection_fold(
            sid, content=content, rendered_text=rendered_text, from_send=from_send,
            to_send=to_send, projector_version=version,
            expected_prior_to_send=(prior.compact_to_send if prior is not None else None),
            expected_projection_revision=candidate.revision, ownership=ownership,
        )
        if committed:
            await self._apply_fold_notes(store, sid, note_ops)




    async def _heal_send_projection(
        self,
        store: SessionStore,
        sid: str,
        *,
        send_index: int,
        rows: list[Any],
        projector: Representation,
        ownership=None,
    ) -> list[ProjectMessageRow]:
        """Project + persist ONE past send that has no current-version projection rows.

        Used at context-build time for sends whose end-of-send projection never ran (killed
        mid-flight) or was written by another projector version. Deterministic, no LLM, no fold
        (the fold still only runs at end-of-send). Returns the rows that are now usable for
        rendering. A failure is raised to the caller, which turns it into
        ``projection_unavailable`` before the first model call; it is never replaced with raw
        history."""
        version = int(getattr(projector, "version", 0) or 0)
        projected = projector.project_send(
            rows, send_index=send_index, tool_registry=getattr(self, "tool_registry", None)
        )
        from power_loop.runtime.tool_context import active_engine
        engine = active_engine.get()
        if engine is not None:
            projected = await engine.prepare_projection(projected, rows, send_index)
        if not projected.rows:
            return []
        await store.write_send_projection_rows(
            sid, send_index=send_index,
            rows=[(pr.kind, pr.content, pr.rendered_text) for pr in projected.rows],
            source_seq_lo=projected.source_seq_lo, source_seq_hi=projected.source_seq_hi,
            projector_version=version, load_snapshot=False, ownership=ownership,
        )
        logger.info(
            "projection self-heal: session %s send %d projected lazily (%d raw rows)",
            sid, send_index, len(rows),
        )
        return [
            ProjectMessageRow(
                session_id=sid, send_index=int(send_index), kind=pr.kind, content=pr.content,
                rendered_text=pr.rendered_text, source_seq_lo=projected.source_seq_lo,
                source_seq_hi=projected.source_seq_hi, compact_from_send=None,
                compact_to_send=None, projector_version=version, token_estimate=None,
                created_at=0, completed_through_send_index=int(send_index),
            )
            for pr in projected.rows
        ]


    async def _plan_and_run_projection_fold(
        self, sid: str, projector: Representation,
        prior: ProjectMessageRow | None, snapshot: list[ProjectMessageRow],
        stop_event: CancellationLike = None,
    ) -> tuple[tuple[Any, str | None, int, int] | None, tuple[Any, ...]]:
        """Decide whether to fold (token threshold + keep-recent floor) and, if so, run the
        configured ``fold_strategy`` OUTSIDE any lock (bounded by ``fold_timeout_s``). Always keeps
        the most-recent ``keep_last_sends`` whole sends (never splits an atomic tool pair). Rolls any
        prior compact forward so nothing is lost; the folded rows REMAIN (recall_send). Returns
        ``((content, rendered_text, from_send, to_send), note_ops)`` or ``(None, ())``. Soft-fails
        (no fold, rows already written) on any error/timeout — pl_messages stays the source of truth."""
        fold_strategy = self.config.fold_strategy
        try:
            keep = int(getattr(fold_strategy, "keep_last_sends", 0) or 0)
            if keep <= 0:
                return None, ()
            from power_loop.runtime.representation import resolve_send_projections
            eff_prior, by_send = resolve_send_projections(
                ([prior] if prior is not None else []) + list(snapshot)
            )
            live_sends = sorted(si for si in by_send if si > 0)
            if len(live_sends) <= keep:
                return None, ()  # nothing foldable beyond the keep-recent floor
            resolved_rows = [r for si in sorted(by_send) for r in by_send[si]]
            trigger_ratio = float(getattr(fold_strategy, "trigger_ratio", 0.75) or 0.75)
            # Reserve headroom for the ephemeral tail-injected memory block (not
            # part of the projected snapshot, so invisible here) — fold earlier.
            threshold = int((self.config.effective_context_budget() or 8000) * trigger_ratio)
            # Estimate against the SAME hot/cold split the real prompt uses: stamp recency so the kept
            # recent sends render HOT (full) here too. Unstamped they'd all render cold, under-counting
            # the live prompt (whose recent sends ARE hot) → the fold would fire late (recency-fold-1).
            if hasattr(projector, "stamp_render_context"):
                projector.stamp_render_context(resolved_rows, (max(live_sends) + 1) if live_sends else None)
            rendered_prefix = projector.render(
                ([eff_prior] if eff_prior is not None else []) + resolved_rows
            )
            from power_loop.runtime.fold import fold_due
            cap = self.config.max_context_rows
            row_threshold = cap * trigger_ratio if cap and cap > 0 else None
            if not fold_due(estimate_tokens(rendered_prefix), threshold, len(resolved_rows), row_threshold):
                return None, ()  # below threshold — small per-send projections just accumulate
            fold_sends = set(live_sends[: len(live_sends) - keep])
            seed_rows = list(by_send.get(0, ())) if eff_prior is None else []
            fold_rows = [r for si in sorted(fold_sends) for r in by_send[si]]
            to_compact = ([eff_prior] if eff_prior is not None else []) + seed_rows + fold_rows  # roll prior fwd
            from_send = (
                eff_prior.compact_from_send
                if (eff_prior is not None and eff_prior.compact_from_send is not None)
                else min(fold_sends)
            )
            calls = self._fold_calls(sid, stop_event)
            ctx = self._fold_context(sid, projector, calls)
            fr = await self._run_fold_with_timeout(fold_strategy, to_compact, ctx, calls=calls)
            if fr is None:
                return None, ()
            if fr.folded_to_send not in fold_sends:
                logger.warning("projection fold returned an unprocessed cursor for %s; skipping", sid)
                return None, ()
            return (fr.content, fr.rendered_text, from_send, fr.folded_to_send), tuple(fr.note_ops)
        except CancellationRequested:
            raise
        except Exception:
            logger.exception(
                "projection fold planning failed for %s (skipping fold; rows still written)", sid,
            )
            return None, ()

    def _fold_calls(self, sid: str, stop_event: CancellationLike) -> Any:
        """Fold model calls use the same task accounting as ordinary rounds."""
        from power_loop.runtime.fold_calls import FoldCalls
        return FoldCalls(session_id=sid, bus=self._runner.event_bus, cancel_token=stop_event)

    def _fold_context(self, sid: str, projector: Representation, calls: Any) -> Any:
        from power_loop.runtime.fold import FoldContext
        summary = getattr(self.config.fold_strategy, "summary_llm", None) or self.llm
        return FoldContext(session_id=sid, round_index=0, representation=projector,
                           llm=calls.wrap(self.llm), summary_llm=calls.wrap(summary),
                           memory=self.config.memory, tool_registry=self.tool_registry,
                           max_tokens=self.config.max_tokens)

    async def _run_fold_with_timeout(self, fold_strategy: Any, rows: Any, ctx: Any, *, calls: Any) -> Any | None:
        """Discard a timed-out fold while preserving cancellation of the send."""
        timeout = self.config.fold_timeout_s
        deadline = asyncio.timeout(timeout if timeout is not None and timeout > 0 else None)
        try:
            async with deadline:
                result = await fold_strategy.fold(rows, context=ctx)
                # Fold strategies may absorb model errors. Re-raise cancellation
                # inside the deadline so asyncio can consume its own request.
                calls.raise_if_cancelled()
        except TimeoutError:
            timed_out = True
        else:
            timed_out = deadline.expired()
        if calls.cancel_token is not None:
            calls.cancel_token.raise_if_cancelled()
        if timed_out:
            logger.warning(
                "projection fold timed out after %ss for %s (skipping fold this send)",
                timeout, ctx.session_id,
            )
            return None
        return result

    async def _apply_fold_notes(self, store: SessionStore, sid: str, note_ops: tuple[Any, ...]) -> None:
        """Apply an agentic fold's captured NoteOps (best-effort, additive memory — NOT
        transactional with the compact; a rare crash here loses a note, never corrupts context)."""
        for op in note_ops:
            try:
                if getattr(op, "op", None) == "add":
                    await store.add_note(sid, op.content or "", pinned=bool(op.pinned))
                elif getattr(op, "op", None) == "update":
                    await store.update_note(sid, op.note_id, content=op.content, pinned=op.pinned)
            except Exception:
                logger.exception("session %s: applying fold note op failed (continuing)", sid)

# ── helpers ──────────────────────────────────────────────────────────────


def _render_batch_row(row: MessageRow) -> MessageRow:
    """Render a merged-batch user row's canonical JSON body to deterministic text.

    The raw message keeps the JSON for audit; the model reads the equivalent text
    (design 215 §7.3). Non-batch rows pass through unchanged."""
    from power_loop.agent.follow_up import is_batch_content, render_batch_content
    if row.role != "user" or (row.meta or {}).get(CONTENT_ENCODING_META_KEY) != CONTENT_ENCODING_JSON:
        return row
    try:
        content = json.loads(row.content) if row.content is not None else None
    except (ValueError, TypeError):
        return row
    if not is_batch_content(content) or not isinstance(content, Mapping):
        return row
    rendered = render_batch_content(content)
    if isinstance(rendered, list):
        return replace(row, content=json.dumps(rendered, ensure_ascii=False))
    meta = {k: v for k, v in (row.meta or {}).items() if k != CONTENT_ENCODING_META_KEY}
    return replace(row, content=rendered, meta=meta)


def _render_batch_history(history: list[LoopMessage]) -> list[LoopMessage]:
    from power_loop.agent.follow_up import is_batch_content, render_batch_content
    out = []
    for msg in history:
        if msg.get("role") == "user" and is_batch_content(msg.get("content")):
            out.append({**msg, "content": render_batch_content(msg["content"])})
        else:
            out.append(msg)
    return out


def _row_to_loop_message(row: MessageRow) -> LoopMessage:
    msg: LoopMessage = {"role": row.role}
    meta = row.meta or {}
    r_model = meta.get("reasoning_model") or meta.get("_reasoning_model") or ""
    if row.role == "assistant" and meta.get("reasoning_content"):
        msg["reasoning_content"] = meta["reasoning_content"]
        msg["_reasoning_model"] = r_model
    if row.role == "assistant" and meta.get("thinking_blocks"):
        msg["thinking_blocks"] = list(meta["thinking_blocks"])
        msg["_reasoning_model"] = r_model
    if row.content is not None:
        content: Any = row.content
        # Reconstruct structured (multimodal) content that was JSON-encoded on persist, so the
        # model receives the original list/dict — not a literal JSON string. See H6. A corrupt
        # marker / unparseable payload degrades to the raw text rather than raising.
        if (row.meta or {}).get(CONTENT_ENCODING_META_KEY) == CONTENT_ENCODING_JSON:
            try:
                content = json.loads(row.content)
            except (ValueError, TypeError):
                content = row.content
        msg["content"] = content
    if row.tool_calls:
        msg["tool_calls"] = list(row.tool_calls)
    if row.tool_call_id:
        msg["tool_call_id"] = row.tool_call_id
    if row.name:
        msg["name"] = row.name
    return msg


def _as_tool_result_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


_UNSET = object()


class _StatefulLoopOpener:
    """Awaitable + async context manager returned by :meth:`StatefulAgentLoop.open`.

    Supports both::

        async with StatefulAgentLoop.open("sqlite:///./agent.db", llm=llm) as agent:
            turn = await agent.send("Hello")

    and::

        agent = await StatefulAgentLoop.open("sqlite:///./agent.db", llm=llm)
        try:
            turn = await agent.send("Hello")
        finally:
            await agent.aclose()
    """

    def __init__(self, coro: Any) -> None:
        self._coro = coro
        self._loop: StatefulAgentLoop | None = None

    def __await__(self) -> Any:
        return self._coro.__await__()

    async def __aenter__(self) -> StatefulAgentLoop:
        self._loop = await self._coro
        return self._loop

    async def __aexit__(self, *exc: Any) -> None:
        if self._loop is not None:
            await self._loop.aclose()


class StatefulAgentLoop:
    """High-level durable agent facade over :class:`Runtime`.

    Two ways to construct:

    1. **Single-process quickstart** (:meth:`open`) — opens SQLite/PostgreSQL/MySQL,
       starts a local worker, and defaults descriptor/actor/message IDs::

           async with StatefulAgentLoop.open(
               "sqlite:///./agent.db",
               llm=create_llm_service_from_env(),
               system_prompt="You are a concise, durable coding agent.",
           ) as agent:
               turn1 = await agent.send("List the files in this workspace.")
               turn2 = await agent.send("Summarize README.md.", session_id=turn1.session_id)

    2. **Explicit Runtime** (``StatefulAgentLoop(runtime=runtime)``) — binds to an
       already-configured :class:`Runtime` for multi-worker / multi-tenant hosts.
       Closing this facade only closes its own client.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        _owns_runtime: bool = False,
        _owns_store: bool = False,
        _owns_llm: LLMService | None = None,
        _default_actor: Any = None,
        _default_descriptor: Any = None,
    ) -> None:
        self.runtime = runtime
        self.store = runtime.store
        self.client = runtime.client
        self._owns_runtime = _owns_runtime
        self._owns_store = _owns_store
        self._owns_llm = _owns_llm
        self._default_actor = _default_actor
        self._default_descriptor = _default_descriptor

    @classmethod
    def open(
        cls,
        dsn: str = ":memory:",
        *,
        llm: LLMService | None = None,
        store: SessionStore | None = None,
        table_prefix: str = DEFAULT_TABLE_PREFIX,
        tool_registry: ToolRegistry | None = None,
        config: AgentLoopConfig | None = None,
        system_prompt: str | None = None,
        hooks: AgentHooks | None = None,
        event_bus: AgentEventBus | None = None,
        definition_ref: str = "assistant/default@215",
        tenant_id: str = "default",
        principal_id: str = "local",
        node_id: str = "local-node",
        timers_enabled: bool = True,
        runtime_config: Mapping[str, Any] | None = None,
        **runtime_kwargs: Any,
    ) -> _StatefulLoopOpener:
        """Open a self-contained durable :class:`StatefulAgentLoop` in one call.

        Can be used either with ``await StatefulAgentLoop.open(...)`` or directly as
        ``async with StatefulAgentLoop.open(...) as agent:``.
        """
        async def _open() -> StatefulAgentLoop:
            if store is not None and dsn != ":memory:":
                raise ValueError("pass EITHER store= OR dsn= — not both")

            from power_loop.agent.runtime import ExecutionEnvironment, RegistryRuntimeFactory, Runtime
            from power_loop.agent.runtime_types import RuntimeDescriptor, TrustedActor
            from power_loop.runtime.store.factory import open_store

            owns_llm: LLMService | None = None
            effective_llm = llm
            if effective_llm is None:
                from power_loop import create_llm_service_from_env

                effective_llm = create_llm_service_from_env()
                owns_llm = effective_llm

            if config is None:
                effective_config = (
                    AgentLoopConfig(system_prompt=system_prompt)
                    if system_prompt is not None
                    else AgentLoopConfig()
                )
            elif system_prompt is not None:
                effective_config = replace(config, system_prompt=system_prompt)
            else:
                effective_config = config

            owns_store = store is None
            opened_store = (
                store
                if store is not None
                else await open_store(dsn, table_prefix=table_prefix)
            )
            runtime: Any = None
            try:
                async def _build_env(_desc: Any, _ctx: Any) -> ExecutionEnvironment:
                    return ExecutionEnvironment(
                        llm=effective_llm,
                        tool_registry=tool_registry,
                        config=effective_config,
                        hooks=hooks,
                        event_bus=event_bus,
                        owns_llm=False,
                    )

                factory = RegistryRuntimeFactory()
                factory.register(definition_ref, _build_env)
                runtime = Runtime(
                    store=opened_store,
                    factory=factory,
                    node_id=node_id,
                    timers_enabled=timers_enabled,
                    **runtime_kwargs,
                )
                await runtime.worker.start()
            except BaseException:
                if runtime is not None:
                    await runtime.worker.shutdown(timeout_s=5.0, cancel_running=True)
                    await runtime.client.aclose()
                    await runtime.transport.aclose()
                    if runtime.wake_transport is not None:
                        await runtime.wake_transport.aclose()
                if owns_store:
                    await opened_store.close()
                if owns_llm is not None:
                    await owns_llm.close()
                raise

            default_actor = TrustedActor(
                tenant_id=tenant_id,
                principal_id=principal_id,
                session_id=None,
            )
            default_descriptor = RuntimeDescriptor(
                schema_version=2,
                kind="agent",
                definition_ref=definition_ref,
                model_profile_ref=None,
                tool_profile_ref="tools/default@215",
                hook_profile_ref="hooks/default@215",
                resource_profile_ref="resources/default@215",
                config=dict(runtime_config or {}),
                host_context={},
            )
            return cls(
                runtime=runtime,
                _owns_runtime=True,
                _owns_store=owns_store,
                _owns_llm=owns_llm,
                _default_actor=default_actor,
                _default_descriptor=default_descriptor,
            )

        return _StatefulLoopOpener(_open())

    def _resolve_actor(self, actor: Any) -> Any:
        effective = actor if actor is not None else self._default_actor
        if effective is None:
            raise TypeError("actor is required when StatefulAgentLoop is constructed with runtime=")
        return effective

    def _resolve_target(self, target_or_session_id: Any) -> Any:
        if isinstance(target_or_session_id, str):
            from power_loop.agent.runtime_types import TargetRef

            return TargetRef(store_id=self.store.store_id, session_id=target_or_session_id)
        return target_or_session_id

    async def new_session(
        self,
        descriptor: Any = None,
        *,
        actor: Any = None,
        session_id: str | None = None,
    ) -> Any:
        effective_descriptor = descriptor if descriptor is not None else self._default_descriptor
        if effective_descriptor is None:
            raise TypeError("descriptor is required when StatefulAgentLoop is constructed with runtime=")
        effective_actor = self._resolve_actor(actor)
        if session_id is not None:
            return await self.client.create_session(
                effective_descriptor,
                actor=effective_actor,
                options={"session_id": session_id},
            )
        return await self.runtime.open_session(
            effective_descriptor,
            actor=effective_actor,
        )

    async def send(
        self,
        target: Any,
        body: Any = _UNSET,
        *,
        session_id: str | None = None,
        message_id: str | None = None,
        actor: Any = None,
        priority: str = "normal",
        deadline_ms: int | None = None,
        wake: bool = True,
        kind: str = "user",
        reply_route: Any = None,
    ) -> Any:
        """Accept once, then wait through the subscription opened before submission.

        Supports both the explicit Runtime form::

            await loop.send(target, "hello", message_id="msg-1", actor=actor)

        and the shorthand quickstart form (when opened via :meth:`open`)::

            turn1 = await agent.send("hello")
            turn2 = await agent.send("follow up", session_id=turn1.session_id)
        """
        import uuid as _uuid

        effective_actor = self._resolve_actor(actor)
        if body is _UNSET:
            actual_body = target
            if session_id is not None:
                resolved_target = self._resolve_target(session_id)
            else:
                resolved_target = await self.new_session(actor=effective_actor)
            effective_message_id = message_id if message_id is not None else _uuid.uuid4().hex
        else:
            if session_id is not None:
                raise ValueError("pass EITHER target OR session_id — not both")
            resolved_target = self._resolve_target(target)
            actual_body = body
            if message_id is None:
                if not self._owns_runtime:
                    raise TypeError("message_id is required when StatefulAgentLoop is constructed with runtime=")
                effective_message_id = _uuid.uuid4().hex
            else:
                effective_message_id = message_id

        output = await self.client.send_and_subscribe(
            resolved_target, actual_body, message_id=effective_message_id, actor=effective_actor, priority=priority,
            deadline_ms=deadline_ms, wake=wake, kind=kind, reply_route=reply_route,
        )
        try:
            return await output.wait(deadline_ms=deadline_ms)
        finally:
            await output.aclose()

    async def configure_session(self, target: Any, *, actor: Any = None, descriptor: Any = None, cancel_propagation: Any = None) -> Any:
        return await self.client.configure_session(
            self._resolve_target(target), actor=self._resolve_actor(actor), descriptor=descriptor, cancel_propagation=cancel_propagation,
        )

    async def inspect_input(self, input_ref: Any, *, actor: Any = None) -> Any:
        return await self.client.inspect_input(input_ref, actor=self._resolve_actor(actor))

    async def wait(self, input_ref: Any, *, actor: Any = None, deadline_ms: int | None = None) -> Any:
        return await self.client.wait(input_ref, actor=self._resolve_actor(actor), deadline_ms=deadline_ms)

    async def inspect(self, ref: Any, *, actor: Any = None) -> Any:
        return await self.client.inspect(self._resolve_target(ref), actor=self._resolve_actor(actor))

    async def messages(self, target: Any, *, actor: Any = None, after_seq: int | None = None, limit: int = 20) -> Any:
        return await self.client.messages(
            self._resolve_target(target), actor=self._resolve_actor(actor), after_seq=after_seq, limit=limit,
        )

    async def cancel(self, ref: Any, *, actor: Any = None, scope: str = "self", reason: str = "cancelled") -> Any:
        return await self.client.cancel(
            self._resolve_target(ref), actor=self._resolve_actor(actor), scope=scope, reason=reason,
        )

    async def list_children(self, target: Any, *, actor: Any = None, cursor: Any = None, limit: int = 100) -> Any:
        return await self.client.list_children(
            self._resolve_target(target), actor=self._resolve_actor(actor), cursor=cursor, limit=limit,
        )

    async def aclose(self) -> None:
        if self._owns_runtime:
            if self._owns_store:
                await self.runtime.aclose(timeout_s=5.0)
            else:
                await self.runtime.worker.shutdown(timeout_s=5.0)
                await self.runtime.client.aclose()
                await self.runtime.transport.aclose()
                if self.runtime.wake_transport is not None:
                    await self.runtime.wake_transport.aclose()
            if self._owns_llm is not None:
                await self._owns_llm.close()
                self._owns_llm = None
        else:
            await self.client.aclose()

    async def __aenter__(self) -> StatefulAgentLoop:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()


__all__ = ["StatefulAgentLoop", "StatefulResult", "MessageState"]
