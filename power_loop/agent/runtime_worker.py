"""Session-Core execution scheduling (design 217).

The worker discovers ``queued`` / running-expired sessions, claims one batch on a fixed
node (or runs a locally fused ``accept_and_claim`` batch directly), runs the ordinary agent
loop on the session/send/owner_epoch identity, and writes the result through the
accept/claim/final storage boundary with piggybacked tool-round checks and node-level
periodic lease renewal.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import json
import logging
import time
from asyncio import tasks as _asyncio_tasks
from collections import deque
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Any, cast

from power_loop.contracts.events import AgentEventType
from power_loop.core.events import AgentEventBus
from power_loop.runtime.cancellation import CancellationToken
from power_loop.runtime.session_ownership import _CURRENT, SessionOwnership

from .runtime_store import RuntimeInputStore, now_ms
from .runtime_transport import PROTOCOL_VERSION as TRANSPORT_PROTOCOL
from .runtime_transport import SubscriptionSpec, TransportPacket
from .runtime_types import (
    InputRef,
    RequestOptions,
    RuntimeDescriptor,
    RuntimeRequestError,
    ShutdownResult,
    StoreError,
    TargetRef,
    TrustedActor,
    plain,
)

log = logging.getLogger(__name__)


class _FiberTaskHandle(asyncio.Future):
    """Per-fiber Task-compatible handle exposed via ``asyncio.current_task()``.

    Being an ``asyncio.Future`` (not an ``asyncio.Task``), it never registers in
    ``asyncio.all_tasks()`` yet supports ``await`` / ``asyncio.gather`` /
    ``add_done_callback`` and gives each multiplexed fiber its own isolated
    ``cancel()`` / ``cancelling()`` / ``uncancel()`` state. Any ``asyncio.Timeout``
    (including external ``reschedule()`` from another task/context), ``AsyncExitStack``,
    ``asyncio.TaskGroup``, or waiter cleanup targets only the owning fiber without
    cancelling the shared worker ``asyncio.Task`` or sibling fibers.
    """

    def __init__(self, real_task: asyncio.Task, fiber: _SessionFiber, on_cancel) -> None:
        super().__init__(loop=real_task.get_loop())
        self._real_task = real_task
        self._fiber = fiber
        self._on_cancel = on_cancel
        self._cancelling = 0

    def cancel(self, msg=None) -> bool:
        if self.done():
            return False
        self._cancelling += 1
        exc = asyncio.CancelledError() if msg is None else asyncio.CancelledError(msg)
        self._on_cancel(self._fiber, exc)
        return True

    def cancelling(self) -> int:
        return self._cancelling

    def uncancel(self) -> int:
        if self._cancelling > 0:
            self._cancelling -= 1
        return self._cancelling

    def _finish(
        self,
        cancel_exc: asyncio.CancelledError | None = None,
        exc: BaseException | None = None,
    ) -> None:
        if self.done():
            return
        if cancel_exc is not None:
            super().cancel(*(cancel_exc.args if cancel_exc.args else ()))
        elif exc is not None:
            super().set_exception(exc)
            # Mark retrieved so unawaited handles never emit "Future exception was never retrieved"
            # while awaiting / calling result() / exception() still exposes ``exc``.
            super().exception()
        else:
            super().set_result(None)

    @property
    def _must_cancel(self) -> bool:
        return self._fiber.pending_exc is not None

    @property
    def _fut_waiter(self) -> asyncio.Future | None:
        return self._fiber.yielded

    @property
    def _num_cancels_requested(self) -> int:
        return self._cancelling

    @property
    def _cancel_message(self):
        exc = self._fiber.pending_exc
        return exc.args[0] if exc is not None and exc.args else None

    @property
    def _coro(self):
        return self._fiber.coro

    @property
    def _context(self):
        return self._fiber.ctx

    def get_coro(self):
        return self._fiber.coro

    def get_context(self):
        return self._fiber.ctx

    def get_name(self):
        return self._real_task.get_name()

    def set_name(self, value):
        return self._real_task.set_name(value)

    def get_stack(self, *, limit=None):
        return self._real_task.get_stack(limit=limit)

    def print_stack(self, *, limit=None, file=None):
        return self._real_task.print_stack(limit=limit, file=file)


class _SessionFiber:
    """One session coroutine multiplexed inside a RuntimeWorker._run_session Task."""

    __slots__ = (
        "sid",
        "coro",
        "ctx",
        "handle",
        "yielded",
        "is_primary",
        "done",
        "pending_exc",
        "cancel_exc",
        "exc",
        "preclaimed_batch",
    )

    def __init__(
        self,
        sid: str,
        coro,
        ctx: contextvars.Context,
        *,
        real_task: asyncio.Task | None,
        on_cancel,
        is_primary: bool,
        preclaimed_batch: Any = None,
    ) -> None:
        self.sid = sid
        self.coro = coro
        self.ctx = ctx
        self.handle: _FiberTaskHandle | None = (
            _FiberTaskHandle(real_task, self, on_cancel)
            if real_task is not None
            else None
        )
        self.yielded: asyncio.Future | None = None
        self.is_primary = is_primary
        self.done = False
        self.pending_exc: BaseException | None = None
        self.cancel_exc: asyncio.CancelledError | None = None
        self.exc: BaseException | None = None
        self.preclaimed_batch = preclaimed_batch


class _TaskHandoffHost:
    """Per-worker-Task handoff channel for running awaited children in-place at the 1024 task cap."""

    __slots__ = ("queue", "accepting", "active_handoffs", "on_enqueue")

    def __init__(self, on_enqueue) -> None:
        self.queue: deque[tuple[str, object]] = deque()
        self.accepting: bool = True
        self.active_handoffs: int = 0
        self.on_enqueue = on_enqueue

    def __len__(self) -> int:
        return len(self.queue) + self.active_handoffs

    def can_accept(self) -> bool:
        return self.accepting and not self.queue and self.active_handoffs == 0

    def enqueue(self, sid: str, preclaimed_batch) -> None:
        self.queue.append((sid, preclaimed_batch))
        self.on_enqueue()


class _NotifyingCancellationToken(CancellationToken):
    """CancellationToken that immediately wakes an asyncio.Event (0 DB polling)."""

    def __init__(self) -> None:
        super().__init__()
        self.event = asyncio.Event()

    def cancel(self, reason: str = "cancelled") -> None:
        super().cancel(reason)
        self.event.set()


class _SessionExecution:
    """The local context of one running send (no job identity)."""

    def __init__(self, runtime, sid, descriptor, batch, actor, parent_session_id=None):
        self.runtime = runtime
        self.store_id = runtime.store.store_id
        self.session_id = sid
        self.parent_session_id = parent_session_id
        self.node_id = runtime.node_id
        self.boot_id = runtime.boot_id
        self.descriptor = descriptor
        self.batch = batch
        self.ownership = None
        self.input_ref = batch.input_refs[0]
        self.actor = actor
        self.stop = _NotifyingCancellationToken()
        self.stop_event = self.stop.event
        self.cancel_by: str | None = batch.cancel_by
        self.task = None
        self.loop = None
        self.closing = False
        self.finalizing = False
        self.finalized = False
        self.shutdown_interrupted = False
        self.slot_suspended = False
        self._slot_suspend_depth = 0
        self._lost_notified = False
        self._lost_hook_task = None
        # The ordinary LLM boundary extends this same run-local list. None means
        # claim/factory or a non-LLM path has not established that consumption fact.
        self.consumed: list[InputRef] | None = None
        self.wake_pending = False
        self.urgent_event = asyncio.Event()
        self.cancel_hint = False
        self.event_bus = None
        self.tool_evt_listener_mounted: bool = False
        self.tool_evt_listener: Any = None
        self.tool_evt_tasks: set[asyncio.Task] = set()
        self.tool_evt_counts: dict[str, int] = {}
        self.messaged_targets: set[str] = set()
        self.hooks = None
        self.runtime_env = None
        self.tool_registry = None
        self.output: asyncio.Queue = asyncio.Queue(maxsize=256)
        option_values = descriptor.config.get("child_options", descriptor.config)
        self.options = RequestOptions(**{
            k: v for k, v in option_values.items() if k in RequestOptions.__dataclass_fields__
        })
        if batch.max_rounds_override is not None:
            self.options = replace(self.options, max_rounds=batch.max_rounds_override)

    @property
    def urgent_hint(self) -> bool:
        return self.urgent_event.is_set()

    @urgent_hint.setter
    def urgent_hint(self, value: bool) -> None:
        if value:
            self.urgent_event.set()
        else:
            self.urgent_event.clear()

    @property
    def send_index(self):
        return self.batch.send_index

    def snapshot(self):
        from power_loop.core.execution_context import ExecutionContext
        return ExecutionContext(
            self.store_id, self.session_id, self.node_id, self.boot_id,
            input_ref=self.input_ref, owner_epoch=self.batch.owner_epoch,
            actor=self.actor, options=self.options,
            cancel_token=self.stop, host_context=self.descriptor.host_context,
            send_index=self.batch.send_index,
            parent_session_id=self.parent_session_id,
            cancel_seq=self.batch.cancel_seq,
            hooks=self.hooks,
            runtime_env=self.runtime_env,
        )


@dataclass(frozen=True)
class WorkflowDriverSettledEvent:
    """Authoritative post-commit event emitted strictly after a ``workflow_driver`` commits Final (Spec 09 §2.3)."""

    store_id: str
    parent_session_id: str | None
    driver_session_id: str
    run_id: str
    name: str | None
    status: str
    error: str | None
    error_code: str | None
    cancel_by: str | None
    is_resume: bool
    send_index: int
    duration_ms: int
    descriptor: RuntimeDescriptor | None = None


class RuntimeWorker:
    def __init__(self, runtime):
        self.runtime = runtime
        self.inputs = RuntimeInputStore(
            runtime.store,
            hooks_provider=lambda: self.runtime.hooks,
            hook_timeout_s=runtime.hook_timeout_s,
            on_local_claim=self._note_local_claim,
            on_local_claim_cancel=self._unnote_local_claim,
        )
        self._subscriptions, self._listeners = [], []
        self._workflow_driver_settled_listeners: list[Any] = []
        self._driver_live_leaves: dict[str, set[str]] = {}
        self._driver_awaited_handoffs: dict[str, asyncio.Task] = {}
        self._bindings = []
        self._pending = {}
        self._ready_awaited: dict[str, int] = {}
        self._awaited_children: dict[str, int] = {}
        self._awaited_handoffs: dict[str, asyncio.Task] = {}
        self._deferred_handoffs: dict[asyncio.Task, _TaskHandoffHost] = {}
        self._claimed_pending: dict[str, object] = {}
        self._event_coalesce_tasks: dict[str, asyncio.Task] = {}
        self._event_coalesce_due: dict[str, float] = {}
        self._closing_coalesce_sids: set[str] = set()
        self._active = {}
        self._pending_cancels: dict[str, tuple[str | None, bool, str | None]] = {}
        self._pending_urgents: set[str] = set()
        self._slot_waiters: deque[tuple[_SessionExecution, asyncio.Future[bool]]] = deque()
        self._fusing: dict[str, int] = {}
        self._reserved_wakes: set[str] = set()
        self._pending_claims: dict[tuple[str, int], asyncio.Task | None] = {}
        self._closing_release_tasks: set[asyncio.Task] = set()
        self._drivers = set()
        self._tasks = set()
        self._wake = asyncio.Event()
        self._started, self._closing, self._closed = False, False, False
        self._lifecycle_lock = asyncio.Lock()
        self._overflow = False
        self._queued_cursor: str | None = None
        self._recover_cursor: tuple[str, int | None, str] | None = None
        self._guard_monitor = None
        self._guard_lost = False
        self.last_error = None
        # Local health: definitions this node cannot build. Never persisted as a task
        # registry; an incapable node simply leaves the session for a capable one.
        self.capability_missing = set()
        # Local per-session exponential backoff after factory.build() failures:
        # sid -> (consecutive_attempts, retry_after_mono, descriptor_signature).
        # Prevents a single node (or fully rolled-forward cluster) from spinning on
        # release_claim() every periodic tick while preserving multi-node handoff.
        self._build_backoff: dict[str, tuple[int, float, tuple]] = {}
        self.shutdown_result = ShutdownResult(True)

    _MAX_CAPABILITY_MISSING = 256
    _MAX_BUILD_BACKOFF = 512

    def _note_capability_missing(self, ref) -> None:
        if ref in self.capability_missing:
            return
        if len(self.capability_missing) >= self._MAX_CAPABILITY_MISSING:
            self.capability_missing.pop()
        self.capability_missing.add(ref)

    @staticmethod
    def _descriptor_build_key(descriptor) -> tuple:
        cfg = descriptor.config if isinstance(descriptor.config, dict) else {}
        return (
            descriptor.kind,
            descriptor.definition_ref,
            descriptor.model_profile_ref,
            descriptor.tool_profile_ref,
            descriptor.hook_profile_ref,
            descriptor.resource_profile_ref,
            cfg.get("configuration_version"),
        )

    def _build_backoff_active(self, sid: str) -> bool:
        entry = self._build_backoff.get(sid)
        return entry is not None and time.monotonic() < entry[1]

    def _note_build_failure(self, sid: str, descriptor) -> int:
        key = self._descriptor_build_key(descriptor)
        prev = self._build_backoff.get(sid)
        attempts = (prev[0] + 1) if (prev is not None and prev[2] == key) else 1
        base = self.runtime.build_failure_backoff_s
        cap = self.runtime.build_failure_max_backoff_s
        delay = min(cap, base * (2 ** min(attempts - 1, 16))) if base > 0 else 0.0
        if sid not in self._build_backoff and len(self._build_backoff) >= self._MAX_BUILD_BACKOFF:
            self._build_backoff.pop(next(iter(self._build_backoff)))
        self._build_backoff[sid] = (attempts, time.monotonic() + delay, key)
        return attempts

    def on_workflow_driver_settled(self, listener):
        """Subscribe to post-commit ``workflow_driver`` settlement events; returns unsubscribe callable."""
        self._workflow_driver_settled_listeners.append(listener)

        def _unsubscribe() -> None:
            try:
                self._workflow_driver_settled_listeners.remove(listener)
            except ValueError:
                pass

        return _unsubscribe

    @staticmethod
    def _driver_workflow_name(descriptor) -> str | None:
        cfg = descriptor.config
        if not isinstance(cfg, Mapping):
            return None
        wf_cfg = cfg.get("workflow")
        if not isinstance(wf_cfg, Mapping):
            return None
        wf_spec = wf_cfg.get("spec")
        if not isinstance(wf_spec, Mapping):
            return None
        raw = wf_spec.get("name")
        return raw.strip() if isinstance(raw, str) and raw.strip() else None

    async def _prepare_driver_terminal_batch(self, batch):
        """Prepare transient deliver_start_ref and is_resume flag for abnormal workflow_driver termination (POST-299-P1-9)."""
        if batch.descriptor.kind != "workflow_driver":
            return batch, False
        start_mid = batch.start_input_message_id
        if start_mid and len(batch.input_refs) == 1 and batch.input_refs[0].message_id == start_mid:
            return batch, False
        resume_root_ref: InputRef | None = None
        for ref in batch.input_refs:
            rec = await self.inputs.input(self.inputs.db, ref)
            if rec is None or rec.row["kind"] not in ("user", "workflow_continue"):
                continue
            try:
                parsed = json.loads(rec.row["content_json"])
            except Exception:
                continue
            root_rec = rec
            has_resume = isinstance(parsed, dict) and isinstance(parsed.get("workflow_resume"), dict)
            if (
                rec.row["kind"] == "workflow_continue"
                and isinstance(parsed, dict)
                and isinstance(parsed.get("workflow_continue"), dict)
                and isinstance(parsed["workflow_continue"].get("origin_input_ref"), dict)
            ):
                origin_ref = InputRef(**parsed["workflow_continue"]["origin_input_ref"])
                loaded_root = await self.inputs.input(self.inputs.db, origin_ref)
                if loaded_root is not None:
                    root_rec = loaded_root
                    try:
                        root_parsed = json.loads(loaded_root.row["content_json"])
                        if isinstance(root_parsed, dict) and isinstance(root_parsed.get("workflow_resume"), dict):
                            has_resume = True
                    except Exception:
                        pass
            if has_resume and root_rec.ref.message_id != start_mid:
                resume_root_ref = root_rec.ref
        if resume_root_ref is None:
            return batch, False
        if batch.result_route is not None:
            new_route = {
                **batch.result_route,
                "input_ref": plain(resume_root_ref),
            }
            return replace(batch, result_route=new_route), True
        return batch, True

    def _make_driver_terminal_tx_hook(
        self,
        batch,
        *,
        status: str,
        error: str | None,
        cancel_by: str | None,
        is_resume: bool = False,
    ):
        """Close open workflow:run:<run_id> journal atomically on unexpected driver failure/cancel (P1-5 / POST-299-P1-9)."""
        run_id = batch.start_input_message_id or (
            batch.input_refs[0].message_id if batch.input_refs else None
        )
        wf_name = self._driver_workflow_name(batch.descriptor) or str(run_id or batch.target.session_id)

        async def _tx_hook(tx, info):
            if not run_id:
                return None
            from power_loop.workflow import journal

            sid = batch.target.session_id
            saved = await journal.get(self.runtime.store, tx, sid, journal.run_key(run_id))
            if not isinstance(saved, dict) or (saved.get("aggregate_delivered") is True and not is_resume):
                return None
            eff_status = str(info.get("effective_status") or status)
            eff_cby = (
                info.get("effective_cancel_by") or cancel_by
                if eff_status == "cancelled"
                else None
            )
            agg_final: dict[str, Any] = {
                "name": wf_name,
                "status": eff_status,
                "results": {},
                "final": None,
                "usage": {},
                "errors": [error] if error and eff_status != "completed" else [],
                "tolerated": [],
                "cancel_by": eff_cby,
            }
            saved.update(
                status=eff_status,
                cancel_by=eff_cby,
                result=agg_final,
                result_seq=info.get("result_seq"),
                aggregate_delivered=True,
                aggregate_delivered_at=info.get("database_now") or now_ms(),
                continuation={},
            )
            await journal.put(self.runtime.store, tx, sid, journal.run_key(run_id), saved)
            return {"structured_output": agg_final, "result_json": agg_final}

        return _tx_hook

    async def _emit_driver_settled_from_final(
        self,
        *,
        store_id: str,
        parent_session_id: str | None,
        driver_session_id: str,
        start_input_message_id: str | None,
        descriptor,
        final_batch,
        fallback_status: str,
        fallback_error: str | None,
        fallback_error_code: str | None,
        fallback_cancel_by: str | None,
        send_index: int,
    ) -> None:
        """Emit authoritative WorkflowDriverSettledEvent derived from committed final_batch (P0-NEW-1 / P2-2)."""
        committed = final_batch.results[0] if getattr(final_batch, "results", ()) else None
        run_id = start_input_message_id or (
            committed.input_ref.message_id if committed is not None else driver_session_id
        )
        eff_status = committed.status if committed is not None else fallback_status
        eff_error = committed.error if committed is not None else fallback_error
        eff_error_code = committed.error_code if committed is not None else fallback_error_code
        eff_cancel_by = (
            committed.cancel_by
            if committed is not None
            else (fallback_cancel_by if eff_status == "cancelled" else None)
        )
        eff_send_index = int(
            committed.send_index
            if committed is not None and committed.send_index is not None
            else send_index
        )
        if committed is not None and start_input_message_id is not None:
            settled_mids = {res.input_ref.message_id for res in final_batch.results}
            is_resume = start_input_message_id not in settled_mids
        else:
            is_resume = eff_send_index > 1
        await self._notify_workflow_driver_settled(
            WorkflowDriverSettledEvent(
                store_id=store_id,
                parent_session_id=parent_session_id,
                driver_session_id=driver_session_id,
                run_id=str(run_id),
                name=self._driver_workflow_name(descriptor),
                status=str(eff_status),
                error=eff_error,
                error_code=eff_error_code,
                cancel_by=eff_cancel_by,
                is_resume=is_resume,
                send_index=eff_send_index,
                duration_ms=0,
                descriptor=descriptor,
            )
        )

    async def _notify_workflow_driver_settled(self, event: WorkflowDriverSettledEvent) -> None:
        if not self._workflow_driver_settled_listeners:
            return
        for listener in list(self._workflow_driver_settled_listeners):
            try:
                res = listener(event)
                if inspect.isawaitable(res):
                    await res
            except Exception:
                log.warning(
                    "on_workflow_driver_settled listener failed for driver %s",
                    event.driver_session_id,
                    exc_info=True,
                )

    def _clear_build_backoff(self, sid: str) -> None:
        self._build_backoff.pop(sid, None)

    # ── lifecycle ─────────────────────────────────────────────────────────────

    async def start(self):
        async with self._lifecycle_lock:
            await self._start()

    async def _start(self):
        if self._closed:
            raise RuntimeRequestError("session_closed")
        if self._started:
            return
        r = self.runtime
        try:
            preflight = getattr(r.factory, "preflight", None)
            if preflight is not None:
                await preflight(r.required_profiles)
            elif r.required_profiles:
                raise RuntimeRequestError("capability_unavailable", "factory preflight is required")
            if r.process_guard is not None:
                await r.process_guard.acquire()
            for channel in ("activation", "work"):
                binding = SubscriptionSpec(r.namespace, r.store.store_id, channel, r.node_id + "/" + r.boot_id)
                sub = await r.transport.subscribe(binding)
                self._bindings.append(binding)
                self._subscriptions.append(sub)
                await sub.ready()
            # Ready precedes recovery; dispatch begins only after the bounded initial page.
            await self.recover()
            await self._recover_coalesced_sub_evts()
            if r.timer_driver is not None:
                await r.timer_driver.start()
                if not r.timer_driver.status().ready:
                    raise RuntimeRequestError("capability_unavailable", "timer driver is not ready")
        except BaseException:
            if r.timer_driver is not None:
                await r.timer_driver.stop()
            for sub in self._subscriptions:
                await sub.aclose()
            self._subscriptions.clear()
            self._bindings.clear()
            if r.process_guard is not None:
                await r.process_guard.release()
            raise
        self._started = True
        if r.wake_transport is not None:
            async def _on_wake(sid: str, reason: str) -> None:
                if reason in ("urgent", "urgent_running"):
                    self.notify_urgent(sid)
                    if reason == "urgent_running":
                        return
                self._activate(sid)

            async def _on_cancel(sid: str, cby: str) -> None:
                self._activate(sid, cancelled=True, cancel_verified=True, cancel_by=cby)

            await r.wake_transport.subscribe(on_wake=_on_wake, on_cancel=_on_cancel)
        self._listeners = [asyncio.create_task(self._listen(s), context=contextvars.Context()) for s in self._subscriptions]
        self._dispatcher = asyncio.create_task(self._dispatch(), context=contextvars.Context())
        if self._uses_node_batch_renewal():
            if r.recovery_interval_s is not None:
                self._recovery = asyncio.create_task(
                    self._periodic_maintenance(), context=contextvars.Context(),
                )
            else:
                self._recovery = asyncio.create_task(
                    self._batch_renew_periodically(), context=contextvars.Context(),
                )
        else:
            self._recovery = (
                asyncio.create_task(self._recover_periodically(), context=contextvars.Context())
                if r.recovery_interval_s is not None else None
            )
        r.client._accepting = True
        if r.process_guard is not None:
            self._guard_monitor = asyncio.create_task(self._watch_guard(), context=contextvars.Context())

    def _active_llm_count(self) -> int:
        return sum(
            1 for ctx in self._active.values()
            if ctx is None or (ctx.descriptor.kind != "workflow_driver" and not ctx.slot_suspended)
        )

    def _suspended_llm_count(self) -> int:
        return sum(
            1 for ctx in self._active.values()
            if ctx is not None and ctx.slot_suspended
        )

    def available_llm_slots(self) -> int:
        if self._slot_waiters or self._ready_awaited or self._claimed_pending:
            return 0
        return max(0, self.runtime.capacity - self._active_llm_count())

    def _on_slot_released(self) -> None:
        """Grant freed execution slots to waiting parents (FIFO), then wake _dispatch."""
        while self._slot_waiters and self._active_llm_count() < self.runtime.capacity:
            ctx, fut = self._slot_waiters.popleft()
            if fut.done():
                continue
            if (
                self._active.get(ctx.session_id) is not ctx
                or ctx.closing
                or ctx.stop.is_cancelled()
                or ctx._slot_suspend_depth > 0
            ):
                fut.set_result(False)
                continue
            ctx.slot_suspended = False
            fut.set_result(True)
        if not self._closing and self._active_llm_count() < self.runtime.capacity:
            self._wake.set()

    async def _reacquire_slot(self, ctx: _SessionExecution, *, cancel_token=None) -> None:
        from power_loop.contracts.errors import CancellationRequested

        if not ctx.slot_suspended:
            return
        if ctx.closing or self._active.get(ctx.session_id) is not ctx:
            return
        if cancel_token is not None and cancel_token.is_cancelled():
            raise CancellationRequested(cancel_token.reason or "cancelled")
        if ctx.stop.is_cancelled():
            raise CancellationRequested(ctx.stop.reason or "cancelled")
        if not self._slot_waiters and self._active_llm_count() < self.runtime.capacity:
            ctx.slot_suspended = False
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        entry = (ctx, fut)
        self._slot_waiters.append(entry)
        stop_tasks = []
        if not ctx.stop.is_never:
            stop_tasks.append(asyncio.create_task(ctx.stop.wait()))
        if cancel_token is not None and cancel_token is not ctx.stop and not cancel_token.is_never:
            stop_tasks.append(asyncio.create_task(cancel_token.wait()))
        try:
            if stop_tasks:
                done, _ = await asyncio.wait(
                    {fut, *stop_tasks}, return_when=asyncio.FIRST_COMPLETED,
                )
                if fut not in done:
                    if not fut.done():
                        fut.cancel()
                    try:
                        self._slot_waiters.remove(entry)
                    except ValueError:
                        pass
                    reason = (
                        cancel_token.reason if cancel_token is not None and cancel_token.is_cancelled()
                        else ctx.stop.reason
                    )
                    raise CancellationRequested(reason or "cancelled")
                granted = fut.result()
            else:
                granted = await fut
        except BaseException:
            if not fut.done():
                fut.cancel()
            try:
                self._slot_waiters.remove(entry)
            except ValueError:
                pass
            if not fut.cancelled() and fut.done() and fut.exception() is None and fut.result():
                if ctx.stop.is_cancelled() or ctx.closing:
                    ctx.slot_suspended = True
                    self._on_slot_released()
            raise
        finally:
            for st in stop_tasks:
                if not st.done():
                    st.cancel()
            if stop_tasks:
                await asyncio.gather(*stop_tasks, return_exceptions=True)

        if (cancel_token is not None and cancel_token.is_cancelled()) or ctx.stop.is_cancelled():
            if granted and not ctx.slot_suspended:
                ctx.slot_suspended = True
                self._on_slot_released()
            reason = (
                cancel_token.reason if cancel_token is not None and cancel_token.is_cancelled()
                else ctx.stop.reason
            )
            raise CancellationRequested(reason or "cancelled")

    @asynccontextmanager
    async def suspend_execution_slot(
        self, ctx: _SessionExecution | None, *, cancel_token=None, child_sids: tuple[str, ...] = (),
    ):
        """Yield this session's execution slot while waiting for child completion.

        Session ownership in ``_active`` (lease renewal, cancel delivery, single-owner
        fencing) stays intact. Awaited child sessions are queued with priority ahead of
        new top-level work so suspended parents drain instead of saturating ``_tasks``.
        At the 1024 task cap, ``_dispatch()`` hands off an awaited child directly to the
        parent's worker ``_run_session`` Task, decoupling child execution from the tool
        task so ``interrupt="abort"`` and arbitrary wrappers (e.g. ``asyncio.gather``)
        cancel the parent tool cleanly while an independent child continues on its Task.
        On normal exit of the outermost wait, the session re-acquires a worker slot
        before resuming model execution.
        """
        if (
            ctx is None
            or ctx.descriptor.kind == "workflow_driver"
            or self._active.get(ctx.session_id) is not ctx
        ):
            yield
            return
        tracked_children: list[str] = []
        registered_handoffs: list[str] = []
        registered_driver_handoffs: list[str] = []
        parent_task = ctx.task
        effective_sids: list[str] = []
        seen_eff: set[str] = set()
        for child_sid in child_sids:
            if not child_sid or child_sid in seen_eff:
                continue
            seen_eff.add(child_sid)
            effective_sids.append(child_sid)
            # Design 299 P1-3: if awaiting a workflow_driver, also promote any currently live leaves.
            for leaf_sid in list(self._driver_live_leaves.get(child_sid, ())):
                if leaf_sid and leaf_sid not in seen_eff:
                    seen_eff.add(leaf_sid)
                    effective_sids.append(leaf_sid)
        for child_sid in effective_sids:
            tracked_children.append(child_sid)
            self._awaited_children[child_sid] = self._awaited_children.get(child_sid, 0) + 1
            # POST-299-P1-10: Keep handoff slot even for an already-active workflow_driver so
            # leaves spawned later by DurableExecutor inherit parent_task at the 1024-task cap.
            if parent_task is not None and child_sid not in self._driver_awaited_handoffs:
                self._driver_awaited_handoffs[child_sid] = parent_task
                registered_driver_handoffs.append(child_sid)
            if not self._closing and child_sid not in self._active:
                self._pending.pop(child_sid, None)
                self._ready_awaited.setdefault(child_sid, now_ms())
                if parent_task is not None and child_sid not in self._awaited_handoffs:
                    self._awaited_handoffs[child_sid] = parent_task
                    registered_handoffs.append(child_sid)
        ctx._slot_suspend_depth += 1
        if self._slot_waiters:
            kept: deque[Any] = deque()
            for waiting_ctx, fut in self._slot_waiters:
                if waiting_ctx is ctx:
                    if not fut.done():
                        fut.set_result(False)
                else:
                    kept.append((waiting_ctx, fut))
            self._slot_waiters = kept
        if not ctx.slot_suspended:
            ctx.slot_suspended = True
            self._on_slot_released()
        elif tracked_children and not self._closing:
            self._wake.set()
        cancelled_out = False
        try:
            yield
        except asyncio.CancelledError:
            cancelled_out = True
            raise
        finally:
            for child_sid in registered_driver_handoffs:
                if self._driver_awaited_handoffs.get(child_sid) is parent_task:
                    self._driver_awaited_handoffs.pop(child_sid, None)
            for child_sid in registered_handoffs:
                if self._awaited_handoffs.get(child_sid) is parent_task:
                    self._awaited_handoffs.pop(child_sid, None)
            for child_sid in tracked_children:
                count = self._awaited_children.get(child_sid, 0) - 1
                if count <= 0:
                    self._awaited_children.pop(child_sid, None)
                    still_queued = self._ready_awaited.pop(child_sid, None) is not None
                    if still_queued and not self._closing and child_sid not in self._active:
                        self._activate(child_sid)
                else:
                    self._awaited_children[child_sid] = count
            ctx._slot_suspend_depth -= 1
            if (
                ctx._slot_suspend_depth == 0
                and ctx.slot_suspended
                and not cancelled_out
                and not ctx.closing
                and not ctx.stop.is_cancelled()
                and (cancel_token is None or not cancel_token.is_cancelled())
                and self._active.get(ctx.session_id) is ctx
            ):
                await self._reacquire_slot(ctx, cancel_token=cancel_token)

    def _reserved_fuse_slots(self) -> int:
        return sum(1 for sid in self._fusing if self._active.get(sid) is None)

    def _live_task_budget_used(self) -> int:
        return len(self._tasks) + self._reserved_fuse_slots()

    def can_fuse_locally(self, sid: str) -> bool:
        from .stateful_loop import _ExecutionLoop
        return (
            not self._closing
            and sid not in self._active
            and sid not in self._pending
            and sid not in self._claimed_pending
            and not _ExecutionLoop._session_busy(sid)
            and self._live_task_budget_used() < 1024
            and not self._slot_waiters
            and not self._ready_awaited
            and not self._claimed_pending
            and self._active_llm_count() < self.runtime.capacity
        )

    def _begin_fuse(self, sid: str) -> None:
        self._fusing[sid] = self._fusing.get(sid, 0) + 1

    def _end_fuse(self, sid: str) -> None:
        count = self._fusing.get(sid, 0) - 1
        if count <= 0:
            self._fusing.pop(sid, None)
        else:
            self._fusing[sid] = count

    def try_reserve_fuse(self, sid: str) -> bool:
        """Synchronously check local fuse eligibility and pre-reserve a capacity slot."""
        if not self.can_fuse_locally(sid):
            return False
        self._active[sid] = None
        self._begin_fuse(sid)
        return True

    def release_fuse_reservation(self, sid: str, *, dispatched: bool) -> None:
        """Release a fuse slot reservation; free _active[sid] and wake when not dispatched."""
        self._end_fuse(sid)
        missed_wake = sid in self._reserved_wakes
        self._reserved_wakes.discard(sid)
        if not dispatched:
            self._pending_cancels.pop(sid, None)
            self._pending_urgents.discard(sid)
            if self._active.get(sid) is None:
                self._active.pop(sid, None)
            if missed_wake and not self._closing:
                self._activate(sid)
            self._on_slot_released()

    def _note_local_claim(
        self, node_id: str, boot_id: str, claims: list[tuple[str, int]],
    ) -> None:
        r = self.runtime
        if node_id != r.node_id or boot_id != r.boot_id:
            return
        task = asyncio.current_task()
        for sid, epoch in claims:
            key = (str(sid), int(epoch))
            self._pending_claims[key] = task
            if task is not None:
                def _cleanup(_t, _k=key, _owner=task):
                    if self._pending_claims.get(_k) is _owner:
                        self._pending_claims.pop(_k, None)
                task.add_done_callback(_cleanup)

    def _unnote_local_claim(
        self, node_id: str, boot_id: str, claims: list[tuple[str, int]],
    ) -> None:
        r = self.runtime
        if node_id != r.node_id or boot_id != r.boot_id:
            return
        for sid, epoch in claims:
            self._pending_claims.pop((str(sid), int(epoch)), None)

    def _schedule_closing_lease_release(self, batch) -> asyncio.Task | None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return None
        task = asyncio.create_task(
            self._release_closing_claim(batch),
            context=contextvars.Context(),
        )
        self._closing_release_tasks.add(task)
        task.add_done_callback(self._closing_release_tasks.discard)
        return task

    async def _release_closing_claim(self, batch) -> None:
        from power_loop.contracts.errors import SessionLeaseLost
        try:
            await self.inputs.release_claim(batch)
        except SessionLeaseLost:
            pass
        except Exception:
            log.warning(
                "closing lease release failed for %s",
                batch.target.session_id, exc_info=True,
            )
            try:
                await self.inputs.release_orphan_lease(
                    batch.target.session_id,
                    node_id=self.runtime.node_id,
                    boot_id=self.runtime.boot_id,
                    owner_epoch=batch.owner_epoch,
                )
            except Exception:
                log.warning(
                    "closing orphan lease release failed for %s",
                    batch.target.session_id, exc_info=True,
                )

    async def drain_closing_releases(self) -> None:
        while self._closing_release_tasks:
            tasks = tuple(self._closing_release_tasks)
            # asyncio.wait does not cancel tasks if the caller itself is cancelled,
            # ensuring in-flight closing lease releases always finish in the DB.
            await asyncio.wait(tasks)

    def dispatch_claimed(self, batch) -> bool:
        """Schedule a locally fused accept_and_claim or pre-claimed batch without re-claiming.

        Returns False and releases the claimed lease when the worker is already closing.
        When the session does not already hold a local reservation and capacity or the
        task ceiling is currently full, the already-claimed batch is queued in
        ``_claimed_pending`` and started by ``_dispatch()`` as soon as a slot frees.
        """
        sid = batch.target.session_id
        self._pending_claims.pop((sid, int(batch.owner_epoch)), None)
        if self._closing or self._closed:
            if self._active.get(sid) is None:
                self._active.pop(sid, None)
                self._on_slot_released()
            self._schedule_closing_lease_release(batch)
            return False
        already_reserved = sid in self._active and self._active.get(sid) is None
        is_driver = batch.descriptor.kind == "workflow_driver"
        if not already_reserved and (
            self._live_task_budget_used() >= 1024
            or (
                not is_driver
                and (
                    self._slot_waiters
                    or self._ready_awaited
                    or self._active_llm_count() >= self.runtime.capacity
                )
            )
        ):
            self._pending.pop(sid, None)
            self._claimed_pending[sid] = batch
            if self._live_task_budget_used() < 1024 and (
                is_driver
                or (not self._slot_waiters and not self._ready_awaited and self._active_llm_count() < self.runtime.capacity)
            ):
                self._wake.set()
            return True
        self._active[sid] = None
        task = asyncio.create_task(
            self._run_session(sid, preclaimed_batch=batch),
            context=contextvars.Context(),
        )
        self._tasks.add(task)
        task.add_done_callback(self._task_finished)
        return True

    def notify_urgent(self, sid: str) -> None:
        ctx = self._active.get(sid)
        if ctx is not None:
            ctx.urgent_hint = True
        elif sid in self._active:
            self._pending_urgents.add(sid)

    async def _watch_guard(self):
        while True:
            await asyncio.sleep(5)
            try:
                await self.runtime.process_guard.check()
            except Exception as exc:
                self.last_error = "store_lock_lost: " + str(exc)[:500]
                self._guard_lost = True
                await self.shutdown(timeout_s=0, release_leases=False)
                return

    def _activate(
        self, sid, input_ref=None, *, cancelled=False, cancel_reason=None,
        cancel_verified=False, cancel_by=None, is_driver=False,
    ):
        if self._closing:
            return
        if cancelled:
            self._clear_build_backoff(sid)
        if sid in self._active:
            ctx = self._active[sid]
            if ctx is None:
                if cancelled:
                    prev = self._pending_cancels.get(sid)
                    merged_verified = bool(cancel_verified or (prev[1] if prev is not None else False))
                    merged_reason = cancel_reason or (prev[0] if prev is not None else None)
                    merged_by = cancel_by or (prev[2] if prev is not None else None)
                    self._pending_cancels[sid] = (merged_reason, merged_verified, merged_by)
                elif sid in self._fusing:
                    self._reserved_wakes.add(sid)
                elif input_ref is not None:
                    self._pending_urgents.add(sid)
                return
            if ctx is not None and cancelled:
                if cancel_by is not None:
                    ctx.cancel_by = cancel_by
                if cancel_verified:
                    if ctx.descriptor.kind == "workflow_driver":
                        self.inputs.notify_driver_cancel(
                            sid, cancel_by=ctx.cancel_by, reason=cancel_reason or "cancelled",
                        )
                    ctx.stop.cancel(cancel_reason or "cancelled")
                else:
                    ctx.cancel_hint = True
                return
            if ctx is not None and ctx.descriptor.kind == "workflow_driver" and not cancelled:
                self.inputs.notify_driver_wake(sid)
                return
            if ctx is not None and ctx.consumed is None \
                    and input_ref is not None and not cancelled:
                ctx.urgent_hint = True
                return
            if ctx is not None and ctx.consumed is not None \
                    and input_ref is not None and not cancelled \
                    and input_ref not in ctx.consumed:
                ctx.wake_pending = True
            return
        if sid in self._claimed_pending:
            if cancelled and cancel_verified:
                self._claimed_pending[sid] = replace(
                    self._claimed_pending[sid],
                    reclaimed_cancelled=True,
                    cancel_by=cancel_by or self._claimed_pending[sid].cancel_by,
                )
                self._wake.set()
            return
        if sid in self._ready_awaited:
            self._wake.set()
            return
        if self._awaited_children.get(sid, 0) > 0:
            self._pending.pop(sid, None)
            self._ready_awaited.setdefault(sid, now_ms())
            self._wake.set()
            return
        if len(self._pending) >= 1024 and sid not in self._pending:
            self._overflow = True
            return
        if is_driver:
            self._drivers.add(sid)
        self._pending.setdefault(sid, now_ms())
        self._wake.set()

    def _uses_node_batch_renewal(self) -> bool:
        """True when using the default database-fence coordinator (node-level O(1) batch_renew)."""
        from power_loop.runtime.store_session_ownership import StoreSessionOwnershipCoordinator
        coord = self.runtime.coordinator
        return (
            getattr(coord, "installs_session_fence", False)
            and type(coord).renew is StoreSessionOwnershipCoordinator.renew
        )

    async def batch_renew(self):
        """Node-level 1-SQL (MySQL 2-SQL) lease renewal + cancel/close check for all active sessions."""
        r = self.runtime
        owned_at_start: dict[str, int] = {}
        for sid, ctx in self._active.items():
            if ctx is not None:
                owned_at_start[sid] = int(ctx.batch.owner_epoch)
        for sid, b in self._claimed_pending.items():
            owned_at_start[sid] = max(owned_at_start.get(sid, 0), int(b.owner_epoch))
        for sid, epoch in self._pending_claims:
            owned_at_start[sid] = max(owned_at_start.get(sid, 0), int(epoch))
        started = time.monotonic()
        rows = await self.inputs.batch_renew(
            node_id=r.node_id, boot_id=r.boot_id, ttl_s=r.session_lease_ttl_s,
        )
        by_sid = {row["session_id"]: row for row in rows}
        now_mono = started + r.session_lease_ttl_s
        for sid, ctx in list(self._active.items()):
            if (
                ctx is None
                or ctx.closing
                or ctx.finalizing
                or ctx.finalized
                or (ctx.ownership is not None and ctx.ownership.released)
            ):
                continue
            local_epoch = int(ctx.batch.owner_epoch)
            if ctx.ownership is not None and ctx.ownership.expires_at <= started:
                ctx.ownership.lose()
                continue
            row = by_sid.get(sid)
            if row is not None:
                row_epoch = int(row["owner_epoch"])
                if row_epoch == local_epoch:
                    if ctx.ownership is not None:
                        ctx.ownership.expires_at = now_mono
                    if row["lifecycle"] == "closing" or int(row["cancel_seq"]) > ctx.batch.cancel_seq:
                        cby = row.get("cancel_by") or ("removed" if row["lifecycle"] in ("closing", "closed") else "user")
                        ctx.cancel_by = cby
                        if ctx.descriptor.kind == "workflow_driver":
                            self.inputs.notify_driver_cancel(
                                sid, cancel_by=cby, reason=row.get("cancel_reason") or "cancelled",
                            )
                        ctx.stop.cancel(row.get("cancel_reason") or "cancelled")
                elif row_epoch > local_epoch:
                    if ctx.ownership is not None:
                        ctx.ownership.lose()
                # row_epoch < local_epoch: newly claimed during scan; keep claim-time lease.
                continue
            if owned_at_start.get(sid) == local_epoch:
                if ctx.ownership is not None:
                    ctx.ownership.lose()
            # Otherwise newly claimed during scan and not covered by this round; keep claim-time lease.
        for sid, queued_batch in list(self._claimed_pending.items()):
            local_epoch = int(queued_batch.owner_epoch)
            row = by_sid.get(sid)
            if row is not None:
                row_epoch = int(row["owner_epoch"])
                if row_epoch == local_epoch:
                    updated = replace(queued_batch, claimed_at_mono=started)
                    if row["lifecycle"] == "closing" or int(row["cancel_seq"]) > queued_batch.cancel_seq:
                        cby = row.get("cancel_by") or ("removed" if row["lifecycle"] in ("closing", "closed") else "user")
                        updated = replace(updated, reclaimed_cancelled=True, cancel_by=cby)
                    self._claimed_pending[sid] = updated
                elif row_epoch > local_epoch:
                    self._claimed_pending.pop(sid, None)
                # row_epoch < local_epoch: newly claimed during scan; keep claim-time lease.
                continue
            if owned_at_start.get(sid) == local_epoch:
                self._claimed_pending.pop(sid, None)
            # Otherwise newly claimed during scan and not covered by this round; keep claim-time lease.
        # Slow path (P0-1): expire orphan running leases owned by this (node_id, boot_id)
        # that are absent from local active/fusing/pending-claim sets or have a mismatched owner_epoch.
        for row in rows:
            sid = str(row["session_id"])
            epoch = int(row["owner_epoch"])
            if sid in self._fusing:
                continue
            queued_batch = self._claimed_pending.get(sid)
            if queued_batch is not None and int(queued_batch.owner_epoch) >= epoch:
                continue
            pending_key = (sid, epoch)
            if pending_key in self._pending_claims:
                pending_task = self._pending_claims[pending_key]
                if pending_task is None or not pending_task.done():
                    continue
                self._pending_claims.pop(pending_key, None)
            if sid in self._active:
                ctx = self._active[sid]
                if ctx is None:
                    continue
                if ctx.batch.owner_epoch > epoch:
                    continue
                if epoch == ctx.batch.owner_epoch:
                    if ctx.finalized or (
                        not ctx.closing
                        and not (ctx.ownership is not None and ctx.ownership.released)
                    ):
                        continue
            await self.inputs.release_orphan_lease(
                sid,
                node_id=r.node_id,
                boot_id=r.boot_id,
                owner_epoch=epoch,
            )
        return rows

    async def periodic_tick(self, *, limit: int = 32):
        """One periodic node maintenance tick: batch_renew + discover_queued + discover_expired_leases (3/3/4 SQL)."""
        r = self.runtime
        renewed = await self.batch_renew()
        queued_entries = await self.inputs.discover_queued(
            limit=limit,
            after_session_id=self._queued_cursor,
            _with_kind=True,
        )
        queued = [sid for sid, _ in queued_entries]
        expired_rows = await self.inputs.discover_expired_leases(limit=limit)
        for sid, session_kind in queued_entries:
            if self._build_backoff_active(sid):
                continue
            self._activate(sid, is_driver=(session_kind == "workflow_driver"))
        if len(queued_entries) < limit:
            self._queued_cursor = None
            if len(self._pending) < 1024:
                self._overflow = False
        else:
            self._queued_cursor = queued_entries[-1][0]
        reclaimed = []
        for row in expired_rows:
            sid = str(row["session_id"])
            if sid in self._active:
                continue
            needs_model_slot = (
                row["session_kind"] == "agent"
                and row["lifecycle"] == "open"
                and row["cancel_by"] is None
            )
            if needs_model_slot:
                if (
                    self._live_task_budget_used() >= 1024
                    or self._slot_waiters
                    or self._ready_awaited
                    or self._claimed_pending
                    or self._active_llm_count() >= r.capacity
                ):
                    # Respect Worker capacity: queue for _dispatch() instead of bypassing concurrency!
                    self._activate(sid)
                    continue
                # Reserve the capacity slot BEFORE awaiting reclaim_running so neither _dispatch()
                # nor locally fused accept_and_claim can exceed runtime.capacity.
                self._active[sid] = None
                self._begin_fuse(sid)
                dispatched = False
                try:
                    batch = await self.inputs.reclaim_running(
                        TargetRef(r.store.store_id, sid),
                        expected_epoch=int(row["owner_epoch"]),
                        node_id=r.node_id, boot_id=r.boot_id,
                        ttl_s=r.session_lease_ttl_s, can_execute=self._capable,
                    )
                    if batch is None:
                        continue
                    reclaimed.append(batch)
                    if batch.reclaimed_cancelled:
                        recovered = await self.inputs.final(
                            batch, status="cancelled", final_text="",
                            error="cancelled", error_code="cancelled",
                        )
                        await self._notify_results(recovered)
                        if recovered.execution_state == "queued":
                            self._activate(sid)
                    elif not batch.reclaimed_has_assistant and "workflow_node" not in batch.descriptor.config:
                        dispatched = self.dispatch_claimed(batch)
                    else:
                        recovered = await self.inputs.final(
                            batch, status="interrupted", final_text="",
                            error="execution owner lost", error_code="interrupted",
                        )
                        await self._notify_results(recovered)
                        if recovered.execution_state == "queued":
                            self._activate(sid)
                finally:
                    self._end_fuse(sid)
                    missed_wake = sid in self._reserved_wakes
                    self._reserved_wakes.discard(sid)
                    if not dispatched:
                        self._pending_cancels.pop(sid, None)
                        self._pending_urgents.discard(sid)
                        self._active.pop(sid, None)
                        if missed_wake and not self._closing:
                            self._activate(sid)
                        self._on_slot_released()
            elif row["session_kind"] == "workflow_driver":
                self._drivers.add(sid)
                self._begin_fuse(sid)
                try:
                    recovered = await self.inputs.recover(
                        TargetRef(r.store.store_id, sid),
                        node_id=r.node_id, boot_id=r.boot_id, ttl_s=r.session_lease_ttl_s,
                    )
                except BaseException:
                    if sid not in self._pending and sid not in self._active:
                        self._drivers.discard(sid)
                    raise
                finally:
                    self._end_fuse(sid)
                if recovered is None:
                    if sid not in self._pending and sid not in self._active:
                        self._drivers.discard(sid)
                    continue
                reclaimed.append(recovered)
                await self._notify_results(recovered)
                if recovered.results:
                    rec_res = recovered.results[0]
                    if rec_res.status in ("completed", "failed", "cancelled", "interrupted"):
                        entry = await self.inputs.session_entry(TargetRef(r.store.store_id, sid))
                        if entry is not None:
                            rec_desc = RuntimeDescriptor(**json.loads(entry["descriptor_json"]))
                            await self._emit_driver_settled_from_final(
                                store_id=r.store.store_id,
                                parent_session_id=entry["parent_session_id"],
                                driver_session_id=sid,
                                start_input_message_id=entry["start_input_message_id"],
                                descriptor=rec_desc,
                                final_batch=recovered,
                                fallback_status=rec_res.status,
                                fallback_error=rec_res.error,
                                fallback_error_code=rec_res.error_code,
                                fallback_cancel_by=rec_res.cancel_by,
                                send_index=int(entry["send_index"] or 1),
                            )
                if recovered.execution_state == "queued":
                    self._activate(sid, is_driver=True)
                if sid not in self._pending and sid not in self._active:
                    self._drivers.discard(sid)
            else:
                self._begin_fuse(sid)
                try:
                    batch = await self.inputs.reclaim_running(
                        TargetRef(r.store.store_id, sid),
                        expected_epoch=int(row["owner_epoch"]),
                        node_id=r.node_id, boot_id=r.boot_id,
                        ttl_s=r.session_lease_ttl_s, can_execute=self._capable,
                    )
                    if batch is None:
                        continue
                    reclaimed.append(batch)
                    if batch.reclaimed_cancelled:
                        recovered = await self.inputs.final(
                            batch, status="cancelled", final_text="",
                            error="cancelled", error_code="cancelled",
                        )
                    else:
                        recovered = await self.inputs.final(
                            batch, status="interrupted", final_text="",
                            error="execution owner lost", error_code="interrupted",
                        )
                finally:
                    self._end_fuse(sid)
                await self._notify_results(recovered)
                if recovered.execution_state == "queued":
                    self._activate(sid)
        return {"renewed": renewed, "queued": queued, "expired": reclaimed}

    async def _periodic_maintenance(self):
        r = self.runtime
        interval = min(r.recovery_interval_s, r.session_lease_ttl_s / 3)
        limit = min(32, r.claim_limit)
        while not self._closed:
            await asyncio.sleep(interval)
            if self._closed:
                return
            try:
                if self._closing:
                    # Keep renewing active leases while in-flight sends drain during shutdown,
                    # without discovering or activating new queued work (PY-P1-16).
                    if self._active or self._claimed_pending:
                        await self.batch_renew()
                else:
                    await self.periodic_tick(limit=limit)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("periodic maintenance tick failed")

    async def _batch_renew_periodically(self):
        interval = self.runtime.session_lease_ttl_s / 3
        while not self._closed:
            await asyncio.sleep(interval)
            if self._closed:
                return
            if not self._active and not self._claimed_pending:
                continue
            try:
                await self.batch_renew()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("periodic batch_renew failed")

    async def recover(self):
        # The ONLY discovery path: bounded scan of unfinished sessions. No job scan, no
        # pending-inbox-only discovery — a running-expired session with no pending input
        # is still found here so its old wait can be terminated (design 215 §9.3).
        page = await self.inputs.discover_unfinished(
            limit=self.runtime.claim_limit,
            after=self._recover_cursor,
            _with_kind=True,
        )
        for ref, session_kind, _cursor in page:
            if self._build_backoff_active(ref.session_id):
                continue
            self._activate(ref.session_id, is_driver=(session_kind == "workflow_driver"))
        if len(page) < self.runtime.claim_limit:
            self._recover_cursor = None
            if len(self._pending) < 1024:
                self._overflow = False
        else:
            self._recover_cursor = page[-1][2]

    def _schedule_coalesced_event_wake(self, target: TargetRef, delay_s: float) -> None:
        """Schedule a fixed-window debounce wake for Path 1 (standalone SDK / L1+ ancestors)."""
        sid = target.session_id
        if self._closed:
            return
        if self._closing:
            # Record sessions whose sub_evt fired during graceful shutdown drain so the
            # post-drain flush in _shutdown() promotes their pending wake (B1).
            self._closing_coalesce_sids.add(sid)
            return
        eff_delay = max(0.0, float(delay_s))
        new_due = time.monotonic() + eff_delay
        existing = self._event_coalesce_tasks.get(sid)
        existing_due = self._event_coalesce_due.get(sid)
        if existing is not None and not existing.done():
            # Keep an existing earlier timer; cancel and reschedule if the new deadline is earlier.
            if existing_due is None or new_due + 0.01 >= existing_due:
                return
            existing.cancel()

        async def _fire() -> None:
            try:
                if eff_delay > 0:
                    await asyncio.sleep(eff_delay)
                if self._closed:
                    return
                for attempt in range(3):
                    try:
                        await self._flush_one_coalesced_event_wake(target)
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        if attempt >= 2 or self._closed:
                            log.warning(
                                "coalesced subtree_event wake failed for %s after %d attempts",
                                sid, attempt + 1, exc_info=True,
                            )
                        else:
                            await asyncio.sleep(0.2 * (attempt + 1))
            except asyncio.CancelledError:
                raise
            finally:
                if self._event_coalesce_tasks.get(sid) is asyncio.current_task():
                    self._event_coalesce_tasks.pop(sid, None)
                    self._event_coalesce_due.pop(sid, None)

        self._event_coalesce_due[sid] = new_due
        self._event_coalesce_tasks[sid] = asyncio.create_task(
            _fire(), context=contextvars.Context(),
        )

    async def _flush_one_coalesced_event_wake(self, target: TargetRef) -> None:
        should_activate, promoted, has_wake, sample_ref = await self.inputs.promote_pending_wake(
            target, include_host_managed=False,
        )
        if (should_activate or (promoted > 0 and has_wake)) and sample_ref is not None:
            await self.runtime.client._notify(
                target, sample_ref.message_id, sample_ref, ["work", "activation"],
            )
            if self.runtime.wake_transport is not None:
                try:
                    await self.runtime.wake_transport.publish_wake(target.session_id)
                except Exception:
                    log.warning(
                        "wake_transport publish_wake failed for coalesced %s",
                        target.session_id, exc_info=True,
                    )

    async def _recover_coalesced_sub_evts(self) -> None:
        """Boot/reconnect recovery for Path 1 coalesced ``sub_evt:`` items (never in periodic_tick)."""
        try:
            from power_loop.runtime.event_subscriptions import (
                SUB_EVT_ID_PREFIX,
                like_prefix_pattern,
                parse_sub_evt_row_meta,
            )

            rows = await self.runtime.store._db.fetchall(
                f"SELECT id,item_id,session_id,wake,content_json,content_bytes,meta_json FROM {self.inputs.q} "
                "WHERE status='pending' AND wake=0 AND item_id LIKE ? ESCAPE '!' "
                "ORDER BY session_id ASC, id ASC LIMIT 500",
                (like_prefix_pattern(SUB_EVT_ID_PREFIX),),
            )
            if not rows:
                return
            now_ms_val = int(time.time() * 1000)
            min_due_by_sid: dict[str, int] = {}
            poison_by_sid: dict[str, list[int]] = {}
            for r in rows:
                if not str(r["item_id"] or "").startswith(SUB_EVT_ID_PREFIX):
                    continue
                sid = str(r["session_id"])
                meta, err = parse_sub_evt_row_meta(r)
                if err is not None or meta is None:
                    poison_by_sid.setdefault(sid, []).append(int(r["id"]))
                    continue
                due_ms = meta.get("coalesce_due_ms")
                if due_ms is None:
                    continue
                raw_sub_evt = meta.get("sub_evt")
                sub_evt: dict[str, Any] = raw_sub_evt if isinstance(raw_sub_evt, dict) else {}
                if sub_evt.get("host_managed_wake"):
                    continue
                due_int = int(due_ms)
                prev = min_due_by_sid.get(sid)
                if prev is None or due_int < prev:
                    min_due_by_sid[sid] = due_int

            for sid, bad_ids in poison_by_sid.items():
                try:
                    await self.inputs.quarantine_corrupt_sub_evt_tx(
                        TargetRef(self.runtime.store.store_id, sid), bad_ids,
                    )
                except Exception:
                    log.warning("recover: failed quarantining poison sub_evt rows for %s", sid, exc_info=True)

            for sid, min_due in min_due_by_sid.items():
                target = TargetRef(self.runtime.store.store_id, sid)
                if min_due <= now_ms_val:
                    try:
                        await self._flush_one_coalesced_event_wake(target)
                    except Exception:
                        log.warning("recover: failed flushing coalesced sub_evt for %s", sid, exc_info=True)
                else:
                    rem_s = max(0.05, (min_due - now_ms_val) / 1000.0)
                    self._schedule_coalesced_event_wake(target, rem_s)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning("recover: coalesced sub_evt scan failed", exc_info=True)

    def ensure_tool_event_listener(self, ctx: _SessionExecution) -> None:
        """Mount filtered TOOL_CALL_COMPLETED/FAILED listener lazily when tool subs exist."""
        if ctx is None or ctx.tool_evt_listener_mounted or ctx.event_bus is None:
            return
        from power_loop.runtime.event_subscriptions import (
            MAX_TOOL_EVENTS_PER_SEND,
            aggregate_matching_rules,
            emit_subtree_event,
            has_matching_tool_subscriptions,
        )
        from power_loop.runtime.execution_roles import agent_depth_from_facts

        cfg = ctx.descriptor.config if isinstance(ctx.descriptor.config, Mapping) else {}
        if ctx.descriptor.kind != "agent" or "workflow_node" in cfg:
            return
        depth = agent_depth_from_facts(ctx.parent_session_id, cfg)
        if not has_matching_tool_subscriptions(
            cfg.get("event_subscriptions"), current_depth=depth, current_sid=ctx.session_id,
        ):
            return
        ctx.tool_evt_listener_mounted = True
        worker = self

        def _on_tool_evt(event) -> None:
            if event.session_id != ctx.session_id:
                return
            data = event.data
            payload = event.payload if isinstance(event.payload, dict) else {}
            if event.type == AgentEventType.TOOL_CALL_COMPLETED:
                # Design 277 P0-7: pipeline emits TOOL_CALL_COMPLETED(failed=True) after TOOL_CALL_FAILED.
                if getattr(data, "failed", False) or payload.get("failed"):
                    return
                ev_type = "tool_completed"
            elif event.type == AgentEventType.TOOL_CALL_FAILED:
                ev_type = "tool_failed"
            else:
                return
            tool_name = str(getattr(data, "name", "") or payload.get("name") or "")
            tool_call_id = str(getattr(data, "tool_call_id", "") or payload.get("tool_call_id") or "")
            output_text = str(getattr(data, "output", "") or payload.get("output") or "")
            cur_cfg = ctx.descriptor.config if isinstance(ctx.descriptor.config, Mapping) else {}
            cur_subs = cur_cfg.get("event_subscriptions")
            if not cur_subs or not tool_name:
                return
            cur_depth = agent_depth_from_facts(ctx.parent_session_id, cur_cfg)
            raw_child_spec = cur_cfg.get("child_spec")
            child_spec: Mapping[str, Any] = raw_child_spec if isinstance(raw_child_spec, Mapping) else {}
            src_name = child_spec.get("name") or cur_cfg.get("name")
            src_def = (
                cur_cfg.get("specialist_definition")
                or child_spec.get("definition")
                or cur_cfg.get("definition")
            )
            raw_aliases = cur_cfg.get("specialist_definition_aliases")
            src_aliases = (
                [str(a).strip() for a in raw_aliases if isinstance(a, str) and a.strip()]
                if isinstance(raw_aliases, (list, tuple))
                else []
            )
            hits = aggregate_matching_rules(
                cur_subs,
                source_depth=cur_depth,
                source_parent_sid=ctx.parent_session_id,
                event_type=ev_type,
                source_sid=ctx.session_id,
                source_definition=str(src_def) if src_def else None,
                source_definition_aliases=src_aliases,
                source_name=str(src_name) if src_name else None,
                tool_name=tool_name,
            )
            if not hits:
                return
            # Per-(subscriber, send_index) cap of MAX_TOOL_EVENTS_PER_SEND = 10.
            # Keep normal vs truncated buckets separate so one subscriber hitting the cap
            # never leaks the '[truncated: ...]' prefix to another subscriber (Gate-1 P2-4).
            normal_sub_sids: set[str] = set()
            truncated_sub_sids: set[str] = set()
            for sub_sid in hits:
                cnt = ctx.tool_evt_counts.get(sub_sid, 0) + 1
                ctx.tool_evt_counts[sub_sid] = cnt
                if cnt <= MAX_TOOL_EVENTS_PER_SEND:
                    normal_sub_sids.add(sub_sid)
                elif cnt == MAX_TOOL_EVENTS_PER_SEND + 1:
                    truncated_sub_sids.add(sub_sid)
            if not normal_sub_sids and not truncated_sub_sids:
                return
            for bucket_sids, preview_text in (
                (normal_sub_sids, output_text[:200]),
                (
                    truncated_sub_sids,
                    f"[truncated: reached {MAX_TOOL_EVENTS_PER_SEND} tool events this send] {output_text}"[:200],
                ),
            ):
                if not bucket_sids:
                    continue
                filtered_subs = [
                    plain(s) for s in cur_subs
                    if isinstance(s, Mapping) and s.get("subscriber_session_id") in bucket_sids
                ]
                t = asyncio.create_task(
                    emit_subtree_event(
                        worker,
                        store_id=ctx.store_id,
                        tenant_id=ctx.batch.tenant_id,
                        principal_id=ctx.batch.principal_id,
                        source_sid=ctx.session_id,
                        source_parent_sid=ctx.parent_session_id,
                        source_depth=cur_depth,
                        source_name=str(src_name) if src_name else None,
                        source_definition=str(src_def) if src_def else None,
                        source_definition_aliases=src_aliases,
                        source_host_context=ctx.descriptor.host_context,
                        source_start_input_id=ctx.batch.start_input_message_id,
                        subscriptions=filtered_subs,
                        event_type=ev_type,
                        send_index=ctx.batch.send_index,
                        tool_name=tool_name,
                        tool_call_id=tool_call_id,
                        output_preview=preview_text,
                    ),
                    context=contextvars.Context(),
                )
                ctx.tool_evt_tasks.add(t)
                t.add_done_callback(ctx.tool_evt_tasks.discard)

        ctx.tool_evt_listener = _on_tool_evt
        ctx.event_bus.subscribe(AgentEventType.TOOL_CALL_COMPLETED, _on_tool_evt)
        ctx.event_bus.subscribe(AgentEventType.TOOL_CALL_FAILED, _on_tool_evt)

    async def _recover_periodically(self):
        while not self._closing:
            await asyncio.sleep(self.runtime.recovery_interval_s)
            if self._closing:
                return
            try:
                await self.recover()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("periodic recover failed")

    async def _listen(self, subscription):
        index = self._subscriptions.index(subscription)
        binding = self._bindings[index]
        while not self._closing and not self._closed:
            try:
                async for delivery in subscription:
                    # Hints carry no durable input. Lost hints rely on a live boundary
                    # or unfinished discovery (explicit recover if the scan is disabled).
                    packet = delivery.packet
                    payload = packet.payload or {}
                    cancelled = bool(payload.get("cancelled"))
                    reason = payload.get("reason")
                    target_sid = packet.target.session_id
                    if not cancelled and reason in ("urgent", "urgent_running"):
                        self.notify_urgent(target_sid)
                        if reason == "urgent_running" or (
                            packet.channel == "work" and target_sid not in self._active
                        ):
                            await delivery.ack()
                            continue
                    self._activate(
                        target_sid, packet.input_ref,
                        cancelled=cancelled,
                        cancel_reason=reason,
                        cancel_verified=bool(payload.get("verified")),
                    )
                    await delivery.ack()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("runtime %s subscription disconnected", binding.channel)
            if self._closing or self._closed:
                return
            await subscription.aclose()
            while not self._closing and not self._closed:
                await asyncio.sleep(0.2)
                if self._closing or self._closed:
                    return
                try:
                    subscription = await self.runtime.transport.subscribe(binding)
                    self._subscriptions[index] = subscription
                    await subscription.ready()
                    await self.recover()
                    await self._recover_coalesced_sub_evts()
                    break
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await subscription.aclose()
                    log.exception("runtime %s resubscribe failed", binding.channel)

    async def _dispatch(self):
        while not self._closing:
            await self._wake.wait()
            self._wake.clear()
            if self._overflow and len(self._pending) < 924:
                await self.recover()
            while not self._closing:
                can_run_llm = (
                    not self._slot_waiters
                    and self._active_llm_count() < self.runtime.capacity
                )
                if self._live_task_budget_used() >= 1024:
                    # Task ceiling reached: hand off an awaited child directly to its
                    # already-allocated parent worker Task without adding to _tasks.
                    if not (can_run_llm and self._ready_awaited):
                        break
                    handoff_sid = None
                    handoff_host = None
                    for s in self._ready_awaited:
                        ptask = self._awaited_handoffs.get(s)
                        host = self._deferred_handoffs.get(ptask) if ptask is not None else None
                        if host is not None and host.can_accept():
                            handoff_sid = s
                            handoff_host = host
                            break
                    if handoff_sid is None or handoff_host is None:
                        break
                    self._ready_awaited.pop(handoff_sid, None)
                    self._pending.pop(handoff_sid, None)
                    self._awaited_handoffs.pop(handoff_sid, None)
                    batch = self._claimed_pending.pop(handoff_sid, None)
                    self._active[handoff_sid] = None
                    handoff_host.enqueue(handoff_sid, batch)
                    continue
                batch = None
                if can_run_llm and self._ready_awaited:
                    sid = next(iter(self._ready_awaited))
                    self._ready_awaited.pop(sid)
                    self._pending.pop(sid, None)
                    self._awaited_handoffs.pop(sid, None)
                    batch = self._claimed_pending.pop(sid, None)
                elif self._claimed_pending:
                    if can_run_llm:
                        sid, batch = next(iter(self._claimed_pending.items()))
                    else:
                        sid = next(
                            (s for s, b in self._claimed_pending.items() if b.descriptor.kind == "workflow_driver"),
                            None,
                        )
                        if sid is None:
                            sid = next((value for value in self._pending if value in self._drivers), None)
                            if sid is None:
                                break
                            self._pending.pop(sid)
                        else:
                            batch = self._claimed_pending[sid]
                    if batch is not None:
                        self._claimed_pending.pop(sid)
                        self._pending.pop(sid, None)
                elif self._pending:
                    if can_run_llm:
                        sid = next(iter(self._pending))
                    else:
                        sid = next((value for value in self._pending if value in self._drivers), None)
                        if sid is None:
                            break
                    self._pending.pop(sid)
                else:
                    break
                self._active[sid] = None
                task = asyncio.create_task(
                    self._run_session(sid, preclaimed_batch=batch),
                    context=contextvars.Context(),
                )
                self._tasks.add(task)
                task.add_done_callback(self._task_finished)
            if self._overflow and len(self._pending) < 924:
                self._wake.set()

    def _task_finished(self, task):
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("runtime execution failed", exc_info=task.exception())
        self._wake.set()

    async def _run_one_session(self, sid, *, preclaimed_batch=None):
        from .stateful_loop import _ExecutionLoop, _session_sync
        entry = _session_sync(sid)
        entry.users += 1
        entered_owned = False
        try:
            # _dispatch enforces capacity for LLM/background sessions. Non-LLM
            # workflow drivers never take a model slot, including during recovery
            # while all their healthy leaves are still running.
            async with entry.lock:
                entered_owned = True
                await self._run_session_owned(sid, preclaimed_batch=preclaimed_batch)
        finally:
            if not entered_owned:
                self._pending_cancels.pop(sid, None)
                self._pending_urgents.discard(sid)
                if sid in self._active and self._active.get(sid) is None:
                    self._active.pop(sid, None)
                    self._on_slot_released()
                if preclaimed_batch is not None:
                    self._schedule_closing_lease_release(preclaimed_batch)
            entry.users -= 1
            _ExecutionLoop._release_idle_sync(sid)

    async def _run_session(self, sid, *, preclaimed_batch=None):
        """Run the primary session and any full-capacity handed-off children on this Task.

        Multiplexing handed-off children directly on the parent's worker ``_run_session``
        Task keeps total live session tasks <= 1024, preserves each child's single
        ``asyncio.Task`` binding (so child ``asyncio.timeout`` deadlines fire on time),
        and isolates child execution from parent tool cancellation (``interrupt="abort"``
        or ``asyncio.gather``).
        """
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        wake: list[asyncio.Future | None] = [None]

        def _signal_wake() -> None:
            w = wake[0]
            if w is not None and not w.done():
                w.set_result(None)

        def _on_fut_done(_f) -> None:
            _signal_wake()

        host = _TaskHandoffHost(_signal_wake)
        if task is not None:
            self._deferred_handoffs[task] = host

        def _cancel_fiber(fiber: _SessionFiber, exc: asyncio.CancelledError) -> None:
            if fiber.done:
                return
            fut = fiber.yielded
            if fut is not None and not fut.done():
                msg = exc.args[0] if exc.args else None
                if fut.cancel(msg):
                    _signal_wake()
                    return
            fiber.pending_exc = exc
            _signal_wake()

        fibers: list[_SessionFiber] = [
            _SessionFiber(
                sid,
                self._run_one_session(sid, preclaimed_batch=preclaimed_batch),
                contextvars.copy_context(),
                real_task=task,
                on_cancel=_cancel_fiber,
                is_primary=True,
                preclaimed_batch=preclaimed_batch,
            )
        ]

        def _step(fiber: _SessionFiber, exc: BaseException | None = None) -> None:
            fiber.yielded = None
            swapped = False
            handle = fiber.handle
            if task is not None and handle is not None:
                _asyncio_tasks._leave_task(loop, task)
                _asyncio_tasks._enter_task(loop, cast(asyncio.Task[Any], handle))
                swapped = True
            try:
                if exc is not None:
                    yielded = fiber.ctx.run(fiber.coro.throw, exc)
                else:
                    yielded = fiber.ctx.run(fiber.coro.send, None)
            except StopIteration:
                fiber.done = True
                fiber.yielded = None
                return
            except asyncio.CancelledError as c_exc:
                fiber.done = True
                fiber.yielded = None
                fiber.cancel_exc = c_exc
                return
            except BaseException as err:
                fiber.done = True
                fiber.yielded = None
                fiber.exc = err
                if fiber.is_primary:
                    raise
                log.error("handed-off runtime execution failed for %s", fiber.sid, exc_info=err)
                return
            finally:
                if swapped and handle is not None and task is not None:
                    _asyncio_tasks._leave_task(loop, cast(asyncio.Task[Any], handle))
                    _asyncio_tasks._enter_task(loop, task)
            if yielded is None:
                fut = loop.create_future()
                loop.call_soon(lambda _f=fut: None if _f.done() else _f.set_result(None))
                fiber.yielded = fut
                return
            if not isinstance(yielded, asyncio.Future):
                raise RuntimeError(f"unexpected yielded value from coroutine: {yielded!r}")
            yielded._asyncio_future_blocking = False
            fiber.yielded = yielded

        external_cancel: asyncio.CancelledError | None = None

        try:
            while True:
                while host.queue:
                    h_sid, h_batch = host.queue.popleft()
                    host.active_handoffs += 1
                    fibers.append(
                        _SessionFiber(
                            h_sid,
                            self._run_one_session(h_sid, preclaimed_batch=h_batch),
                            contextvars.Context(),
                            real_task=task,
                            on_cancel=_cancel_fiber,
                            is_primary=False,
                            preclaimed_batch=h_batch,
                        )
                    )

                progressed = False
                for fiber in list(fibers):
                    if fiber.done:
                        continue
                    if fiber.pending_exc is not None:
                        exc_to_throw = fiber.pending_exc
                        fiber.pending_exc = None
                        fut = fiber.yielded
                        if fut is not None and not fut.done():
                            msg = exc_to_throw.args[0] if exc_to_throw.args else None
                            if fut.cancel(msg):
                                progressed = True
                                continue
                        _step(fiber, exc_to_throw)
                        progressed = True
                    elif fiber.yielded is None or fiber.yielded.done():
                        _step(fiber)
                        progressed = True

                still_alive: list[_SessionFiber] = []
                for fiber in fibers:
                    if not fiber.done:
                        still_alive.append(fiber)
                        continue
                    if fiber.handle is not None:
                        fiber.handle._finish(fiber.cancel_exc, fiber.exc)
                    if fiber.is_primary:
                        host.accepting = False
                    else:
                        host.active_handoffs -= 1
                        if not self._closing:
                            self._wake.set()
                fibers = still_alive

                if not fibers and not host.queue:
                    break
                if progressed or host.queue:
                    continue

                w = loop.create_future()
                wake[0] = w
                attached: list[asyncio.Future] = []
                for fiber in fibers:
                    fut = fiber.yielded
                    if fut is not None:
                        if fut.done():
                            _signal_wake()
                            break
                        fut.add_done_callback(_on_fut_done)
                        attached.append(fut)
                try:
                    await w
                except asyncio.CancelledError as exc:
                    # Per-fiber timeouts / TaskGroups target fiber.handle.cancel() directly,
                    # so a CancelledError on the real worker Task is always an external
                    # cancellation (e.g. worker.shutdown() or explicit task.cancel()).
                    external_cancel = exc
                    msg = exc.args[0] if exc.args else None
                    for fiber in fibers:
                        if fiber.handle is not None:
                            fiber.handle.cancel(msg)
                        else:
                            _cancel_fiber(fiber, exc)
                finally:
                    wake[0] = None
                    for fut in attached:
                        fut.remove_done_callback(_on_fut_done)

            if external_cancel is not None and (task is None or task.cancelling() > 0):
                raise external_cancel
        finally:
            host.accepting = False
            if task is not None and self._deferred_handoffs.get(task) is host:
                self._deferred_handoffs.pop(task, None)
            while host.queue:
                h_sid, h_batch = host.queue.popleft()
                if self._active.get(h_sid) is None:
                    self._active.pop(h_sid, None)
                    self._on_slot_released()
                if h_batch is not None:
                    self.dispatch_claimed(h_batch)
                elif not self._closing:
                    self._activate(h_sid)
            unfinished = [f for f in fibers if not f.done]
            if unfinished:
                teardown_exc = asyncio.CancelledError("worker fiber teardown")
                for fiber in unfinished:
                    if fiber.yielded is not None and not fiber.yielded.done():
                        fiber.yielded.cancel("worker fiber teardown")
                    fiber.pending_exc = teardown_exc
                while unfinished:
                    progressed = False
                    for fiber in list(unfinished):
                        if fiber.done:
                            continue
                        if fiber.pending_exc is not None:
                            exc_to_throw = fiber.pending_exc
                            fiber.pending_exc = None
                            fut = fiber.yielded
                            if fut is not None and not fut.done():
                                if fut.cancel("worker fiber teardown"):
                                    progressed = True
                                    continue
                            try:
                                _step(fiber, exc_to_throw)
                            except BaseException:
                                fiber.done = True
                            progressed = True
                        elif fiber.yielded is None or fiber.yielded.done():
                            try:
                                _step(fiber)
                            except BaseException:
                                fiber.done = True
                            progressed = True
                    unfinished = [f for f in unfinished if not f.done]
                    if not unfinished:
                        break
                    if progressed:
                        continue
                    w = loop.create_future()
                    wake[0] = w
                    attached = []
                    for fiber in unfinished:
                        fut = fiber.yielded
                        if fut is not None:
                            if fut.done():
                                _signal_wake()
                                break
                            fut.add_done_callback(_on_fut_done)
                            attached.append(fut)
                    try:
                        await w
                    except BaseException:
                        break
                    finally:
                        wake[0] = None
                        for fut in attached:
                            fut.remove_done_callback(_on_fut_done)
            for fiber in fibers:
                forced_unstarted = not fiber.done
                if forced_unstarted:
                    try:
                        fiber.ctx.run(fiber.coro.close)
                    except Exception:
                        log.warning("forced close of unfinished fiber %s", fiber.sid, exc_info=True)
                if fiber.sid in self._active and (forced_unstarted or self._active.get(fiber.sid) is None):
                    self._pending_cancels.pop(fiber.sid, None)
                    self._pending_urgents.discard(fiber.sid)
                    self._active.pop(fiber.sid, None)
                    self._on_slot_released()
                    if fiber.preclaimed_batch is not None:
                        self._schedule_closing_lease_release(fiber.preclaimed_batch)
                if fiber.handle is not None:
                    fiber.handle._finish(fiber.cancel_exc, fiber.exc)

    # ── one send on a fixed node ──────────────────────────────────────────────

    async def _run_session_owned(self, sid, *, preclaimed_batch=None):
        from power_loop.contracts.errors import CancellationRequested, SessionLeaseLost
        from power_loop.contracts.hooks import HookPoint
        from power_loop.core.execution_context import _bind_execution_context
        from power_loop.core.execution_notifications import notify

        from .stateful_loop import _ExecutionLoop

        r = self.runtime
        store = r.store
        target = TargetRef(store.store_id, sid)
        ctx = None
        env = None
        env_ctx = None
        env_ctx_entered = False
        bus = None
        on_delta = None
        output_task = None
        renewal = None
        ownership = None
        ownership_token = None
        external_ownership = None
        batch = preclaimed_batch
        normal_final = None
        driver_requeue = False
        before_final_ran = False
        before_final_err: str | None = None

        async def _run_before_final_once() -> None:
            nonlocal before_final_ran, before_final_err
            if before_final_ran or env is None or env.on_before_final is None:
                return
            if ownership is not None and ownership.lost:
                raise SessionLeaseLost(sid)
            before_final_ran = True
            try:
                await env.on_before_final()
            except Exception as bf_exc:
                before_final_err = str(bf_exc) or type(bf_exc).__name__
                raise

        async def _flush_output():
            nonlocal output_task, on_delta
            if bus is not None and (on_delta is not None or (ctx is not None and ctx.tool_evt_listener is not None)):
                await bus.drain(timeout=r.hook_timeout_s)
                if on_delta is not None:
                    bus.unsubscribe(on_delta)
                    on_delta = None
                if ctx is not None and ctx.tool_evt_listener is not None:
                    bus.unsubscribe(ctx.tool_evt_listener)
                    ctx.tool_evt_listener = None
                    ctx.tool_evt_listener_mounted = False
            if ctx is not None and ctx.tool_evt_tasks:
                pending_evts = [t for t in ctx.tool_evt_tasks if not t.done()]
                if pending_evts:
                    await asyncio.gather(*pending_evts, return_exceptions=True)
            if output_task is not None and ctx is not None:
                task = output_task
                output_task = None
                await ctx.output.put(None)
                await asyncio.gather(task, return_exceptions=True)

        try:
            if batch is not None:
                pass
            elif getattr(r.coordinator, "installs_session_fence", False):
                # The claim transaction is the whole entry: under the state lock it reads
                # the descriptor/identity and the real pending batch, checks capability
                # before writing the owner, and returns the merged user row it wrote.
                batch = await r.coordinator.claim(
                    self.inputs, target, node_id=r.node_id, boot_id=r.boot_id,
                    ttl_s=r.session_lease_ttl_s, can_execute=self._capable)
                if batch is None:
                    reclaimed_or_queued = await self._recover_stale(target)
                    if reclaimed_or_queued is False:
                        return
                    if reclaimed_or_queued is True:
                        batch = await r.coordinator.claim(
                            self.inputs, target, node_id=r.node_id, boot_id=r.boot_id,
                            ttl_s=r.session_lease_ttl_s, can_execute=self._capable)
                        if batch is None:
                            return
                    else:
                        # 0-assistant crash rerun: reclaim_running returned a fresh ClaimedBatch!
                        batch = reclaimed_or_queued
            else:
                # A foreign coordinator's acquire decision needs the session facts before
                # claim. Keep this single merged entry read on that topology only; the
                # database-fence topology gets the same facts inside claim.
                entry = await self.inputs.session_entry(target)
                if entry is None or entry["lifecycle"] != "open":
                    return
                descriptor = RuntimeDescriptor(**json.loads(entry["descriptor_json"]))
                if descriptor.kind == "workflow_driver":
                    self._drivers.add(sid)
                if not self._capable(descriptor):
                    return
                if self._needs_recovery(entry):
                    recovered = await self.inputs.recover(
                        target, node_id=r.node_id, boot_id=r.boot_id,
                        ttl_s=r.session_lease_ttl_s)
                    if recovered is None:
                        return
                    await self._notify_results(recovered)
                    if descriptor.kind == "workflow_driver" and recovered.results:
                        rec_res = recovered.results[0]
                        if rec_res.status in ("completed", "failed", "cancelled", "interrupted"):
                            await self._emit_driver_settled_from_final(
                                store_id=target.store_id,
                                parent_session_id=entry["parent_session_id"],
                                driver_session_id=target.session_id,
                                start_input_message_id=entry["start_input_message_id"],
                                descriptor=descriptor,
                                final_batch=recovered,
                                fallback_status=rec_res.status,
                                fallback_error=rec_res.error,
                                fallback_error_code=rec_res.error_code,
                                fallback_cancel_by=rec_res.cancel_by,
                                send_index=int(entry["send_index"] or 1),
                            )
                    if recovered.execution_state != "queued":
                        return
                elif entry["execution_state"] != "queued":
                    return
                external_ownership = await r.coordinator.acquire(
                    (store.store_id, sid), owner_id=r.node_id + "/" + r.boot_id,
                    ttl_s=r.session_lease_ttl_s, on_lost=lambda: None)
                if external_ownership is None:
                    return
                batch = await self.inputs.claim(
                    target, node_id=r.node_id, boot_id=r.boot_id,
                    ttl_s=r.session_lease_ttl_s, can_execute=self._capable)
                if batch is None:
                    return

            descriptor = batch.descriptor
            if descriptor.kind == "workflow_driver":
                self._drivers.add(sid)
            actor = TrustedActor(batch.tenant_id, batch.principal_id, sid)

            # The claim installed the fence; build the local handle from it. Per-ownership
            # process caches are cleared so no seq/index survives a change of owner.
            if external_ownership is None:
                claim_mono = (
                    batch.claimed_at_mono
                    if batch.claimed_at_mono is not None
                    else time.monotonic()
                )
                ownership = SessionOwnership(
                    (store.store_id, sid), r.node_id + "/" + r.boot_id,
                    claim_mono + r.session_lease_ttl_s, lambda: None,
                    epoch=batch.owner_epoch,
                    node_id=r.node_id, boot_id=r.boot_id, installs_fence=True,
                )
            else:
                ownership = external_ownership
                ownership.epoch = batch.owner_epoch
                ownership.node_id, ownership.boot_id = r.node_id, r.boot_id
                ownership.installs_fence = True
            store._forget_appended(sid)
            for cache in ("_send_indexes", "_change_versions"):
                getattr(store, cache, {}).pop(sid, None)

            ctx = _SessionExecution(
                r, sid, descriptor, batch, actor, batch.parent_session_id
            )
            cur_task = asyncio.current_task()
            ctx.task = getattr(cur_task, "_real_task", cur_task)
            ctx.ownership = ownership
            self._active[sid] = ctx
            pending_cancel = self._pending_cancels.pop(sid, None)
            if pending_cancel is not None:
                p_reason, p_verified, p_by = pending_cancel
                if p_by is not None:
                    ctx.cancel_by = p_by
                if p_verified:
                    if descriptor.kind == "workflow_driver":
                        self.inputs.notify_driver_cancel(
                            sid, cancel_by=ctx.cancel_by, reason=p_reason or "cancelled",
                        )
                    ctx.stop.cancel(p_reason or "cancelled")
                else:
                    ctx.cancel_hint = True
            if sid in self._pending_urgents:
                self._pending_urgents.discard(sid)
                ctx.urgent_hint = True
            if descriptor.kind == "workflow_driver":
                self._on_slot_released()

            def _on_ownership_lost() -> None:
                ctx.stop.cancel("session ownership lost")
                if not ctx._lost_notified and r.hooks is not None:
                    ctx._lost_notified = True
                    payload = {
                        "execution": ctx.snapshot(),
                        "session_id": sid,
                        "owner_epoch": ctx.batch.owner_epoch,
                    }
                    ctx._lost_hook_task = asyncio.create_task(
                        notify(r.hooks, HookPoint.EXECUTION_LOST, payload, timeout_s=r.hook_timeout_s),
                        context=contextvars.Context(),
                    )

            ownership.on_lost = _on_ownership_lost
            ownership_token = _CURRENT.set(ownership)
            renewal = (
                None if self._uses_node_batch_renewal()
                else asyncio.create_task(self._renew(sid, batch, ownership, ctx), context=contextvars.Context())
            )

            def _mark_finalized() -> None:
                ctx.finalized = True
                ctx.finalizing = False

            with _bind_execution_context(ctx.snapshot, r.host_context_fields):
                await notify(r.hooks, HookPoint.EXECUTION_ACQUIRED, {"execution": ctx.snapshot()}, timeout_s=r.hook_timeout_s)
                if batch.reclaimed_cancelled and descriptor.kind != "workflow_driver":
                    ctx.finalizing = True
                    try:
                        final_batch = await self.inputs.final(
                            batch, status="cancelled", final_text="",
                            error="cancelled", error_code="cancelled",
                            _on_committed=_mark_finalized,
                        )
                    finally:
                        if not ctx.finalized:
                            ctx.finalizing = False
                    await self._notify_results(final_batch, messaged_targets=frozenset(ctx.messaged_targets))
                    if final_batch.execution_state == "queued":
                        self._activate(sid)
                    batch = None
                    return
                try:
                    env = await r.factory.build(descriptor, ctx.snapshot())
                except Exception as exc:
                    code = exc.code if isinstance(exc, RuntimeRequestError) else "resource_unavailable"
                    msg = str(exc)[:500]
                    self.last_error = {"code": code, "message": msg,
                                       "definition_ref": descriptor.definition_ref}
                    self._note_capability_missing(descriptor.definition_ref)
                    attempts = self._note_build_failure(sid, descriptor)
                    max_attempts = r.build_failure_max_attempts
                    if max_attempts is not None and attempts >= max_attempts:
                        self._clear_build_backoff(sid)
                        log.warning(
                            "session %s failed factory.build %d/%d times (%s: %s); terminalizing batch",
                            sid, attempts, max_attempts, code, msg,
                        )
                        ctx.finalizing = True
                        try:
                            term_batch, is_resume_term = await self._prepare_driver_terminal_batch(batch)
                            driver_tx_hook = (
                                self._make_driver_terminal_tx_hook(
                                    term_batch,
                                    status="failed",
                                    error=msg or code,
                                    cancel_by=None,
                                    is_resume=is_resume_term,
                                )
                                if descriptor.kind == "workflow_driver"
                                else None
                            )
                            final_batch = await self.inputs.final(
                                term_batch,
                                status="failed",
                                final_text="",
                                error=msg or code,
                                error_code=code,
                                tx_hook=driver_tx_hook,
                                _on_committed=_mark_finalized,
                            )
                        finally:
                            if not ctx.finalized:
                                ctx.finalizing = False
                        await self._notify_results(final_batch, messaged_targets=frozenset(ctx.messaged_targets))
                        if descriptor.kind == "workflow_driver":
                            await self._emit_driver_settled_from_final(
                                store_id=batch.target.store_id,
                                parent_session_id=batch.parent_session_id,
                                driver_session_id=batch.target.session_id,
                                start_input_message_id=batch.start_input_message_id,
                                descriptor=descriptor,
                                final_batch=final_batch,
                                fallback_status="failed",
                                fallback_error=msg or code,
                                fallback_error_code=code,
                                fallback_cancel_by=None,
                                send_index=int(batch.send_index),
                            )
                        batch = None
                        return
                    ctx.finalizing = True
                    try:
                        await self.inputs.release_claim(batch, _on_committed=_mark_finalized)
                    finally:
                        if not ctx.finalized:
                            ctx.finalizing = False
                    batch = None
                    return
                self._clear_build_backoff(sid)
                ctx.hooks = env.hooks
                ctx.runtime_env = env.runtime_env
                # The worker runs each session in a fresh context; honor the factory's
                # runtime_env (workspace/home/sandbox) so file-backed tools such as
                # workflow logs/export resolve paths inside this session's execution.
                if env.runtime_env is not None:
                    from power_loop.runtime.env import runtime_env_context
                    env_ctx = runtime_env_context(env.runtime_env)
                    env_ctx.__enter__()
                    env_ctx_entered = True
                tools_filtered = ctx.options.tools is not None
                if ctx.options.tools is not None and env.tool_registry is not None:
                    env.tool_registry = env.tool_registry.subset(ctx.options.tools)
                if (
                    descriptor.kind == "agent"
                    and batch.parent_session_id is not None
                    and env.tool_registry is not None
                ):
                    from power_loop.runtime.execution_roles import (
                        agent_depth_from_facts,
                        max_agent_depth_from_config,
                        role_tools,
                    )

                    leaf_role = (
                        "workflow_node" if "workflow_node" in descriptor.config
                        else "subagent"
                    )
                    if leaf_role is not None:
                        eff_depth = agent_depth_from_facts(batch.parent_session_id, descriptor.config)
                        eff_max_depth = max_agent_depth_from_config(descriptor.config)
                        env.tool_registry = env.tool_registry.subset(
                            role_tools(
                                env.tool_registry.names(),
                                leaf_role,
                                registry=env.tool_registry,
                                agent_depth=eff_depth,
                                max_agent_depth=eff_max_depth,
                            )
                        )
                        if eff_depth >= eff_max_depth:
                            from power_loop.runtime.subagent_cli import (
                                LEAF_AGENT_CTL_DEFINITION,
                                wrap_leaf_agent_cli_handler,
                            )
                            from power_loop.runtime.tool_contracts import (
                                FunctionRuntimeTool,
                                ToolRuntimeContract,
                                has_capability,
                            )

                            for t_name in list(env.tool_registry.names()):
                                reg_tool = env.tool_registry.get(t_name)
                                if reg_tool is not None and has_capability(reg_tool, "subagent_cli"):
                                    if t_name != LEAF_AGENT_CTL_DEFINITION.name:
                                        env.tool_registry.unregister(t_name)
                                    wrapped = FunctionRuntimeTool(
                                        wrap_leaf_agent_cli_handler(reg_tool.handler),
                                        ToolRuntimeContract(
                                            "sdk.subagent_cli_leaf",
                                            allowed_roles=("main", "subagent"),
                                            capabilities=("subagent_cli", "subagent_message"),
                                            background_allowed=False,
                                        ),
                                    )
                                    env.tool_registry.register(
                                        LEAF_AGENT_CTL_DEFINITION, wrapped, overwrite=True,
                                    )
                        tools_filtered = True
                ctx.tool_registry = env.tool_registry
                effective_tools = (
                    (frozenset(env.tool_registry.names()) if env.tool_registry is not None else frozenset())
                    if tools_filtered
                    else None
                )
                config = self._config(env, descriptor)
                if descriptor.kind == "workflow_driver":
                    from power_loop.workflow.runner import run_driver
                    final_batch = await run_driver(self, ctx, env)
                    _mark_finalized()
                    await self._notify_results(final_batch, messaged_targets=frozenset(ctx.messaged_targets))
                    driver_requeue = final_batch.execution_state == "queued"
                    if not driver_requeue:
                        self._drivers.discard(sid)
                    batch = None
                    return
                if descriptor.kind == "background":
                    managed = "managed_effect" in descriptor.config
                    final_input_batch, consumed = batch, None
                    if managed:
                        from power_loop.runtime.managed_effects import run_session

                        original = tuple(ref for ref in batch.input_refs
                                         if ref.message_id == batch.start_input_message_id)
                        if not original:
                            # Unrelated sends have their own failure, not a notification
                            # about the one frozen external action.
                            final_input_batch = replace(batch, result_route=None)
                        elif len(batch.input_refs) > 1:
                            consumed = original
                    else:
                        from power_loop.runtime.background_execution import run_session
                    try:
                        result = await run_session(self, ctx, env, config)
                    except StoreError:
                        if not managed:
                            raise
                        # The checkpoint may have committed. Let the existing lease
                        # recovery settle this input without publishing a false final.
                        log.exception("managed effect checkpoint unconfirmed for %s", sid)
                        return
                    await _run_before_final_once()
                    ctx.finalizing = True
                    try:
                        final_batch = await self.inputs.final(
                            final_input_batch, consumed=consumed, status=result.status, final_text=result.final_text,
                            usage=dict(result.usage or {}), structured_output=result.structured_output,
                            error=result.error, error_code=result.error_code, result_seq=None,
                            _on_committed=_mark_finalized,
                        )
                    finally:
                        if not ctx.finalized:
                            ctx.finalizing = False
                    await self._notify_results(final_batch, messaged_targets=frozenset(ctx.messaged_targets))
                    if final_batch.execution_state == "queued":
                        self._activate(sid)
                    batch = None
                    return
                bus = env.event_bus if env.event_bus is not None else AgentEventBus()

                def on_delta(event):
                    if event.session_id != sid:
                        return
                    if ctx.output.full():
                        while not ctx.output.empty():
                            ctx.output.get_nowait()
                        ctx.output.put_nowait({"kind": "gap"})
                    ctx.output.put_nowait({
                        "kind": "delta", **event.payload,
                        "session_id": sid, "send_index": batch.send_index,
                        "owner_epoch": batch.owner_epoch,
                    })

                bus.subscribe(AgentEventType.STREAM_DELTA, on_delta)
                bus.subscribe(AgentEventType.STREAM_THINK_DELTA, on_delta)
                ctx.event_bus = bus
                self.ensure_tool_event_listener(ctx)
                output_task = asyncio.create_task(self._pump_output(ctx), context=contextvars.Context())

                loop = _ExecutionLoop(
                    llm=env.llm, store=store, config=config, tool_registry=env.tool_registry,
                    hooks=env.hooks, event_bus=bus,
                    session_cache_size=0,
                    timer_backend=r.timer_backend,
                )
                loop._runtime_worker = self
                loop._runtime_worker_context = ctx
                ctx.loop = loop

                if env.command is not None:
                    from power_loop.runtime.host_commands import run_session
                    result = await run_session(loop, ctx, env.command, effective_tools=effective_tools)
                    consumed = None
                else:
                    consumed = ctx.consumed = list(batch.input_refs)
                    result = await loop._run_session_send(
                        sid, batch=batch, ownership=ownership, config=config,
                        tool_registry=env.tool_registry, hooks=env.hooks, event_bus=bus,
                        stop_event=ctx.stop, system_prompt=config.system_prompt,
                        max_rounds=ctx.options.max_rounds, response_format=ctx.options.response_format,
                        with_history=ctx.options.history,
                        boundary=self._boundary(batch, ownership, ctx, consumed),
                        effective_tools=effective_tools,
                    )
                status, error, error_code = self._map_result(result, ctx)
                structured = None
                if ctx.options.response_format and status == "completed":
                    from power_loop.runtime.structured import StructuredOutputError, parse_structured
                    schema = ctx.options.response_format.get("json_schema", {}).get("schema")
                    try:
                        structured = parse_structured(result.final_text, schema=schema)
                    except StructuredOutputError as exc:
                        status, error, error_code = "failed", f"structured_output: {exc}", "structured_output"
                await _run_before_final_once()
                ctx.finalizing = True
                try:
                    final_batch = await self.inputs.final(
                        batch, consumed=consumed, status=status, final_text=result.final_text,
                        usage=dict(result.usage or {}), structured_output=structured,
                        error=error, error_code=error_code, result_seq=result.result_seq,
                        assistant_meta=getattr(result, "result_meta", None),
                        next_seq=getattr(result, "next_seq", None),
                        rounds=getattr(result, "rounds", None),
                        projection=getattr(result, "pending_projection", None) if status == "completed" else None,
                        turn_passed=bool(getattr(result, "passed", False)),
                        _on_committed=_mark_finalized,
                    )
                finally:
                    if not ctx.finalized:
                        ctx.finalizing = False
                if env.command is None:
                    normal_final = final_batch
                await _flush_output()
                if final_batch.auto_closed and final_batch.close_descendants_hint:
                    try:
                        await self.inputs.set_lifecycle(
                            batch.target,
                            "closed",
                            actor=actor,
                            inflight="drain",
                            subtree="linked",
                            close_descendants=True,
                            reason="auto_close",
                            preserve_target_rewake_quota=True,
                        )
                    except Exception:
                        log.warning(
                            "post-final auto_close descendant cleanup failed for %s",
                            sid,
                            exc_info=True,
                        )
                await self._notify_results(final_batch, messaged_targets=frozenset(ctx.messaged_targets))
        except SessionLeaseLost:
            # Another owner took over; stop immediately and trigger EXECUTION_LOST hook.
            # Hint any local output waiter to re-check durable result state without DB writes.
            if ownership is not None:
                ownership.lose()
            if ctx is not None:
                ctx.stop.cancel("session ownership lost")
                if not ctx.output.full():
                    ctx.output.put_nowait({"kind": "gap", "session_id": sid})
        except CancellationRequested:
            if ownership is not None and ownership.lost:
                return
            if batch is not None:
                try:
                    await _run_before_final_once()
                except SessionLeaseLost:
                    if ownership is not None:
                        ownership.lose()
                    return
                except Exception as bf_exc:
                    log.exception("on_before_final failed during cancellation for %s", sid)
                    await self._final_failed(
                        batch,
                        "internal_error",
                        f"cancelled; on_before_final failed: {bf_exc}",
                        ctx=ctx,
                        before_notify=_flush_output,
                    )
                    return
                await self._final_cancelled(batch, ctx, before_notify=_flush_output)
        except RuntimeRequestError as exc:
            if ownership is not None and ownership.lost:
                return
            # Domain refusal before any model/tool call (e.g. projection_unavailable) keeps its
            # code and diagnostic detail instead of becoming a generic internal_error.
            log.warning("session send stopped for %s: %s", sid, exc)
            if batch is not None:
                err_msg = str(exc)
                if not before_final_ran and env is not None and env.on_before_final is not None:
                    try:
                        await _run_before_final_once()
                    except SessionLeaseLost:
                        if ownership is not None:
                            ownership.lose()
                        return
                    except Exception as bf_exc:
                        err_msg = f"{err_msg}; on_before_final failed: {bf_exc}"
                await self._final_failed(batch, exc.code, err_msg, ctx=ctx, before_notify=_flush_output)
        except asyncio.CancelledError:
            if ctx is not None and ctx.shutdown_interrupted:
                batch = None
            raise
        except Exception:
            if ownership is not None and ownership.lost:
                return
            if ctx is not None and ctx.shutdown_interrupted:
                log.warning("session send interrupted by shutdown timeout for %s", sid)
                batch = None
            else:
                log.exception("session send failed for %s", sid)
                if batch is not None and not (ctx is not None and ctx.finalized):
                    err_msg = (
                        f"on_before_final failed: {before_final_err}"
                        if before_final_err is not None
                        else "session send raised"
                    )
                    if not before_final_ran and env is not None and env.on_before_final is not None:
                        try:
                            await _run_before_final_once()
                        except SessionLeaseLost:
                            if ownership is not None:
                                ownership.lose()
                            return
                        except Exception as bf_exc:
                            err_msg = f"{err_msg}; on_before_final failed: {bf_exc}"
                    await self._final_failed(batch, "internal_error", err_msg, ctx=ctx, before_notify=_flush_output)
        finally:
            try:
                try:
                    if renewal is not None:
                        renewal.cancel()
                        await asyncio.gather(renewal, return_exceptions=True)
                    if external_ownership is not None:
                        try:
                            await r.coordinator.release(external_ownership)
                        except Exception:
                            log.warning("coordinator.release failed for %s", sid, exc_info=True)
                finally:
                    retiring = ownership if ownership is not None else external_ownership
                    if retiring is not None:
                        retiring.released = True
                    if ownership_token is not None:
                        _CURRENT.reset(ownership_token)
                # Execution permission ends before post-final business maintenance.
                # Detached tasks retain the same retired handle in their own Context.
                if env_ctx is not None and env_ctx_entered:
                    env_ctx_entered = False
                    try:
                        env_ctx.__exit__(None, None, None)
                    except Exception:
                        log.warning("runtime_env_context exit failed for %s", sid, exc_info=True)
                try:
                    await _flush_output()
                except Exception:
                    log.warning("_flush_output failed for %s", sid, exc_info=True)
                if ctx is not None:
                    ctx.closing = True
                    try:
                        if ctx._lost_hook_task is not None:
                            await asyncio.gather(ctx._lost_hook_task, return_exceptions=True)
                        elif ownership is not None and ownership.lost and not ctx._lost_notified:
                            ctx._lost_notified = True
                            await notify(
                                r.hooks,
                                HookPoint.EXECUTION_LOST,
                                {"execution": ctx.snapshot(), "session_id": sid, "owner_epoch": ctx.batch.owner_epoch},
                                timeout_s=r.hook_timeout_s,
                            )
                        await notify(r.hooks, HookPoint.EXECUTION_FINISHED, {"execution": ctx.snapshot()}, timeout_s=r.hook_timeout_s)
                    except Exception:
                        log.warning("execution lifecycle hook failed for %s", sid, exc_info=True)
                    finally:
                        ctx.loop = None
            finally:
                # Guarantee env_ctx exit, output_task cancel, local bus unsubscribe, active slot
                # release, and env.aclose() even if cancellation or hook/flush errors aborted
                # cleanup above (F-PY-P0-12 / B3).
                if env_ctx is not None and env_ctx_entered:
                    env_ctx_entered = False
                    try:
                        env_ctx.__exit__(None, None, None)
                    except Exception:
                        log.warning("runtime_env_context fallback exit failed for %s", sid, exc_info=True)
                if output_task is not None:
                    ot = output_task
                    output_task = None
                    if not ot.done():
                        ot.cancel()
                if bus is not None and on_delta is not None:
                    bus.unsubscribe(on_delta)
                    on_delta = None
                if bus is not None and ctx is not None and ctx.tool_evt_listener is not None:
                    bus.unsubscribe(ctx.tool_evt_listener)
                    ctx.tool_evt_listener = None
                    ctx.tool_evt_listener_mounted = False
                self._pending_cancels.pop(sid, None)
                self._pending_urgents.discard(sid)
                self._active.pop(sid, None)
                self._on_slot_released()
                if env is not None:
                    try:
                        await env.aclose()
                    except Exception:
                        log.warning("env.aclose failed for %s", sid, exc_info=True)
                # A normal final reports its pending snapshot; real new notifications
                # bridge the interval after that snapshot and before active.pop. After
                # pop the ordinary dispatcher waits on the same session lock for aclose.
                try:
                    if driver_requeue:
                        self._activate(sid, is_driver=True)
                    elif normal_final is not None and ctx is not None and ctx.consumed is not None:
                        if normal_final.execution_state == "queued" or ctx.wake_pending:
                            self._activate(sid)
                    elif batch is not None and await self._has_pending(sid):
                        self._activate(sid)
                except Exception:
                    log.warning("post-final reactivation check failed for %s", sid, exc_info=True)
                if sid not in self._pending and sid not in self._active:
                    self._drivers.discard(sid)

    def _capable(self, descriptor):
        """Cheap, synchronous capability decision used before any owner is written.

        The claim passes this as ``can_execute``; it must not build resources, call the
        model/tools or await external work. A descriptor this node cannot execute leaves
        the input pending for a capable node instead of acquiring and then failing it.
        """
        if descriptor.kind not in {"agent", "background", "workflow_driver"}:
            self._note_capability_missing(descriptor.definition_ref)
            return False
        try:
            capable = self._can_build(descriptor)
        except Exception as exc:
            code = exc.code if isinstance(exc, RuntimeRequestError) else "resource_unavailable"
            self.last_error = {"code": code, "message": str(exc)[:500],
                               "definition_ref": descriptor.definition_ref}
            self._note_capability_missing(descriptor.definition_ref)
            return False
        if not capable:
            self.last_error = {"code": "capability_unavailable",
                               "message": "factory rejected descriptor",
                               "definition_ref": descriptor.definition_ref}
            self._note_capability_missing(descriptor.definition_ref)
        return capable

    @staticmethod
    def _needs_recovery(entry):
        """True for a running row whose committed lease expired (no 'recovering' state)."""
        state = entry["execution_state"]
        expired = (entry["owner_lease_until_ms"] is not None
                   and int(entry["owner_lease_until_ms"]) <= int(entry["db_now"]))
        return state == "running" and expired

    async def _recover_stale(self, target):
        """Reclaim a 0-assistant crashed run for safe rerun, or terminate an interrupted run.

        Runs only after the queued claim attempt returned None, so the healthy queued
        path never pays for this read. Returns a ``ClaimedBatch`` directly for 0-assistant
        rerun, ``True`` if recovery left the session queued, or ``False`` otherwise.
        """
        entry = await self.inputs.session_entry(target)
        if entry is None or not self._needs_recovery(entry):
            return False
        descriptor = RuntimeDescriptor(**json.loads(entry["descriptor_json"]))
        if descriptor.kind == "workflow_driver":
            self._drivers.add(target.session_id)
        if not self._capable(descriptor):
            return False
        r = self.runtime
        # 0-assistant crash rerun (e.g. crashed right after fused accept_and_claim):
        # reclaim with incremented owner_epoch and execute the same send_index cleanly.
        if descriptor.kind == "agent":
            reclaimed = await self.inputs.reclaim_running(
                target, node_id=r.node_id, boot_id=r.boot_id,
                ttl_s=r.session_lease_ttl_s, can_execute=self._capable,
            )
            if reclaimed is not None:
                if reclaimed.reclaimed_cancelled:
                    recovered = await self.inputs.final(
                        reclaimed, status="cancelled", final_text="",
                        error="cancelled", error_code="cancelled",
                    )
                    await self._notify_results(recovered)
                    return recovered.execution_state == "queued"
                if (
                    entry["lifecycle"] == "open"
                    and not reclaimed.reclaimed_has_assistant
                    and "workflow_node" not in descriptor.config
                ):
                    return reclaimed
                # Already produced an assistant message or non-open lifecycle: finalize as interrupted
                recovered = await self.inputs.final(
                    reclaimed, status="interrupted", final_text="",
                    error="execution interrupted", error_code="interrupted",
                )
                await self._notify_results(recovered)
                return recovered.execution_state == "queued"
        recovered = await r.coordinator.recover(
            self.inputs, target, node_id=r.node_id, boot_id=r.boot_id,
            ttl_s=r.session_lease_ttl_s)
        if recovered is None:
            return False
        await self._notify_results(recovered)
        if descriptor.kind == "workflow_driver" and recovered.results:
            rec_res = recovered.results[0]
            if rec_res.status in ("completed", "failed", "cancelled", "interrupted"):
                await self._emit_driver_settled_from_final(
                    store_id=target.store_id,
                    parent_session_id=entry["parent_session_id"],
                    driver_session_id=target.session_id,
                    start_input_message_id=entry["start_input_message_id"],
                    descriptor=descriptor,
                    final_batch=recovered,
                    fallback_status=rec_res.status,
                    fallback_error=rec_res.error,
                    fallback_error_code=rec_res.error_code,
                    fallback_cancel_by=rec_res.cancel_by,
                    send_index=int(entry["send_index"] or 1),
                )
        return recovered.execution_state == "queued"

    def _can_build(self, descriptor):
        factory = self.runtime.factory
        can_execute = getattr(factory, "can_execute", None)
        if can_execute is not None:
            return can_execute(descriptor)
        supports = getattr(factory, "supports", None)
        if supports is not None:
            return supports(descriptor)
        builders = getattr(factory, "_builders", None)
        if builders is not None:
            return descriptor.definition_ref in builders
        return True

    def _config(self, env, descriptor):
        config = env.config
        overrides = {}
        option_values = descriptor.config.get("child_options", descriptor.config)
        for field_name in ("model", "temperature", "max_tokens", "max_rounds", "max_tokens_per_run",
                           "system_prompt", "response_format", "reason", "reasoning_effort"):
            value = option_values.get(field_name)
            if value is not None:
                if field_name == "reasoning_effort":
                    from power_loop._vendor.llm_client.thinking_control import normalize_reasoning_effort
                    norm = normalize_reasoning_effort(value)
                    if norm is not None:
                        overrides[field_name] = norm
                else:
                    overrides[field_name] = value
        overrides["delegation_policy"] = (
            config.delegation_policy
            if config.delegation_policy in ("single_level", "bounded_depth")
            else "single_level"
        )
        overrides["session_lease_ttl_s"] = self.runtime.session_lease_ttl_s
        return replace(config, **overrides)

    async def _renew(self, sid, batch, ownership, ctx):
        r = self.runtime
        ttl = r.session_lease_ttl_s
        try:
            while not ctx.closing and not ctx.finalized:
                await asyncio.sleep(ttl / 3)
                if ctx.closing or ctx.finalizing or ctx.finalized:
                    continue
                async with asyncio.timeout(max(0, ownership.expires_at - time.monotonic())):
                    renewed = await r.coordinator.renew(ownership, ttl_s=ttl)
                    if renewed and not getattr(r.coordinator, "installs_session_fence", False):
                        from power_loop.runtime.store_session_ownership import StoreSessionOwnershipCoordinator
                        renewed = await StoreSessionOwnershipCoordinator(r.store).renew(ownership, ttl_s=ttl)
                if not renewed and not ctx.finalizing and not ctx.finalized:
                    ownership.lose()
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("session renewal failed for %s", sid)
            if not ctx.finalizing and not ctx.finalized:
                ownership.lose()

    def _boundary(self, batch, ownership, ctx, consumed):
        target = batch.target
        # Seed with wake_inbox_seq at claim time: round 0 and piggyback-verified tool
        # rounds pay 0 control SQL; a piggyback miss or urgent hint reads/drains all pending.
        last_wake_seq = [batch.wake_inbox_seq]
        round_zero_fresh = [True]

        async def _drain_all():
            claimed = await self.inputs.claim_follow_up(batch)
            if claimed is None:
                return []
            refs, seq, merged, _version = claimed
            holding = self.runtime.store._reads_for(target.session_id)
            if holding is not None and holding.wake_inbox_seq is not None:
                last_wake_seq[0] = holding.wake_inbox_seq
            consumed.extend(refs)
            from .follow_up import render_batch_content
            return [{
                "role": "user", "content": render_batch_content(merged),
                "_persisted_seq": seq,
                "meta": {"input_refs": [plain(ref) for ref in refs]},
            }]

        async def boundary(*, final=False):
            if ctx.stop.is_cancelled():
                return []
            if not final and ctx.slot_suspended:
                await self._reacquire_slot(ctx)
            holding = self.runtime.store._reads_for(target.session_id)
            # Consume any diagnostic boundary row already read by a piggyback miss (0 extra SQL).
            if holding is not None and holding.piggyback_boundary is not None:
                diag = holding.piggyback_boundary
                holding.piggyback_boundary = None
                holding.piggyback_verified = False
                round_zero_fresh[0] = False
                from power_loop.runtime.store.change_signals import COLUMNS, reader
                changes = reader(self.runtime.store, target.session_id)
                if changes is not None:
                    changes.versions = tuple(diag[column] for column in COLUMNS)
                holding.background_version = int(diag["background_version"])
                holding.runtime_version = int(diag["runtime_version"])
                if (
                    diag["lifecycle"] == "closing"
                    or int(diag["cancel_seq"]) > batch.cancel_seq
                ):
                    ctx.cancel_hint = False
                    ctx.stop.cancel(diag.get("cancel_reason") or "cancelled")
                    return []
                if (
                    not final
                    and diag["lifecycle"] == "open"
                    and int(diag["wake_inbox_seq"]) > last_wake_seq[0]
                ):
                    ctx.urgent_hint = False
                    ctx.cancel_hint = False
                    result_msgs = await _drain_all()
                    if not result_msgs:
                        last_wake_seq[0] = int(diag["wake_inbox_seq"])
                        holding.wake_inbox_seq = last_wake_seq[0]
                    return result_msgs
                if not ctx.urgent_hint and not ctx.cancel_hint:
                    return []

            # 0-tool / final boundary: 0 SQL unless an urgent or cancel hint arrived!
            if final:
                if not ctx.urgent_hint and not ctx.cancel_hint:
                    return []
                ctx.urgent_hint = False
                ctx.cancel_hint = False
            elif round_zero_fresh[0] and not ctx.urgent_hint and not ctx.cancel_hint:
                round_zero_fresh[0] = False
                return []
            else:
                round_zero_fresh[0] = False
                if (
                    holding is not None
                    and holding.piggyback_verified
                    and not ctx.urgent_hint
                    and not ctx.cancel_hint
                ):
                    holding.piggyback_verified = False
                    return []
                ctx.urgent_hint = False
                ctx.cancel_hint = False

            row = await self.inputs.boundary(target)
            if row is None or (
                row["execution_state"] != "running"
                or int(row["owner_epoch"]) != batch.owner_epoch
            ):
                from power_loop.contracts.errors import SessionLeaseLost
                raise SessionLeaseLost(target.session_id)
            if (
                row["lifecycle"] == "closing"
                or int(row["cancel_seq"]) > batch.cancel_seq
            ):
                ctx.stop.cancel(row["cancel_reason"] or "cancelled")
                return []
            from power_loop.runtime.store.change_signals import COLUMNS, reader
            changes = reader(self.runtime.store, target.session_id)
            if changes is not None:
                changes.versions = tuple(row[column] for column in COLUMNS)
            if holding is not None:
                holding.background_version = int(row["background_version"])
                holding.runtime_version = int(row["runtime_version"])
            if final:
                # Final boundary only checks cancel/lease; final() transitions remaining pending to queued.
                return []
            if row["lifecycle"] != "open" or int(row["wake_inbox_seq"]) <= last_wake_seq[0]:
                return []
            result_msgs = await _drain_all()
            if not result_msgs:
                last_wake_seq[0] = int(row["wake_inbox_seq"])
                if holding is not None:
                    holding.wake_inbox_seq = last_wake_seq[0]
            return result_msgs

        return boundary

    @staticmethod
    def _map_result(result, ctx):
        status = result.status
        if ctx.stop.is_cancelled():
            return "cancelled", ctx.stop.reason or "cancelled", "cancelled"
        if status == "completed":
            return "completed", None, None
        if status == "cancelled":
            return "cancelled", result.final_text or "cancelled", "cancelled"
        if status == "pending_tools":
            return "interrupted", "pending tool calls left unresolved", "interrupted"
        # degraded / timed_out / hit_round_limit / context_checkpoint / capacity_blocked / failed
        return "failed", result.final_text or status, status

    async def _final_failed(self, batch, code, message, *, ctx=None, before_notify=None):
        from power_loop.contracts.errors import SessionLeaseLost

        def _mark():
            if ctx is not None:
                ctx.finalized = True
                ctx.finalizing = False

        if ctx is not None:
            ctx.finalizing = True
        try:
            term_batch, is_resume_term = await self._prepare_driver_terminal_batch(batch)
            driver_tx_hook = (
                self._make_driver_terminal_tx_hook(
                    term_batch,
                    status="failed",
                    error=message,
                    cancel_by=None,
                    is_resume=is_resume_term,
                )
                if batch.descriptor.kind == "workflow_driver"
                else None
            )
            final_batch = await self.inputs.final(
                term_batch, status="failed", final_text="", error=message, error_code=code,
                tx_hook=driver_tx_hook,
                _on_committed=_mark,
            )
            if before_notify is not None:
                await before_notify()
            await self._notify_results(final_batch)
            if batch.descriptor.kind == "workflow_driver":
                await self._emit_driver_settled_from_final(
                    store_id=batch.target.store_id,
                    parent_session_id=batch.parent_session_id,
                    driver_session_id=batch.target.session_id,
                    start_input_message_id=batch.start_input_message_id,
                    descriptor=batch.descriptor,
                    final_batch=final_batch,
                    fallback_status="failed",
                    fallback_error=message,
                    fallback_error_code=code,
                    fallback_cancel_by=None,
                    send_index=int(batch.send_index),
                )
        except SessionLeaseLost:
            if ctx is not None:
                ctx.finalizing = False
                if ctx.ownership is not None:
                    ctx.ownership.lose()
        except Exception:
            log.exception("failed to terminalize send for %s", batch.target.session_id)
        finally:
            if ctx is not None and not ctx.finalized:
                ctx.finalizing = False

    async def _final_cancelled(self, batch, ctx, *, before_notify=None):
        from power_loop.contracts.errors import SessionLeaseLost

        def _mark():
            if ctx is not None:
                ctx.finalized = True
                ctx.finalizing = False

        if ctx is not None:
            ctx.finalizing = True
        try:
            cancel_err = (ctx.stop.reason if ctx else None) or "cancelled"
            cancel_by_eff = (ctx.cancel_by if ctx else None) or batch.cancel_by or "user"
            term_batch, is_resume_term = await self._prepare_driver_terminal_batch(batch)
            driver_tx_hook = (
                self._make_driver_terminal_tx_hook(
                    term_batch,
                    status="cancelled",
                    error=cancel_err,
                    cancel_by=cancel_by_eff,
                    is_resume=is_resume_term,
                )
                if batch.descriptor.kind == "workflow_driver"
                else None
            )
            final_batch = await self.inputs.final(
                term_batch, status="cancelled", final_text="",
                error=cancel_err, error_code="cancelled",
                tx_hook=driver_tx_hook,
                _on_committed=_mark,
            )
            if before_notify is not None:
                await before_notify()
            await self._notify_results(final_batch)
            if batch.descriptor.kind == "workflow_driver":
                await self._emit_driver_settled_from_final(
                    store_id=batch.target.store_id,
                    parent_session_id=batch.parent_session_id,
                    driver_session_id=batch.target.session_id,
                    start_input_message_id=batch.start_input_message_id,
                    descriptor=batch.descriptor,
                    final_batch=final_batch,
                    fallback_status="cancelled",
                    fallback_error=cancel_err,
                    fallback_error_code="cancelled",
                    fallback_cancel_by=cancel_by_eff,
                    send_index=int(batch.send_index),
                )
        except SessionLeaseLost:
            if ctx is not None:
                ctx.finalizing = False
                if ctx.ownership is not None:
                    ctx.ownership.lose()
        except Exception:
            log.exception("failed to cancel send for %s", batch.target.session_id)
        finally:
            if ctx is not None and not ctx.finalized:
                ctx.finalizing = False

    async def _notify_results(self, final_batch, *, messaged_targets=None):
        for result in final_batch.results:
            await self.runtime.client._notify(
                result.target, result.input_ref.message_id, result.input_ref, ["output"],
                {"kind": "completed", "session_id": result.target.session_id,
                 "send_index": result.send_index},
            )
        if final_batch.result_activation is not None:
            target = final_batch.result_activation
            ref = final_batch.result_ref
            # Skip redundant local activation / wake_transport when the resident Driver on this
            # Store already received the leaf result directly in _driver_waiters (0 extra DB reads).
            if target.session_id not in self.inputs._driver_waiters:
                await self.runtime.client._notify(
                    target, ref.message_id, ref, ["work", "activation"]
                )
                if self.runtime.wake_transport is not None:
                    try:
                        await self.runtime.wake_transport.publish_wake(
                            target.session_id, reason="river",
                        )
                    except Exception:
                        log.warning(
                            "wake_transport publish_wake failed for %s",
                            target.session_id, exc_info=True,
                        )
        # Design 277 §4.3.2: emit subtree events strictly AFTER direct-parent notification.
        if getattr(final_batch, "event_subscriptions", ()):
            try:
                from power_loop.runtime.event_subscriptions import emit_post_final_events

                await emit_post_final_events(
                    self, final_batch, messaged_targets=messaged_targets,
                )
            except Exception:
                log.warning("subtree_event: post-final emission failed", exc_info=True)

    async def _has_pending(self, sid):
        row = await self.runtime.store._db.fetchone(
            f"SELECT 1 AS present FROM {self.inputs.q} "
            "WHERE session_id=? AND status='pending' LIMIT 1", (sid,))
        return row is not None

    async def _pump_output(self, ctx):
        while True:
            payload = await ctx.output.get()
            if payload is None:
                return
            try:
                await self.runtime.transport.publish(TransportPacket(
                    TRANSPORT_PROTOCOL, self.runtime.namespace, ctx.input_ref.message_id,
                    TargetRef(ctx.store_id, ctx.session_id), "output", ctx.input_ref, payload))
            except Exception:
                log.warning("output notification lost for %s", ctx.input_ref.message_id, exc_info=True)

    # ── shutdown ──────────────────────────────────────────────────────────────

    async def shutdown(self, *, timeout_s=30.0, cancel_running=False, release_leases=True):
        async with self._lifecycle_lock:
            return await self._shutdown(
                timeout_s=timeout_s, cancel_running=cancel_running, release_leases=release_leases,
            )

    async def _shutdown(self, *, timeout_s, cancel_running, release_leases=True):
        if self._closed:
            return self.shutdown_result
        self._closing = True
        self.runtime.client._accepting = False
        self._pending.clear()
        self._ready_awaited.clear()
        self._awaited_handoffs.clear()
        self._driver_awaited_handoffs.clear()
        for claimed_batch in tuple(self._claimed_pending.values()):
            self._schedule_closing_lease_release(claimed_batch)
        self._claimed_pending.clear()
        self._pending_claims.clear()
        if self.runtime.timer_driver is not None:
            await self.runtime.timer_driver.stop()
        if self._started:
            self._dispatcher.cancel()
            if cancel_running:
                for ctx in tuple(self._active.values()):
                    if ctx is not None:
                        ctx.stop.cancel("worker shutdown")
            pending = set()
            if self._tasks:
                _, pending = await asyncio.wait(self._tasks, timeout=timeout_s)
            interrupted = tuple(
                InputRef(ctx.store_id, ctx.session_id, ctx.input_ref.message_id)
                for ctx in self._active.values() if ctx is not None
            )
            for ctx in self._active.values():
                if ctx is not None and ctx.task in pending:
                    ctx.shutdown_interrupted = True
            for task in pending:
                task.cancel("worker shutdown timeout")
            if pending:
                cancel_grace = max(0.5, min(float(timeout_s), 5.0))
                done_cancelled, still_stuck = await asyncio.wait(pending, timeout=cancel_grace)
                for t in done_cancelled:
                    with contextlib.suppress(BaseException):
                        t.result()
                if still_stuck:
                    log.warning(
                        "shutdown timed out waiting for %d cancelled task(s) that ignored CancelledError",
                        len(still_stuck),
                    )
            # Cancel and await periodic renewal AFTER in-flight tasks drain (and BEFORE
            # graceful_release) so active leases stay renewed during graceful shutdown without
            # overlapping batch_renew with graceful_release (PY-P1-16 / Polish #3).
            if self._recovery:
                self._recovery.cancel()
                await asyncio.gather(self._recovery, return_exceptions=True)
            if pending and release_leases:
                try:
                    await self.inputs.graceful_release(
                        node_id=self.runtime.node_id, boot_id=self.runtime.boot_id,
                    )
                except Exception:
                    log.warning("graceful_release failed during shutdown", exc_info=True)
            self._deferred_handoffs.clear()
            await self.drain_closing_releases()
            # Flush coalesced subtree_event wakes AFTER tasks drain (including any events
            # scheduled while _closing was True during task drain — B1).
            coalesce_sids = list(dict.fromkeys([*self._event_coalesce_tasks.keys(), *self._closing_coalesce_sids]))
            coalesce_tasks = list(self._event_coalesce_tasks.values())
            self._event_coalesce_tasks.clear()
            self._event_coalesce_due.clear()
            self._closing_coalesce_sids.clear()
            for ct in coalesce_tasks:
                if not ct.done():
                    ct.cancel()
            if coalesce_tasks:
                await asyncio.gather(*coalesce_tasks, return_exceptions=True)
            for csid in coalesce_sids:
                try:
                    await self._flush_one_coalesced_event_wake(
                        TargetRef(self.runtime.store.store_id, csid),
                    )
                except Exception:
                    log.warning("shutdown: failed flushing coalesced sub_evt for %s", csid, exc_info=True)
            for sub in self._subscriptions:
                await sub.aclose()
            for lt in self._listeners:
                if not lt.done():
                    lt.cancel()
            await asyncio.gather(self._dispatcher, *self._listeners, return_exceptions=True)
            self.shutdown_result = ShutdownResult(not pending, interrupted)
        else:
            coalesce_sids = list(dict.fromkeys([*self._event_coalesce_tasks.keys(), *self._closing_coalesce_sids]))
            coalesce_tasks = list(self._event_coalesce_tasks.values())
            self._event_coalesce_tasks.clear()
            self._event_coalesce_due.clear()
            self._closing_coalesce_sids.clear()
            for ct in coalesce_tasks:
                if not ct.done():
                    ct.cancel()
            if coalesce_tasks:
                await asyncio.gather(*coalesce_tasks, return_exceptions=True)
            for csid in coalesce_sids:
                try:
                    await self._flush_one_coalesced_event_wake(
                        TargetRef(self.runtime.store.store_id, csid),
                    )
                except Exception:
                    log.warning("shutdown: failed flushing coalesced sub_evt for %s", csid, exc_info=True)
        if self._guard_monitor is not None and self._guard_monitor is not asyncio.current_task():
            self._guard_monitor.cancel()
            await asyncio.gather(self._guard_monitor, return_exceptions=True)
        if self.runtime.process_guard is not None:
            try:
                await self.runtime.process_guard.release()
            except Exception:
                if not self._guard_lost:
                    raise
                log.warning("process_guard release failed after store_lock_lost", exc_info=True)
        self._closed = True
        return self.shutdown_result
