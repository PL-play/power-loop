"""MessageSink: persistence hook the pipeline calls on every state change.

The pipeline stays storage-agnostic. It calls these methods at well-defined
moments; a sink turns them into rows in the :class:`SessionStore`, or into
no-ops for an in-memory run.

Three concrete sinks ship here:

* :class:`NullSink` — the default, used when no persistence is wanted.
* :class:`SQLiteSink` — wraps a :class:`SessionStore` + ``session_id``.
* (Subagent sink, added in PR-3, also reuses :class:`SQLiteSink`.)
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from power_loop.agent.types import LoopMessage
from power_loop.runtime.store.store import SessionStore
from power_loop.runtime.store.types import (
    CONTENT_ENCODING_JSON,
    CONTENT_ENCODING_META_KEY,
)

logger = logging.getLogger(__name__)


def _usage_columns(usage):
    return {
        "prompt_tokens": _int_or_none(usage.get("prompt_tokens") or usage.get("input")),
        "completion_tokens": _int_or_none(usage.get("completion_tokens") or usage.get("output")),
        "total_tokens": _int_or_none(usage.get("total_tokens")),
        "cached_tokens": _int_or_none(usage.get("cache_read_tokens") or usage.get("cached_tokens")),
    }


@runtime_checkable
class MessageSink(Protocol):
    """Persistence callbacks invoked by :class:`AgentPipeline`.

    Every method MUST be safe to call multiple times.

    Raising contract (prompt-sink-provider-2): an OBSERVABILITY sink (logging / metrics) MUST NOT
    raise on normal paths — it degrades gracefully and logs internally. A PERSISTENCE sink (e.g.
    :class:`SQLiteSink`, the durable source of truth) MAY raise on a genuine store I/O failure, and
    the pipeline treats that as a FATAL send error (it does not swallow it): the send aborts and the
    durable store stays authoritative. Callers that want best-effort persistence must wrap the sink.
    """

    async def on_round_started(self, round_index: int) -> None: ...
    async def on_message_appended(self, message: LoopMessage, *, round_index: int | None) -> None: ...
    async def on_assistant_tool_calls(
        self, *, assistant_seq: int, tool_calls: list[dict[str, Any]], round_index: int
    ) -> None: ...
    async def on_compaction(
        self,
        *,
        fold_start_idx: int,
        fold_end_idx: int,
        summary_text: str,
        before_tokens: int,
        after_tokens: int,
        round_index: int,
        expected_history_len: int | None = None,
    ) -> None: ...
    async def on_round_ended(
        self, round_index: int, *, usage: dict[str, Any] | None = None
    ) -> None: ...


class NullSink:
    """No-op sink. Used when the pipeline runs without persistence."""

    async def on_round_started(self, round_index: int) -> None: ...
    async def on_message_appended(self, message: LoopMessage, *, round_index: int | None) -> None: ...
    async def on_assistant_tool_calls(
        self, *, assistant_seq: int, tool_calls: list[dict[str, Any]], round_index: int
    ) -> None: ...
    async def on_compaction(
        self,
        *,
        fold_start_idx: int,
        fold_end_idx: int,
        summary_text: str,
        before_tokens: int,
        after_tokens: int,
        round_index: int,
        expected_history_len: int | None = None,
    ) -> None: ...
    async def on_round_ended(
        self, round_index: int, *, usage: dict[str, Any] | None = None
    ) -> None: ...


class SQLiteSink:
    """Persist messages + pending-state to a :class:`SessionStore` row.

    Pending state machine
    ---------------------
    ``sessions.pending_tool_seq`` (or dangling ``assistant(tool_calls)`` in
    ``messages`` under session-core fenced appends) tracks unresolved tool calls
    between the assistant emission and the last matching ``tool`` message.
    """

    def __init__(self, store: SessionStore, session_id: str) -> None:
        self.store = store
        self.session_id = session_id
        self._unresolved: set[str] = set()
        self._assistant_seq: int | None = None
        # The send this sink is persisting for — stamped by StatefulAgentLoop._run_loop right
        # where pipeline.send_index is stamped, so per-round usage rows carry the real send
        # (usage_rounds' key is (session_id, send_index, round_index) since store schema v6).
        self.send_index: int | None = None
        self._usage_written: set[int] = set()
        # Count of compactions persisted during this sink's lifetime (one sink per send).
        # StatefulAgentLoop reads it after a run to decide whether its per-session row cache
        # can be extended with a cheap delta read (no fold this run) or must be invalidated
        # (a fold reshuffled the older active set, so the cached window is stale).
        self.compactions_applied = 0
        # Ordered seqs mirroring the pipeline's in-memory history, index-for-index.
        # Initialized by StatefulAgentLoop from the loaded active messages; grown by
        # on_message_appended; spliced by on_compaction. A ``None`` entry is a slot
        # for an in-memory-only message with no DB row — recalled ``memory_*``
        # messages injected by _maybe_recall (which never persist). Keeping these
        # placeholders is what preserves the index↔seq invariant so on_compaction
        # maps fold indices to the RIGHT rows (H1.1 / C1).
        #
        # ``_history_seqs`` holds each slot's *identity* seq (the DB row id, used to
        # mark the exact rows compacted_out). ``_history_ord`` holds each slot's
        # *logical* position, index-for-index. They differ for a ``compact_note``:
        # its identity is a fresh high seq, but it logically sits where its folded
        # range began. Tracking both keeps marking correct under a non-monotonic
        # identity map AND lets the note reload at the right position (C1 fix).
        self._history_seqs: list[int | None] = []
        self._history_ord: list[int | None] = []
        self._input_messages: dict[int, dict] = {}
        # design 215 §8.1/§P2.4: the raw rows this send appends, kept in memory so the
        # end-of-send projection is built from them directly — never a re-read of the
        # current send's messages. Seeded by the loop with the claim's merged user row.
        self.send_rows: list[Any] = []
        # The seq of the last assistant turn written; the worker passes it to final() as
        # the result message so final stamps that row instead of writing a duplicate.
        # ``last_assistant_meta`` is the exact meta that append_message persisted for that
        # row (content encoding, reasoning and per-round usage), so final merges the result
        # fields without re-reading the row it just wrote.
        self.last_assistant_seq: int | None = None
        self.last_assistant_meta: dict[str, Any] | None = None

    def _capture_row(self, seq, role, message, round_index, send_index):
        from power_loop.runtime.store.types import MessageRow, MessageState
        text, structured = _encode_content(message.get("content"))
        meta = _meta_with_content_encoding(message.get("meta"), structured=structured)
        self.send_rows.append(MessageRow(
            session_id=self.session_id, seq=seq, role=role, name=message.get("name"),
            content=text, tool_calls=list(message["tool_calls"]) if message.get("tool_calls") else None,
            tool_call_id=message.get("tool_call_id"), round_index=round_index,
            state=MessageState.ACTIVE, meta=meta or {}, created_at=0, send_index=send_index,
        ))

    def note_persisted(self, seq, message, *, round_index=None, send_index=None):
        """Record a row the claim transaction already persisted (a batch follow-up).

        It enters the in-memory history index and the projection capture WITHOUT a second
        write: the merged user message is durable iff its inputs are delivered (one txn)."""
        self._history_seqs.append(seq)
        self._history_ord.append(seq)
        self._capture_row(seq, str(message.get("role") or "user"), message, round_index, send_index)
        self.remember_input(seq, message.get("role"), message.get("content"), message.get("meta"))

    def remember_input(self, seq, role, content, meta):
        inbox = (meta or {}).get("inbox", {})
        if inbox.get("item_ids") and any(kind != "user" for kind in inbox.get("kinds", [])):
            self._input_messages[seq] = {"seq": seq, "role": role, "content": content,
                "item_ids": inbox["item_ids"]}

    def init_history_seqs(
        self, seqs: Sequence[int | None], ords: Sequence[int | None] | None = None
    ) -> None:
        """Called by :class:`StatefulAgentLoop` with the seqs of the loaded
        active messages, in the same order they sit in pipeline.history.

        ``ords`` is the parallel list of logical positions (a ``compact_note``'s
        ``meta['ord']``, else the row's ``seq``). Omitting it mirrors ``seqs``
        (correct whenever no folded note is present)."""
        self._history_seqs = list(seqs)
        self._history_ord = list(ords) if ords is not None else list(seqs)

    # NOTE: on_messages_inserted was removed when memory recall moved to the
    # ephemeral tail-injection LLM_BEFORE hook (it never enters self.history, so
    # there is no in-memory-only row to align). The _history_seqs/_history_ord
    # maps stay `list[int | None]` and on_compaction keeps its None-guards: those
    # remain load-bearing for projection mode (seeds None prefixes) and for
    # corrupt-history repair (align_tool_calls synthesizes placeholders).

    # ── messages ───────────────────────────────────────────────

    @property
    def persisted_assistant_seq(self) -> int | None:
        """Actual DB seq, never the index of an in-memory/projected history row."""
        return self._assistant_seq

    async def on_round_started(self, round_index: int) -> None:
        defer = getattr(self.store, "defer_round_index", None)
        if defer is not None:
            defer(self.session_id, round_index)  # Written with this round's first append.
        else:
            await self.store.set_round_index(self.session_id, round_index)

    async def on_message_appended(
        self, message: LoopMessage, *, round_index: int | None
    ) -> None:
        from power_loop.runtime.task_runtime import current_session_send

        role = message.get("role")
        usage = message.get("_round_usage")
        usage_options = {"round_usage": _usage_columns(usage)} if usage else {}
        session_send = current_session_send(self.store, self.session_id)
        reads_getter = getattr(self.store, "_reads_for", None)
        holding = reads_getter(self.session_id) if (session_send is not None and reads_getter is not None) else None
        use_fenced = holding is not None and holding.next_seq is not None and holding.ownership is not None
        meta: dict[str, Any] | None
        if role == "tool":
            tool_call_id = str(message.get("tool_call_id") or "")
            text, structured = _encode_content(message.get("content"))
            resolves = bool(tool_call_id) and tool_call_id in self._unresolved
            is_last_tool = resolves and len(self._unresolved) == 1
            meta = dict(message.get("meta") or {})
            meta.pop("_assistant_seq", None)
            if resolves and self._assistant_seq is not None:
                meta["_assistant_seq"] = self._assistant_seq
            # Keep the caller's message untouched and capture the same source we persist,
            # before the last result clears this sink's pending assistant.
            message = {**message, "meta": meta}
            options: dict[str, Any] = dict(usage_options)
            if use_fenced and holding is not None:
                options["fenced_fast"] = True
                if is_last_tool and holding.wake_inbox_seq is not None and holding.cancel_seq is not None:
                    options["boundary_wake_inbox_seq"] = holding.wake_inbox_seq
                    options["boundary_cancel_seq"] = holding.cancel_seq
                    options["boundary_background_version"] = holding.background_version
                    options["boundary_runtime_version"] = holding.runtime_version
            elif is_last_tool:
                options["pending"] = None
            seq = await self.store.append_message(
                self.session_id,
                role="tool",
                content=text,
                tool_call_id=tool_call_id,
                name=message.get("name"),
                round_index=round_index,
                meta=_meta_with_content_encoding(message.get("meta"), structured=structured),
                send_index=message.get("send_index"),
                **options,
            )
            self._history_seqs.append(seq)
            self._history_ord.append(seq)
            self._capture_row(seq, "tool", message, round_index, message.get("send_index"))
            if usage and round_index is not None:
                self._usage_written.add(round_index)
            if resolves:
                self._unresolved.discard(tool_call_id)
                if not self._unresolved:
                    self._assistant_seq = None
            return
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            text, structured = _encode_content(message.get("content"))
            meta = _meta_with_content_encoding(message.get("meta"), structured=structured)
            if message.get("reasoning_content"):
                meta = {**(meta or {}), "reasoning_content": message["reasoning_content"],
                        "reasoning_model": message.get("_reasoning_model", "")}
            if message.get("thinking_blocks"):
                meta = {**(meta or {}), "thinking_blocks": list(message["thinking_blocks"]),
                        "reasoning_model": message.get("_reasoning_model", "")}
            if not tool_calls and "_cumulative_usage" in message and message["_cumulative_usage"] is not None:
                from .runtime_types import plain
                meta = {**(meta or {}), "usage": plain(message["_cumulative_usage"])}
            if not tool_calls and "_executed_rounds" in message and message["_executed_rounds"] is not None:
                meta = {**(meta or {}), "rounds": int(message["_executed_rounds"])}
            from power_loop.runtime.task_runtime import atomic_pending_required
            hook_injected = message.get("hook_injected")
            options = dict(usage_options)
            if use_fenced and hook_injected is None:
                options["fenced_fast"] = True
            elif tool_calls and atomic_pending_required(self.store, self.session_id):
                options["pending_tool_calls"] = True
            seq = await self.store.append_message(
                self.session_id,
                role="assistant",
                content=text,
                tool_calls=list(tool_calls) if tool_calls else None,
                round_index=round_index,
                meta=meta,
                send_index=message.get("send_index"),
                hook_injected=hook_injected,
                **options,
            )
            self._history_seqs.append(seq)
            self._history_ord.append(seq)
            self._capture_row(seq, "assistant", message, round_index, message.get("send_index"))
            self.last_assistant_seq = seq
            # Mirror exactly what append_message wrote: it folds the round usage into meta
            # under _round_usage before persisting, while ``meta`` above is the base.
            stored_meta = dict(meta or {})
            if usage:
                from power_loop.runtime.store.message_usage import META_KEY
                stored_meta[META_KEY] = _usage_columns(usage)
            self.last_assistant_meta = stored_meta
            if usage and round_index is not None:
                self._usage_written.add(round_index)
            if tool_calls:
                self._assistant_seq = seq
            return
        # user / system / anything else
        text, structured = _encode_content(message.get("content"))
        inbox = message.get("inbox")
        meta = _meta_with_content_encoding(message.get("meta"), structured=structured)
        if inbox:
            # Which inbox items this row carries (dedupe/audit; design/124 §6).
            meta = {**(meta or {}), "inbox": {k: inbox[k] for k in ("item_ids", "kinds")
                                              if k in inbox}}
        user_opts = dict(usage_options)
        if use_fenced and inbox is None:
            user_opts["fenced_fast"] = True
        seq = await self.store.append_message(
            self.session_id,
            role=str(role or "user"),
            content=text,
            name=message.get("name"),
            round_index=round_index,
            meta=meta,
            send_index=message.get("send_index"),
            **user_opts,
        )
        self._history_seqs.append(seq)
        self._history_ord.append(seq)
        self._capture_row(seq, str(role or "user"), message, round_index, message.get("send_index"))
        self.remember_input(seq, role, message.get("content"), meta)
        if usage and round_index is not None:
            self._usage_written.add(round_index)

    # ── pending state machine ──────────────────────────────────

    async def on_assistant_tool_calls(
        self, *, assistant_seq: int, tool_calls: list[dict[str, Any]], round_index: int
    ) -> None:
        ids = [str(tc.get("id") or "") for tc in tool_calls if tc.get("id")]
        self._unresolved = set(ids)
        seq = self._assistant_seq if self._assistant_seq is not None else assistant_seq
        self._assistant_seq = seq
        from power_loop.runtime.task_runtime import atomic_pending_required, current_session_send
        if current_session_send(self.store, self.session_id) is not None:
            # Session-Core fenced appends carry +0 control SQL per tool round; crash
            # recovery detects dangling assistant(tool_calls) directly from messages.
            return
        if atomic_pending_required(self.store, self.session_id) and seq == self._assistant_seq:
            return
        pending = {"assistant_seq": seq}
        known = getattr(self.store, "known_pending", None)
        if known is not None and known(self.session_id) == (True, pending):
            return
        await self.store.set_pending(self.session_id, pending)

    async def on_compaction(
        self,
        *,
        fold_start_idx: int,
        fold_end_idx: int,
        summary_text: str,
        before_tokens: int,
        after_tokens: int,
        round_index: int,
        expected_history_len: int | None = None,
    ) -> None:
        """Persist a compaction: mark messages [fold_start_idx, fold_end_idx]
        in the in-memory history as ``compacted_out`` in the store, append the
        ``compact_note`` row, and rewrite ``_history_seqs`` to mirror the
        post-compaction in-memory history (so future appends keep the index
        invariant).

        Alignment safety net (H1.1): the fold indices are positions in
        ``pipeline.history``; we translate them through ``_history_seqs``, so the
        two MUST be the same length. If they are not — a desync from some message
        mutated outside the sink (a SESSION_START/ROUND_START hook replacing the
        list wholesale, C9), or a fold index that lands on a non-persisted
        ``None`` placeholder — we **skip persistence** rather than mark the wrong
        rows ``compacted_out``. The in-memory fold still stands; the un-persisted
        compaction simply re-triggers next round (active rows are untouched, so a
        resume is correct), trading a missed optimization for zero corruption.

        RESIDUAL (compaction-2): this guard is LENGTH-only. A hook that replaces history with a
        list of the SAME length but DIFFERENT identities (a length-preserving swap) passes the
        check, so the fold indices would map through ``_history_seqs`` onto the wrong rows. INVARIANT
        for hosts: a SESSION_START/ROUND_START hook that rewrites history must NOT preserve length
        while changing message identities — change the length (so this guard skips persistence), or
        keep identities stable. (A future fix can pass per-message identity, not just the length.)
        """
        if expected_history_len is not None and len(self._history_seqs) != expected_history_len:
            logger.warning(
                "skip compaction persistence for %s: _history_seqs (%d) misaligned with "
                "history (%d) — refusing to mark possibly-wrong rows compacted_out",
                self.session_id, len(self._history_seqs), expected_history_len,
            )
            return
        if not (0 <= fold_start_idx <= fold_end_idx < len(self._history_seqs)):
            return  # defensive: out-of-range indices → no-op
        from_seq = self._history_seqs[fold_start_idx]
        to_seq = self._history_seqs[fold_end_idx]
        if from_seq is None or to_seq is None:
            logger.warning(
                "skip compaction persistence for %s: fold boundary lands on a "
                "non-persisted (recalled) message — refusing to compact it out",
                self.session_id,
            )
            return
        # Mark the EXACT set of identity seqs being folded (skip None placeholders
        # for in-memory-only recalled messages). An explicit set — not a BETWEEN
        # range over the translated boundary seqs — is what stays correct when a
        # prior compact_note left ``_history_seqs`` non-monotonic (C1): a range
        # could invert (fold nothing in the DB while the in-memory fold proceeds)
        # or sweep active kept-tail rows.
        fold_slice = self._history_seqs[fold_start_idx : fold_end_idx + 1]
        fold_seqs = [s for s in fold_slice if s is not None]
        if not fold_seqs:
            # The folded range was entirely in-memory-only (recalled placeholders),
            # so there are no DB rows to mark and no note is persisted. But the
            # pipeline still replaced the range with ONE note message in its
            # in-memory history; mirror that as a single ``None`` placeholder so the
            # index maps stay length-aligned with ``history`` (otherwise the next
            # fold trips the expected_history_len safety net and stops persisting).
            self._history_seqs = (
                self._history_seqs[:fold_start_idx]
                + [None]
                + self._history_seqs[fold_end_idx + 1 :]
            )
            self._history_ord = (
                self._history_ord[:fold_start_idx]
                + [None]
                + self._history_ord[fold_end_idx + 1 :]
            )
            return
        # The note logically sits where the folded range began. Use the first
        # persisted slot's *logical* position (its ord), not its identity seq, so
        # a folded-in prior note contributes its logical position rather than its
        # high row id — and the new note reloads at the right place.
        ord_slice = [o for o in self._history_ord[fold_start_idx : fold_end_idx + 1]
                     if o is not None]
        order_key = ord_slice[0] if ord_slice else min(fold_seqs)
        _, note_seq = await self.store.record_compaction(
            self.session_id,
            from_seq=min(fold_seqs),
            to_seq=max(fold_seqs),
            note_content=summary_text,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            round_index=round_index,
            fold_seqs=fold_seqs,
            order_key=order_key,
        )
        # In the in-memory history the cut range is replaced by ONE note message;
        # mirror that in both parallel maps (identity = the new note row's seq;
        # logical position = where the folded range began).
        self._history_seqs = (
            self._history_seqs[:fold_start_idx]
            + [note_seq]
            + self._history_seqs[fold_end_idx + 1 :]
        )
        self._history_ord = (
            self._history_ord[:fold_start_idx]
            + [order_key]
            + self._history_ord[fold_end_idx + 1 :]
        )
        # A fold actually hit the DB (rows → compacted_out + a new note row), reshuffling the
        # durable active set. The loop's per-session row cache can no longer be extended with a
        # delta read and must be invalidated. (The in-memory-only-placeholder path above returns
        # before here precisely because it changes no durable rows.)
        self.compactions_applied += 1

    async def on_round_ended(
        self, round_index: int, *, usage: dict[str, Any] | None = None
    ) -> None:
        from power_loop.runtime.task_runtime import current_session_send
        if current_session_send(self.store, self.session_id) is not None:
            # Session-native usage rides in the assistant message meta (one write); there
            # is no separate usage_rounds table in schema 17.
            return
        if usage and round_index not in self._usage_written:
            await self.store.record_usage(
                self.session_id,
                round_index=round_index,
                send_index=self.send_index,
                **_usage_columns(usage),
            )
            self._usage_written.add(round_index)


# Meta marker recording that a row's text column holds JSON-encoded *structured* content
# (a multimodal list / dict), so the reload path can losslessly reconstruct it instead of
# handing the model a literal JSON string. (H6 — BUG_REVIEW_3.4.) The marker lives in meta
# (jsonb, already round-trips) because the content column alone can't distinguish a
# stringified list from a user string that merely looks like JSON.
# CONTENT_ENCODING_META_KEY / CONTENT_ENCODING_JSON are imported above from
# runtime.store.types (the authoritative definition — the runtime layer must read the same
# marker this sink writes) and re-exported here for the existing importers.


def _encode_content(content: Any) -> tuple[str | None, bool]:
    """Return ``(text, structured)``. ``str``/``None`` pass through unflagged; a non-string
    (multimodal list/dict) is JSON-encoded and flagged so reload reconstructs the original."""
    if content is None or isinstance(content, str):
        return content, False
    import json

    return json.dumps(content, ensure_ascii=False), True


def _meta_with_content_encoding(
    meta: dict[str, Any] | None, *, structured: bool
) -> dict[str, Any] | None:
    """Stamp the structured-content marker into ``meta`` (copy-on-write) when needed."""
    if not structured:
        return meta
    out = dict(meta or {})
    out[CONTENT_ENCODING_META_KEY] = CONTENT_ENCODING_JSON
    return out


def _as_text(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    # multimodal lists / dicts — preserve as JSON-ish string
    import json

    return json.dumps(content, ensure_ascii=False)


def _int_or_none(v: Any) -> int | None:
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
