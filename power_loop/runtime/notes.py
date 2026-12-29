"""Agent-authored persistent notes ("self-managed memory").

Complements :mod:`power_loop.runtime.memory`:

* ``MemoryProvider`` is the *passive* seam — recall/remember at session
  boundaries, the provider decides what to keep (summaries, facts, RAG).
* Notes are *agent-driven* memory — the model itself decides mid-conversation
  what is worth keeping, via the unified ``note`` default tool, persisted in
  the session store's ``notes`` table.

The two meet in :class:`NoteMemory` (formerly ``SQLiteNoteMemory``; alias kept):
a ``MemoryProvider`` whose ``recall()`` renders the session's notes into one
system message injected at every send (so the model always sees its own notes),
and whose ``remember()`` is a no-op (writes already happened through the tools,
in real time).

Capacity model
--------------
``NotesPolicy`` bounds everything. The default eviction mode is **reject**:
when the table is full, ``note(action=add)`` fails with an instructive error
telling the model to delete or merge first. Silent loss is the worst failure mode for
an agent's memory — being forced to curate beats quietly forgetting.
``eviction="fifo"`` switches to queue semantics: the oldest unpinned note is
dropped to make room (pinned notes are never auto-evicted).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

from power_loop.runtime.memory import LoopMessage
from power_loop.runtime.store.store import SessionStore
from power_loop.runtime.store.types import NoteRow

NOTE_MAX_TTL_MINUTES = 30 * 24 * 60  # 30 days


def _now_ms() -> int:
    return int(time.time() * 1000)


def _compute_expires_at(ttl_minutes: int | None, *, allow_zero_clear: bool = False) -> Any:
    if ttl_minutes is None:
        return SessionStore._NOTE_UNSET if allow_zero_clear else None
    if isinstance(ttl_minutes, bool) or not isinstance(ttl_minutes, int):
        raise ValueError("ttl_minutes must be an integer")
    if ttl_minutes == 0:
        if allow_zero_clear:
            return None
        raise ValueError("ttl_minutes must be >= 1 on add (use 0 on update to clear expiry)")
    if ttl_minutes < 0 or ttl_minutes > NOTE_MAX_TTL_MINUTES:
        raise ValueError(f"ttl_minutes must be between 1 and {NOTE_MAX_TTL_MINUTES}")
    return _now_ms() + ttl_minutes * 60_000


class NotesFullError(ValueError):
    """A note add was refused because the session is at max_notes (reject mode)."""


@dataclass(frozen=True)
class NotesPolicy:
    """Bounds for agent-authored notes.

    max_notes        : per-session note count cap.
    max_note_chars   : per-note content length cap (longer content is rejected,
                       never truncated silently).
    inject_max_chars : budget for the rendered recall message; oldest unpinned
                       notes are elided first, and the rendering says how many
                       were hidden so the model knows its memory view is partial.
    eviction         : "reject" (default) — note(action=add) errors when full;
                       "fifo" — drop the oldest unpinned note to make room.
    """

    max_notes: int = 50
    max_note_chars: int = 1000
    inject_max_chars: int = 8000
    eviction: Literal["reject", "fifo"] = "reject"


DEFAULT_NOTES_POLICY = NotesPolicy()


async def add_note_checked(
    store: SessionStore,
    session_id: str,
    content: str,
    *,
    pinned: bool = False,
    key: str | None = None,
    ttl_minutes: int | None = None,
    policy: NotesPolicy = DEFAULT_NOTES_POLICY,
) -> NoteRow:
    """Policy-enforcing insert/upsert used by the unified ``note`` tool handler."""
    content = content.strip()
    if not content:
        raise ValueError("note content is empty")
    if len(content) > policy.max_note_chars:
        raise ValueError(
            f"note too long ({len(content)} chars > {policy.max_note_chars}); "
            "keep notes short — store details in a file instead"
        )
    norm_key = SessionStore._normalize_note_key(key) or None
    expires_at = _compute_expires_at(ttl_minutes, allow_zero_clear=False)
    existing_notes = await store.list_notes(session_id)
    if norm_key is not None and any(n.key == norm_key for n in existing_notes):
        # Updating an existing keyed note consumes 0 additional slots.
        return await store.add_note(
            session_id, content, pinned=pinned, key=norm_key, expires_at=expires_at
        )
    if len(existing_notes) >= policy.max_notes:
        if policy.eviction == "fifo":
            for note in existing_notes:
                if not note.pinned:
                    await store.delete_note(session_id, note.note_id)
                    break
            else:
                raise NotesFullError(
                    f"notes are full ({policy.max_notes}) and all are pinned; "
                    "unpin or delete with note(action=delete) before adding"
                )
        else:
            raise NotesFullError(
                f"notes are full ({policy.max_notes}); delete stale notes with "
                "note(action=delete) or merge related ones with note(action=update) first"
            )
    return await store.add_note(
        session_id, content, pinned=pinned, key=norm_key, expires_at=expires_at
    )


async def update_note_checked(
    store: SessionStore,
    session_id: str,
    note_id: int,
    *,
    content: str | None = None,
    pinned: bool | None = None,
    key: str | None = None,
    ttl_minutes: int | None = None,
    policy: NotesPolicy = DEFAULT_NOTES_POLICY,
) -> None:
    if content is not None:
        content = content.strip()
        if not content:
            raise ValueError("note content is empty; use note(action=delete) to remove a note")
        if len(content) > policy.max_note_chars:
            raise ValueError(
                f"note too long ({len(content)} chars > {policy.max_note_chars})"
            )
    if content is None and pinned is None and key is None and ttl_minutes is None:
        raise ValueError("nothing to update — pass content, pinned, key, and/or ttl_minutes")
    expires_at = _compute_expires_at(ttl_minutes, allow_zero_clear=True)
    if not await store.update_note(
        session_id,
        note_id,
        content=content,
        pinned=pinned,
        key=key,
        expires_at=expires_at,
    ):
        raise ValueError(f"note #{note_id} does not exist")


def render_notes(notes: list[NoteRow], *, policy: NotesPolicy = DEFAULT_NOTES_POLICY) -> str:
    """Render notes as the text block injected at recall time.

    Pinned notes always survive the character budget; unpinned notes are
    elided oldest-first when over budget, with an explicit elision marker.
    """
    if not notes:
        return ""
    pinned = [n for n in notes if n.pinned]
    unpinned = [n for n in notes if not n.pinned]
    now = _now_ms()

    def line(n: NoteRow) -> str:
        tags: list[str] = []
        if n.pinned:
            tags.append("[pinned]")
        if n.key:
            tags.append(f"[key={n.key}]")
        if n.expires_at is not None:
            rem_m = max(1, (n.expires_at - now + 59_999) // 60_000)
            tags.append(f"[ttl={rem_m}m]")
        prefix_tags = (" " + " ".join(tags)) if tags else ""
        return f"#{n.note_id}{prefix_tags} {n.content}"

    budget = policy.inject_max_chars
    kept_unpinned: list[NoteRow] = []
    used = sum(len(line(n)) + 1 for n in pinned)
    # Keep the newest unpinned notes within budget (drop oldest first).
    for n in reversed(unpinned):
        cost = len(line(n)) + 1
        if used + cost > budget:
            break
        kept_unpinned.append(n)
        used += cost
    kept_unpinned.reverse()
    hidden = len(unpinned) - len(kept_unpinned)

    shown = sorted(pinned + kept_unpinned, key=lambda n: n.note_id)
    lines = [
        "YOUR NOTES (persistent memory you maintain with the note tool; "
        "survives context compaction):"
    ]
    lines.extend(line(n) for n in shown)
    if hidden > 0:
        lines.append(f"(… {hidden} older note(s) hidden by budget — consolidate or delete)")
    return "\n".join(lines)


class NoteMemory:
    """``MemoryProvider`` that injects the session's own notes every send.

    Backend-agnostic: it reads notes from whatever :class:`SessionStore` the
    loop uses (SQLite / Postgres / MySQL — the store uses session_runtime_state),
    so the name carries no storage implication.

    ``remember()`` is a no-op: note documents are mutated in real time by the
    note tools, so there is nothing to persist at session end.

    Pass the **same** :class:`SessionStore` the loop uses (or rely on the loop
    sharing its store): ``StatefulAgentLoop(store=store,
    config=AgentLoopConfig(memory=NoteMemory(store)))``.
    """

    def __init__(
        self, store: SessionStore, *, policy: NotesPolicy = DEFAULT_NOTES_POLICY
    ) -> None:
        self._store = store
        self._policy = policy

    async def recall(
        self,
        *,
        messages: list[LoopMessage],
        session_id: str | None,
        budget_tokens: int = 1500,
    ) -> list[LoopMessage]:
        if session_id is None:
            return []
        notes = await self._store.list_notes(session_id)
        text = render_notes(notes, policy=self._policy)
        if not text:
            return []
        return [{"role": "system", "name": "memory_notes", "content": text}]

    async def remember(
        self,
        *,
        snapshot: Any,
        session_id: str | None = None,
    ) -> None:
        return None
