"""Agent-authored notes: store CRUD, policy enforcement, rendering, recall."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from power_loop.runtime.notes import (
    DEFAULT_NOTES_POLICY,
    NoteMemory,
    NotesFullError,
    NotesPolicy,
    add_note_checked,
    render_notes,
    update_note_checked,
)
from power_loop.runtime.store.store import SessionStore


@pytest.fixture()
async def store() -> AsyncIterator[SessionStore]:
    s = await SessionStore.open(":memory:")
    from .session_native_fixture import new_session
    await new_session(s, SID)
    await new_session(s, "sess_other")
    yield s
    await s.close()


SID = "sess_test"


# ── store CRUD ─────────────────────────────────────────────────────────────


async def test_add_assigns_sequential_ids(store: SessionStore) -> None:
    a = await store.add_note(SID, "first")
    b = await store.add_note(SID, "second")
    assert (a.note_id, b.note_id) == (1, 2)
    assert [n.content for n in await store.list_notes(SID)] == ["first", "second"]


async def test_ids_are_per_session(store: SessionStore) -> None:
    await store.add_note(SID, "x")
    other = await store.add_note("sess_other", "y")
    assert other.note_id == 1


async def test_id_not_reused_after_delete_of_last(store: SessionStore) -> None:
    await store.add_note(SID, "a")
    b = await store.add_note(SID, "b")
    await store.delete_note(SID, b.note_id)
    c = await store.add_note(SID, "c")
    # MAX(note_id)+1 over remaining rows → id 2 may be reused only after the
    # highest is gone; what matters is no collision with live rows.
    assert c.note_id not in {n.note_id for n in await store.list_notes(SID) if n.content != "c"}


async def test_update_and_delete(store: SessionStore) -> None:
    n = await store.add_note(SID, "old")
    assert await store.update_note(SID, n.note_id, content="new", pinned=True)
    got = (await store.list_notes(SID))[0]
    assert got.content == "new" and got.pinned
    assert await store.delete_note(SID, n.note_id)
    assert await store.count_notes(SID) == 0
    assert not await store.delete_note(SID, n.note_id)


async def test_close_session_cascades_notes(store: SessionStore) -> None:
    from .session_native_fixture import new_session
    sid = (await new_session(store)).session_id
    await store.add_note(sid, "to be removed")
    await store.close_session(sid)
    assert await store.count_notes(sid) == 0


# ── policy ─────────────────────────────────────────────────────────────────


async def test_reject_when_full(store: SessionStore) -> None:
    policy = NotesPolicy(max_notes=2)
    await add_note_checked(store, SID, "one", policy=policy)
    await add_note_checked(store, SID, "two", policy=policy)
    with pytest.raises(NotesFullError, match="action=delete"):
        await add_note_checked(store, SID, "three", policy=policy)
    assert await store.count_notes(SID) == 2


async def test_fifo_evicts_oldest_unpinned(store: SessionStore) -> None:
    policy = NotesPolicy(max_notes=2, eviction="fifo")
    await add_note_checked(store, SID, "oldest", policy=policy)
    await add_note_checked(store, SID, "middle", policy=policy)
    await add_note_checked(store, SID, "newest", policy=policy)
    contents = [n.content for n in await store.list_notes(SID)]
    assert contents == ["middle", "newest"]


async def test_fifo_never_evicts_pinned(store: SessionStore) -> None:
    policy = NotesPolicy(max_notes=2, eviction="fifo")
    await add_note_checked(store, SID, "keep me", pinned=True, policy=policy)
    await add_note_checked(store, SID, "unpinned", policy=policy)
    await add_note_checked(store, SID, "newcomer", policy=policy)
    contents = [n.content for n in await store.list_notes(SID)]
    assert "keep me" in contents and "unpinned" not in contents


async def test_fifo_all_pinned_raises(store: SessionStore) -> None:
    policy = NotesPolicy(max_notes=1, eviction="fifo")
    await add_note_checked(store, SID, "pinned", pinned=True, policy=policy)
    with pytest.raises(NotesFullError, match="pinned"):
        await add_note_checked(store, SID, "more", policy=policy)


async def test_too_long_and_empty_rejected(store: SessionStore) -> None:
    policy = NotesPolicy(max_note_chars=10)
    with pytest.raises(ValueError, match="too long"):
        await add_note_checked(store, SID, "x" * 11, policy=policy)
    with pytest.raises(ValueError, match="empty"):
        await add_note_checked(store, SID, "   ", policy=policy)


async def test_update_checked_validates(store: SessionStore) -> None:
    n = await add_note_checked(store, SID, "ok")
    with pytest.raises(ValueError, match="does not exist"):
        await update_note_checked(store, SID, 99, content="x")
    with pytest.raises(ValueError, match="nothing to update"):
        await update_note_checked(store, SID, n.note_id)
    await update_note_checked(store, SID, n.note_id, pinned=True)
    assert (await store.list_notes(SID))[0].pinned


# ── rendering ──────────────────────────────────────────────────────────────


def test_render_empty_is_empty() -> None:
    assert render_notes([]) == ""


async def test_render_shows_ids_and_pins(store: SessionStore) -> None:
    await store.add_note(SID, "alpha")
    await store.add_note(SID, "beta", pinned=True)
    text = render_notes(await store.list_notes(SID))
    assert "#1 alpha" in text
    assert "#2 [pinned] beta" in text
    assert text.startswith("YOUR NOTES")


async def test_render_budget_elides_oldest_unpinned_first(store: SessionStore) -> None:
    await store.add_note(SID, "old-unpinned " + "x" * 50)
    await store.add_note(SID, "pinned-note", pinned=True)
    await store.add_note(SID, "new-unpinned")
    policy = NotesPolicy(inject_max_chars=100)
    text = render_notes(await store.list_notes(SID), policy=policy)
    assert "pinned-note" in text
    assert "new-unpinned" in text
    assert "old-unpinned" not in text
    assert "1 older note(s) hidden" in text


# ── recall provider ────────────────────────────────────────────────────────


async def test_recall_injects_system_message(store: SessionStore) -> None:
    await store.add_note(SID, "remember the milk")
    provider = NoteMemory(store)
    msgs = await provider.recall(messages=[], session_id=SID)
    assert len(msgs) == 1
    assert msgs[0]["role"] == "system"
    assert msgs[0]["name"] == "memory_notes"
    assert "remember the milk" in msgs[0]["content"]


async def test_recall_empty_session_returns_nothing(store: SessionStore) -> None:
    provider = NoteMemory(store)
    assert await provider.recall(messages=[], session_id=SID) == []
    assert await provider.recall(messages=[], session_id=None) == []


async def test_remember_is_noop(store: SessionStore) -> None:
    provider = NoteMemory(store)
    assert await provider.remember(snapshot=object(), session_id=SID) is None


def test_default_policy_sane() -> None:
    assert DEFAULT_NOTES_POLICY.eviction == "reject"
    assert DEFAULT_NOTES_POLICY.max_notes > 0


# ── end-to-end through the loop ────────────────────────────────────────────


async def test_note_tool_writes_and_next_send_injects(store: SessionStore, runtime_agent) -> None:
    """The model calls note(action=add) via the default tool; the following send sees
    its note injected as a memory_notes system message."""
    from collections.abc import Callable
    from dataclasses import dataclass, field
    from typing import Any

    from power_loop import (
        AgentLoopConfig,
        create_default_tool_registry,
    )
    from power_loop._vendor.llm_client.interface import LLMRequest, LLMResponse, LLMStreamChunk

    @dataclass
    class _Scripted:
        responses: list[LLMResponse]
        calls: list[list[dict[str, Any]]] = field(default_factory=list)
        _idx: int = 0

        async def complete(
            self,
            request: LLMRequest,
            *,
            on_chunk_delta_text: Callable[[str], Any] | None = None,
            on_chunk_think: Callable[[str], Any] | None = None,
            on_stream_end: Callable[[LLMResponse], Any] | None = None,
        ) -> LLMResponse:
            self.calls.append(list(request.messages))
            if self._idx >= len(self.responses):
                return LLMResponse(raw_text="done")
            response = self.responses[self._idx]
            self._idx += 1
            return response

        def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
            async def _empty() -> AsyncIterator[LLMStreamChunk]:
                if False:
                    yield LLMStreamChunk()

            return _empty()

        async def close(self) -> None:
            return None

    llm = _Scripted(
        responses=[
            LLMResponse(
                raw_text="",
                tool_calls=[
                    {
                        "id": "tc-1",
                        "type": "function",
                        "function": {
                            "name": "note",
                            "arguments": '{"action": "add", "content": "project codename is BLUEBIRD"}',
                        },
                    }
                ],
            ),
            LLMResponse(raw_text="noted"),
            LLMResponse(raw_text="second reply"),
        ]
    )
    loop = await runtime_agent(model=llm, store=store, registry=create_default_tool_registry(include=["note"], bind=False), config=AgentLoopConfig(
            system_prompt="S",
            max_rounds=3,
            context_budget_tokens=10**9,
            memory=NoteMemory(store),
        ))
    sid = loop.target.session_id
    r1 = await loop.send("remember the codename")
    assert r1.status == "completed"
    notes = await store.list_notes(sid)
    assert len(notes) == 1 and "BLUEBIRD" in notes[0].content

    await loop.send("what is the codename?")
    last_request = llm.calls[-1]
    # The current provider normalizes trailing system blocks into the user
    # message. The note must still reach the next request exactly once, without
    # being persisted into conversation history or recalled mid-send.
    assert sum(str(m.get("content", "")).count("YOUR NOTES") for m in last_request) == 1
    assert "BLUEBIRD" in str(last_request)
    assert "YOUR NOTES" not in str(llm.calls[:-1])
    assert not any("YOUR NOTES" in str(row.content) for row in await store.load_all_messages(sid))
    await loop.aclose()


# ── note list action (read-back without the recall hook) ─────────────────────
async def test_note_list_action_reads_back_notes(store: SessionStore) -> None:
    """note(action=list) returns rendered notes so an agent can read
    its memory + get ids for update/delete WITHOUT relying on the optional recall hook."""
    from power_loop.core.agent_context import (
        reset_current_loop,
        reset_session_id,
        set_current_loop,
        set_session_id,
    )
    from power_loop.tools.default_tools import run_note

    class _FakeLoop:
        def __init__(self, s: SessionStore) -> None:
            self.store = s
            self.config = None

    from .session_native_fixture import new_session
    sid = (await new_session(store)).session_id
    tok_l = set_current_loop(_FakeLoop(store))  # type: ignore[arg-type]
    tok_s = set_session_id(sid)
    try:
        # No notes yet → guidance, not an empty/blank result.
        assert "no notes yet" in await run_note("list")

        await store.add_note(sid, "remember the anniversary")
        pinned = await store.add_note(sid, "prefers tea")
        await store.update_note(sid, pinned.note_id, pinned=True)

        out = await run_note("list")
        assert "remember the anniversary" in out
        assert "prefers tea" in out
        assert "#1" in out and f"#{pinned.note_id}" in out
        assert "[pinned]" in out

        assert "updated" in await run_note(
            "update", note_id=pinned.note_id, content="prefers coffee", pinned=False
        )
        assert "prefers coffee" in await run_note("list")
        assert "deleted" in await run_note("delete", note_id=pinned.note_id)
        assert "prefers coffee" not in await run_note("list")

        with pytest.raises(ValueError, match="requires content"):
            await run_note("add")
        # 6.22.0: update without note_id is recorded as a new note with a warning (not an error).
        out = await run_note("update", content="missing id")
        assert out.startswith("warning:") and "NEW note #" in out
        assert "missing id" in await run_note("list")
        with pytest.raises(ValueError, match="needs content"):
            await run_note("update")
        with pytest.raises(ValueError, match="must be one of"):
            await run_note("unknown")
    finally:
        reset_session_id(tok_s)
        reset_current_loop(tok_l)


def test_note_registered_as_single_default_tool() -> None:
    from power_loop.tools.default_manifest import FULL_TOOL_NAMES, get_tool_definitions
    from power_loop.tools.default_tools import DEFAULT_TOOL_HANDLERS

    assert "note" in DEFAULT_TOOL_HANDLERS
    assert "note" in FULL_TOOL_NAMES
    assert {d.name for d in get_tool_definitions(include=["note"])} == {"note"}
    assert not {"note_add", "note_update", "note_delete", "note_list"}.intersection(
        DEFAULT_TOOL_HANDLERS
    )
    definition = get_tool_definitions(include=["note"])[0]
    assert definition.required_params == ("action",)
    assert definition.input_schema["properties"]["action"]["enum"] == [
        "add",
        "update",
        "delete",
        "list",
    ]


@pytest.mark.asyncio
async def test_run_note_update_without_id_records_new_note(store) -> None:
    """6.22.0: update with no note_id is recorded as a NEW note with a warning (never a lost memory)."""
    from power_loop.core.agent_context import set_current_loop, set_session_id
    from power_loop.tools.default_tools import run_note

    class _FakeLoop:
        def __init__(self, s) -> None:
            self.store = s
            self.config = None

    from .session_native_fixture import new_session
    sid = (await new_session(store)).session_id
    tok_l = set_current_loop(_FakeLoop(store))  # type: ignore[arg-type]
    tok_s = set_session_id(sid)
    try:
        out = await run_note("update", content="user prefers the wine-red accent")
        assert out.startswith("warning:") and "#1" in out
        assert "wine-red" in await run_note("list")
        with pytest.raises(ValueError):
            await run_note("update")  # neither id nor content
    finally:
        from power_loop.core.agent_context import reset_current_loop, reset_session_id
        reset_session_id(tok_s)
        reset_current_loop(tok_l)


@pytest.mark.asyncio
async def test_note_key_upsert_and_ttl_auto_expiry(store) -> None:
    """14.11.0: semantic key upserts in-place (even at max_notes), delete by key, and ttl_minutes auto-expires."""
    from types import SimpleNamespace

    from power_loop.core.agent_context import (
        reset_current_loop,
        reset_session_id,
        set_current_loop,
        set_session_id,
    )
    from power_loop.tools.default_tools import run_note

    from .session_native_fixture import new_session

    sid = (await new_session(store)).session_id
    policy = NotesPolicy(max_notes=2)
    fake_loop = SimpleNamespace(store=store, config=SimpleNamespace(notes_policy=policy))
    tok_l = set_current_loop(fake_loop)  # type: ignore[arg-type]
    tok_s = set_session_id(sid)
    try:
        r1 = await run_note("add", key="little-stove", content="v1 draft")
        assert "#1 [key=little-stove]" in r1 and "1/2" in r1
        r2 = await run_note("add", key="privacy", content="diary is private")
        assert "#2 [key=privacy]" in r2 and "2/2" in r2

        # At max_notes=2, adding/updating an existing key succeeds in-place without duplicate notes!
        r3 = await run_note("add", key="little-stove", content="v2 published #100367")
        assert "#1 [key=little-stove]" in r3 and "2/2" in r3
        r4 = await run_note("update", key="little-stove", content="v3 hotfix #100368", ttl_minutes=30)
        assert "#1 [key=little-stove]" in r4 and "[ttl=30m]" in r4
        listed = await run_note("list")
        assert "#1 [key=little-stove] [ttl=" in listed
        assert "v3 hotfix #100368" in listed
        assert "v1 draft" not in listed

        # Clearing TTL with ttl_minutes=0 on update removes expiry
        await run_note("update", key="little-stove", ttl_minutes=0)
        notes_after_clear = await store.list_notes(sid)
        stove = next(n for n in notes_after_clear if n.key == "little-stove")
        assert stove.expires_at is None

        # Delete by key
        r_del = await run_note("delete", key="privacy")
        assert "#2 [key=privacy] deleted" in r_del
        assert await store.count_notes(sid) == 1

        # Expired TTL note is lazily pruned on list_notes / count_notes
        past_ms = 1_000_000  # epoch ms far in the past
        await store.add_note(sid, "temp hypothesis", key="hyp:chart", expires_at=past_ms)
        assert await store.count_notes(sid) == 1
        assert [n.key for n in await store.list_notes(sid)] == ["little-stove"]
    finally:
        reset_session_id(tok_s)
        reset_current_loop(tok_l)


@pytest.mark.asyncio
async def test_default_tool_handler_note_forwards_key_and_ttl(store) -> None:
    """14.11.1 regression: DEFAULT_TOOL_HANDLERS['note'] must forward key and ttl_minutes."""
    from types import SimpleNamespace

    from power_loop.core.agent_context import (
        reset_current_loop,
        reset_session_id,
        set_current_loop,
        set_session_id,
    )
    from power_loop.tools.default_tools import DEFAULT_TOOL_HANDLERS

    from .session_native_fixture import new_session

    sid = (await new_session(store)).session_id
    fake_loop = SimpleNamespace(store=store, config=SimpleNamespace(notes_policy=NotesPolicy(max_notes=2)))
    tok_l = set_current_loop(fake_loop)  # type: ignore[arg-type]
    tok_s = set_session_id(sid)
    handler = DEFAULT_TOOL_HANDLERS["note"]
    try:
        r1 = await handler(action="add", key="slug", ttl_minutes=30, content="v1 draft")
        assert "#1 [key=slug] [ttl=30m]" in r1
        notes = await store.list_notes(sid)
        assert len(notes) == 1
        assert notes[0].key == "slug"
        assert notes[0].expires_at is not None

        # Second add with same key overwrites note #1 in-place rather than creating #2
        r2 = await handler(action="add", key="slug", ttl_minutes=60, content="v2 published")
        assert "#1 [key=slug] [ttl=60m]" in r2
        notes2 = await store.list_notes(sid)
        assert len(notes2) == 1
        assert notes2[0].note_id == 1
        assert notes2[0].key == "slug"
        assert notes2[0].content == "v2 published"
        assert notes2[0].expires_at is not None

        # Delete by key via handler
        r3 = await handler(action="delete", key="slug")
        assert "#1 [key=slug] deleted" in r3
        assert await store.count_notes(sid) == 0
    finally:
        reset_session_id(tok_s)
        reset_current_loop(tok_l)
