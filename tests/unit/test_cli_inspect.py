"""Unit & 3-dialect tests for the read-only ``power-loop inspect`` CLI."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace

import pytest

from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.agent.runtime_types import MessageRef, RuntimeDescriptor, TrustedActor
from power_loop.cli import format_inspection, inspect_store_instance, main
from power_loop.runtime.event_subscriptions import parse_subscribe_input

pytestmark = pytest.mark.unit

ACTOR = TrustedActor(tenant_id="t-cli", principal_id="u-cli", session_id=None)
DESCRIPTOR = RuntimeDescriptor(
    schema_version=2,
    kind="agent",
    definition_ref="cli.agent@215",
    model_profile_ref=None,
    tool_profile_ref="spec.tools@215",
    hook_profile_ref="spec.hooks@215",
    resource_profile_ref="spec.resources@215",
    config={"agent_depth": 0, "max_agent_depth": 3},
    host_context={},
)


@pytest.mark.asyncio
async def test_inspect_store_3_dialects_overview_and_session_detail(registry_store):
    """Runs across SQLite, PostgreSQL 16, and MySQL 8.4 via registry_store."""
    store, _ = registry_store
    inputs = RuntimeInputStore(store)
    import time

    now_ms = int(time.time() * 1000)

    root = await inputs.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "cli-root"})
    active_rule = parse_subscribe_input(
        "L1+ on:completed,failed ttl:60s",
        caller_sid=root.session_id,
        caller_is_root=True,
        caller_depth=0,
        target_depth=1,
        action="create",
        now_ms=now_ms,
    )[0]
    expired_rule = parse_subscribe_input(
        "L1+ name:old on:waiting ttl:10s",
        caller_sid=root.session_id,
        caller_is_root=True,
        caller_depth=0,
        target_depth=1,
        action="create",
        now_ms=now_ms - 60_000,
    )[0]

    cr1 = MessageRef(store.store_id, root.session_id, 1, 1, "assistant", "tc-c1", 1, 0)
    pa1 = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, root.session_id, call_ref=cr1, tool_call_id="tc-c1")
    child, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 3}),
        parent=root,
        actor=pa1,
        call_ref=cr1,
        tool_call_id="tc-c1",
        body="child task",
        require_assistant_call=False,
        extra_subscriptions=[active_rule.to_dict(), expired_rule.to_dict()],
    )

    cr2 = MessageRef(store.store_id, root.session_id, 2, 2, "assistant", "tc-c2", 1, 0)
    pa2 = TrustedActor(ACTOR.tenant_id, ACTOR.principal_id, root.session_id, call_ref=cr2, tool_call_id="tc-c2")
    closed_child, _, _ = await inputs.create_child(
        replace(DESCRIPTOR, config={"agent_depth": 1, "max_agent_depth": 3}),
        parent=root,
        actor=pa2,
        call_ref=cr2,
        tool_call_id="tc-c2",
        body="done task",
        require_assistant_call=False,
    )
    await store._db.execute(
        f"UPDATE {store.t.sessions} SET lifecycle='closed', execution_state='idle' WHERE session_id=?",
        (closed_child.session_id,),
    )

    # Seed an armed timer and a message on root
    await store.create_timer(root.session_id, due_at=now_ms + 30_000, note="check build status")
    await store.append_message(root.session_id, role="user", content="hello cli", send_index=1)
    await store.append_message(root.session_id, role="assistant", content="world cli", send_index=1)

    # Overview hides closed by default
    ov = await inspect_store_instance(store, now_ms=now_ms)
    assert ov["mode"] == "overview"
    assert ov["counts"]["sessions"]["total"] == 3
    assert ov["counts"]["sessions"]["closed"] == 1
    assert ov["counts"]["armed_timers"] == 1
    assert ov["counts"]["pending_inbox"] >= 1
    shown_ids = [s["session_id"] for s in ov["sessions"]]
    assert root.session_id in shown_ids
    assert child.session_id in shown_ids
    assert closed_child.session_id not in shown_ids

    # Overview with include_closed=True shows all 3
    ov_all = await inspect_store_instance(store, include_closed=True, now_ms=now_ms)
    assert len(ov_all["sessions"]) == 3
    rendered = format_inspection(ov_all)
    assert root.session_id in rendered
    assert "└─" in rendered or "├─" in rendered
    assert "check build status" in rendered

    # Single-session detail filters out expired TTL subscription & shows messages/timers
    detail_child = await inspect_store_instance(store, session_id=child.session_id, now_ms=now_ms)
    assert detail_child["mode"] == "session"
    assert detail_child["session"]["active_subscription_count"] == 1
    assert detail_child["session"]["active_subscriptions"][0]["sub_id"] == active_rule.sub_id

    detail_root = await inspect_store_instance(store, session_id=root.session_id, messages_limit=5, now_ms=now_ms)
    assert len(detail_root["recent_messages"]) == 2
    assert detail_root["recent_messages"][0]["preview"] == "hello cli"
    assert len(detail_root["timers"]) == 1
    rendered_detail = format_inspection(detail_root)
    assert "Recent Messages (2):" in rendered_detail
    assert "hello cli" in rendered_detail


def test_cli_main_read_only_safety_and_json_output(tmp_path, capsys):
    # 1. Missing SQLite file fails cleanly and NEVER creates a 0-byte file
    missing = tmp_path / "does_not_exist.db"
    rc = main(["inspect", str(missing)])
    assert rc == 1
    assert not missing.exists()
    assert "not found" in capsys.readouterr().err.lower()

    # 2. Uninitialized SQLite file fails cleanly with schema error and stays untouched
    empty_db = tmp_path / "uninit.db"
    sqlite3.connect(str(empty_db)).close()
    rc2 = main(["inspect", str(empty_db)])
    assert rc2 == 1
    assert "error:" in capsys.readouterr().err.lower()

    # 3. Valid populated SQLite store renders both text and --json cleanly via CLI
    db_path = tmp_path / "live.db"

    async def _seed():
        from power_loop.runtime.store.factory import open_store

        s = await open_store(f"sqlite:///{db_path}")
        try:
            inp = RuntimeInputStore(s)
            ref = await inp.create_session(DESCRIPTOR, actor=ACTOR, options={"session_id": "cli-main-s1"})
            await s.append_message(ref.session_id, role="user", content="ping from cli test", send_index=1)
        finally:
            await s.close()

    import asyncio

    asyncio.run(_seed())

    rc3 = main(["inspect", str(db_path), "--json"])
    assert rc3 == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["store"]["schema_version"] == 18
    assert payload["counts"]["sessions"]["total"] == 1

    rc4 = main(["inspect", str(db_path), "--session", "cli-main-s1"])
    assert rc4 == 0
    out_text = capsys.readouterr().out
    assert "cli-main-s1" in out_text
    assert "ping from cli test" in out_text

    # Unknown session exits 1 cleanly
    rc5 = main(["inspect", str(db_path), "--session", "missing-sid"])
    assert rc5 == 1
    assert "Session not found" in capsys.readouterr().err
