"""Lightweight, strictly read-only inspection CLI for power-loop SQL stores.

Usage::

    power-loop inspect ./agent.db
    power-loop inspect ./agent.db --session sess_abc123 --messages 20
    power-loop inspect postgresql://user:pass@127.0.0.1:5432/app --prefix pl_ --json

Opens stores with ``SchemaPolicy.VERIFY`` (``create=False``) and never creates or
mutates tables or rows.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from power_loop.runtime.event_subscriptions import parse_persisted_subscriptions
from power_loop.runtime.store.factory import open_store
from power_loop.runtime.store.schema import SchemaPolicy
from power_loop.runtime.store.store import DEFAULT_TABLE_PREFIX, SessionStore


def _check_local_sqlite_exists(dsn: str) -> None:
    """Fail fast before opening SQLite so ``inspect`` never creates an empty 0-byte file."""
    raw = dsn.strip()
    if not raw or raw == ":memory:" or raw.startswith("sqlite:///:memory:"):
        return
    lower = raw.lower()
    if lower.startswith(("postgresql://", "postgres://", "mysql://", "mysql+pymysql://")):
        return
    path_str = raw
    if lower.startswith("sqlite:///"):
        path_str = raw[len("sqlite:///") :]
    elif lower.startswith("sqlite://"):
        path_str = raw[len("sqlite://") :]
    if path_str == ":memory:":
        return
    if path_str.startswith("file:"):
        uri_body, _, uri_query = path_str[len("file:") :].partition("?")
        if uri_body == ":memory:" or "mode=memory" in uri_query.lower():
            return
        from urllib.parse import unquote

        path_str = unquote(uri_body)
        if not path_str:
            return
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database file not found: {path}")


def _parse_json_safe(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _format_delta_ms(delta_ms: int) -> str:
    sign = "+" if delta_ms >= 0 else "-"
    secs = abs(delta_ms) // 1000
    if secs < 60:
        return f"{sign}{secs}s"
    mins, rem_s = divmod(secs, 60)
    if mins < 60:
        return f"{sign}{mins}m{rem_s:02d}s"
    hours, rem_m = divmod(mins, 60)
    return f"{sign}{hours}h{rem_m:02d}m"


def _compact_preview(raw: Any, *, max_chars: int = 96) -> str:
    parsed = _parse_json_safe(raw)
    text: str
    if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
        parts = []
        for item in parsed["items"]:
            if isinstance(item, dict):
                c = item.get("content")
                parts.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
            else:
                parts.append(str(item))
        text = " | ".join(parts)
    elif isinstance(raw, str):
        text = raw
    elif raw is None:
        text = ""
    else:
        text = json.dumps(raw, ensure_ascii=False)
    one_line = " ".join(text.split())
    if len(one_line) <= max_chars:
        return one_line
    return one_line[: max_chars - 1] + "…"


def _extract_session_summary(row: dict[str, Any], *, now_ms: int) -> dict[str, Any]:
    desc = _parse_json_safe(row.get("descriptor_json")) or {}
    cfg = desc.get("config") if isinstance(desc, dict) else {}
    if not isinstance(cfg, dict):
        cfg = {}
    raw_subs = cfg.get("event_subscriptions")
    parsed_subs = parse_persisted_subscriptions(raw_subs)
    active_subs = [
        {
            "sub_id": s.sub_id,
            "subscriber_session_id": s.subscriber_session_id,
            "min_depth": s.min_depth,
            "max_depth": s.max_depth,
            "events": list(s.events),
            "wake_mode": s.wake_mode,
            "coalesce_seconds": s.coalesce_seconds,
            "delivery": s.delivery,
            "include_future": s.include_future,
            "expires_at_ms": s.expires_at_ms,
        }
        for s in parsed_subs
        if s.expires_at_ms is None or s.expires_at_ms > now_ms
    ]
    lease_until = row.get("owner_lease_until_ms")
    lease_remaining_ms = (int(lease_until) - now_ms) if lease_until is not None else None
    fold_stats = _parse_json_safe(row.get("fold_stats_json"))
    route_obj = _parse_json_safe(row.get("result_route_json"))
    raw_rq = route_obj.get("rewake_quota") if isinstance(route_obj, dict) else None
    rewake_remaining = int(raw_rq) if isinstance(raw_rq, int) and not isinstance(raw_rq, bool) and raw_rq > 0 else None
    summary: dict[str, Any] = {
        "session_id": str(row["session_id"]),
        "root_session_id": str(row["root_session_id"]),
        "parent_session_id": str(row["parent_session_id"]) if row.get("parent_session_id") is not None else None,
        "depth": int(row.get("depth") or 0),
        "session_kind": str(row.get("session_kind") or "agent"),
        "definition_ref": str(desc.get("definition_ref") or "") if isinstance(desc, dict) else "",
        "tenant_id": str(row.get("tenant_id") or ""),
        "principal_id": str(row.get("principal_id") or ""),
        "lifecycle": str(row.get("lifecycle") or "open"),
        "execution_state": str(row.get("execution_state") or "idle"),
        "send_index": int(row.get("send_index") or 0),
        "next_seq": int(row.get("next_seq") or 1),
        "last_compact_seq": int(row.get("last_compact_seq") or 0),
        "owner_epoch": int(row.get("owner_epoch") or 0),
        "owner_node_id": str(row["owner_node_id"]) if row.get("owner_node_id") is not None else None,
        "owner_boot_id": str(row["owner_boot_id"]) if row.get("owner_boot_id") is not None else None,
        "owner_lease_until_ms": int(lease_until) if lease_until is not None else None,
        "lease_remaining_ms": lease_remaining_ms,
        "pending_count": int(row.get("pending_count") or 0),
        "wake_pending_count": int(row.get("wake_pending_count") or 0),
        "cancel_seq": int(row.get("cancel_seq") or 0),
        "cancel_reason": str(row["cancel_reason"]) if row.get("cancel_reason") is not None else None,
        "rewake_remaining": rewake_remaining,
        "active_subscriptions": active_subs,
        "active_subscription_count": len(active_subs),
        "fold_stats": fold_stats if isinstance(fold_stats, dict) else None,
        "created_at": int(row.get("created_at") or 0),
        "updated_at": int(row.get("updated_at") or 0),
    }
    return summary


async def inspect_store_instance(
    store: SessionStore,
    *,
    session_id: str | None = None,
    include_closed: bool = False,
    limit: int = 50,
    messages_limit: int = 10,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Build a strictly read-only inspection snapshot from an already-opened :class:`SessionStore`."""
    now = int(time.time() * 1000) if now_ms is None else int(now_ms)
    db = store._db
    t = store.t

    mig_table = f"{store.table_prefix}schema_migrations"
    mig = await db.fetchone(
        f"SELECT version, store_id, protocol_version FROM {mig_table} WHERE id=1"
    )
    meta = {
        "store_id": str(mig["store_id"]) if mig else str(store.store_id or ""),
        "schema_version": int(mig["version"]) if mig else 18,
        "protocol_version": int(mig["protocol_version"]) if mig else 43,
        "dialect": db.dialect.name,
        "table_prefix": store.table_prefix,
        "inspected_at_ms": now,
    }

    if session_id is not None:
        row = await db.fetchone(
            f"SELECT session_id, root_session_id, parent_session_id, depth, session_kind, tenant_id, principal_id, "
            f"descriptor_json, result_route_json, lifecycle, execution_state, send_index, next_seq, last_compact_seq, "
            f"owner_epoch, owner_node_id, owner_boot_id, owner_lease_until_ms, pending_count, wake_pending_count, "
            f"cancel_seq, cancel_reason, fold_stats_json, created_at, updated_at "
            f"FROM {t.sessions} WHERE session_id=?",
            (session_id,),
        )
        if row is None:
            raise LookupError(f"Session not found: {session_id}")
        sess = _extract_session_summary(dict(row), now_ms=now)

        children_rows = await db.fetchall(
            f"SELECT session_id, root_session_id, parent_session_id, depth, session_kind, tenant_id, principal_id, "
            f"descriptor_json, result_route_json, lifecycle, execution_state, send_index, next_seq, last_compact_seq, "
            f"owner_epoch, owner_node_id, owner_boot_id, owner_lease_until_ms, pending_count, wake_pending_count, "
            f"cancel_seq, cancel_reason, fold_stats_json, created_at, updated_at "
            f"FROM {t.sessions} WHERE parent_session_id=? ORDER BY created_at ASC, session_id ASC LIMIT ?",
            (session_id, max(1, limit)),
        )
        children = [_extract_session_summary(dict(r), now_ms=now) for r in children_rows]

        pending_rows = await db.fetchall(
            f"SELECT id, session_id, item_id, kind, priority, wake, status, created_at, meta_json "
            f"FROM {t.follow_up_queue} WHERE session_id=? AND status='pending' "
            f"ORDER BY id ASC LIMIT ?",
            (session_id, max(1, limit)),
        )
        pending_inbox = [
            {
                "id": int(r["id"]),
                "session_id": str(r["session_id"]),
                "item_id": str(r["item_id"]),
                "kind": str(r["kind"]),
                "priority": str(r["priority"]),
                "wake": int(r["wake"]),
                "created_at": int(r["created_at"]),
            }
            for r in pending_rows
        ]

        timer_rows = await db.fetchall(
            f"SELECT state_key, value_json FROM {t.session_runtime_state} "
            f"WHERE session_id=? AND state_key LIKE 'timer:%' ORDER BY state_key ASC",
            (session_id,),
        )
        timers: list[dict[str, Any]] = []
        for r in timer_rows:
            val = _parse_json_safe(r["value_json"])
            if not isinstance(val, dict):
                continue
            due_at = val.get("due_at")
            timers.append(
                {
                    "timer_id": str(val.get("timer_id") or str(r["state_key"]).removeprefix("timer:")),
                    "session_id": session_id,
                    "status": str(val.get("status") or ""),
                    "due_at_ms": int(due_at) if isinstance(due_at, (int, float)) else None,
                    "due_in_ms": (int(due_at) - now) if isinstance(due_at, (int, float)) else None,
                    "interval_s": val.get("interval_s"),
                    "fire_count": int(val.get("fire_count") or 0),
                    "note": str(val.get("note") or ""),
                }
            )

        msg_rows = await db.fetchall(
            f"SELECT seq, send_index, role, state, name, content, created_at FROM {t.messages} "
            f"WHERE session_id=? ORDER BY seq DESC LIMIT ?",
            (session_id, max(0, messages_limit)),
        )
        recent_messages = [
            {
                "seq": int(r["seq"]),
                "send_index": int(r["send_index"]) if r.get("send_index") is not None else None,
                "role": str(r["role"]),
                "state": str(r["state"]),
                "name": str(r["name"]) if r.get("name") is not None else None,
                "preview": _compact_preview(r.get("content")),
                "created_at": int(r["created_at"]),
            }
            for r in reversed(msg_rows)
        ]

        usage_rows = await db.fetchall(
            f"SELECT value_json FROM {t.session_runtime_state} "
            f"WHERE session_id=? AND state_key LIKE 'usage:%'",
            (session_id,),
        )
        usage_totals = {
            "records": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
        for r in usage_rows:
            val = _parse_json_safe(r["value_json"])
            if not isinstance(val, dict):
                continue
            usage_totals["records"] += 1
            for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                v = val.get(k)
                if isinstance(v, (int, float)):
                    usage_totals[k] += int(v)

        return {
            "mode": "session",
            "store": meta,
            "session": sess,
            "children": children,
            "pending_inbox": pending_inbox,
            "timers": timers,
            "recent_messages": recent_messages,
            "usage": usage_totals,
        }

    # Overview mode
    counts_rows = await db.fetchall(
        f"SELECT lifecycle, execution_state, COUNT(*) AS cnt FROM {t.sessions} GROUP BY lifecycle, execution_state"
    )
    session_counts = {"total": 0, "open": 0, "running": 0, "queued": 0, "closed": 0}
    for r in counts_rows:
        cnt = int(r["cnt"])
        lc = str(r["lifecycle"])
        es = str(r["execution_state"])
        session_counts["total"] += cnt
        if lc == "open":
            session_counts["open"] += cnt
        elif lc == "closed":
            session_counts["closed"] += cnt
        if es == "running":
            session_counts["running"] += cnt
        elif es == "queued":
            session_counts["queued"] += cnt

    pending_cnt_row = await db.fetchone(
        f"SELECT COUNT(*) AS cnt FROM {t.follow_up_queue} WHERE status='pending'"
    )
    msg_cnt_row = await db.fetchone(f"SELECT COUNT(*) AS cnt FROM {t.messages}")

    where_clause = "" if include_closed else "WHERE lifecycle != 'closed' "
    sess_rows = await db.fetchall(
        f"SELECT session_id, root_session_id, parent_session_id, depth, session_kind, tenant_id, principal_id, "
        f"descriptor_json, lifecycle, execution_state, send_index, next_seq, last_compact_seq, "
        f"owner_epoch, owner_node_id, owner_boot_id, owner_lease_until_ms, pending_count, wake_pending_count, "
        f"cancel_seq, cancel_reason, result_route_json, fold_stats_json, created_at, updated_at "
        f"FROM {t.sessions} {where_clause}"
        f"ORDER BY root_session_id ASC, depth ASC, created_at ASC, session_id ASC LIMIT ?",
        (max(1, limit),),
    )
    sessions = [_extract_session_summary(dict(r), now_ms=now) for r in sess_rows]

    status_expr = store._timer_json_field("status")
    timer_rows = await db.fetchall(
        f"SELECT session_id, state_key, value_json FROM {t.session_runtime_state} "
        f"WHERE state_key LIKE 'timer:%' AND {status_expr} IN ('armed', 'firing') "
        f"ORDER BY session_id ASC, state_key ASC LIMIT 200"
    )
    active_timers: list[dict[str, Any]] = []
    for r in timer_rows:
        val = _parse_json_safe(r["value_json"])
        if not isinstance(val, dict):
            continue
        status = str(val.get("status") or "")
        if status not in ("armed", "firing"):
            continue
        due_at = val.get("due_at")
        active_timers.append(
            {
                "timer_id": str(val.get("timer_id") or str(r["state_key"]).removeprefix("timer:")),
                "session_id": str(r["session_id"]),
                "status": status,
                "due_at_ms": int(due_at) if isinstance(due_at, (int, float)) else None,
                "due_in_ms": (int(due_at) - now) if isinstance(due_at, (int, float)) else None,
                "interval_s": val.get("interval_s"),
                "fire_count": int(val.get("fire_count") or 0),
                "note": str(val.get("note") or ""),
            }
        )
    active_timers.sort(key=lambda x: (x["due_at_ms"] if x["due_at_ms"] is not None else 1 << 62, x["timer_id"]))

    pending_rows = await db.fetchall(
        f"SELECT id, session_id, item_id, kind, priority, wake, status, created_at "
        f"FROM {t.follow_up_queue} WHERE status='pending' ORDER BY id ASC LIMIT 20"
    )
    pending_inbox = [
        {
            "id": int(r["id"]),
            "session_id": str(r["session_id"]),
            "item_id": str(r["item_id"]),
            "kind": str(r["kind"]),
            "priority": str(r["priority"]),
            "wake": int(r["wake"]),
            "created_at": int(r["created_at"]),
        }
        for r in pending_rows
    ]

    return {
        "mode": "overview",
        "store": meta,
        "counts": {
            "sessions": session_counts,
            "pending_inbox": int(pending_cnt_row["cnt"]) if pending_cnt_row else 0,
            "armed_timers": len(active_timers),
            "messages": int(msg_cnt_row["cnt"]) if msg_cnt_row else 0,
        },
        "sessions": sessions,
        "active_timers": active_timers,
        "pending_inbox": pending_inbox,
    }


async def inspect_store(
    dsn: str,
    *,
    table_prefix: str = DEFAULT_TABLE_PREFIX,
    session_id: str | None = None,
    include_closed: bool = False,
    limit: int = 50,
    messages_limit: int = 10,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Open ``dsn`` in strict ``SchemaPolicy.VERIFY`` mode and return a read-only inspection dict."""
    _check_local_sqlite_exists(dsn)
    store = await open_store(dsn, table_prefix=table_prefix, schema=SchemaPolicy.VERIFY, read_only=True)
    try:
        return await inspect_store_instance(
            store,
            session_id=session_id,
            include_closed=include_closed,
            limit=limit,
            messages_limit=messages_limit,
            now_ms=now_ms,
        )
    finally:
        await store.close()


def _format_session_line(s: dict[str, Any]) -> str:
    lease_part = ""
    if s.get("owner_node_id"):
        rem = s.get("lease_remaining_ms")
        if rem is not None and rem < 0:
            lease_part = f" owner={s['owner_node_id']} lease=EXPIRED({_format_delta_ms(rem)})"
        elif rem is not None:
            lease_part = f" owner={s['owner_node_id']} lease={_format_delta_ms(rem)}"
        else:
            lease_part = f" owner={s['owner_node_id']}"
    subs_part = f" subs={s['active_subscription_count']}" if s.get("active_subscription_count") else ""
    pend_part = f" pending={s['pending_count']}" if s.get("pending_count") else ""
    rewake_part = f" rewake={s['rewake_remaining']}" if s.get("rewake_remaining") else ""
    return (
        f"{s['session_id']} [{s['session_kind']}] {s['lifecycle']}/{s['execution_state']} "
        f"send=#{s['send_index']} epoch={s['owner_epoch']}{lease_part}{pend_part}{subs_part}{rewake_part}"
    )


def format_inspection(data: dict[str, Any]) -> str:
    """Render an ``inspect_store`` result as concise, human-readable terminal text."""
    st = data["store"]
    lines: list[str] = [
        f"power-loop store {st['store_id']} "
        f"(schema={st['schema_version']} protocol={st['protocol_version']} "
        f"dialect={st['dialect']} prefix={st['table_prefix']!r})"
    ]

    if data.get("mode") == "session":
        s = data["session"]
        lines.append("")
        lines.append(f"Session: {_format_session_line(s)}")
        lines.append(
            f"  root={s['root_session_id']} parent={s['parent_session_id'] or '-'} "
            f"depth={s['depth']} def={s['definition_ref'] or '-'} "
            f"seq={s['next_seq']} compact_seq={s['last_compact_seq']}"
        )
        if s.get("cancel_seq"):
            lines.append(f"  cancel: seq={s['cancel_seq']} reason={s.get('cancel_reason') or '-'}")
        usage = data.get("usage") or {}
        if usage.get("records"):
            lines.append(
                f"  usage: calls={usage['records']} prompt={usage['prompt_tokens']} "
                f"completion={usage['completion_tokens']} total={usage['total_tokens']}"
            )
        if s.get("fold_stats"):
            lines.append(f"  fold_stats: {json.dumps(s['fold_stats'], ensure_ascii=False)}")

        subs = s.get("active_subscriptions") or []
        lines.append(f"\nActive Subscriptions ({len(subs)}):")
        if not subs:
            lines.append("  (none)")
        for sub in subs:
            depth_range = f"L{sub['min_depth']}+" if sub["max_depth"] is None else f"L{sub['min_depth']}..{sub['max_depth']}"
            lines.append(
                f"  - {sub['sub_id']} by={sub['subscriber_session_id']} {depth_range} "
                f"on={','.join(sub['events'])} wake={sub['wake_mode']}({sub['coalesce_seconds']}s) "
                f"delivery={sub['delivery']} future={'on' if sub['include_future'] else 'off'}"
            )

        children = data.get("children") or []
        if children:
            lines.append(f"\nDirect Children ({len(children)}):")
            for idx, child in enumerate(children):
                branch = "└─" if idx == len(children) - 1 else "├─"
                lines.append(f"  {branch} {_format_session_line(child)}")

        timers = data.get("timers") or []
        lines.append(f"\nTimers ({len(timers)}):")
        if not timers:
            lines.append("  (none)")
        for tm in timers:
            due_str = _format_delta_ms(tm["due_in_ms"]) if tm.get("due_in_ms") is not None else "-"
            lines.append(f"  - {tm['timer_id']} [{tm['status']}] due={due_str} note={tm['note']!r}")

        pending = data.get("pending_inbox") or []
        lines.append(f"\nPending Inbox ({len(pending)}):")
        if not pending:
            lines.append("  (none)")
        for p in pending:
            lines.append(
                f"  - #{p['id']} [{p['kind']}/{p['priority']}] wake={p['wake']} item_id={p['item_id']}"
            )

        msgs = data.get("recent_messages") or []
        lines.append(f"\nRecent Messages ({len(msgs)}):")
        if not msgs:
            lines.append("  (none)")
        for m in msgs:
            lines.append(f"  - seq={m['seq']} send=#{m['send_index']} {m['role']}({m['state']}): {m['preview']}")
        return "\n".join(lines)

    # Overview rendering
    counts = data["counts"]
    sc = counts["sessions"]
    lines.append(
        f"Summary: sessions={sc['total']} (open={sc['open']}, running={sc['running']}, "
        f"queued={sc['queued']}, closed={sc['closed']}) | "
        f"pending_inbox={counts['pending_inbox']} | armed_timers={counts['armed_timers']} | "
        f"messages={counts['messages']}"
    )

    sessions: list[dict[str, Any]] = data.get("sessions") or []
    lines.append(f"\nSessions ({len(sessions)} shown):")
    if not sessions:
        lines.append("  (none)")
    else:
        by_id = {s["session_id"]: s for s in sessions}
        children_map: dict[str, list[dict[str, Any]]] = {}
        roots: list[dict[str, Any]] = []
        for s in sessions:
            pid = s.get("parent_session_id")
            if pid and pid in by_id:
                children_map.setdefault(pid, []).append(s)
            else:
                roots.append(s)

        def _render_tree(node: dict[str, Any], prefix: str, is_last: bool, is_root: bool) -> None:
            if is_root:
                lines.append(f"  {_format_session_line(node)}")
                next_prefix = "  "
            else:
                connector = "└─ " if is_last else "├─ "
                lines.append(f"{prefix}{connector}{_format_session_line(node)}")
                next_prefix = prefix + ("   " if is_last else "│  ")
            kids = children_map.get(node["session_id"], [])
            for i, kid in enumerate(kids):
                _render_tree(kid, next_prefix, i == len(kids) - 1, False)

        for r_idx, root in enumerate(roots):
            _render_tree(root, "  ", r_idx == len(roots) - 1, True)

    timers = data.get("active_timers") or []
    lines.append(f"\nArmed Timers ({len(timers)}):")
    if not timers:
        lines.append("  (none)")
    for tm in timers:
        due_str = _format_delta_ms(tm["due_in_ms"]) if tm.get("due_in_ms") is not None else "-"
        lines.append(
            f"  - {tm['timer_id']} session={tm['session_id']} [{tm['status']}] due={due_str} note={tm['note']!r}"
        )

    pending = data.get("pending_inbox") or []
    lines.append(f"\nPending Inbox ({len(pending)} shown):")
    if not pending:
        lines.append("  (none)")
    for p in pending:
        lines.append(
            f"  - #{p['id']} session={p['session_id']} [{p['kind']}/{p['priority']}] wake={p['wake']} item_id={p['item_id']}"
        )

    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="power-loop",
        description="Read-only operational inspection CLI for power-loop SQL stores.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    insp = sub.add_parser(
        "inspect",
        help="Inspect sessions, leases, timers, subscriptions, and pending inbox (read-only).",
    )
    insp.add_argument(
        "dsn",
        help="SQLite file path or SQL DSN (sqlite:///..., postgresql://..., mysql://...)",
    )
    insp.add_argument("--prefix", default=DEFAULT_TABLE_PREFIX, help="Table prefix (default: pl_)")
    insp.add_argument("--session", default=None, help="Inspect a single session_id in detail")
    insp.add_argument("--include-closed", action="store_true", help="Include closed sessions in overview")
    insp.add_argument("--limit", type=int, default=50, help="Max sessions to display (default: 50)")
    insp.add_argument("--messages", type=int, default=10, help="Recent messages to show in --session mode (default: 10)")
    insp.add_argument("--json", dest="as_json", action="store_true", help="Output structured JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "inspect":
        try:
            data = asyncio.run(
                inspect_store(
                    args.dsn,
                    table_prefix=args.prefix,
                    session_id=args.session,
                    include_closed=args.include_closed,
                    limit=args.limit,
                    messages_limit=args.messages,
                )
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print(format_inspection(data))
        return 0
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
