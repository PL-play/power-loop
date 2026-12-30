"""Deterministic child session lifecycle & subtree observability operations (Design 265 M2 / Design 275).

``spawn_agent`` owns downward Parent -> Child lifecycle control and subtree read-only observability:
``create | list | tree | status | messages | cancel | close``.
Write actions (``cancel`` / ``close``) remain strictly limited to direct agent children;
read-only actions (``tree`` / ``status`` / ``messages``) can inspect any descendant in the caller's subtree.
Bidirectional Parent <-> Child messaging lives in ``power_loop.runtime.agent_messaging`` (``message_agent``).
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any

from power_loop.agent.runtime_types import (
    InputRef,
    RequestOptions,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    plain,
    sha256_canonical,
)
from power_loop.runtime.store.types import SubagentLifecycle

from .invocation import current_invocation

log = logging.getLogger(__name__)

# Host reference default (SDK leaves max_active_children uncapped unless configured by host/descriptor).
DEFAULT_MAX_ACTIVE_CHILDREN = 3
MAX_CONFIGURABLE_ACTIVE_CHILDREN = 16
MAX_MESSAGES_LIMIT = 50
MAX_TREE_NODES = 128
MAX_SCAN_ROWS = 400
_MSG_CONTENT_PREVIEW_CHARS = 1200

_VALID_STATE_FILTERS = frozenset({"all", "active", "running", "waiting", "failed"})
_VALID_STATUS_INCLUDES = frozenset({"todo", "notes", "messages", "subtasks", "timers", "artifacts"})
_VALID_MESSAGE_ROLES = frozenset({"user", "assistant", "tool", "system"})
_ACTIVE_PHASE_STATES = frozenset({
    "running", "queued", "waiting_children", "waiting_timer", "waiting_continuation",
})
_WAITING_PHASE_STATES = frozenset({
    "waiting_children", "waiting_timer", "waiting_continuation",
})
_FAILED_PHASE_STATES = frozenset({"failed", "cancelled", "interrupted"})

_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|passwd|api_key|apikey|cookie|auth|credential|private_key)",
    re.I,
)
_SECRET_KV_RE = re.compile(
    r"""(?i)(["']?)([A-Za-z0-9_.-]*(?:token|secret|password|passwd|api_key|apikey|cookie|auth|credential|private_key)[A-Za-z0-9_.-]*)\1"""
    r"""\s*([=:])\s*(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s,'\";&}\]]+)"""
)
_SECRET_VAL_RE = re.compile(
    r"(?:(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}|"
    r"://[^:@/\s]+:[^@/\s]+@|"
    r"\b(?:sk-[A-Za-z0-9_-]{10,}|ghp_[A-Za-z0-9]{15,}|"
    r"eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]+)?))",
    re.I,
)
_SAFE_ARG_KEYS = (
    "action", "definition", "sub_session", "target", "kind", "slug", "app", "source",
    "path", "file", "dir", "command", "query", "url", "name", "note", "delay_seconds", "preset",
)


def parse_strict_int(
    value: Any,
    *,
    name: str,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    clamp_max: bool = False,
) -> int:
    if value is None:
        if default is None:
            raise RuntimeRequestError("invalid_options", f"{name} is required")
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise RuntimeRequestError("invalid_options", f"{name} must be an integer")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise RuntimeRequestError("invalid_options", f"{name} must be an integer")
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise RuntimeRequestError("invalid_options", f"{name} must be an integer") from exc
    else:
        parsed = int(value)
    if minimum is not None and parsed < minimum:
        raise RuntimeRequestError("invalid_options", f"{name} must be >= {minimum}")
    if maximum is not None and parsed > maximum:
        if clamp_max:
            return maximum
        raise RuntimeRequestError("invalid_options", f"{name} must be <= {maximum}")
    return parsed


def normalize_max_active_children(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("invalid_max_active_children")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid_max_active_children") from exc
    if parsed < 1 or parsed > MAX_CONFIGURABLE_ACTIVE_CHILDREN:
        raise ValueError(
            f"max_active_children must be between 1 and {MAX_CONFIGURABLE_ACTIVE_CHILDREN}"
        )
    return parsed


async def tool_actor(loop):
    from .task_runtime import current_session_send

    binding = current_session_send(loop.store, loop._runtime_worker_context.session_id)
    if binding is None:
        raise RuntimeRequestError("invalid_options", "session tool call required")
    sid = binding.session_id
    host = getattr(loop, "_host_command", None)
    if host is not None:
        seq = host["message_seq"]
        call_id = f"inline:{loop._runtime_worker_context.input_ref.message_id}:{max(1, host['next_child'])}"
    else:
        seq, call_id = current_invocation(sid)
    if seq is None or not call_id:
        raise RuntimeRequestError("invalid_options", "persisted tool call required")
    ref = await loop.store.message_ref(sid, seq)
    actor = TrustedActor(
        loop._runtime_worker_context.actor.tenant_id,
        loop._runtime_worker_context.actor.principal_id,
        sid,
        ref,
        call_id,
    )
    return binding, actor


async def count_active_direct_children(
    port, parent_sid: str, *, exclude_session_id: str | None = None,
) -> int:
    """Count active direct child agent sessions (running, queued, waking, or waiting_continuation)."""
    params: list[Any] = [parent_sid]
    excl_sql = ""
    if exclude_session_id:
        excl_sql = "AND c.session_id<>? "
        params.append(exclude_session_id)
    row = await port.db.fetchone(
        f"SELECT COUNT(*) AS cnt FROM {port.s} c "
        "WHERE c.parent_session_id=? AND c.session_kind='agent' AND c.lifecycle='open' "
        f"{excl_sql}"
        "AND ("
        "  c.execution_state IN ('queued','running') "
        "  OR c.wake_pending_count>0 "
        "  OR EXISTS ("
        f"    SELECT 1 FROM {port.q} q "
        "    WHERE q.session_id=c.session_id "
        "      AND q.status='waiting_continuation' "
        "      AND q.terminal_status IS NULL"
        "  )"
        ")",
        tuple(params),
    )
    return int(row["cnt"]) if row is not None else 0


async def _require_direct_agent_child(loop, sid: str):
    from .execution_roles import require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    clean_sid = str(sid or "").strip()
    if not clean_sid:
        raise RuntimeRequestError("invalid_options", "sub_session is required")
    if clean_sid == actor.session_id:
        raise RuntimeRequestError("forbidden", "cannot target own session")
    target = TargetRef(loop.store.store_id, clean_sid)
    port = loop._runtime_worker.inputs
    session = await port.authorize(port.db, target, actor)
    cfg = json.loads(session["descriptor_json"]).get("config") or {}
    if (
        session["parent_session_id"] != actor.session_id
        or session["session_kind"] != "agent"
        or "workflow_node" in cfg
    ):
        raise RuntimeRequestError(
            "forbidden",
            "target must be a direct agent child session",
        )
    return actor, target, session, cfg


def _parse_cfg(row: Mapping[str, Any]) -> dict[str, Any]:
    raw = row["descriptor_json"] if "descriptor_json" in row.keys() else None
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except Exception:
        return {}
    cfg = data.get("config") if isinstance(data, Mapping) else None
    return dict(cfg) if isinstance(cfg, Mapping) else {}


def _parse_route(row: Mapping[str, Any]) -> dict[str, Any]:
    raw = row["result_route_json"] if "result_route_json" in row.keys() else None
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except Exception:
        return {}
    return dict(data) if isinstance(data, Mapping) else {}


def _redact_text(text: str) -> str:
    if not text:
        return ""
    out = _SECRET_VAL_RE.sub(
        lambda m: "://[REDACTED]@" if m.group(0).startswith("://") else "[REDACTED]",
        text,
    )
    out = _SECRET_KV_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(1)}{m.group(3)}[REDACTED]", out)
    return out


def _single_line(text: str, max_len: int) -> str:
    flat = " ".join(str(text or "").split())
    if len(flat) <= max_len:
        return flat
    if max_len <= 1:
        return flat[:max_len]
    return flat[: max_len - 1] + "…"


def _summarize_tool_call(tool_name: str, raw_args: Any, *, max_len: int = 160) -> str:
    tname = str(tool_name or "tool").strip() or "tool"
    args_map: Mapping[str, Any] | None = None
    if isinstance(raw_args, Mapping):
        args_map = raw_args
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, Mapping):
                args_map = parsed
        except Exception:
            args_map = None

    parts: list[str] = []
    if args_map:
        if tname in ("write_file", "edit_file"):
            p = args_map.get("path") or args_map.get("file")
            if isinstance(p, str) and p.strip():
                parts.append(f"path={_single_line(_redact_text(p.strip()), 80)}")
            body = args_map.get("content") if tname == "write_file" else args_map.get("replacement")
            if isinstance(body, str):
                parts.append(f"lines={len(body.splitlines())}")
            elif isinstance(args_map.get("edits"), list):
                parts.append(f"edits={len(args_map['edits'])}")
        else:
            for key in _SAFE_ARG_KEYS:
                if key not in args_map or _SECRET_KEY_RE.search(key):
                    continue
                val = args_map.get(key)
                if val is None or val == "" or val == []:
                    continue
                if isinstance(val, (dict, list)):
                    raw_val = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
                else:
                    raw_val = str(val)
                parts.append(f"{key}={_single_line(_redact_text(raw_val), 80)}")
                if len(parts) >= 3:
                    break
    summary = f"{tname}({', '.join(parts)})" if parts else f"{tname}()"
    return _single_line(summary, max_len)


def _format_tool_calls_list(raw_tool_calls_json: Any) -> list[dict[str, Any]]:
    if not raw_tool_calls_json:
        return []
    try:
        parsed_calls = json.loads(raw_tool_calls_json)
    except Exception:
        return []
    if not isinstance(parsed_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for tc in parsed_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else None
        tname = (fn.get("name") if fn is not None else tc.get("name")) or ""
        targs = fn.get("arguments") if fn is not None else tc.get("arguments")
        out.append({
            "id": tc.get("id"),
            "name": tname,
            "summary": _summarize_tool_call(str(tname), targs),
        })
    return out


def _format_message_action(row: Mapping[str, Any], *, max_len: int = 140) -> str | None:
    role = str(row["role"] or "")
    if role == "assistant":
        calls = _format_tool_calls_list(row["tool_calls_json"])
        if calls:
            joined = " + ".join(c["summary"] for c in calls[:2])
            return _single_line(joined, max_len)
        content = str(row["content"] or "")
        first = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
        return _single_line(_redact_text(first), max_len) if first else None
    if role == "tool":
        tname = str(row["name"] or "tool").strip() or "tool"
        content = str(row["content"] or "")
        first = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
        red = _single_line(_redact_text(first), 80) if first else "(ok)"
        return _single_line(f"{tname} → {red}", max_len)
    content = str(row["content"] or "")
    first = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
    return _single_line(_redact_text(first), max_len) if first else None


def _node_metadata(
    session_kind: str,
    cfg: Mapping[str, Any],
    *,
    is_root: bool = False,
) -> tuple[str, str | None, str | None, str | None, int]:
    """Strict kind-dispatched metadata extraction (immune to parent descriptor inheritance).

    Returns ``(kind, name, definition, note, depth)``.
    """
    raw_depth = cfg.get("agent_depth")
    if isinstance(raw_depth, int) and not isinstance(raw_depth, bool):
        depth = raw_depth if is_root else max(1, raw_depth)
    else:
        depth = 0 if is_root else 1

    if session_kind == "background":
        raw_bg = cfg.get("background")
        bg: Mapping[str, Any] = raw_bg if isinstance(raw_bg, Mapping) else {}
        bg_name = str(bg.get("tool") or "background").strip() or "background"
        raw_args = bg.get("arguments")
        args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
        raw_note = args.get("description") or bg.get("note") or args.get("command")
        note = _single_line(_redact_text(str(raw_note)), 120) if isinstance(raw_note, str) and raw_note.strip() else None
        return "background", bg_name, None, note, depth

    if session_kind == "workflow_driver":
        raw_wf = cfg.get("workflow")
        wf: Mapping[str, Any] = raw_wf if isinstance(raw_wf, Mapping) else {}
        raw_wf_spec = wf.get("spec")
        wf_spec: Mapping[str, Any] = raw_wf_spec if isinstance(raw_wf_spec, Mapping) else {}
        wf_name = str(wf_spec.get("name") or wf.get("name") or "workflow").strip() or "workflow"
        raw_note = wf.get("note")
        note = str(raw_note).strip() if isinstance(raw_note, str) and raw_note.strip() else None
        return "workflow", wf_name, None, note, depth

    if session_kind == "agent" and "workflow_node" in cfg:
        raw_wn = cfg.get("workflow_node")
        wn: Mapping[str, Any] = raw_wn if isinstance(raw_wn, Mapping) else {}
        raw_cs = cfg.get("child_spec")
        cs: Mapping[str, Any] = raw_cs if isinstance(raw_cs, Mapping) else {}
        wn_name = str(wn.get("node_id") or cs.get("name") or "workflow_node").strip() or "workflow_node"
        raw_note = cs.get("note")
        note = str(raw_note).strip() if isinstance(raw_note, str) and raw_note.strip() else None
        return "workflow_node", wn_name, None, note, depth

    # Ordinary agent session
    raw_cs2 = cfg.get("child_spec")
    cs = raw_cs2 if isinstance(raw_cs2, Mapping) else {}
    raw_meta = cs.get("metadata")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    raw_inst = cfg.get("installation")
    inst: Mapping[str, Any] = raw_inst if isinstance(raw_inst, Mapping) else {}

    raw_name = cs.get("name")
    name: str | None = str(raw_name).strip() if isinstance(raw_name, str) and raw_name.strip() else None
    if name is None and is_root:
        inst_name = inst.get("agent_name")
        name = str(inst_name).strip() if isinstance(inst_name, str) and inst_name.strip() else None

    raw_def = meta.get("specialist_definition_name")
    definition = str(raw_def).strip() if isinstance(raw_def, str) and raw_def.strip() else None
    if definition is None:
        spec_root_depth = cfg.get("specialist_root_depth")
        if (
            spec_root_depth is not None
            and not isinstance(spec_root_depth, bool)
            and spec_root_depth == cfg.get("agent_depth")
        ):
            inst_name = inst.get("agent_name")
            definition = str(inst_name).strip() if isinstance(inst_name, str) and inst_name.strip() else None

    raw_note = cs.get("note")
    note = str(raw_note).strip() if isinstance(raw_note, str) and raw_note.strip() else None
    return "agent", name, definition, note, depth


def _child_metadata(cfg: Mapping[str, Any]) -> tuple[str | None, str | None, int]:
    _kind, name, _definition, note, depth = _node_metadata("agent", cfg)
    return name, note, max(1, depth)


def _effective_max_chars(loop, requested: Any, *, default: int, cap: int = 16000) -> int:
    req = parse_strict_int(
        requested, name="max_chars", default=default, minimum=500, maximum=cap, clamp_max=True,
    )
    loop_cap = getattr(getattr(loop, "config", None), "tool_result_max_chars", None)
    if isinstance(loop_cap, int) and not isinstance(loop_cap, bool) and loop_cap > 0:
        return min(req, max(500, loop_cap - 64))
    return req


def _derive_phase_state(
    *,
    lifecycle: str,
    execution_state: str,
    wake_pending_count: int,
    awaiting_continuation: bool,
    active_child_count: int,
    active_timer_count: int,
    route: Mapping[str, Any],
    send_index: int,
    latest_terminal_status: str | None,
    cancel_reason: str | None,
) -> str:
    if lifecycle in ("closing", "closed"):
        return "closed"
    if lifecycle == "suspended":
        return "suspended"
    if execution_state == "running":
        return "running"
    if execution_state == "queued" or wake_pending_count > 0:
        return "queued"
    if awaiting_continuation:
        if active_child_count > 0:
            return "waiting_children"
        if active_timer_count > 0:
            return "waiting_timer"
        return "waiting_continuation"
    if latest_terminal_status in ("failed", "cancelled", "interrupted"):
        return latest_terminal_status
    if cancel_reason and latest_terminal_status != "completed":
        return "cancelled"
    if send_index >= 1:
        return "completed"
    return "idle"


def _parse_todo_brief(raw_value_json: Any) -> dict[str, Any] | None:
    if not raw_value_json:
        return None
    try:
        data = json.loads(raw_value_json) if isinstance(raw_value_json, str) else raw_value_json
    except Exception:
        return None
    if not isinstance(data, Mapping):
        return None
    items = data.get("items")
    if not isinstance(items, list) or not items:
        return None
    total = 0
    done = 0
    current: str | None = None
    for item in items:
        if not isinstance(item, Mapping):
            continue
        total += 1
        st = str(item.get("status") or "pending")
        if st == "completed":
            done += 1
        elif st == "in_progress" and current is None:
            txt = item.get("content") or item.get("text") or ""
            if isinstance(txt, str) and txt.strip():
                current = _single_line(_redact_text(txt), 60)
    if total == 0:
        return None
    out: dict[str, Any] = {"done": done, "total": total}
    if current:
        out["current"] = current
    return out


def _parse_todo_detail(raw_value_json: Any) -> dict[str, Any] | None:
    if not raw_value_json:
        return None
    try:
        data = json.loads(raw_value_json) if isinstance(raw_value_json, str) else raw_value_json
    except Exception:
        return None
    if not isinstance(data, Mapping):
        return None
    items = data.get("items")
    if not isinstance(items, list) or not items:
        return None
    total = 0
    done = 0
    in_progress: list[str] = []
    pending_preview: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        total += 1
        st = str(item.get("status") or "pending")
        txt = _single_line(_redact_text(str(item.get("content") or item.get("text") or "")), 100)
        if st == "completed":
            done += 1
        elif st == "in_progress":
            if txt:
                in_progress.append(txt)
        elif txt and len(pending_preview) < 6:
            pending_preview.append(txt)
    if total == 0:
        return None
    return {
        "done": done,
        "total": total,
        "in_progress": in_progress[:5],
        "pending_preview": pending_preview,
    }


def _synthesize_background_action(cfg: Mapping[str, Any]) -> str | None:
    bg = cfg.get("background") if isinstance(cfg.get("background"), Mapping) else None
    if not bg:
        return None
    tool = str(bg.get("tool") or "background").strip() or "background"
    args = bg.get("arguments")
    return _summarize_tool_call(tool, args, max_len=140)


async def _resolve_subtree_target(
    loop,
    sub_session: str | None,
    *,
    allow_self: bool = False,
    exact_only: bool = False,
):
    from .execution_roles import require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    port = loop._runtime_worker.inputs
    clean_sid = str(sub_session or "").strip()

    if not clean_sid:
        if allow_self:
            target = TargetRef(loop.store.store_id, actor.session_id)
            session = await port.authorize(port.db, target, actor)
            return actor, target, session, _parse_cfg(session)
        raise RuntimeRequestError("invalid_options", "sub_session is required")

    if clean_sid == actor.session_id:
        if not allow_self:
            raise RuntimeRequestError("forbidden", "cannot target own session")
        target = TargetRef(loop.store.store_id, clean_sid)
        session = await port.authorize(port.db, target, actor)
        return actor, target, session, _parse_cfg(session)

    # 1) Exact session_id match — reuse port.authorize (tenant/principal/cycle/ancestor verified).
    exact = await port.db.fetchone(
        f"SELECT session_id FROM {port.s} WHERE session_id=?", (clean_sid,),
    )
    if exact is not None:
        target = TargetRef(loop.store.store_id, clean_sid)
        session = await port.authorize(port.db, target, actor)
        return actor, target, session, _parse_cfg(session)
    if exact_only:
        raise RuntimeRequestError("not_found", f"exact descendant session_id not found: {clean_sid}")

    # 2) Alias fallback within caller's open subtree: strictly kind == "agent" only.
    needle = clean_sid.lower()
    frontier = [actor.session_id]
    seen = {actor.session_id}
    total_scanned = 0
    matches: list[tuple[Mapping[str, Any], dict[str, Any], str | None, str | None]] = []
    for _level in range(6):
        if not frontier or total_scanned >= MAX_TREE_NODES:
            break
        ph = ",".join("?" for _ in frontier)
        rows = await port.db.fetchall(
            f"SELECT * FROM {port.s} "
            f"WHERE parent_session_id IN ({ph}) "
            "AND tenant_id=? AND principal_id=? AND lifecycle NOT IN ('closing','closed') "
            "ORDER BY CASE WHEN execution_state IN ('running','queued') OR wake_pending_count>0 THEN 0 ELSE 1 END, "
            "created_at DESC, session_id DESC",
            (*frontier, actor.tenant_id, actor.principal_id),
        )
        next_frontier: list[str] = []
        for row in rows:
            rsid = str(row["session_id"])
            if rsid in seen:
                continue
            seen.add(rsid)
            total_scanned += 1
            next_frontier.append(rsid)
            cfg = _parse_cfg(row)
            kind, name, definition, _note, _depth = _node_metadata(str(row["session_kind"]), cfg)
            if kind == "agent":
                if (definition and definition.lower() == needle) or (name and name.lower() == needle):
                    matches.append((row, cfg, name, definition))
            if total_scanned >= MAX_TREE_NODES:
                break
        frontier = next_frontier

    if not matches:
        raise RuntimeRequestError("not_found", f"sub_session '{clean_sid}' not found in current subtree")

    if len(matches) == 1:
        row, cfg, _name, _definition = matches[0]
        target = TargetRef(loop.store.store_id, str(row["session_id"]))
        session = await port.authorize(port.db, target, actor)
        return actor, target, session, cfg

    # Multiple matches: narrow to active (running / queued / waking / waiting_continuation).
    cand_sids = [str(m[0]["session_id"]) for m in matches]
    ph = ",".join("?" for _ in cand_sids)
    waiting_rows = await port.db.fetchall(
        f"SELECT DISTINCT session_id FROM {port.q} "
        f"WHERE session_id IN ({ph}) AND status='waiting_continuation' AND terminal_status IS NULL",
        tuple(cand_sids),
    )
    waiting_set = {str(r["session_id"]) for r in waiting_rows}
    active_matches = [
        m for m in matches
        if str(m[0]["lifecycle"]) == "open"
        and (
            str(m[0]["execution_state"]) in ("running", "queued")
            or int(m[0]["wake_pending_count"]) > 0
            or str(m[0]["session_id"]) in waiting_set
        )
    ]
    if len(active_matches) == 1:
        row, cfg, _name, _definition = active_matches[0]
        target = TargetRef(loop.store.store_id, str(row["session_id"]))
        session = await port.authorize(port.db, target, actor)
        return actor, target, session, cfg

    pool = active_matches if len(active_matches) >= 2 else matches
    cand_desc = ", ".join(
        f"{m[0]['session_id']}(name={m[2] or '?'}, def={m[3] or '?'}, state={m[0]['execution_state']})"
        for m in pool[:6]
    )
    raise RuntimeRequestError(
        "ambiguous_target",
        f"multiple agent sessions match '{clean_sid}': {cand_desc}; pass an exact session_id",
    )


async def create(
    loop,
    spec=None,
    task="",
    *,
    on_created=None,
    max_active_children: int | None = None,
    definition: str | None = None,
    definition_lookup=None,
    definition_overrides: Mapping[str, Any] | None = None,
    base_descriptor=None,
    default_subscriptions: Sequence[Mapping[str, Any]] | None = None,
):
    from power_loop.core.agent_context import get_effective_tools

    from .definition_lookup import (
        DefinitionLookupContext,
        invoke_definition_lookup,
        merge_resolved_definition,
        resolve_definition_lookup,
    )
    from .execution_roles import (
        agent_depth_from_facts,
        max_agent_depth_from_config,
        require_orchestration,
        role_tools,
    )
    from .spec import _child_config

    await require_orchestration(loop, "subagent")
    host = getattr(loop, "_host_command", None)
    if host is not None:
        if host["next_child"] >= 1000:
            from power_loop.agent.runtime_types import CapacityError
            raise CapacityError()
        host["next_child"] += 1
    binding, actor = await tool_actor(loop)
    parent = TargetRef(loop.store.store_id, actor.session_id)
    parent_ctx = loop._runtime_worker_context
    parent_descriptor = parent_ctx.descriptor
    parent_cfg = plain(parent_descriptor.config)
    parent_agent_depth = agent_depth_from_facts(parent_ctx.parent_session_id, parent_cfg)
    max_agent_depth = max_agent_depth_from_config(parent_cfg)
    child_agent_depth = parent_agent_depth + 1
    if child_agent_depth > max_agent_depth:
        raise ValueError("execution_role_forbids_subagent")

    parent_cap = normalize_max_active_children(parent_cfg.get("max_active_children"))
    arg_cap = normalize_max_active_children(max_active_children)
    eff_max_children: int | None
    if parent_cap is not None and arg_cap is not None:
        eff_max_children = min(parent_cap, arg_cap)
    else:
        eff_max_children = parent_cap if parent_cap is not None else arg_cap
    if eff_max_children is not None:
        deterministic_sid = "ses_" + sha256_canonical([
            "child", parent.store_id, parent.session_id, actor.call_ref.to_dict(), actor.tool_call_id,
        ])[:56]
        active_count = await count_active_direct_children(
            loop._runtime_worker.inputs, parent.session_id, exclude_session_id=deterministic_sid,
        )
        if active_count >= eff_max_children:
            raise RuntimeRequestError(
                "capacity_exceeded",
                f"active direct child agent limit reached ({active_count}/{eff_max_children}); "
                "wait for a child to finish or close one via spawn_agent(action='close')",
            )

    clean_def = definition.strip() if isinstance(definition, str) and definition.strip() else None
    resolved_def: Any = None
    resolved_def_aliases: list[str] = []
    if clean_def is not None:
        lookup = resolve_definition_lookup(loop, definition_lookup)
        resolved = await invoke_definition_lookup(
            lookup,
            DefinitionLookupContext(
                definition=clean_def,
                loop=loop,
                parent_descriptor=parent_descriptor,
                parent_session_id=parent.session_id,
                child_agent_depth=child_agent_depth,
                max_agent_depth=max_agent_depth,
            ),
        )
        resolved_def = resolved
        alias_set: set[str] = {clean_def}
        if isinstance(resolved.name, str) and resolved.name.strip():
            alias_set.add(resolved.name.strip())
        for a in getattr(resolved, "aliases", ()) or ():
            if isinstance(a, str) and a.strip():
                alias_set.add(a.strip())
        resolved_def_aliases = sorted(alias_set)
        if spec is None:
            spec = merge_resolved_definition(
                resolved,
                definition_name=clean_def,
                **(dict(definition_overrides) if definition_overrides else {}),
            )
        if base_descriptor is None and resolved.descriptor is not None:
            base_descriptor = resolved.descriptor

    if spec is None:
        raise RuntimeRequestError("invalid_options", "AgentSpec or definition is required")

    names = list(loop.tool_registry.names()) if loop.tool_registry else []
    effective = get_effective_tools()
    allowed = [name for name in names if effective is None or name in effective]
    if spec.tools is not None:
        if spec.independent_tools:
            allowed = list(spec.tools)
        else:
            missing = set(spec.tools) - set(allowed)
            if missing:
                raise RuntimeRequestError("forbidden", "child tools exceed the current tool grant")
            allowed = list(spec.tools)
    allowed = role_tools(
        allowed,
        "subagent",
        registry=loop.tool_registry,
        agent_depth=child_agent_depth,
        max_agent_depth=max_agent_depth,
    )

    # Enforce parent skills allowlist unless a resolved definition explicitly granted independent skills.
    raw_parent_skills = parent_cfg.get("skills")
    if raw_parent_skills is None and isinstance(parent_cfg.get("child_spec"), Mapping):
        raw_parent_skills = parent_cfg["child_spec"].get("skills")
    parent_allowed_skills: set[str] | None = (
        {s.strip() for s in raw_parent_skills if isinstance(s, str) and s.strip()}
        if isinstance(raw_parent_skills, (list, tuple))
        else None
    )
    skills_independent = bool(
        resolved_def is not None
        and getattr(resolved_def, "independent_tools", False)
        and getattr(resolved_def, "skills", None) is not None
    )
    eff_skills: list[str] | None = list(spec.skills) if spec.skills is not None else None
    if not skills_independent and parent_allowed_skills is not None:
        if eff_skills is not None:
            extra_skills = sorted(set(eff_skills) - parent_allowed_skills)
            if extra_skills:
                raise RuntimeRequestError(
                    "forbidden",
                    f"child skills exceed the current skill grant: {extra_skills}",
                )
        else:
            eff_skills = sorted(parent_allowed_skills)
    if eff_skills != spec.skills:
        spec = replace(spec, skills=eff_skills)
    config = _child_config(spec, loop)
    if base_descriptor is not None:
        if getattr(base_descriptor, "kind", None) != "agent":
            raise RuntimeRequestError(
                "invalid_options",
                "resolved definition descriptor must have kind='agent'",
            )
        template_descriptor = base_descriptor
        template_cfg = plain(base_descriptor.config)
        opt_fields = {
            "model": spec.model if spec.model is not None else template_cfg.get("model"),
            "temperature": config.temperature,
            "max_tokens": spec.max_tokens if spec.max_tokens is not None else template_cfg.get("max_tokens"),
            "max_rounds": config.max_rounds,
            "max_tokens_per_run": config.max_tokens_per_run,
            "system_prompt": config.system_prompt,
            "response_format": config.response_format,
            "reason": spec.reason,
        }
    else:
        template_descriptor = parent_descriptor
        template_cfg = parent_cfg
        opt_fields = {
            name: getattr(config, name)
            for name in (
                "model", "temperature", "max_tokens", "max_rounds", "max_tokens_per_run",
                "system_prompt", "response_format", "reason",
            )
        }
    options = RequestOptions(tools=tuple(allowed), **opt_fields)
    child_spec_dict = asdict(spec)
    # Design 290 P0-5: strip wall-clock TTL subscriptions from child_spec so creation_identity_hash stays stable on retry.
    child_spec_dict["subscriptions"] = None
    child_config = {
        **template_cfg,
        "agent_depth": child_agent_depth,
        "max_agent_depth": max_agent_depth,
        "child_spec": child_spec_dict,
        "child_options": plain(options),
    }
    if eff_skills is not None:
        child_config["skills"] = eff_skills
    elif base_descriptor is None:
        child_config.pop("skills", None)
    if base_descriptor is not None:
        if "max_active_children" not in template_cfg and eff_max_children is not None:
            child_config["max_active_children"] = eff_max_children
    elif eff_max_children is not None:
        child_config["max_active_children"] = eff_max_children

    # Design 290 P0-3: persist authoritative specialist_definition & aliases (never inherit parent's).
    if clean_def is not None:
        all_aliases = set(resolved_def_aliases)
        if base_descriptor is not None:
            tpl_aliases = template_cfg.get("specialist_definition_aliases")
            if isinstance(tpl_aliases, (list, tuple)):
                for a in tpl_aliases:
                    if isinstance(a, str) and a.strip():
                        all_aliases.add(a.strip())
            if isinstance(template_cfg.get("specialist_definition"), str) and template_cfg["specialist_definition"].strip():
                all_aliases.add(template_cfg["specialist_definition"].strip())
        child_config["specialist_definition"] = clean_def
        child_config["specialist_definition_aliases"] = sorted(all_aliases)
    else:
        child_config.pop("specialist_definition", None)
        child_config.pop("specialist_definition_aliases", None)
        child_config.pop("definition", None)

    # Design 290 P0-5 & P1-6: NEVER embed event_subscriptions into the raw descriptor hashed by creation_identity_hash;
    # explicit subscribe (including 'none' / [] -> spec.subscriptions == []) suppresses default_subscriptions.
    child_config.pop("event_subscriptions", None)
    extra_subs = [dict(s) for s in spec.subscriptions] if spec.subscriptions else None
    default_subs = (
        [dict(s) for s in default_subscriptions]
        if (spec.subscriptions is None and default_subscriptions)
        else None
    )
    descriptor = replace(template_descriptor, config=child_config)
    effective_subs_out: list[dict[str, Any]] = []
    target, start, receipt = await loop._runtime_worker.inputs.create_child(
        descriptor,
        parent=parent,
        actor=actor,
        call_ref=actor.call_ref,
        tool_call_id=actor.tool_call_id,
        body=task,
        cancel_propagation=(
            "independent" if spec.lifecycle == SubagentLifecycle.DETACHED.value else "linked"
        ),
        require_assistant_call=host is None,
        extra_subscriptions=extra_subs,
        default_subscriptions=default_subs,
        _effective_subscriptions_out=effective_subs_out,
    )
    if on_created is not None:
        on_created(target, int(config.max_rounds))
    client = loop._runtime_worker.runtime.client
    await client._notify(target, start.message_id, start, ["work", "activation"])
    if client.wake_transport is not None:
        try:
            await client.wake_transport.publish_wake(target.session_id)
        except Exception:
            log.warning("wake_transport publish_wake failed for %s", target.session_id, exc_info=True)
    if receipt.newly_accepted and effective_subs_out and descriptor.kind == "agent":
        try:
            from .event_subscriptions import emit_subtree_event

            await emit_subtree_event(
                loop._runtime_worker,
                store_id=parent.store_id,
                tenant_id=actor.tenant_id,
                principal_id=actor.principal_id,
                source_sid=target.session_id,
                source_parent_sid=parent.session_id,
                source_depth=child_agent_depth,
                source_name=spec.name,
                source_definition=clean_def,
                source_definition_aliases=child_config.get("specialist_definition_aliases"),
                source_host_context=plain(descriptor.host_context) if descriptor.host_context else {},
                source_start_input_id=start.message_id,
                subscriptions=effective_subs_out,
                event_type="spawned",
                send_index=None,
                task_preview=(spec.note or str(task or ""))[:160],
            )
        except Exception:
            log.warning("subtree_event: spawned emission failed for %s", target.session_id, exc_info=True)
    receipt_out = {
        "target_ref": plain(target),
        "input_ref": plain(start),
        "session_id": target.session_id,
        "run_id": start.message_id,
        "agent_depth": child_agent_depth,
        "status": "accepted",
        "newly_accepted": receipt.newly_accepted,
        "mode": "create",
    }
    if spec.auto_close:
        receipt_out["auto_close"] = True
    if spec.note and spec.note.strip():
        receipt_out["note"] = spec.note.strip()
    return receipt_out


async def list_children(
    loop, *, include_closed: bool = False, limit: int | None = 50,
) -> dict[str, Any]:
    from .execution_roles import require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    port = loop._runtime_worker.inputs
    eff_limit = parse_strict_int(limit, name="limit", default=50, minimum=1, maximum=100, clamp_max=True)
    closed_clause = "" if include_closed else "AND s.lifecycle<>'closed' "
    rows = await port.db.fetchall(
        "SELECT s.session_id,s.lifecycle,s.execution_state,s.send_index,s.descriptor_json,"
        "s.result_route_json,s.cancel_reason,s.created_at,s.updated_at,s.wake_pending_count,"
        "EXISTS("
        f"  SELECT 1 FROM {port.q} q "
        "  WHERE q.session_id=s.session_id "
        "    AND q.status='waiting_continuation' "
        "    AND q.terminal_status IS NULL"
        ") AS awaiting_continuation "
        f"FROM {port.s} s "
        "WHERE s.parent_session_id=? AND s.session_kind='agent' "
        "AND s.tenant_id=? AND s.principal_id=? "
        f"{closed_clause}"
        "ORDER BY s.created_at DESC, s.session_id DESC LIMIT ?",
        (actor.session_id, actor.tenant_id, actor.principal_id, eff_limit),
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        cfg = json.loads(row["descriptor_json"]).get("config") or {}
        if "workflow_node" in cfg:
            continue
        name, note, depth = _child_metadata(cfg)
        raw_child_spec = cfg.get("child_spec")
        child_spec: Mapping[str, Any] = raw_child_spec if isinstance(raw_child_spec, Mapping) else {}
        item_dict: dict[str, Any] = {
            "session_id": str(row["session_id"]),
            "name": name,
            "note": note,
            "agent_depth": depth,
            "lifecycle": str(row["lifecycle"]),
            "execution_state": str(row["execution_state"]),
            "awaiting_continuation": bool(row["awaiting_continuation"]),
            "wake_pending_count": int(row["wake_pending_count"]),
            "send_index": int(row["send_index"]),
            "cancel_reason": row["cancel_reason"],
            "created_at": int(row["created_at"]),
            "updated_at": int(row["updated_at"]),
        }
        if child_spec.get("auto_close") is True:
            item_dict["auto_close"] = True
        raw_route = row.get("result_route_json")
        if raw_route:
            try:
                parsed_route = json.loads(raw_route)
                if isinstance(parsed_route, dict):
                    rq = parsed_route.get("rewake_quota")
                    if isinstance(rq, int) and not isinstance(rq, bool) and rq > 0:
                        item_dict["rewake_remaining"] = rq
            except Exception:
                pass
        from .event_subscriptions import summarize_active_subscriptions

        active_subs = summarize_active_subscriptions(cfg.get("event_subscriptions"))
        if active_subs:
            item_dict["subscriptions"] = active_subs
        items.append(item_dict)
    return {
        "action": "list",
        "parent_session_id": actor.session_id,
        "count": len(items),
        "children": items,
    }


async def _batch_count_active_children(
    port, parent_sids: list[str],
) -> dict[str, int]:
    """Batch-count active open direct children for each parent_sid (single indexed query)."""
    clean = list(dict.fromkeys(s for s in parent_sids if s))
    if not clean:
        return {}
    ph = ",".join("?" for _ in clean)
    rows = await port.db.fetchall(
        f"SELECT c.parent_session_id, COUNT(*) AS cnt FROM {port.s} c "
        f"WHERE c.parent_session_id IN ({ph}) AND c.lifecycle='open' "
        "AND ("
        "  c.execution_state IN ('queued','running') "
        "  OR c.wake_pending_count>0 "
        "  OR EXISTS ("
        f"    SELECT 1 FROM {port.q} q "
        "    WHERE q.session_id=c.session_id "
        "      AND q.status='waiting_continuation' "
        "      AND q.terminal_status IS NULL"
        "  )"
        ") GROUP BY c.parent_session_id",
        tuple(clean),
    )
    return {str(r["parent_session_id"]): int(r["cnt"]) for r in rows}


async def _batch_load_node_signals(
    loop,
    port,
    rows_by_sid: Mapping[str, Mapping[str, Any]],
    cfgs_by_sid: Mapping[str, dict[str, Any]],
    routes_by_sid: Mapping[str, dict[str, Any]],
    kinds_by_sid: Mapping[str, str],
) -> tuple[
    set[str],
    dict[str, str],
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, int],
    dict[str, int],
    dict[str, str],
]:
    """Batch-load waiting_continuation, latest send terminal status, todo_brief + raw todo,
    timer counts (total & blocking non-after_delivery), last_action, and max user seq in <=4 indexed queries.
    """
    all_sids = list(rows_by_sid.keys())
    if not all_sids:
        return set(), {}, {}, {}, {}, {}, {}

    ph_all = ",".join("?" for _ in all_sids)

    # Query 2a: waiting_continuation flags
    wt_rows = await port.db.fetchall(
        f"SELECT DISTINCT session_id FROM {port.q} "
        f"WHERE session_id IN ({ph_all}) AND status='waiting_continuation' AND terminal_status IS NULL",
        tuple(all_sids),
    )
    waiting_sids = {str(r["session_id"]) for r in wt_rows}

    # Query 2b: latest send terminal_status (only idle nodes with send_index >= 1)
    idle_sent_sids = [
        sid for sid, row in rows_by_sid.items()
        if str(row["execution_state"]) == "idle"
        and int(row["send_index"]) >= 1
        and sid not in waiting_sids
    ]
    latest_term_by_sid: dict[str, str] = {}
    if idle_sent_sids:
        ph_idle = ",".join("?" for _ in idle_sent_sids)
        term_rows = await port.db.fetchall(
            f"SELECT id, session_id, delivered_send_index, terminal_status FROM {port.q} "
            f"WHERE session_id IN ({ph_idle}) AND delivered_send_index IS NOT NULL "
            "AND terminal_status IS NOT NULL ORDER BY id ASC",
            tuple(idle_sent_sids),
        )
        for tr in term_rows:
            tsid = str(tr["session_id"])
            expected_si = int(rows_by_sid[tsid]["send_index"])
            if int(tr["delivered_send_index"]) == expected_si:
                latest_term_by_sid[tsid] = str(tr["terminal_status"])

    # Query 3a: todo_brief + raw todo JSON (avoids re-querying in child_status)
    todo_rows = await port.db.fetchall(
        f"SELECT session_id, value_json FROM {loop.store.t.session_runtime_state} "
        f"WHERE state_key='todo' AND session_id IN ({ph_all})",
        tuple(all_sids),
    )
    todo_by_sid: dict[str, dict[str, Any]] = {}
    raw_todo_by_sid: dict[str, Any] = {}
    for tr in todo_rows:
        tsid = str(tr["session_id"])
        raw_todo_by_sid[tsid] = tr["value_json"]
        brief = _parse_todo_brief(tr["value_json"])
        if brief is not None:
            todo_by_sid[tsid] = brief

    # Query 3b: batched armed/firing timers (separating total active vs continuation-blocking non-after_delivery)
    timer_sids = [
        sid for sid, route in routes_by_sid.items()
        if route.get("has_timers")
    ]
    timer_counts: dict[str, int] = {}
    blocking_timer_counts: dict[str, int] = {}
    if timer_sids:
        ph_tm = ",".join("?" for _ in timer_sids)
        tm_rows = await port.db.fetchall(
            f"SELECT session_id, value_json FROM {loop.store.t.session_runtime_state} "
            f"WHERE session_id IN ({ph_tm}) AND {loop.store._timer_key_prefix_sql()} "
            f"AND {loop.store._timer_json_field('status')} IN ('armed','firing')",
            tuple(timer_sids),
        )
        for tr in tm_rows:
            tsid = str(tr["session_id"])
            timer_counts[tsid] = timer_counts.get(tsid, 0) + 1
            try:
                tval = json.loads(tr["value_json"])
            except Exception:
                tval = {}
            if not (isinstance(tval, Mapping) and tval.get("after_delivery")):
                blocking_timer_counts[tsid] = blocking_timer_counts.get(tsid, 0) + 1

    # Query 4a: latest assistant/tool action (only agent / workflow_node sessions)
    msg_sids = [
        sid for sid, kind in kinds_by_sid.items()
        if kind in ("agent", "workflow_node")
    ]
    last_action_by_sid: dict[str, str] = {}
    if msg_sids:
        ph_msg = ",".join("?" for _ in msg_sids)
        act_rows = await port.db.fetchall(
            "SELECT m.session_id, m.seq, m.role, m.name, m.content, m.tool_calls_json "
            f"FROM {loop.store.t.messages} m "
            "JOIN ("
            "  SELECT session_id, MAX(seq) AS max_seq "
            f"  FROM {loop.store.t.messages} "
            f"  WHERE session_id IN ({ph_msg}) AND state='active' AND role IN ('assistant','tool') "
            "  GROUP BY session_id"
            ") latest ON m.session_id = latest.session_id AND m.seq = latest.max_seq",
            tuple(msg_sids),
        )
        for ar in act_rows:
            summary = _format_message_action(ar)
            if summary:
                last_action_by_sid[str(ar["session_id"])] = summary

    # Synthesize last_action for background nodes directly from config (0 extra SQL)
    for sid, kind in kinds_by_sid.items():
        if kind == "background":
            bg_act = _synthesize_background_action(cfgs_by_sid[sid])
            if bg_act:
                last_action_by_sid[sid] = bg_act

    return (
        waiting_sids,
        latest_term_by_sid,
        todo_by_sid,
        raw_todo_by_sid,
        timer_counts,
        blocking_timer_counts,
        last_action_by_sid,
    )


def _matches_state_filter(phase_state: str, state_filter: str) -> bool:
    if state_filter == "all":
        return True
    if state_filter == "active":
        return phase_state in _ACTIVE_PHASE_STATES
    if state_filter == "running":
        return phase_state in ("running", "queued")
    if state_filter == "waiting":
        return phase_state in _WAITING_PHASE_STATES
    if state_filter == "failed":
        return phase_state in _FAILED_PHASE_STATES
    return True


def _json_len(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


async def child_tree(
    loop,
    sub_session: str | None = None,
    *,
    max_depth: int | None = 4,
    state_filter: str = "all",
    include_closed: bool = False,
    max_chars: int | None = 6000,
) -> dict[str, Any]:
    """Return the hierarchical execution tree rooted at ``sub_session`` (or caller session)."""
    if not isinstance(include_closed, bool):
        raise RuntimeRequestError("invalid_options", "include_closed must be a boolean")
    eff_depth = parse_strict_int(max_depth, name="max_depth", default=4, minimum=1, maximum=6, clamp_max=True)
    sf = str(state_filter or "all").strip().lower()
    if sf not in _VALID_STATE_FILTERS:
        raise RuntimeRequestError(
            "invalid_options",
            f"state_filter must be one of {', '.join(sorted(_VALID_STATE_FILTERS))}",
        )
    eff_max_chars = _effective_max_chars(loop, max_chars, default=6000, cap=16000)

    actor, root_target, root_row, root_cfg = await _resolve_subtree_target(
        loop, sub_session, allow_self=True,
    )
    port = loop._runtime_worker.inputs
    root_sid = root_target.session_id

    # Query 1: layered BFS using idx_sessions_parent (active rows prioritized before idle)
    closed_clause = "" if include_closed else "AND lifecycle NOT IN ('closing','closed') "
    rows_by_sid: dict[str, Mapping[str, Any]] = {root_sid: root_row}
    cfgs_by_sid: dict[str, dict[str, Any]] = {root_sid: root_cfg}
    routes_by_sid: dict[str, dict[str, Any]] = {root_sid: _parse_route(root_row)}
    root_kind, _rn, _rd, _rnote, _rdepth = _node_metadata(
        str(root_row["session_kind"]), root_cfg, is_root=(root_row["parent_session_id"] is None),
    )
    kinds_by_sid: dict[str, str] = {root_sid: root_kind}
    children_map: dict[str, list[str]] = {root_sid: []}
    rel_depth_by_sid: dict[str, int] = {root_sid: 0}

    frontier = [root_sid]
    tree_capped = False
    descendant_count = 0
    for level in range(1, eff_depth + 1):
        if not frontier:
            break
        if descendant_count >= MAX_TREE_NODES:
            ph = ",".join("?" for _ in frontier)
            more_row = await port.db.fetchone(
                f"SELECT 1 AS present FROM {port.s} "
                f"WHERE parent_session_id IN ({ph}) AND tenant_id=? AND principal_id=? "
                f"{closed_clause} LIMIT 1",
                (*frontier, actor.tenant_id, actor.principal_id),
            )
            if more_row is not None:
                tree_capped = True
            break
        ph = ",".join("?" for _ in frontier)
        rows = await port.db.fetchall(
            f"SELECT * FROM {port.s} "
            f"WHERE parent_session_id IN ({ph}) "
            "AND tenant_id=? AND principal_id=? "
            f"{closed_clause}"
            "ORDER BY CASE WHEN execution_state IN ('running','queued') OR wake_pending_count>0 THEN 0 ELSE 1 END, "
            "created_at ASC, session_id ASC",
            (*frontier, actor.tenant_id, actor.principal_id),
        )
        next_frontier: list[str] = []
        for row in rows:
            sid = str(row["session_id"])
            if sid in rows_by_sid:
                continue
            if descendant_count >= MAX_TREE_NODES:
                tree_capped = True
                break
            descendant_count += 1
            rows_by_sid[sid] = row
            cfg = _parse_cfg(row)
            cfgs_by_sid[sid] = cfg
            routes_by_sid[sid] = _parse_route(row)
            kind, _n, _d, _nt, _dp = _node_metadata(str(row["session_kind"]), cfg)
            kinds_by_sid[sid] = kind
            psid = str(row["parent_session_id"])
            children_map.setdefault(psid, []).append(sid)
            children_map.setdefault(sid, [])
            rel_depth_by_sid[sid] = level
            next_frontier.append(sid)
        frontier = next_frontier

    # Queries 2-4: batched signals for all loaded nodes
    signal_sids = list(rows_by_sid.keys())
    sig_rows = {sid: rows_by_sid[sid] for sid in signal_sids}
    (
        waiting_sids,
        latest_term_by_sid,
        todo_by_sid,
        _raw_todo_by_sid,
        timer_counts,
        blocking_timer_counts,
        last_action_by_sid,
    ) = await _batch_load_node_signals(
        loop, port, sig_rows, cfgs_by_sid, routes_by_sid, kinds_by_sid,
    )

    # For waiting nodes on the max_depth frontier (or when tree_capped), count unloaded active children
    boundary_waiting_sids = [
        sid for sid in waiting_sids
        if rel_depth_by_sid.get(sid, 0) >= eff_depth or tree_capped
    ]
    unloaded_active_children = await _batch_count_active_children(port, boundary_waiting_sids)

    # Bottom-up pass: compute active child counts and phase_state (children before parents)
    phase_by_sid: dict[str, str] = {}
    active_children_by_sid: dict[str, int] = {}
    order_bottom_up = sorted(rows_by_sid.keys(), key=lambda s: rel_depth_by_sid[s], reverse=True)
    for sid in order_bottom_up:
        row = rows_by_sid[sid]
        kids = children_map.get(sid, [])
        loaded_active = sum(1 for k in kids if phase_by_sid.get(k) in _ACTIVE_PHASE_STATES)
        active_kid_cnt = max(loaded_active, unloaded_active_children.get(sid, 0))
        active_children_by_sid[sid] = active_kid_cnt
        route = routes_by_sid[sid]
        phase_by_sid[sid] = _derive_phase_state(
            lifecycle=str(row["lifecycle"]),
            execution_state=str(row["execution_state"]),
            wake_pending_count=int(row["wake_pending_count"]),
            awaiting_continuation=(sid in waiting_sids),
            active_child_count=active_kid_cnt,
            active_timer_count=blocking_timer_counts.get(sid, 0),
            route=route,
            send_index=int(row["send_index"]),
            latest_terminal_status=latest_term_by_sid.get(sid),
            cancel_reason=row["cancel_reason"],
        )

    # Synthesize last_action for workflow_driver nodes from loaded workflow_node children (0 extra SQL)
    for sid, kind in kinds_by_sid.items():
        if kind == "workflow":
            kids = children_map.get(sid, [])
            running_names: list[str] = []
            done_cnt = 0
            for k in kids:
                _kk, kn, _kd, _knt, _kdp = _node_metadata(str(rows_by_sid[k]["session_kind"]), cfgs_by_sid[k])
                kp = phase_by_sid.get(k, "idle")
                if kp in _ACTIVE_PHASE_STATES:
                    running_names.append(kn or k)
                elif kp == "completed":
                    done_cnt += 1
            if running_names:
                last_action_by_sid[sid] = _single_line(
                    f"running nodes: {', '.join(running_names[:4])}"
                    + (f" (+{len(running_names) - 4})" if len(running_names) > 4 else ""),
                    140,
                )
            elif kids:
                last_action_by_sid[sid] = f"nodes completed {done_cnt}/{len(kids)}"

    def _build_node(sid: str) -> dict[str, Any] | None:
        row = rows_by_sid[sid]
        cfg = cfgs_by_sid[sid]
        kind, name, definition, note, depth = _node_metadata(
            str(row["session_kind"]), cfg, is_root=(row["parent_session_id"] is None),
        )
        phase = phase_by_sid[sid]
        built_kids: list[dict[str, Any]] = []
        for ksid in children_map.get(sid, []):
            child_node = _build_node(ksid)
            if child_node is not None:
                built_kids.append(child_node)

        if sid != root_sid and not _matches_state_filter(phase, sf) and not built_kids:
            return None

        node: dict[str, Any] = {
            "session_id": sid,
            "kind": kind,
            "name": name,
            "agent_depth": depth,
            "phase_state": phase,
            "lifecycle": str(row["lifecycle"]),
            "execution_state": str(row["execution_state"]),
            "send_index": int(row["send_index"]),
            "latest_seq": max(0, int(row["next_seq"]) - 1),
            "updated_at": int(row["updated_at"]),
        }
        if definition:
            node["definition"] = definition
        if kind == "agent":
            raw_cs = cfg.get("child_spec")
            _cs: Mapping[str, Any] = raw_cs if isinstance(raw_cs, Mapping) else {}
            if _cs.get("auto_close") is True:
                node["auto_close"] = True
            _nrq = routes_by_sid[sid].get("rewake_quota")
            if isinstance(_nrq, int) and not isinstance(_nrq, bool) and _nrq > 0:
                node["rewake_remaining"] = _nrq
            from .event_subscriptions import summarize_active_subscriptions

            node_subs = summarize_active_subscriptions(cfg.get("event_subscriptions"))
            if node_subs:
                node["subscriptions"] = node_subs
        if note:
            node["note"] = _single_line(_redact_text(note), 120)
        if sid in waiting_sids:
            node["awaiting_continuation"] = True
        if timer_counts.get(sid, 0) > 0:
            node["active_timers"] = timer_counts[sid]
        if sid in todo_by_sid:
            node["todo_brief"] = dict(todo_by_sid[sid])
        if sid in last_action_by_sid:
            node["last_action"] = last_action_by_sid[sid]
        if built_kids:
            node["children"] = built_kids
        return node

    tree_children: list[dict[str, Any]] = []
    for ksid in children_map.get(root_sid, []):
        cn = _build_node(ksid)
        if cn is not None:
            tree_children.append(cn)

    # Summary counts across included descendants
    by_phase: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    total_nodes = 0

    def _tally(nodes: list[dict[str, Any]]) -> None:
        nonlocal total_nodes
        for n in nodes:
            total_nodes += 1
            ps = str(n["phase_state"])
            kd = str(n["kind"])
            by_phase[ps] = by_phase.get(ps, 0) + 1
            by_kind[kd] = by_kind.get(kd, 0) + 1
            if "children" in n:
                _tally(n["children"])

    _tally(tree_children)

    out: dict[str, Any] = {
        "action": "tree",
        "root_session_id": root_sid,
        "state_filter": sf,
        "max_depth": eff_depth,
        "summary": {
            "total_nodes": total_nodes,
            "by_phase": by_phase,
            "by_kind": by_kind,
        },
        "children": tree_children,
    }
    if root_sid != actor.session_id:
        out["root"] = {
            "session_id": root_sid,
            "kind": kinds_by_sid[root_sid],
            "name": _node_metadata(str(root_row["session_kind"]), root_cfg)[1],
            "phase_state": phase_by_sid[root_sid],
        }
    if tree_capped:
        out["tree_capped"] = True

    # Deterministic progressive shrinking to fit eff_max_chars
    def _walk(nodes: list[dict[str, Any]], fn) -> None:
        for n in nodes:
            fn(n)
            if "children" in n:
                _walk(n["children"], fn)

    if _json_len(out) > eff_max_chars:
        out["truncated"] = True
        _walk(tree_children, lambda n: n.__setitem__("last_action", _single_line(n["last_action"], 60)) if "last_action" in n else None)

    if _json_len(out) > eff_max_chars:
        def _shrink_todo(n: dict[str, Any]) -> None:
            tb = n.get("todo_brief")
            if isinstance(tb, dict) and "current" in tb:
                tb["current"] = _single_line(tb["current"], 36)
            if "note" in n:
                n["note"] = _single_line(n["note"], 60)

        _walk(tree_children, _shrink_todo)

    if _json_len(out) > eff_max_chars:
        omitted_bg = 0

        def _collapse_bg(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
            nonlocal omitted_bg
            kept: list[dict[str, Any]] = []
            for n in nodes:
                if n.get("kind") == "background" and n.get("phase_state") not in _ACTIVE_PHASE_STATES and not n.get("children"):
                    omitted_bg += 1
                    continue
                if "children" in n:
                    n["children"] = _collapse_bg(n["children"])
                    if not n["children"]:
                        n.pop("children", None)
                kept.append(n)
            return kept

        out["children"] = _collapse_bg(tree_children)
        if omitted_bg:
            out["omitted_background"] = omitted_bg

    if _json_len(out) > eff_max_chars:
        def _skeleton(n: dict[str, Any]) -> None:
            for k in ("last_action", "todo_brief", "note", "updated_at", "latest_seq", "lifecycle", "execution_state"):
                n.pop(k, None)

        _walk(out["children"], _skeleton)

    # Trim deepest leaves first so a 1-child deep stack (L0 -> L1 -> many L2) keeps L1 + active nodes
    def _pop_deepest_leaf(nodes: list[dict[str, Any]]) -> bool:
        if not nodes:
            return False
        best_depth = -1
        best_parent_list: list[dict[str, Any]] | None = None
        best_idx = -1

        def _scan(lst: list[dict[str, Any]], depth: int) -> None:
            nonlocal best_depth, best_parent_list, best_idx
            for idx, node in enumerate(lst):
                kids = node.get("children")
                if kids:
                    _scan(kids, depth + 1)
                else:
                    # Prefer dropping inactive leaves at the greatest depth first
                    score = depth * 2 + (0 if node.get("phase_state") in _ACTIVE_PHASE_STATES else 1)
                    if score >= best_depth:
                        best_depth = score
                        best_parent_list = lst
                        best_idx = idx

        _scan(nodes, 0)
        if best_parent_list is None or best_idx < 0:
            return False
        best_parent_list.pop(best_idx)
        # Clean empty children arrays
        def _prune_empty(lst: list[dict[str, Any]]) -> None:
            for node in lst:
                kids = node.get("children")
                if kids is not None:
                    _prune_empty(kids)
                    if not kids:
                        node.pop("children", None)
        _prune_empty(nodes)
        return True

    while _json_len(out) > eff_max_chars and _pop_deepest_leaf(out["children"]):
        out["omitted_nodes"] = int(out.get("omitted_nodes", 0)) + 1

    return out


async def child_status(
    loop,
    sid: str,
    *,
    include: list[str] | tuple[str, ...] | None = None,
    recent_messages: int | None = 5,
    max_chars: int | None = 5000,
) -> dict[str, Any]:
    if include is not None:
        if not isinstance(include, (list, tuple)) or any(not isinstance(x, str) for x in include):
            raise RuntimeRequestError("invalid_options", "include must be a list of section names")
        eff_include = {x.strip().lower() for x in include if x.strip()}
        invalid = eff_include - _VALID_STATUS_INCLUDES
        if invalid:
            raise RuntimeRequestError(
                "invalid_options",
                f"invalid include section(s): {', '.join(sorted(invalid))}",
            )
    else:
        eff_include = set(_VALID_STATUS_INCLUDES)

    eff_recent = parse_strict_int(
        recent_messages, name="recent_messages", default=5, minimum=0, maximum=20, clamp_max=True,
    )
    eff_max_chars = _effective_max_chars(loop, max_chars, default=5000, cap=16000)

    actor, target, row, cfg = await _resolve_subtree_target(loop, sid, allow_self=False)
    port = loop._runtime_worker.inputs
    kind, name, definition, note, depth = _node_metadata(str(row["session_kind"]), cfg)
    route = _parse_route(row)
    send_index = int(row["send_index"])

    # Exact active_subtasks count (no LIMIT 64 starvation!) + active-first direct children snapshot
    active_counts_top = await _batch_count_active_children(port, [target.session_id])
    exact_active_subtasks = active_counts_top.get(target.session_id, 0)
    sub_rows = await port.db.fetchall(
        f"SELECT * FROM {port.s} "
        "WHERE parent_session_id=? AND tenant_id=? AND principal_id=? "
        "AND lifecycle NOT IN ('closing','closed') "
        "ORDER BY CASE WHEN execution_state IN ('running','queued') OR wake_pending_count>0 THEN 0 ELSE 1 END, "
        "created_at DESC, session_id DESC LIMIT 64",
        (target.session_id, actor.tenant_id, actor.principal_id),
    )
    rows_by_sid: dict[str, Mapping[str, Any]] = {target.session_id: row}
    cfgs_by_sid: dict[str, dict[str, Any]] = {target.session_id: cfg}
    routes_by_sid: dict[str, dict[str, Any]] = {target.session_id: route}
    kinds_by_sid: dict[str, str] = {target.session_id: kind}
    for sr in sub_rows:
        srsid = str(sr["session_id"])
        scfg = _parse_cfg(sr)
        skind, _sn, _sd, _snt, _sdp = _node_metadata(str(sr["session_kind"]), scfg)
        rows_by_sid[srsid] = sr
        cfgs_by_sid[srsid] = scfg
        routes_by_sid[srsid] = _parse_route(sr)
        kinds_by_sid[srsid] = skind

    (
        waiting_sids,
        latest_term_by_sid,
        todo_by_sid,
        raw_todo_by_sid,
        timer_counts,
        blocking_timer_counts,
        last_action_by_sid,
    ) = await _batch_load_node_signals(
        loop, port, rows_by_sid, cfgs_by_sid, routes_by_sid, kinds_by_sid,
    )

    # Batch-check active grandchildren for waiting direct subtasks so their phase_state is exact
    waiting_sub_sids = [str(sr["session_id"]) for sr in sub_rows if str(sr["session_id"]) in waiting_sids]
    grandchild_active_counts = await _batch_count_active_children(port, waiting_sub_sids)

    # Derive direct subtasks' phase_state
    subtasks_out: list[dict[str, Any]] = []
    loaded_active_subtasks = 0
    for sr in sub_rows:
        srsid = str(sr["session_id"])
        skind, sname, sdef, _snote, _sdepth = _node_metadata(str(sr["session_kind"]), cfgs_by_sid[srsid])
        sroute = routes_by_sid[srsid]
        s_phase = _derive_phase_state(
            lifecycle=str(sr["lifecycle"]),
            execution_state=str(sr["execution_state"]),
            wake_pending_count=int(sr["wake_pending_count"]),
            awaiting_continuation=(srsid in waiting_sids),
            active_child_count=grandchild_active_counts.get(srsid, 0),
            active_timer_count=blocking_timer_counts.get(srsid, 0),
            route=sroute,
            send_index=int(sr["send_index"]),
            latest_terminal_status=latest_term_by_sid.get(srsid),
            cancel_reason=sr["cancel_reason"],
        )
        if s_phase in _ACTIVE_PHASE_STATES:
            loaded_active_subtasks += 1
        st_item: dict[str, Any] = {
            "session_id": srsid,
            "kind": skind,
            "name": sname,
            "phase_state": s_phase,
        }
        if sdef:
            st_item["definition"] = sdef
        if skind == "agent":
            raw_scs = cfgs_by_sid[srsid].get("child_spec")
            _scs: Mapping[str, Any] = raw_scs if isinstance(raw_scs, Mapping) else {}
            if _scs.get("auto_close") is True:
                st_item["auto_close"] = True
        if srsid in todo_by_sid:
            st_item["todo_brief"] = dict(todo_by_sid[srsid])
        if srsid in last_action_by_sid:
            st_item["last_action"] = last_action_by_sid[srsid]
        subtasks_out.append(st_item)

    active_subtasks_cnt = max(exact_active_subtasks, loaded_active_subtasks)

    # Synthesize last_action for workflow_driver target directly from loaded subtasks
    if kind == "workflow" and target.session_id not in last_action_by_sid and subtasks_out:
        running_names = [
            str(st.get("name") or st["session_id"])
            for st in subtasks_out
            if st.get("phase_state") in _ACTIVE_PHASE_STATES
        ]
        done_cnt = sum(1 for st in subtasks_out if st.get("phase_state") == "completed")
        if running_names:
            last_action_by_sid[target.session_id] = _single_line(
                f"running nodes: {', '.join(running_names[:4])}"
                + (f" (+{len(running_names) - 4})" if len(running_names) > 4 else ""),
                140,
            )
        else:
            last_action_by_sid[target.session_id] = f"nodes completed {done_cnt}/{len(subtasks_out)}"

    # Timers detail (uses native read-only store.list_timers)
    timers_detail: list[dict[str, Any]] = []
    active_timers = timer_counts.get(target.session_id, 0)
    blocking_timers = blocking_timer_counts.get(target.session_id, 0)
    if route.get("has_timers"):
        timer_objs = await loop.store.list_timers(target.session_id)
        active_timers = len(timer_objs)
        blocking_timers = sum(1 for t in timer_objs if not bool(getattr(t, "after_delivery", False)))
        if "timers" in eff_include:
            for t in timer_objs[:10]:
                timers_detail.append({
                    "timer_id": int(t.timer_id),
                    "due_at": int(t.due_at),
                    "interval_s": t.interval_s,
                    "note": _single_line(_redact_text(str(t.note or "")), 120),
                    "after_delivery": bool(getattr(t, "after_delivery", False)),
                })

    phase_state = _derive_phase_state(
        lifecycle=str(row["lifecycle"]),
        execution_state=str(row["execution_state"]),
        wake_pending_count=int(row["wake_pending_count"]),
        awaiting_continuation=(target.session_id in waiting_sids),
        active_child_count=active_subtasks_cnt,
        active_timer_count=blocking_timers,
        route=route,
        send_index=send_index,
        latest_terminal_status=latest_term_by_sid.get(target.session_id),
        cancel_reason=row["cancel_reason"],
    )

    start_status = None
    start_id = row["start_input_message_id"]
    if start_id:
        start_ref = InputRef(target.store_id, target.session_id, str(start_id))
        insp = await port.inspect(start_ref, actor=actor)
        start_status = {
            "input_id": str(start_id),
            "input_state": insp.input_state,
            "terminal_status": insp.terminal_status,
            "send_index": insp.send_index,
        }

    latest_input = None
    if send_index >= 1:
        li_row = await port.db.fetchone(
            f"SELECT item_id FROM {port.q} "
            "WHERE session_id=? AND delivered_send_index=? ORDER BY id DESC LIMIT 1",
            (target.session_id, send_index),
        )
        if li_row is not None:
            li_id = str(li_row["item_id"])
            if start_status is not None and start_status["input_id"] == li_id:
                latest_input = dict(start_status)
            else:
                li_ref = InputRef(target.store_id, target.session_id, li_id)
                li_insp = await port.inspect(li_ref, actor=actor)
                latest_input = {
                    "input_id": li_id,
                    "input_state": li_insp.input_state,
                    "terminal_status": li_insp.terminal_status,
                    "send_index": li_insp.send_index,
                }

    safe_cancel_reason = (
        _single_line(_redact_text(str(row["cancel_reason"])), 240)
        if row["cancel_reason"]
        else None
    )

    out: dict[str, Any] = {
        "action": "status",
        "session_id": target.session_id,
        "kind": kind,
        "name": name,
        "note": _single_line(_redact_text(note), 160) if note else None,
        "agent_depth": depth,
        "phase_state": phase_state,
        "lifecycle": str(row["lifecycle"]),
        "execution_state": str(row["execution_state"]),
        "awaiting_continuation": target.session_id in waiting_sids,
        "wake_pending_count": int(row["wake_pending_count"]),
        "send_index": send_index,
        "latest_seq": max(0, int(row["next_seq"]) - 1),
        "active_subtasks": active_subtasks_cnt,
        "active_timers": active_timers,
        "start_input": start_status,
        "latest_input": latest_input,
        "cancel_reason": safe_cancel_reason,
        "updated_at": int(row["updated_at"]),
    }
    if definition:
        out["definition"] = definition
    if kind == "agent":
        _tcs = cfg.get("child_spec") if isinstance(cfg.get("child_spec"), Mapping) else {}
        if _tcs.get("auto_close") is True:
            out["auto_close"] = True
        _trq = route.get("rewake_quota")
        if isinstance(_trq, int) and not isinstance(_trq, bool) and _trq > 0:
            out["rewake_remaining"] = _trq
        from .event_subscriptions import summarize_active_subscriptions

        active_subs = summarize_active_subscriptions(cfg.get("event_subscriptions"))
        if active_subs:
            out["subscriptions"] = active_subs
    if target.session_id in last_action_by_sid:
        out["last_action"] = last_action_by_sid[target.session_id]

    if "todo" in eff_include:
        raw_td = raw_todo_by_sid.get(target.session_id)
        if raw_td is not None:
            td = _parse_todo_detail(raw_td)
            if td is not None:
                out["todo"] = td
                if target.session_id in todo_by_sid:
                    out["todo_brief"] = dict(todo_by_sid[target.session_id])

    if "notes" in eff_include:
        # Strict zero-write-side-effect read via include_expired=True + in-memory expiry filter (PG UCA safe)
        raw_notes = await loop.store.list_notes(target.session_id, include_expired=True)
        now_ms = int(time.time() * 1000)
        live_notes = [n for n in raw_notes if n.expires_at is None or n.expires_at > now_ms]
        live_notes.sort(key=lambda n: (not bool(n.pinned), -int(n.updated_at), -int(n.note_id)))
        if live_notes:
            out["notes"] = [
                {
                    "note_id": int(n.note_id),
                    "key": n.key,
                    "pinned": bool(n.pinned),
                    "content": _single_line(_redact_text(str(n.content or "")), 240),
                    "updated_at": int(n.updated_at),
                }
                for n in live_notes[:10]
            ]

    if "subtasks" in eff_include and subtasks_out:
        out["subtasks"] = subtasks_out

    if "timers" in eff_include and timers_detail:
        out["timers"] = timers_detail

    if "messages" in eff_include and eff_recent > 0:
        per_msg = min(_MSG_CONTENT_PREVIEW_CHARS, max(200, eff_max_chars // max(1, eff_recent)))
        mrows = await port.db.fetchall(
            f"SELECT seq,role,name,content,tool_calls_json,send_index,created_at "
            f"FROM {loop.store.t.messages} "
            "WHERE session_id=? AND state='active' "
            "ORDER BY seq DESC LIMIT ?",
            (target.session_id, eff_recent),
        )
        mrows = list(reversed(mrows))
        recent_list: list[dict[str, Any]] = []
        for m in mrows:
            red_text = _redact_text(str(m["content"] or ""))
            if len(red_text) > per_msg:
                red_text = red_text[:per_msg] + "...(truncated)"
            item: dict[str, Any] = {
                "seq": int(m["seq"]),
                "role": str(m["role"]),
                "send_index": int(m["send_index"]) if m["send_index"] is not None else None,
                "content": red_text,
            }
            if m["name"]:
                item["name"] = str(m["name"])
            tcalls = _format_tool_calls_list(m["tool_calls_json"])
            if tcalls:
                item["tool_calls"] = tcalls
            recent_list.append(item)
        out["recent_messages"] = recent_list

    # Deterministic progressive shrinking with HARD postcondition _json_len(out) <= eff_max_chars
    if _json_len(out) > eff_max_chars:
        out["truncated"] = True
        for m in out.get("recent_messages") or []:
            if isinstance(m.get("content"), str) and len(m["content"]) > 180:
                m["content"] = m["content"][:180] + "…"
            if isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) > 2:
                omitted = len(m["tool_calls"]) - 2
                m["tool_calls"] = m["tool_calls"][:2]
                m["omitted_tool_calls"] = omitted
    while _json_len(out) > eff_max_chars and out.get("recent_messages"):
        out["recent_messages"].pop(0)
    if _json_len(out) > eff_max_chars and out.get("notes"):
        for n in out["notes"]:
            n["content"] = _single_line(n["content"], 80)
        while _json_len(out) > eff_max_chars and out["notes"]:
            out["notes"].pop()
    if _json_len(out) > eff_max_chars and out.get("timers"):
        while _json_len(out) > eff_max_chars and out["timers"]:
            out["timers"].pop()
    if _json_len(out) > eff_max_chars and "todo" in out:
        out.pop("todo", None)
    if _json_len(out) > eff_max_chars and out.get("subtasks"):
        for st in out["subtasks"]:
            st.pop("last_action", None)
            st.pop("todo_brief", None)
        while _json_len(out) > eff_max_chars and out["subtasks"]:
            out["subtasks"].pop()
    if _json_len(out) > eff_max_chars:
        for k in ("recent_messages", "notes", "timers", "subtasks", "todo_brief", "last_action"):
            if _json_len(out) <= eff_max_chars:
                break
            out.pop(k, None)
        for k in ("cancel_reason", "note"):
            if _json_len(out) <= eff_max_chars:
                break
            if isinstance(out.get(k), str) and len(out[k]) > 60:
                out[k] = _single_line(out[k], 60)

    return out


async def child_messages(
    loop,
    sid: str,
    *,
    after_seq: int | None = None,
    before_seq: int | None = None,
    limit: int | None = 10,
    roles: list[str] | tuple[str, ...] | None = None,
    tool_name: str | None = None,
    contains: str | None = None,
    max_chars: int | None = 8000,
) -> dict[str, Any]:
    if after_seq is not None and before_seq is not None:
        raise RuntimeRequestError("invalid_options", "after_seq and before_seq cannot be used together")
    seq_lo = parse_strict_int(after_seq, name="after_seq", minimum=0) if after_seq is not None else None
    seq_hi = parse_strict_int(before_seq, name="before_seq", minimum=1) if before_seq is not None else None
    eff_limit = parse_strict_int(
        limit, name="limit", default=10, minimum=1, maximum=MAX_MESSAGES_LIMIT, clamp_max=True,
    )
    eff_max_chars = _effective_max_chars(loop, max_chars, default=8000, cap=16000)

    eff_roles: tuple[str, ...] | None = None
    if roles is not None:
        if not isinstance(roles, (list, tuple)) or not roles or any(not isinstance(r, str) for r in roles):
            raise RuntimeRequestError("invalid_options", "roles must be a non-empty list of role names")
        cleaned = tuple(dict.fromkeys(r.strip().lower() for r in roles if r.strip()))
        if not cleaned or any(r not in _VALID_MESSAGE_ROLES for r in cleaned):
            raise RuntimeRequestError(
                "invalid_options",
                f"roles entries must be in {', '.join(sorted(_VALID_MESSAGE_ROLES))}",
            )
        eff_roles = cleaned

    if tool_name is not None and not isinstance(tool_name, str):
        raise RuntimeRequestError("invalid_options", "tool_name must be a string")
    clean_tool = tool_name.strip().lower() if isinstance(tool_name, str) and tool_name.strip() else None

    if contains is not None and not isinstance(contains, str):
        raise RuntimeRequestError("invalid_options", "contains must be a string")
    clean_contains = contains.strip().lower() if isinstance(contains, str) and contains.strip() else None

    _actor, target, row, cfg = await _resolve_subtree_target(loop, sid, allow_self=False)
    port = loop._runtime_worker.inputs
    per_msg_chars = min(_MSG_CONTENT_PREVIEW_CHARS, max(200, eff_max_chars // max(1, eff_limit)))

    where_parts = ["session_id=?", "state='active'"]
    params: list[Any] = [target.session_id]
    if seq_lo is not None:
        where_parts.append("seq>?")
        params.append(seq_lo)
        order_asc = True
    elif seq_hi is not None:
        where_parts.append("seq<?")
        params.append(seq_hi)
        order_asc = False
    else:
        order_asc = False

    if eff_roles is not None:
        ph_r = ",".join("?" for _ in eff_roles)
        where_parts.append(f"role IN ({ph_r})")
        params.extend(eff_roles)

    has_content_filter = clean_tool is not None or clean_contains is not None
    fetch_cap = (MAX_SCAN_ROWS + 1) if has_content_filter else (eff_limit + 1)
    order_sql = "ORDER BY seq ASC" if order_asc else "ORDER BY seq DESC"
    raw_rows = await port.db.fetchall(
        f"SELECT seq,role,name,content,tool_calls_json,send_index,created_at "
        f"FROM {loop.store.t.messages} "
        f"WHERE {' AND '.join(where_parts)} "
        f"{order_sql} LIMIT ?",
        (*params, fetch_cap),
    )

    matched: list[dict[str, Any]] = []
    has_more = False
    scan_capped = False
    last_scanned_seq: int | None = None

    def _build_item(m: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
        full_redacted = _redact_text(str(m["content"] or ""))
        preview = full_redacted
        if len(preview) > per_msg_chars:
            preview = preview[:per_msg_chars] + "...(truncated)"
        item: dict[str, Any] = {
            "seq": int(m["seq"]),
            "role": str(m["role"]),
            "send_index": int(m["send_index"]) if m["send_index"] is not None else None,
            "content": preview,
        }
        if m["name"]:
            item["name"] = str(m["name"])
        tcalls = _format_tool_calls_list(m["tool_calls_json"])
        if tcalls:
            item["tool_calls"] = tcalls
        return item, full_redacted

    if not has_content_filter:
        has_more = len(raw_rows) > eff_limit
        for m in raw_rows[:eff_limit]:
            item, _full = _build_item(m)
            matched.append(item)
    else:
        more_beyond_cap = len(raw_rows) > MAX_SCAN_ROWS
        scan_rows = raw_rows[:MAX_SCAN_ROWS]
        for idx, m in enumerate(scan_rows):
            last_scanned_seq = int(m["seq"])
            item, full_redacted = _build_item(m)
            if clean_tool is not None:
                m_name = str(m["name"] or "").strip().lower()
                tc_names = {str(tc.get("name") or "").strip().lower() for tc in (item.get("tool_calls") or [])}
                if m_name != clean_tool and clean_tool not in tc_names:
                    continue
            if clean_contains is not None:
                # Match ONLY redacted content & redacted tool summaries (zero secret side-channel)
                tc_text = " ".join(str(tc.get("summary") or "") for tc in (item.get("tool_calls") or []))
                if clean_contains not in full_redacted.lower() and clean_contains not in tc_text.lower():
                    continue
            matched.append(item)
            if len(matched) >= eff_limit:
                has_more = (idx + 1 < len(scan_rows)) or more_beyond_cap
                break
        else:
            if more_beyond_cap:
                has_more = True
                scan_capped = True

    if not order_asc:
        matched.reverse()

    _kind, name, definition, _note, depth = _node_metadata(str(row["session_kind"]), cfg)
    out: dict[str, Any] = {
        "action": "messages",
        "session_id": target.session_id,
        "name": name,
        "agent_depth": depth,
        "latest_seq": max(0, int(row["next_seq"]) - 1),
        "count": len(matched),
        "has_more": has_more,
        "messages": matched,
    }
    if definition:
        out["definition"] = definition
    if scan_capped:
        out["scan_capped"] = True

    # Compute pagination cursors; when scan_capped, return scanned window boundary to prevent infinite loops
    def _set_cursor() -> None:
        out.pop("next_after_seq", None)
        out.pop("next_before_seq", None)
        if has_more:
            if order_asc:
                boundary = last_scanned_seq if scan_capped else (matched[-1]["seq"] if matched else seq_lo)
                if boundary is not None:
                    out["next_after_seq"] = boundary
            else:
                boundary = last_scanned_seq if scan_capped else (matched[0]["seq"] if matched else seq_hi)
                if boundary is not None:
                    out["next_before_seq"] = boundary

    _set_cursor()
    # Enforce total JSON char budget with HARD postcondition _json_len(out) <= eff_max_chars
    if _json_len(out) > eff_max_chars:
        out["truncated"] = True
        for item in matched:
            if isinstance(item.get("content"), str) and len(item["content"]) > 200:
                item["content"] = item["content"][:200] + "…"
            tcs = item.get("tool_calls")
            if isinstance(tcs, list):
                if len(tcs) > 3:
                    item["omitted_tool_calls"] = len(tcs) - 3
                    item["tool_calls"] = tcs[:3]
                for tc in item["tool_calls"]:
                    if isinstance(tc.get("summary"), str) and len(tc["summary"]) > 100:
                        tc["summary"] = _single_line(tc["summary"], 100)
    while _json_len(out) > eff_max_chars and len(matched) > 1:
        # Preserve anchor end: for forward after_seq drop tail; for reverse/latest drop oldest head.
        # Dropping matched rows supersedes scan_capped so pagination anchors cleanly to kept items!
        if order_asc:
            matched.pop()
        else:
            matched.pop(0)
        has_more = True
        scan_capped = False
        out.pop("scan_capped", None)
        out["count"] = len(matched)
        out["has_more"] = has_more
        _set_cursor()

    # Single-message overflow fallback (e.g., 1 message with many parallel tool_calls or long content)
    if _json_len(out) > eff_max_chars and len(matched) == 1:
        item = matched[0]
        tcs = item.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                tc.pop("summary", None)
            while _json_len(out) > eff_max_chars and tcs:
                tcs.pop()
                item["omitted_tool_calls"] = int(item.get("omitted_tool_calls", 0)) + 1
            if not tcs:
                item.pop("tool_calls", None)
        overflow = _json_len(out) - eff_max_chars
        if overflow > 0 and isinstance(item.get("content"), str) and item["content"]:
            keep = max(0, len(item["content"]) - overflow - 8)
            item["content"] = (item["content"][:keep] + "…") if keep > 0 else "…"
            while _json_len(out) > eff_max_chars and len(item["content"]) > 1:
                item["content"] = item["content"][: max(0, len(item["content"]) - 32)] + "…"

    out["count"] = len(matched)
    out["has_more"] = has_more
    _set_cursor()

    return out


async def cancel_child(
    loop, sid: str, *, reason: str | None = None, note: str | None = None,
) -> dict[str, Any]:
    actor, target, row, _cfg = await _require_direct_agent_child(loop, sid)
    eff_reason = (reason or "").strip() or (note or "").strip() or "cancelled by parent"
    client = loop._runtime_worker.runtime.client
    receipt = await client.cancel(
        target,
        actor=actor,
        scope="subtree",
        only_linked=False,
        reason=eff_reason,
    )
    out: dict[str, Any] = {
        "action": "cancel",
        "session_id": target.session_id,
        "state": receipt.state,
        "lifecycle": str(row["lifecycle"]),
        "reason": eff_reason,
    }
    if note and note.strip():
        out["note"] = note.strip()
    return out


async def close_child(
    loop, sid: str, *, reason: str | None = None, note: str | None = None,
) -> dict[str, Any]:
    actor, target, _row, _cfg = await _require_direct_agent_child(loop, sid)
    eff_reason = (reason or "").strip() or (note or "").strip() or "closed by parent"
    client = loop._runtime_worker.runtime.client
    status = await client.set_lifecycle(
        target,
        "closed",
        actor=actor,
        inflight="abort",
        subtree="all",
        reason=eff_reason,
        close_descendants=True,
    )
    out: dict[str, Any] = {
        "action": "close",
        "session_id": target.session_id,
        "lifecycle": status.lifecycle,
        "stopped_descendant_ids": list(status.stopped_descendant_ids),
        "voided_pending_inputs": int(status.voided_pending_inputs),
        "reason": eff_reason,
    }
    if note and note.strip():
        out["note"] = note.strip()
    return out
