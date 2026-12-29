"""Query-based cascading subtree event subscriptions, coalesced wakes, and self-healing (Design 277 / 290).

Pure-agent session trees (non-``workflow_node``, ``session_kind='agent'``) carry
``descriptor.config["event_subscriptions"]`` across ``create_child`` (pre-birth inheritance)
and dynamic ``subscribe`` / ``unsubscribe`` operations (Design 217 deep-first lock order +
post-lock topology re-verification). Zero extra tables (Schema 18) and +0 SQL on normal
send / periodic_tick hot paths.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from power_loop.agent.runtime_types import (
    CapacityError,
    RuntimeDescriptor,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    canonical,
    plain,
    sha256_canonical,
)
from power_loop.contracts.errors import SessionLeaseLost
from power_loop.runtime.store.db import is_mysql_deadlock_error, is_pg_deadlock_error

log = logging.getLogger(__name__)

_MAX_OPEN_SUBTREE_NODES = 256
_MAX_SCAN_NODES = 10_000
_IN_CHUNK_SIZE = 200


def _is_deadlock_exc(dialect: str, exc: BaseException) -> bool:
    if dialect == "mysql":
        return is_mysql_deadlock_error(exc)
    if dialect == "postgres":
        return is_pg_deadlock_error(exc)
    return False

SUB_EVT_ID_PREFIX = "sub_evt:"
VALID_SUBSCRIPTION_EVENTS: tuple[str, ...] = (
    "spawned",
    "completed",
    "failed",
    "cancelled",
    "waiting",
    "tool_completed",
    "tool_failed",
)
_VALID_EVENTS_SET = frozenset(VALID_SUBSCRIPTION_EVENTS)
_TOOL_EVENTS_SET = frozenset({"tool_completed", "tool_failed"})
_DIRECT_DEDUP_EVENTS = frozenset({"spawned", "completed", "failed", "cancelled"})
DEFAULT_SUBSCRIPTION_EVENTS: tuple[str, ...] = ("spawned", "completed", "failed", "waiting")
VALID_WAKE_MODES: tuple[str, ...] = ("coalesced", "immediate", "passive")
_VALID_WAKE_MODES_SET = frozenset(VALID_WAKE_MODES)
VALID_DELIVERIES: tuple[str, ...] = ("follow_up", "steer")
_VALID_DELIVERIES_SET = frozenset(VALID_DELIVERIES)

DEFAULT_COALESCE_SECONDS = 10
MAX_COALESCE_SECONDS = 300
MAX_SUBSCRIPTIONS_PER_SUBSCRIBER = 8
MAX_SUBSCRIPTIONS_PER_SESSION = MAX_SUBSCRIPTIONS_PER_SUBSCRIBER  # compatibility alias
MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION = 24
MAX_TOOL_EVENTS_PER_SEND = 10
MAX_TOOLS_WHITELIST = 16
MAX_SUBSCRIPTION_DEPTH = 64
MAX_IDENTITY_FILTER_ITEMS = 16
MAX_IDENTITY_FILTER_LEN = 128
MAX_TTL_SECONDS = 604800  # 7 days
_MAX_LOCK_RETRIES = 8

_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")

_WAKE_MODE_RANK = {"passive": 0, "coalesced": 1, "immediate": 2}
_DELIVERY_RANK = {"follow_up": 0, "steer": 1}

_ALLOWED_JSON_RULE_KEYS = frozenset({
    "depth",
    "definitions",
    "names",
    "events",
    "tools",
    "wake_mode",
    "passive_events",
    "coalesce_seconds",
    "delivery",
    "ttl_seconds",
    "include_future",
})

_DEPTH_SHORTHAND_RE = re.compile(r"^[Ll](.+)$")
_TTL_DURATION_RE = re.compile(r"^([0-9]+)([smhSMH])$")
_WAKE_SECONDS_RE = re.compile(r"^([0-9]+)[sS]$")


class _TopologyChangedRetry(Exception):
    """Internal signal: locked subtree topology changed concurrently; retry transaction."""


@dataclass(frozen=True)
class EventSubscriptionRecord:
    sub_id: str
    subscriber_session_id: str
    subscriber_is_root: bool
    origin_depth: int
    min_depth: int
    max_depth: int | None
    events: tuple[str, ...]
    definitions: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    wake_mode: str = "coalesced"
    passive_events: tuple[str, ...] = ()
    coalesce_seconds: int = DEFAULT_COALESCE_SECONDS
    delivery: str = "follow_up"
    expires_at_ms: int | None = None
    include_future: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "sub_id": self.sub_id,
            "subscriber_session_id": self.subscriber_session_id,
            "subscriber_is_root": bool(self.subscriber_is_root),
            "origin_depth": int(self.origin_depth),
            "min_depth": int(self.min_depth),
            "max_depth": int(self.max_depth) if self.max_depth is not None else None,
            "definitions": list(self.definitions),
            "names": list(self.names),
            "events": list(self.events),
            "tools": list(self.tools),
            "wake_mode": self.wake_mode,
            "passive_events": list(self.passive_events),
            "coalesce_seconds": int(self.coalesce_seconds),
            "delivery": self.delivery,
            "expires_at_ms": int(self.expires_at_ms) if self.expires_at_ms is not None else None,
            "include_future": bool(self.include_future),
        }


@dataclass(frozen=True)
class AggregatedDelivery:
    subscriber_session_id: str
    subscriber_is_root: bool
    wake_mode: str  # "immediate" | "coalesced" | "passive"
    delivery: str  # "follow_up" | "steer"
    coalesce_seconds: int  # 0 for immediate/passive
    sub_ids: tuple[str, ...]


@dataclass(frozen=True)
class EventWakeHookContext:
    worker: Any
    store_id: str
    tenant_id: str
    principal_id: str
    subscriber_session_id: str
    source_session_id: str
    source_parent_session_id: str | None
    source_host_context: Mapping[str, Any]
    source_start_input_id: str | None
    notification_id: str
    event_type: str
    source_send_index: int | None
    tool_call_id: str | None
    planned_delay_s: int
    delivery: str
    wake_mode: str
    envelope_text: str


EventWakeHook = Callable[[EventWakeHookContext], Awaitable[bool]]


def normalize_send_index(send_index: Any) -> int | None:
    if isinstance(send_index, bool) or not isinstance(send_index, int):
        return None
    return send_index if send_index >= 1 else None


def _now_ms(now_ms: int | None = None) -> int:
    if now_ms is not None:
        return int(now_ms)
    return int(time.time() * 1000)


def _strict_int_in_range(raw: Any, *, name: str, lo: int, hi: int, default: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise RuntimeRequestError("invalid_options", f"{name} must be an integer in {lo}..{hi}")
    if raw < lo or raw > hi:
        raise RuntimeRequestError("invalid_options", f"{name} must be in {lo}..{hi}")
    return raw


def _compute_sub_id(
    subscriber_sid: str,
    rel_min: int,
    rel_max: int | None,
    definitions: Sequence[str],
    names: Sequence[str],
    events: Sequence[str],
    tools: Sequence[str],
) -> str:
    """Design 290 sub.v2 relative-depth deterministic subscription ID (internally deduplicated & code-point sorted)."""
    return "sub_" + sha256_canonical([
        "sub.v2",
        str(subscriber_sid),
        int(rel_min),
        int(rel_max) if rel_max is not None else None,
        sorted({str(x) for x in definitions}),
        sorted({str(x) for x in names}),
        sorted({str(x) for x in events}),
        sorted({str(x) for x in tools}),
    ])[:16]


def subtree_event_message_id(
    store_id: str,
    subscriber_sid: str,
    source_sid: str,
    *,
    event_type: str,
    send_index: Any = None,
    tool_call_id: str | None = None,
) -> str:
    """Deterministic 56-char (<=64) inbox item_id for one (subscriber, source, event)."""
    norm_si = normalize_send_index(send_index)
    if event_type in _TOOL_EVENTS_SET:
        parts: list[Any] = [
            "sub_evt.v1",
            str(store_id),
            str(subscriber_sid),
            str(source_sid),
            norm_si,
            str(tool_call_id or ""),
            str(event_type),
        ]
    else:
        parts = [
            "sub_evt.v1",
            str(store_id),
            str(subscriber_sid),
            str(source_sid),
            None if event_type == "spawned" else norm_si,
            str(event_type),
        ]
    return SUB_EVT_ID_PREFIX + sha256_canonical(parts)[:48]


def _single_line(text: Any, limit: int) -> str:
    if text is None:
        return ""
    s = " ".join(str(text).replace("\r", " ").replace("\n", " ").split())
    if len(s) > limit:
        return s[: max(0, limit - 1)] + "…"
    return s


def _utc_iso(ts_ms: int | None = None) -> str:
    dt = (
        datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
        if ts_ms is not None
        else datetime.now(UTC)
    )
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def format_subtree_event_envelope(
    *,
    event_type: str,
    source_session_id: str,
    source_depth: int,
    rel_depth: int,
    source_parent_session_id: str | None = None,
    source_name: str | None = None,
    source_definition: str | None = None,
    send_index: int | None = None,
    rounds: int | None = None,
    summary: str | None = None,
    error_code: str | None = None,
    error: str | None = None,
    cancel_reason: str | None = None,
    waiting_reason: str | None = None,
    task_preview: str | None = None,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    output_preview: str | None = None,
    timestamp_ms: int | None = None,
) -> str:
    lines = [
        "[SYSTEM · SUBTREE_EVENT · 子孙任务事件推送]",
        f"- event: {event_type}",
        f"- source_session_id: {source_session_id}",
    ]
    if source_name:
        lines.append(f"- source_name: {_single_line(source_name, 80)}")
    if source_definition:
        lines.append(f"- source_definition: {_single_line(source_definition, 80)}")
    if source_parent_session_id:
        lines.append(f"- parent_session_id: {source_parent_session_id}")
    lines.append(f"- agent_depth: {source_depth} (rel_depth=+{max(1, rel_depth)})")
    norm_si = normalize_send_index(send_index)
    if norm_si is not None:
        lines.append(f"- send_index: {norm_si}")
    if rounds is not None and isinstance(rounds, int) and not isinstance(rounds, bool) and rounds >= 0:
        lines.append(f"- rounds: {rounds}")
    lines.append(f"- timestamp_utc: {_utc_iso(timestamp_ms)}")
    if tool_name:
        lines.append(f"- tool_name: {_single_line(tool_name, 80)}")
    if tool_call_id:
        lines.append(f"- tool_call_id: {_single_line(tool_call_id, 120)}")
    if waiting_reason:
        lines.append(f"- waiting_reason: {_single_line(waiting_reason, 80)}")
    if error_code:
        lines.append(f"- error_code: {_single_line(error_code, 80)}")
    if cancel_reason:
        lines.append(f"- cancel_reason: {_single_line(cancel_reason, 160)}")
    if task_preview:
        lines.append(f"- task_preview: {_single_line(task_preview, 160)}")
    if summary:
        lines.append(f"- summary: {_single_line(summary, 300)}")
    if error:
        lines.append(f"- error: {_single_line(error, 300)}")
    if output_preview:
        label = "error" if event_type == "tool_failed" else "output_preview"
        lines.append(f"- {label}: {_single_line(output_preview, 200)}")
    return "\n".join(lines)


# ── Query DSL & JSON Subscription Compiler (Design 290) ───────────────────


def _parse_depth_expr(expr: str) -> tuple[int, int | None, bool]:
    """Parse relative depth expr into ``(rel_min, rel_max, is_l0_single_node)`` (ASCII digits only, <= 64)."""
    s = expr.strip()
    if not s:
        raise RuntimeRequestError("invalid_options", "depth expression cannot be empty")
    if s == "0":
        return 0, 0, True
    if s.startswith(">="):
        rest = s[2:]
        if not _ASCII_DIGITS_RE.match(rest):
            raise RuntimeRequestError("invalid_options", f"invalid depth expression {expr!r}")
        n = int(rest)
        if n < 1 or n > MAX_SUBSCRIPTION_DEPTH:
            raise RuntimeRequestError(
                "invalid_options",
                f"depth range lower bound must be in 1..{MAX_SUBSCRIPTION_DEPTH} (got {expr!r})",
            )
        return n, None, False
    if s.endswith("+"):
        rest = s[:-1]
        if not _ASCII_DIGITS_RE.match(rest):
            raise RuntimeRequestError("invalid_options", f"invalid depth expression {expr!r}")
        n = int(rest)
        if n < 1 or n > MAX_SUBSCRIPTION_DEPTH:
            raise RuntimeRequestError(
                "invalid_options",
                f"depth range lower bound must be in 1..{MAX_SUBSCRIPTION_DEPTH} (got {expr!r})",
            )
        return n, None, False
    if ".." in s:
        parts = s.split("..")
        if len(parts) != 2 or not _ASCII_DIGITS_RE.match(parts[0]) or not _ASCII_DIGITS_RE.match(parts[1]):
            raise RuntimeRequestError("invalid_options", f"invalid depth range {expr!r}")
        lo, hi = int(parts[0]), int(parts[1])
        if lo < 1 or hi < lo or hi > MAX_SUBSCRIPTION_DEPTH:
            raise RuntimeRequestError(
                "invalid_options",
                f"invalid depth range {expr!r} (require 1 <= min <= max <= {MAX_SUBSCRIPTION_DEPTH})",
            )
        return lo, hi, False
    if "-" in s:
        parts = s.split("-")
        if len(parts) != 2 or not _ASCII_DIGITS_RE.match(parts[0]) or not _ASCII_DIGITS_RE.match(parts[1]):
            raise RuntimeRequestError("invalid_options", f"invalid depth range {expr!r}")
        lo, hi = int(parts[0]), int(parts[1])
        if lo < 1 or hi < lo or hi > MAX_SUBSCRIPTION_DEPTH:
            raise RuntimeRequestError(
                "invalid_options",
                f"invalid depth range {expr!r} (require 1 <= min <= max <= {MAX_SUBSCRIPTION_DEPTH})",
            )
        return lo, hi, False
    if _ASCII_DIGITS_RE.match(s):
        n = int(s)
        if n < 1 or n > MAX_SUBSCRIPTION_DEPTH:
            raise RuntimeRequestError(
                "invalid_options",
                f"invalid depth {expr!r} (must be in 1..{MAX_SUBSCRIPTION_DEPTH})",
            )
        return n, n, False
    raise RuntimeRequestError("invalid_options", f"invalid depth expression {expr!r}")


def _parse_csv_identifiers(raw_val: str, *, field_name: str, allow_spaces: bool = False) -> list[str]:
    if not raw_val:
        raise RuntimeRequestError("invalid_options", f"{field_name} value cannot be empty")
    items = raw_val.split(",")
    out: list[str] = []
    for item in items:
        val = item.strip() if allow_spaces else item
        if not val:
            raise RuntimeRequestError("invalid_options", f"{field_name} contains an empty entry")
        if "*" in val:
            raise RuntimeRequestError(
                "invalid_options", f"wildcard '*' is forbidden in {field_name}; specify exact names",
            )
        if not allow_spaces and any(ch.isspace() for ch in val):
            raise RuntimeRequestError(
                "invalid_options",
                f"{field_name} entry {val!r} cannot contain whitespace in DSL; use JSON SubscriptionRule instead",
            )
        out.append(val)
    return out


def _parse_ttl_dsl(raw_val: str) -> int | None:
    low = raw_val.strip().lower()
    if low in ("forever", "permanent"):
        return None
    m = _TTL_DURATION_RE.match(low)
    if not m:
        raise RuntimeRequestError(
            "invalid_options",
            f"invalid ttl {raw_val!r}; expected '<N>s', '<N>m', '<N>h', or 'forever'",
        )
    amount = int(m.group(1))
    unit = m.group(2).lower()
    mult = 1 if unit == "s" else 60 if unit == "m" else 3600
    seconds = amount * mult
    if seconds < 1 or seconds > MAX_TTL_SECONDS:
        raise RuntimeRequestError(
            "invalid_options",
            f"ttl_seconds must be in 1..{MAX_TTL_SECONDS} (got {raw_val!r} = {seconds}s)",
        )
    return seconds


def _dsl_clause_to_rule_dict(clause: str) -> dict[str, Any]:
    tokens = clause.strip().split()
    if not tokens:
        raise RuntimeRequestError("invalid_options", "empty subscription rule")
    seen_dims: set[str] = set()
    rule: dict[str, Any] = {}

    def _claim(dim: str) -> None:
        if dim in seen_dims:
            raise RuntimeRequestError("invalid_options", f"duplicate subscription clause {dim!r}")
        seen_dims.add(dim)

    for tok in tokens:
        if ":" not in tok:
            m = _DEPTH_SHORTHAND_RE.match(tok)
            if not m:
                raise RuntimeRequestError("invalid_options", f"unknown subscription token {tok!r}")
            _claim("depth")
            rel_min, rel_max, is_l0 = _parse_depth_expr(m.group(1))
            rule["depth"] = 0 if is_l0 else {"min": rel_min, "max": rel_max}
            continue

        key_raw, val_raw = tok.split(":", 1)
        key = key_raw.strip().lower()
        val = val_raw.strip()
        if not key or not val:
            raise RuntimeRequestError("invalid_options", f"malformed subscription token {tok!r}")

        if key == "depth":
            _claim("depth")
            rel_min, rel_max, is_l0 = _parse_depth_expr(val)
            rule["depth"] = 0 if is_l0 else {"min": rel_min, "max": rel_max}
        elif key in ("def", "definition", "definitions"):
            _claim("definitions")
            rule["definitions"] = _parse_csv_identifiers(val, field_name="definitions")
        elif key in ("name", "names"):
            _claim("names")
            rule["names"] = _parse_csv_identifiers(val, field_name="names")
        elif key in ("on", "event", "events"):
            _claim("events")
            if "(" in val or ")" in val:
                raise RuntimeRequestError(
                    "invalid_options",
                    "inline parentheses in 'on:' are not supported; use separate 'tools:...' token",
                )
            rule["events"] = [p.strip() for p in val.split(",")]
        elif key in ("tool", "tools"):
            _claim("tools")
            rule["tools"] = _parse_csv_identifiers(val, field_name="tools")
        elif key == "passive":
            _claim("passive_events")
            rule["passive_events"] = [p.strip() for p in val.split(",")]
        elif key == "wake":
            _claim("wake")
            low = val.lower()
            if low == "immediate":
                rule["wake_mode"] = "immediate"
                rule["coalesce_seconds"] = 0
            elif low == "passive":
                rule["wake_mode"] = "passive"
                rule["coalesce_seconds"] = 0
            elif low == "steer":
                rule["wake_mode"] = "immediate"
                rule["coalesce_seconds"] = 0
                rule["_wake_steer"] = True
            else:
                ms = _WAKE_SECONDS_RE.match(low)
                if not ms:
                    raise RuntimeRequestError(
                        "invalid_options",
                        f"invalid wake token {tok!r}; expected '<0..300>s', 'immediate', 'passive', or 'steer'",
                    )
                secs = int(ms.group(1))
                if secs < 0 or secs > MAX_COALESCE_SECONDS:
                    raise RuntimeRequestError(
                        "invalid_options",
                        f"subscribe.coalesce_seconds must be in 0..{MAX_COALESCE_SECONDS}",
                    )
                rule["coalesce_seconds"] = secs
                rule["wake_mode"] = "immediate" if secs == 0 else "coalesced"
        elif key == "delivery":
            _claim("delivery")
            rule["delivery"] = val.lower()
        elif key == "ttl":
            _claim("ttl")
            rule["ttl_seconds"] = _parse_ttl_dsl(val)
        elif key in ("future", "inherit"):
            _claim("include_future")
            low = val.lower()
            if low in ("on", "true"):
                rule["include_future"] = True
            elif low in ("off", "false"):
                rule["include_future"] = False
            else:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"invalid {key} value {val!r}; expected 'on'/'off' or 'true'/'false'",
                )
        else:
            raise RuntimeRequestError("invalid_options", f"unknown subscription token {tok!r}")

    if rule.pop("_wake_steer", False):
        if "delivery" in rule and rule["delivery"] != "steer":
            raise RuntimeRequestError(
                "invalid_options",
                "delivery='follow_up' conflicts with wake:steer",
            )
        rule["delivery"] = "steer"
    return rule


def _compile_rule_mapping(
    raw_map: Mapping[str, Any],
    *,
    caller_sid: str,
    caller_is_root: bool,
    caller_depth: int,
    target_depth: int | None,
    action: str,
    sub_session_is_all: bool,
    default_coalesce_seconds: int,
    eff_now_ms: int,
    from_dsl: bool = False,
) -> EventSubscriptionRecord:
    if not from_dsl:
        unknown = sorted(set(raw_map.keys()) - _ALLOWED_JSON_RULE_KEYS)
        if unknown:
            raise RuntimeRequestError(
                "invalid_options",
                f"unknown subscription rule keys: {', '.join(unknown)}",
            )

    # 1. Depth bounds
    raw_depth = raw_map.get("depth")
    is_l0 = False
    if raw_depth is None:
        rel_min = 1
        rel_max: int | None = None
    elif isinstance(raw_depth, bool):
        raise RuntimeRequestError("invalid_options", "subscribe.depth must be an integer or {min, max} object")
    elif isinstance(raw_depth, int):
        if raw_depth == 0:
            is_l0 = True
            rel_min = 0
            rel_max = 0
        elif raw_depth >= 1:
            rel_min = raw_depth
            rel_max = raw_depth
        else:
            raise RuntimeRequestError("invalid_options", f"invalid depth {raw_depth!r}")
    elif isinstance(raw_depth, Mapping):
        unknown_d = sorted(set(raw_depth.keys()) - {"min", "max"})
        if unknown_d:
            raise RuntimeRequestError("invalid_options", f"unknown subscribe.depth keys: {', '.join(unknown_d)}")
        r_min = raw_depth.get("min", 1)
        r_max = raw_depth.get("max")
        if isinstance(r_min, bool) or not isinstance(r_min, int) or r_min < 1:
            raise RuntimeRequestError("invalid_options", "subscribe.depth.min must be an integer >= 1")
        if r_max is not None:
            if isinstance(r_max, bool) or not isinstance(r_max, int) or r_max < r_min:
                raise RuntimeRequestError(
                    "invalid_options", "subscribe.depth.max must be null or an integer >= min",
                )
        rel_min = r_min
        rel_max = r_max
    else:
        raise RuntimeRequestError("invalid_options", "subscribe.depth must be an integer or {min, max} object")

    if not is_l0 and (rel_min > MAX_SUBSCRIPTION_DEPTH or (rel_max is not None and rel_max > MAX_SUBSCRIPTION_DEPTH)):
        raise RuntimeRequestError(
            "invalid_options",
            f"subscribe.depth bounds must be <= {MAX_SUBSCRIPTION_DEPTH}",
        )

    if is_l0:
        if action not in ("subscribe", "unsubscribe") or sub_session_is_all or target_depth is None:
            raise RuntimeRequestError(
                "invalid_options",
                "L0 / depth=0 is only valid on action='subscribe'/'unsubscribe' with an exact sub_session",
            )
        if target_depth < caller_depth + 1:
            raise RuntimeRequestError("invalid_options", "subscription target must be a descendant")
        min_depth = int(target_depth)
        max_depth: int | None = int(target_depth)
        hash_rel_min = min_depth - caller_depth
        hash_rel_max: int | None = hash_rel_min
    else:
        min_depth = caller_depth + rel_min
        max_depth = None if rel_max is None else caller_depth + rel_max
        hash_rel_min = rel_min
        hash_rel_max = rel_max
        if target_depth is not None and not sub_session_is_all:
            if target_depth < caller_depth + 1:
                raise RuntimeRequestError("invalid_options", "subscription target must be a descendant")
            if action == "subscribe" and max_depth is not None and max_depth < target_depth:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"target session depth ({target_depth}) exceeds rule max_depth ({max_depth})",
                )

    # 2. Identity filters (definitions & names)
    def _clean_str_list(val: Any, field: str) -> tuple[str, ...]:
        if val is None:
            return ()
        if not isinstance(val, (list, tuple)):
            raise RuntimeRequestError("invalid_options", f"subscribe.{field} must be a list of strings")
        cleaned: set[str] = set()
        for item in val:
            if not isinstance(item, str) or not item.strip():
                raise RuntimeRequestError("invalid_options", f"subscribe.{field} entries must be non-empty strings")
            s = item.strip()
            if "*" in s:
                raise RuntimeRequestError("invalid_options", f"wildcard '*' is forbidden in subscribe.{field}")
            if len(s) > MAX_IDENTITY_FILTER_LEN:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"subscribe.{field} entry exceeds max length {MAX_IDENTITY_FILTER_LEN}",
                )
            cleaned.add(s)
            if len(cleaned) > MAX_IDENTITY_FILTER_ITEMS:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"subscribe.{field} allows at most {MAX_IDENTITY_FILTER_ITEMS} entries",
                )
        return tuple(sorted(cleaned))

    definitions = _clean_str_list(raw_map.get("definitions"), "definitions")
    names = _clean_str_list(raw_map.get("names"), "names")

    # 3. Events & passive_events
    raw_events = raw_map.get("events")
    if raw_events is None:
        ev_set = set(DEFAULT_SUBSCRIPTION_EVENTS)
    else:
        if not isinstance(raw_events, (list, tuple)) or not raw_events:
            raise RuntimeRequestError("invalid_options", "subscribe.events must be a non-empty list")
        ev_set = set()
        for item in raw_events:
            if not isinstance(item, str) or item.strip() not in _VALID_EVENTS_SET:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"invalid subscribe event {item!r}; allowed: {', '.join(VALID_SUBSCRIPTION_EVENTS)}",
                )
            ev_set.add(item.strip())

    raw_passive = raw_map.get("passive_events")
    passive_set: set[str] = set()
    if raw_passive is not None:
        if not isinstance(raw_passive, (list, tuple)):
            raise RuntimeRequestError("invalid_options", "subscribe.passive_events must be a list")
        for item in raw_passive:
            if not isinstance(item, str) or item.strip() not in _VALID_EVENTS_SET:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"invalid passive_events entry {item!r}; allowed: {', '.join(VALID_SUBSCRIPTION_EVENTS)}",
                )
            ev_name = item.strip()
            passive_set.add(ev_name)
            ev_set.add(ev_name)  # Design 290 §2.3: auto-include passive events in events

    events = tuple(sorted(ev_set))
    passive_events = tuple(sorted(passive_set))

    # 4. Tools whitelist
    want_tools = any(ev in _TOOL_EVENTS_SET for ev in events)
    raw_tools = raw_map.get("tools")
    tools: tuple[str, ...] = ()
    if want_tools:
        if not isinstance(raw_tools, (list, tuple)) or not raw_tools:
            raise RuntimeRequestError(
                "invalid_options",
                "subscribe.tools must be a non-empty exact whitelist (no '*') when subscribing to tool_completed/tool_failed",
            )
        cleaned_tools: set[str] = set()
        for item in raw_tools:
            if not isinstance(item, str) or not item.strip():
                raise RuntimeRequestError("invalid_options", "subscribe.tools entries must be non-empty strings")
            tname = item.strip()
            if "*" in tname:
                raise RuntimeRequestError(
                    "invalid_options",
                    "wildcard '*' is forbidden in subscribe.tools; specify exact tool names",
                )
            cleaned_tools.add(tname)
        if len(cleaned_tools) > MAX_TOOLS_WHITELIST:
            raise RuntimeRequestError(
                "invalid_options",
                f"subscribe.tools allows at most {MAX_TOOLS_WHITELIST} tool names",
            )
        tools = tuple(sorted(cleaned_tools))
    elif raw_tools is not None:
        if not isinstance(raw_tools, (list, tuple)):
            raise RuntimeRequestError("invalid_options", "subscribe.tools must be a list of strings")
        if len(raw_tools) > 0:
            raise RuntimeRequestError(
                "invalid_options",
                "subscribe.tools is only allowed when subscribing to tool_completed or tool_failed",
            )

    # 5. Wake mode, coalesce_seconds & delivery
    raw_wake = raw_map.get("wake_mode")
    raw_cs = raw_map.get("coalesce_seconds")
    if raw_wake is None:
        coalesce_seconds = _strict_int_in_range(
            raw_cs,
            name="subscribe.coalesce_seconds",
            lo=0,
            hi=MAX_COALESCE_SECONDS,
            default=default_coalesce_seconds,
        )
        wake_mode = "immediate" if coalesce_seconds == 0 else "coalesced"
    else:
        if not isinstance(raw_wake, str):
            raise RuntimeRequestError("invalid_options", "subscribe.wake_mode must be a string")
        wake_mode = raw_wake.strip().lower()
        if wake_mode not in _VALID_WAKE_MODES_SET:
            raise RuntimeRequestError(
                "invalid_options",
                f"subscribe.wake_mode must be one of {', '.join(VALID_WAKE_MODES)}",
            )
        coalesce_seconds = _strict_int_in_range(
            raw_cs,
            name="subscribe.coalesce_seconds",
            lo=0,
            hi=MAX_COALESCE_SECONDS,
            default=0 if wake_mode in ("immediate", "passive") else default_coalesce_seconds,
        )
        if wake_mode == "coalesced" and coalesce_seconds == 0:
            wake_mode = "immediate"

    raw_delivery = raw_map.get("delivery")
    if raw_delivery is None:
        delivery = "follow_up"
    elif isinstance(raw_delivery, str) and raw_delivery.strip().lower() in _VALID_DELIVERIES_SET:
        delivery = raw_delivery.strip().lower()
    else:
        raise RuntimeRequestError(
            "invalid_options",
            f"subscribe.delivery must be one of {', '.join(VALID_DELIVERIES)}",
        )
    if wake_mode == "passive" and delivery == "steer":
        raise RuntimeRequestError("invalid_options", "delivery='steer' conflicts with wake_mode='passive'")

    # 6. TTL -> absolute expires_at_ms
    raw_ttl = raw_map.get("ttl_seconds")
    if raw_ttl is None:
        expires_at_ms: int | None = None
    else:
        if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int):
            raise RuntimeRequestError("invalid_options", f"ttl_seconds must be an integer in 1..{MAX_TTL_SECONDS}")
        if raw_ttl < 1 or raw_ttl > MAX_TTL_SECONDS:
            raise RuntimeRequestError("invalid_options", f"ttl_seconds must be in 1..{MAX_TTL_SECONDS}")
        expires_at_ms = eff_now_ms + raw_ttl * 1000

    # 7. include_future (future:on|off)
    raw_future = raw_map.get("include_future")
    if raw_future is None:
        include_future = False if is_l0 else True
    elif isinstance(raw_future, bool):
        include_future = raw_future
    else:
        raise RuntimeRequestError("invalid_options", "subscribe.include_future must be a boolean")

    if is_l0 and include_future:
        raise RuntimeRequestError("invalid_options", "L0 / depth=0 single-node watch cannot use future:on / include_future=true")
    if action == "create" and not include_future:
        raise RuntimeRequestError(
            "invalid_options",
            "future:off / include_future=false is only valid on action='subscribe' "
            "(use 'L1' on create to watch only the direct child)",
        )

    sub_id = _compute_sub_id(
        caller_sid, hash_rel_min, hash_rel_max, definitions, names, events, tools,
    )
    return EventSubscriptionRecord(
        sub_id=sub_id,
        subscriber_session_id=caller_sid,
        subscriber_is_root=bool(caller_is_root),
        origin_depth=int(caller_depth),
        min_depth=int(min_depth),
        max_depth=int(max_depth) if max_depth is not None else None,
        definitions=definitions,
        names=names,
        events=events,
        tools=tools,
        wake_mode=wake_mode,
        passive_events=passive_events,
        coalesce_seconds=coalesce_seconds,
        delivery=delivery,
        expires_at_ms=expires_at_ms,
        include_future=include_future,
    )


def parse_subscribe_input(
    raw: Any,
    *,
    caller_sid: str,
    caller_is_root: bool,
    caller_depth: int,
    target_depth: int | None,
    action: str = "create",
    sub_session_is_all: bool = False,
    default_coalesce_seconds: int = DEFAULT_COALESCE_SECONDS,
    now_ms: int | None = None,
) -> list[EventSubscriptionRecord]:
    """Compile DSL string, JSON rule dict, or mixed array into validated ``EventSubscriptionRecord`` list."""
    if raw is None:
        if action == "create":
            return []
        raise RuntimeRequestError("invalid_options", "subscribe spec is required")

    allow_empty = action == "create"
    eff_now_ms = _now_ms(now_ms)
    clauses: list[tuple[Mapping[str, Any], bool]] = []

    def _collect_item(item: Any) -> None:
        if isinstance(item, str):
            stripped = item.strip()
            if not stripped or stripped.lower() == "none":
                return
            parts = [p.strip() for p in re.split(r"[;\n]+", stripped) if p.strip()]
            if not parts:
                return
            for part in parts:
                if part.lower() == "none":
                    raise RuntimeRequestError(
                        "invalid_options", "'none' cannot be combined with other subscription rules",
                    )
                clauses.append((_dsl_clause_to_rule_dict(part), True))
        elif isinstance(item, Mapping):
            clauses.append((item, False))
        else:
            raise RuntimeRequestError(
                "invalid_options", "subscribe must be a DSL string, rule object, or array of rules",
            )

    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.lower() == "none":
            if allow_empty:
                return []
            raise RuntimeRequestError("invalid_options", "subscribe='none' is only valid on create")
        _collect_item(stripped)
    elif isinstance(raw, Mapping):
        _collect_item(raw)
    elif isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            if allow_empty:
                return []
            raise RuntimeRequestError("invalid_options", "subscribe=[] is only valid on create")
        for elem in raw:
            if isinstance(elem, str) and (not elem.strip() or elem.strip().lower() == "none"):
                raise RuntimeRequestError(
                    "invalid_options", "'none' or empty string is invalid inside a subscribe array",
                )
            _collect_item(elem)
    else:
        raise RuntimeRequestError(
            "invalid_options", "subscribe must be a DSL string, rule object, or array of rules",
        )

    if not clauses:
        if allow_empty:
            return []
        raise RuntimeRequestError("invalid_options", "empty subscription rule")
    if len(clauses) > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER:
        raise RuntimeRequestError(
            "limit_exceeded",
            f"event_subscriptions limit exceeded ({len(clauses)}/{MAX_SUBSCRIPTIONS_PER_SUBSCRIBER} per subscriber)",
        )

    out: list[EventSubscriptionRecord] = []
    seen_ids: set[str] = set()
    for rule_map, from_dsl in clauses:
        rec = _compile_rule_mapping(
            rule_map,
            caller_sid=caller_sid,
            caller_is_root=caller_is_root,
            caller_depth=caller_depth,
            target_depth=target_depth,
            action=action,
            sub_session_is_all=sub_session_is_all,
            default_coalesce_seconds=default_coalesce_seconds,
            eff_now_ms=eff_now_ms,
            from_dsl=from_dsl,
        )
        if rec.sub_id in seen_ids:
            raise RuntimeRequestError(
                "invalid_options",
                f"duplicate subscription selector (conflicting rules for same sub_id {rec.sub_id})",
            )
        seen_ids.add(rec.sub_id)
        out.append(rec)

    if len(out) > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER:
        raise RuntimeRequestError(
            "limit_exceeded",
            f"event_subscriptions limit exceeded ({len(out)}/{MAX_SUBSCRIPTIONS_PER_SUBSCRIBER} per subscriber)",
        )
    return out


def parse_persisted_subscriptions(raw: Any) -> tuple[EventSubscriptionRecord, ...]:
    """Tolerant parser for persisted ``descriptor.config["event_subscriptions"]`` (Design 290 P1-3).

    Accepts V2 entries and legacy V1 entries (defaulting missing definitions/names/expires_at_ms/
    include_future, ignoring legacy ``scope``, preserving persisted ``sub_id``). Never raises.
    """
    if not raw:
        return ()
    if not isinstance(raw, (list, tuple)):
        log.warning("event_subscriptions: ignoring non-list persisted value (%s)", type(raw).__name__)
        return ()
    out: list[EventSubscriptionRecord] = []
    seen: set[tuple[str, str]] = set()
    for idx, item in enumerate(raw):
        try:
            if not isinstance(item, Mapping):
                raise ValueError("entry must be a mapping")
            sub_sid = item.get("subscriber_session_id")
            if not isinstance(sub_sid, str) or not sub_sid.strip():
                raise ValueError("missing subscriber_session_id")
            sub_sid = sub_sid.strip()
            raw_events = item.get("events")
            if not isinstance(raw_events, (list, tuple)):
                raise ValueError("events must be a list")
            events = tuple(sorted({
                e.strip() for e in raw_events
                if isinstance(e, str) and e.strip() in _VALID_EVENTS_SET
            }))
            if not events:
                raise ValueError("no valid events remaining")
            raw_tools = item.get("tools") or []
            if not isinstance(raw_tools, (list, tuple)):
                raise ValueError("tools must be a list")
            tools = tuple(sorted({
                t.strip() for t in raw_tools
                if isinstance(t, str) and t.strip() and "*" not in t
            }))
            if any(ev in _TOOL_EVENTS_SET for ev in events) and not tools:
                events = tuple(ev for ev in events if ev not in _TOOL_EVENTS_SET)
                if not events:
                    raise ValueError("tool events missing valid whitelist")
            raw_defs = item.get("definitions") or []
            definitions = (
                tuple(sorted({d.strip() for d in raw_defs if isinstance(d, str) and d.strip() and "*" not in d}))
                if isinstance(raw_defs, (list, tuple))
                else ()
            )
            raw_names = item.get("names") or []
            names = (
                tuple(sorted({n.strip() for n in raw_names if isinstance(n, str) and n.strip() and "*" not in n}))
                if isinstance(raw_names, (list, tuple))
                else ()
            )
            origin_depth = item.get("origin_depth")
            min_depth = item.get("min_depth")
            max_depth = item.get("max_depth")
            if (
                isinstance(origin_depth, bool) or not isinstance(origin_depth, int) or origin_depth < 0
                or isinstance(min_depth, bool) or not isinstance(min_depth, int) or min_depth < 1
            ):
                raise ValueError("invalid depth bounds")
            if max_depth is not None and (
                isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < min_depth
            ):
                raise ValueError("invalid max_depth")
            wake_mode = str(item.get("wake_mode") or "coalesced").strip().lower()
            if wake_mode not in _VALID_WAKE_MODES_SET:
                wake_mode = "coalesced"
            delivery = str(item.get("delivery") or "follow_up").strip().lower()
            if delivery not in _VALID_DELIVERIES_SET:
                delivery = "follow_up"
            if wake_mode == "passive" and delivery == "steer":
                delivery = "follow_up"
            raw_cs = item.get("coalesce_seconds", DEFAULT_COALESCE_SECONDS)
            if isinstance(raw_cs, bool) or not isinstance(raw_cs, int) or not (0 <= raw_cs <= MAX_COALESCE_SECONDS):
                coalesce_seconds = DEFAULT_COALESCE_SECONDS
            else:
                coalesce_seconds = raw_cs
            raw_passive = item.get("passive_events") or []
            ev_set = set(events)
            passive_events = (
                tuple(sorted({
                    p.strip() for p in raw_passive
                    if isinstance(p, str) and p.strip() in ev_set
                }))
                if isinstance(raw_passive, (list, tuple))
                else ()
            )
            raw_exp = item.get("expires_at_ms")
            if raw_exp is None:
                expires_at_ms: int | None = None
            elif not isinstance(raw_exp, bool) and isinstance(raw_exp, int) and raw_exp >= 0:
                expires_at_ms = raw_exp
            else:
                expires_at_ms = None
            raw_fut = item.get("include_future")
            include_future = raw_fut if isinstance(raw_fut, bool) else True

            sub_id = item.get("sub_id")
            if not isinstance(sub_id, str) or not sub_id.strip():
                rel_min = max(1, min_depth - origin_depth)
                rel_max = None if max_depth is None else max(rel_min, max_depth - origin_depth)
                sub_id = _compute_sub_id(sub_sid, rel_min, rel_max, definitions, names, events, tools)
            else:
                sub_id = sub_id.strip()
            key = (sub_sid, sub_id)
            if key in seen:
                continue
            seen.add(key)
            out.append(EventSubscriptionRecord(
                sub_id=sub_id,
                subscriber_session_id=sub_sid,
                subscriber_is_root=bool(item.get("subscriber_is_root", origin_depth == 0)),
                origin_depth=origin_depth,
                min_depth=min_depth,
                max_depth=max_depth,
                definitions=definitions,
                names=names,
                events=events,
                tools=tools,
                wake_mode=wake_mode,
                passive_events=passive_events,
                coalesce_seconds=coalesce_seconds,
                delivery=delivery,
                expires_at_ms=expires_at_ms,
                include_future=include_future,
            ))
        except Exception as exc:  # noqa: BLE001 — tolerant parser skips corrupt records
            log.warning("event_subscriptions: skipped corrupt entry[%d]: %s", idx, exc)
    return tuple(out)


def _check_subscription_quotas(records: Sequence[EventSubscriptionRecord]) -> None:
    by_sub: dict[str, int] = {}
    for rec in records:
        cnt = by_sub.get(rec.subscriber_session_id, 0) + 1
        if cnt > MAX_SUBSCRIPTIONS_PER_SUBSCRIBER:
            raise RuntimeRequestError(
                "limit_exceeded",
                f"subscriber {rec.subscriber_session_id} exceeded max "
                f"{MAX_SUBSCRIPTIONS_PER_SUBSCRIBER} event subscriptions per session",
            )
        by_sub[rec.subscriber_session_id] = cnt
    if len(records) > MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION:
        raise RuntimeRequestError(
            "limit_exceeded",
            f"session exceeded max total {MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION} event subscriptions",
        )


def merge_inherited_subscriptions(
    parent_raw: Any,
    new_raw: Any,
    *,
    child_depth: int,
    now_ms: int | None = None,
    default_raw: Any = None,
    raise_on_limit: bool = True,
) -> list[dict[str, Any]]:
    """Inherit applicable parent rules and merge default/explicit rules for a pure-agent child.

    Precedence (Design 290 P1-6): ``new_raw`` (explicit) > ``parent_raw`` (inherited seed) > ``default_raw``.
    Gates: ``include_future`` (on parent), ``expires_at_ms`` (lazy TTL prune), and ``max_depth``.
    Never prunes by ``definitions``/``names`` during inheritance (asymmetric pruning).
    """
    eff_now = _now_ms(now_ms)
    merged: dict[tuple[str, str], EventSubscriptionRecord] = {}

    def _active(rec: EventSubscriptionRecord) -> bool:
        if rec.expires_at_ms is not None and eff_now >= rec.expires_at_ms:
            return False
        if rec.max_depth is not None and child_depth > rec.max_depth:
            return False
        return True

    # 1. Lowest priority: platform default_subscribe
    for rec in parse_persisted_subscriptions(default_raw):
        if _active(rec):
            merged[(rec.subscriber_session_id, rec.sub_id)] = rec

    # 2. Middle priority: inherited parent rules (must have include_future=True)
    for rec in parse_persisted_subscriptions(parent_raw):
        if not rec.include_future:
            continue
        if _active(rec):
            merged[(rec.subscriber_session_id, rec.sub_id)] = rec

    # 3. Highest priority: explicit args.subscribe on this create call
    for rec in parse_persisted_subscriptions(new_raw):
        if _active(rec):
            merged[(rec.subscriber_session_id, rec.sub_id)] = rec

    records = list(merged.values())
    if raise_on_limit:
        _check_subscription_quotas(records)
    else:
        # Preserve shallower ancestors first if non-raising fallback is requested.
        records.sort(key=lambda r: (r.origin_depth, r.subscriber_session_id, r.sub_id))
        kept: list[EventSubscriptionRecord] = []
        by_sub: dict[str, int] = {}
        for r in records:
            if len(kept) >= MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION:
                break
            c = by_sub.get(r.subscriber_session_id, 0)
            if c >= MAX_SUBSCRIPTIONS_PER_SUBSCRIBER:
                continue
            by_sub[r.subscriber_session_id] = c + 1
            kept.append(r)
        records = kept
    return [r.to_dict() for r in records]


def shift_subscriptions_for_depth_change(
    raw_subs: Any,
    *,
    allowed_subscribers: set[str] | frozenset[str],
    moved_subscribers: set[str] | frozenset[str],
    depth_delta: int,
    new_node_depth: int,
    new_root_sid: str | None = None,
) -> tuple[list[dict[str, Any]] | None, bool]:
    """Rewrite persisted ``event_subscriptions`` across reroot/rebind depth shifts (Design 290 P0-2 / R2-2).

    - Retains only rules whose ``subscriber_session_id in allowed_subscribers`` (caller MUST include ``self_sid``).
    - Shifts ``origin_depth``/``min_depth``/``max_depth`` by ``depth_delta`` for rules whose subscriber moved,
      dropping out-of-bounds rules (``new_origin < 0``, ``new_min < 1``, or ``new_max < new_min`` / ``< new_node_depth``)
      and setting ``subscriber_is_root = (new_origin == 0)`` (handling both upward promotion and downward demotion).
    - For unmoved shared-ancestor rules, prunes ONLY on upper bound (``max_depth is not None and new_node_depth > max_depth``)
      to preserve intermediate relay nodes where ``new_node_depth < min_depth``.
    - ``sub_id`` remains invariant because ``sub.v2`` hashes relative depth offsets.
    """
    if not isinstance(raw_subs, list):
        return None, False
    parsed = parse_persisted_subscriptions(raw_subs)
    out: list[dict[str, Any]] = []
    for rec in parsed:
        if rec.subscriber_session_id not in allowed_subscribers:
            continue
        if rec.subscriber_session_id in moved_subscribers:
            # D290-P1-9: drop out-of-bounds shifted rules rather than clamping (preserves sub.v2 relative depth / sub_id invariant).
            new_origin = rec.origin_depth + depth_delta
            new_min = rec.min_depth + depth_delta
            new_max = None if rec.max_depth is None else rec.max_depth + depth_delta
            if (
                new_origin < 0
                or new_min < 1
                or (new_max is not None and (new_max < new_min or new_max < new_node_depth))
            ):
                continue
            is_root = new_origin == 0
            updated = EventSubscriptionRecord(
                sub_id=rec.sub_id,
                subscriber_session_id=rec.subscriber_session_id,
                subscriber_is_root=is_root,
                origin_depth=new_origin,
                min_depth=new_min,
                max_depth=new_max,
                definitions=rec.definitions,
                names=rec.names,
                events=rec.events,
                tools=rec.tools,
                wake_mode=rec.wake_mode,
                passive_events=rec.passive_events,
                coalesce_seconds=rec.coalesce_seconds,
                delivery=rec.delivery,
                expires_at_ms=rec.expires_at_ms,
                include_future=rec.include_future,
            )
            out.append(updated.to_dict())
        else:
            # Unmoved shared ancestor: prune ONLY on upper bound (preserve relay nodes < min_depth).
            if rec.max_depth is not None and new_node_depth > rec.max_depth:
                continue
            out.append(rec.to_dict())
    changed = canonical(out) != canonical(raw_subs)
    return (out if out else None), changed


def summarize_active_subscriptions(raw: Any, *, now_ms: int | None = None) -> list[dict[str, Any]]:
    """Return concise human/LLM-readable summaries of non-expired subscriptions for list/tree/status."""
    eff_now = _now_ms(now_ms)
    out: list[dict[str, Any]] = []
    for rec in parse_persisted_subscriptions(raw):
        if rec.expires_at_ms is not None and eff_now >= rec.expires_at_ms:
            continue
        rel_min = max(1, rec.min_depth - rec.origin_depth)
        if rec.max_depth is None:
            depth_label = f"L{rel_min}+"
        elif rec.max_depth == rec.min_depth:
            depth_label = f"L{rel_min}"
        else:
            rel_max = max(rel_min, rec.max_depth - rec.origin_depth)
            depth_label = f"L{rel_min}..{rel_max}"
        wake_label = (
            "steer"
            if rec.delivery == "steer"
            else rec.wake_mode
            if rec.wake_mode in ("immediate", "passive")
            else f"{rec.coalesce_seconds}s"
        )
        entry: dict[str, Any] = {
            "sub_id": rec.sub_id,
            "subscriber_session_id": rec.subscriber_session_id,
            "depth": depth_label,
            "events": list(rec.events),
            "wake": wake_label,
            "include_future": rec.include_future,
            "expires_at": _utc_iso(rec.expires_at_ms) if rec.expires_at_ms is not None else None,
        }
        if rec.definitions:
            entry["definitions"] = list(rec.definitions)
        if rec.names:
            entry["names"] = list(rec.names)
        if rec.tools:
            entry["tools"] = list(rec.tools)
        if rec.passive_events:
            entry["passive_events"] = list(rec.passive_events)
        out.append(entry)
    return out


def has_matching_tool_subscriptions(
    raw: Any,
    *,
    current_depth: int,
    current_sid: str | None = None,
    now_ms: int | None = None,
) -> bool:
    eff_now = _now_ms(now_ms)
    for rec in parse_persisted_subscriptions(raw):
        if current_sid is not None and rec.subscriber_session_id == current_sid:
            continue
        if rec.expires_at_ms is not None and eff_now >= rec.expires_at_ms:
            continue
        if rec.min_depth <= current_depth and (rec.max_depth is None or current_depth <= rec.max_depth):
            if any(ev in _TOOL_EVENTS_SET for ev in rec.events) and rec.tools:
                return True
    return False


def _matches_identity(
    rec: EventSubscriptionRecord,
    *,
    source_definition: str | None,
    source_definition_aliases: Sequence[str] | None,
    source_name: str | None,
) -> bool:
    if rec.definitions:
        candidates: set[str] = set()
        if isinstance(source_definition, str) and source_definition.strip():
            candidates.add(source_definition.strip())
        if source_definition_aliases:
            for a in source_definition_aliases:
                if isinstance(a, str) and a.strip():
                    candidates.add(a.strip())
        if not any(d in candidates for d in rec.definitions):
            return False
    if rec.names:
        sname = source_name.strip() if isinstance(source_name, str) and source_name.strip() else None
        if sname is None or sname not in rec.names:
            return False
    return True


def aggregate_matching_rules(
    raw_subscriptions: Any,
    *,
    source_depth: int,
    source_parent_sid: str | None,
    event_type: str,
    source_sid: str | None = None,
    source_definition: str | None = None,
    source_definition_aliases: Sequence[str] | None = None,
    source_name: str | None = None,
    tool_name: str | None = None,
    messaged_targets: set[str] | frozenset[str] | None = None,
    now_ms: int | None = None,
) -> dict[str, AggregatedDelivery]:
    """Match rules and aggregate per subscriber using strongest-wins precedence."""
    if event_type not in _VALID_EVENTS_SET:
        return {}
    eff_now = _now_ms(now_ms)
    by_sub: dict[str, list[tuple[EventSubscriptionRecord, str, int]]] = {}
    for rec in parse_persisted_subscriptions(raw_subscriptions):
        if source_sid is not None and rec.subscriber_session_id == source_sid:
            continue
        if rec.expires_at_ms is not None and eff_now >= rec.expires_at_ms:
            continue
        if source_depth < rec.min_depth:
            continue
        if rec.max_depth is not None and source_depth > rec.max_depth:
            continue
        if not _matches_identity(
            rec,
            source_definition=source_definition,
            source_definition_aliases=source_definition_aliases,
            source_name=source_name,
        ):
            continue
        if event_type not in rec.events:
            continue
        if event_type in _TOOL_EVENTS_SET:
            if not tool_name or tool_name not in rec.tools:
                continue
        # Direct-child deduplication invariant (§2.3).
        if source_parent_sid is not None and source_parent_sid == rec.subscriber_session_id:
            if event_type in _DIRECT_DEDUP_EVENTS:
                continue
            if event_type == "waiting" and messaged_targets and rec.subscriber_session_id in messaged_targets:
                continue
        elif event_type == "waiting" and messaged_targets and rec.subscriber_session_id in messaged_targets:
            continue

        if rec.wake_mode == "passive" or event_type in rec.passive_events:
            eff_mode = "passive"
            eff_delay = 0
        elif rec.wake_mode == "immediate" or rec.delivery == "steer" or event_type == "failed" or rec.coalesce_seconds == 0:
            eff_mode = "immediate"
            eff_delay = 0
        else:
            eff_mode = "coalesced"
            eff_delay = int(rec.coalesce_seconds)
        by_sub.setdefault(rec.subscriber_session_id, []).append((rec, eff_mode, eff_delay))

    result: dict[str, AggregatedDelivery] = {}
    for sub_sid, hits in by_sub.items():
        best_mode = max((h[1] for h in hits), key=lambda m: _WAKE_MODE_RANK[m])
        non_passive_hits = [h for h in hits if h[1] != "passive"]
        if non_passive_hits:
            best_delivery = max((h[0].delivery for h in non_passive_hits), key=lambda d: _DELIVERY_RANK[d])
        else:
            best_delivery = "follow_up"
        if best_delivery == "steer" and best_mode != "passive":
            best_mode = "immediate"
        if best_mode == "coalesced":
            eff_delay = min(h[2] for h in hits if h[1] == "coalesced")
        else:
            eff_delay = 0
        is_root = any(h[0].subscriber_is_root for h in hits)
        sub_ids = tuple(sorted({h[0].sub_id for h in hits}))
        result[sub_sid] = AggregatedDelivery(
            subscriber_session_id=sub_sid,
            subscriber_is_root=is_root,
            wake_mode=best_mode,
            delivery=best_delivery,
            coalesce_seconds=eff_delay,
            sub_ids=sub_ids,
        )
    return result


async def emit_subtree_event(
    worker,
    *,
    store_id: str,
    tenant_id: str,
    principal_id: str,
    source_sid: str,
    source_parent_sid: str | None,
    source_depth: int,
    source_name: str | None = None,
    source_definition: str | None = None,
    source_definition_aliases: Sequence[str] | None = None,
    source_host_context: Mapping[str, Any] | None = None,
    source_start_input_id: str | None = None,
    subscriptions: Any,
    event_type: str,
    send_index: Any = None,
    rounds: int | None = None,
    summary: str | None = None,
    error_code: str | None = None,
    error: str | None = None,
    cancel_reason: str | None = None,
    waiting_reason: str | None = None,
    task_preview: str | None = None,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
    output_preview: str | None = None,
    messaged_targets: set[str] | frozenset[str] | None = None,
    now_ms: int | None = None,
) -> int:
    """Deliver one subtree event to all matching subscribers with per-subscriber isolation."""
    if worker is None or not subscriptions:
        return 0
    eff_now = _now_ms(now_ms)
    aggregated = aggregate_matching_rules(
        subscriptions,
        source_depth=source_depth,
        source_parent_sid=source_parent_sid,
        event_type=event_type,
        source_sid=source_sid,
        source_definition=source_definition,
        source_definition_aliases=source_definition_aliases,
        source_name=source_name,
        tool_name=tool_name,
        messaged_targets=messaged_targets,
        now_ms=eff_now,
    )
    if not aggregated:
        return 0

    client = worker.runtime.client
    inputs = worker.inputs
    hook: EventWakeHook | None = getattr(worker.runtime, "event_wake_hook", None)
    host_actor = TrustedActor(tenant_id, principal_id, None)
    norm_si = normalize_send_index(send_index)
    delivered = 0

    for sub_sid, agg in aggregated.items():
        if sub_sid == source_sid:
            continue
        try:
            sub_target = TargetRef(store_id, sub_sid)
            rel_depth = max(1, source_depth - _origin_depth_hint(subscriptions, sub_sid, source_depth))
            envelope = format_subtree_event_envelope(
                event_type=event_type,
                source_session_id=source_sid,
                source_depth=source_depth,
                rel_depth=rel_depth,
                source_parent_session_id=source_parent_sid,
                source_name=source_name,
                source_definition=source_definition,
                send_index=norm_si,
                rounds=rounds,
                summary=summary,
                error_code=error_code,
                error=error,
                cancel_reason=cancel_reason,
                waiting_reason=waiting_reason,
                task_preview=task_preview,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                output_preview=output_preview,
                timestamp_ms=eff_now,
            )
            msg_id = subtree_event_message_id(
                store_id, sub_sid, source_sid,
                event_type=event_type,
                send_index=norm_si,
                tool_call_id=tool_call_id,
            )
            use_host_hook = bool(hook is not None and agg.subscriber_is_root and agg.wake_mode != "passive")
            meta_sub_evt: dict[str, Any] = {
                "event_type": event_type,
                "source_session_id": source_sid,
                "source_send_index": None if event_type == "spawned" else norm_si,
                "tool_call_id": str(tool_call_id) if (event_type in _TOOL_EVENTS_SET and tool_call_id) else None,
                "planned_delay_s": agg.coalesce_seconds if agg.wake_mode == "coalesced" else 0,
                "host_managed_wake": use_host_hook,
                "sub_ids": list(agg.sub_ids),
            }
            meta: dict[str, Any] = {"sub_evt": meta_sub_evt}
            if agg.wake_mode == "passive":
                wake_flag = False
                priority = "normal"
            elif agg.wake_mode == "immediate":
                wake_flag = True
                priority = "urgent" if agg.delivery == "steer" else "normal"
            else:  # coalesced
                wake_flag = False
                priority = "normal"
                meta["coalesce_due_ms"] = eff_now + agg.coalesce_seconds * 1000

            try:
                receipt, activate = await inputs.accept(
                    sub_target,
                    envelope,
                    message_id=msg_id,
                    actor=host_actor,
                    priority=priority,
                    kind="system_notice",
                    wake=wake_flag,
                    public=False,
                    meta=meta,
                    _with_activation=True,
                )
            except RuntimeRequestError as exc:
                if exc.code in ("not_found", "session_closed", "session_suspended", "forbidden"):
                    log.debug("subtree_event: skipping unavailable subscriber %s (%s)", sub_sid, exc.code)
                    continue
                raise
            except CapacityError:
                log.warning(
                    "subtree_event: subscriber %s inbox full; dropping %s from %s",
                    sub_sid, event_type, source_sid,
                )
                continue

            if not receipt.newly_accepted:
                continue
            delivered += 1

            if agg.wake_mode == "passive":
                continue

            if use_host_hook and hook is not None:
                hook_ctx = EventWakeHookContext(
                    worker=worker,
                    store_id=store_id,
                    tenant_id=tenant_id,
                    principal_id=principal_id,
                    subscriber_session_id=sub_sid,
                    source_session_id=source_sid,
                    source_parent_session_id=source_parent_sid,
                    source_host_context=source_host_context or {},
                    source_start_input_id=source_start_input_id,
                    notification_id=msg_id,
                    event_type=event_type,
                    source_send_index=None if event_type == "spawned" else norm_si,
                    tool_call_id=meta_sub_evt["tool_call_id"],
                    planned_delay_s=meta_sub_evt["planned_delay_s"],
                    delivery=agg.delivery,
                    wake_mode=agg.wake_mode,
                    envelope_text=envelope,
                )
                try:
                    handled = await hook(hook_ctx)
                    if not handled:
                        log.warning(
                            "subtree_event: host event_wake_hook declined %s -> %s (%s); "
                            "leaving host_managed_wake=true row pending without Path 1 promotion",
                            source_sid, sub_sid, event_type,
                        )
                except Exception:
                    log.warning(
                        "subtree_event: host event_wake_hook failed for %s -> %s (%s)",
                        source_sid, sub_sid, event_type, exc_info=True,
                    )
                continue

            # Path 1: standalone SDK / intermediate L1+ ancestor wake
            if agg.wake_mode == "immediate":
                is_steer = agg.delivery == "steer"
                if is_steer:
                    worker.notify_urgent(sub_sid)
                if activate:
                    reason = "urgent" if is_steer else "accept"
                    payload = {"kind": "wake", "reason": reason} if is_steer else None
                    await client._notify(
                        sub_target, msg_id, receipt.input_ref, ["work", "activation"], payload,
                    )
                    if client.wake_transport is not None:
                        await client.wake_transport.publish_wake(sub_sid, reason=reason)
                elif is_steer:
                    await client._notify(
                        sub_target, msg_id, receipt.input_ref, ["work"],
                        {"kind": "wake", "reason": "urgent_running"},
                    )
                    if client.wake_transport is not None:
                        await client.wake_transport.publish_wake(sub_sid, reason="urgent_running")
            else:
                worker._schedule_coalesced_event_wake(sub_target, float(agg.coalesce_seconds))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning(
                "subtree_event: delivery failed for %s -> %s (%s)",
                source_sid, sub_sid, event_type, exc_info=True,
            )
    return delivered


def _origin_depth_hint(raw_subscriptions: Any, sub_sid: str, source_depth: int) -> int:
    for rec in parse_persisted_subscriptions(raw_subscriptions):
        if rec.subscriber_session_id == sub_sid:
            return rec.origin_depth
    return max(0, source_depth - 1)


async def emit_post_final_events(
    worker,
    final_batch,
    *,
    messaged_targets: set[str] | frozenset[str] | None = None,
) -> int:
    """Emit lifecycle subtree event from a committed ``FinalBatch`` (zero dependency on loop/ctx)."""
    subs = getattr(final_batch, "event_subscriptions", ())
    meta = getattr(final_batch, "source_meta", None)
    if not subs or not isinstance(meta, Mapping):
        return 0
    if meta.get("session_kind") != "agent" or meta.get("is_workflow_node"):
        return 0
    status = str(meta.get("status") or "")
    if status == "completed":
        if getattr(final_batch, "awaiting_continuation", False):
            event_type = "waiting"
        else:
            event_type = "completed"
    elif status in ("failed", "interrupted"):
        event_type = "failed"
    elif status == "cancelled":
        event_type = "cancelled"
    else:
        return 0

    return await emit_subtree_event(
        worker,
        store_id=str(meta["store_id"]),
        tenant_id=str(meta["tenant_id"]),
        principal_id=str(meta["principal_id"]),
        source_sid=str(meta["session_id"]),
        source_parent_sid=meta.get("parent_session_id"),
        source_depth=int(meta.get("depth") or 0),
        source_name=meta.get("name"),
        source_definition=meta.get("definition"),
        source_definition_aliases=meta.get("definition_aliases"),
        source_host_context=meta.get("host_context"),
        source_start_input_id=meta.get("start_input_message_id"),
        subscriptions=subs,
        event_type=event_type,
        send_index=meta.get("send_index"),
        rounds=meta.get("rounds"),
        summary=meta.get("final_text") if event_type == "completed" else None,
        error_code=meta.get("error_code") if event_type == "failed" else None,
        error=meta.get("error") if event_type == "failed" else None,
        cancel_reason=meta.get("cancel_reason") if event_type == "cancelled" else None,
        waiting_reason=getattr(final_batch, "waiting_reason", None) if event_type == "waiting" else None,
        messaged_targets=messaged_targets,
    )


def _is_valid_finite_due_ms(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(val) and val >= 0


def parse_sub_evt_row_meta(row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Validate one ``sub_evt:`` inbox row's JSON content & meta. Returns ``(meta, err)``."""
    raw_content = row.get("content_json")
    if not isinstance(raw_content, str):
        return None, "content_json_not_str"
    try:
        json.loads(raw_content)
    except Exception:
        return None, "content_json_invalid"
    raw_meta = row.get("meta_json")
    if not raw_meta:
        return {}, None
    if not isinstance(raw_meta, str):
        return None, "meta_json_not_str"
    try:
        parsed = json.loads(raw_meta)
    except Exception:
        return None, "meta_json_invalid"
    if not isinstance(parsed, dict):
        return None, "meta_json_not_dict"
    if "coalesce_due_ms" in parsed and parsed["coalesce_due_ms"] is not None:
        if not _is_valid_finite_due_ms(parsed["coalesce_due_ms"]):
            return None, "coalesce_due_ms_invalid"
    sub_evt = parsed.get("sub_evt")
    if sub_evt is not None and not isinstance(sub_evt, dict):
        return None, "sub_evt_meta_not_dict"
    return parsed, None


@dataclass(frozen=True)
class _ScannedSubtree:
    """All descendants (including closed/suspended) plus open non-workflow agent targets."""
    all_descendant_sids: set[str]
    open_agent_nodes: list[tuple[int, str, str | None, dict[str, Any]]]  # (depth, sid, parent_sid, cfg)
    all_parent_sids_for_check: set[str]


def _is_closed_revivable_agent(row: Mapping[str, Any]) -> bool:
    if row.get("lifecycle") != "closed" or row.get("session_kind") != "agent":
        return False
    raw_route = row.get("result_route_json")
    if not raw_route:
        return False
    try:
        parsed = json.loads(raw_route) if isinstance(raw_route, str) else raw_route
        if not isinstance(parsed, dict):
            return False
        rq = parsed.get("rewake_quota")
        return isinstance(rq, int) and not isinstance(rq, bool) and rq >= 1
    except Exception:
        return False


def _enforce_subscription_quotas_silently(
    records: Sequence[EventSubscriptionRecord],
) -> list[EventSubscriptionRecord]:
    """Enforce per-subscriber (8) and per-session (24) caps silently without raising."""
    per_sub: dict[str, int] = {}
    kept: list[EventSubscriptionRecord] = []
    for r in records:
        if len(kept) >= MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION:
            break
        cnt = per_sub.get(r.subscriber_session_id, 0)
        if cnt >= MAX_SUBSCRIPTIONS_PER_SUBSCRIBER:
            continue
        per_sub[r.subscriber_session_id] = cnt + 1
        kept.append(r)
    return kept


async def _scan_subtree_tx(
    tx,
    port,
    *,
    root_sids: Sequence[str],
    tenant_id: str,
    principal_id: str,
    include_roots_in_all: bool = True,
    include_closed_revivable: bool = False,
    max_open_nodes: int = _MAX_OPEN_SUBTREE_NODES,
    max_scan_nodes: int = _MAX_SCAN_NODES,
) -> _ScannedSubtree:
    """BFS through ALL descendants (penetrating closed/suspended intermediates, Design 290 P0-4 / D290-P1-2)."""
    all_sids: set[str] = set()
    open_nodes: list[tuple[int, str, str | None, dict[str, Any]]] = []
    visited: set[str] = set()
    check_parents: set[str] = set()

    frontier = list(dict.fromkeys(s for s in root_sids if s))
    first_hop = True
    while frontier:
        rows: list[Mapping[str, Any]] = []
        for i in range(0, len(frontier), _IN_CHUNK_SIZE):
            chunk = frontier[i : i + _IN_CHUNK_SIZE]
            ph = ",".join("?" for _ in chunk)
            if first_hop:
                chunk_rows = await tx.fetchall(
                    f"SELECT session_id,parent_session_id,depth,session_kind,descriptor_json,result_route_json,lifecycle "
                    f"FROM {port.s} WHERE session_id IN ({ph}) AND tenant_id=? AND principal_id=? "
                    "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
                    (*chunk, tenant_id, principal_id),
                )
            else:
                chunk_rows = await tx.fetchall(
                    f"SELECT session_id,parent_session_id,depth,session_kind,descriptor_json,result_route_json,lifecycle "
                    f"FROM {port.s} WHERE parent_session_id IN ({ph}) AND tenant_id=? AND principal_id=? "
                    "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
                    (*chunk, tenant_id, principal_id),
                )
            rows.extend(chunk_rows)
        first_hop = False
        next_frontier: list[str] = []
        for row in rows:
            sid = str(row["session_id"])
            if sid in visited:
                continue
            if len(visited) >= max_scan_nodes:
                raise CapacityError()
            visited.add(sid)
            if include_roots_in_all or sid not in root_sids:
                all_sids.add(sid)
            # Always continue penetrating non-open intermediates so surviving independent L3+ are reached.
            next_frontier.append(sid)
            eligible = (
                (row["lifecycle"] == "open" and row["session_kind"] == "agent")
                or (include_closed_revivable and _is_closed_revivable_agent(row))
            )
            if eligible:
                try:
                    cfg = json.loads(row["descriptor_json"]).get("config") or {}
                except Exception:
                    cfg = {}
                if isinstance(cfg, Mapping) and "workflow_node" not in cfg:
                    if len(open_nodes) >= max_open_nodes:
                        raise CapacityError()
                    open_nodes.append((
                        int(row["depth"]),
                        sid,
                        str(row["parent_session_id"]) if row["parent_session_id"] is not None else None,
                        dict(cfg),
                    ))
                    check_parents.add(sid)
        frontier = next_frontier
    return _ScannedSubtree(
        all_descendant_sids=all_sids,
        open_agent_nodes=open_nodes,
        all_parent_sids_for_check=check_parents,
    )


def _node_cfg_identity(cfg: Mapping[str, Any]) -> tuple[str | None, list[str], str | None]:
    raw_cs = cfg.get("child_spec")
    cs: Mapping[str, Any] = raw_cs if isinstance(raw_cs, Mapping) else {}
    s_def = cfg.get("specialist_definition") or cs.get("definition") or cfg.get("definition")
    raw_aliases = cfg.get("specialist_definition_aliases")
    aliases = [str(a).strip() for a in raw_aliases if isinstance(a, str) and a.strip()] if isinstance(raw_aliases, (list, tuple)) else []
    s_name = cs.get("name") or cfg.get("name")
    return (
        str(s_def).strip() if isinstance(s_def, str) and s_def.strip() else None,
        aliases,
        str(s_name).strip() if isinstance(s_name, str) and s_name.strip() else None,
    )


def _refresh_local_active_descriptor(worker, sid: str, new_desc: RuntimeDescriptor) -> None:
    if worker is None:
        return
    ctx = getattr(worker, "_active", {}).get(sid)
    if ctx is not None:
        ctx.descriptor = new_desc
        ensure_fn = getattr(worker, "ensure_tool_event_listener", None)
        if ensure_fn is not None:
            ensure_fn(ctx)


def _extract_caller_owner_epoch(loop) -> int | None:
    ctx = getattr(loop, "_runtime_worker_context", None)
    batch = getattr(ctx, "batch", None) if ctx is not None else None
    ep = getattr(batch, "owner_epoch", None) if batch is not None else None
    return int(ep) if isinstance(ep, int) and not isinstance(ep, bool) else None


def like_prefix_pattern(prefix: str) -> str:
    """Return an ANSI SQL ``LIKE ... ESCAPE '!'`` prefix pattern safe across SQLite/PG/MySQL."""
    escaped = prefix.replace("!", "!!").replace("%", "!%").replace("_", "!_")
    return escaped + "%"


async def _is_ancestor_tx(
    tx,
    port,
    start_parent_sid: str | None,
    ancestor_sid: str,
    *,
    tenant_id: str,
    principal_id: str,
) -> bool:
    cur = start_parent_sid
    seen: set[str] = set()
    hops = 0
    while cur is not None and hops < 128:
        if cur == ancestor_sid:
            return True
        if cur in seen:
            return False
        seen.add(cur)
        hops += 1
        row = await tx.fetchone(
            f"SELECT parent_session_id,tenant_id,principal_id FROM {port.s} WHERE session_id=?",
            (cur,),
        )
        if row is None:
            return False
        if str(row["tenant_id"]) != tenant_id or str(row["principal_id"]) != principal_id:
            return False
        cur = str(row["parent_session_id"]) if row["parent_session_id"] is not None else None
    return False


async def _verify_locked_topology_tx(
    tx,
    port,
    *,
    locked_rows: Mapping[str, Mapping[str, Any]],
    expected_meta: Mapping[str, tuple[int, str | None]],
    check_parents: set[str],
    known_all_sids: set[str],
    tenant_id: str,
    principal_id: str,
) -> None:
    """Re-verify locked depths/parents and ensure no concurrent child spawned under locked parents (P1-2)."""
    for sid, (exp_depth, exp_parent) in expected_meta.items():
        lrow = locked_rows.get(sid)
        if lrow is None:
            continue
        cur_parent = str(lrow["parent_session_id"]) if lrow["parent_session_id"] is not None else None
        if int(lrow["depth"]) != exp_depth or cur_parent != exp_parent:
            raise _TopologyChangedRetry
    if check_parents:
        sorted_cp = sorted(check_parents)
        for i in range(0, len(sorted_cp), _IN_CHUNK_SIZE):
            chunk = sorted_cp[i : i + _IN_CHUNK_SIZE]
            ph = ",".join("?" for _ in chunk)
            crows = await tx.fetchall(
                f"SELECT session_id FROM {port.s} "
                f"WHERE parent_session_id IN ({ph}) AND tenant_id=? AND principal_id=? "
                "AND lifecycle='open' AND session_kind='agent'",
                (*chunk, tenant_id, principal_id),
            )
            for cr in crows:
                csid = str(cr["session_id"])
                if csid not in known_all_sids:
                    raise _TopologyChangedRetry


async def subscribe_subtree(
    loop,
    sub_session: str | None = "all",
    subscribe_raw: Any = None,
    *,
    default_coalesce_seconds: int = DEFAULT_COALESCE_SECONDS,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Attach/update query subscription rule(s) across a descendant subtree or all subtrees (deep-first)."""
    from .child_tasks import _resolve_subtree_target, tool_actor
    from .execution_roles import agent_depth_from_facts, require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    caller_ctx = loop._runtime_worker_context
    caller_sid = caller_ctx.session_id
    caller_cfg = plain(caller_ctx.descriptor.config)
    caller_depth = agent_depth_from_facts(caller_ctx.parent_session_id, caller_cfg)
    caller_is_root = caller_ctx.parent_session_id is None
    owner_epoch = _extract_caller_owner_epoch(loop)

    clean_sid = str(sub_session).strip() if sub_session is not None else ""
    is_all = (not clean_sid) or (clean_sid.lower() == "all")

    target_ref: TargetRef | None = None
    target_depth: int | None = None
    if not is_all:
        _, target_ref, target_row, target_cfg = await _resolve_subtree_target(
            loop, clean_sid, allow_self=False, exact_only=True,
        )
        if target_row["lifecycle"] != "open":
            raise RuntimeRequestError("session_closed", f"target session {clean_sid} is not open")
        if target_row["session_kind"] != "agent" or "workflow_node" in target_cfg:
            raise RuntimeRequestError("forbidden", "subscribe target must be a non-workflow agent session")
        target_depth = int(target_row["depth"])

    records = parse_subscribe_input(
        subscribe_raw,
        caller_sid=caller_sid,
        caller_is_root=caller_is_root,
        caller_depth=caller_depth,
        target_depth=target_depth,
        action="subscribe",
        sub_session_is_all=is_all,
        default_coalesce_seconds=default_coalesce_seconds,
        now_ms=now_ms,
    )
    if not records:
        raise RuntimeRequestError("invalid_options", "subscribe requires at least one valid rule")

    port = loop._runtime_worker.inputs
    now_sql = port._now_sql()
    eff_now = _now_ms(now_ms)
    updated_descriptors: list[tuple[str, RuntimeDescriptor]] = []
    updated_sessions_count = 0
    active_count = 0

    for _attempt in range(_MAX_LOCK_RETRIES):
        updated_descriptors = []
        updated_sessions_count = 0
        active_count = 0
        all_active_caller_sub_ids: set[str] = set()
        try:
            async with port.db.transaction() as tx:
                any_future_on = any(r.include_future for r in records)
                if is_all:
                    direct_rows = await tx.fetchall(
                        f"SELECT session_id FROM {port.s} "
                        "WHERE parent_session_id=? AND tenant_id=? AND principal_id=? "
                        "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
                        (caller_sid, actor.tenant_id, actor.principal_id),
                    )
                    scan = await _scan_subtree_tx(
                        tx, port,
                        root_sids=[str(r["session_id"]) for r in direct_rows],
                        tenant_id=actor.tenant_id,
                        principal_id=actor.principal_id,
                        include_roots_in_all=True,
                        include_closed_revivable=any_future_on,
                    )
                else:
                    assert target_ref is not None
                    scan = await _scan_subtree_tx(
                        tx, port,
                        root_sids=[target_ref.session_id],
                        tenant_id=actor.tenant_id,
                        principal_id=actor.principal_id,
                        include_roots_in_all=True,
                        include_closed_revivable=any_future_on,
                    )

                write_caller_seed = is_all and any_future_on

                # Decide which open nodes to lock (Design 217: depth DESC, session_id ASC; target after descendants; caller last).
                lock_plan: list[tuple[int, str, str | None]] = [
                    (d, sid, psid) for d, sid, psid, _ in scan.open_agent_nodes
                ]
                lock_plan.sort(key=lambda t: (-t[0], t[1]))
                target_in_scan = False
                if not is_all and target_ref is not None:
                    target_in_scan = any(sid == target_ref.session_id for _, sid, _ in lock_plan)
                    if not target_in_scan:
                        assert target_depth is not None
                        # Place missing/closed target AFTER all strict open descendants and BEFORE caller_sid
                        # so Design 217 deep-first lock order is strictly preserved even if target was promoted+closed.
                        lock_plan.append((target_depth, target_ref.session_id, None))
                # Always lock caller_sid LAST for open/owner_epoch lease fencing (D290-P0-3).
                lock_plan.append((caller_depth, caller_sid, caller_ctx.parent_session_id))

                locked_rows: dict[str, Mapping[str, Any]] = {}
                expected_meta: dict[str, tuple[int, str | None]] = {}
                for exp_d, sid, exp_p in lock_plan:
                    try:
                        lrow = await port.db.dialect.lock_state(tx, port.s, sid)
                    except ValueError:
                        continue
                    locked_rows[sid] = lrow
                    if sid != caller_sid and (target_in_scan or is_all or (target_ref is not None and sid != target_ref.session_id)):
                        expected_meta[sid] = (exp_d, exp_p)

                c_locked = locked_rows.get(caller_sid)
                # Check owner_epoch FIRST so a concurrently closed leased caller raises SessionLeaseLost
                # (aborting the zombie turn) rather than RuntimeRequestError('session_closed') caught as ValueError!
                if owner_epoch is not None and (
                    c_locked is None
                    or c_locked["lifecycle"] != "open"
                    or c_locked["execution_state"] != "running"
                    or int(c_locked["owner_epoch"]) != owner_epoch
                ):
                    raise SessionLeaseLost(caller_sid)
                if c_locked is None or c_locked["lifecycle"] != "open":
                    raise RuntimeRequestError("session_closed", "caller session is not open")

                actual_caller_depth = int(c_locked["depth"])
                actual_caller_is_root = c_locked["parent_session_id"] is None
                depth_drifted = (actual_caller_depth != caller_depth) or (actual_caller_is_root != caller_is_root)
                if depth_drifted:
                    caller_depth = actual_caller_depth
                    caller_is_root = actual_caller_is_root

                if not is_all and target_ref is not None:
                    t_locked = locked_rows.get(target_ref.session_id)
                    if t_locked is None or t_locked["lifecycle"] != "open":
                        raise RuntimeRequestError(
                            "session_closed",
                            f"target session {target_ref.session_id} is not open",
                        )
                    t_desc = json.loads(t_locked["descriptor_json"])
                    t_cfg = t_desc.get("config") if isinstance(t_desc, dict) else {}
                    if t_locked["session_kind"] != "agent" or (isinstance(t_cfg, dict) and "workflow_node" in t_cfg):
                        raise RuntimeRequestError("forbidden", "subscribe target must be a non-workflow agent session")
                    if (
                        str(t_locked["tenant_id"]) != actor.tenant_id
                        or str(t_locked["principal_id"]) != actor.principal_id
                        or not await _is_ancestor_tx(
                            tx, port,
                            str(t_locked["parent_session_id"]) if t_locked["parent_session_id"] is not None else None,
                            caller_sid,
                            tenant_id=actor.tenant_id,
                            principal_id=actor.principal_id,
                        )
                    ):
                        raise RuntimeRequestError(
                            "forbidden",
                            f"target session {target_ref.session_id} is not a descendant of caller",
                        )
                    actual_target_depth = int(t_locked["depth"])
                    if target_depth is not None and actual_target_depth != target_depth:
                        target_depth = actual_target_depth
                        depth_drifted = True

                if depth_drifted:
                    records = parse_subscribe_input(
                        subscribe_raw,
                        caller_sid=caller_sid,
                        caller_is_root=caller_is_root,
                        caller_depth=caller_depth,
                        target_depth=target_depth,
                        action="subscribe",
                        sub_session_is_all=is_all,
                        default_coalesce_seconds=default_coalesce_seconds,
                        now_ms=now_ms,
                    )
                    raise _TopologyChangedRetry

                check_parents = set(scan.all_parent_sids_for_check)
                known_all = set(scan.all_descendant_sids)
                if write_caller_seed:
                    check_parents.add(caller_sid)
                    known_all.add(caller_sid)

                await _verify_locked_topology_tx(
                    tx, port,
                    locked_rows=locked_rows,
                    expected_meta=expected_meta,
                    check_parents=check_parents,
                    known_all_sids=known_all,
                    tenant_id=actor.tenant_id,
                    principal_id=actor.principal_id,
                )

                if is_all and not write_caller_seed and c_locked is not None:
                    try:
                        c_raw_desc = json.loads(c_locked["descriptor_json"])
                        c_raw_cfg = c_raw_desc.get("config") if isinstance(c_raw_desc, dict) else {}
                        for r_seed in parse_persisted_subscriptions(
                            c_raw_cfg.get("event_subscriptions") if isinstance(c_raw_cfg, dict) else None,
                        ):
                            if r_seed.subscriber_session_id == caller_sid and (
                                r_seed.expires_at_ms is None or eff_now < r_seed.expires_at_ms
                            ):
                                all_active_caller_sub_ids.add(r_seed.sub_id)
                    except Exception:
                        pass

                for exp_d, sid, _ in lock_plan:
                    locked = locked_rows.get(sid)
                    is_closed_rev = (
                        locked is not None
                        and sid != caller_sid
                        and (target_ref is None or sid != target_ref.session_id)
                        and any_future_on
                        and _is_closed_revivable_agent(locked)
                    )
                    if locked is None or (locked["lifecycle"] != "open" and not is_closed_rev) or locked["session_kind"] != "agent":
                        continue
                    raw_desc = json.loads(locked["descriptor_json"])
                    cfg = dict(raw_desc.get("config") or {})
                    if "workflow_node" in cfg:
                        continue

                    if sid == caller_sid:
                        if not write_caller_seed:
                            continue
                        applicable = [r for r in records if r.include_future]
                    elif is_closed_rev:
                        applicable = [
                            r for r in records
                            if r.include_future and (r.max_depth is None or exp_d <= r.max_depth)
                        ]
                    else:
                        s_def, s_aliases, s_name = _node_cfg_identity(cfg)
                        applicable = []
                        for r in records:
                            if r.include_future:
                                if r.max_depth is None or exp_d <= r.max_depth:
                                    applicable.append(r)
                            else:
                                # Snapshot mode (future:off): attach ONLY to matching existing nodes
                                if r.min_depth <= exp_d and (r.max_depth is None or exp_d <= r.max_depth):
                                    if _matches_identity(
                                        r,
                                        source_definition=s_def,
                                        source_definition_aliases=s_aliases,
                                        source_name=s_name,
                                    ):
                                        applicable.append(r)
                    if not applicable:
                        for r_ex in parse_persisted_subscriptions(cfg.get("event_subscriptions")):
                            if r_ex.subscriber_session_id == caller_sid and (
                                r_ex.expires_at_ms is None or eff_now < r_ex.expires_at_ms
                            ):
                                all_active_caller_sub_ids.add(r_ex.sub_id)
                        continue

                    def _apply(
                        desc_obj: dict[str, Any],
                        rules: Sequence[EventSubscriptionRecord],
                        *,
                        _eff_now: int = eff_now,
                        _silent_cap: bool = is_closed_rev,
                    ) -> tuple[RuntimeDescriptor, list[EventSubscriptionRecord]]:
                        dcfg = dict(desc_obj.get("config") or {})
                        cur_list = list(parse_persisted_subscriptions(dcfg.get("event_subscriptions")))
                        # D290-P1-1: prune expired TTL rules before merging and quota checking.
                        nmap: dict[tuple[str, str], EventSubscriptionRecord] = {
                            (r.subscriber_session_id, r.sub_id): r
                            for r in cur_list
                            if r.expires_at_ms is None or _eff_now < r.expires_at_ms
                        }
                        for r in rules:
                            if r.expires_at_ms is not None and _eff_now >= r.expires_at_ms:
                                continue
                            nmap[(r.subscriber_session_id, r.sub_id)] = r
                        final_list = list(nmap.values())
                        if _silent_cap:
                            final_list = _enforce_subscription_quotas_silently(final_list)
                        else:
                            _check_subscription_quotas(final_list)
                        dcfg["event_subscriptions"] = [r.to_dict() for r in final_list]
                        return RuntimeDescriptor(**{**desc_obj, "config": dcfg}), final_list

                    new_desc, new_list = _apply(raw_desc, applicable)
                    new_json = canonical(new_desc)
                    new_hash = sha256_canonical(new_desc)
                    raw_next = locked["next_descriptor_json"]
                    lc_guard = "closed" if is_closed_rev else "open"
                    if raw_next:
                        staged_desc, _ = _apply(json.loads(raw_next), applicable)
                        await tx.execute(
                            f"UPDATE {port.s} SET descriptor_json=?,descriptor_hash=?,"
                            f"next_descriptor_json=?,next_descriptor_hash=?,updated_at={now_sql} "
                            f"WHERE session_id=? AND lifecycle='{lc_guard}'",
                            (new_json, new_hash, canonical(staged_desc), sha256_canonical(staged_desc), sid),
                        )
                    else:
                        await tx.execute(
                            f"UPDATE {port.s} SET descriptor_json=?,descriptor_hash=?,updated_at={now_sql} "
                            f"WHERE session_id=? AND lifecycle='{lc_guard}'",
                            (new_json, new_hash, sid),
                        )
                    updated_sessions_count += 1
                    updated_descriptors.append((sid, new_desc))
                    for r in new_list:
                        if r.subscriber_session_id == caller_sid and (
                            r.expires_at_ms is None or eff_now < r.expires_at_ms
                        ):
                            all_active_caller_sub_ids.add(r.sub_id)
                active_count = len(all_active_caller_sub_ids)
            break
        except _TopologyChangedRetry:
            if _attempt == _MAX_LOCK_RETRIES - 1:
                raise RuntimeRequestError("request_conflict", "concurrent subtree mutation during subscribe") from None
            continue
        except Exception as exc:
            if _attempt < _MAX_LOCK_RETRIES - 1 and _is_deadlock_exc(port.db.dialect.name, exc):
                continue
            raise

    for sid, new_desc in updated_descriptors:
        _refresh_local_active_descriptor(loop._runtime_worker, sid, new_desc)

    return {
        "action": "subscribe",
        "sub_session": "all" if is_all else target_ref.session_id,  # type: ignore[union-attr]
        "sub_id": records[0].sub_id if len(records) == 1 else None,
        "sub_ids": [r.sub_id for r in records],
        "rules": summarize_active_subscriptions([r.to_dict() for r in records], now_ms=eff_now),
        "updated_sessions": updated_sessions_count,
        "active_count": active_count,
    }


async def unsubscribe_subtree(
    loop,
    sub_session: str | None = "all",
    *,
    sub_id: str | Sequence[str] | None = None,
    subscribe_raw: Any = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Remove caller-owned subscriptions (by sub_id, exact rule expression, or '*') and void pending inbox remnants."""
    from .child_tasks import _resolve_subtree_target, tool_actor
    from .execution_roles import agent_depth_from_facts, require_orchestration

    await require_orchestration(loop, "subagent")
    _, actor = await tool_actor(loop)
    caller_ctx = loop._runtime_worker_context
    caller_sid = caller_ctx.session_id
    caller_cfg = plain(caller_ctx.descriptor.config)
    caller_depth = agent_depth_from_facts(caller_ctx.parent_session_id, caller_cfg)
    caller_is_root = caller_ctx.parent_session_id is None
    owner_epoch = _extract_caller_owner_epoch(loop)

    clean_sid = str(sub_session).strip() if sub_session is not None else ""
    is_all = (not clean_sid) or (clean_sid.lower() == "all")

    target_ref: TargetRef | None = None
    target_depth: int | None = None
    if not is_all:
        _, target_ref, target_row, target_cfg = await _resolve_subtree_target(
            loop, clean_sid, allow_self=False, exact_only=True,
        )
        if target_row["session_kind"] != "agent" or "workflow_node" in target_cfg:
            raise RuntimeRequestError("forbidden", "unsubscribe target must be a non-workflow agent session")
        target_depth = int(target_row["depth"])

    # Determine exact removal sub_id set (None = wildcard '*' remove all caller rules)
    remove_ids: set[str] | None = None
    explicit_wildcard = False
    if sub_id is not None:
        if isinstance(sub_id, str):
            s = sub_id.strip()
            if not s:
                raise RuntimeRequestError("invalid_options", "sub_id cannot be an empty string (use '*' or omit to clear all)")
            if s == "*":
                explicit_wildcard = True
            else:
                remove_ids = {s}
        elif isinstance(sub_id, (list, tuple, set)):
            if len(sub_id) == 0:
                raise RuntimeRequestError("invalid_options", "sub_id list cannot be empty (use '*' or omit to clear all)")
            parsed_ids: set[str] = set()
            for item in sub_id:
                if not isinstance(item, str) or not item.strip():
                    raise RuntimeRequestError("invalid_options", "sub_id entries must be non-empty strings")
                if item.strip() == "*":
                    explicit_wildcard = True
                    parsed_ids.clear()
                    break
                parsed_ids.add(item.strip())
            if not explicit_wildcard:
                remove_ids = parsed_ids
        else:
            raise RuntimeRequestError("invalid_options", "sub_id must be a string or list of strings")

    if subscribe_raw is not None:
        compiled = parse_subscribe_input(
            subscribe_raw,
            caller_sid=caller_sid,
            caller_is_root=caller_is_root,
            caller_depth=caller_depth,
            target_depth=target_depth,
            action="unsubscribe",
            sub_session_is_all=is_all,
            now_ms=now_ms,
        )
        compiled_ids = {r.sub_id for r in compiled}
        if not explicit_wildcard:
            if remove_ids is None:
                remove_ids = compiled_ids
            else:
                remove_ids |= compiled_ids

    port = loop._runtime_worker.inputs
    now_sql = port._now_sql()
    eff_now = _now_ms(now_ms)
    updated_descriptors: list[tuple[str, RuntimeDescriptor]] = []
    updated_sessions_count = 0
    removed_sub_ids: set[str] = set()
    removed_rules = 0
    voided_inbox = 0
    pruned_inbox = 0
    remaining_coalesced = 0
    remaining_rules_map: dict[str, EventSubscriptionRecord] = {}

    for _attempt in range(_MAX_LOCK_RETRIES):
        updated_descriptors = []
        updated_sessions_count = 0
        removed_sub_ids = set()
        removed_rules = 0
        voided_inbox = 0
        pruned_inbox = 0
        remaining_coalesced = 0
        remaining_rules_map = {}
        try:
            async with port.db.transaction() as tx:
                if is_all:
                    direct_rows = await tx.fetchall(
                        f"SELECT session_id FROM {port.s} "
                        "WHERE parent_session_id=? AND tenant_id=? AND principal_id=? "
                        "ORDER BY CASE WHEN lifecycle='open' THEN 0 ELSE 1 END, depth ASC, session_id ASC",
                        (caller_sid, actor.tenant_id, actor.principal_id),
                    )
                    scan = await _scan_subtree_tx(
                        tx, port,
                        root_sids=[str(r["session_id"]) for r in direct_rows],
                        tenant_id=actor.tenant_id,
                        principal_id=actor.principal_id,
                        include_roots_in_all=True,
                        include_closed_revivable=True,
                    )
                else:
                    assert target_ref is not None
                    scan = await _scan_subtree_tx(
                        tx, port,
                        root_sids=[target_ref.session_id],
                        tenant_id=actor.tenant_id,
                        principal_id=actor.principal_id,
                        include_roots_in_all=True,
                        include_closed_revivable=True,
                    )

                all_descendant_sids = set(scan.all_descendant_sids)
                if not is_all and target_ref is not None:
                    all_descendant_sids.add(target_ref.session_id)

                # Design 217 deep-first lock order: descendants DESC, then caller_sid LAST.
                lock_plan: list[tuple[int, str, str | None]] = [
                    (d, sid, psid) for d, sid, psid, _ in scan.open_agent_nodes
                ]
                lock_plan.sort(key=lambda t: (-t[0], t[1]))

                locked_rows: dict[str, Mapping[str, Any]] = {}
                expected_meta: dict[str, tuple[int, str | None]] = {}
                for exp_d, sid, exp_p in lock_plan:
                    try:
                        lrow = await port.db.dialect.lock_state(tx, port.s, sid)
                    except ValueError:
                        continue
                    locked_rows[sid] = lrow
                    expected_meta[sid] = (exp_d, exp_p)

                # Lock caller_sid LAST (shallowest node) for seed removal + inbox cleanup.
                try:
                    caller_locked = await port.db.dialect.lock_state(tx, port.s, caller_sid)
                except ValueError:
                    caller_locked = None
                if caller_locked is not None:
                    locked_rows[caller_sid] = caller_locked
                if owner_epoch is not None and (
                    caller_locked is None
                    or caller_locked["lifecycle"] != "open"
                    or caller_locked["execution_state"] != "running"
                    or int(caller_locked["owner_epoch"]) != owner_epoch
                ):
                    raise SessionLeaseLost(caller_sid)

                if not is_all and target_ref is not None:
                    t_row_tx = locked_rows.get(target_ref.session_id)
                    if t_row_tx is None:
                        t_row_tx = await tx.fetchone(
                            f"SELECT parent_session_id,tenant_id,principal_id FROM {port.s} WHERE session_id=?",
                            (target_ref.session_id,),
                        )
                    if t_row_tx is not None:
                        if (
                            str(t_row_tx["tenant_id"]) != actor.tenant_id
                            or str(t_row_tx["principal_id"]) != actor.principal_id
                            or not await _is_ancestor_tx(
                                tx, port,
                                str(t_row_tx["parent_session_id"]) if t_row_tx["parent_session_id"] is not None else None,
                                caller_sid,
                                tenant_id=actor.tenant_id,
                                principal_id=actor.principal_id,
                            )
                        ):
                            raise RuntimeRequestError(
                                "forbidden",
                                f"target session {target_ref.session_id} is not a descendant of caller",
                            )

                check_parents = set(scan.all_parent_sids_for_check)
                known_all = set(all_descendant_sids)
                if is_all:
                    check_parents.add(caller_sid)
                    known_all.add(caller_sid)

                await _verify_locked_topology_tx(
                    tx, port,
                    locked_rows=locked_rows,
                    expected_meta=expected_meta,
                    check_parents=check_parents,
                    known_all_sids=known_all,
                    tenant_id=actor.tenant_id,
                    principal_id=actor.principal_id,
                )

                # Nodes whose descriptors need pruning (descendants + caller_sid if sub_session="all")
                prune_sids = [sid for _, sid, _ in lock_plan]
                if is_all and caller_locked is not None:
                    prune_sids.append(caller_sid)

                for sid in prune_sids:
                    locked = locked_rows.get(sid)
                    is_closed_rev = (
                        locked is not None
                        and sid != caller_sid
                        and _is_closed_revivable_agent(locked)
                    )
                    if locked is None or (locked["lifecycle"] != "open" and not is_closed_rev) or locked["session_kind"] != "agent":
                        continue
                    raw_desc = json.loads(locked["descriptor_json"])
                    cfg = dict(raw_desc.get("config") or {})
                    if "workflow_node" in cfg:
                        continue
                    raw_subs = cfg.get("event_subscriptions")
                    raw_next = locked["next_descriptor_json"]

                    def _filter_subs(
                        raw_val: Any,
                        *,
                        _removed_sub_ids: set[str] = removed_sub_ids,
                        _remaining_rules_map: dict[str, EventSubscriptionRecord] = remaining_rules_map,
                        _record_metrics: bool = True,
                    ) -> tuple[list[dict[str, Any]], int, bool, list[EventSubscriptionRecord]]:
                        if raw_val is None:
                            return [], 0, False, []
                        cur_list = list(parse_persisted_subscriptions(raw_val))
                        kept_recs: list[EventSubscriptionRecord] = []
                        rem_cnt = 0
                        for r in cur_list:
                            matches_caller = r.subscriber_session_id == caller_sid
                            matches_id = remove_ids is None or r.sub_id in remove_ids
                            if matches_caller and matches_id:
                                rem_cnt += 1
                                if _record_metrics:
                                    _removed_sub_ids.add(r.sub_id)
                            else:
                                kept_recs.append(r)
                                if _record_metrics and r.subscriber_session_id == caller_sid:
                                    _remaining_rules_map[r.sub_id] = r
                        kept_dicts = [r.to_dict() for r in kept_recs]
                        changed = rem_cnt > 0 or not isinstance(raw_val, list) or len(kept_dicts) != len(raw_val)
                        return kept_dicts, rem_cnt, changed, kept_recs

                    next_changed = False
                    staged_json: str | None = None
                    staged_hash: str | None = None
                    if raw_next:
                        next_raw_obj = json.loads(raw_next)
                        next_cfg = dict(next_raw_obj.get("config") or {})
                        n_kept, _, n_chg, _ = _filter_subs(
                            next_cfg.get("event_subscriptions"), _record_metrics=False,
                        )
                        if n_chg:
                            if n_kept:
                                next_cfg["event_subscriptions"] = n_kept
                            else:
                                next_cfg.pop("event_subscriptions", None)
                            staged_desc = RuntimeDescriptor(**{**next_raw_obj, "config": next_cfg})
                            staged_json = canonical(staged_desc)
                            staged_hash = sha256_canonical(staged_desc)
                            next_changed = True

                    c_kept, rem_here, cur_changed, _ = _filter_subs(raw_subs)
                    new_desc: RuntimeDescriptor | None = None
                    if cur_changed:
                        if c_kept:
                            cfg["event_subscriptions"] = c_kept
                        else:
                            cfg.pop("event_subscriptions", None)
                        new_desc = RuntimeDescriptor(**{**raw_desc, "config": cfg})

                    if cur_changed or next_changed:
                        cur_json = canonical(new_desc) if new_desc is not None else locked["descriptor_json"]
                        cur_hash = sha256_canonical(new_desc) if new_desc is not None else locked["descriptor_hash"]
                        lc_guard = "closed" if is_closed_rev else "open"
                        if next_changed:
                            await tx.execute(
                                f"UPDATE {port.s} SET descriptor_json=?,descriptor_hash=?,"
                                f"next_descriptor_json=?,next_descriptor_hash=?,updated_at={now_sql} "
                                f"WHERE session_id=? AND lifecycle='{lc_guard}'",
                                (cur_json, cur_hash, staged_json, staged_hash, sid),
                            )
                        else:
                            await tx.execute(
                                f"UPDATE {port.s} SET descriptor_json=?,descriptor_hash=?,updated_at={now_sql} "
                                f"WHERE session_id=? AND lifecycle='{lc_guard}'",
                                (cur_json, cur_hash, sid),
                            )
                        updated_sessions_count += 1
                        if new_desc is not None:
                            updated_descriptors.append((sid, new_desc))
                        removed_rules += rem_here

                # Inbox cleanup on caller_sid (covers BOTH wake=0 and un-claimed wake=1 rows, P1-4 / R2-1).
                if caller_locked is not None:
                    q_rows = await tx.fetchall(
                        f"SELECT id,item_id,wake,content_json,content_bytes,meta_json FROM {port.q} "
                        "WHERE session_id=? AND status='pending' AND item_id LIKE ? ESCAPE '!' ORDER BY id ASC",
                        (caller_sid, like_prefix_pattern(SUB_EVT_ID_PREFIX)),
                    )
                    void_ids: list[int] = []
                    void_bytes = 0
                    void_wakes = 0
                    for qr in q_rows:
                        if not str(qr["item_id"] or "").startswith(SUB_EVT_ID_PREFIX):
                            continue
                        q_wake = int(qr["wake"] or 0)
                        meta, err = parse_sub_evt_row_meta(qr)
                        if err is not None or meta is None:
                            void_ids.append(int(qr["id"]))
                            void_bytes += int(qr["content_bytes"] or 0)
                            void_wakes += q_wake
                            continue
                        raw_sub_evt = meta.get("sub_evt")
                        sub_evt: dict[str, Any] = raw_sub_evt if isinstance(raw_sub_evt, dict) else {}
                        src_sid = sub_evt.get("source_session_id")
                        is_coalesced = meta.get("coalesce_due_ms") is not None
                        in_scope = is_all or (isinstance(src_sid, str) and src_sid in all_descendant_sids)
                        if in_scope:
                            if remove_ids is None:
                                void_ids.append(int(qr["id"]))
                                void_bytes += int(qr["content_bytes"] or 0)
                                void_wakes += q_wake
                                continue
                            sub_ids = sub_evt.get("sub_ids")
                            if isinstance(sub_ids, list) and any(x in remove_ids for x in sub_ids):
                                new_sub_ids = [x for x in sub_ids if x not in remove_ids]
                                if not new_sub_ids:
                                    void_ids.append(int(qr["id"]))
                                    void_bytes += int(qr["content_bytes"] or 0)
                                    void_wakes += q_wake
                                    continue
                                sub_evt["sub_ids"] = new_sub_ids
                                meta["sub_evt"] = sub_evt
                                await tx.execute(
                                    f"UPDATE {port.q} SET meta_json=? WHERE session_id=? AND id=?",
                                    (canonical(meta), caller_sid, int(qr["id"])),
                                )
                                pruned_inbox += 1
                        if is_coalesced and q_wake == 0:
                            remaining_coalesced += 1

                    if void_ids:
                        for i in range(0, len(void_ids), _IN_CHUNK_SIZE):
                            chunk = void_ids[i : i + _IN_CHUNK_SIZE]
                            ph = ",".join("?" for _ in chunk)
                            await tx.execute(
                                f"UPDATE {port.q} SET status='void',terminal_status='cancelled',cancel_by='removed',"
                                "error_code='unsubscribed',delivered_send_index=NULL,delivered_seq=NULL,"
                                "delivered_at=NULL,result_send_index=NULL,completed_at=? "
                                f"WHERE session_id=? AND status='pending' AND id IN ({ph})",
                                (eff_now, caller_sid, *chunk),
                            )
                        p_cnt = len(void_ids)
                        # Note 1: execution_state=CASE ... MUST precede wake_pending_count=... for MySQL!
                        # Never decrement monotonic wake_inbox_seq.
                        await tx.execute(
                            f"UPDATE {port.s} SET "
                            "execution_state=CASE WHEN execution_state='queued' AND wake_pending_count<=? "
                            "THEN 'idle' ELSE execution_state END,"
                            "wake_pending_count=CASE WHEN wake_pending_count>=? THEN wake_pending_count-? ELSE 0 END,"
                            "pending_count=CASE WHEN pending_count>=? THEN pending_count-? ELSE 0 END,"
                            "pending_bytes=CASE WHEN pending_bytes>=? THEN pending_bytes-? ELSE 0 END,"
                            f"updated_at={now_sql} "
                            "WHERE session_id=?",
                            (
                                void_wakes,
                                void_wakes, void_wakes,
                                p_cnt, p_cnt,
                                void_bytes, void_bytes,
                                caller_sid,
                            ),
                        )
                        voided_inbox = len(void_ids)
            break
        except _TopologyChangedRetry:
            if _attempt == _MAX_LOCK_RETRIES - 1:
                raise RuntimeRequestError("request_conflict", "concurrent subtree mutation during unsubscribe") from None
            continue
        except Exception as exc:
            if _attempt < _MAX_LOCK_RETRIES - 1 and _is_deadlock_exc(port.db.dialect.name, exc):
                continue
            raise

    for sid, new_desc in updated_descriptors:
        _refresh_local_active_descriptor(loop._runtime_worker, sid, new_desc)

    if remaining_coalesced == 0 and loop._runtime_worker is not None:
        tasks = getattr(loop._runtime_worker, "_event_coalesce_tasks", None)
        if isinstance(tasks, dict):
            old = tasks.pop(caller_sid, None)
            if old is not None and not old.done():
                old.cancel()
        due_map = getattr(loop._runtime_worker, "_event_coalesce_due", None)
        if isinstance(due_map, dict):
            due_map.pop(caller_sid, None)
        closing_set = getattr(loop._runtime_worker, "_closing_coalesce_sids", None)
        if isinstance(closing_set, set):
            closing_set.discard(caller_sid)

    return {
        "action": "unsubscribe",
        "sub_session": "all" if is_all else target_ref.session_id,  # type: ignore[union-attr]
        "removed_sub_ids": sorted(removed_sub_ids),
        "updated_sessions": updated_sessions_count,
        "removed_rules": removed_rules,
        "voided_pending_events": voided_inbox,
        "pruned_pending_events": pruned_inbox,
        "remaining_coalesced": remaining_coalesced,
        "remaining_rules": summarize_active_subscriptions(
            [r.to_dict() for r in remaining_rules_map.values()], now_ms=eff_now,
        ),
    }


__all__ = [
    "DEFAULT_COALESCE_SECONDS",
    "DEFAULT_SUBSCRIPTION_EVENTS",
    "MAX_COALESCE_SECONDS",
    "MAX_SUBSCRIPTIONS_PER_SESSION",
    "MAX_SUBSCRIPTIONS_PER_SUBSCRIBER",
    "MAX_TOOL_EVENTS_PER_SEND",
    "MAX_TOOLS_WHITELIST",
    "MAX_TOTAL_SUBSCRIPTIONS_PER_SESSION",
    "MAX_TTL_SECONDS",
    "SUB_EVT_ID_PREFIX",
    "VALID_DELIVERIES",
    "VALID_SUBSCRIPTION_EVENTS",
    "VALID_WAKE_MODES",
    "AggregatedDelivery",
    "EventSubscriptionRecord",
    "EventWakeHook",
    "EventWakeHookContext",
    "aggregate_matching_rules",
    "emit_post_final_events",
    "emit_subtree_event",
    "format_subtree_event_envelope",
    "has_matching_tool_subscriptions",
    "merge_inherited_subscriptions",
    "normalize_send_index",
    "parse_persisted_subscriptions",
    "parse_sub_evt_row_meta",
    "parse_subscribe_input",
    "shift_subscriptions_for_depth_change",
    "subscribe_subtree",
    "subtree_event_message_id",
    "summarize_active_subscriptions",
    "unsubscribe_subtree",
]
