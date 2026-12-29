"""Symmetric bidirectional cross-agent communication (Design 265 / 276 / 291: ``message_agent``).

Provides pluggable topology authorization (default: :class:`AdjacentParentChildPolicy`)
and an optional host ``parent_wake_hook`` so host applications can preserve main-session
alert routing (``sub_alert:`` non-fused 3-step wake) without duplicating messaging logic.

Design 291: ``message_agent`` is strictly non-blocking — it never suspends a child loop
into ``waiting_continuation`` and never withholds ``AGENT_RESULT``. Child -> parent calls
stamp ``last_outbound_msg_seq`` / ``last_outbound_msg_id`` before delivery (compensated on
``RuntimeRequestError``), enabling ``final()`` to attach an unclosed-message notice and
grant ``rewake_quota = 1`` on ``auto_close=True`` sessions.
"""
from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from power_loop.agent.runtime_types import (
    MessageRef,
    RuntimeDescriptor,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    canonical,
    plain,
    sha256_canonical,
)

from .child_tasks import tool_actor
from .execution_roles import agent_depth_from_facts, finite_delegation, role_from_facts

VALID_MESSAGE_KINDS = (
    "question",
    "conflict",
    "missing_context",
    "heads_up",
    "progress",
    "reply",
    "instruction",
)
VALID_DELIVERY_MODES = ("follow_up", "steer")


@dataclass(frozen=True)
class MessageAuthorization:
    direction: str  # "child_to_parent" | "parent_to_child"
    target: TargetRef
    target_row: Mapping[str, Any]


@dataclass(frozen=True)
class MessageParentHookContext:
    loop: Any
    caller_sid: str
    caller_agent_depth: int
    caller_name: str | None
    caller_descriptor: RuntimeDescriptor
    caller_send_index: int
    caller_start_input_id: str | None
    parent_target: TargetRef
    parent_row: Mapping[str, Any]
    envelope_text: str
    payload: dict[str, Any]
    default_message_id: str
    host_actor: TrustedActor
    call_ref: MessageRef
    tool_call_id: str
    delivery: str  # "follow_up" | "steer"
    kind: str
    note: str | None


ParentWakeHook = Callable[[MessageParentHookContext], Awaitable[dict[str, Any] | None]]


@runtime_checkable
class AgentMessagePolicy(Protocol):
    async def authorize_message(
        self,
        *,
        port,
        caller_sid: str,
        caller_parent_sid: str | None,
        caller_kind: str,
        caller_config: Mapping[str, Any],
        actor: TrustedActor,
        target: str,
    ) -> MessageAuthorization: ...


class AdjacentParentChildPolicy:
    """Default topology rule: only direct parent <-> child agent edges may message each other."""

    async def authorize_message(
        self,
        *,
        port,
        caller_sid: str,
        caller_parent_sid: str | None,
        caller_kind: str,
        caller_config: Mapping[str, Any],
        actor: TrustedActor,
        target: str,
    ) -> MessageAuthorization:
        caller_role = role_from_facts(caller_parent_sid, caller_kind, caller_config)
        if caller_kind != "agent" or caller_role not in ("main", "subagent"):
            raise RuntimeRequestError("forbidden", "execution_role_forbids_message_agent")

        clean_target = str(target or "").strip()
        if not clean_target:
            raise RuntimeRequestError("invalid_options", "target_session_id is required")

        if clean_target == "parent":
            if caller_parent_sid is None:
                raise RuntimeRequestError(
                    "forbidden",
                    "main/root agent has no parent session; use user-facing messaging tools instead",
                )
            parent_row = await port.db.fetchone(
                f"SELECT * FROM {port.s} WHERE session_id=?",
                (caller_parent_sid,),
            )
            if parent_row is None:
                raise RuntimeRequestError("not_found", "parent session not found")
            if (
                parent_row["tenant_id"] != actor.tenant_id
                or parent_row["principal_id"] != actor.principal_id
            ):
                raise RuntimeRequestError("forbidden", "parent tenant/principal mismatch")
            if parent_row["lifecycle"] == "suspended":
                raise RuntimeRequestError("session_suspended", "parent session is suspended")
            if parent_row["lifecycle"] != "open":
                raise RuntimeRequestError("session_closed", "parent session is not open")
            parent_cfg = json.loads(parent_row["descriptor_json"]).get("config") or {}
            if parent_row["session_kind"] != "agent" or "workflow_node" in parent_cfg:
                raise RuntimeRequestError("forbidden", "parent session is not a messageable agent")
            return MessageAuthorization(
                direction="child_to_parent",
                target=TargetRef(port.store.store_id, caller_parent_sid),
                target_row=dict(parent_row),
            )

        if clean_target == caller_sid:
            raise RuntimeRequestError("forbidden", "cannot send message to own session")

        child_target = TargetRef(port.store.store_id, clean_target)
        child_row = await port.authorize(port.db, child_target, actor)
        child_cfg = json.loads(child_row["descriptor_json"]).get("config") or {}
        if (
            child_row["parent_session_id"] != caller_sid
            or child_row["session_kind"] != "agent"
            or "workflow_node" in child_cfg
        ):
            raise RuntimeRequestError(
                "forbidden",
                "message_agent target_session_id must be 'parent' or a direct agent child session",
            )
        # Design 291: defer closed/suspended checks on parent_to_child to port.accept() so
        # (1) idempotent retries always hit existing_id before lifecycle errors, and
        # (2) closed(rewake_quota >= 1) children atomically reopen inside accept().
        return MessageAuthorization(
            direction="parent_to_child",
            target=child_target,
            target_row=dict(child_row),
        )


def format_agent_message_envelope(payload: Mapping[str, Any]) -> str:
    direction = str(payload.get("direction") or "")
    header = (
        "[SYSTEM · AGENT_MESSAGE · 子 Agent 向上级发来消息]"
        if direction == "child_to_parent"
        else "[SYSTEM · AGENT_MESSAGE · 上级 Agent 发来回复/指令]"
    )
    lines = [
        header,
        f"- from_session_id: {payload['from_session_id']}",
    ]
    if payload.get("from_name"):
        lines.append(f"- from_name: {payload['from_name']}")
    lines.append(f"- from_agent_depth: {payload['from_agent_depth']}")
    if payload.get("from_coordinate"):
        lines.append(f"- from_coordinate: {payload['from_coordinate']}")
    lines.append(f"- to_session_id: {payload['to_session_id']}")
    lines.append(f"- kind: {payload['kind']}")
    if payload.get("delivery"):
        lines.append(f"- delivery: {payload['delivery']}")
    if payload.get("timestamp_utc"):
        lines.append(f"- timestamp_utc: {payload['timestamp_utc']}")
    if payload.get("note"):
        lines.append(f"- note: {payload['note']}")
    lines.append(f"- message:\n{payload['message']}")
    if payload.get("context"):
        ctx_val = payload["context"]
        ctx_str = ctx_val if isinstance(ctx_val, str) else json.dumps(ctx_val, ensure_ascii=False)
        lines.append(f"- context:\n{ctx_str}")
    if payload.get("options"):
        opts = "\n".join(f"  - {opt}" for opt in payload["options"])
        lines.append(f"- options:\n{opts}")
    if direction == "child_to_parent":
        lines.append(
            f"- reply_hint: 使用 message_agent(target_session_id=\"{payload['from_session_id']}\", "
            "delivery=\"follow_up\"|\"steer\", message=...) 回复该子 Agent。"
        )
    return "\n".join(lines)


def _caller_name(config: Mapping[str, Any]) -> str | None:
    raw_spec = config.get("child_spec")
    spec: Mapping[str, Any] = raw_spec if isinstance(raw_spec, Mapping) else {}
    raw = spec.get("name")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


def _resolve_target_arg(target_session_id: Any, target: Any) -> str:
    clean_primary = target_session_id.strip() if isinstance(target_session_id, str) else ""
    clean_alias = target.strip() if isinstance(target, str) else ""
    if target_session_id is not None and not isinstance(target_session_id, str):
        raise RuntimeRequestError("invalid_options", "target_session_id must be a non-empty string")
    if target is not None and not isinstance(target, str):
        raise RuntimeRequestError("invalid_options", "target must be a non-empty string")
    if clean_primary and clean_alias and clean_primary != clean_alias:
        raise RuntimeRequestError(
            "invalid_options",
            "target_session_id and target cannot specify different values",
        )
    resolved = clean_primary or clean_alias
    if not resolved:
        raise RuntimeRequestError("invalid_options", "target_session_id must be a non-empty string")
    return resolved


async def send_agent_message(
    loop,
    *,
    target_session_id: str | None = None,
    target: str | None = None,
    message: str | None = None,
    delivery: str = "follow_up",
    kind: str | None = None,
    context: Any = None,
    options: list[str] | None = None,
    note: str | None = None,
    policy: AgentMessagePolicy | None = None,
    parent_wake_hook: ParentWakeHook | None = None,
) -> dict[str, Any]:
    finite_delegation(loop)
    clean_target = _resolve_target_arg(target_session_id, target)
    if not isinstance(message, str) or not message.strip():
        raise RuntimeRequestError("invalid_options", "message must be a non-empty string")
    clean_message = message.strip()

    if not isinstance(delivery, str) or delivery.strip() not in VALID_DELIVERY_MODES:
        raise RuntimeRequestError(
            "invalid_options",
            f"delivery must be one of {', '.join(VALID_DELIVERY_MODES)}",
        )
    clean_delivery = delivery.strip()

    if kind is None:
        eff_kind = "question" if clean_target == "parent" else "reply"
    elif isinstance(kind, str) and kind.strip():
        eff_kind = kind.strip()
    else:
        raise RuntimeRequestError(
            "invalid_options",
            f"kind must be one of {', '.join(VALID_MESSAGE_KINDS)}",
        )
    if eff_kind not in VALID_MESSAGE_KINDS:
        raise RuntimeRequestError(
            "invalid_options",
            f"kind must be one of {', '.join(VALID_MESSAGE_KINDS)}",
        )

    clean_options: list[str] | None = None
    if options is not None:
        if not isinstance(options, list) or any(not isinstance(item, str) or not item.strip() for item in options):
            raise RuntimeRequestError("invalid_options", "options must be a list of non-empty strings")
        clean_options = [item.strip() for item in options]

    clean_note = note.strip() if isinstance(note, str) and note.strip() else None

    _, actor = await tool_actor(loop)
    ctx = loop._runtime_worker_context
    caller_sid = ctx.session_id
    caller_parent_sid = ctx.parent_session_id
    caller_desc = ctx.descriptor
    caller_cfg = caller_desc.config if isinstance(caller_desc.config, Mapping) else {}
    caller_depth = agent_depth_from_facts(caller_parent_sid, caller_cfg)
    caller_label = _caller_name(caller_cfg)

    worker = loop._runtime_worker
    port = worker.inputs
    client = worker.runtime.client
    eff_policy = policy if policy is not None else AdjacentParentChildPolicy()
    auth = await eff_policy.authorize_message(
        port=port,
        caller_sid=caller_sid,
        caller_parent_sid=caller_parent_sid,
        caller_kind=caller_desc.kind,
        caller_config=caller_cfg,
        actor=actor,
        target=clean_target,
    )

    # Deterministic timestamp from the immutable persisted assistant call message (0 extra SQL when cached)
    # so retries across seconds/processes compute the exact same request_hash (no false request_conflict).
    call_created_ms = await loop.store.message_created_at_ms(caller_sid, actor.call_ref.seq)
    ts_utc = (
        datetime.fromtimestamp(call_created_ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        if call_created_ms is not None
        else None
    )
    payload: dict[str, Any] = {
        "direction": auth.direction,
        "from_session_id": caller_sid,
        "from_name": caller_label,
        "from_agent_depth": caller_depth,
        "from_coordinate": f"send #{int(ctx.batch.send_index)} · seq {int(actor.call_ref.seq)}",
        "to_session_id": auth.target.session_id,
        "kind": eff_kind,
        "delivery": clean_delivery,
        "message": clean_message,
    }
    if ts_utc is not None:
        payload["timestamp_utc"] = ts_utc
    if context not in (None, ""):
        payload["context"] = context
    if clean_options:
        payload["options"] = clean_options
    if clean_note:
        payload["note"] = clean_note

    envelope_text = format_agent_message_envelope(payload)
    message_id = "msg_" + sha256_canonical([
        "message_agent",
        caller_sid,
        auth.target.session_id,
        plain(actor.call_ref),
        actor.tool_call_id,
    ])[:56]
    priority = "urgent" if clean_delivery == "steer" else "normal"

    # Design 291 Stage A: Child -> Parent stamps last_outbound_msg_seq + last_outbound_msg_id
    # BEFORE delivery (covering both parent_wake_hook and client.send) to eliminate fast-reply
    # races, without setting has_async_waits or awaiting_reply_send_index. Compensates on
    # RuntimeRequestError iff last_outbound_msg_id still matches message_id.
    stamped_outbound: tuple[str, Any, Any] | None = None
    if auth.direction == "child_to_parent":
        async with port.db.transaction() as tx:
            locked_caller = await port.db.dialect.lock_state(tx, port.s, caller_sid)
            if (
                int(locked_caller["owner_epoch"]) != int(ctx.batch.owner_epoch)
                or locked_caller["execution_state"] != "running"
            ):
                from power_loop.contracts.errors import SessionLeaseLost
                raise SessionLeaseLost(caller_sid)
            if locked_caller["lifecycle"] != "open":
                raise RuntimeRequestError("session_closed")
            if locked_caller["result_route_json"]:
                r_obj = json.loads(locked_caller["result_route_json"])
                if isinstance(r_obj, dict):
                    prev_seq = r_obj.get("last_outbound_msg_seq")
                    prev_id = r_obj.get("last_outbound_msg_id")
                    eff_seq = max(int(actor.call_ref.seq), int(locked_caller["next_seq"]) - 1, 1)
                    new_seq = max(int(prev_seq) if isinstance(prev_seq, int) else 0, eff_seq)
                    r_obj["last_outbound_msg_seq"] = new_seq
                    r_obj["last_outbound_msg_id"] = message_id
                    await tx.execute(
                        f"UPDATE {port.s} SET result_route_json=? WHERE session_id=?",
                        (canonical(r_obj), caller_sid),
                    )
                    stamped_outbound = (message_id, prev_seq, prev_id)

    async def _compensate_outbound_stamp() -> None:
        if stamped_outbound is None:
            return
        msg_id_c, prev_seq_c, prev_id_c = stamped_outbound
        async with port.db.transaction() as tx:
            locked_c = await port.db.dialect.lock_state(tx, port.s, caller_sid)
            if (
                int(locked_c["owner_epoch"]) != int(ctx.batch.owner_epoch)
                or locked_c["execution_state"] != "running"
                or not locked_c["result_route_json"]
            ):
                return
            r_obj = json.loads(locked_c["result_route_json"])
            if not isinstance(r_obj, dict) or r_obj.get("last_outbound_msg_id") != msg_id_c:
                return
            if prev_seq_c is None:
                r_obj.pop("last_outbound_msg_seq", None)
                r_obj.pop("last_outbound_msg_id", None)
            else:
                r_obj["last_outbound_msg_seq"] = prev_seq_c
                if prev_id_c is None:
                    r_obj.pop("last_outbound_msg_id", None)
                else:
                    r_obj["last_outbound_msg_id"] = prev_id_c
            await tx.execute(
                f"UPDATE {port.s} SET result_route_json=? WHERE session_id=?",
                (canonical(r_obj), caller_sid),
            )

    if auth.direction == "child_to_parent":
        host_actor = TrustedActor(
            actor.tenant_id,
            actor.principal_id,
            None,
            actor.call_ref,
            actor.tool_call_id,
        )
        try:
            if parent_wake_hook is not None:
                hook_ctx = MessageParentHookContext(
                    loop=loop,
                    caller_sid=caller_sid,
                    caller_agent_depth=caller_depth,
                    caller_name=caller_label,
                    caller_descriptor=caller_desc,
                    caller_send_index=int(ctx.batch.send_index),
                    caller_start_input_id=ctx.batch.start_input_message_id,
                    parent_target=auth.target,
                    parent_row=auth.target_row,
                    envelope_text=envelope_text,
                    payload=payload,
                    default_message_id=message_id,
                    host_actor=host_actor,
                    call_ref=actor.call_ref,
                    tool_call_id=actor.tool_call_id,
                    delivery=clean_delivery,
                    kind=eff_kind,
                    note=clean_note,
                )
                hook_out = await parent_wake_hook(hook_ctx)
                if hook_out is not None:
                    ctx.messaged_targets.add(auth.target.session_id)
                    return dict(hook_out)

            receipt = await client.send(
                auth.target,
                envelope_text,
                message_id=message_id,
                actor=host_actor,
                priority=priority,
                wake=True,
                kind="system_notice",
                reply_route=None,
            )
            ctx.messaged_targets.add(auth.target.session_id)
        except RuntimeRequestError:
            await _compensate_outbound_stamp()
            raise
    else:
        existing_route = (
            json.loads(auth.target_row["result_route_json"])
            if auth.target_row.get("result_route_json")
            else None
        )
        routes_to_caller = (
            isinstance(existing_route, dict)
            and isinstance(existing_route.get("target"), dict)
            and existing_route["target"].get("session_id") == caller_sid
        )
        reply_route = (
            None
            if routes_to_caller
            else {"target": TargetRef(port.store.store_id, caller_sid), "result_kind": "agent_result"}
        )
        receipt = await client.send(
            auth.target,
            envelope_text,
            message_id=message_id,
            actor=actor,
            priority=priority,
            wake=True,
            kind="user",
            reply_route=reply_route,
        )
        # Parent (depth>=1) -> Child: after delivery succeeds, ensure parent has has_async_waits tagged.
        if (
            caller_parent_sid is not None
            and ctx.batch.result_route is not None
            and not ctx.batch.result_route.get("has_async_waits")
        ):
            async with port.db.transaction() as tx:
                locked_caller = await port.db.dialect.lock_state(tx, port.s, caller_sid)
                if (
                    int(locked_caller["owner_epoch"]) != int(ctx.batch.owner_epoch)
                    or locked_caller["execution_state"] != "running"
                ):
                    from power_loop.contracts.errors import SessionLeaseLost
                    raise SessionLeaseLost(caller_sid)
                await port._mark_session_has_async_waits_tx(tx, locked_caller)

    out: dict[str, Any] = {
        "status": receipt.state,
        "state": receipt.state,
        "direction": auth.direction,
        "from_session_id": caller_sid,
        "to_session_id": auth.target.session_id,
        "target_session_id": auth.target.session_id,
        "kind": eff_kind,
        "delivery": clean_delivery,
        "priority": priority,
        "target": plain(auth.target),
        "input_ref": plain(receipt.input_ref),
        "message_id": receipt.message_id,
        "newly_accepted": receipt.newly_accepted,
    }
    if clean_note:
        out["note"] = clean_note
    return out
