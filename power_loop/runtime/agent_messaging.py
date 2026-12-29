"""Symmetric bidirectional cross-agent communication (Design 265 / Design 276: ``message_agent``).

Provides pluggable topology authorization (default: :class:`AdjacentParentChildPolicy`)
and an optional host ``parent_wake_hook`` so host applications can preserve main-session
alert routing (``sub_alert:`` non-fused 3-step wake) without duplicating messaging logic.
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
VALID_CONTINUATION_MODES = ("waiting_after_pass_turn", "continuing")
VALID_DELIVERY_MODES = ("follow_up", "steer")
_BLOCKING_ASK_KINDS = frozenset({"question", "conflict", "missing_context"})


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
    continuation_mode: str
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
            raise RuntimeRequestError("invalid_options", "target is required")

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
                "message_agent target must be 'parent' or a direct agent child session",
            )
        if child_row["lifecycle"] == "suspended":
            raise RuntimeRequestError("session_suspended", "child session is suspended")
        if child_row["lifecycle"] != "open":
            raise RuntimeRequestError("session_closed", "child session is not open")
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
    if direction == "child_to_parent":
        lines.append(f"- continuation_mode: {payload['continuation_mode']}")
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
    if payload.get("default_if_continuing"):
        lines.append(f"- default_if_continuing: {payload['default_if_continuing']}")
    if direction == "child_to_parent":
        lines.append(
            f"- reply_hint: 使用 message_agent(target=\"{payload['from_session_id']}\", "
            "kind=\"reply\", delivery=\"follow_up\"|\"steer\", message=...) 回复该子 Agent。"
        )
    return "\n".join(lines)


def _caller_name(config: Mapping[str, Any]) -> str | None:
    raw_spec = config.get("child_spec")
    spec: Mapping[str, Any] = raw_spec if isinstance(raw_spec, Mapping) else {}
    raw = spec.get("name")
    return str(raw).strip() if isinstance(raw, str) and raw.strip() else None


async def send_agent_message(
    loop,
    *,
    target: str,
    message: str,
    delivery: str = "follow_up",
    kind: str | None = None,
    continuation_mode: str | None = None,
    context: Any = None,
    options: list[str] | None = None,
    default_if_continuing: str | None = None,
    note: str | None = None,
    policy: AgentMessagePolicy | None = None,
    parent_wake_hook: ParentWakeHook | None = None,
) -> dict[str, Any]:
    finite_delegation(loop)
    if not isinstance(target, str) or not target.strip():
        raise RuntimeRequestError("invalid_options", "target must be a non-empty string")
    clean_target = target.strip()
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

    clean_default = (
        default_if_continuing.strip()
        if isinstance(default_if_continuing, str) and default_if_continuing.strip()
        else None
    )
    clean_note = note.strip() if isinstance(note, str) and note.strip() else None

    explicit_continuation_mode = continuation_mode is not None
    if continuation_mode is not None:
        if not isinstance(continuation_mode, str) or not continuation_mode.strip():
            raise RuntimeRequestError(
                "invalid_options",
                f"continuation_mode must be one of {', '.join(VALID_CONTINUATION_MODES)}",
            )
        parsed_mode = continuation_mode.strip()
        if parsed_mode not in VALID_CONTINUATION_MODES:
            raise RuntimeRequestError(
                "invalid_options",
                f"continuation_mode must be one of {', '.join(VALID_CONTINUATION_MODES)}",
            )
    else:
        parsed_mode = None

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

    # Smart default continuation_mode (Design 276 §2.1.2):
    # - parent_to_child always uses 'continuing'.
    # - child_to_parent omitting continuation_mode auto-defaults blocking kinds
    #   (question / conflict / missing_context) without default_if_continuing to
    #   'waiting_after_pass_turn' so ephemeral auto_close children cannot accidentally
    #   finish and self-close before getting parent's answer.
    if auth.direction == "parent_to_child":
        clean_mode = "continuing"
    elif parsed_mode is not None:
        clean_mode = parsed_mode
    elif eff_kind in _BLOCKING_ASK_KINDS and clean_default is None:
        clean_mode = "waiting_after_pass_turn"
    else:
        clean_mode = "continuing"

    # Child -> Parent blocking ask: stamp awaiting_reply_* BEFORE delivering to parent so even
    # a 0.1ms fast parent reply cannot race ahead of Condition 4 in _final_tx. Capture previous
    # marker so explicit undelivered RuntimeRequestError can cleanly compensate without hanging.
    # Conversely, if caller EXPLICITLY passed continuation_mode="continuing" with kind != "progress",
    # clear the same-send marker ONLY AFTER delivery succeeds so delivery failure never erases an
    # earlier blocking question's wait marker (Gate-1 P1-2).
    stamped_blocking: tuple[int, int, Any, Any] | None = None
    should_clear_same_send_blocking = bool(
        auth.direction == "child_to_parent"
        and explicit_continuation_mode
        and clean_mode == "continuing"
        and eff_kind != "progress"
    )
    if auth.direction == "child_to_parent" and clean_mode == "waiting_after_pass_turn":
        cur_si = int(ctx.batch.send_index)
        cur_after_seq = int(actor.call_ref.seq)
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
            prev_route = (
                json.loads(locked_caller["result_route_json"])
                if locked_caller["result_route_json"]
                else {}
            )
            prev_si = prev_route.get("awaiting_reply_send_index") if isinstance(prev_route, dict) else None
            prev_after_seq = prev_route.get("awaiting_reply_after_seq") if isinstance(prev_route, dict) else None
            await port._mark_session_has_async_waits_tx(
                tx,
                locked_caller,
                awaiting_reply_send_index=cur_si,
                awaiting_reply_after_seq=cur_after_seq,
            )
            stamped_blocking = (cur_si, cur_after_seq, prev_si, prev_after_seq)

    # Parent (depth>=1) -> Child: ensure parent has has_async_waits marked (0 SQL if already tagged!).
    if (
        auth.direction == "parent_to_child"
        and caller_parent_sid is not None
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
        "continuation_mode": clean_mode,
        "message": clean_message,
    }
    if ts_utc is not None:
        payload["timestamp_utc"] = ts_utc
    if context not in (None, ""):
        payload["context"] = context
    if clean_options:
        payload["options"] = clean_options
    if clean_default:
        payload["default_if_continuing"] = clean_default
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

    async def _compensate_blocking_stamp() -> None:
        if stamped_blocking is None:
            return
        cur_si_c, cur_after_c, prev_si_c, prev_after_c = stamped_blocking
        async with port.db.transaction() as tx:
            locked_c = await port.db.dialect.lock_state(tx, port.s, caller_sid)
            if (
                int(locked_c["owner_epoch"]) != int(ctx.batch.owner_epoch)
                or locked_c["execution_state"] != "running"
            ):
                return
            if not locked_c["result_route_json"]:
                return
            r_obj = json.loads(locked_c["result_route_json"])
            if not isinstance(r_obj, dict):
                return
            if (
                r_obj.get("awaiting_reply_send_index") != cur_si_c
                or r_obj.get("awaiting_reply_after_seq") != cur_after_c
            ):
                return
            if prev_si_c is None:
                r_obj.pop("awaiting_reply_send_index", None)
                r_obj.pop("awaiting_reply_after_seq", None)
            else:
                r_obj["awaiting_reply_send_index"] = prev_si_c
                if prev_after_c is None:
                    r_obj.pop("awaiting_reply_after_seq", None)
                else:
                    r_obj["awaiting_reply_after_seq"] = prev_after_c
            await tx.execute(
                f"UPDATE {port.s} SET result_route_json=? WHERE session_id=?",
                (canonical(r_obj), caller_sid),
            )

    async def _clear_same_send_blocking_if_needed() -> bool:
        if not should_clear_same_send_blocking:
            return False
        cur_si_cl = int(ctx.batch.send_index)
        async with port.db.transaction() as tx:
            locked_c = await port.db.dialect.lock_state(tx, port.s, caller_sid)
            if (
                int(locked_c["owner_epoch"]) != int(ctx.batch.owner_epoch)
                or locked_c["execution_state"] != "running"
            ):
                from power_loop.contracts.errors import SessionLeaseLost
                raise SessionLeaseLost(caller_sid)
            if locked_c["lifecycle"] != "open" or not locked_c["result_route_json"]:
                return False
            r_obj = json.loads(locked_c["result_route_json"])
            if not isinstance(r_obj, dict) or r_obj.get("awaiting_reply_send_index") != cur_si_cl:
                return False
            r_obj.pop("awaiting_reply_send_index", None)
            r_obj.pop("awaiting_reply_after_seq", None)
            await tx.execute(
                f"UPDATE {port.s} SET result_route_json=? WHERE session_id=?",
                (canonical(r_obj), caller_sid),
            )
            return True

    cleared_awaiting_reply = False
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
                    continuation_mode=clean_mode,
                    kind=eff_kind,
                    note=clean_note,
                )
                hook_out = await parent_wake_hook(hook_ctx)
                if hook_out is not None:
                    ctx.messaged_targets.add(auth.target.session_id)
                    cleared_awaiting_reply = await _clear_same_send_blocking_if_needed()
                    out_dict = dict(hook_out)
                    if cleared_awaiting_reply and "cleared_awaiting_reply" not in out_dict:
                        out_dict["cleared_awaiting_reply"] = True
                    return out_dict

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
            cleared_awaiting_reply = await _clear_same_send_blocking_if_needed()
        except RuntimeRequestError:
            await _compensate_blocking_stamp()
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

    out: dict[str, Any] = {
        "status": receipt.state,
        "direction": auth.direction,
        "from_session_id": caller_sid,
        "to_session_id": auth.target.session_id,
        "kind": eff_kind,
        "delivery": clean_delivery,
        "continuation_mode": clean_mode,
        "target": plain(auth.target),
        "input_ref": plain(receipt.input_ref),
        "message_id": receipt.message_id,
        "newly_accepted": receipt.newly_accepted,
    }
    if clean_note:
        out["note"] = clean_note
    if cleared_awaiting_reply:
        out["cleared_awaiting_reply"] = True
    if auth.direction == "child_to_parent" and clean_mode == "waiting_after_pass_turn":
        out["next_step"] = (
            "Call pass_turn now to yield and wait for your parent's reply without finishing prematurely."
        )
    return out
