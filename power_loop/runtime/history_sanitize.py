"""Zero-hot-path-SQL Three-Line LLM Format Self-Healing & History Sanitizer (Design 217 & Design 288).

Line 1 (Takeover persistent stitching):
  - ``find_dangling_tool_calls`` + ``build_interrupted_turn_repairs``
  - Calls optional ``on_repair_interrupted_turn`` hook (seam for M1c ``HookPoint.TURN_REPAIR``)
  - Synthesizes closed ``tool`` rows carrying ``meta._assistant_seq`` (S09-R5) and
    ``round_index`` (S09-R6) with anti-imitation prose.

Line 2 (Pre-LLM pure in-memory 5-pass, 13-rule sanitizer, 0 SQL — Spec 04 §1.4.2):
  - ``align_tool_calls`` (preserves parallel ``(messages, seqs, ords)`` alignment)
  - ``sanitize_request_messages`` / ``sanitize_llm_messages``: strips cross-model reasoning &
    internal ``_`` keys, normalizes mid-history ``system``/``system_notice``, drops empty &
    thinking-only assistant turns, deterministically remaps malformed/duplicate/empty
    ``tool_call_id`` via index-free ``cid_<16-hex>`` (KV-cache invariant!), repairs strict JSON
    arguments, syncs ``tool.name`` with ``function.name``, pairs/closes dangling ``tool_calls``,
    supports ``strict=True`` anti-imitation archival fold, and merges consecutive same-role messages.

Line 3 (HTTP 400 fallback rewrite & single retry):
  - ``fold_tool_rounds_with_messages`` / ``fold_tool_rounds_by_send_index`` /
    ``fold_older_tool_rounds_for_retry``: folds structured tool rounds attributed to each turn's
    ORIGINAL ``_source_send_index`` using anti-imitation archival prose.
"""

from __future__ import annotations

import copy
import hashlib
import re
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

from power_loop.runtime.representation import (
    canonical_compact_json,
    sanitize_lone_surrogates,
    sanitize_tool_name,
    strict_json_loads,
)

LoopMessage = dict[str, Any]
RepairInterruptedHook = Callable[[str, list[dict[str, Any]]], Awaitable[dict[str, str]]]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
_PLACEHOLDER_RESULT = "[interrupted: tool result missing]"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snippet_120(val: Any) -> str:
    s = sanitize_lone_surrogates("" if val is None else str(val)).replace("\n", " ").strip()
    if len(s) <= 120:
        return s
    return f"{s[:120]}…"


def format_archived_tool_step(tool_name: str, result_content: Any) -> str:
    return f'[Archived history] Earlier step used tool "{tool_name}" and got result: {snippet_120(result_content)}'


def format_archived_interrupted_tool(tool_name: str) -> str:
    return f"[Archived history] Earlier interrupted tool execution ({tool_name}) was closed without a recorded result."


# ── Line 1: Takeover persistent stitching (S09-R5 / S09-R6 / TURN_REPAIR seam) ──


def find_dangling_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find assistant ``tool_calls`` with no matching subsequent ``tool`` result message.

    Preserves originating ``_assistant_seq`` and ``_assistant_round_index`` on returned dicts
    when available on the assistant message (for S09-R5 / S09-R6).
    """
    pending: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if isinstance(tcs, str):
                try:
                    tcs = strict_json_loads(tcs)
                except ValueError:
                    tcs = []
            if not isinstance(tcs, list):
                tcs = []
            asst_seq = msg.get("seq")
            asst_round = msg.get("round_index", 0)
            for tc in tcs:
                if isinstance(tc, dict) and tc.get("id"):
                    cid = str(tc["id"])
                    if cid not in pending:
                        tc_copy = dict(tc)
                        if asst_seq is not None:
                            tc_copy["_assistant_seq"] = int(asst_seq)
                        tc_copy["_assistant_round_index"] = int(asst_round or 0)
                        pending[cid] = tc_copy
                        order.append(cid)
        elif role == "tool":
            tcid = msg.get("tool_call_id")
            if tcid and str(tcid) in pending:
                del pending[str(tcid)]
    return [pending[cid] for cid in order if cid in pending]


async def build_interrupted_turn_repairs(
    session_id: str,
    messages: list[dict[str, Any]],
    *,
    on_repair_interrupted_turn: RepairInterruptedHook | None = None,
) -> list[dict[str, Any]]:
    """Line 1: Takeover recovery hook seam (M1c ``TURN_REPAIR``) + closure for dangling calls."""
    dangling = find_dangling_tool_calls(messages)
    if not dangling:
        return []
    recovered: dict[str, str] = {}
    if on_repair_interrupted_turn is not None:
        result = await on_repair_interrupted_turn(session_id, dangling)
        if result:
            recovered = {str(k): str(v) for k, v in result.items()}
    repairs: list[dict[str, Any]] = []
    for tc in dangling:
        cid = str(tc["id"])
        fn_raw = tc.get("function")
        fn = (fn_raw.get("name") if isinstance(fn_raw, dict) else None) or tc.get("name") or "unknown_tool"
        fn = str(fn)
        if cid in recovered:
            content = recovered[cid]
            source = "host_recovered"
        else:
            content = format_archived_interrupted_tool(fn)
            source = "sdk_auto_closed"
        meta: dict[str, Any] = {"interrupted": True, "repaired": True, "repair_source": source}
        if "_assistant_seq" in tc:
            meta["_assistant_seq"] = int(tc["_assistant_seq"])
        repairs.append({
            "role": "tool",
            "tool_call_id": cid,
            "name": fn,
            "content": content,
            "round_index": int(tc.get("_assistant_round_index") or 0),
            "meta": meta,
        })
    return repairs


# ── Line 2: Pure in-memory 5-pass, 13-rule pre-LLM sanitizer (0 SQL) ────────────


def _tool_call_ids(message: LoopMessage) -> list[str]:
    out: list[str] = []
    tcs = message.get("tool_calls")
    if not isinstance(tcs, list):
        return out
    for tc in tcs:
        if isinstance(tc, dict) and tc.get("id"):
            out.append(str(tc["id"]))
    return out


def align_tool_calls(
    messages: list[LoopMessage],
    seqs: list[int | None],
    ords: list[int | None],
    *,
    close_trailing: bool = False,
) -> tuple[list[LoopMessage], list[int | None], list[int | None], list[int], int]:
    """Repair tool-call/result pairing in an assembled history while keeping ``(messages, seqs, ords)`` aligned."""
    out_m: list[LoopMessage] = []
    out_s: list[int | None] = []
    out_o: list[int | None] = []
    dropped_seqs: list[int] = []
    synthesized = 0
    open_calls: list[tuple[str, str]] = []

    def _flush_placeholders() -> None:
        nonlocal synthesized
        for cid, name in open_calls:
            out_m.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": name,
                "content": _PLACEHOLDER_RESULT,
            })
            out_s.append(None)
            out_o.append(None)
            synthesized += 1
        open_calls.clear()

    n = len(messages)
    for idx in range(n):
        m = messages[idx]
        s = seqs[idx] if idx < len(seqs) else None
        o = ords[idx] if idx < len(ords) else None
        role = m.get("role")
        if role == "tool":
            cid = m.get("tool_call_id")
            cid_str = str(cid) if cid is not None else None
            match_pos = next((k for k, (ocid, _) in enumerate(open_calls) if ocid == cid_str), -1)
            if match_pos >= 0:
                out_m.append(m)
                out_s.append(s)
                out_o.append(o)
                open_calls.pop(match_pos)
            else:
                if s is not None:
                    dropped_seqs.append(int(s))
            continue
        if open_calls:
            _flush_placeholders()
        out_m.append(m)
        out_s.append(s)
        out_o.append(o)
        if role == "assistant":
            open_calls = []
            tcs = m.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict) and tc.get("id"):
                        fn = tc.get("function")
                        tname = (fn.get("name") if isinstance(fn, dict) else None) or tc.get("name") or "tool"
                        open_calls.append((str(tc["id"]), str(tname)))
    if close_trailing:
        _flush_placeholders()
    return out_m, out_s, out_o, dropped_seqs, synthesized


def _join_content(left: Any, right: Any) -> Any:
    if left is None or left == "":
        return right if right is not None else ""
    if right is None or right == "":
        return left
    if isinstance(left, str) and isinstance(right, str):
        return left + "\n\n" + right

    def blocks(value: Any) -> list[Any]:
        return list(value) if isinstance(value, list) else [{"type": "text", "text": value}]

    return [*blocks(left), *blocks(right)]


def _repair_json_args(raw: Any) -> str:
    if raw is None:
        return "{}"
    if isinstance(raw, dict):
        return canonical_compact_json(raw)
    if isinstance(raw, str):
        clean_raw = sanitize_lone_surrogates(raw)
        trimmed = clean_raw.strip()
        if not trimmed:
            return "{}"
        try:
            parsed = strict_json_loads(trimmed)
            if isinstance(parsed, dict):
                return clean_raw
            return canonical_compact_json({"_value": parsed})
        except ValueError:
            return canonical_compact_json({"_raw": clean_raw})
    if isinstance(raw, (list, int, float, bool)):
        return canonical_compact_json({"_value": raw})
    return "{}"


def _create_id_allocator() -> Callable[[str, str, str], str]:
    used_ids: set[str] = set()
    collision_count: dict[str, int] = {}
    empty_occ: dict[tuple[str, str], int] = {}

    def allocate(raw_id: str, sanitized_name: str, repaired_args: str) -> str:
        if raw_id:
            if _SAFE_ID_RE.match(raw_id) and raw_id not in used_ids:
                used_ids.add(raw_id)
                collision_count[raw_id] = collision_count.get(raw_id, 0) + 1
                return raw_id
            k = collision_count.get(raw_id, 0)
            while True:
                collision_count[raw_id] = k + 1
                seed = raw_id if k == 0 else f"{raw_id}#{k}"
                cid = f"cid_{_sha256_hex(seed)[:16]}"
                if cid not in used_ids:
                    used_ids.add(cid)
                    return cid
                k += 1
        bucket_key = (sanitized_name, repaired_args)
        occ = empty_occ.get(bucket_key, 0)
        while True:
            empty_occ[bucket_key] = occ + 1
            seed = f"empty:{sanitized_name}:{repaired_args}#{occ}"
            cid = f"cid_{_sha256_hex(seed)[:16]}"
            if cid not in used_ids:
                used_ids.add(cid)
                return cid
            occ += 1

    return allocate


def sanitize_request_messages(
    messages: list[LoopMessage],
    *,
    strict: bool = False,
    target_model: str | None = None,
    strip_reasoning: bool = False,
) -> list[LoopMessage]:
    """Line 2: Normative 5-pass, 13-rule pure in-memory sanitizer (0 SQL, Spec 04 §1.4.2)."""
    # Pass 0: metadata & cross-model reasoning strip
    pass0: list[LoopMessage] = []
    for original in messages:
        msg = copy.deepcopy(original)
        origin = msg.pop("_reasoning_model", None)
        if strip_reasoning or (target_model is not None and origin is not None and (not origin or origin != target_model)):
            msg.pop("reasoning_content", None)
            msg.pop("thinking_blocks", None)
        for k in [key for key in msg.keys() if isinstance(key, str) and key.startswith("_")]:
            msg.pop(k, None)
        pass0.append(msg)

    # Pass 1: role normalization, tool validation & deterministic index-free remap
    allocate_id = _create_id_allocator()
    pending_remap: dict[str, deque[tuple[str, str]]] = {}
    pass1: list[LoopMessage] = []
    seen_non_system = False

    for msg in pass0:
        role = str(msg.get("role") or "")
        raw_meta = msg.get("meta")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        is_notice = role == "system_notice" or meta.get("kind") == "system_notice"

        if is_notice:
            raw_c = msg.get("content")
            if isinstance(raw_c, str):
                text = raw_c.strip()
                if not text:
                    continue
                wrapped = text if text.startswith("[system_notice") else f"[system_notice · {text}]"
                pass1.append({"role": "user", "content": wrapped})
            else:
                if not raw_c or (isinstance(raw_c, list) and len(raw_c) == 0):
                    continue
                pass1.append({"role": "user", "content": _join_content("[system_notice]", raw_c)})
            seen_non_system = True
            pending_remap = {}
            continue

        if role == "system":
            if seen_non_system:
                name_val = msg.get("name")
                prefix = (
                    "[Recalled Memory]\n"
                    if isinstance(name_val, str) and name_val.startswith("memory_")
                    else "[System Context]\n"
                )
                raw_c = msg.get("content")
                if isinstance(raw_c, str):
                    content: Any = f"{prefix}{raw_c}"
                elif isinstance(raw_c, list):
                    content = [{"type": "text", "text": prefix}, *raw_c]
                else:
                    content = f"{prefix}{'' if raw_c is None else str(raw_c)}"
                out_msg: LoopMessage = {"role": "user", "content": content}
                if name_val:
                    out_msg["name"] = name_val
                pending_remap = {}
                pass1.append(out_msg)
            else:
                pass1.append(msg)
            continue

        if role == "assistant":
            raw_calls = msg.get("tool_calls")
            if isinstance(raw_calls, str):
                try:
                    raw_calls = strict_json_loads(raw_calls)
                except ValueError:
                    raw_calls = []
            if not isinstance(raw_calls, list):
                raw_calls = []
            calls: list[dict[str, Any]] = []
            turn_remap: dict[str, deque[tuple[str, str]]] = {}
            for raw_tc in raw_calls:
                if not isinstance(raw_tc, dict):
                    continue
                fn = raw_tc.get("function")
                if isinstance(fn, dict):
                    raw_name = fn.get("name")
                    raw_args = fn.get("arguments")
                else:
                    raw_name = raw_tc.get("name")
                    raw_args = raw_tc.get("arguments")
                sname = sanitize_tool_name(raw_name)
                if sname is None:
                    continue
                repaired_args = _repair_json_args(raw_args)
                raw_cid_val = raw_tc.get("id")
                raw_cid = raw_cid_val.strip() if isinstance(raw_cid_val, str) else ""
                cid = allocate_id(raw_cid, sname, repaired_args)
                turn_remap.setdefault(raw_cid, deque()).append((cid, sname))
                calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": sname, "arguments": repaired_args},
                })
            if calls:
                msg["tool_calls"] = calls
                pending_remap = turn_remap
                seen_non_system = True
                pass1.append(msg)
            else:
                msg.pop("tool_calls", None)
                c = msg.get("content")
                if c is None or (isinstance(c, str) and not c.strip()) or (isinstance(c, list) and len(c) == 0):
                    continue
                pending_remap = {}
                seen_non_system = True
                pass1.append(msg)
            continue

        if role == "tool":
            raw_tid_val = msg.get("tool_call_id")
            raw_tid = raw_tid_val.strip() if isinstance(raw_tid_val, str) else ""
            q = pending_remap.get(raw_tid)
            if not q:
                continue
            rewritten_id, synced_name = q.popleft()
            msg["tool_call_id"] = rewritten_id
            msg["name"] = synced_name
            seen_non_system = True
            pass1.append(msg)
            continue

        pending_remap = {}
        seen_non_system = True
        pass1.append(msg)

    # Pass 2: dangling tool closure
    pass2: list[LoopMessage] = []
    open_calls: list[tuple[str, str]] = []

    def flush_open() -> None:
        for cid, name in open_calls:
            pass2.append({
                "role": "tool",
                "tool_call_id": cid,
                "name": name,
                "content": _PLACEHOLDER_RESULT,
            })
        open_calls.clear()

    for msg in pass1:
        if msg.get("role") == "tool":
            tid = msg.get("tool_call_id")
            match_pos = next((k for k, (ocid, _) in enumerate(open_calls) if ocid == tid), -1)
            if match_pos >= 0:
                open_calls.pop(match_pos)
                pass2.append(msg)
            continue
        if open_calls:
            flush_open()
        pass2.append(msg)
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            open_calls = [(tc["id"], tc["function"]["name"]) for tc in msg["tool_calls"]]
    if open_calls:
        flush_open()

    # Pass 3: strict archival fold (anti-imitation prose, removing tool_calls/name/tool_call_id)
    if strict:
        boundary = max(
            (i for i, m in enumerate(pass2) if m.get("role") == "user" or m.get("tool_calls")),
            default=0,
        )
        pass3: list[LoopMessage] = []
        i = 0
        while i < len(pass2):
            m = pass2[i]
            if i < boundary and m.get("role") == "assistant" and m.get("tool_calls"):
                call_names = {tc["id"]: tc["function"]["name"] for tc in m["tool_calls"]}
                parts: list[str] = []
                if isinstance(m.get("content"), str) and m["content"].strip():
                    parts.append(m["content"].strip())
                j = i + 1
                while j < boundary and pass2[j].get("role") == "tool":
                    tm = pass2[j]
                    tname = tm.get("name") or call_names.get(str(tm.get("tool_call_id") or ""), "tool")
                    parts.append(format_archived_tool_step(str(tname), tm.get("content")))
                    j += 1
                pass3.append({"role": "assistant", "content": "\n".join(parts) or "[Archived history]"})
                i = j
                continue
            if i < boundary and m.get("role") == "tool":
                tname = str(m.get("name") or "tool")
                pass3.append({"role": "assistant", "content": format_archived_tool_step(tname, m.get("content"))})
                i += 1
                continue
            pass3.append(m)
            i += 1
    else:
        pass3 = pass2

    # Pass 4: consecutive same-role merge (system, user, assistant when prev has no tool_calls)
    out: list[LoopMessage] = []
    for msg in pass3:
        if (
            out
            and msg.get("role") == out[-1].get("role")
            and msg.get("role") in ("system", "user", "assistant")
            and not (msg.get("role") == "assistant" and out[-1].get("tool_calls"))
        ):
            prev = out[-1]
            prev["content"] = _join_content(prev.get("content"), msg.get("content"))
            if msg.get("tool_calls"):
                prev["tool_calls"] = msg["tool_calls"]
            if msg.get("reasoning_content"):
                prev["reasoning_content"] = _join_content(
                    prev.get("reasoning_content"), msg["reasoning_content"]
                )
            if msg.get("thinking_blocks"):
                prev_tb = list(prev.get("thinking_blocks") or [])
                prev_tb.extend(msg["thinking_blocks"])
                prev["thinking_blocks"] = prev_tb
        else:
            out.append(msg)
    return out


def sanitize_llm_messages(
    raw_messages: list[LoopMessage],
    *,
    strip_reasoning: bool = True,
    keep_last_turn_reasoning: bool = False,
) -> list[LoopMessage]:
    """Wrapper over :func:`sanitize_request_messages` with optional reasoning stripping."""
    last_user_idx = -1
    if strip_reasoning and keep_last_turn_reasoning:
        for i in range(len(raw_messages) - 1, -1, -1):
            r = raw_messages[i].get("role")
            raw_meta = raw_messages[i].get("meta")
            m_meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
            if r in ("user", "system_notice") or m_meta.get("kind") == "system_notice" or (r == "system" and i > 0):
                last_user_idx = i
                break
    prepared: list[LoopMessage] = []
    for idx, orig in enumerate(raw_messages):
        msg = copy.deepcopy(orig)
        if strip_reasoning and not (keep_last_turn_reasoning and last_user_idx != -1 and idx > last_user_idx):
            msg.pop("reasoning_content", None)
            msg.pop("thinking_blocks", None)
        prepared.append(msg)
    return sanitize_request_messages(prepared)


# ── Line 3: HTTP 400 per-send_index folding & retry (Probe 10) ──────────────────


def _assistant_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(b.get("text") or "").strip()
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        return "\n".join(p for p in parts if p)
    return ""


def fold_older_tool_rounds_for_retry(
    messages: list[LoopMessage],
    *,
    historical_end_idx: int | None = None,
) -> tuple[list[LoopMessage], str, str]:
    """Defense 3 fallback: fold tool rounds into anti-imitation archival text safely."""
    sanitized = sanitize_llm_messages(messages, strip_reasoning=True)
    last_user_idx = -1
    for i in range(len(sanitized) - 1, -1, -1):
        if sanitized[i].get("role") == "user":
            last_user_idx = i
            break
    if historical_end_idx is not None:
        raw_hist_len = max(0, min(int(historical_end_idx), len(messages)))
        sanitized_hist_len = (
            len(sanitize_llm_messages(messages[:raw_hist_len], strip_reasoning=True))
            if raw_hist_len > 0
            else 0
        )
        cap = last_user_idx if last_user_idx != -1 else len(sanitized)
        hist_boundary = min(sanitized_hist_len, cap)
    else:
        hist_boundary = last_user_idx if last_user_idx != -1 else 0

    def _fold(fold_active_turn: bool) -> tuple[list[LoopMessage], list[str]]:
        result: list[LoopMessage] = []
        folded_lines: list[str] = []
        i = 0
        while i < len(sanitized):
            m = sanitized[i]
            is_leading_sys = i == 0 and m.get("role") == "system"
            in_active_turn = i >= hist_boundary
            keep_unfolded = is_leading_sys or (not fold_active_turn and in_active_turn)
            if keep_unfolded:
                result.append(m)
                i += 1
                continue
            if m.get("role") == "assistant" and m.get("tool_calls"):
                call_names = {
                    tc["id"]: tc["function"]["name"]
                    for tc in m["tool_calls"]
                    if isinstance(tc, dict) and tc.get("id")
                }
                summary_parts: list[str] = []
                lead = _assistant_plain_text(m.get("content"))
                if lead:
                    summary_parts.append(lead)
                j = i + 1
                while j < len(sanitized) and sanitized[j].get("role") == "tool":
                    tm = sanitized[j]
                    tname = tm.get("name") or call_names.get(str(tm.get("tool_call_id") or ""), "tool")
                    summary_parts.append(format_archived_tool_step(str(tname), tm.get("content")))
                    j += 1
                folded_text = "\n".join(summary_parts) or "[Archived history]"
                folded_lines.append(folded_text)
                result.append({"role": "assistant", "content": folded_text})
                i = j
                continue
            result.append(m)
            i += 1
        return result, folded_lines

    result, hist_folded = _fold(fold_active_turn=False)
    cur_folded: list[str] = []
    if not hist_folded:
        result, cur_folded = _fold(fold_active_turn=True)
    cleaned = sanitize_llm_messages(result, strip_reasoning=True)
    return cleaned, "\n".join(hist_folded), "\n".join(cur_folded)


def fold_tool_rounds_with_messages(
    messages: list[LoopMessage],
    *,
    current_send_index: int,
    historical_end_idx: int | None = None,
) -> tuple[list[LoopMessage], dict[int, str], dict[int, list[LoopMessage]], str]:
    """Line 3 (per-send_index): Fold historical tool rounds attributed to their ORIGINAL ``send_index``.

    Returns ``(cleaned, folded_by_send, folded_messages_by_send, cur_folded_text)``.
    """
    has_any_tagged = any(
        isinstance(m.get("_source_send_index"), int) and not isinstance(m.get("_source_send_index"), bool)
        for m in messages
    )
    hist_boundary = historical_end_idx if historical_end_idx is not None else 0
    assistant_parts_by_send: dict[int, list[str]] = {}
    turn_messages_by_send: dict[int, list[LoopMessage]] = {}
    folded_sends: set[int] = set()
    out: list[LoopMessage] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        raw_si = m.get("_source_send_index")
        raw_si_int: int | None = raw_si if (isinstance(raw_si, int) and not isinstance(raw_si, bool)) else None
        in_hist = (raw_si_int is not None) if has_any_tagged else (i < hist_boundary)
        if in_hist:
            role = m.get("role")
            if role == "assistant":
                src_si = raw_si_int if raw_si_int is not None else max(1, current_send_index - 1)
                if m.get("tool_calls"):
                    tcs = m.get("tool_calls") or []
                    call_names = {
                        str(tc.get("id")): (tc.get("function") or {}).get("name") or tc.get("name") or "tool"
                        for tc in tcs
                        if isinstance(tc, dict) and tc.get("id")
                    }
                    parts: list[str] = []
                    lead = _assistant_plain_text(m.get("content"))
                    if lead:
                        parts.append(lead)
                    j = i + 1
                    while j < len(messages) and messages[j].get("role") == "tool":
                        tm = messages[j]
                        tname = tm.get("name") or call_names.get(str(tm.get("tool_call_id") or ""), "tool")
                        parts.append(format_archived_tool_step(str(tname), tm.get("content")))
                        j += 1
                    ftxt = "\n".join(parts) or "[Archived history]"
                    folded_sends.add(src_si)
                    assistant_parts_by_send.setdefault(src_si, []).append(ftxt)
                    folded_msg: LoopMessage = {"role": "assistant", "content": ftxt, "_source_send_index": src_si}
                    turn_messages_by_send.setdefault(src_si, []).append(folded_msg)
                    out.append(folded_msg)
                    i = j
                    continue
                final_part = _assistant_plain_text(m.get("content"))
                if final_part:
                    assistant_parts_by_send.setdefault(src_si, []).append(final_part)
                turn_messages_by_send.setdefault(src_si, []).append(m)
            elif raw_si_int is not None:
                turn_messages_by_send.setdefault(raw_si_int, []).append(m)
        out.append(m)
        i += 1

    if folded_sends:
        cleaned = sanitize_llm_messages(out, strip_reasoning=True)
        folded_by_send = {
            si: "\n".join(assistant_parts_by_send[si])
            for si in sorted(folded_sends)
        }
        folded_messages_by_send = {
            si: sanitize_llm_messages(turn_messages_by_send[si], strip_reasoning=True)
            for si in sorted(folded_sends)
            if turn_messages_by_send.get(si)
        }
        return cleaned, folded_by_send, folded_messages_by_send, ""

    cleaned, hist_txt, cur_txt = fold_older_tool_rounds_for_retry(
        messages,
        historical_end_idx=None if has_any_tagged else historical_end_idx,
    )
    return cleaned, {}, {}, (cur_txt or hist_txt)


def fold_tool_rounds_by_send_index(
    messages: list[LoopMessage],
    *,
    current_send_index: int,
    historical_end_idx: int | None = None,
) -> tuple[list[LoopMessage], dict[int, str], str]:
    """Convenience wrapper returning ``(cleaned, folded_by_send, cur_folded_text)``."""
    cleaned, folded_by_send, _, cur_txt = fold_tool_rounds_with_messages(
        messages,
        current_send_index=current_send_index,
        historical_end_idx=historical_end_idx,
    )
    return cleaned, folded_by_send, cur_txt


__all__ = [
    "find_dangling_tool_calls",
    "build_interrupted_turn_repairs",
    "align_tool_calls",
    "sanitize_request_messages",
    "sanitize_llm_messages",
    "fold_older_tool_rounds_for_retry",
    "fold_tool_rounds_by_send_index",
    "fold_tool_rounds_with_messages",
    "format_archived_tool_step",
    "format_archived_interrupted_tool",
    "snippet_120",
]
