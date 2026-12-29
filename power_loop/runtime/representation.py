"""Context representation — one of the two orthogonal axes of context handling (power-loop 3.0).

A :class:`Representation` decides HOW a finished send is recorded into ``pl_project_messages``
and rendered back to the LLM. It is **build + render only** — it NEVER decides what to drop
(that is :mod:`power_loop.runtime.fold`'s :class:`FoldStrategy`). The two axes are independent:
any representation composes with any fold strategy.

The library ships one built-in representation:

* :class:`ProjectedRepresentation` (``kind="projection"``) — a generic, no-LLM per-send
  structured summary: each tool call is summarized via its optional ``ToolDefinition.project``
  hook (else a truncating fallback), rendered to terse plain text with NO tool-protocol shape.
  This is also the ``AgentLoopConfig`` default: finished sends reach the model only through
  their stored projection. The verbatim representation and the in-place compactor mode it used
  were removed (design 216); ``pl_messages`` remains the immutable audit/recall source.

Custom representations implement the :class:`Representation` Protocol (kind/version + project_send
+ render) and are passed straight into config — no inheritance required.
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from dataclasses import dataclass, field, replace
from dataclasses import fields as dataclass_fields
from hashlib import sha256
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

from power_loop.runtime.store.types import (
    MessageRow,
    ProjectMessageRow,
    decode_row_content,
)

if TYPE_CHECKING:
    from power_loop.tools.registry import ToolRegistry

LoopMessage = dict[str, Any]

#: Sentinel for "this tool call had NO result row at all" — distinct from a tool that produced an
#: empty (``""``) or null result. Private so it never leaks into stored projection content.
_NO_RESULT = object()

_TOOL_NAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]")
_LEGACY_FAKE_ARG_KEYS = frozenset({"_distilled", "_grouped"})
_TOOL_META_KEYS = frozenset({
    "name", "call_id", "args", "args_condensed", "arg_summary",
    "seq", "call_seq", "k", "truncated", "group_id", "n", "seqs",
})
_LEGACY_OMITTED_SUFFIX_RE = re.compile(r"…\[omitted \d+ chars\]$")
_LEGACY_OMITTED_CONTAINER_RE = re.compile(r"^<omitted (?:array|object), \d+ chars>$")
_ASCII_WS_RE = re.compile(r"[ \t\r\n\f\v]+")

__all__ = [
    "Representation",
    "ProjectedRepresentation",
    "ProjectionRenderConfig",
    "ProjectedRow",
    "ProjectedSend",
    "ProjectionFoldPolicy",
    "resolve_send_projections",
    "sanitize_lone_surrogates",
    "sanitize_json_value",
    "canonical_compact_json",
    "sanitize_tool_name",
    "has_legacy_placeholder",
    "single_line_preview",
    "summarize_tool_args",
    "analyze_tool_args",
    "slim_tool_args",
    "strict_json_loads",
]


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not permitted: {token}")


def strict_json_loads(raw: str) -> Any:
    """Strict RFC 8259 JSON parser rejecting NaN/Infinity (matches JS JSON.parse)."""
    return json.loads(raw, parse_constant=_reject_json_constant)


def sanitize_lone_surrogates(s: str) -> str:
    """Replace unpaired UTF-16 surrogates (U+D800..U+DFFF) with U+FFFD."""
    if not s:
        return s
    out: list[str] = []
    changed = False
    for ch in s:
        cp = ord(ch)
        if 0xD800 <= cp <= 0xDFFF:
            out.append("\ufffd")
            changed = True
        else:
            out.append(ch)
    return "".join(out) if changed else s


def sanitize_json_value(v: Any) -> Any:
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, str):
        return sanitize_lone_surrogates(v)
    if isinstance(v, list):
        return [sanitize_json_value(x) for x in v]
    if isinstance(v, dict):
        return {sanitize_lone_surrogates(str(k)): sanitize_json_value(val) for k, val in v.items()}
    return sanitize_lone_surrogates(str(v))


def canonical_compact_json(obj: Any) -> str:
    return json.dumps(
        sanitize_json_value(obj),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sanitize_tool_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    trimmed = raw.strip()
    if not trimmed:
        return None
    cleaned = _TOOL_NAME_SANITIZE_RE.sub("_", trimmed)[:64]
    if not cleaned or all(c == "_" for c in cleaned):
        return "tool"
    return cleaned


def has_legacy_placeholder(value: Any) -> bool:
    """Detect legacy Rev.3 synthetic argument placeholders and fake keys (never allowed in assistant tool_calls)."""
    if isinstance(value, str):
        return (
            value == "<omitted>"
            or bool(_LEGACY_OMITTED_SUFFIX_RE.search(value))
            or bool(_LEGACY_OMITTED_CONTAINER_RE.match(value))
        )
    if isinstance(value, list):
        return any(has_legacy_placeholder(x) for x in value)
    if isinstance(value, dict):
        return any(
            (k in _LEGACY_FAKE_ARG_KEYS) or has_legacy_placeholder(v)
            for k, v in value.items()
        )
    return False


def single_line_preview(val: Any, max_chars: int) -> str:
    """Collapse ASCII whitespace runs to single spaces and truncate by Unicode code points."""
    s = sanitize_lone_surrogates("" if val is None else str(val))
    s = _ASCII_WS_RE.sub(" ", s).strip(" \t\r\n\f\v")
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    return s[:max_chars] + "…"


def _clean_args_dict(parsed: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw_k in sorted(parsed.keys(), key=lambda x: sanitize_lone_surrogates(str(x))):
        k = sanitize_lone_surrogates(str(raw_k))
        if k in _LEGACY_FAKE_ARG_KEYS:
            continue
        out[k] = sanitize_json_value(parsed[raw_k])
    return out


def summarize_tool_args(
    clean_obj: dict[str, Any],
    *,
    preview_chars: int = 80,
    max_summary_chars: int = 320,
) -> str:
    """Deterministic Memory Cue summarizer for read-only History Digest / archive headers."""
    short_parts: list[str] = []
    large_parts: list[str] = []
    for k in sorted(clean_obj.keys()):
        v = clean_obj[k]
        if v is None or isinstance(v, (bool, int, float)):
            short_parts.append(f"{k}={canonical_compact_json(v)}")
        elif isinstance(v, str):
            sv = sanitize_lone_surrogates(v)
            if len(sv) <= 48:
                short_parts.append(f"{k}={canonical_compact_json(single_line_preview(sv, 48))}")
            else:
                large_parts.append(
                    f"{k}({len(sv)}c): {canonical_compact_json(single_line_preview(sv, preview_chars))}"
                )
        elif isinstance(v, list):
            ser = canonical_compact_json(v)
            if len(ser) <= 48:
                short_parts.append(f"{k}={ser}")
            else:
                large_parts.append(f"{k}[{len(v)}]({len(ser)}c)")
        elif isinstance(v, dict):
            ser = canonical_compact_json(v)
            if len(ser) <= 48:
                short_parts.append(f"{k}={ser}")
            else:
                ks = sorted(v.keys())
                key_label = ",".join(ks[:4]) + (",…" if len(ks) > 4 else "")
                large_parts.append(f"{k}{{{key_label}}}({len(ser)}c)")
        else:
            sv = sanitize_lone_surrogates(str(v))
            if len(sv) <= 48:
                short_parts.append(f"{k}={canonical_compact_json(single_line_preview(sv, 48))}")
            else:
                large_parts.append(
                    f"{k}({len(sv)}c): {canonical_compact_json(single_line_preview(sv, preview_chars))}"
                )
    joined = ", ".join(short_parts + large_parts)
    if max_summary_chars > 0 and len(joined) > max_summary_chars:
        return joined[:max_summary_chars] + "…"
    return joined


def analyze_tool_args(
    raw_args: Any,
    *,
    arg_max_value_chars: int = 120,
    arg_max_total_chars: int = 240,
) -> tuple[bool, str | None, str]:
    """Classify tool arguments for Fidelity-Split Anti-Imitation Projection (Design 288 Rev.4)."""
    if raw_args is None:
        return True, "{}", ""
    parsed: Any = raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return True, "{}", ""
        try:
            parsed = strict_json_loads(s)
        except ValueError:
            return False, None, ""
    if not isinstance(parsed, dict):
        return False, None, ""

    had_legacy = has_legacy_placeholder(parsed)
    clean_obj = _clean_args_dict(parsed)
    all_fit = not had_legacy and not has_legacy_placeholder(clean_obj)
    if all_fit and arg_max_value_chars > 0:
        for v in clean_obj.values():
            if isinstance(v, str):
                if len(v) > arg_max_value_chars:
                    all_fit = False
                    break
            elif isinstance(v, (list, dict)):
                if len(canonical_compact_json(v)) > arg_max_value_chars:
                    all_fit = False
                    break
    encoded = canonical_compact_json(clean_obj)
    if all_fit and (arg_max_total_chars <= 0 or len(encoded) <= arg_max_total_chars):
        return True, encoded, ""

    stripped = had_legacy
    safe_for_summary: dict[str, Any] = {}
    for k, v in clean_obj.items():
        if has_legacy_placeholder(v):
            stripped = True
        else:
            safe_for_summary[k] = v
    summary = summarize_tool_args(safe_for_summary)
    if stripped:
        summary = f"{summary}, (condensed)" if summary else "(condensed)"
    return False, None, summary


def slim_tool_args(
    raw_args: Any,
    *,
    arg_max_value_chars: int = 120,
    arg_max_total_chars: int = 240,
) -> str:
    """Zero-placeholder argument slimmer (Spec 04 §1.3.2 / Design 288 Rev.4).
    NEVER emits '<omitted>', '…[omitted N chars]', or '<omitted array/object>'."""
    parsed: Any = raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return "{}"
        try:
            parsed = strict_json_loads(s)
        except ValueError:
            return "{}"
    if not isinstance(parsed, dict):
        return "{}"

    clean_obj = _clean_args_dict(parsed)
    out: dict[str, Any] = {}
    for k, v in clean_obj.items():
        if has_legacy_placeholder(v):
            continue
        if isinstance(v, str):
            if arg_max_value_chars <= 0 or len(v) <= arg_max_value_chars:
                out[k] = v
        elif isinstance(v, (list, dict)):
            if arg_max_value_chars <= 0 or len(canonical_compact_json(v)) <= arg_max_value_chars:
                out[k] = v
        else:
            out[k] = v

    encoded = canonical_compact_json(out)
    if arg_max_total_chars <= 0 or len(encoded) <= arg_max_total_chars:
        return encoded

    entry_costs = {k: len(canonical_compact_json({k: out[k]})) for k in out}
    order = sorted(out.keys(), key=lambda k: (-entry_costs[k], k))
    for k in order:
        del out[k]
        encoded = canonical_compact_json(out)
        if len(encoded) <= arg_max_total_chars:
            return encoded

    return "{}"


def resolve_send_projections(
    rows: list[ProjectMessageRow],
    *,
    before_send_index: int | None = None,
) -> tuple[ProjectMessageRow | None, dict[int, list[ProjectMessageRow]]]:
    """Arbitrate multi-row projections per ``send_index`` (Design 217 §7.3 / Probe 5 & 10).

    Rules:
      - Latest ``compact`` row (highest ``send_index`` with ``compact_to_send``) becomes the
        cutoff; all non-compact rows with ``send_index <= compact_to_send`` are skipped.
      - ``seed`` rows (including ``send_index=0``) are kept intact.
      - Within a send, a ``repaired`` row supersedes ``project`` (or the whole turn when
        ``content.get('replace_turn')`` is True or no ``user`` row exists) ONLY when its
        ``id`` is strictly greater than the turn's ``user``/``project`` rows (so a mid-turn
        takeover checkpoint never shadows a later final ``user``+``project`` pair).
    """
    by_send_raw: dict[int, list[ProjectMessageRow]] = {}
    compact_row: ProjectMessageRow | None = None
    for row in rows:
        si = int(row.send_index)
        if before_send_index is not None and si >= before_send_index:
            continue
        if row.kind == "compact":
            if row.compact_to_send is not None and (
                compact_row is None
                or (si, int(row.id or 0)) >= (int(compact_row.send_index), int(compact_row.id or 0))
            ):
                compact_row = row
            continue
        by_send_raw.setdefault(si, []).append(row)

    cutoff = (
        int(compact_row.compact_to_send)
        if compact_row is not None and compact_row.compact_to_send is not None
        else -1
    )

    resolved: dict[int, list[ProjectMessageRow]] = {}
    for si in sorted(by_send_raw):
        if si <= cutoff:
            continue
        by_kind: dict[str, ProjectMessageRow] = {}
        for r in by_send_raw[si]:
            prev = by_kind.get(r.kind)
            if prev is None or int(r.id or 0) >= int(prev.id or 0):
                by_kind[r.kind] = r

        seed_row = by_kind.get("seed")
        u_row = by_kind.get("user")
        p_row = by_kind.get("project")
        rep_row = by_kind.get("repaired")

        if seed_row is not None and not (
            rep_row is not None
            and rep_row.id is not None
            and int(rep_row.id) > int(seed_row.id or 0)
        ):
            resolved[si] = [seed_row]
            continue

        max_normal_id = max(
            int(u_row.id or 0) if u_row is not None else 0,
            int(p_row.id or 0) if p_row is not None else 0,
        )
        use_rep = rep_row is not None and (
            (u_row is None and p_row is None)
            or (
                rep_row.id is not None
                and int(rep_row.id) > max_normal_id
            )
            or (p_row is None and u_row is not None and rep_row.id is None)
        )

        selected: list[ProjectMessageRow] = []
        if use_rep and rep_row is not None:
            rep_content = rep_row.content if isinstance(rep_row.content, dict) else {}
            raw_rep_msgs = rep_content.get("messages")
            rep_msgs: list[Any] = raw_rep_msgs if isinstance(raw_rep_msgs, list) else []
            replace_turn = bool(rep_content.get("replace_turn")) or any(
                isinstance(m, dict) and m.get("role") == "user" for m in rep_msgs
            )
            if not replace_turn and u_row is not None:
                selected.append(u_row)
            effective_rep = rep_row
            if not replace_turn and not rep_msgs and p_row is not None and rep_content.get("folded_on_400"):
                p_content = p_row.content if isinstance(p_row.content, dict) else {}
                p_final = p_content.get("final_text")
                if isinstance(p_final, str) and p_final.strip():
                    rep_text = rep_row.rendered_text or str(rep_content.get("text") or "")
                    if p_final.strip() not in rep_text:
                        merged_text = f"{rep_text}\n{p_final.strip()}" if rep_text else p_final.strip()
                        effective_rep = replace(
                            rep_row,
                            rendered_text=merged_text,
                            content={**rep_content, "text": merged_text},
                        )
            selected.append(effective_rep)
        else:
            if u_row is not None:
                selected.append(u_row)
            if p_row is not None:
                selected.append(p_row)
        if selected:
            resolved[si] = selected
    return compact_row, resolved


@dataclass(frozen=True)
class ProjectionFoldPolicy:
    """Opt-in contract for incremental fold statistics.

    ``render`` must concatenate independent per-row messages. A row may depend on its
    hot/cold position and the latest send containing each ``tools[].k`` key, as stamped
    by ``ProjectedRepresentation``. Other cross-row dependencies require a different
    policy; an undeclared custom renderer is evaluated from a snapshot outside locks.
    Sizes must not depend on database-assigned row ids or creation timestamps.
    Bump ``revision`` whenever the renderer's size semantics change.
    """

    fingerprint: str
    hot_window: int = 0
    deduplicate: bool = False

    @classmethod
    def for_renderer(cls, renderer, *, config, revision=1, hot_window=0, deduplicate=False):
        from power_loop.runtime.budget import CHARS_PER_TOKEN

        eff_hot = max(0, int(hot_window))
        eff_dedup = bool(deduplicate)
        if type(renderer) is ProjectedRepresentation and revision == 1:
            identity: list[Any] = [
                "projection-fold-statistics-v3",
                CHARS_PER_TOKEN,
                renderer.kind,
                renderer.version,
                config,
                eff_hot,
                eff_dedup,
            ]
        else:
            identity = [
                "projection-fold-statistics-v3",
                CHARS_PER_TOKEN,
                type(renderer).__module__,
                type(renderer).__qualname__,
                revision,
                renderer.kind,
                renderer.version,
                config,
                eff_hot,
                eff_dedup,
            ]
        encoded = canonical_compact_json(identity)
        return cls(sha256(encoded.encode("utf-8")).hexdigest(), eff_hot, eff_dedup)


@dataclass
class ProjectedRow:
    """One row a representation wants written to ``pl_project_messages`` for a send."""

    kind: str  # 'user' | 'project'
    content: dict[str, Any]
    rendered_text: str | None = None


@dataclass
class ProjectedSend:
    """A representation's output for ONE finished send → rows + the source ``pl_messages`` span."""

    rows: list[ProjectedRow] = field(default_factory=list)
    source_seq_lo: int | None = None
    source_seq_hi: int | None = None


@runtime_checkable
class Representation(Protocol):
    """How a finished send is recorded into ``pl_project_messages`` and rendered back. Build +
    render only; never folds. ``kind`` is stamped on every row (``representation_kind`` column);
    the reader renders a row only when its ``(kind, version)`` matches the active representation,
    else rebuilds that send's projection with the current representation — two representations
    never mis-render each other's rows. ``version`` (>= 1) is the secondary compat key."""

    kind: str
    version: int

    def project_send(
        self, send_rows: list[MessageRow], *, send_index: int, tool_registry: ToolRegistry | None
    ) -> ProjectedSend:
        """Record one finished send's ``pl_messages`` rows into projection rows."""
        ...

    def render(self, rows: list[ProjectMessageRow]) -> list[LoopMessage]:
        """Render stored rows (user/project/compact) into LLM messages. MUST handle
        ``kind='compact'`` (a fold can apply under any representation)."""
        ...


# ── helpers ───────────────────────────────────────────────────────────────────


def _truncate(s: Any, max_chars: int) -> str:
    t = "" if s is None else sanitize_lone_surrogates(str(s))
    if max_chars <= 0 or len(t) <= max_chars:  # max_chars <= 0 → no truncation (unlimited)
        return t
    return t[:max_chars] + "…"


def _parse_args(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return strict_json_loads(raw)
        except (TypeError, ValueError):
            return raw
    return raw


#: Any ``data:<mime>;base64,…`` payload. As TEXT this is unreadable to the model and unbounded
#: in size, yet it is billed on every send that carries the projection row. It must never reach
#: a projection, whatever route put it in the message.
_DATA_URL_RE = re.compile(r"data:[\w.+-]+/[\w.+-]+;base64,[A-Za-z0-9+/=\s]{32,}")


def _strip_data_urls(text: str | None) -> str | None:
    return text if text is None else sanitize_lone_surrogates(_DATA_URL_RE.sub("<image data omitted>", text))


def _distill_block(block: Any) -> str:
    """One multimodal content block → a short textual reference for the projection."""
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return str(block)
    btype = block.get("type")
    if btype == "text":
        return str(block.get("text") or "")
    if btype == "attachment":
        att = block.get("attachment") or {}
        # What survives distillation: filename + the host's recall coordinate (`ref`), never the
        # bytes. This line is ALL a later model has to go on — in particular a model that cannot
        # see images at all (the definition switched), for which it is the only way back to the
        # original. The opaque reference is interpreted by the host's image reader.
        name = att.get("filename") or att.get("path") or "file"
        kind = att.get("kind") or "file"
        ref = str(att.get("ref") or "").strip()
        return f"[{kind}: {name} · {ref}]" if ref else f"[{kind}: {name}]"
    if btype == "image_url":
        url = block.get("image_url")
        url = url.get("url") if isinstance(url, dict) else url
        url = str(url or "")
        # A data: URL carries no reference at all — there is nothing to point back to, which is
        # exactly why callers should send `attachment` blocks instead.
        return "[image]" if url.startswith("data:") else f"[image: {url}]"
    if btype == "image":  # Anthropic-shaped block
        return "[image]"
    return f"[{btype or 'block'}]"


def distill_multimodal_text(content: str | None, meta: dict[str, Any] | None) -> str | None:
    """Stored row ``content`` → text a projection row can hold.

    Plain text passes through (minus any stray data URL). A JSON-encoded MULTIMODAL payload is
    reduced to one short reference per block instead of being kept verbatim.

    Why: ``project_send`` deliberately keeps a send's INPUT side verbatim — correct for text,
    which is short next to tool output. A multimodal turn breaks that assumption: an
    `attachment` block is small (a path), but an inlined ``image_url`` data URL is not, and
    kept verbatim it becomes unreadable text that is re-billed on every later send.
    """
    decoded = decode_row_content(content, meta)
    if decoded is None or isinstance(decoded, str):
        return _strip_data_urls(decoded)
    if not isinstance(decoded, list):
        return _strip_data_urls(str(decoded))
    parts = [p for p in (_distill_block(b) for b in decoded) if p]
    return _strip_data_urls("\n".join(parts))


def _coerce_bool(v: Any) -> bool:
    """Strict-ish bool coercion for JSON-sourced config: 'true'/'1'/'yes'/'on' → True,
    'false'/'0'/'no'/'off'/'' → False (case-insensitive); ints via truthiness."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"true", "1", "yes", "on"}:
            return True
        if s in {"false", "0", "no", "off", ""}:
            return False
    return bool(v)


def _validate_representation_params(*, version: int, max_chars: int | None = None) -> None:
    if version < 1:
        raise ValueError(
            f"representation version must be >= 1 (the compatibility key); got {version!r}"
        )
    # max_chars <= 0 is now VALID and means "no truncation" (unlimited) — let a host disable the
    # library's per-field cap and do its own limiting. Any int is accepted.


def _render_compact_row(row: ProjectMessageRow) -> LoopMessage:
    """A folded ``compact`` row → a single user-role text block. Shared by every representation
    (a fold can apply under any representation), so it is rendered uniformly."""
    text = row.rendered_text or (row.content or {}).get("summary") or ""
    return {"role": "user", "content": str(text)}


# ── Projection (generic structured summary; no LLM) ─────────────────────────────


@dataclass
class ProjectionRenderConfig:
    """Tunable format knobs for :meth:`ProjectedRepresentation.render` — they change the SHAPE of the
    rendered text only, never what is stored. Every field is a plain scalar so the whole config
    round-trips through JSON (a host can surface it in an admin UI and retune the rendered context
    live, then pass it back via ``ProjectedRepresentation(render_config=…)``). Placeholders: ``{n}`` in
    a tag → the send_index (empty tag or ``None`` index → no tag); ``{range}`` in ``fold_note`` → the
    folded ``#lo–#hi`` span. The defaults reproduce the built-in rendering exactly."""

    user_tag: str = "[#{n}] "  # prefix on a user/input row; {n}=send_index
    project_tag: str = "#{n} "  # prefix on a project/assistant row
    tools_header: str = "[tools] "  # before the tool list in a project row
    tool_sep: str = "; "  # between tools
    tool_arg_sep: str = ", "  # between a tool's k=v fields
    include_tools: bool = True  # render the tool list at all
    include_final_text: bool = True  # render the project row's trailing final_text
    empty_project: str = "(no output)"  # a project row that renders to nothing
    fold_note: str = "[older sends {range} folded — recall_send(send_index=N) to expand]"
    tool_only_tail: str = "(turn completed)"  # assistant closing message after tool-only runs / before __user__

    #: The two boolean knobs — coerced strictly from JSON so a string "false" doesn't read as True.
    _BOOL_FIELDS: ClassVar[frozenset[str]] = frozenset({"include_tools", "include_final_text"})

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ProjectionRenderConfig:
        """Build from a plain dict (e.g. JSON config), silently ignoring unknown keys. Known scalar
        fields are coerced to their declared types (projection-2): JSON serializes a bool as `true`,
        but a hand-written/templated config may carry the string "false", which is truthy — coerce
        the boolean knobs via a strict parser so they behave as written."""
        if not data:
            return cls()
        names = {f.name for f in dataclass_fields(cls)}
        coerced: dict[str, Any] = {}
        for k, v in data.items():
            if k not in names:
                continue
            coerced[k] = _coerce_bool(v) if k in cls._BOOL_FIELDS else str(v)
        return cls(**coerced)


@dataclass
class ProjectedRepresentation:
    """Generic, deterministic, no-LLM per-send projection. Each send →
    ``user`` row: ``{"input": [<user/trigger inputs before the first assistant turn, verbatim>]}``
    (a LIST; pre-3.3 rows used the key ``human``) +
    ``project`` row: ``{"tools": [...], "final_text": ...}``. Each tool call is summarized via its
    ``ToolDefinition.project`` hook when present, else a truncating fallback. MID-SEND user rows
    (durable reminder/finalize injections, drained steering follow-ups) appear in the ``tools``
    timeline as ``{"name": "__user__", "text": ...}`` entries at their chronological position
    (3.12 — previously they were folded into the input list, rewriting history). Rendered to terse
    plain text with NO tool-protocol structure. (This is the old ``DefaultDeterministicProjector``
    MINUS its fold knobs/``compact()`` — folding now lives on :class:`FoldStrategy`.)

    The render is customizable two ways without copy-pasting it: pass a :class:`ProjectionRenderConfig`
    (``render_config=`` — JSON-friendly format knobs, retunable from config/an admin UI) and/or
    override one of the small per-row methods (``render_row`` → ``render_user_row`` /
    ``render_project_row`` / ``render_compact_row``). Defaults reproduce the prior output exactly."""

    kind: str = "projection"
    version: int = 2
    max_chars: int = 300  # per-field truncation budget; <= 0 = no truncation (unlimited)
    arg_max_value_chars: int = 120
    arg_max_total_chars: int = 240
    max_tools_per_batch: int = 16
    recency_aware: bool = False
    #: Format knobs for render() — see :class:`ProjectionRenderConfig`. A plain dict is coerced (so a
    #: host can pass JSON config straight through). Subclasses can ALSO override the render_* methods.
    render_config: ProjectionRenderConfig = field(default_factory=ProjectionRenderConfig)
    #: How many of the most-recent sends a recency-aware ``render_project_row`` should render richly
    #: (older sends collapse to a stable one-liner). Set == the fold's ``keep_last_sends`` so the
    #: recency boundary and the fold boundary coincide. Consumed by :meth:`stamp_render_context`.
    hot_window: int = 4

    def __post_init__(self) -> None:
        _validate_representation_params(version=self.version, max_chars=self.max_chars)
        self.max_tools_per_batch = max(1, int(self.max_tools_per_batch))
        self.hot_window = max(0, int(self.hot_window))
        self.recency_aware = bool(self.recency_aware)
        if isinstance(self.render_config, dict):
            self.render_config = ProjectionRenderConfig.from_dict(self.render_config)

    def accepts_version(self, row_version: int) -> bool:
        """v2 natively renders both legacy v1 and v2 stored projection rows with 0 rebuild SQL."""
        rv = int(row_version)
        return rv == int(self.version) or (int(self.version) == 2 and rv == 1)

    def fold_statistics_policy(self) -> ProjectionFoldPolicy | None:
        if type(self) is not ProjectedRepresentation:
            return None  # subclasses explicitly declare their rendering dependencies
        eff_hot = self.hot_window if self.recency_aware else 0
        return ProjectionFoldPolicy.for_renderer(
            self,
            config={
                "arg_max_total_chars": int(self.arg_max_total_chars),
                "arg_max_value_chars": int(self.arg_max_value_chars),
                "max_chars": int(self.max_chars),
                "max_tools_per_batch": int(self.max_tools_per_batch),
                "recency_aware": bool(self.recency_aware),
                "render": {
                    f.name: getattr(self.render_config, f.name)
                    for f in dataclass_fields(self.render_config)
                },
            },
            hot_window=eff_hot,
            deduplicate=False,
        )

    def project_send(
        self, send_rows: list[MessageRow], *, send_index: int, tool_registry: ToolRegistry | None
    ) -> ProjectedSend:
        results: dict[str, deque[tuple[str | None, int | None]]] = {}
        for r in send_rows:
            if r.role == "tool":
                results.setdefault(r.tool_call_id or "", deque()).append((r.content, r.seq))
        tools: list[dict[str, Any]] = []
        inputs: list[str | None] = []
        final_text: str | None = None
        seen_assistant = False
        for r in send_rows:
            r_meta = getattr(r, "meta", None)
            meta = r_meta if isinstance(r_meta, dict) else {}
            if r.role == "user":
                if seen_assistant or meta.get("context_timeline") is True:
                    tools.append({
                        "name": "__user__",
                        "text": distill_multimodal_text(r.content, meta),
                        "seq": r.seq,
                    })
                else:
                    inputs.append(distill_multimodal_text(r.content, meta))
                continue
            if r.role != "assistant":
                continue
            seen_assistant = True
            if isinstance(r.content, str) and r.content.strip() and meta.get("_guard_rejected") is not True:
                final_text = r.content
            for tc in (r.tool_calls or []):
                fn = tc.get("function")
                fn = fn if isinstance(fn, dict) else {}
                name = fn.get("name") or tc.get("name") or "tool"
                raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
                args = _parse_args(raw_args)
                raw_cid = tc.get("id")
                tc_id = str(raw_cid) if raw_cid else ""
                call_id = tc_id if tc_id else None
                complete, verbatim_json, arg_summary = analyze_tool_args(
                    raw_args,
                    arg_max_value_chars=self.arg_max_value_chars,
                    arg_max_total_chars=self.arg_max_total_chars,
                )
                bucket = results.get(tc_id)
                result, result_seq = bucket.popleft() if bucket else (_NO_RESULT, None)
                entry = self._project_tool(name, args, result, tool_registry)
                if isinstance(entry, dict):
                    entry.setdefault("call_id", call_id)
                    entry.setdefault("seq", result_seq)
                    entry.setdefault("call_seq", r.seq)
                    if "args" not in entry and "args_condensed" not in entry:
                        if complete and verbatim_json is not None:
                            entry["args"] = verbatim_json
                        else:
                            entry["args_condensed"] = True
                            entry["arg_summary"] = arg_summary
                tools.append(entry)
        seqs = [r.seq for r in send_rows]
        rows: list[ProjectedRow] = []
        if inputs:
            rows.append(ProjectedRow("user", {"input": inputs}, rendered_text=None))
        rows.append(
            ProjectedRow(
                "project",
                {
                    "tools": tools,
                    "final_text": _truncate(final_text, self.max_chars) if final_text else None,
                },
                rendered_text=None,
            )
        )
        return ProjectedSend(
            rows=rows,
            source_seq_lo=min(seqs) if seqs else None,
            source_seq_hi=max(seqs) if seqs else None,
        )

    def distill_tool_call(
        self, name: str, args: Any, result: Any, tool_registry: ToolRegistry | None
    ) -> str:
        """Public single-call projection seam shared with the in-send context fuse."""
        entry = self._project_tool(name, args, result, tool_registry)
        return self._format_tool_result_content(entry, None, is_cold=False)

    def _project_tool(
        self, name: str | None, args: Any, result: Any, tool_registry: ToolRegistry | None
    ) -> dict[str, Any]:
        missing = result is _NO_RESULT
        result_str: str | None = None if missing else result
        rt = tool_registry.get(name) if (tool_registry is not None and name) else None
        if not missing:
            from .tool_contracts import format_result
            view = format_result(rt, str(result_str), self.max_chars if self.max_chars > 0 else len(str(result_str)))
            if view is not None:
                return {"name": name, "result": view}
        proj = getattr(rt.definition, "project", None) if rt is not None else None
        if proj is not None:
            try:
                out = proj(args if isinstance(args, dict) else {}, result_str)
            except Exception:
                out = None  # a misbehaving tool projector must never break projection
            if isinstance(out, dict):
                return {"name": name, **sanitize_json_value(out)}
            if out is not None:
                return {"name": name, "summary": _truncate(out, self.max_chars)}
        if missing:
            return {"name": name, "result": "<missing>"}  # no result row — unfinished/failed call
        clean_str = "" if result_str is None else sanitize_lone_surrogates(str(result_str))
        was_truncated = self.max_chars > 0 and len(clean_str) > self.max_chars
        entry: dict[str, Any] = {"name": name, "result": _truncate(clean_str, self.max_chars)}
        if was_truncated:
            entry["truncated"] = True
        return entry

    # rendering ----------------------------------------------------------------
    # Orchestration only; the per-row shapes live in small overridable methods (override exactly the
    # one you want instead of copy-pasting render) and the format lives in render_config (retune from
    # config, no code). Each rendered send is tagged with its ``#N`` send_index so the model can call
    # recall_send(send_index=N) on a folded earlier turn — the tool docstring + the host's
    # RECALL_SEND_NOTE tell it to use "the #N the summary shows", so the tags MUST be emitted (else
    # recall_send is undiscoverable); changing user_tag/project_tag away from a ``{n}`` form is at the
    # host's own risk.
    def stamp_render_context(
        self, rows: list[ProjectMessageRow], current_send_index: int | None
    ) -> None:
        """Attach transient RECENCY + cross-send-dedup context to project rows so a recency-aware
        ``render_project_row`` can (a) render the most-recent ``hot_window`` sends richly and collapse
        older ones, and (b) drop a stored tool entry whose dedup key ``k`` is superseded by the same
        ``k`` in a LATER send (e.g. a file re-read; the raw original stays in pl_messages, recoverable
        via recall_send).

        Recency is keyed on ABSOLUTE ``send_index`` vs ``current_send_index`` — NOT list position —
        so the fold's render of an ISOLATED old-span still classifies those sends as cold (else the
        old span would look 'recent', render richly, and the fold summary would never shrink). Rows
        are freshly hydrated per context build; these attrs never persist. Call ONCE over the full
        ordered project-row list before per-send rendering. Base ``render_project_row`` ignores these;
        only a recency-aware override consumes them (readers must ``getattr`` with a cold default)."""
        latest_key: dict[str, int] = {}
        for r in rows:
            if r.kind != "project" or not isinstance(r.content, dict) or r.send_index is None:
                continue
            for t in r.content.get("tools") or []:
                k = t.get("k") if isinstance(t, dict) else None
                if k and r.send_index > latest_key.get(k, -1):
                    latest_key[k] = r.send_index
        cur = None if current_send_index is None else int(current_send_index)
        for r in rows:
            if r.send_index is None or cur is None:
                r.recency = 10**9  # unknown position → cold (safe for the fold's isolated render)
            else:
                r.recency = max(0, cur - 1 - int(r.send_index))
            r.render_ctx = {"latest_key": latest_key, "hot_window": int(self.hot_window)}

    def render(self, rows: list[ProjectMessageRow]) -> list[LoopMessage]:
        out: list[LoopMessage] = []
        for r in rows:
            out.extend(self.render_row_messages(r))
        return out

    def render_row_messages(self, r: ProjectMessageRow) -> list[LoopMessage]:
        """Render one stored projection row into 0, 1, or more native LLM messages."""
        if r.kind in ("seed", "repaired") and isinstance(r.content, dict):
            raw_msgs = r.content.get("messages")
            if isinstance(raw_msgs, list) and raw_msgs:
                return [dict(m) for m in raw_msgs if isinstance(m, dict) and m.get("role")]
        if r.kind == "project":
            # Honor custom subclass overrides of `render_project_row` or `render_row`
            if (
                type(self).render_project_row is not ProjectedRepresentation.render_project_row
                or type(self).render_row is not ProjectedRepresentation.render_row
            ):
                msg = self.render_row(r)
                return [msg] if msg is not None else []
            recency = getattr(r, "recency", None)
            is_cold = bool(
                self.recency_aware
                and isinstance(recency, (int, float))
                and recency >= self.hot_window
            )
            return self._render_project_messages(r.content if isinstance(r.content, dict) else {}, r.send_index, is_cold=is_cold)
        msg = self.render_row(r)
        return [msg] if msg is not None else []

    def render_row(self, r: ProjectMessageRow) -> LoopMessage | None:
        """Dispatch one stored row to its per-kind renderer. Override to add a kind / change routing;
        an unhandled kind returns None (skipped)."""
        if r.kind == "user":
            return self.render_user_row(r)
        if r.kind == "project":
            return self.render_project_row(r)
        if r.kind == "compact":
            return self.render_compact_row(r)
        if r.kind == "seed":
            return self.render_seed_row(r)
        if r.kind == "repaired":
            return self.render_repaired_row(r)
        return None

    def render_seed_row(self, r: ProjectMessageRow) -> LoopMessage:
        content = r.content if isinstance(r.content, dict) else {}
        text = r.rendered_text or str(content.get("rendered") or content.get("text") or "")
        return {"role": "user", "content": str(text)}

    def render_repaired_row(self, r: ProjectMessageRow) -> LoopMessage:
        content = r.content if isinstance(r.content, dict) else {}
        text = r.rendered_text or str(content.get("text") or "[repaired]")
        role = str(content.get("role") or "assistant")
        if role not in ("user", "assistant"):
            role = "assistant"
        return {"role": role, "content": str(text)}

    def render_user_row(self, r: ProjectMessageRow) -> LoopMessage:
        content = r.content or {}
        inputs = content.get("input")
        if inputs is None:
            inputs = content.get("human") or []
        if not isinstance(inputs, list):
            inputs = [inputs]
        return {
            "role": "user",
            "content": self._send_tag(self.render_config.user_tag, r.send_index)
            + "\n".join(str(h) for h in inputs),
        }

    def render_project_row(self, r: ProjectMessageRow) -> LoopMessage:
        msgs = self._render_project_messages(
            r.content if isinstance(r.content, dict) else {}, r.send_index, is_cold=False,
        )
        return msgs[-1] if msgs else {"role": "assistant", "content": self.render_config.empty_project}

    def _entry_is_verbatim_complete(self, entry: dict[str, Any]) -> bool:
        if entry.get("args_condensed") is True or entry.get("group_id"):
            return False
        if "args" not in entry or entry["args"] is None:
            return False
        raw = entry["args"]
        if isinstance(raw, str):
            trimmed = sanitize_lone_surrogates(raw).strip()
            if not trimmed:
                return False
            complete, _, _ = analyze_tool_args(
                trimmed,
                arg_max_value_chars=self.arg_max_value_chars,
                arg_max_total_chars=self.arg_max_total_chars,
            )
            return complete
        if isinstance(raw, dict):
            complete, _, _ = analyze_tool_args(
                raw,
                arg_max_value_chars=self.arg_max_value_chars,
                arg_max_total_chars=self.arg_max_total_chars,
            )
            return complete
        return False

    def _safe_render_args(self, entry: dict[str, Any]) -> str:
        raw = entry.get("args")
        if isinstance(raw, str):
            trimmed = sanitize_lone_surrogates(raw).strip()
            if trimmed:
                try:
                    parsed = strict_json_loads(trimmed)
                except ValueError:
                    parsed = None
                if isinstance(parsed, dict):
                    return canonical_compact_json(_clean_args_dict(parsed))
            return "{}"
        if isinstance(raw, dict):
            return canonical_compact_json(_clean_args_dict(raw))
        return "{}"

    def _format_digest_arg_cue(self, entry: dict[str, Any]) -> str:
        explicit = entry.get("arg_summary")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        raw = entry.get("args")
        parsed: Any = None
        if isinstance(raw, str):
            trimmed = raw.strip()
            if trimmed:
                try:
                    parsed = strict_json_loads(trimmed)
                except ValueError:
                    parsed = None
        elif isinstance(raw, dict):
            parsed = raw
        if not isinstance(parsed, dict):
            return ""
        had_legacy = has_legacy_placeholder(parsed)
        clean = _clean_args_dict(parsed)
        stripped = had_legacy
        safe: dict[str, Any] = {}
        for k, v in clean.items():
            if has_legacy_placeholder(v):
                stripped = True
            else:
                safe[k] = v
        cue = summarize_tool_args(safe)
        if stripped:
            cue = f"{cue}, (condensed)" if cue else "(condensed)"
        return cue

    def _format_digest_result_cue(self, entry: dict[str, Any], *, is_cold: bool) -> str:
        cap = 120 if is_cold else (self.max_chars if self.max_chars > 0 else 300)
        if entry.get("s") is not None:
            raw = str(entry["s"])
        elif entry.get("result") is not None:
            raw = str(entry["result"])
        else:
            extra = {k: v for k, v in entry.items() if k not in _TOOL_META_KEYS}
            if extra:
                raw = (
                    str(extra["summary"])
                    if list(extra.keys()) == ["summary"]
                    else canonical_compact_json(extra)
                )
            else:
                raw = "(ok)"
        text = single_line_preview(raw, cap)
        if not text:
            text = "(ok)"
        if entry.get("truncated") is True and "recall_send(" not in text:
            text = f"{text} [truncated]"
        return text

    def _format_tool_result_content(
        self, entry: dict[str, Any], send_index: int | None, *, is_cold: bool,
    ) -> str:
        if entry.get("group_id"):
            body = str(entry.get("s") if entry.get("s") is not None else (entry.get("result") or "")).strip()
            if "recall_send(" not in body:
                if send_index is not None:
                    suffix = f'[grouped {entry.get("n", "?")} calls; recall_send(send_index={send_index}, group_id="{entry["group_id"]}")]'
                else:
                    suffix = f'[grouped {entry.get("n", "?")} calls; group_id="{entry["group_id"]}"]'
                body = f"{body}\n{suffix}" if body else suffix
            return body or "(ok)"
        if entry.get("s") is not None:
            text = str(entry["s"])
            if is_cold and len(text) > 120:
                clipped = f"{text[:120]}…"
                if send_index is not None and entry.get("seq") is not None:
                    return f"{clipped}\n[truncated; recall_send(send_index={send_index}, seq={entry['seq']})]"
                return clipped
            return text if text.strip() else "(ok)"
        if entry.get("result") is not None:
            text = str(entry["result"])
            truncated = entry.get("truncated") is True
            if is_cold and len(text) > 120:
                text = f"{text[:120]}…"
                truncated = True
            if truncated and send_index is not None and entry.get("seq") is not None:
                text = f"{text}\n[truncated; recall_send(send_index={send_index}, seq={entry['seq']})]"
            return text if text.strip() else "(ok)"
        extra = {k: v for k, v in entry.items() if k not in _TOOL_META_KEYS}
        if extra:
            if list(extra.keys()) == ["summary"]:
                text = str(extra["summary"])
                return text if text.strip() else "(ok)"
            return canonical_compact_json(extra)
        return "(ok)"

    def _render_project_messages(
        self,
        content: dict[str, Any],
        send_index: int | None,
        *,
        is_cold: bool,
    ) -> list[LoopMessage]:
        cfg = self.render_config
        row_out: list[LoopMessage] = []
        raw_tools_val = content.get("tools")
        raw_tools: list[Any] = raw_tools_val if isinstance(raw_tools_val, list) else []
        valid_tool_entries = [
            e
            for e in raw_tools
            if isinstance(e, dict)
            and e.get("name") != "__user__"
            and sanitize_tool_name(e.get("name")) is not None
        ]
        needs_digest = bool(
            cfg.include_tools
            and valid_tool_entries
            and (is_cold or any(not self._entry_is_verbatim_complete(e) for e in valid_tool_entries))
        )

        if needs_digest:
            header = (
                f"[History digest · send #{send_index} · read-only record; call recall_send(send_index={send_index}, seq=S) for full call args & output]"
                if send_index is not None
                else "[History digest · read-only record]"
            )
            lines: list[str] = [header]
            for raw_entry in raw_tools:
                if not isinstance(raw_entry, dict):
                    continue
                raw_name = raw_entry.get("name")
                if raw_name == "__user__":
                    u_text = single_line_preview(raw_entry.get("text") or "", 240)
                    if u_text:
                        u_label = (
                            f"[mid-send user · seq={raw_entry['seq']}]"
                            if raw_entry.get("seq") is not None
                            else "[mid-send user]"
                        )
                        lines.append(f"- {u_label} {u_text}")
                    continue
                sname = sanitize_tool_name(raw_name)
                if sname is None:
                    continue
                if raw_entry.get("group_id"):
                    cap = 120 if is_cold else (self.max_chars if self.max_chars > 0 else 300)
                    raw_body = str(
                        raw_entry.get("s") if raw_entry.get("s") is not None else (raw_entry.get("result") or "")
                    ).strip()
                    body_preview = single_line_preview(raw_body, cap)
                    if "recall_send(" in body_preview:
                        body = body_preview
                    else:
                        if send_index is not None:
                            suffix = f'[grouped {raw_entry.get("n", "?")} calls; recall_send(send_index={send_index}, group_id="{raw_entry["group_id"]}")]'
                        else:
                            suffix = f'[grouped {raw_entry.get("n", "?")} calls; group_id="{raw_entry["group_id"]}"]'
                        body = f"{body_preview} {suffix}" if body_preview else suffix
                    lines.append(f"- [group={raw_entry['group_id']}, {raw_entry.get('n', '?')} calls] {sname} -> {body}")
                    continue
                coord = (
                    f"seq={raw_entry['seq']}"
                    if raw_entry.get("seq") is not None
                    else (f"call_seq={raw_entry['call_seq']}" if raw_entry.get("call_seq") is not None else "")
                )
                arg_cue = self._format_digest_arg_cue(raw_entry)
                res_cue = self._format_digest_result_cue(raw_entry, is_cold=is_cold)
                prefix = f"- {coord} " if coord else "- "
                lines.append(f"{prefix}{sname}({arg_cue}) -> {res_cue}")
            row_out.append({"role": "user", "content": "\n".join(lines)})
            ft = content.get("final_text")
            if isinstance(ft, str) and ft.strip() and cfg.include_final_text:
                row_out.append({"role": "assistant", "content": ft})
            else:
                row_out.append({"role": "assistant", "content": cfg.tool_only_tail})
            return row_out

        batch: list[tuple[int, dict[str, Any]]] = []
        batch_call_seq: Any = None
        si_label = 0 if send_index is None else int(send_index)

        def flush_batch() -> None:
            nonlocal batch, batch_call_seq
            if not batch:
                return
            tcs: list[dict[str, Any]] = []
            tool_msgs: list[LoopMessage] = []
            for idx, entry in batch:
                sname = sanitize_tool_name(entry.get("name")) or "tool"
                cid = f"pl_s{si_label}_{idx}"
                tcs.append({
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": sname,
                        "arguments": self._safe_render_args(entry),
                    },
                })
                tool_msgs.append({
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": sname,
                    "content": self._format_tool_result_content(entry, send_index, is_cold=is_cold),
                })
            row_out.append({"role": "assistant", "content": "", "tool_calls": tcs})
            row_out.extend(tool_msgs)
            batch = []
            batch_call_seq = None

        for idx, raw_entry in enumerate(raw_tools):
            if not isinstance(raw_entry, dict):
                continue
            raw_name = raw_entry.get("name")
            if raw_name == "__user__":
                flush_batch()
                u_text = str(raw_entry.get("text") or "")
                if u_text.strip():
                    if row_out and row_out[-1].get("role") == "tool":
                        row_out.append({"role": "assistant", "content": cfg.tool_only_tail})
                    row_out.append({"role": "user", "content": u_text})
                continue
            if not cfg.include_tools:
                continue
            if sanitize_tool_name(raw_name) is None:
                continue
            cseq = raw_entry.get("call_seq")
            if batch:
                prev_null = batch_call_seq is None
                cur_null = cseq is None
                different_seq = ((not prev_null and not cur_null and cseq != batch_call_seq) or (prev_null != cur_null))
                if len(batch) >= self.max_tools_per_batch or different_seq:
                    flush_batch()
            if not batch:
                batch_call_seq = cseq
            batch.append((idx, raw_entry))

        flush_batch()

        ft = content.get("final_text")
        if isinstance(ft, str) and ft.strip() and cfg.include_final_text:
            row_out.append({"role": "assistant", "content": ft})
        elif row_out:
            row_out.append({"role": "assistant", "content": cfg.tool_only_tail})
        else:
            row_out.append({"role": "assistant", "content": cfg.empty_project})
        return row_out

    def render_compact_row(self, r: ProjectMessageRow) -> LoopMessage:
        msg = _render_compact_row(r)
        lo, hi = r.compact_from_send, r.compact_to_send
        # Emit the recall hint whenever the compact covers at least one real send (hi >= 1),
        # regardless of lo. The old `lo > 0` also suppressed the note for a MATURE fold whose range
        # starts at send 0 (migration-seeded from_send=0), permanently hiding recall_send for those
        # folds (M-projection-1). The degenerate seed (hi == 0) is still suppressed.
        if lo is not None and hi is not None and hi >= lo and hi > 0:
            rng = f"#{lo}" if lo == hi else f"#{lo}–#{hi}"
            note = self.render_config.fold_note.replace("{range}", rng)
            return {"role": "user", "content": f"{note}\n{msg['content']}"}
        return msg

    @staticmethod
    def _send_tag(template: str, send_index: int | None) -> str:
        """A send_index tag from a ``{n}`` template; empty template or ``None`` index → no tag."""
        if send_index is None or not template:
            return ""
        return template.replace("{n}", str(send_index))

    def _render_tool(self, t: dict[str, Any]) -> str:
        name = t.get("name", "?")
        if name == "__user__":
            # A mid-send user injection (reminder / finalize / steering) at its
            # chronological position in the timeline — not a tool call.
            return f"[user] {t.get('text') or ''}"
        # Row coordinates (seq / call_seq, 5.4.0) are bookkeeping for host renderers, not part of
        # the generic "name(k=v, …)" line — a host that wants a recall pointer overrides the render.
        rest = {k: v for k, v in (t or {}).items() if k not in ("name", "seq", "call_seq")}
        if not rest:
            return str(name)
        body = self.render_config.tool_arg_sep.join(f"{k}={v}" for k, v in rest.items())
        return f"{name}({body})"

    def _render_project(self, content: dict[str, Any] | None) -> str:
        content = content or {}
        cfg = self.render_config
        parts: list[str] = []
        tools = content.get("tools") or []
        if tools and cfg.include_tools:
            parts.append(cfg.tools_header + cfg.tool_sep.join(self._render_tool(t) for t in tools))
        ft = content.get("final_text")
        if ft and cfg.include_final_text:
            parts.append(str(ft))
        return "\n".join(parts) if parts else cfg.empty_project
