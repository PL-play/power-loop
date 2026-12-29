"""Structured output helpers (M1.3).

Two things, kept deliberately small:

1. :class:`StructuredOutputSpec` —— declarative bundle of (name, JSON
   schema, strict-mode) that knows how to render itself into the
   OpenAI-compatible ``response_format`` dict the provider expects.
2. :func:`parse_structured` —— extracts a JSON object from any LLM
   response text, repairs common defects (markdown fences, trailing
   commas), and optionally validates against a minimal
   subset of JSON Schema (``type=="object"`` + ``required`` keys).

We do **not** depend on jsonschema or pydantic for parsing. The schema
field is forwarded to the provider as-is for **server-side** validation
(strict mode); local parsing only enforces "shape is an object and
required keys are present", which is enough to catch the wedge cases
that bite real Agents: the model wrote prose instead of JSON, or omitted
a critical field.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from power_loop._vendor.llm_client.interface import LLMResponse
from power_loop.contracts.errors import PowerLoopError


class StructuredOutputError(PowerLoopError):
    """Raised when ``parse_structured`` cannot produce a valid object.

    ``raw_text`` is the original LLM output (truncated); ``reason``
    explains which check failed: ``no_json`` / ``invalid_json`` /
    ``not_object`` / ``missing_required:<field>``.

    NOTE (exec-skills-structured-4): ``parse_structured`` validates only presence (``required``) and
    top-level object-ness — it does NOT type-check field VALUES, so it never raises ``wrong_type``.
    Per-field types are enforced server-side by the provider's strict ``json_schema`` mode.
    """

    def __init__(self, *, reason: str, raw_text: str, detail: str = "") -> None:
        self.reason = reason
        self.raw_text = raw_text[:1000]
        self.detail = detail
        msg = f"structured output rejected ({reason})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


@dataclass
class StructuredOutputSpec:
    """Declarative spec for ``LLMRequest.response_format``.

    The OpenAI ``json_schema`` mode requires a ``name`` and a ``schema``.
    ``strict=True`` is the safer default (most providers will refuse
    extra/missing keys server-side); set to ``False`` for providers that
    don't yet support strict mode.
    """

    name: str
    schema: dict[str, Any]
    strict: bool = True
    description: str | None = None
    examples: list[dict[str, Any]] = field(default_factory=list)

    def to_openai_response_format(self) -> dict[str, Any]:
        """Render the ``response_format`` payload OpenAI-compatible APIs accept.

        ``examples`` are folded into the schema ``description`` (exec-skills-structured-5): the
        OpenAI ``json_schema`` payload has no dedicated examples field, so previously the public
        ``examples`` was silently dropped. Folding them into the description actually delivers them
        to the model."""
        js: dict[str, Any] = {"name": self.name, "schema": self.schema}
        if self.strict:
            js["strict"] = True
        description = self.description or ""
        if self.examples:
            rendered = "\n".join(json.dumps(ex, ensure_ascii=False) for ex in self.examples)
            description = (f"{description}\n\nExamples:\n{rendered}").strip()
        if description:
            js["description"] = description
        return {"type": "json_schema", "json_schema": js}


# ── JSON repair ─────────────────────────────────────────────────────────


_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?|\n?```\s*$", re.MULTILINE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json|JSON)?[ \t]*\r?\n(.*?)```", re.DOTALL)


def _strip_markdown_fences(text: str) -> str:
    """Drop leading/trailing ```json / ``` fences if present."""
    return _FENCE_RE.sub("", text).strip()


def _extract_fenced_blocks(text: str) -> list[str]:
    """Return stripped contents of fenced code blocks (preferring explicit ```json blocks first)."""
    explicit: list[str] = []
    other: list[str] = []
    for match in re.finditer(r"```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)```", text, re.DOTALL):
        lang = (match.group(1) or "").strip().lower()
        body = match.group(2).strip()
        if not body:
            continue
        if lang == "json":
            explicit.append(body)
        elif lang == "":
            other.append(body)
    return explicit + other


def _extract_all_json_objects(text: str) -> list[str]:
    """Find all top-level balanced ``{...}`` blocks in order, skipping string contents."""
    objects: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if depth == 0:
            # Not inside an object yet. Ignore EVERYTHING except an opening brace — in particular do
            # NOT track string-state across the LLM's prose preamble (M-exec-skills-structured-2):
            # an unbalanced (odd) '"' in prose used to leave in_str=True so the real '{' was read as
            # string content and the object was never found. A stray '}' before any '{' is ignored.
            if ch == "{":
                start = i
                depth = 1
                in_str = False
                esc = False
            continue
        # depth >= 1: inside the object — track strings so braces in string values don't change depth.
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                objects.append(text[start : i + 1])
                start = -1
    return objects


def _extract_first_json_object(text: str) -> str | None:
    """Find the first balanced ``{...}`` block. Skips string contents."""
    objs = _extract_all_json_objects(text)
    return objs[0] if objs else None


def _try_repair_json(blob: str) -> str:
    """Apply cheap, reversible, string-safe fixes that recover from typical LLM JSON noise.

    Removes trailing commas before ``}`` / ``]`` ONLY outside double-quoted JSON strings so
    literal string values like ``"a, }"`` or ``"x,]"`` are never corrupted.
    """
    out: list[str] = []
    in_str = False
    esc = False
    n = len(blob)
    i = 0
    while i < n:
        ch = blob[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and blob[j] in " \t\r\n":
                j += 1
            if j < n and blob[j] in "}]":
                # Drop this trailing comma (preserve whitespace after it).
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_structured(
    output: LLMResponse | str,
    *,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract a dict from an LLM response, repairing common JSON defects.

    Steps:

    1. Pull text from ``LLMResponse`` (``raw_text`` / ``content_text``)
       or use the string directly.
    2. Strip markdown fences.
    3. Try ``json.loads`` directly; on failure, find the first balanced
       ``{...}`` and retry; on failure, apply trailing-comma repair and
       retry once more.
    4. If a ``schema`` is supplied, check ``type=="object"`` shape and
       all ``required`` keys are present. Mismatches raise
       :class:`StructuredOutputError` with a precise ``reason``.

    Args:
        output: An ``LLMResponse`` or the raw text string.
        schema: Optional JSON-Schema-flavoured dict. Only ``type`` and
            ``required`` (top-level) are enforced locally; the full
            schema is what the provider validates server-side when used
            via :class:`StructuredOutputSpec`.

    Returns:
        The parsed dict.

    Raises:
        StructuredOutputError: with ``reason`` in ``{"no_json",
        "invalid_json", "not_object", "missing_required:<field>"}``.
    """
    text = output if isinstance(output, str) else (
        getattr(output, "raw_text", "") or getattr(output, "content_text", "") or ""
    )
    text = text or ""
    cleaned = _strip_markdown_fences(text)
    fenced_blocks = _extract_fenced_blocks(text)
    all_objects = _extract_all_json_objects(cleaned)

    candidates: list[str] = []
    seen_candidates: set[str] = set()

    def _add_candidate(cand: str) -> None:
        if cand and cand not in seen_candidates:
            seen_candidates.add(cand)
            candidates.append(cand)

    # 1. Explicit fenced blocks first (so prose placeholders like `{user_id}` before a
    #    ```json {...}``` block never shadow the actual JSON payload).
    for block in fenced_blocks:
        _add_candidate(block)
        for obj in _extract_all_json_objects(block):
            _add_candidate(obj)
            _add_candidate(_try_repair_json(obj))
        _add_candidate(_try_repair_json(block))

    # 2. Direct cleaned text, then every balanced `{...}` object in cleaned text (direct & repaired).
    _add_candidate(cleaned)
    for obj in all_objects:
        _add_candidate(obj)
    for obj in all_objects:
        _add_candidate(_try_repair_json(obj))
    _add_candidate(_try_repair_json(cleaned))

    parsed: Any = None
    found = False
    for candidate in candidates:
        try:
            parsed = json.loads(candidate, parse_constant=_reject_nonfinite)
            found = True
            break
        except Exception:
            continue
    if not found:
        # Distinguish "no object at all" from "object but malformed".
        has_any_object = bool(all_objects) or any(_extract_all_json_objects(b) for b in fenced_blocks)
        reason = "invalid_json" if has_any_object else "no_json"
        raise StructuredOutputError(reason=reason, raw_text=text)

    if not isinstance(parsed, Mapping):
        raise StructuredOutputError(reason="not_object", raw_text=text,
                                    detail=f"got {type(parsed).__name__}")
    parsed = dict(parsed)

    if schema is not None:
        _check_top_level_schema(parsed, schema, raw_text=text)
    return parsed


def _reject_nonfinite(value: str):
    raise ValueError(f"non-JSON numeric value: {value}")


def _check_top_level_schema(obj: dict[str, Any], schema: dict[str, Any], *, raw_text: str) -> None:
    """Minimal local validation: top-level type=object + required keys present.

    Anything deeper (per-field type checking, enum, regex, nested
    schemas) is intentionally delegated to the provider's strict-mode
    server-side validation. Doing it here would duplicate a real
    json-schema implementation and silently disagree with the provider
    in edge cases.
    """
    expected_type = schema.get("type")
    if expected_type not in (None, "object"):
        raise StructuredOutputError(
            reason="not_object", raw_text=raw_text,
            detail=f"schema requires type={expected_type!r}",
        )
    for field_name in schema.get("required") or []:
        if field_name not in obj:
            raise StructuredOutputError(
                reason=f"missing_required:{field_name}", raw_text=raw_text,
            )


__all__ = [
    "StructuredOutputError",
    "StructuredOutputSpec",
    "parse_structured",
]
