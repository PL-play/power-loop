"""Universal provider-aware thinking / CoT control and non-crashing 400/422 fallback.

Translates a single boolean ``reason`` knob (``True`` = enable thinking, ``False`` = disable
thinking, ``None`` = omit / provider default) into provider-specific wire parameters across
OpenAI-compatible and Anthropic Messages endpoints.

If an endpoint rejects the thinking parameter with HTTP 400 or 422 (for example a mandatory
reasoning model like OpenRouter ``z-ai/glm-5.3-flash`` rejecting ``reasoning.enabled=false``,
or a strict non-thinking endpoint rejecting unknown extra fields), the transport records
``(base_url, model, reason)`` in a bounded in-process cache, strips the injected thinking keys,
and retries once cleanly without failing the caller.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

_MAX_CACHE_ENTRIES = 512
_CACHE_TTL_S = 900.0
_CACHE_LOCK = threading.Lock()
_UNSUPPORTED_REASON_CACHE: OrderedDict[tuple[str, str, bool, str], float] = OrderedDict()

REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
)

_ANTHROPIC_EFFORT_RATIO: dict[str, float] = {
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.5,
    "high": 0.75,
    "xhigh": 0.9,
}

_OPENAI_EXTRA_BODY_THINKING_KEYS = ("reason", "thinking", "enable_thinking", "reasoning")


def normalize_reasoning_effort(value: Any) -> str | None:
    """Normalize a reasoning effort tier string, or return None if unset/unknown."""
    if not isinstance(value, str):
        return None
    v = value.strip().lower()
    return v if v in REASONING_EFFORT_LEVELS else None


def resolve_thinking_intent(
    reason: bool | None,
    reasoning_effort: str | None = None,
) -> tuple[bool | None, str | None]:
    """Resolve effective ``(reason_bool, active_effort)`` from switch + effort tier."""
    raw_effort = normalize_reasoning_effort(reasoning_effort)
    eff_reason: bool | None = reason if isinstance(reason, bool) else None
    if eff_reason is None and raw_effort is not None:
        eff_reason = raw_effort != "none"
    if eff_reason is False:
        active_effort = "none" if raw_effort == "none" else None
    else:
        active_effort = raw_effort
    return eff_reason, active_effort

_THINKING_PARAM_KEYWORDS = (
    "thinking",
    "enable_thinking",
    "reasoning",
    "reasoning_effort",
    "budget_tokens",
)

_THINKING_REJECTION_MARKERS = (
    "cannot be disabled",
    "mandatory",
    "extra inputs",
    "unrecognized",
    "unknown parameter",
    "unknown field",
    "unexpected keyword",
    "invalid parameter",
    "not support",
    "unsupported",
    "not allowed",
    "does not allow",
)

_THINKING_HISTORY_ERROR_MARKERS = (
    "expected `thinking`",
    "expected 'thinking'",
    "expected thinking",
    "redacted_thinking",
    "must start with a thinking block",
    "invalid signature",
    "signature in thinking block",
)

_NON_THINKING_REJECTION_MARKERS = (
    "api key",
    "invalid_api_key",
    "unauthorized",
    "insufficient",
    "quota",
    "balance",
    "rate limit",
    "context_length_exceeded",
    "maximum context length",
)


def _cache_key(
    base_url: str | None,
    model: str | None,
    reason: bool,
    effort: str | None = None,
) -> tuple[str, str, bool, str]:
    norm_url = str(base_url or "").strip().rstrip("/").lower()
    norm_model = str(model or "").strip().lower()
    norm_effort = normalize_reasoning_effort(effort) or ""
    return (norm_url, norm_model, bool(reason), norm_effort)


def is_reason_unsupported(
    base_url: str | None,
    model: str | None,
    reason: bool,
    effort: str | None = None,
) -> bool:
    key = _cache_key(base_url, model, reason, effort)
    now = time.monotonic()
    with _CACHE_LOCK:
        expires_at = _UNSUPPORTED_REASON_CACHE.get(key)
        if expires_at is None:
            return False
        if now >= expires_at:
            _UNSUPPORTED_REASON_CACHE.pop(key, None)
            return False
        _UNSUPPORTED_REASON_CACHE.move_to_end(key)
        return True


def mark_reason_unsupported(
    base_url: str | None,
    model: str | None,
    reason: bool,
    effort: str | None = None,
) -> None:
    key = _cache_key(base_url, model, reason, effort)
    expires_at = time.monotonic() + _CACHE_TTL_S
    with _CACHE_LOCK:
        _UNSUPPORTED_REASON_CACHE[key] = expires_at
        _UNSUPPORTED_REASON_CACHE.move_to_end(key)
        while len(_UNSUPPORTED_REASON_CACHE) > _MAX_CACHE_ENTRIES:
            _UNSUPPORTED_REASON_CACHE.popitem(last=False)


def clear_unsupported_reason_cache() -> None:
    """Clear the process-local unsupported thinking cache (for tests)."""
    with _CACHE_LOCK:
        _UNSUPPORTED_REASON_CACHE.clear()


def extract_legacy_reason(extra_body: Mapping[str, Any] | None) -> bool | None:
    """Infer boolean thinking intent from legacy ``extra_body`` keys when ``reason`` is None."""
    if not isinstance(extra_body, Mapping):
        return None
    if isinstance(extra_body.get("enable_thinking"), bool):
        return extra_body["enable_thinking"]
    reasoning = extra_body.get("reasoning")
    if isinstance(reasoning, Mapping) and isinstance(reasoning.get("enabled"), bool):
        return reasoning["enabled"]
    thinking = extra_body.get("thinking")
    if isinstance(thinking, Mapping):
        t_type = str(thinking.get("type") or "").strip().lower()
        if t_type == "enabled":
            return True
        if t_type == "disabled":
            return False
    if isinstance(extra_body.get("reason"), bool):
        return extra_body["reason"]
    return None


def strip_openai_thinking_keys(
    kwargs: Mapping[str, Any],
    *,
    strip_reasoning_effort: bool = False,
) -> dict[str, Any]:
    """Return a copy of OpenAI chat kwargs with thinking/CoT wire keys removed."""
    out = dict(kwargs)
    out.pop("reason", None)
    if strip_reasoning_effort:
        out.pop("reasoning_effort", None)
    raw_eb = out.get("extra_body")
    if isinstance(raw_eb, Mapping):
        cleaned_eb = {
            k: v for k, v in raw_eb.items()
            if k not in _OPENAI_EXTRA_BODY_THINKING_KEYS
        }
        if cleaned_eb:
            out["extra_body"] = cleaned_eb
        else:
            out.pop("extra_body", None)
    return out


def _is_openai_reasoning_model(model: str) -> bool:
    m = (model or "").strip().lower()
    leaf = m.rsplit("/", 1)[-1]
    return leaf.startswith(("o1", "o3", "o4", "gpt-5"))


def apply_openai_thinking(
    kwargs: Mapping[str, Any],
    *,
    base_url: str | None,
    model: str | None,
    reason: bool | None,
    reasoning_effort: str | None = None,
) -> tuple[dict[str, Any], bool | None, bool]:
    """Normalize and apply thinking parameters for OpenAI-compatible endpoints.

    Returns ``(out_kwargs, injected_reason, injected_reasoning_effort)`` where
    ``injected_reason`` is the boolean value injected (or ``None`` if no thinking
    parameter was added) and ``injected_reasoning_effort`` indicates whether
    top-level ``reasoning_effort`` was injected by this helper.
    """
    raw_eb = kwargs.get("extra_body")
    base_reason: bool | None = reason if isinstance(reason, bool) else extract_legacy_reason(raw_eb)
    eff_reason, active_effort = resolve_thinking_intent(base_reason, reasoning_effort)

    # Always strip legacy/raw thinking keys first so a child's reason=False cleanly overrides
    # a parent service's request_extra (reason=True) and dead extra_body["reason"] is never sent.
    out = strip_openai_thinking_keys(kwargs, strip_reasoning_effort=False)

    if eff_reason is None and active_effort is None:
        return out, None, False
    effective_reason = eff_reason if eff_reason is not None else (active_effort != "none")
    if is_reason_unsupported(base_url, model, effective_reason, active_effort):
        return strip_openai_thinking_keys(out, strip_reasoning_effort=True), None, False

    url = str(base_url or "").strip().lower()
    model_name = str(model or "").strip()

    if "api.openai.com" in url or not url:
        if active_effort is not None:
            out["reasoning_effort"] = active_effort
            return out, effective_reason, True
        if not _is_openai_reasoning_model(model_name):
            return out, None, False
        if "reasoning_effort" not in out:
            out["reasoning_effort"] = "medium" if effective_reason else "low"
            return out, effective_reason, True
        return out, None, False

    eb = dict(out.get("extra_body") or {}) if isinstance(out.get("extra_body"), Mapping) else {}
    if "openrouter.ai" in url:
        # OpenRouter uses unified `reasoning`; drop top-level `reasoning_effort` to avoid conflict.
        out.pop("reasoning_effort", None)
        if not effective_reason or active_effort == "none":
            eb["reasoning"] = {"enabled": False}
        elif active_effort is not None:
            eb["reasoning"] = {"enabled": True, "effort": active_effort}
        else:
            eb["reasoning"] = {"enabled": True}
        out["extra_body"] = eb
        return out, effective_reason, False

    if "api.deepseek.com" in url:
        eb["thinking"] = {"type": "enabled" if (effective_reason and active_effort != "none") else "disabled"}
        out["extra_body"] = eb
        return out, effective_reason, False

    if "aliyuncs.com" in url or "dashscope" in url:
        eb["enable_thinking"] = effective_reason and active_effort != "none"
        out["extra_body"] = eb
        return out, effective_reason, False

    enabled = effective_reason and active_effort != "none"
    eb["thinking"] = {"type": "enabled" if enabled else "disabled"}
    eb["enable_thinking"] = enabled
    eb["reasoning"] = {"enabled": True, "effort": active_effort} if (enabled and active_effort is not None) else {"enabled": enabled}
    out["extra_body"] = eb
    injected_re = False
    if enabled and active_effort is not None and "reasoning_effort" not in out:
        out["reasoning_effort"] = active_effort
        injected_re = True
    return out, effective_reason, injected_re


def apply_anthropic_thinking(
    kwargs: Mapping[str, Any],
    *,
    base_url: str | None,
    model: str | None,
    reason: bool | None,
    reasoning_effort: str | None = None,
) -> tuple[dict[str, Any], bool | None]:
    """Normalize and apply thinking parameters for Anthropic Messages API endpoints.

    Returns ``(out_kwargs, injected_reason)``.
    """
    out = dict(kwargs)
    out.pop("reason", None)
    out.pop("reasoning_effort", None)
    eff_reason, active_effort = resolve_thinking_intent(reason, reasoning_effort)
    if eff_reason is None:
        return out, None
    enabled = eff_reason and active_effort != "none"
    if is_reason_unsupported(base_url, model, enabled, active_effort):
        out.pop("thinking", None)
        return out, None

    if enabled:
        tc = out.get("tool_choice")
        if isinstance(tc, Mapping) and str(tc.get("type") or "").lower() in ("tool", "any"):
            # Anthropic rejects extended thinking combined with forced tool_choice.
            return out, None
        max_tok = int(out.get("max_tokens") or 4096)
        if max_tok < 1280:
            budget = 1024
            out["max_tokens"] = budget + 512
        elif active_effort in _ANTHROPIC_EFFORT_RATIO:
            budget = min(max(1024, int(max_tok * _ANTHROPIC_EFFORT_RATIO[active_effort])), max_tok - 256)
        else:
            budget = min(max(1024, max_tok // 2), max_tok - 256)
        out["thinking"] = {"type": "enabled", "budget_tokens": budget}
        # Anthropic Messages API requires temperature=1.0 when extended thinking is enabled.
        out["temperature"] = 1.0
        return out, True

    out["thinking"] = {"type": "disabled"}
    return out, False


def _extract_http_status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    resp_status = getattr(resp, "status_code", None)
    if isinstance(resp_status, int):
        return resp_status
    text = str(exc).lower()
    if "error code: 400" in text or "http 400" in text or "status 400" in text:
        return 400
    if "error code: 422" in text or "http 422" in text or "status 422" in text:
        return 422
    return None


def _collect_error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if body is not None:
        try:
            parts.append(json.dumps(body, ensure_ascii=False, default=str))
        except Exception:
            parts.append(str(body))
    return " ".join(parts).lower()


def is_thinking_history_rejection(exc: BaseException) -> bool:
    """Return True if ``exc`` is an HTTP 400/422 Anthropic message-history / signature
    thinking rejection (should trigger a per-call fallback WITHOUT poisoning cache)."""
    status = _extract_http_status(exc)
    if status not in (400, 422):
        return False
    text = _collect_error_text(exc)
    return any(m in text for m in _THINKING_HISTORY_ERROR_MARKERS)


def is_thinking_param_rejection(exc: BaseException) -> bool:
    """Return True if ``exc`` looks like an HTTP 400/422 rejection of thinking/CoT params."""
    status = _extract_http_status(exc)
    if status not in (400, 422):
        return False

    text = _collect_error_text(exc)

    if any(m in text for m in _THINKING_HISTORY_ERROR_MARKERS):
        # Message-history structure / signature errors during multi-turn tool use mean the
        # assistant history was malformed, NOT that the model rejects thinking parameters.
        # Never poison _UNSUPPORTED_REASON_CACHE for these.
        return False

    if any(m in text for m in _NON_THINKING_REJECTION_MARKERS):
        # Never mask auth, balance, rate-limit, or context-length errors unless an explicit
        # thinking/reasoning parameter name is called out.
        if not any(k in text for k in ("thinking", "enable_thinking", "reasoning", "budget_tokens")):
            return False

    has_thinking_keyword = any(k in text for k in _THINKING_PARAM_KEYWORDS)
    has_rejection_reason = any(marker in text for marker in _THINKING_REJECTION_MARKERS)
    return has_thinking_keyword and has_rejection_reason


__all__ = [
    "REASONING_EFFORT_LEVELS",
    "apply_anthropic_thinking",
    "apply_openai_thinking",
    "clear_unsupported_reason_cache",
    "extract_legacy_reason",
    "is_reason_unsupported",
    "is_thinking_history_rejection",
    "is_thinking_param_rejection",
    "mark_reason_unsupported",
    "normalize_reasoning_effort",
    "resolve_thinking_intent",
    "strip_openai_thinking_keys",
]
