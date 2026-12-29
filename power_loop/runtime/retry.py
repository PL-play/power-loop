"""LLM retry / total-timeout policy.

The policy is intentionally **library-internal** in scope: it only wraps
``LLMService.complete`` (see :meth:`AgentPipeline.call_llm`). Tools, hooks,
and message I/O do not retry — they fail loudly because they are usually
domain logic where silent retry hides bugs.

Behaviour
---------
``with_retry(call, *, policy, emit, token)``:

1. Computes a wall-clock deadline = ``now + policy.total_timeout`` (if set).
2. Loops up to ``policy.max_attempts``::

     try:
         return await call()
     except policy.retry_on as exc:
         emit(LLM_RETRY_ATTEMPTED, …)
         if last_attempt or deadline_exceeded or cancelled:
             stop
         await sleep(backoff)
   3. On *retryable* exhaustion → ``raise LLMRetryExhausted(...)``.
3. On deadline crossed → ``raise LLMTimeout(...)``.
4. On token cancel between attempts → ``raise CancellationRequested(...)``.

The caller is expected to catch ``LLMRetryExhausted`` / ``LLMTimeout`` and
**degrade** the loop (status=``"degraded"``, append a synthetic assistant
message explaining the failure). ``CancellationRequested`` is the same
exit path as a user-requested stop and is translated by the pipeline to
status=``"cancelled"``.

The retry sleep itself is async-cancellable: if ``token`` flips during the
backoff sleep, we raise ``CancellationRequested`` immediately rather than
waiting the full backoff.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TypeVar

from power_loop.contracts.errors import (
    CancellationRequested,
    LLMNonRetryable,
    LLMRetryExhausted,
    LLMTimeout,
)
from power_loop.runtime.cancellation import CancellationToken

T = TypeVar("T")


def _default_retryable() -> tuple[type[BaseException], ...]:
    """Default retryable error set.

    We catch ``Exception`` minus ``CancellationRequested`` minus
    ``asyncio.CancelledError`` minus ``KeyboardInterrupt`` (the last two
    are already excluded because they're ``BaseException``, not
    ``Exception``). This is intentionally broad: LLM SDKs differ wildly
    in their exception taxonomies (httpx errors, openai.RateLimitError,
    anthropic.APITimeoutError, plain ``TimeoutError``, json decode
    errors from malformed stream chunks…). Callers wanting tighter
    control pass an explicit tuple.
    """
    return (Exception,)


#: HTTP statuses worth retrying — the OpenAI SDK's own rule: request timeout, conflict, rate
#: limit, and any server error. Every other 4xx is the request's (or the account's) fault and
#: comes back identical on a retry: 400 bad request, 401 bad key, 402 insufficient balance,
#: 403 forbidden, 404 unknown model, 413 too large, 422 unprocessable.
_RETRYABLE_STATUSES = frozenset({408, 409, 429})


def _status_of(exc: BaseException) -> int | None:
    for attr in ("status_code", "status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    resp = getattr(exc, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


def is_permanent_llm_error(exc: BaseException) -> bool:
    """True when ``exc`` carries an HTTP status a retry cannot change (a 4xx other than
    408/409/429). Errors without a status (connection drops, mid-stream failures, timeouts)
    are NOT permanent. The default :attr:`LLMRetryPolicy.give_up_on`."""
    status = _status_of(exc)
    return status is not None and 400 <= status < 500 and status not in _RETRYABLE_STATUSES


_CONTEXT_REPAIR_MARKERS = (
    "context_length",
    "context window",
    "context length",
    "too many tokens",
    "maximum context",
    "prompt is too long",
    "token limit",
    "request_too_large",
    "上下文超长",
    "上下文长度",
)

_FORMAT_REPAIR_MARKERS = (
    "messages",
    "tool_call",
    "tool_use",
    "tool result",
    "tool_result",
    "reasoning_content",
    "message role",
    "roles must",
    "invalid json",
    "unexpected role",
)


def classify_repair_kind(status_code: int | None, detail: str) -> str | None:
    """Classify HTTP 400/413/422 provider rejections by status + detail string (Spec 04 §1.4.3)."""
    if status_code not in (400, 413, 422):
        return None
    low = (detail or "").lower()
    if status_code == 413 or any(word in low for word in _CONTEXT_REPAIR_MARKERS):
        return "context"
    if status_code in (400, 422) and any(word in low for word in _FORMAT_REPAIR_MARKERS):
        return "format"
    return None


def request_repair_kind(exc: BaseException) -> str | None:
    """Classify provider request rejections at the single shared error boundary."""
    outer_status = _status_of(exc)
    target = exc
    if isinstance(exc, LLMRetryExhausted) and exc.last_error is not None:
        target = exc.last_error
    status = _status_of(target)
    if status is None:
        status = outer_status
    detail = (
        f"{exc} {getattr(exc, 'code', '')} {getattr(exc, 'body', '')} "
        f"{target} {getattr(target, 'code', '')} {getattr(target, 'body', '')}"
    )
    return classify_repair_kind(status, detail)


@dataclass
class LLMRetryPolicy:
    """Retry policy for ``LLMService.complete`` calls.

    Attributes
    ----------
    max_attempts:
        Total physical LLM calls including the first. ``1`` disables retry.
    backoff_initial:
        Sleep before the second attempt, in seconds. Each subsequent attempt
        doubles, capped at ``backoff_max``.
    backoff_max:
        Cap for the exponential backoff sleep.
    total_timeout:
        Wall-clock seconds across all attempts (including backoff sleeps).
        ``None`` means no overall deadline; ``max_attempts`` is the only
        stop condition.
    retry_on:
        Exception types that trigger a retry. Anything outside this tuple
        bubbles up immediately (and never counts as a retry).
    give_up_on:
        ``(exc) -> bool``: True means this failure cannot be fixed by retrying — stop at once
        with :class:`LLMNonRetryable` instead of spending the remaining attempts (design/124
        Z11: an exhausted account used to be hit ``attempts × transport retries`` times per
        round). Default :func:`is_permanent_llm_error` (4xx except 408/409/429). Hosts can
        widen it (e.g. match "insufficient balance" in a streamed error text) or pass ``None``
        to retry everything ``retry_on`` matches, as before.
    """

    max_attempts: int = 3
    backoff_initial: float = 0.5
    backoff_max: float = 8.0
    total_timeout: float | None = 60.0
    retry_on: tuple[type[BaseException], ...] = field(default_factory=_default_retryable)
    give_up_on: Callable[[BaseException], bool] | None = is_permanent_llm_error

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("LLMRetryPolicy.max_attempts must be >= 1")
        if self.backoff_initial < 0 or self.backoff_max < 0:
            raise ValueError("LLMRetryPolicy backoff fields must be >= 0")
        if self.total_timeout is not None and self.total_timeout <= 0:
            raise ValueError("LLMRetryPolicy.total_timeout must be > 0 or None")

    def backoff_for_attempt(self, attempt: int) -> float:
        """Seconds to sleep before attempt index ``attempt`` (0-based).

        ``attempt=0`` is the first call: no sleep. ``attempt=1`` sleeps
        ``backoff_initial``; ``attempt=2`` doubles, etc., capped at
        ``backoff_max``.
        """
        if attempt <= 0:
            return 0.0
        # Cap the exponent before computing 2**exp: a huge max_attempts would make
        # 2**(attempt-1) exceed the max IEEE-754 double and raise OverflowError on
        # the float multiply, before min() could clamp. 2**32 s (~136 yr) already
        # dwarfs any sane backoff_max, so the cap is invisible to real configs.
        exp = min(attempt - 1, 32)
        return min(self.backoff_initial * (2 ** exp), self.backoff_max)


RetryAttemptCallback = Callable[[int, BaseException, float], None]
"""(attempt_index_just_failed, exception, next_sleep_seconds) -> None"""


async def with_retry(
    call: Callable[[], Awaitable[T]],
    *,
    policy: LLMRetryPolicy,
    token: CancellationToken,
    on_retry: RetryAttemptCallback | None = None,
    on_budget_created: Callable[[asyncio.Timeout], None] | None = None,
) -> T:
    """Drive ``call()`` under ``policy``; honour ``token``.

    See module docstring for full semantics.
    """
    start = time.monotonic()
    deadline = start + policy.total_timeout if policy.total_timeout is not None else None
    last_error: BaseException | None = None

    for attempt in range(policy.max_attempts):
        token.raise_if_cancelled()

        remaining: float | None = None
        if deadline is not None:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0:
                raise LLMTimeout(
                    elapsed=now - start,
                    attempts=attempt,
                    total_timeout=policy.total_timeout or 0.0,
                )

        try:
            if remaining is not None:
                # Bound the in-flight call by the REMAINING wall-clock budget, not just
                # the between-attempts deadline — otherwise a single hung call blows
                # past total_timeout (bounded only by the transport's own timeout). (C16)
                # Use asyncio.timeout so a TimeoutError raised by call() itself is
                # distinguished from outer total-budget expiration via budget.expired().
                budget = asyncio.timeout(remaining)
                if on_budget_created is not None:
                    on_budget_created(budget)
                try:
                    async with budget:
                        return await call()
                except TimeoutError as exc:
                    if budget.expired():
                        raise LLMTimeout(
                            elapsed=time.monotonic() - start,
                            attempts=attempt + 1,
                            total_timeout=policy.total_timeout or 0.0,
                        ) from exc
                    raise
            return await call()
        except CancellationRequested:
            raise
        except asyncio.CancelledError:
            raise
        except LLMTimeout:
            raise  # terminal: our budget timeout must not be swallowed by retry_on
        except LLMNonRetryable:
            raise  # A nested durable admission refusal never authorizes a retry.
        except policy.retry_on as exc:
            last_error = exc
            if policy.give_up_on is not None:
                try:
                    permanent = bool(policy.give_up_on(exc))
                except Exception:  # a broken classifier must not turn into a new failure mode
                    permanent = False
                if permanent:
                    raise LLMNonRetryable(attempts=attempt + 1, last_error=exc) from exc
            is_last = attempt == policy.max_attempts - 1
            if is_last:
                break

            sleep_for = policy.backoff_for_attempt(attempt + 1)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LLMTimeout(
                        elapsed=time.monotonic() - start,
                        attempts=attempt + 1,
                        total_timeout=policy.total_timeout or 0.0,
                    ) from exc
                sleep_for = min(sleep_for, remaining)

            if on_retry is not None:
                try:
                    on_retry(attempt, exc, sleep_for)
                except Exception:
                    # Hook errors must not corrupt the retry loop.
                    pass

            await _cancellable_sleep(sleep_for, token)

    assert last_error is not None  # loop only exits via return / raise / last_error set
    raise LLMRetryExhausted(attempts=policy.max_attempts, last_error=last_error) from last_error


async def _cancellable_sleep(seconds: float, token: CancellationToken, *, slice_s: float = 0.05) -> None:
    """Sleep ``seconds``, but raise ``CancellationRequested`` promptly (within one
    ``slice_s``) if ``token`` flips — rather than waiting the full backoff. Polls
    because ``CancellationToken`` (which may wrap a callable / threading.Event) is
    not awaitable."""
    remaining = seconds
    while remaining > 0:
        token.raise_if_cancelled()
        nap = slice_s if remaining > slice_s else remaining
        await asyncio.sleep(nap)
        remaining -= nap
    token.raise_if_cancelled()


__all__ = [
    "LLMRetryPolicy",
    "RetryAttemptCallback",
    "classify_repair_kind",
    "is_permanent_llm_error",
    "request_repair_kind",
    "with_retry",
]
