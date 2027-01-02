"""Protocol-agnostic unified ``SubagentManager`` core service (Design 297 / Spec 08).

Provides 1:1 behavioral parity with ``power-loop-ts/src/runtime/subagent_manager.ts``:
- Unified distributed channel (``create_child`` + ``accept``/``accept_and_claim`` + ``wake_transport``)
- Zero-DDL ``sync_wait`` with ref-counted ``worker.suspend_execution_slot``
- Strict monotonic read-only inheritance, 3-state ``allowed_definitions``, ``--task-file`` guard
- Per-parent async spawn mutex (no TOCTOU duplicate names) & post-commit deadlock-free LRU cleanup
- Four lifecycle hooks (``SUBAGENT_BEFORE_SPAWN``, ``SUBAGENT_SPAWNED``, ``SUBAGENT_SETTLED``, ``SUBAGENT_SIGNALED``)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

from power_loop._vendor.llm_client.thinking_control import normalize_reasoning_effort
from power_loop.agent.runtime_store import _is_qrow_active, now_ms
from power_loop.agent.runtime_types import (
    CancelPropagation,
    InputRef,
    Result,
    RuntimeDescriptor,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    canonical,
    plain,
    sha256_canonical,
)
from power_loop.contracts.errors import CancellationRequested, SessionBusy, SessionLeaseLost
from power_loop.contracts.hook_contexts import (
    BaseHookCtx,
    SubagentBeforeSpawnCtx,
    SubagentSettledCtx,
    SubagentSignaledCtx,
    SubagentSpawnedCtx,
)
from power_loop.contracts.hooks import HookDirective, HookPoint
from power_loop.core.agent_context import get_current_cancel_token, get_effective_tools
from power_loop.core.hooks import AgentHooks
from power_loop.runtime.definition_lookup import (
    DefinitionCatalog,
    DefinitionLookupContext,
    ResolvedAgentDefinition,
    SubagentRoleSummary,
    merge_resolved_definition,
)
from power_loop.runtime.env import RuntimeEnv
from power_loop.runtime.event_subscriptions import (
    DEFAULT_COALESCE_SECONDS,
    MAX_COALESCE_SECONDS,
    EventSubscriptionRecord,
    emit_subtree_event,
    parse_subscribe_input,
)
from power_loop.runtime.file_backend import (
    DEFAULT_FILE_BACKEND,
    is_local_file_backend,
    lexical_resolve_target,
)
from power_loop.runtime.message_ref import MessageRef
from power_loop.runtime.runtime_state import ToolRuntimeContext, get_tool_runtime_context

log = logging.getLogger(__name__)

SUBAGENT_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
RESERVED_SUBAGENT_NAMES: frozenset[str] = frozenset({"parent", "all", "self", "none"})

DEFAULT_MAX_TASK_FILE_BYTES = 65_536
DEFAULT_MAX_ACTIVE_CHILDREN = 4
DEFAULT_MAX_OPEN_CHILDREN = 16
DEFAULT_SYNC_TIMEOUT_S = 180.0
MIN_SYNC_TIMEOUT_S = 10.0
MAX_SYNC_TIMEOUT_S = 600.0


@dataclass(frozen=True)
class AdHocCeiling:
    tools: tuple[str, ...] | list[str] | None = None
    skills: tuple[str, ...] | list[str] | None = None
    system_prompt: str | None = None
    system_prompt_prefix: str | None = None
    model: str | None = None
    max_rounds: int | None = None
    reasoning_effort: str | None = None
    skill_normalizer: Callable[[str], str] | None = None


@dataclass(frozen=True)
class ReadOnlyPolicy:
    denied_tools: AbstractSet[str] = field(default_factory=frozenset)
    default_tools: AbstractSet[str] = field(default_factory=frozenset)
    prompt_notice: str | None = None


def _clamp_timeout_s(raw: float | int | None, fallback: float) -> float:
    if raw is None:
        return fallback
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RuntimeRequestError("invalid_options", "timeout_s must be a finite number")
    val = float(raw)
    if val != val or val in (float("inf"), float("-inf")):
        raise RuntimeRequestError("invalid_options", "timeout_s must be a finite number")
    return max(MIN_SYNC_TIMEOUT_S, min(MAX_SYNC_TIMEOUT_S, val))


def _parse_descriptor_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        parsed = json.loads(raw)
        cfg = parsed.get("config") if isinstance(parsed, dict) else None
        return dict(cfg) if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _extract_name_from_row(row: Mapping[str, Any]) -> str | None:
    cfg = _parse_descriptor_config(row.get("descriptor_json"))
    raw_child_spec = cfg.get("child_spec") if isinstance(cfg.get("child_spec"), dict) else None
    raw = cfg.get("name") or (raw_child_spec.get("name") if raw_child_spec else None)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _extract_role_from_row(row: Mapping[str, Any]) -> str | None:
    cfg = _parse_descriptor_config(row.get("descriptor_json"))
    raw_child_spec = cfg.get("child_spec") if isinstance(cfg.get("child_spec"), dict) else None
    raw = (
        cfg.get("specialist_definition")
        or (raw_child_spec.get("definition") if raw_child_spec else None)
        or cfg.get("definition")
    )
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _is_pure_agent_row(row: Mapping[str, Any]) -> bool:
    if str(row.get("session_kind") or "") != "agent":
        return False
    cfg = _parse_descriptor_config(row.get("descriptor_json"))
    return "workflow_node" not in cfg


def _truncate_line(raw: Any, max_chars: int = 160) -> str:
    text = raw if isinstance(raw, str) else ("" if raw is None else json.dumps(raw, ensure_ascii=False))
    single = re.sub(r"\s+", " ", text).strip()
    if len(single) <= max_chars:
        return single
    return single[: max(0, max_chars - 1)] + "…"


def _format_settled_payload(
    res: Result,
    *,
    name: str | None,
    role: str | None,
    duration_ms: int | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": res.status,
        "session_id": res.target.session_id,
        "result": res.final_text,
        "rounds": res.rounds,
        "send_index": res.send_index,
    }
    if name:
        out["name"] = name
    if role:
        out["role"] = role
    if res.structured_output is not None:
        out["structured_output"] = plain(res.structured_output)
    if duration_ms is not None:
        out["duration_ms"] = duration_ms
    if res.error:
        out["error"] = res.error
    if res.error_code:
        out["error_code"] = res.error_code
    return out


def _expected_child_session_id(
    store_id: str,
    parent_sid: str,
    call_ref: MessageRef,
    tool_call_id: str,
) -> str:
    return "ses_" + sha256_canonical([
        "child", store_id, parent_sid, call_ref.to_dict(), tool_call_id,
    ])[:56]


class SubagentManager:
    """Unified multi-agent orchestration manager for ``power-loop`` Python SDK."""

    def __init__(
        self,
        *,
        runtime: Any,
        definition_catalog: DefinitionCatalog | None = None,
        ad_hoc_ceiling: AdHocCeiling | None = None,
        read_only_policy: ReadOnlyPolicy | None = None,
        runtime_env: RuntimeEnv | None = None,
        max_task_file_bytes: int = DEFAULT_MAX_TASK_FILE_BYTES,
        max_active_children: int | None = DEFAULT_MAX_ACTIVE_CHILDREN,
        max_open_children: int | None = DEFAULT_MAX_OPEN_CHILDREN,
        default_sync_timeout_s: float = DEFAULT_SYNC_TIMEOUT_S,
        default_subscriptions: Any = None,
        default_coalesce_seconds: int = DEFAULT_COALESCE_SECONDS,
        allow_custom_adhoc: bool = True,
        expose_subscriptions: bool = False,
        hooks: AgentHooks | None = None,
    ) -> None:
        self.runtime = runtime
        self.definition_catalog = definition_catalog
        self.ad_hoc_ceiling = ad_hoc_ceiling
        self.read_only_policy = read_only_policy
        self.runtime_env = runtime_env
        self.max_task_file_bytes = (
            int(max_task_file_bytes) if max_task_file_bytes > 0 else DEFAULT_MAX_TASK_FILE_BYTES
        )
        self.max_active_children = max_active_children
        self.max_open_children = max_open_children
        self.default_sync_timeout_s = _clamp_timeout_s(default_sync_timeout_s, DEFAULT_SYNC_TIMEOUT_S)
        self.default_subscriptions = default_subscriptions
        if (
            isinstance(default_coalesce_seconds, bool)
            or not isinstance(default_coalesce_seconds, int)
            or not (0 <= default_coalesce_seconds <= MAX_COALESCE_SECONDS)
        ):
            raise RuntimeRequestError(
                "invalid_options",
                f"default_coalesce_seconds must be an integer in 0..{MAX_COALESCE_SECONDS}",
            )
        self.default_coalesce_seconds = default_coalesce_seconds
        self.allow_custom_adhoc = bool(allow_custom_adhoc)
        self.expose_subscriptions = bool(expose_subscriptions)
        self.hooks = hooks

        self._spawn_locks: dict[str, asyncio.Lock] = {}
        self._spawn_lock_refs: dict[str, int] = {}
        self._touched_by_turn: dict[tuple[str, int], set[str]] = {}

    @asynccontextmanager
    async def _parent_spawn_lock(self, parent_sid: str):
        lock = self._spawn_locks.get(parent_sid)
        if lock is None:
            lock = asyncio.Lock()
            self._spawn_locks[parent_sid] = lock
        self._spawn_lock_refs[parent_sid] = self._spawn_lock_refs.get(parent_sid, 0) + 1
        try:
            async with lock:
                yield
        finally:
            rem = self._spawn_lock_refs.get(parent_sid, 1) - 1
            if rem <= 0:
                self._spawn_lock_refs.pop(parent_sid, None)
                if self._spawn_locks.get(parent_sid) is lock and not lock.locked():
                    self._spawn_locks.pop(parent_sid, None)
            else:
                self._spawn_lock_refs[parent_sid] = rem

    def _mark_touched(self, parent_sid: str, send_index: int | None, child_sid: str) -> None:
        key = (parent_sid, int(send_index or 0))
        bucket = self._touched_by_turn.get(key)
        if bucket is None:
            if len(self._touched_by_turn) > 512:
                oldest = next(iter(self._touched_by_turn))
                self._touched_by_turn.pop(oldest, None)
            bucket = set()
            self._touched_by_turn[key] = bucket
        bucket.add(child_sid)

    def _get_touched_set(self, parent_sid: str, send_index: int | None) -> frozenset[str]:
        bucket = self._touched_by_turn.get((parent_sid, int(send_index or 0)))
        return frozenset(bucket) if bucket else frozenset()

    def _require_context(self) -> tuple[ToolRuntimeContext, str, Any, Any, Any]:
        tool_ctx = get_tool_runtime_context(required=True)
        caller_sid = tool_ctx.session_id
        assert caller_sid is not None
        loop = tool_ctx.loop
        worker_ctx = getattr(loop, "_runtime_worker_context", None) if loop is not None else None
        worker = getattr(loop, "_runtime_worker", None) if loop is not None else self.runtime.worker
        if worker is None:
            worker = self.runtime.worker
        return tool_ctx, caller_sid, self.runtime.store, worker, worker_ctx

    def _resolve_cancel_token(self, worker_ctx: Any):
        tok = get_current_cancel_token()
        if tok is not None:
            return tok
        return getattr(worker_ctx, "stop", None) if worker_ctx is not None else None

    async def _fire_hook(
        self,
        point: HookPoint,
        ctx: BaseHookCtx,
        tool_ctx: ToolRuntimeContext,
    ) -> BaseHookCtx:
        targets: list[AgentHooks] = []
        seen_ids: set[int] = set()
        for h in (tool_ctx.hooks, self.hooks, getattr(self.runtime, "hooks", None)):
            if isinstance(h, AgentHooks) and id(h) not in seen_ids:
                seen_ids.add(id(h))
                targets.append(h)
        for h in targets:
            await h.run_typed_async(point, ctx)
            if point == HookPoint.SUBAGENT_BEFORE_SPAWN and ctx.directive == HookDirective.SKIP:
                break
        return ctx

    async def _get_session_row(self, session_id: str) -> dict[str, Any] | None:
        inputs = self.runtime.client.inputs
        row = await inputs.db.fetchone(
            f"SELECT * FROM {inputs.s} WHERE session_id=?", (session_id,),
        )
        return dict(row) if row is not None else None

    async def _list_direct_child_rows(
        self,
        parent_sid: str,
        *,
        limit: int = 200,
        lifecycle: str = "all",
        order: str = "asc",
    ) -> list[dict[str, Any]]:
        inputs = self.runtime.client.inputs
        lc_sql = ""
        if lifecycle == "open":
            lc_sql = " AND lifecycle='open'"
        elif lifecycle == "not_closed":
            lc_sql = " AND lifecycle<>'closed'"
        order_sql = "ORDER BY created_at DESC, session_id DESC" if order == "desc" else "ORDER BY created_at ASC, session_id ASC"
        rows = await inputs.db.fetchall(
            f"SELECT * FROM {inputs.s} WHERE parent_session_id=?{lc_sql} "
            f"{order_sql} LIMIT ?",
            (parent_sid, limit),
        )
        return [dict(r) for r in rows]

    async def _list_filtered_roles(
        self,
        parent_desc: RuntimeDescriptor,
        parent_sid: str,
    ) -> list[SubagentRoleSummary]:
        cat = self.definition_catalog
        if cat is None:
            return []
        allowed = cat.allowed_definitions
        if allowed is not None and len(allowed) == 0:
            return []
        if cat.list is None:
            if allowed is not None:
                return [SubagentRoleSummary(name=n) for n in sorted(allowed)]
            return []
        raw_res = cat.list(
            parent_descriptor=parent_desc,
            parent_session_id=parent_sid,
            allowed_definitions=allowed,
        )
        if asyncio.iscoroutine(raw_res) or hasattr(raw_res, "__await__"):
            raw_res = await raw_res
        out: list[SubagentRoleSummary] = []
        for item in raw_res:
            if allowed is not None and item.name not in allowed:
                continue
            out.append(item)
        return out

    async def _read_task_file(self, raw_path: str, tool_ctx: ToolRuntimeContext) -> str:
        env = tool_ctx.runtime_env or self.runtime_env
        if env is None:
            raise RuntimeRequestError(
                "feature_unavailable",
                "cannot read task_file: no RuntimeEnv / FileBackend is configured",
            )
        fb = env.file_backend if env.file_backend is not None else DEFAULT_FILE_BACKEND
        if is_local_file_backend(fb):
            try:
                lex_target = lexical_resolve_target(raw_path, env, "read")
            except Exception as exc:
                raise RuntimeRequestError("forbidden", f"task_file path rejected: {exc}") from exc
            if lex_target.root_kind not in ("workspace", "readonly"):
                raise RuntimeRequestError(
                    "forbidden",
                    f"task_file must reside in workspace or a read-only root (got root_kind='{lex_target.root_kind}')",
                )
            lex_segments = [s for s in lex_target.rel_path.split("/") if s]
            if any(s == ".git" for s in lex_segments):
                raise RuntimeRequestError("forbidden", "task_file under .git/ is forbidden")
            cur = Path(lex_target.root_path)
            for seg in lex_segments:
                cur = cur / seg
                try:
                    if os.path.islink(cur):
                        raise RuntimeRequestError(
                            "forbidden",
                            f"task_file cannot be a symbolic link: {raw_path}",
                        )
                except OSError:
                    break

        try:
            target = fb.resolve_target(raw_path, env, "read")
        except Exception as exc:
            raise RuntimeRequestError("forbidden", f"task_file path rejected: {exc}") from exc

        if target.root_kind not in ("workspace", "readonly"):
            raise RuntimeRequestError(
                "forbidden",
                f"task_file must reside in workspace or a read-only root (got root_kind='{target.root_kind}')",
            )
        segments = [s for s in target.rel_path.split("/") if s]
        if any(s == ".git" for s in segments):
            raise RuntimeRequestError("forbidden", "task_file under .git/ is forbidden")

        lst = fb.lstat(target)
        if lst is None:
            raise RuntimeRequestError("not_found", f"task_file not found: {raw_path}")
        if lst.is_symlink:
            raise RuntimeRequestError("forbidden", f"task_file cannot be a symbolic link: {raw_path}")
        st = fb.stat(target)
        if st is None or st.is_dir or not st.is_file:
            raise RuntimeRequestError("invalid_options", f"task_file must be a regular file: {raw_path}")
        if st.size > self.max_task_file_bytes:
            raise RuntimeRequestError(
                "invalid_options",
                f"task_file exceeds maximum size of {self.max_task_file_bytes} bytes (got {st.size} bytes)",
            )

        data = fb.read_bytes(target, offset=0, max_bytes=self.max_task_file_bytes + 1)
        if len(data) > self.max_task_file_bytes:
            raise RuntimeRequestError(
                "invalid_options",
                f"task_file exceeds maximum size of {self.max_task_file_bytes} bytes",
            )
        if b"\x00" in data:
            raise RuntimeRequestError(
                "invalid_options",
                f"task_file appears to be binary (contains NUL byte): {raw_path}",
            )
        text = data.decode("utf-8", errors="replace")
        if not text.strip():
            raise RuntimeRequestError("invalid_options", f"task_file is empty: {raw_path}")
        return text

    @staticmethod
    def _validate_subagent_name(raw: str) -> str:
        trimmed = raw.strip()
        if not trimmed:
            raise RuntimeRequestError("invalid_options", "name must be a non-empty string")
        if trimmed.lower() in RESERVED_SUBAGENT_NAMES:
            raise RuntimeRequestError(
                "invalid_options",
                f"name '{trimmed}' is reserved (forbidden: parent, all, self, none)",
            )
        if not SUBAGENT_NAME_RE.fullmatch(trimmed):
            raise RuntimeRequestError(
                "invalid_options",
                f"invalid subagent name '{trimmed}' (must match /^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,47}}$/)",
            )
        return trimmed

    async def _resolve_direct_child(
        self,
        parent_sid: str,
        raw_target: str,
        *,
        allow_closed: bool = False,
    ) -> dict[str, Any]:
        target = raw_target.strip()
        if not target:
            raise RuntimeRequestError("invalid_options", "target is required")

        # 1. Direct PK lookup by session_id (never blinded by >200 closed siblings)
        direct_row = await self._get_session_row(target)
        if (
            direct_row is not None
            and str(direct_row.get("parent_session_id") or "") == parent_sid
            and _is_pure_agent_row(direct_row)
        ):
            return direct_row

        # 2. SQL-filtered open direct children by name
        open_children = [
            r for r in await self._list_direct_child_rows(parent_sid, lifecycle="open")
            if _is_pure_agent_row(r)
        ]
        open_by_name = [r for r in open_children if _extract_name_from_row(r) == target]
        if len(open_by_name) == 1:
            return open_by_name[0]
        if len(open_by_name) > 1:
            ids = ", ".join(str(r["session_id"]) for r in open_by_name)
            raise RuntimeRequestError(
                "ambiguous_target",
                f"ambiguous subagent name '{target}' matches multiple open sessions ({ids}); specify session_id explicitly",
            )

        # 3. Fallback to non-open children by name if allowed (newest first)
        if allow_closed:
            recent_all = [
                r for r in await self._list_direct_child_rows(parent_sid, lifecycle="all", order="desc")
                if _is_pure_agent_row(r)
            ]
            closed_by_name = [
                r for r in recent_all
                if str(r["lifecycle"]) != "open" and _extract_name_from_row(r) == target
            ]
            if len(closed_by_name) == 1:
                return closed_by_name[0]
            if len(closed_by_name) > 1:
                ids = ", ".join(str(r["session_id"]) for r in closed_by_name)
                raise RuntimeRequestError(
                    "ambiguous_target",
                    f"ambiguous subagent name '{target}' matches multiple sessions ({ids}); specify session_id explicitly",
                )

        available = [
            f"{nm} ({r['session_id']})" if (nm := _extract_name_from_row(r)) else str(r["session_id"])
            for r in open_children
        ]
        hint = f" Active children: {', '.join(available)}" if available else " No open children."
        raise RuntimeRequestError("not_found", f"subagent '{target}' not found.{hint}")

    async def _collect_subtree_rows(
        self,
        root_row: Mapping[str, Any],
        *,
        pure_agent_only: bool = True,
    ) -> list[dict[str, Any]]:
        inputs = self.runtime.client.inputs
        start_sid = str(root_row["session_id"])
        root_session_id = str(root_row["root_session_id"])
        start_depth = int(root_row["depth"])
        all_rows = await inputs.db.fetchall(
            f"SELECT session_id,parent_session_id,root_session_id,depth,session_kind,lifecycle,"
            "execution_state,send_index,pending_count,wake_pending_count,cancel_propagation,"
            f"descriptor_json,result_route_json,created_at,updated_at FROM {inputs.s} "
            "WHERE root_session_id=? AND depth>? ORDER BY depth ASC, created_at ASC, session_id ASC",
            (root_session_id, start_depth),
        )
        by_parent: dict[str, list[dict[str, Any]]] = {}
        for r in all_rows:
            d = dict(r)
            if pure_agent_only and not _is_pure_agent_row(d):
                continue
            pid = "" if d["parent_session_id"] is None else str(d["parent_session_id"])
            by_parent.setdefault(pid, []).append(d)
        result: list[dict[str, Any]] = []
        queue = [start_sid]
        while queue:
            cur = queue.pop(0)
            for child in by_parent.get(cur, ()):
                result.append(child)
                queue.append(str(child["session_id"]))
        return result

    async def _resolve_subtree_target(self, caller_sid: str, raw_target: str) -> dict[str, Any]:
        target = raw_target.strip()
        if not target:
            raise RuntimeRequestError("invalid_options", "target is required")
        if target == caller_sid:
            self_row = await self._get_session_row(caller_sid)
            if self_row is None:
                raise RuntimeRequestError("not_found", caller_sid)
            return self_row
        try:
            return await self._resolve_direct_child(caller_sid, target, allow_closed=True)
        except RuntimeRequestError as exc:
            if exc.code == "ambiguous_target":
                raise

        caller_row = await self._get_session_row(caller_sid)
        if caller_row is None:
            raise RuntimeRequestError("not_found", caller_sid)
        descendants = await self._collect_subtree_rows(caller_row, pure_agent_only=True)
        for d in descendants:
            if str(d["session_id"]) == target:
                return d
        open_by_name = [
            d for d in descendants
            if str(d["lifecycle"]) == "open" and _extract_name_from_row(d) == target
        ]
        if len(open_by_name) == 1:
            return open_by_name[0]
        if len(open_by_name) > 1:
            ids = ", ".join(str(d["session_id"]) for d in open_by_name)
            raise RuntimeRequestError(
                "ambiguous_target",
                f"ambiguous subagent name '{target}' matches multiple open descendants ({ids}); specify session_id",
            )
        raise RuntimeRequestError("not_found", f"subagent '{target}' not found in subtree")

    async def _enforce_post_commit_lru_cleanup(
        self,
        parent_sid: str,
        parent_row: Mapping[str, Any],
        newly_created_sid: str,
        send_index: int | None,
    ) -> None:
        if self.max_open_children is None or self.max_open_children < 1:
            return
        try:
            store = self.runtime.store
            inputs = self.runtime.client.inputs
            open_children = [
                r for r in await self._list_direct_child_rows(parent_sid, lifecycle="open")
                if _is_pure_agent_row(r)
            ]
            if len(open_children) <= self.max_open_children:
                return

            touched = self._get_touched_set(parent_sid, send_index)
            candidates = [
                r for r in open_children
                if str(r["session_id"]) != newly_created_sid
                and str(r["session_id"]) not in touched
                and str(r["execution_state"]) == "idle"
                and int(r["pending_count"]) == 0
                and int(r["wake_pending_count"]) == 0
            ]
            candidates.sort(key=lambda r: (int(r["updated_at"]), str(r["session_id"])))

            actor = TrustedActor(str(parent_row["tenant_id"]), str(parent_row["principal_id"]), parent_sid)
            excess = len(open_children) - self.max_open_children
            for cand in candidates:
                if excess <= 0:
                    break
                cand_sid = str(cand["session_id"])
                # Skip children with active waiting_continuation rows
                wc_row = await inputs.db.fetchone(
                    f"SELECT 1 FROM {inputs.q} WHERE session_id=? "
                    "AND status='waiting_continuation' AND terminal_status IS NULL LIMIT 1",
                    (cand_sid,),
                )
                if wc_row is not None:
                    continue
                timers = await store.list_timers(cand_sid, statuses=("armed", "firing"))
                if timers:
                    continue
                descendants = await self._collect_subtree_rows(cand, pure_agent_only=False)
                if any(
                    str(d["lifecycle"]) != "closed"
                    and (
                        str(d["execution_state"]) != "idle"
                        or int(d["pending_count"]) > 0
                        or int(d["wake_pending_count"]) > 0
                    )
                    for d in descendants
                ):
                    continue
                if any(str(d["lifecycle"]) == "open" for d in descendants):
                    continue
                try:
                    # Strictly use inputs.close() (never set_lifecycle with inflight='abort') so a concurrent
                    # send/wake raises SessionBusy and falls through to the next idle candidate safely!
                    await inputs.close(TargetRef(store.store_id, cand_sid), actor=actor)
                    excess -= 1
                except (SessionBusy, RuntimeRequestError):
                    continue
        except Exception:
            # Best-effort post-commit LRU cleanup must never fail an already-committed run()
            log.debug("post-commit LRU cleanup skipped on transient error", exc_info=True)

    async def _wait_single_input(
        self,
        input_ref: InputRef,
        *,
        actor: TrustedActor,
        deadline_ms: int,
        cancel_token: Any,
    ) -> Result:
        cancellable = cancel_token is not None and not getattr(cancel_token, "is_never", False)
        if cancellable:
            cancel_token.raise_if_cancelled()
            wait_task = asyncio.create_task(
                self.runtime.client.wait(input_ref, actor=actor, deadline_ms=deadline_ms)
            )
            stop_task = asyncio.create_task(cancel_token.wait())
            try:
                done, _ = await asyncio.wait(
                    {wait_task, stop_task}, return_when=asyncio.FIRST_COMPLETED,
                )
                if stop_task in done or cancel_token.is_cancelled():
                    wait_task.cancel()
                    stop_task.cancel()
                    await asyncio.gather(wait_task, stop_task, return_exceptions=True)
                    raise CancellationRequested(getattr(cancel_token, "reason", None) or "cancelled")
                stop_task.cancel()
                await asyncio.gather(stop_task, return_exceptions=True)
                return wait_task.result()
            except CancellationRequested:
                raise
            except BaseException:
                stop_task.cancel()
                wait_task.cancel()
                await asyncio.gather(wait_task, stop_task, return_exceptions=True)
                raise
        return await self.runtime.client.wait(input_ref, actor=actor, deadline_ms=deadline_ms)

    async def _await_sync_child_input(
        self,
        *,
        parent_sid: str,
        parent_target: TargetRef,
        actor: TrustedActor,
        child_target: TargetRef,
        input_ref: InputRef,
        child_name: str | None,
        child_role: str | None,
        timeout_s: float,
        started_at_ms: int,
        tool_ctx: ToolRuntimeContext,
        worker: Any,
        worker_ctx: Any,
    ) -> dict[str, Any]:
        from power_loop.agent.runtime_types import WaitTimeout

        cancel_token = self._resolve_cancel_token(worker_ctx)
        deadline_ms = now_ms() + int(timeout_s * 1000)
        try:
            async with worker.suspend_execution_slot(
                worker_ctx, cancel_token=cancel_token, child_sids=(child_target.session_id,),
            ):
                res = await self._wait_single_input(
                    input_ref, actor=actor, deadline_ms=deadline_ms, cancel_token=cancel_token,
                )
            duration_ms = max(0, now_ms() - started_at_ms)
            await self._fire_hook(
                HookPoint.SUBAGENT_SETTLED,
                SubagentSettledCtx(
                    parent_session_id=parent_sid,
                    child_session_id=child_target.session_id,
                    name=child_name,
                    role=child_role,
                    status=res.status,
                    degraded_to_bg=False,
                    duration_ms=duration_ms,
                    rounds=res.rounds,
                    error_code=res.error_code,
                ),
                tool_ctx,
            )
            return _format_settled_payload(res, name=child_name, role=child_role, duration_ms=duration_ms)
        except (CancellationRequested, asyncio.CancelledError, SessionLeaseLost):
            # Invariant 4: Parent abort/cancel MUST NOT call promote_sync_wait_to_async!
            raise
        except WaitTimeout:
            promo = await self.runtime.client.inputs.promote_sync_wait_to_async(
                child_target,
                actor=actor,
                expected_message_id=input_ref.message_id,
                parent_target=parent_target,
            )
            duration_ms = max(0, now_ms() - started_at_ms)
            if not promo.promoted and promo.settled_result is not None:
                # Branch A: microsecond race already settled
                await self._fire_hook(
                    HookPoint.SUBAGENT_SETTLED,
                    SubagentSettledCtx(
                        parent_session_id=parent_sid,
                        child_session_id=child_target.session_id,
                        name=child_name,
                        role=child_role,
                        status=promo.settled_result.status,
                        degraded_to_bg=False,
                        duration_ms=duration_ms,
                        rounds=promo.settled_result.rounds,
                        error_code=promo.settled_result.error_code,
                    ),
                    tool_ctx,
                )
                return _format_settled_payload(
                    promo.settled_result, name=child_name, role=child_role, duration_ms=duration_ms,
                )
            # Branch B: smoothly demoted to background
            await self._fire_hook(
                HookPoint.SUBAGENT_SETTLED,
                SubagentSettledCtx(
                    parent_session_id=parent_sid,
                    child_session_id=child_target.session_id,
                    name=child_name,
                    role=child_role,
                    status="running_in_background",
                    degraded_to_bg=True,
                    duration_ms=duration_ms,
                    rounds=promo.send_index,
                    error_code=None,
                ),
                tool_ctx,
            )
            out: dict[str, Any] = {
                "status": "running_in_background",
                "session_id": child_target.session_id,
                "state": promo.state,
                "send_index": promo.send_index,
                "duration_ms": duration_ms,
                "notice": (
                    f"Timed out after {timeout_s:g}s; subagent continues running in the background "
                    "and will notify you upon completion (or inspect via ps/logs/wait)."
                ),
            }
            if child_name:
                out["name"] = child_name
            if child_role:
                out["role"] = child_role
            return out

    # ═══════════════════════════════════════════════════════════════════════
    # 1. roles()
    # ═══════════════════════════════════════════════════════════════════════

    async def roles(self) -> dict[str, Any]:
        tool_ctx, caller_sid, _store, _worker, _worker_ctx = self._require_context()
        parent_row = await self._get_session_row(caller_sid)
        if parent_row is None:
            raise RuntimeRequestError("not_found", "caller session")
        parent_desc = RuntimeDescriptor(**json.loads(str(parent_row["descriptor_json"])))
        role_list = await self._list_filtered_roles(parent_desc, caller_sid)

        out: dict[str, Any] = {
            "roles": [
                {
                    "name": r.name,
                    **({"description": r.description} if r.description else {}),
                    **({"read_only": r.read_only} if r.read_only is not None else {}),
                    **({"model": r.model} if r.model else {}),
                    **({"aliases": list(r.aliases)} if r.aliases else {}),
                }
                for r in role_list
            ],
            "allow_custom_adhoc": self.allow_custom_adhoc,
        }

        if self.allow_custom_adhoc:
            parent_cfg = dict(parent_desc.config)
            eff_tools_ctx = get_effective_tools()
            loop_reg = getattr(tool_ctx.loop, "tool_registry", None) if tool_ctx.loop is not None else None
            if isinstance(parent_cfg.get("tools"), (list, tuple)):
                parent_tools: list[str] | None = [
                    t for t in parent_cfg["tools"] if isinstance(t, str)
                ]
            elif eff_tools_ctx is not None:
                parent_tools = list(eff_tools_ctx)
            elif loop_reg is not None:
                parent_tools = list(loop_reg.names())
            else:
                parent_tools = None

            ceiling_tools = (
                list(self.ad_hoc_ceiling.tools)
                if self.ad_hoc_ceiling is not None and self.ad_hoc_ceiling.tools is not None
                else parent_tools
            )
            if bool(parent_cfg.get("read_only")) and self.read_only_policy is not None:
                if ceiling_tools is not None:
                    ceiling_tools = [
                        t for t in ceiling_tools if t not in self.read_only_policy.denied_tools
                    ]
                elif self.read_only_policy.default_tools:
                    ceiling_tools = [
                        t for t in self.read_only_policy.default_tools
                        if t not in self.read_only_policy.denied_tools
                    ]

            if self.ad_hoc_ceiling is not None and self.ad_hoc_ceiling.skills is not None:
                ceiling_skills: list[str] | None = list(self.ad_hoc_ceiling.skills)
            elif isinstance(parent_cfg.get("skills"), (list, tuple)):
                ceiling_skills = [s for s in parent_cfg["skills"] if isinstance(s, str)]
            else:
                ceiling_skills = None

            adhoc_info: dict[str, Any] = {
                "tools": sorted(ceiling_tools) if ceiling_tools is not None else None,
                "skills": sorted(ceiling_skills) if ceiling_skills is not None else None,
            }
            if self.ad_hoc_ceiling is not None:
                if self.ad_hoc_ceiling.max_rounds:
                    adhoc_info["max_rounds"] = self.ad_hoc_ceiling.max_rounds
                if self.ad_hoc_ceiling.reasoning_effort:
                    adhoc_info["reasoning_effort"] = self.ad_hoc_ceiling.reasoning_effort
            out["adhoc_ceiling"] = adhoc_info

        return out

    # ═══════════════════════════════════════════════════════════════════════
    # 2. run()
    # ═══════════════════════════════════════════════════════════════════════

    async def run(
        self,
        *,
        task: str | None = None,
        task_file: str | None = None,
        role: str | None = None,
        name: str | None = None,
        read_only: bool = False,
        background: bool = False,
        effort: str | None = None,
        timeout_s: float | None = None,
        tools: Sequence[str] | None = None,
        skills: Sequence[str] | None = None,
        system_prompt: str | None = None,
        max_rounds: int | None = None,
        model: str | None = None,
        cancel_propagation: CancelPropagation = "linked",
        auto_close: bool = False,
        subscribe: Any = None,
    ) -> dict[str, Any]:
        started_at_ms = now_ms()
        tool_ctx, parent_sid, store, worker, worker_ctx = self._require_context()
        parent_row = await self._get_session_row(parent_sid)
        if parent_row is None:
            raise RuntimeRequestError("not_found", "parent session")

        parent_desc = RuntimeDescriptor(**json.loads(str(parent_row["descriptor_json"])))
        parent_depth = int(parent_row["depth"])
        parent_cfg = dict(parent_desc.config)
        raw_p_depth = parent_cfg.get("agent_depth")
        parent_agent_depth = int(raw_p_depth) if isinstance(raw_p_depth, int) and not isinstance(raw_p_depth, bool) else parent_depth
        raw_p_max = parent_cfg.get("max_agent_depth")
        parent_max_depth = int(raw_p_max) if isinstance(raw_p_max, int) and not isinstance(raw_p_max, bool) else 1

        if "workflow_node" in parent_cfg or parent_agent_depth + 1 > parent_max_depth:
            raise RuntimeRequestError("forbidden", "execution_role_forbids_subagent")

        raw_task = task if isinstance(task, str) else ""
        raw_task_file = task_file.strip() if isinstance(task_file, str) else ""
        if raw_task.strip() and raw_task_file:
            raise RuntimeRequestError("invalid_options", "specify either 'task' or 'task_file', not both")
        task_text = await self._read_task_file(raw_task_file, tool_ctx) if raw_task_file else raw_task
        if not task_text.strip():
            raise RuntimeRequestError("invalid_options", "task (or task_file) is required")

        requested_name = (
            self._validate_subagent_name(str(name))
            if name is not None and str(name).strip() != ""
            else None
        )
        bg = bool(background)
        mode: Literal["sync", "bg"] = "bg" if bg else "sync"
        eff_timeout_s = _clamp_timeout_s(timeout_s, self.default_sync_timeout_s)

        requested_effort: str | None = None
        if effort is not None and str(effort).strip() != "":
            norm = normalize_reasoning_effort(effort)
            if norm is None:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"invalid effort '{effort}' (valid: none, minimal, low, medium, high, xhigh)",
                )
            requested_effort = norm

        # Parent effective tool & skill ceilings
        loop_reg = getattr(tool_ctx.loop, "tool_registry", None) if tool_ctx.loop is not None else None
        cfg_allowed_tools = (
            {t for t in parent_cfg["tools"] if isinstance(t, str)}
            if isinstance(parent_cfg.get("tools"), (list, tuple))
            else None
        )
        eff_tools_ctx = get_effective_tools()
        if eff_tools_ctx is not None:
            ctx_allowed_tools: set[str] | None = set(eff_tools_ctx)
        elif loop_reg is not None:
            ctx_allowed_tools = set(loop_reg.names())
        else:
            ctx_allowed_tools = None

        if cfg_allowed_tools is not None and ctx_allowed_tools is not None:
            parent_allowed_tools: set[str] | None = cfg_allowed_tools & ctx_allowed_tools
        elif cfg_allowed_tools is not None:
            parent_allowed_tools = set(cfg_allowed_tools)
        elif ctx_allowed_tools is not None:
            parent_allowed_tools = set(ctx_allowed_tools)
        else:
            parent_allowed_tools = None

        raw_parent_skills = parent_cfg.get("skills")
        if raw_parent_skills is None and isinstance(parent_cfg.get("child_spec"), Mapping):
            raw_parent_skills = parent_cfg["child_spec"].get("skills")
        parent_allowed_skills = (
            {s.strip() for s in raw_parent_skills if isinstance(s, str) and s.strip()}
            if isinstance(raw_parent_skills, (list, tuple))
            else None
        )

        role_name = role.strip() if isinstance(role, str) and role.strip() else None
        effective_cancel_prop: CancelPropagation = "independent" if cancel_propagation == "independent" else "linked"
        effective_auto_close = bool(auto_close)
        effective_read_only = bool(parent_cfg.get("read_only")) or bool(read_only)

        def normalize_skills(items: Sequence[str]) -> list[str]:
            fn = self.ad_hoc_ceiling.skill_normalizer if self.ad_hoc_ceiling else None
            return [
                (fn(s) if fn else s.strip()).strip()
                for s in items
                if (fn(s) if fn else s.strip()).strip()
            ]

        def apply_read_only_enforcement(
            *,
            cur_tools: list[str] | None,
            tools_explicitly_declared: bool,
            explicit_caller_tools: Sequence[str] | None,
            upper_bound_tools: AbstractSet[str] | None,
            prefix: str | None,
        ) -> tuple[list[str] | None, str | None]:
            if not effective_read_only:
                return cur_tools, prefix
            ro_policy = self.read_only_policy
            next_tools = list(cur_tools) if cur_tools is not None else None
            if ro_policy is not None:
                if explicit_caller_tools:
                    denied = sorted(
                        t.strip() for t in explicit_caller_tools
                        if isinstance(t, str) and t.strip() in ro_policy.denied_tools
                    )
                    if denied:
                        raise RuntimeRequestError(
                            "forbidden",
                            f"read_only subagent cannot request denied tools: {', '.join(denied)}",
                        )
                if not tools_explicitly_declared and ro_policy.default_tools:
                    base_default = sorted(
                        t for t in ro_policy.default_tools if t not in ro_policy.denied_tools
                    )
                    next_tools = (
                        [t for t in base_default if t in upper_bound_tools]
                        if upper_bound_tools is not None
                        else base_default
                    )
                elif next_tools is not None:
                    next_tools = [t for t in next_tools if t not in ro_policy.denied_tools]
                elif ro_policy.denied_tools and loop_reg is not None:
                    next_tools = [t for t in loop_reg.names() if t not in ro_policy.denied_tools]
            next_prefix = prefix
            notice = (ro_policy.prompt_notice or "").strip() if ro_policy else ""
            if notice:
                if not next_prefix:
                    next_prefix = notice
                elif notice not in next_prefix:
                    next_prefix = f"{notice}\n\n{next_prefix}"
            return next_tools, next_prefix

        if role_name is not None:
            cat = self.definition_catalog
            allowed = cat.allowed_definitions if cat is not None else None
            if allowed is not None:
                if len(allowed) == 0:
                    raise RuntimeRequestError(
                        "forbidden",
                        f"pre-defined role '{role_name}' is not allowed (allowed_definitions is empty)",
                    )
                if role_name not in allowed:
                    valid = ", ".join(sorted(allowed))
                    raise RuntimeRequestError(
                        "forbidden",
                        f"role '{role_name}' is not in allowed_definitions (allowed: {valid})",
                    )
            if cat is None:
                raise RuntimeRequestError(
                    "definition_unavailable",
                    f"definition_not_found: role '{role_name}' not found (no definition_catalog is configured)",
                )

            resolved: ResolvedAgentDefinition | None = None
            try:
                cand = cat.resolve(
                    DefinitionLookupContext(
                        definition=role_name,
                        loop=tool_ctx.loop,
                        parent_descriptor=parent_desc,
                        parent_session_id=parent_sid,
                        child_agent_depth=parent_agent_depth + 1,
                        max_agent_depth=parent_max_depth,
                    )
                )
                if asyncio.iscoroutine(cand) or isinstance(cand, Awaitable):
                    cand = await cast(Awaitable[Any], cand)
                if isinstance(cand, ResolvedAgentDefinition):
                    resolved = cand
            except RuntimeRequestError as exc:
                if exc.code in ("not_found", "definition_unavailable"):
                    resolved = None
                else:
                    raise

            if resolved is None:
                avail = await self._list_filtered_roles(parent_desc, parent_sid)
                avail_names = [r.name for r in avail]
                hint = (
                    f" Available roles: {', '.join(avail_names)}"
                    if avail_names
                    else " No pre-defined roles available."
                )
                raise RuntimeRequestError(
                    "definition_unavailable",
                    f"definition_not_found: role '{role_name}' does not exist.{hint}",
                )
            if resolved.descriptor is not None and resolved.descriptor.kind != "agent":
                raise RuntimeRequestError(
                    "invalid_options",
                    f"definition descriptor must have kind 'agent' (got {resolved.descriptor.kind})",
                )

            # Monotonic read-only inheritance: parent || def || def.descriptor.config.read_only || req
            desc_ro = bool(
                resolved.descriptor is not None
                and isinstance(resolved.descriptor.config, Mapping)
                and resolved.descriptor.config.get("read_only")
            )
            effective_read_only = (
                bool(parent_cfg.get("read_only"))
                or bool(resolved.read_only)
                or desc_ro
                or bool(read_only)
            )

            merged = merge_resolved_definition(
                resolved,
                definition_name=role_name,
                name=requested_name,
                system_prompt=system_prompt if isinstance(system_prompt, str) else None,
                tools=list(tools) if tools is not None else None,
                skills=normalize_skills(skills) if skills is not None else None,
                max_rounds=max_rounds if isinstance(max_rounds, int) else None,
                model=model if isinstance(model, str) else None,
                auto_close=effective_auto_close,
            )

            def_tools = list(merged.tools) if merged.tools is not None else None
            def_skills = list(merged.skills) if merged.skills is not None else None
            tools_independent = bool(resolved.independent_tools and resolved.tools is not None)
            skills_independent = bool(resolved.independent_tools and resolved.skills is not None)

            if not tools_independent:
                if def_tools is not None and parent_allowed_tools is not None:
                    extra = sorted(t for t in def_tools if t not in parent_allowed_tools)
                    if extra:
                        raise RuntimeRequestError(
                            "forbidden",
                            f"definition tools exceed parent tool grant: {json.dumps(extra)}",
                        )
                elif def_tools is None and parent_allowed_tools is not None:
                    def_tools = sorted(parent_allowed_tools)

            if not skills_independent:
                if def_skills is not None and parent_allowed_skills is not None:
                    extra_sk = sorted(s for s in def_skills if s not in parent_allowed_skills)
                    if extra_sk:
                        raise RuntimeRequestError(
                            "forbidden",
                            f"definition skills exceed parent skill grant: {json.dumps(extra_sk)}",
                        )
                elif def_skills is None and parent_allowed_skills is not None:
                    def_skills = sorted(parent_allowed_skills)

            role_tools_explicit = (tools is not None) or (resolved.tools is not None)
            def_tools, eff_prefix = apply_read_only_enforcement(
                cur_tools=def_tools,
                tools_explicitly_declared=role_tools_explicit,
                explicit_caller_tools=tools,
                upper_bound_tools=None if tools_independent else parent_allowed_tools,
                prefix=merged.system_prompt_prefix,
            )

            effective_cancel_prop = "independent" if merged.lifecycle == "independent" else "linked"
            base_desc: RuntimeDescriptor = resolved.descriptor if resolved.descriptor is not None else parent_desc
            eff_effort = requested_effort or resolved.reasoning_effort

            alias_set: set[str] = {role_name}
            if resolved.name and resolved.name.strip():
                alias_set.add(resolved.name.strip())
            for a in resolved.aliases:
                if isinstance(a, str) and a.strip():
                    alias_set.add(a.strip())
            if resolved.descriptor is not None:
                res_cfg = dict(resolved.descriptor.config)
                if isinstance(res_cfg.get("specialist_definition"), str) and res_cfg["specialist_definition"].strip():
                    alias_set.add(res_cfg["specialist_definition"].strip())
                if isinstance(res_cfg.get("specialist_definition_aliases"), (list, tuple)):
                    for a in res_cfg["specialist_definition_aliases"]:
                        if isinstance(a, str) and a.strip():
                            alias_set.add(a.strip())

            next_config: dict[str, Any] = {
                **plain(base_desc.config),
                "specialist_definition": role_name,
                "specialist_definition_aliases": sorted(alias_set),
                "system_prompt": merged.system_prompt,
                "max_rounds": merged.max_rounds,
                "agent_depth": parent_agent_depth + 1,
                "max_agent_depth": parent_max_depth,
            }
            if requested_name:
                next_config["name"] = requested_name
            elif merged.name:
                next_config["name"] = merged.name
            if eff_prefix:
                next_config["system_prompt_prefix"] = eff_prefix
            if def_tools is not None:
                next_config["tools"] = def_tools
            else:
                next_config.pop("tools", None)
            if def_skills is not None:
                next_config["skills"] = def_skills
            if merged.model:
                next_config["model"] = merged.model
            if eff_effort:
                next_config["reasoning_effort"] = eff_effort
                next_config["reason"] = eff_effort != "none"
            elif merged.reason is not None:
                next_config["reason"] = merged.reason
            if effective_read_only:
                next_config["read_only"] = True
            if resolved.descriptor is None:
                next_config.pop("definition", None)
                next_config.pop("child_spec", None)
            if effective_auto_close:
                next_config["auto_close"] = True
            else:
                next_config.pop("auto_close", None)
            next_config.pop("event_subscriptions", None)

            child_desc = RuntimeDescriptor(
                schema_version=2,
                kind="agent",
                definition_ref=base_desc.definition_ref,
                model_profile_ref=base_desc.model_profile_ref,
                tool_profile_ref=base_desc.tool_profile_ref,
                hook_profile_ref=base_desc.hook_profile_ref,
                resource_profile_ref=base_desc.resource_profile_ref,
                config=next_config,
                host_context=plain(base_desc.host_context),
            )
        else:
            # Ad-hoc subagent
            if not self.allow_custom_adhoc:
                raise RuntimeRequestError(
                    "forbidden",
                    "custom ad-hoc subagents are disabled; specify a pre-defined role via 'role' / '--role'",
                )
            ceiling = self.ad_hoc_ceiling
            tool_ceiling = (
                set(ceiling.tools)
                if ceiling is not None and ceiling.tools is not None
                else parent_allowed_tools
            )
            skill_ceiling = (
                set(normalize_skills(ceiling.skills))
                if ceiling is not None and ceiling.skills is not None
                else parent_allowed_skills
            )

            eff_tools: list[str] | None = None
            if tools is not None:
                requested = [t.strip() for t in tools if isinstance(t, str) and t.strip()]
                if tool_ceiling is not None:
                    extra = sorted(t for t in requested if t not in tool_ceiling)
                    if extra:
                        raise RuntimeRequestError(
                            "forbidden",
                            f"requested tools exceed ceiling: {json.dumps(extra)}",
                        )
                eff_tools = requested
            elif tool_ceiling is not None:
                eff_tools = sorted(tool_ceiling)

            eff_skills: list[str] | None = None
            if skills is not None:
                requested_sk = normalize_skills(skills)
                if skill_ceiling is not None:
                    extra_sk = sorted(s for s in requested_sk if s not in skill_ceiling)
                    if extra_sk:
                        raise RuntimeRequestError(
                            "forbidden",
                            f"requested skills exceed ceiling: {json.dumps(extra_sk)}",
                        )
                eff_skills = requested_sk
            elif skill_ceiling is not None:
                eff_skills = sorted(skill_ceiling)

            eff_tools, eff_prefix = apply_read_only_enforcement(
                cur_tools=eff_tools,
                tools_explicitly_declared=(tools is not None),
                explicit_caller_tools=tools,
                upper_bound_tools=tool_ceiling,
                prefix=(ceiling.system_prompt_prefix or "").strip() or None if ceiling else None,
            )

            eff_sys_prompt = (
                system_prompt.strip()
                if isinstance(system_prompt, str) and system_prompt.strip()
                else ((ceiling.system_prompt or "").strip() or None if ceiling else None)
            )
            eff_max_rounds: int | None
            if isinstance(max_rounds, int) and not isinstance(max_rounds, bool) and max_rounds > 0:
                eff_max_rounds = (
                    min(max_rounds, ceiling.max_rounds)
                    if ceiling and ceiling.max_rounds
                    else max_rounds
                )
            else:
                eff_max_rounds = ceiling.max_rounds if ceiling else None
            eff_model = (
                model.strip()
                if isinstance(model, str) and model.strip()
                else ((ceiling.model or "").strip() or None if ceiling else None)
            )
            eff_effort = requested_effort or (ceiling.reasoning_effort if ceiling else None)

            next_config = {
                "agent_depth": parent_agent_depth + 1,
                "max_agent_depth": parent_max_depth,
            }
            if requested_name:
                next_config["name"] = requested_name
            if eff_sys_prompt:
                next_config["system_prompt"] = eff_sys_prompt
            if eff_prefix:
                next_config["system_prompt_prefix"] = eff_prefix
            if eff_tools is not None:
                next_config["tools"] = eff_tools
            if eff_skills is not None:
                next_config["skills"] = eff_skills
            if eff_max_rounds is not None:
                next_config["max_rounds"] = eff_max_rounds
            if eff_model:
                next_config["model"] = eff_model
            if eff_effort:
                next_config["reasoning_effort"] = eff_effort
                next_config["reason"] = eff_effort != "none"
            if effective_read_only:
                next_config["read_only"] = True
            if effective_auto_close:
                next_config["auto_close"] = True

            child_desc = RuntimeDescriptor(
                schema_version=2,
                kind="agent",
                definition_ref=parent_desc.definition_ref,
                model_profile_ref=parent_desc.model_profile_ref,
                tool_profile_ref=parent_desc.tool_profile_ref,
                hook_profile_ref=parent_desc.hook_profile_ref,
                resource_profile_ref=parent_desc.resource_profile_ref,
                config=next_config,
                host_context=plain(parent_desc.host_context),
            )

        # Fire SUBAGENT_BEFORE_SPAWN hook
        before_ctx = SubagentBeforeSpawnCtx(
            parent_session_id=parent_sid,
            role=role_name,
            name=requested_name,
            read_only=effective_read_only,
            mode=mode,
            descriptor=child_desc,
            task=task_text,
        )
        await self._fire_hook(HookPoint.SUBAGENT_BEFORE_SPAWN, before_ctx, tool_ctx)
        if before_ctx.directive == HookDirective.SKIP:
            raise RuntimeRequestError(
                "forbidden",
                before_ctx.reject_reason or "subagent spawn rejected by hook",
            )
        child_desc = before_ctx.descriptor
        if not isinstance(child_desc, RuntimeDescriptor):
            child_desc = RuntimeDescriptor(**plain(child_desc))
        if effective_read_only and child_desc.config.get("read_only") is not True:
            child_desc = replace(child_desc, config={**plain(child_desc.config), "read_only": True})

        # Compile subscriptions
        has_explicit_sub = self.expose_subscriptions and subscribe is not None
        explicit_subs: list[EventSubscriptionRecord] = (
            parse_subscribe_input(
                subscribe,
                caller_sid=parent_sid,
                caller_is_root=(parent_row["parent_session_id"] is None),
                caller_depth=parent_agent_depth,
                target_depth=parent_agent_depth + 1,
                action="create",
                sub_session_is_all=False,
                default_coalesce_seconds=self.default_coalesce_seconds,
            )
            if has_explicit_sub
            else []
        )
        default_subs: list[EventSubscriptionRecord] = (
            parse_subscribe_input(
                self.default_subscriptions,
                caller_sid=parent_sid,
                caller_is_root=(parent_row["parent_session_id"] is None),
                caller_depth=parent_agent_depth,
                target_depth=parent_agent_depth + 1,
                action="create",
                sub_session_is_all=False,
                default_coalesce_seconds=self.default_coalesce_seconds,
            )
            if not has_explicit_sub and self.default_subscriptions is not None
            else []
        )

        tool_call_id = tool_ctx.tool_call_id or f"tc_{secrets.token_hex(4)}"
        eff_send_index = int(worker_ctx.send_index) if worker_ctx is not None else int(parent_row["send_index"] or 1)
        call_ref = MessageRef(
            store_id=store.store_id,
            session_id=parent_sid,
            id=tool_ctx.assistant_seq or 1,
            seq=tool_ctx.assistant_seq or 1,
            role="assistant",
            tool_call_id=tool_call_id,
            send_index=eff_send_index,
            round_index=0,
        )
        parent_target = TargetRef(store.store_id, parent_sid)
        parent_actor = TrustedActor(
            str(parent_row["tenant_id"]),
            str(parent_row["principal_id"]),
            parent_sid,
            call_ref=call_ref,
            tool_call_id=tool_call_id,
        )
        parent_owner_epoch = (
            int(worker_ctx.batch.owner_epoch)
            if worker_ctx is not None
            else int(parent_row["owner_epoch"])
        )
        parent_cancel_seq = (
            int(tool_ctx.cancel_seq)
            if tool_ctx.cancel_seq is not None
            else int(parent_row["cancel_seq"])
        )
        expected_child_sid = _expected_child_session_id(store.store_id, parent_sid, call_ref, tool_call_id)
        effective_subs_out: list[dict[str, Any]] = []

        # Critical section: per-parent async lock wraps ONLY duplicate-name check + create_child (NEVER wait!)
        async with self._parent_spawn_lock(parent_sid):
            if requested_name:
                open_siblings = [
                    r for r in await self._list_direct_child_rows(parent_sid, lifecycle="open")
                    if _is_pure_agent_row(r)
                ]
                dup = next(
                    (
                        r for r in open_siblings
                        if str(r["session_id"]) != expected_child_sid
                        and _extract_name_from_row(r) == requested_name
                    ),
                    None,
                )
                if dup is not None:
                    raise RuntimeRequestError(
                        "request_conflict",
                        f"subagent name '{requested_name}' is already in use by open session "
                        f"'{dup['session_id']}'; choose a different name or send to '{requested_name}'",
                    )
            child_target, start_ref, receipt = await self.runtime.client.inputs.create_child(
                child_desc,
                parent=parent_target,
                actor=parent_actor,
                call_ref=call_ref,
                tool_call_id=tool_call_id,
                body=task_text,
                cancel_propagation=effective_cancel_prop,
                require_assistant_call=False,
                owner_epoch=parent_owner_epoch if worker_ctx is not None else None,
                extra_subscriptions=[r.to_dict() for r in explicit_subs] if explicit_subs else None,
                default_subscriptions=[r.to_dict() for r in default_subs] if default_subs else None,
                sync_wait=(
                    None
                    if bg
                    else {
                        "parent_owner_epoch": parent_owner_epoch,
                        "parent_cancel_seq": parent_cancel_seq,
                    }
                ),
                max_active_children=self.max_active_children,
                _effective_subscriptions_out=effective_subs_out,
            )

        child_sid = child_target.session_id
        child_row_fresh = await self._get_session_row(child_sid)
        child_cfg = _parse_descriptor_config(child_row_fresh["descriptor_json"]) if child_row_fresh else dict(child_desc.config)
        effective_name = (
            child_cfg["name"].strip()
            if isinstance(child_cfg.get("name"), str) and child_cfg["name"].strip()
            else requested_name
        )
        effective_role = (
            child_cfg["specialist_definition"].strip()
            if isinstance(child_cfg.get("specialist_definition"), str) and child_cfg["specialist_definition"].strip()
            else role_name
        )
        child_depth = int(child_row_fresh["depth"]) if child_row_fresh else parent_depth + 1
        newly_created = bool(receipt.newly_accepted)

        self._mark_touched(parent_sid, eff_send_index, child_sid)

        if newly_created:
            if effective_subs_out:
                aliases = [
                    a.strip()
                    for a in (child_cfg.get("specialist_definition_aliases") or ())
                    if isinstance(a, str) and a.strip()
                ]
                try:
                    await emit_subtree_event(
                        worker,
                        store_id=store.store_id,
                        tenant_id=str(parent_row["tenant_id"]),
                        principal_id=str(parent_row["principal_id"]),
                        source_sid=child_sid,
                        source_parent_sid=parent_sid,
                        source_depth=child_depth,
                        source_name=effective_name,
                        source_definition=effective_role,
                        source_definition_aliases=aliases,
                        subscriptions=effective_subs_out,
                        event_type="spawned",
                        task_preview=task_text,
                    )
                except Exception:
                    log.warning("subtree_event(spawned) failed for %s", child_sid, exc_info=True)
            await self.runtime.client._notify(child_target, start_ref.message_id, start_ref, ["work", "activation"])
            if self.runtime.wake_transport is not None:
                await self.runtime.wake_transport.publish_wake(child_sid, reason="subagent_run")
        elif child_row_fresh is not None and str(child_row_fresh["execution_state"]) == "queued":
            # Invariant 1 idempotent retry wake safety
            await self.runtime.client._notify(child_target, start_ref.message_id, start_ref, ["work", "activation"])
            if self.runtime.wake_transport is not None:
                await self.runtime.wake_transport.publish_wake(child_sid, reason="subagent_run_retry")

        await self._fire_hook(
            HookPoint.SUBAGENT_SPAWNED,
            SubagentSpawnedCtx(
                parent_session_id=parent_sid,
                child_session_id=child_sid,
                name=effective_name,
                role=effective_role,
                mode=mode,
                depth=child_depth,
                read_only=effective_read_only,
                newly_created=newly_created,
            ),
            tool_ctx,
        )

        if newly_created:
            await self._enforce_post_commit_lru_cleanup(parent_sid, parent_row, child_sid, eff_send_index)

        if bg:
            out: dict[str, Any] = {
                "status": "running",
                "mode": "bg",
                "session_id": child_sid,
                "start_message_id": start_ref.message_id,
                "newly_created": newly_created,
                "read_only": effective_read_only,
            }
            if effective_name:
                out["name"] = effective_name
            if effective_role:
                out["role"] = effective_role
            return out

        return await self._await_sync_child_input(
            parent_sid=parent_sid,
            parent_target=parent_target,
            actor=parent_actor,
            child_target=child_target,
            input_ref=start_ref,
            child_name=effective_name,
            child_role=effective_role,
            timeout_s=eff_timeout_s,
            started_at_ms=started_at_ms,
            tool_ctx=tool_ctx,
            worker=worker,
            worker_ctx=worker_ctx,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # 3. send()
    # ═══════════════════════════════════════════════════════════════════════

    async def send(
        self,
        *,
        to: str,
        message: str,
        steer: bool = False,
        background: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        started_at_ms = now_ms()
        tool_ctx, caller_sid, store, worker, worker_ctx = self._require_context()
        caller_row = await self._get_session_row(caller_sid)
        if caller_row is None:
            raise RuntimeRequestError("not_found", "caller session")
        if not _is_pure_agent_row(caller_row):
            raise RuntimeRequestError("forbidden", "execution_role_forbids_subagent_send")

        raw_to = str(to or "").strip()
        if not raw_to:
            raise RuntimeRequestError("invalid_options", "to is required")
        msg = str(message or "")
        if not msg.strip():
            raise RuntimeRequestError("invalid_options", "message is required")

        priority = "urgent" if steer else "normal"
        caller_parent_sid = (
            None if caller_row["parent_session_id"] is None else str(caller_row["parent_session_id"])
        )
        is_parent_ask = raw_to.lower() == "parent" or (
            caller_parent_sid is not None and raw_to == caller_parent_sid
        )
        inputs = self.runtime.client.inputs

        if is_parent_ask:
            if caller_parent_sid is None:
                raise RuntimeRequestError("forbidden", "root session has no parent session")
            fresh_child_row = await self._get_session_row(caller_sid)
            child_route = (
                json.loads(fresh_child_row["result_route_json"])
                if fresh_child_row and fresh_child_row.get("result_route_json")
                else None
            )
            parent_row = await self._get_session_row(caller_parent_sid)
            if (
                parent_row is None
                or str(parent_row["tenant_id"]) != str(caller_row["tenant_id"])
                or str(parent_row["principal_id"]) != str(caller_row["principal_id"])
            ):
                raise RuntimeRequestError("forbidden", "parent session inaccessible")

            raw_sw = child_route.get("sync_wait") if isinstance(child_route, dict) else None
            if isinstance(raw_sw, Mapping) and fresh_child_row is not None:
                sw_mid = raw_sw.get("message_id")
                sw_epoch = raw_sw.get("parent_owner_epoch")
                sw_cancel = raw_sw.get("parent_cancel_seq")
                sw_q_row = (
                    await inputs.db.fetchone(
                        f"SELECT status, wake, terminal_status, delivered_send_index FROM {inputs.q} "
                        "WHERE session_id=? AND item_id=?",
                        (caller_sid, sw_mid),
                    )
                    if isinstance(sw_mid, str) and sw_mid.strip()
                    else None
                )
                sw_input_active = _is_qrow_active(
                    sw_q_row,
                    exec_state=str(fresh_child_row["execution_state"]),
                    send_index=int(fresh_child_row["send_index"]),
                )
                db_now = await inputs._db_now(inputs.db) if sw_input_active else 0
                parent_sync_alive = (
                    sw_input_active
                    and str(parent_row["lifecycle"]) == "open"
                    and str(parent_row["execution_state"]) == "running"
                    and isinstance(sw_epoch, int)
                    and not isinstance(sw_epoch, bool)
                    and int(parent_row["owner_epoch"]) == sw_epoch
                    and isinstance(sw_cancel, int)
                    and not isinstance(sw_cancel, bool)
                    and int(parent_row["cancel_seq"]) == sw_cancel
                    and parent_row["owner_lease_until_ms"] is not None
                    and int(parent_row["owner_lease_until_ms"]) > db_now
                )
                if parent_sync_alive:
                    return {
                        "status": "parent_waiting_sync",
                        "to": "parent",
                        "notice": (
                            "Your parent is currently waiting synchronously for your final response. "
                            "Do NOT call send parent; write your question, blocker, or answer directly "
                            "in your final response text so it is returned immediately."
                        ),
                    }

            parent_lc = str(parent_row["lifecycle"])
            if parent_lc == "suspended":
                raise RuntimeRequestError("session_suspended", "parent session is suspended")
            if parent_lc != "open":
                raise RuntimeRequestError("session_closed", "parent session is not open")
            if not _is_pure_agent_row(parent_row):
                raise RuntimeRequestError("forbidden", "cannot message non-agent parent session")

            message_id = "ma_" + sha256_canonical([
                caller_sid,
                tool_ctx.assistant_seq or 0,
                tool_ctx.tool_call_id or "",
                caller_parent_sid,
            ])[:24]
            host_actor = TrustedActor(str(caller_row["tenant_id"]), str(caller_row["principal_id"]), None)
            parent_target = TargetRef(store.store_id, caller_parent_sid)
            envelope = f"[SYSTEM · AGENT_MESSAGE · from={caller_sid}]\n{msg}"
            now_sql = inputs._now_sql()
            caller_owner_epoch = int(worker_ctx.batch.owner_epoch) if worker_ctx is not None else None

            stamped: tuple[str, Any, Any] | None = None
            async with inputs.db.transaction() as tx:
                try:
                    crow = await inputs.db.dialect.lock_state(tx, inputs.s, caller_sid)
                except ValueError:
                    raise SessionLeaseLost(caller_sid) from None
                if str(crow["execution_state"]) != "running" or (
                    caller_owner_epoch is not None and int(crow["owner_epoch"]) != caller_owner_epoch
                ):
                    raise SessionLeaseLost(caller_sid)
                if str(crow["lifecycle"]) != "open":
                    raise RuntimeRequestError("session_closed")
                if crow["result_route_json"]:
                    try:
                        route = json.loads(str(crow["result_route_json"]))
                        if isinstance(route, dict):
                            prev_seq = route.get("last_outbound_msg_seq")
                            prev_id = route.get("last_outbound_msg_id")
                            eff_seq = max(tool_ctx.assistant_seq or 0, int(crow["next_seq"] or 1) - 1, 1)
                            prev_num = prev_seq if isinstance(prev_seq, int) and not isinstance(prev_seq, bool) else 0
                            route["last_outbound_msg_seq"] = max(prev_num, eff_seq)
                            route["last_outbound_msg_id"] = message_id
                            await tx.execute(
                                f"UPDATE {inputs.s} SET result_route_json=?,updated_at={now_sql} WHERE session_id=?",
                                (canonical(route), caller_sid),
                            )
                            stamped = (message_id, prev_seq, prev_id)
                    except Exception:
                        pass

            try:
                receipt = await self.runtime.client.send(
                    parent_target,
                    envelope,
                    message_id=message_id,
                    actor=host_actor,
                    kind="system_notice",
                    priority=priority,
                    wake=True,
                )
            except RuntimeRequestError:
                if stamped is not None:
                    comp_mid, prev_seq, prev_id = stamped
                    async with inputs.db.transaction() as tx:
                        try:
                            crow = await inputs.db.dialect.lock_state(tx, inputs.s, caller_sid)
                        except ValueError:
                            crow = None
                        if (
                            crow is not None
                            and str(crow["execution_state"]) == "running"
                            and (caller_owner_epoch is None or int(crow["owner_epoch"]) == caller_owner_epoch)
                            and crow["result_route_json"]
                        ):
                            try:
                                route = json.loads(str(crow["result_route_json"]))
                                if isinstance(route, dict) and route.get("last_outbound_msg_id") == comp_mid:
                                    if prev_seq is None:
                                        route.pop("last_outbound_msg_seq", None)
                                        route.pop("last_outbound_msg_id", None)
                                    else:
                                        route["last_outbound_msg_seq"] = prev_seq
                                        if prev_id is None:
                                            route.pop("last_outbound_msg_id", None)
                                        else:
                                            route["last_outbound_msg_id"] = prev_id
                                    await tx.execute(
                                        f"UPDATE {inputs.s} SET result_route_json=?,updated_at={now_sql} WHERE session_id=?",
                                        (canonical(route), caller_sid),
                                    )
                            except Exception:
                                pass
                raise

            if worker_ctx is not None:
                worker_ctx.messaged_targets.add(caller_parent_sid)
            await self._fire_hook(
                HookPoint.SUBAGENT_SIGNALED,
                SubagentSignaledCtx(
                    action="steer" if steer else "send",
                    from_session_id=caller_sid,
                    to_session_id=caller_parent_sid,
                    target_name="parent",
                    mode="bg",
                ),
                tool_ctx,
            )
            return {
                "status": "sent_to_parent",
                "to": "parent",
                "target_session_id": caller_parent_sid,
                "message_id": receipt.message_id,
                "delivery": "steer" if steer else "follow_up",
            }

        # Parent -> direct child
        target_row = await self._resolve_direct_child(caller_sid, raw_to, allow_closed=True)
        target_sid = str(target_row["session_id"])
        target_name = _extract_name_from_row(target_row)
        target_role = _extract_role_from_row(target_row)
        target_ref = TargetRef(store.store_id, target_sid)
        parent_target = TargetRef(store.store_id, caller_sid)
        actor = TrustedActor(str(caller_row["tenant_id"]), str(caller_row["principal_id"]), caller_sid)

        bg = bool(background)
        mode: Literal["sync", "bg"] = "bg" if bg else "sync"
        eff_timeout_s = _clamp_timeout_s(timeout_s, self.default_sync_timeout_s)

        message_id = "ma_" + sha256_canonical([
            caller_sid,
            tool_ctx.assistant_seq or 0,
            tool_ctx.tool_call_id or "",
            target_sid,
        ])[:24]
        envelope = f"[SYSTEM · AGENT_MESSAGE · from={caller_sid}]\n{msg}"

        existing_routes_to_caller = False
        if target_row.get("result_route_json"):
            try:
                parsed_route = json.loads(str(target_row["result_route_json"]))
                existing_routes_to_caller = (
                    isinstance(parsed_route, dict)
                    and isinstance(parsed_route.get("target"), dict)
                    and parsed_route["target"].get("session_id") == caller_sid
                )
            except Exception:
                existing_routes_to_caller = False

        reply_route = (
            None
            if existing_routes_to_caller
            else {"target": parent_target, "result_kind": "agent_result"}
        )

        parent_owner_epoch = (
            int(worker_ctx.batch.owner_epoch)
            if worker_ctx is not None
            else int(caller_row["owner_epoch"])
        )
        parent_cancel_seq = (
            int(tool_ctx.cancel_seq)
            if tool_ctx.cancel_seq is not None
            else int(caller_row["cancel_seq"])
        )
        sync_wait_patch = (
            None
            if bg
            else {
                "message_id": message_id,
                "parent_owner_epoch": parent_owner_epoch,
                "parent_cancel_seq": parent_cancel_seq,
            }
        )

        receipt = await self.runtime.client.send(
            target_ref,
            envelope,
            message_id=message_id,
            actor=actor,
            priority=priority,
            wake=True,
            reply_route=reply_route,
            sync_wait_patch=sync_wait_patch,
        )

        eff_send_index = int(worker_ctx.send_index) if worker_ctx is not None else int(caller_row["send_index"] or 1)
        self._mark_touched(caller_sid, eff_send_index, target_sid)
        if worker_ctx is not None:
            worker_ctx.messaged_targets.add(target_sid)

        # Non-root parent sending async -> mark has_async_waits on caller route
        if bg and caller_parent_sid is not None:
            now_sql = inputs._now_sql()
            caller_owner_epoch = int(worker_ctx.batch.owner_epoch) if worker_ctx is not None else None
            async with inputs.db.transaction() as tx:
                try:
                    crow = await inputs.db.dialect.lock_state(tx, inputs.s, caller_sid)
                except ValueError:
                    raise SessionLeaseLost(caller_sid) from None
                if str(crow["execution_state"]) != "running" or (
                    caller_owner_epoch is not None and int(crow["owner_epoch"]) != caller_owner_epoch
                ):
                    raise SessionLeaseLost(caller_sid)
                if crow["result_route_json"]:
                    try:
                        route = json.loads(str(crow["result_route_json"]))
                        if isinstance(route, dict) and not route.get("has_async_waits"):
                            route["has_async_waits"] = True
                            await tx.execute(
                                f"UPDATE {inputs.s} SET result_route_json=?,updated_at={now_sql} WHERE session_id=?",
                                (canonical(route), caller_sid),
                            )
                    except Exception:
                        pass

        await self._fire_hook(
            HookPoint.SUBAGENT_SIGNALED,
            SubagentSignaledCtx(
                action="steer" if steer else "send",
                from_session_id=caller_sid,
                to_session_id=target_sid,
                target_name=target_name,
                mode=mode,
            ),
            tool_ctx,
        )

        if bg:
            out: dict[str, Any] = {
                "status": "running",
                "mode": "bg",
                "session_id": target_sid,
                "message_id": receipt.message_id,
                "delivery": "steer" if steer else "follow_up",
                "state": receipt.state,
            }
            if target_name:
                out["name"] = target_name
            if target_role:
                out["role"] = target_role
            return out

        wait_ref = receipt.input_ref or InputRef(store.store_id, target_sid, message_id)
        return await self._await_sync_child_input(
            parent_sid=caller_sid,
            parent_target=parent_target,
            actor=actor,
            child_target=target_ref,
            input_ref=wait_ref,
            child_name=target_name,
            child_role=target_role,
            timeout_s=eff_timeout_s,
            started_at_ms=started_at_ms,
            tool_ctx=tool_ctx,
            worker=worker,
            worker_ctx=worker_ctx,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # 4. ps()
    # ═══════════════════════════════════════════════════════════════════════

    async def ps(self, *, tree: bool = False, include_all: bool = False) -> dict[str, Any]:
        _tool_ctx, caller_sid, store, _worker, _worker_ctx = self._require_context()
        caller_row = await self._get_session_row(caller_sid)
        if caller_row is None:
            raise RuntimeRequestError("not_found", "caller session")

        rows = (
            await self._collect_subtree_rows(caller_row, pure_agent_only=True)
            if tree
            else [
                r
                for r in await self._list_direct_child_rows(
                    caller_sid,
                    lifecycle="all" if include_all else "not_closed",
                    order="desc" if include_all else "asc",
                )
                if _is_pure_agent_row(r)
            ]
        )
        filtered = rows if include_all else [r for r in rows if str(r["lifecycle"]) != "closed"]
        now_t = now_ms()
        inputs = self.runtime.client.inputs

        items: list[dict[str, Any]] = []
        for r in filtered:
            sid = str(r["session_id"])
            created_ms = int(r["created_at"] or 0)
            age_s = max(0, round((now_t - created_ms) / 1000)) if created_ms > 0 else 0
            last_msg = await inputs.db.fetchone(
                f"SELECT role, content FROM {store.t.messages} WHERE session_id=? ORDER BY seq DESC LIMIT 1",
                (sid,),
            )
            last_preview = _truncate_line(last_msg["content"], 120) if last_msg is not None else ""
            lc = str(r["lifecycle"])
            exec_state = str(r["execution_state"])
            entry: dict[str, Any] = {
                "session_id": sid,
                "state": exec_state if lc == "open" else lc,
                "lifecycle": lc,
                "rounds": int(r["send_index"] or 0),
                "age_s": age_s,
                "depth": int(r["depth"] or 0),
                "pending": int(r["pending_count"] or 0),
                "last_preview": last_preview,
            }
            nm = _extract_name_from_row(r)
            if nm:
                entry["name"] = nm
            rl = _extract_role_from_row(r)
            if rl:
                entry["role"] = rl
            if tree and r.get("parent_session_id"):
                entry["parent_session_id"] = str(r["parent_session_id"])
            items.append(entry)

        return {
            "count": len(items),
            "tree": bool(tree),
            "all": bool(include_all),
            "agents": items,
        }

    # ═══════════════════════════════════════════════════════════════════════
    # 5. logs()
    # ═══════════════════════════════════════════════════════════════════════

    async def logs(self, *, target: str, tail: int = 10) -> dict[str, Any]:
        _tool_ctx, caller_sid, store, _worker, worker_ctx = self._require_context()
        target_row = await self._resolve_subtree_target(caller_sid, target)
        target_sid = str(target_row["session_id"])
        eff_send_index = int(worker_ctx.send_index) if worker_ctx is not None else 0
        self._mark_touched(caller_sid, eff_send_index, target_sid)

        eff_tail = min(50, max(1, int(tail))) if isinstance(tail, int) and not isinstance(tail, bool) and tail > 0 else 10
        todo = await store.get_runtime_state(target_sid, "todo")
        timers = await store.list_timers(target_sid, statuses=("armed", "firing"))
        direct_children = [
            r for r in await self._list_direct_child_rows(target_sid, limit=50, lifecycle="not_closed")
            if _is_pure_agent_row(r)
        ]

        inputs = self.runtime.client.inputs
        msg_rows = list(
            await inputs.db.fetchall(
                f"SELECT seq, role, name, content, send_index FROM {store.t.messages} "
                "WHERE session_id=? ORDER BY seq DESC LIMIT ?",
                (target_sid, eff_tail),
            )
        )
        msg_rows.reverse()

        out: dict[str, Any] = {
            "session_id": target_sid,
            "lifecycle": str(target_row["lifecycle"]),
            "execution_state": str(target_row["execution_state"]),
            "send_index": int(target_row["send_index"] or 0),
            "depth": int(target_row["depth"] or 0),
            "pending_count": int(target_row["pending_count"] or 0),
            "todo": todo,
            "active_timers": [
                {
                    "timer_id": t.timer_id,
                    "due_at": t.due_at,
                    "status": t.status,
                    "note": t.note,
                }
                for t in timers
            ],
            "children": [
                {
                    "session_id": str(c["session_id"]),
                    **({"name": nm} if (nm := _extract_name_from_row(c)) else {}),
                    **({"role": rl} if (rl := _extract_role_from_row(c)) else {}),
                    "lifecycle": str(c["lifecycle"]),
                    "execution_state": str(c["execution_state"]),
                    "send_index": int(c["send_index"] or 0),
                }
                for c in direct_children
            ],
            "messages": [
                {
                    "seq": int(m["seq"]),
                    "role": str(m["role"]),
                    **({"name": str(m["name"])} if m["name"] is not None else {}),
                    "send_index": int(m["send_index"] or 0),
                    "content": _truncate_line(m["content"], 500),
                }
                for m in msg_rows
            ],
        }
        nm = _extract_name_from_row(target_row)
        if nm:
            out["name"] = nm
        rl = _extract_role_from_row(target_row)
        if rl:
            out["role"] = rl
        return out

    # ═══════════════════════════════════════════════════════════════════════
    # 6. wait()
    # ═══════════════════════════════════════════════════════════════════════

    async def wait(
        self,
        *,
        targets: str | Sequence[str],
        mode: Literal["all", "any"] = "all",
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        from power_loop.agent.runtime_types import WaitTimeout

        started_at_ms = now_ms()
        tool_ctx, parent_sid, store, worker, worker_ctx = self._require_context()
        parent_row = await self._get_session_row(parent_sid)
        if parent_row is None:
            raise RuntimeRequestError("not_found", "parent session")

        eff_mode: Literal["all", "any"] = "any" if mode == "any" else "all"
        eff_timeout_s = _clamp_timeout_s(timeout_s, self.default_sync_timeout_s)
        parent_target = TargetRef(store.store_id, parent_sid)
        actor = TrustedActor(str(parent_row["tenant_id"]), str(parent_row["principal_id"]), parent_sid)
        parent_owner_epoch = (
            int(worker_ctx.batch.owner_epoch)
            if worker_ctx is not None
            else int(parent_row["owner_epoch"])
        )
        parent_cancel_seq = (
            int(tool_ctx.cancel_seq)
            if tool_ctx.cancel_seq is not None
            else int(parent_row["cancel_seq"])
        )
        eff_send_index = int(worker_ctx.send_index) if worker_ctx is not None else int(parent_row["send_index"] or 1)
        inputs = self.runtime.client.inputs

        if isinstance(targets, str):
            raw_list = [s.strip() for s in targets.split(",") if s.strip()]
        else:
            raw_list = [
                part.strip()
                for item in targets
                for part in str(item).split(",")
                if part.strip()
            ]
        if not raw_list:
            raise RuntimeRequestError("invalid_options", "wait requires at least one target or 'all'")

        if len(raw_list) == 1 and raw_list[0].lower() == "all":
            # Exact active predicate matching max_active_children (incl. waiting_continuation, excl. wake=0 passive).
            active_rows = await inputs.db.fetchall(
                f"SELECT c.* FROM {inputs.s} c "
                "WHERE c.parent_session_id=? AND c.lifecycle='open' AND ("
                "c.execution_state IN ('queued','running') OR c.wake_pending_count > 0 OR EXISTS ("
                f"SELECT 1 FROM {inputs.q} q WHERE q.session_id=c.session_id "
                "AND q.status='waiting_continuation' AND q.terminal_status IS NULL"
                ")) ORDER BY c.created_at ASC, c.session_id ASC LIMIT 200",
                (parent_sid,),
            )
            target_rows = [dict(r) for r in active_rows if _is_pure_agent_row(r)]
            if not target_rows:
                return {
                    "mode": eff_mode,
                    "status": "no_active_children",
                    "completed": [],
                    "still_running": [],
                }
        else:
            dedup: dict[str, dict[str, Any]] = {}
            for t in raw_list:
                row = await self._resolve_direct_child(parent_sid, t, allow_closed=True)
                dedup[str(row["session_id"])] = row
            target_rows = list(dedup.values())

        @dataclass
        class _Attached:
            sid: str
            target: TargetRef
            input_ref: InputRef
            name: str | None
            role: str | None

        attached: list[_Attached] = []
        already_completed: list[dict[str, Any]] = []
        cancel_token = self._resolve_cancel_token(worker_ctx)

        async def rollback_attached(exclude_sids: AbstractSet[str] = frozenset()) -> None:
            for item in attached:
                if item.sid in exclude_sids:
                    continue
                try:
                    await inputs.promote_sync_wait_to_async(
                        item.target,
                        actor=actor,
                        expected_message_id=item.input_ref.message_id,
                        parent_target=parent_target,
                    )
                except Exception:
                    pass

        try:
            for row in target_rows:
                sid = str(row["session_id"])
                nm = _extract_name_from_row(row)
                rl = _extract_role_from_row(row)
                child_target = TargetRef(store.store_id, sid)
                self._mark_touched(parent_sid, eff_send_index, sid)

                att = await inputs.attach_sync_wait(
                    child_target,
                    actor=actor,
                    parent_target=parent_target,
                    parent_owner_epoch=parent_owner_epoch,
                    parent_cancel_seq=parent_cancel_seq,
                )
                if att.already_settled:
                    entry = (
                        _format_settled_payload(att.latest_result, name=nm, role=rl)
                        if att.latest_result is not None
                        else {
                            "status": "closed" if att.lifecycle == "closed" else att.state,
                            "session_id": sid,
                            **({"name": nm} if nm else {}),
                            **({"role": rl} if rl else {}),
                            "send_index": att.send_index,
                        }
                    )
                    entry["already_settled"] = True
                    if att.parent_has_unconsumed_result:
                        entry["note"] = "An async agent_result for this round is already queued in parent inbox."
                    already_completed.append(entry)
                    if eff_mode == "any":
                        break
                elif att.input_ref is not None:
                    attached.append(_Attached(sid, child_target, att.input_ref, nm, rl))
        except (CancellationRequested, asyncio.CancelledError, SessionLeaseLost):
            raise
        except Exception:
            if not (cancel_token is not None and cancel_token.is_cancelled()):
                await rollback_attached()
            raise

        # If mode="any" already found a settled target, demote any previously attached entries!
        if eff_mode == "any" and already_completed:
            duration_ms = max(0, now_ms() - started_at_ms)
            also_completed: list[dict[str, Any]] = []
            still_running: list[dict[str, Any]] = []
            for item in attached:
                promo = await inputs.promote_sync_wait_to_async(
                    item.target,
                    actor=actor,
                    expected_message_id=item.input_ref.message_id,
                    parent_target=parent_target,
                )
                if not promo.promoted and promo.settled_result is not None:
                    also_completed.append(
                        _format_settled_payload(promo.settled_result, name=item.name, role=item.role)
                    )
                    await self._fire_hook(
                        HookPoint.SUBAGENT_SETTLED,
                        SubagentSettledCtx(
                            parent_session_id=parent_sid,
                            child_session_id=item.sid,
                            name=item.name,
                            role=item.role,
                            status=str(promo.settled_result.status),
                            degraded_to_bg=False,
                            duration_ms=duration_ms,
                            rounds=int(promo.settled_result.rounds),
                            error_code=promo.settled_result.error_code,
                        ),
                        tool_ctx,
                    )
                else:
                    still_running.append({
                        "session_id": item.sid,
                        **({"name": item.name} if item.name else {}),
                        **({"role": item.role} if item.role else {}),
                        "state": promo.state,
                        "send_index": promo.send_index,
                    })
                    await self._fire_hook(
                        HookPoint.SUBAGENT_SETTLED,
                        SubagentSettledCtx(
                            parent_session_id=parent_sid,
                            child_session_id=item.sid,
                            name=item.name,
                            role=item.role,
                            status="running_in_background",
                            degraded_to_bg=True,
                            duration_ms=duration_ms,
                            rounds=int(promo.send_index),
                            error_code=None,
                        ),
                        tool_ctx,
                    )
            res_dict: dict[str, Any] = {
                "mode": eff_mode,
                "completed": already_completed,
                "still_running": still_running,
            }
            if also_completed:
                res_dict["also_completed"] = also_completed
            return res_dict

        if not attached:
            return {
                "mode": eff_mode,
                "completed": already_completed,
                "still_running": [],
            }

        deadline_ms = now_ms() + int(eff_timeout_s * 1000)
        child_sids_tuple = tuple(item.sid for item in attached)

        if eff_mode == "all":
            settled_map: dict[str, Result] = {}

            async def _wait_one(item: _Attached) -> None:
                try:
                    r = await self._wait_single_input(
                        item.input_ref, actor=actor, deadline_ms=deadline_ms, cancel_token=cancel_token,
                    )
                    settled_map[item.sid] = r
                except WaitTimeout:
                    pass

            try:
                async with worker.suspend_execution_slot(
                    worker_ctx, cancel_token=cancel_token, child_sids=child_sids_tuple,
                ):
                    wait_tasks = [asyncio.create_task(_wait_one(item)) for item in attached]
                    try:
                        await asyncio.gather(*wait_tasks)
                    finally:
                        for wt in wait_tasks:
                            if not wt.done():
                                wt.cancel()
                        await asyncio.gather(*wait_tasks, return_exceptions=True)
            except (CancellationRequested, asyncio.CancelledError, SessionLeaseLost):
                raise
            except Exception:
                if not (cancel_token is not None and cancel_token.is_cancelled()):
                    await rollback_attached(set(settled_map.keys()))
                raise

            completed = list(already_completed)
            still_running = []
            duration_ms = max(0, now_ms() - started_at_ms)
            for item in attached:
                direct_res = settled_map.get(item.sid)
                if direct_res is not None:
                    completed.append(
                        _format_settled_payload(direct_res, name=item.name, role=item.role, duration_ms=duration_ms)
                    )
                    await self._fire_hook(
                        HookPoint.SUBAGENT_SETTLED,
                        SubagentSettledCtx(
                            parent_session_id=parent_sid,
                            child_session_id=item.sid,
                            name=item.name,
                            role=item.role,
                            status=direct_res.status,
                            degraded_to_bg=False,
                            duration_ms=duration_ms,
                            rounds=direct_res.rounds,
                            error_code=direct_res.error_code,
                        ),
                        tool_ctx,
                    )
                    continue
                promo = await inputs.promote_sync_wait_to_async(
                    item.target,
                    actor=actor,
                    expected_message_id=item.input_ref.message_id,
                    parent_target=parent_target,
                )
                if not promo.promoted and promo.settled_result is not None:
                    completed.append(
                        _format_settled_payload(
                            promo.settled_result, name=item.name, role=item.role, duration_ms=duration_ms,
                        )
                    )
                    await self._fire_hook(
                        HookPoint.SUBAGENT_SETTLED,
                        SubagentSettledCtx(
                            parent_session_id=parent_sid,
                            child_session_id=item.sid,
                            name=item.name,
                            role=item.role,
                            status=promo.settled_result.status,
                            degraded_to_bg=False,
                            duration_ms=duration_ms,
                            rounds=promo.settled_result.rounds,
                            error_code=promo.settled_result.error_code,
                        ),
                        tool_ctx,
                    )
                else:
                    still_running.append({
                        "session_id": item.sid,
                        **({"name": item.name} if item.name else {}),
                        **({"role": item.role} if item.role else {}),
                        "state": promo.state,
                        "send_index": promo.send_index,
                    })
                    await self._fire_hook(
                        HookPoint.SUBAGENT_SETTLED,
                        SubagentSettledCtx(
                            parent_session_id=parent_sid,
                            child_session_id=item.sid,
                            name=item.name,
                            role=item.role,
                            status="running_in_background",
                            degraded_to_bg=True,
                            duration_ms=duration_ms,
                            rounds=promo.send_index,
                            error_code=None,
                        ),
                        tool_ctx,
                    )
            return {
                "mode": eff_mode,
                "completed": completed,
                "still_running": still_running,
                "duration_ms": duration_ms,
            }

        # mode == "any": race all attached targets, then promote ALL non-winners (collecting Branch A in also_completed!)
        winner: tuple[_Attached, Result] | None = None
        try:
            async with worker.suspend_execution_slot(
                worker_ctx, cancel_token=cancel_token, child_sids=child_sids_tuple,
            ):
                task_to_item: dict[asyncio.Task[Result], _Attached] = {}
                for item in attached:
                    wait_task: asyncio.Task[Result] = asyncio.create_task(
                        self.runtime.client.wait(item.input_ref, actor=actor, deadline_ms=deadline_ms)
                    )
                    task_to_item[wait_task] = item
                cancellable = cancel_token is not None and not getattr(cancel_token, "is_never", False)
                stop_task: asyncio.Task[Any] | None = (
                    asyncio.create_task(cancel_token.wait()) if cancellable else None
                )
                wait_set: set[asyncio.Task[Any]] = set(task_to_item.keys())
                if stop_task is not None:
                    wait_set.add(stop_task)
                try:
                    done, pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                    if stop_task is not None and (stop_task in done or cancel_token.is_cancelled()):
                        raise CancellationRequested(getattr(cancel_token, "reason", None) or "cancelled")
                    for done_task in done:
                        if done_task is stop_task:
                            continue
                        try:
                            res_val = done_task.result()
                            if winner is None:
                                winner = (task_to_item[done_task], res_val)
                        except WaitTimeout:
                            pass
                finally:
                    for pending_task in task_to_item:
                        if not pending_task.done():
                            pending_task.cancel()
                    if stop_task is not None and not stop_task.done():
                        stop_task.cancel()
                    await asyncio.gather(
                        *task_to_item.keys(),
                        *([stop_task] if stop_task is not None else []),
                        return_exceptions=True,
                    )
        except (CancellationRequested, asyncio.CancelledError, SessionLeaseLost):
            raise
        except Exception:
            if not (cancel_token is not None and cancel_token.is_cancelled()):
                await rollback_attached({winner[0].sid} if winner is not None else frozenset())
            raise

        duration_ms = max(0, now_ms() - started_at_ms)
        completed = []
        also_completed = []
        still_running = []

        if winner is not None:
            win_item, win_res = winner
            completed.append(
                _format_settled_payload(win_res, name=win_item.name, role=win_item.role, duration_ms=duration_ms)
            )
            await self._fire_hook(
                HookPoint.SUBAGENT_SETTLED,
                SubagentSettledCtx(
                    parent_session_id=parent_sid,
                    child_session_id=win_item.sid,
                    name=win_item.name,
                    role=win_item.role,
                    status=win_res.status,
                    degraded_to_bg=False,
                    duration_ms=duration_ms,
                    rounds=win_res.rounds,
                    error_code=win_res.error_code,
                ),
                tool_ctx,
            )

        for item in attached:
            if winner is not None and item.sid == winner[0].sid:
                continue
            promo = await inputs.promote_sync_wait_to_async(
                item.target,
                actor=actor,
                expected_message_id=item.input_ref.message_id,
                parent_target=parent_target,
            )
            if not promo.promoted and promo.settled_result is not None:
                also_completed.append(
                    _format_settled_payload(
                        promo.settled_result, name=item.name, role=item.role, duration_ms=duration_ms,
                    )
                )
                await self._fire_hook(
                    HookPoint.SUBAGENT_SETTLED,
                    SubagentSettledCtx(
                        parent_session_id=parent_sid,
                        child_session_id=item.sid,
                        name=item.name,
                        role=item.role,
                        status=promo.settled_result.status,
                        degraded_to_bg=False,
                        duration_ms=duration_ms,
                        rounds=promo.settled_result.rounds,
                        error_code=promo.settled_result.error_code,
                    ),
                    tool_ctx,
                )
            else:
                still_running.append({
                    "session_id": item.sid,
                    **({"name": item.name} if item.name else {}),
                    **({"role": item.role} if item.role else {}),
                    "state": promo.state,
                    "send_index": promo.send_index,
                })
                await self._fire_hook(
                    HookPoint.SUBAGENT_SETTLED,
                    SubagentSettledCtx(
                        parent_session_id=parent_sid,
                        child_session_id=item.sid,
                        name=item.name,
                        role=item.role,
                        status="running_in_background",
                        degraded_to_bg=True,
                        duration_ms=duration_ms,
                        rounds=promo.send_index,
                        error_code=None,
                    ),
                    tool_ctx,
                )

        return {
            "mode": eff_mode,
            "completed": completed,
            "also_completed": also_completed,
            "still_running": still_running,
            "duration_ms": duration_ms,
        }

    # ═══════════════════════════════════════════════════════════════════════
    # 7. kill()
    # ═══════════════════════════════════════════════════════════════════════

    async def kill(self, *, target: str) -> dict[str, Any]:
        tool_ctx, parent_sid, store, _worker, _worker_ctx = self._require_context()
        parent_row = await self._get_session_row(parent_sid)
        if parent_row is None:
            raise RuntimeRequestError("not_found", "parent session")

        raw_target = str(target or "").strip()
        if not raw_target:
            raise RuntimeRequestError("invalid_options", "kill requires target or 'all'")

        actor = TrustedActor(str(parent_row["tenant_id"]), str(parent_row["principal_id"]), parent_sid)
        if raw_target.lower() == "all":
            targets = [
                r for r in await self._list_direct_child_rows(parent_sid, lifecycle="not_closed")
                if _is_pure_agent_row(r)
            ]
        else:
            targets = [await self._resolve_direct_child(parent_sid, raw_target, allow_closed=True)]

        killed: list[dict[str, Any]] = []
        for root_target_row in targets:
            target_sid = str(root_target_row["session_id"])
            target_name = _extract_name_from_row(root_target_row)
            target_ref = TargetRef(store.store_id, target_sid)

            # Collect full subtree (incl. non-agent linked background/workflow descendants) BEFORE cancel.
            descendants = await self._collect_subtree_rows(root_target_row, pure_agent_only=False)
            bottom_up = sorted([*descendants, root_target_row], key=lambda r: int(r["depth"]), reverse=True)

            await self.runtime.client.cancel(
                target_ref,
                actor=actor,
                scope="subtree",
                only_linked=False,
                reason="killed by parent",
            )

            closed_ids: list[str] = []
            pending_close_ids: list[str] = []
            for node_row in bottom_up:
                node_sid = str(node_row["session_id"])
                node_ref = TargetRef(store.store_id, node_sid)
                closed = False
                for _attempt in range(15):
                    fresh = await self._get_session_row(node_sid)
                    if fresh is None or str(fresh["lifecycle"]) == "closed":
                        closed = True
                        break
                    try:
                        await self.runtime.client.set_lifecycle(
                            node_ref, "closed", actor=actor, inflight="abort", reason="killed by parent",
                        )
                        closed = True
                        break
                    except SessionBusy:
                        await asyncio.sleep(0.025)
                        continue
                    except RuntimeRequestError:
                        break
                if closed:
                    closed_ids.append(node_sid)
                else:
                    pending_close_ids.append(node_sid)

            await self._fire_hook(
                HookPoint.SUBAGENT_SIGNALED,
                SubagentSignaledCtx(
                    action="kill",
                    from_session_id=parent_sid,
                    to_session_id=target_sid,
                    target_name=target_name,
                    mode=None,
                ),
                tool_ctx,
            )
            entry: dict[str, Any] = {
                "session_id": target_sid,
                "status": "closed" if not pending_close_ids else "cancel_requested",
                "closed_session_ids": closed_ids,
            }
            if target_name:
                entry["name"] = target_name
            if pending_close_ids:
                entry["pending_close_session_ids"] = pending_close_ids
            killed.append(entry)

        return {"killed_count": len(killed), "killed": killed}


def create_subagent_manager(
    *,
    runtime: Any,
    definition_catalog: DefinitionCatalog | None = None,
    ad_hoc_ceiling: AdHocCeiling | None = None,
    read_only_policy: ReadOnlyPolicy | None = None,
    runtime_env: RuntimeEnv | None = None,
    max_task_file_bytes: int = DEFAULT_MAX_TASK_FILE_BYTES,
    max_active_children: int | None = DEFAULT_MAX_ACTIVE_CHILDREN,
    max_open_children: int | None = DEFAULT_MAX_OPEN_CHILDREN,
    default_sync_timeout_s: float = DEFAULT_SYNC_TIMEOUT_S,
    default_subscriptions: Any = None,
    default_coalesce_seconds: int = DEFAULT_COALESCE_SECONDS,
    allow_custom_adhoc: bool = True,
    expose_subscriptions: bool = False,
    hooks: AgentHooks | None = None,
) -> SubagentManager:
    return SubagentManager(
        runtime=runtime,
        definition_catalog=definition_catalog,
        ad_hoc_ceiling=ad_hoc_ceiling,
        read_only_policy=read_only_policy,
        runtime_env=runtime_env,
        max_task_file_bytes=max_task_file_bytes,
        max_active_children=max_active_children,
        max_open_children=max_open_children,
        default_sync_timeout_s=default_sync_timeout_s,
        default_subscriptions=default_subscriptions,
        default_coalesce_seconds=default_coalesce_seconds,
        allow_custom_adhoc=allow_custom_adhoc,
        expose_subscriptions=expose_subscriptions,
        hooks=hooks,
    )


__all__ = [
    "AdHocCeiling",
    "DEFAULT_MAX_ACTIVE_CHILDREN",
    "DEFAULT_MAX_OPEN_CHILDREN",
    "DEFAULT_MAX_TASK_FILE_BYTES",
    "DEFAULT_SYNC_TIMEOUT_S",
    "MAX_SYNC_TIMEOUT_S",
    "MIN_SYNC_TIMEOUT_S",
    "RESERVED_SUBAGENT_NAMES",
    "ReadOnlyPolicy",
    "SUBAGENT_NAME_RE",
    "SubagentManager",
    "create_subagent_manager",
]
