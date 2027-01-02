"""Protocol-agnostic unified ``WorkflowManager`` core service (Design 299 / Spec 09).

Provides 1:1 behavioral parity with ``power-loop-ts/src/workflow/workflow_manager.ts``:
- 7 verbs: ``templates`` / ``syntax`` / ``check``, ``run``, ``send`` (running leaf follow-up/steer
  vs terminal post-completion ``resume_run``), ``ps``, ``logs`` (with safe ``0600`` ``O_EXCL``
  ``--export-file``), ``wait`` (``all`` / ``any`` with ``also_completed``), ``kill``.
- Zero-DDL ``sync_wait`` on ``workflow_driver`` + ``worker.suspend_execution_slot`` (and leaf
  priority propagation in ``DurableExecutor``) so sync workflows never starve on low capacity.
- Strict Fail-Closed ``WorkflowCeiling`` (tools & skills), 3-state ``allowed_templates``,
  strict ``@workspace/``-only + symlink-rejected file resolution, per-parent submit mutex.
- Four lifecycle hooks (``WORKFLOW_BEFORE_RUN``, ``WORKFLOW_STARTED``, ``WORKFLOW_SETTLED``,
  ``WORKFLOW_SIGNALED``) + ``build_workflow_graph_summary`` isomorphic to Go ``BuildWorkflowGraph``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import secrets
from collections.abc import Awaitable, Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from power_loop.agent.runtime_store import now_ms
from power_loop.agent.runtime_types import (
    InputRef,
    RequestOptions,
    Result,
    RuntimeDescriptor,
    RuntimeRequestError,
    TargetRef,
    TrustedActor,
    WaitTimeout,
    canonical,
    plain,
    sha256_canonical,
)
from power_loop.contracts.errors import CancellationRequested, SessionLeaseLost
from power_loop.contracts.hook_contexts import (
    BaseHookCtx,
    WorkflowBeforeRunCtx,
    WorkflowSettledCtx,
    WorkflowSignaledCtx,
    WorkflowStartedCtx,
)
from power_loop.contracts.hooks import HookDirective, HookPoint
from power_loop.core.agent_context import get_current_cancel_token, get_effective_tools
from power_loop.core.hooks import AgentHooks
from power_loop.runtime.env import RuntimeEnv, get_runtime_env
from power_loop.runtime.file_backend import (
    DEFAULT_FILE_BACKEND,
    is_local_file_backend,
    lexical_canonicalize_path,
    lexical_resolve_target,
    target_to_logical_path,
)
from power_loop.runtime.message_ref import MessageRef
from power_loop.runtime.runtime_state import ToolRuntimeContext, get_tool_runtime_context

from . import journal
from .continuation import plan_continuation
from .runner import resume_run, submit
from .spec import (
    AgentNode,
    BranchNode,
    ForeachNode,
    LoopNode,
    ParallelNode,
    SequenceNode,
    WorkflowNode,
    WorkflowSpec,
    WorkflowSpecError,
)

log = logging.getLogger(__name__)

DEFAULT_WORKFLOW_SYNC_TIMEOUT_S = 180.0
MIN_WORKFLOW_SYNC_TIMEOUT_S = 10.0
MAX_WORKFLOW_SYNC_TIMEOUT_S = 600.0
DEFAULT_MAX_ACTIVE_WORKFLOWS = 4
DEFAULT_MAX_YAML_BYTES = 256 * 1024
DEFAULT_WORKFLOW_PS_LIMIT = 30
DEFAULT_WORKFLOW_LOGS_TAIL = 15
MAX_WORKFLOW_LOGS_TAIL = 30

WORKFLOW_YAML_SYNTAX_CARD = "\n".join(
    [
        "# Workflow YAML 1.2 Quick Reference (output_mode='text' by default)",
        "name: my-pipeline              # required workflow name",
        "timeout-minutes: 15            # optional overall wall-clock limit",
        "inputs:                        # optional inputs (null = required --arg)",
        "  topic: 'demo'                # or { default: 'demo' }",
        "jobs:",
        "  research:",
        "    prompt: |                  # inline charter (uses: skill: is disabled)",
        "      Research ${{ inputs.topic }} and return key findings.",
        "    tools: [read_file]         # optional subset of allowed workflow tools",
        "    outputs:                   # optional structured JSON outputs",
        "      items: { type: array }",
        "  worker:",
        "    needs: [research]          # DAG dependencies (same wave runs parallel)",
        "    strategy:",
        "      matrix: { item: '${{ needs.research.outputs.items }}' }",
        "      max-parallel: 4",
        "    prompt: 'Analyze ${{ inputs.topic }} item.'",
        "    with:",
        "      target: '${{ matrix.item }}'",
        "  summarize:",
        "    needs: [worker, research]",
        "    # Choose EITHER 'prompt:' OR workspace 'uses: file:prompts/sum.md' (never both)",
        "    prompt: 'Synthesize final report.'",
        "    if: '${{ needs.research.outputs.items }}'",
        "    retry: { max-attempts: 2, on: [failed, empty] }",
        "# Optional QA loop pattern (reference jobs declared in 'jobs:'):",
        "# jobs:",
        "#   draft:  { prompt: 'Write draft' }",
        "#   review: { needs: [draft], prompt: 'Review', outputs: { passed: boolean } }",
        "# loops:",
        "#   qa_cycle:",
        "#     jobs: [draft, review]",
        "#     until: '${{ needs.review.outputs.passed == true }}'",
        "#     max-iterations: 3",
        "#     on-exhausted: continue   # fail | continue",
        "# Tips: Pass inline YAML in 'input'; validate first via 'check'; pass '--bg' for async.",
    ]
)

_TMPL_SPLIT_RE = re.compile(r"\{\{[^}]*\}\}")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class WorkflowTemplateSummary:
    name: str
    description: str | None = None
    inputs: tuple[str, ...] | None = None
    nodes: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.description:
            out["description"] = self.description
        if self.inputs is not None:
            out["inputs"] = list(self.inputs)
        if self.nodes is not None:
            out["nodes"] = list(self.nodes)
        return out


@dataclass(frozen=True)
class WorkflowTemplateCatalog:
    """Host-supplied workflow template lookup with 3-state ``allowed_templates`` semantics.

    - ``allowed_templates=None``: unrestricted (all templates resolved by ``resolve_raw`` allowed).
    - ``allowed_templates=frozenset()``: Fail-Closed — forbids all templates.
    - ``allowed_templates=frozenset({...})``: explicit allowlist.
    """

    resolve_raw: Callable[[str, Mapping[str, Any]], str | None | Awaitable[str | None]]
    list_templates: (
        Callable[
            [Mapping[str, Any]],
            Sequence[WorkflowTemplateSummary] | Awaitable[Sequence[WorkflowTemplateSummary]],
        ]
        | None
    ) = None
    allowed_templates: AbstractSet[str] | None = None


@dataclass(frozen=True)
class WorkflowCeiling:
    tools: Sequence[str] | None = None
    tool_exclude: Sequence[str] | None = None
    inherit_parent_tools: bool = True
    skills: Sequence[str] | None = None
    inherit_parent_skills: bool = True
    leaf_system_prompt_prefix: str | None = None
    max_concurrency: int | None = None
    default_budget: Mapping[str, Any] | None = None
    leaf_max_rounds: int | None = None
    leaf_rounds_ceiling: int | None = None
    leaf_continuation: Mapping[str, Any] | None = None
    leaf_finalize: Mapping[str, Any] | None = None


def _rune_prefix(raw: str, max_runes: int) -> str:
    return raw if len(raw) <= max_runes else raw[:max_runes]


def build_workflow_graph_summary(spec: WorkflowSpec) -> dict[str, Any]:
    """Build a recursive graph summary isomorphic to Go ``BuildWorkflowGraph`` and TS ``buildWorkflowGraphSummary``."""

    def _walk(node: WorkflowNode, depth: int) -> dict[str, Any] | None:
        if depth > 6:
            return None
        t = node.type
        nid = _rune_prefix(node.id or "", 32)
        if isinstance(node, AgentNode):
            label = _rune_prefix((node.spec.name or node.id or "agent").strip(), 32)
            out: dict[str, Any] = {"t": t, "id": nid, "label": label}
            if isinstance(node.input, str) and node.input.strip():
                best = ""
                for seg in _TMPL_SPLIT_RE.split(node.input):
                    trimmed = seg.strip()
                    if len(trimmed) > len(best):
                        best = trimmed
                if len(best) >= 4:
                    out["probe"] = _rune_prefix(best, 60)
            return out

        label = _rune_prefix((node.id or t).strip(), 32)
        out = {"t": t, "id": nid, "label": label}
        kids: list[WorkflowNode] = []
        if isinstance(node, SequenceNode):
            kids = list(node.steps)
        elif isinstance(node, ParallelNode):
            kids = list(node.branches)
        elif isinstance(node, ForeachNode):
            kids = [node.body]
            if node.items is not None and len(node.items) > 0:
                out["total"] = min(99, len(node.items))
        elif isinstance(node, LoopNode):
            kids = [node.body]
            out["max"] = node.max_iterations if node.max_iterations is not None else 3
        elif isinstance(node, BranchNode):
            for k in sorted(node.cases.keys()):
                kids.append(node.cases[k])
            if node.default is not None:
                kids.append(node.default)

        children: list[dict[str, Any]] = []
        for child_node in kids:
            walked = _walk(child_node, depth + 1)
            if walked is not None:
                children.append(walked)
                if len(children) >= 24:
                    break
        if children:
            out["children"] = children
        return out

    root_summary = _walk(spec.root, 0) or {
        "t": spec.root.type,
        "id": spec.root.id or "",
        "label": spec.name,
    }
    return {"name": _rune_prefix(spec.name, 40), "root": root_summary}


def _collect_agent_ids(node: WorkflowNode) -> list[str]:
    out: list[str] = []

    def _visit(n: WorkflowNode) -> None:
        if isinstance(n, AgentNode):
            out.append(n.id)
            if n.fallback is not None:
                _visit(n.fallback)
        elif isinstance(n, SequenceNode):
            for s in n.steps:
                _visit(s)
        elif isinstance(n, ParallelNode):
            for b in n.branches:
                _visit(b)
        elif isinstance(n, (ForeachNode, LoopNode)):
            _visit(n.body)
        elif isinstance(n, BranchNode):
            for k in sorted(n.cases.keys()):
                _visit(n.cases[k])
            if n.default is not None:
                _visit(n.default)

    _visit(node)
    return out


def _clamp_timeout_s(raw: float | int | None, fallback: float) -> float:
    if raw is None:
        return fallback
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise RuntimeRequestError("invalid_options", "timeout_s must be a finite number")
    val = float(raw)
    if val != val or val in (float("inf"), float("-inf")):
        raise RuntimeRequestError("invalid_options", "timeout_s must be a finite number")
    return max(MIN_WORKFLOW_SYNC_TIMEOUT_S, min(MAX_WORKFLOW_SYNC_TIMEOUT_S, val))


def _normalize_path_opt(raw: Sequence[str] | str | None) -> list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",") if s.strip()]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        items = [str(s).strip() for s in raw if str(s).strip()]
    else:
        items = []
    if not items:
        raise RuntimeRequestError("invalid_options", "path must be a non-empty list of node IDs")
    return items


def _parse_descriptor_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        parsed = json.loads(raw)
        cfg = parsed.get("config") if isinstance(parsed, dict) else None
        return dict(cfg) if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _extract_workflow_name_from_row(row: Mapping[str, Any]) -> str | None:
    cfg = _parse_descriptor_config(row.get("descriptor_json"))
    wf = cfg.get("workflow") if isinstance(cfg.get("workflow"), dict) else None
    spec = wf.get("spec") if isinstance(wf, dict) and isinstance(wf.get("spec"), dict) else None
    raw = spec.get("name") if isinstance(spec, dict) else None
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _is_suspicious_workspace_rel_path(rel_path: str) -> bool:
    if not rel_path or "\x00" in rel_path:
        return True
    if rel_path.startswith("@") and not rel_path.startswith("@workspace/"):
        return True
    normalized = rel_path[len("@workspace/") :] if rel_path.startswith("@workspace/") else rel_path
    if (
        not normalized
        or normalized.startswith(("/", "\\", "~"))
        or bool(_WIN_DRIVE_RE.match(normalized))
    ):
        return True
    segs = normalized.replace("\\", "/").split("/")
    return any(s in ("..", ".git") for s in segs)


def _assert_strictly_inside_workspace_root(
    target: Any,
    env: RuntimeEnv,
    raw_path: str,
    *,
    is_local: bool = False,
) -> None:
    if target.root_kind != "workspace":
        raise RuntimeRequestError(
            "forbidden", f"file '{raw_path}' must reside inside workspace root"
        )
    if env.workspace_dir is not None:
        if is_local:
            expected_root = Path(os.path.realpath(env.workspace_dir))
            actual_root = Path(os.path.realpath(target.root_path))
        else:
            expected_root = lexical_canonicalize_path(env.workspace_dir)
            actual_root = lexical_canonicalize_path(target.root_path)
        if actual_root != expected_root:
            raise RuntimeRequestError("forbidden", f"file '{raw_path}' escapes workspace root")
    segs = [s for s in target.rel_path.split("/") if s]
    if any(s in (".git", "..") for s in segs):
        raise RuntimeRequestError("forbidden", f"file '{raw_path}' targets forbidden path")


def _read_workspace_file_strict(
    raw_path: str,
    env: RuntimeEnv | None,
    max_bytes: int,
    *,
    require_ext: Sequence[str] | None = None,
) -> str:
    trimmed = raw_path.strip()
    if not trimmed:
        raise RuntimeRequestError("invalid_options", "workspace file path is required")
    if _is_suspicious_workspace_rel_path(trimmed):
        raise RuntimeRequestError(
            "forbidden", f"file path '{trimmed}' escapes workspace or targets forbidden path"
        )

    def _check_ext(p: str) -> None:
        if require_ext:
            lower = p.lower()
            if not any(lower.endswith(ext) for ext in require_ext):
                raise RuntimeRequestError(
                    "invalid_options",
                    f"file '{trimmed}' must have one of extensions: {', '.join(require_ext)}",
                )

    _check_ext(trimmed)
    if env is None:
        raise RuntimeRequestError("feature_unavailable", "no RuntimeEnv / FileBackend is configured")
    fb = env.file_backend or DEFAULT_FILE_BACKEND
    local_fb = is_local_file_backend(fb)
    try:
        if local_fb:
            lex = lexical_resolve_target(trimmed, env, "read")
            _assert_strictly_inside_workspace_root(lex, env, trimmed, is_local=True)
            cur = Path(lex.root_path)
            for seg in [s for s in lex.rel_path.split("/") if s]:
                cur = cur / seg
                try:
                    if os.path.islink(cur):
                        raise RuntimeRequestError(
                            "forbidden",
                            f"file '{trimmed}' cannot be or traverse a symbolic link",
                        )
                except OSError:
                    break
        target = fb.resolve_target(trimmed, env, "read")
    except RuntimeRequestError:
        raise
    except Exception as exc:
        raise RuntimeRequestError("forbidden", f"file '{trimmed}' rejected: {exc}") from None

    _assert_strictly_inside_workspace_root(target, env, trimmed, is_local=local_fb)
    _check_ext(target.rel_path)

    lst = fb.lstat(target)
    if lst is None:
        raise RuntimeRequestError("not_found", f"workspace file '{trimmed}' not found")
    if lst.is_symlink:
        raise RuntimeRequestError("forbidden", f"file '{trimmed}' cannot be a symbolic link")
    st = fb.stat(target)
    if st is None or not st.is_file:
        raise RuntimeRequestError("not_found", f"workspace file '{trimmed}' not found")
    if st.size > max_bytes:
        raise RuntimeRequestError(
            "invalid_options",
            f"workspace file '{trimmed}' exceeds {max_bytes} byte limit (got {st.size} bytes)",
        )
    raw = fb.read_bytes(target, offset=0, max_bytes=max_bytes + 1)
    if len(raw) > max_bytes:
        raise RuntimeRequestError(
            "invalid_options", f"workspace file '{trimmed}' exceeds {max_bytes} byte limit"
        )
    return raw.decode("utf-8", errors="replace")


def _scan_yaml_and_normalize_inputs(raw_yaml: str) -> tuple[str, list[str], list[str], set[str]]:
    """Return ``(normalized_yaml, file_refs, skill_refs, explicit_max_rounds_jobs)`` (best-effort).

    Pre-normalizes GHA/TS-style ``inputs: { k: { default: v } }`` and ``inputs: { k: {} }`` into
    flat ``inputs: { k: v }`` / ``inputs: { k: null }`` for ``power_loop/workflow/yaml.py``
    without modifying ``yaml.py`` (Design 299 R2-1 & P1-4).
    """
    file_refs: list[str] = []
    skill_refs: list[str] = []
    explicit_mr: set[str] = set()
    seen_files: set[str] = set()
    seen_skills: set[str] = set()
    try:
        import yaml as _pyyaml

        from .yaml import _StrictLoader

        # P1-NEW-1: Use _StrictLoader (YAML 1.2 string keys + duplicate-key & alias-bomb guards)
        # so unquoted `retry: { on: [...] }` is NEVER coerced into boolean True and security
        # checks in yaml.py are never bypassed.
        parsed = _pyyaml.load(raw_yaml, Loader=_StrictLoader)
    except Exception:
        return raw_yaml, file_refs, skill_refs, explicit_mr

    def _visit(node: Any, job_id: str | None = None) -> None:
        if isinstance(node, list):
            for item in node:
                _visit(item, job_id)
            return
        if not isinstance(node, dict):
            return
        uses = node.get("uses")
        if isinstance(uses, str):
            u = uses.strip()
            if u.startswith("file:"):
                rel = u[len("file:") :].strip()
                if rel and rel not in seen_files:
                    seen_files.add(rel)
                    file_refs.append(rel)
            elif u.startswith("skill:"):
                if u not in seen_skills:
                    seen_skills.add(u)
                    skill_refs.append(u)
        if job_id is not None and ("max-rounds" in node or "max_rounds" in node):
            explicit_mr.add(job_id)
        for k, v in node.items():
            if k == "jobs" and isinstance(v, dict):
                for jid, jval in v.items():
                    _visit(jval, str(jid))
            else:
                _visit(v, job_id)

    _visit(parsed)

    normalized_yaml = raw_yaml
    if isinstance(parsed, dict) and isinstance(parsed.get("inputs"), dict):
        inp_map = parsed["inputs"]
        changed = False
        new_inputs: dict[str, Any] = {}
        for k, v in inp_map.items():
            if isinstance(v, dict) and set(v.keys()).issubset({"default", "description", "type", "required"}):
                new_inputs[k] = v.get("default") if "default" in v else None
                changed = True
            else:
                new_inputs[k] = v
        if changed:
            parsed_copy = dict(parsed)
            parsed_copy["inputs"] = new_inputs
            try:
                normalized_yaml = _pyyaml.safe_dump(parsed_copy, sort_keys=False, allow_unicode=True)
            except Exception:
                normalized_yaml = raw_yaml

    return normalized_yaml, file_refs, skill_refs, explicit_mr


def _truncate_preview(raw: Any, max_chars: int = 400) -> str:
    if isinstance(raw, str):
        s = raw
    elif raw is None:
        s = ""
    else:
        s = json.dumps(raw, ensure_ascii=False)
    if len(s) <= max_chars:
        return s
    return s[: max(0, max_chars - 1)] + "…"


def _format_compact_outcome(
    *,
    run_id: str,
    driver_sid: str,
    name: str | None,
    result: Result | None,
    run_doc: Mapping[str, Any] | None,
    duration_ms: int | None = None,
) -> dict[str, Any]:
    wf_from_res = (
        plain(result.structured_output)
        if result is not None and isinstance(result.structured_output, Mapping)
        else None
    )
    wf_from_doc = (
        plain(run_doc.get("result"))
        if isinstance(run_doc, Mapping) and isinstance(run_doc.get("result"), Mapping)
        else None
    )
    wf_data = wf_from_res or wf_from_doc

    status = (
        (result.status if result is not None else None)
        or (wf_data.get("status") if isinstance(wf_data, Mapping) else None)
        or (run_doc.get("status") if isinstance(run_doc, Mapping) else None)
        or "unknown"
    )
    raw_results_obj = wf_data.get("results") if isinstance(wf_data, Mapping) else None
    raw_results: Mapping[str, Any] = raw_results_obj if isinstance(raw_results_obj, Mapping) else {}
    compact_results: dict[str, dict[str, Any]] = {}
    for k, v in raw_results.items():
        if not isinstance(v, Mapping):
            continue
        ft = v.get("final_text") if isinstance(v.get("final_text"), str) else v.get("text")
        so = (
            v.get("structured_output")
            if v.get("structured_output") is not None
            else v.get("payload")
        )
        entry: dict[str, Any] = {
            "status": v.get("status"),
            "session_id": v.get("session_id"),
            "final_text": ft if isinstance(ft, str) else "",
        }
        if so is not None:
            entry["structured_output"] = so
        if v.get("error"):
            entry["error"] = v["error"]
        compact_results[str(k)] = entry

    errors: list[str] = (
        [str(e) for e in wf_data.get("errors", ())]
        if isinstance(wf_data, Mapping) and isinstance(wf_data.get("errors"), (list, tuple))
        else []
    )
    if result is not None and result.error and result.error not in errors:
        errors.append(result.error)

    final_node = (
        wf_data.get("final")
        if isinstance(wf_data, Mapping) and isinstance(wf_data.get("final"), Mapping)
        else None
    )
    final_node_text = ""
    if final_node is not None:
        raw_ft = final_node.get("final_text") if isinstance(final_node.get("final_text"), str) else final_node.get("text")
        if isinstance(raw_ft, str):
            final_node_text = raw_ft
    final_text = final_node_text or (result.final_text if result is not None and isinstance(result.final_text, str) else "")

    cancel_by = (
        (result.cancel_by if result is not None else None)
        or (wf_data.get("cancel_by") if isinstance(wf_data, Mapping) else None)
        or (run_doc.get("cancel_by") if isinstance(run_doc, Mapping) else None)
    )

    out: dict[str, Any] = {
        "run_id": run_id,
        "driver_session_id": driver_sid,
        "status": str(status),
        "results": compact_results,
        "errors": errors,
    }
    if name:
        out["name"] = name
    if final_text:
        out["final_text"] = final_text
    if final_node is not None:
        f_out: dict[str, Any] = {
            "node_id": final_node.get("node_id"),
            "session_id": final_node.get("session_id"),
            "status": final_node.get("status"),
            "final_text": final_node_text,
        }
        f_so = (
            final_node.get("structured_output")
            if final_node.get("structured_output") is not None
            else final_node.get("payload")
        )
        if f_so is not None:
            f_out["structured_output"] = f_so
        out["final"] = f_out
    if cancel_by:
        out["cancel_by"] = cancel_by
    if duration_ms is not None:
        out["duration_ms"] = duration_ms
    return out


class WorkflowManager:
    """Protocol-agnostic unified workflow service backing JSON 2+1 and ``workflow_ctl``."""

    def __init__(
        self,
        *,
        runtime: Any,
        template_catalog: WorkflowTemplateCatalog | None = None,
        ceiling: WorkflowCeiling | None = None,
        runtime_env: RuntimeEnv | None = None,
        output_mode: Literal["text", "file"] = "text",
        allow_inline_yaml: bool = True,
        allow_workspace_files: bool = True,
        default_background: bool = False,
        default_sync_timeout_s: float = DEFAULT_WORKFLOW_SYNC_TIMEOUT_S,
        max_active_workflows: int | None = DEFAULT_MAX_ACTIVE_WORKFLOWS,
        max_yaml_bytes: int = DEFAULT_MAX_YAML_BYTES,
        hooks: AgentHooks | None = None,
    ) -> None:
        if output_mode not in ("text", "file"):
            raise RuntimeRequestError("invalid_options", f"invalid output_mode '{output_mode}'")
        self.runtime = runtime
        self.template_catalog = template_catalog
        self.ceiling = ceiling
        self.runtime_env = runtime_env
        self.output_mode: Literal["text", "file"] = output_mode
        self.allow_inline_yaml = bool(allow_inline_yaml)
        self.allow_workspace_files = bool(allow_workspace_files)
        self.default_background = bool(default_background)
        self.default_sync_timeout_s = _clamp_timeout_s(
            default_sync_timeout_s, DEFAULT_WORKFLOW_SYNC_TIMEOUT_S
        )
        self.max_active_workflows = max_active_workflows
        self.max_yaml_bytes = int(max_yaml_bytes) if max_yaml_bytes and max_yaml_bytes > 0 else DEFAULT_MAX_YAML_BYTES
        self.hooks = hooks
        # Per-parent in-process mutex guarding max_active_workflows check + submit (NEVER wraps wait).
        self._submit_locks: dict[str, asyncio.Lock] = {}

    @asynccontextmanager
    async def _parent_submit_lock(self, parent_sid: str):
        lock = self._submit_locks.get(parent_sid)
        if lock is None:
            lock = asyncio.Lock()
            self._submit_locks[parent_sid] = lock
        async with lock:
            yield

    def _resolve_env(self, tool_ctx: ToolRuntimeContext) -> RuntimeEnv | None:
        if tool_ctx.runtime_env is not None:
            return tool_ctx.runtime_env
        if self.runtime_env is not None:
            return self.runtime_env
        try:
            return get_runtime_env()
        except Exception:
            return None

    async def _fire_hook(
        self,
        point: HookPoint,
        ctx: BaseHookCtx,
        tool_ctx: ToolRuntimeContext,
    ) -> None:
        targets: list[AgentHooks] = []
        seen: set[int] = set()
        for h in (tool_ctx.hooks, self.hooks, getattr(self.runtime, "hooks", None)):
            if isinstance(h, AgentHooks) and id(h) not in seen:
                seen.add(id(h))
                targets.append(h)
        for h in targets:
            await h.run_typed_async(point, ctx)
            if point == HookPoint.WORKFLOW_BEFORE_RUN and ctx.directive == HookDirective.SKIP:
                break

    @staticmethod
    def _resolve_cancel_token(worker_ctx: Any):
        tok = get_current_cancel_token()
        if tok is not None:
            return tok
        return getattr(worker_ctx, "stop", None) if worker_ctx is not None else None

    async def _require_parent_context(self):
        tool_ctx = get_tool_runtime_context()
        if tool_ctx is None or not tool_ctx.session_id:
            raise RuntimeRequestError(
                "feature_unavailable",
                "WorkflowManager tools must run inside an active RuntimeWorker session turn",
            )
        parent_sid = tool_ctx.session_id
        store = self.runtime.store
        loop = tool_ctx.loop
        worker_ctx = getattr(loop, "_runtime_worker_context", None) if loop is not None else None
        worker = (
            getattr(loop, "_runtime_worker", None) if loop is not None else None
        ) or self.runtime.worker
        row = await self.runtime.client.inputs.db.fetchone(
            f"SELECT * FROM {store.t.sessions} WHERE session_id=?",
            (parent_sid,),
        )
        if row is None:
            raise RuntimeRequestError("not_found", "active parent session not found")
        parent_row = dict(row)
        parent_desc = RuntimeDescriptor(**json.loads(str(parent_row["descriptor_json"])))
        parent_cfg = dict(parent_desc.config) if isinstance(parent_desc.config, Mapping) else {}
        return (
            tool_ctx,
            parent_sid,
            parent_row,
            parent_desc,
            parent_cfg,
            TargetRef(store.store_id, parent_sid),
            str(parent_row["tenant_id"]),
            str(parent_row["principal_id"]),
            worker,
            worker_ctx,
        )

    def _assert_can_mutate_or_start(
        self,
        parent_row: Mapping[str, Any],
        parent_cfg: Mapping[str, Any],
        *,
        check_depth: bool,
    ) -> None:
        if "workflow_node" in parent_cfg or str(parent_row.get("session_kind")) != "agent":
            raise RuntimeRequestError("forbidden", "workflow_node sessions cannot orchestrate workflows")
        if parent_cfg.get("read_only") is True:
            raise RuntimeRequestError("forbidden", "read-only sessions cannot start or mutate workflows")
        if check_depth:
            from power_loop.runtime.execution_roles import (
                agent_depth_from_facts,
                max_agent_depth_from_config,
            )

            eff_depth = agent_depth_from_facts(parent_row.get("parent_session_id"), parent_cfg)
            eff_max = max_agent_depth_from_config(parent_cfg)
            if eff_depth >= eff_max:
                raise RuntimeRequestError(
                    "forbidden",
                    f"agent depth limit reached ({eff_depth} >= {eff_max}); cannot start nested workflows",
                )
            if int(parent_row["depth"]) + 2 > self.runtime.store.max_spawn_depth:
                raise RuntimeRequestError(
                    "forbidden",
                    f"max spawn depth exceeded (workflow leaves require parent.depth + 2 <= {self.runtime.store.max_spawn_depth})",
                )

    def _compute_effective_ceilings(
        self,
        parent_cfg: Mapping[str, Any],
        *,
        tool_registry: Any = None,
    ) -> tuple[set[str] | None, set[str] | None, set[str]]:
        c = self.ceiling or WorkflowCeiling()
        inherit_tools = bool(c.inherit_parent_tools)
        exclude_tools = {str(t).strip() for t in (c.tool_exclude or ()) if str(t).strip()}

        eff_from_ctx = get_effective_tools()
        if eff_from_ctx is not None:
            parent_tools: list[str] | None = list(eff_from_ctx)
        elif isinstance(parent_cfg.get("tools"), (list, tuple)):
            parent_tools = [str(t) for t in parent_cfg["tools"] if isinstance(t, str)]
        elif exclude_tools and tool_registry is not None and hasattr(tool_registry, "names"):
            # POST-299-P1-8: Under default root main sessions (no descriptor tools grant),
            # materialize excluded whitelist from the live tool registry so leaves omitting `tools:`
            # never receive tools listed in `WorkflowCeiling.tool_exclude`.
            parent_tools = list(tool_registry.names())
        else:
            parent_tools = None

        effective_tools: set[str] | None
        if not inherit_tools and c.tools is None:
            # Strict Fail-Closed (Design 299 P0-4 / Spec 09 §2.5 #4)
            effective_tools = set()
        elif c.tools is not None:
            explicit = {str(t).strip() for t in c.tools if str(t).strip()}
            if inherit_tools and parent_tools is not None:
                effective_tools = explicit & set(parent_tools)
            else:
                effective_tools = explicit
        else:
            effective_tools = set(parent_tools) if parent_tools is not None else None

        if effective_tools is not None and exclude_tools:
            effective_tools -= exclude_tools

        inherit_skills = bool(c.inherit_parent_skills)
        parent_skills: list[str] | None = (
            [str(s) for s in parent_cfg["skills"] if isinstance(s, str)]
            if isinstance(parent_cfg.get("skills"), (list, tuple))
            else None
        )
        effective_skills: set[str] | None
        if not inherit_skills and c.skills is None:
            # Symmetric Fail-Closed (Spec 09 §2.5 #4)
            effective_skills = set()
        elif c.skills is not None:
            explicit_s = {str(s).strip() for s in c.skills if str(s).strip()}
            if inherit_skills and parent_skills is not None:
                effective_skills = explicit_s & set(parent_skills)
            else:
                effective_skills = explicit_s
        else:
            effective_skills = set(parent_skills) if parent_skills is not None else None

        return effective_tools, effective_skills, exclude_tools

    async def _compile_and_validate(
        self,
        *,
        template: str | None,
        file: str | None,
        yaml_text: str | None,
        args: Mapping[str, Any] | None,
        input_text: str | None,
        path: Sequence[str] | str | None,
        tool_ctx: ToolRuntimeContext,
        parent_sid: str,
        parent_desc: RuntimeDescriptor,
        parent_cfg: Mapping[str, Any],
        tool_registry: Any = None,
    ) -> tuple[
        WorkflowSpec,
        Literal["template", "file", "inline"],
        set[str] | None,
        set[str] | None,
        set[str],
    ]:
        has_tpl = isinstance(template, str) and bool(template.strip())
        has_file = isinstance(file, str) and bool(file.strip())
        has_yaml = isinstance(yaml_text, str) and bool(yaml_text.strip())
        if int(has_tpl) + int(has_file) + int(has_yaml) != 1:
            raise RuntimeRequestError(
                "invalid_options",
                "provide exactly one workflow source: 'template', 'file', or inline 'yaml'",
            )

        env = self._resolve_env(tool_ctx)
        source: Literal["template", "file", "inline"]
        if has_tpl:
            source = "template"
            assert template is not None
            tpl_name = template.strip()
            cat = self.template_catalog
            if cat is None:
                raise RuntimeRequestError("feature_unavailable", "no WorkflowTemplateCatalog is configured")
            allowed = cat.allowed_templates
            if allowed is not None and tpl_name not in allowed:
                raise RuntimeRequestError("forbidden", f"workflow template '{tpl_name}' is not permitted")
            resolved_res = cat.resolve_raw(
                tpl_name,
                {"parent_descriptor": parent_desc, "parent_session_id": parent_sid},
            )
            if asyncio.iscoroutine(resolved_res) or isinstance(resolved_res, Awaitable):
                resolved_raw = await resolved_res
            else:
                resolved_raw = resolved_res
            if not isinstance(resolved_raw, str) or not resolved_raw.strip():
                raise RuntimeRequestError("not_found", f"workflow template '{tpl_name}' not found")
            raw_yaml = resolved_raw
        elif has_file:
            source = "file"
            assert file is not None
            if not self.allow_workspace_files:
                raise RuntimeRequestError("forbidden", "workspace workflow files are disabled")
            raw_yaml = _read_workspace_file_strict(
                file.strip(), env, self.max_yaml_bytes, require_ext=(".yaml", ".yml")
            )
        else:
            source = "inline"
            assert yaml_text is not None
            if not self.allow_inline_yaml:
                raise RuntimeRequestError("forbidden", "inline workflow YAML is disabled")
            raw_yaml = yaml_text

        yaml_bytes = len(raw_yaml.encode("utf-8"))
        if yaml_bytes > self.max_yaml_bytes:
            raise RuntimeRequestError(
                "invalid_options",
                f"workflow YAML exceeds {self.max_yaml_bytes} byte limit (got {yaml_bytes} bytes)",
            )

        # Pre-scan uses: references to enforce Fail-Closed uses: skill: rejection and strict workspace file bounds
        # and normalize GHA/TS { default: ... } input specs WITHOUT modifying power_loop/workflow/yaml.py (R2-1).
        compile_yaml, file_refs, skill_refs, explicit_mr_jobs = _scan_yaml_and_normalize_inputs(raw_yaml)
        pre_problems: list[str] = []
        for sref in skill_refs:
            pre_problems.append(
                f"uses '{sref}' is disabled in WorkflowManager (Fail-Closed); "
                "use inline 'prompt:' or workspace 'uses: file:<path>.md'"
            )

        prefetched: dict[str, str] = {}
        for rel_path in file_refs:
            if not self.allow_workspace_files:
                pre_problems.append(
                    f"workspace file reference 'file:{rel_path}' is forbidden when allow_workspace_files is disabled"
                )
                continue
            try:
                prefetched[rel_path] = _read_workspace_file_strict(
                    rel_path, env, self.max_yaml_bytes, require_ext=(".md",)
                )
            except RuntimeRequestError as exc:
                pre_problems.append(f"file:{rel_path}: {exc}")

        path_arg = _normalize_path_opt(path)
        args_dict = dict(args) if isinstance(args, Mapping) else {}

        def _safe_read_workspace(rel: str) -> str | None:
            return prefetched.get(rel.strip())

        from .yaml import WorkflowYamlError

        try:
            spec = WorkflowSpec.from_yaml(
                compile_yaml,
                args=args_dict,
                load_file=lambda _s, _p: None,
                read_workspace=_safe_read_workspace if self.allow_workspace_files else None,
                output_mode=self.output_mode,
                path=path_arg,
            )
        except WorkflowYamlError as exc:
            merged = list(pre_problems)
            for p in exc.problems:
                if p not in merged:
                    merged.append(p)
            raise WorkflowYamlError(merged) from None

        if pre_problems:
            raise WorkflowYamlError(pre_problems)

        spec_dict = spec.to_dict()
        if isinstance(input_text, str) and input_text:
            spec_dict["input"] = input_text

        effective_tools, effective_skills, exclude_tools = self._compute_effective_ceilings(
            parent_cfg, tool_registry=tool_registry
        )
        c = self.ceiling or WorkflowCeiling()
        leaf_prefix = (
            c.leaf_system_prompt_prefix.strip()
            if isinstance(c.leaf_system_prompt_prefix, str) and c.leaf_system_prompt_prefix.strip()
            else None
        )
        max_conc = int(c.max_concurrency) if isinstance(c.max_concurrency, int) and c.max_concurrency > 0 else None
        leaf_max_rounds = int(c.leaf_max_rounds) if isinstance(c.leaf_max_rounds, int) and c.leaf_max_rounds > 0 else None
        leaf_rounds_ceiling = (
            int(c.leaf_rounds_ceiling)
            if isinstance(c.leaf_rounds_ceiling, int) and c.leaf_rounds_ceiling > 0
            else None
        )
        leaf_cont: dict[str, Any] | None = None
        if isinstance(c.leaf_continuation, Mapping) and c.leaf_continuation.get("enabled"):
            leaf_cont = {
                "max_continuations": min(3, max(1, int(c.leaf_continuation.get("max_continuations", 1)))),
                "extra_rounds": min(50, max(1, int(c.leaf_continuation.get("extra_rounds", 8)))),
                "gate": "todo_remaining",
            }

        policy_problems: list[str] = []

        def _transform_node(node: dict[str, Any]) -> dict[str, Any]:
            ntype = node.get("type")
            out = dict(node)
            if ntype == "agent":
                nid = str(out.get("id") or "")
                sp = dict(out.get("spec") or {})
                if isinstance(sp.get("tools"), list):
                    for raw_tool in sp["tools"]:
                        t = str(raw_tool).strip()
                        if t in exclude_tools:
                            policy_problems.append(
                                f"jobs.{nid}.tools: tool '{t}' is explicitly excluded by workflow ceiling"
                            )
                        elif effective_tools is not None and t not in effective_tools:
                            policy_problems.append(
                                f"jobs.{nid}.tools: tool '{t}' exceeds allowed workflow ceiling"
                            )
                if isinstance(sp.get("skills"), list):
                    for raw_skill in sp["skills"]:
                        s = str(raw_skill).strip()
                        if effective_skills is not None and s not in effective_skills:
                            policy_problems.append(
                                f"jobs.{nid}.skills: skill '{s}' exceeds allowed workflow ceiling"
                            )
                if leaf_prefix is not None:
                    existing_pre = str(sp.get("system_prompt_prefix") or "").strip()
                    if not existing_pre or existing_pre == leaf_prefix:
                        sp["system_prompt_prefix"] = leaf_prefix
                    elif not existing_pre.startswith(leaf_prefix + "\n"):
                        sp["system_prompt_prefix"] = f"{leaf_prefix}\n\n{existing_pre}"
                if nid in explicit_mr_jobs and isinstance(sp.get("max_rounds"), int):
                    if leaf_rounds_ceiling is not None:
                        sp["max_rounds"] = min(sp["max_rounds"], leaf_rounds_ceiling)
                elif leaf_max_rounds is not None:
                    sp["max_rounds"] = (
                        min(leaf_max_rounds, leaf_rounds_ceiling)
                        if leaf_rounds_ceiling is not None
                        else leaf_max_rounds
                    )
                elif leaf_rounds_ceiling is not None and isinstance(sp.get("max_rounds"), int):
                    sp["max_rounds"] = min(sp["max_rounds"], leaf_rounds_ceiling)
                out["spec"] = sp
                if not out.get("continuation") and leaf_cont is not None:
                    out["continuation"] = dict(leaf_cont)
                if isinstance(out.get("fallback"), dict):
                    out["fallback"] = _transform_node(out["fallback"])
                return out
            if ntype == "sequence":
                out["steps"] = [_transform_node(s) for s in out.get("steps", ())]
                return out
            if ntype == "parallel":
                out["branches"] = [_transform_node(b) for b in out.get("branches", ())]
                if max_conc is not None:
                    cur = out.get("max_concurrency")
                    out["max_concurrency"] = min(int(cur), max_conc) if isinstance(cur, int) else max_conc
                return out
            if ntype == "foreach":
                out["body"] = _transform_node(out["body"])
                if max_conc is not None:
                    cur = out.get("max_concurrency")
                    out["max_concurrency"] = min(int(cur), max_conc) if isinstance(cur, int) else max_conc
                return out
            if ntype == "loop":
                out["body"] = _transform_node(out["body"])
                return out
            if ntype == "branch":
                out["cases"] = {k: _transform_node(v) for k, v in (out.get("cases") or {}).items()}
                if isinstance(out.get("default"), dict):
                    out["default"] = _transform_node(out["default"])
                return out
            return out

        spec_dict["root"] = _transform_node(spec_dict["root"])
        if policy_problems:
            raise WorkflowSpecError(policy_problems)

        if isinstance(c.default_budget, Mapping):
            cur_budget = dict(spec_dict["budget"]) if isinstance(spec_dict.get("budget"), Mapping) else None
            if cur_budget is None:
                cur_budget = dict(c.default_budget)
            else:
                def_max = c.default_budget.get("max_tokens")
                if isinstance(def_max, int) and def_max > 0:
                    existing_max = cur_budget.get("max_tokens")
                    cur_budget["max_tokens"] = (
                        min(int(existing_max), def_max)
                        if isinstance(existing_max, int) and existing_max > 0
                        else def_max
                    )
                def_stop = c.default_budget.get("stop_at_remaining_pct")
                if isinstance(def_stop, (int, float)):
                    existing_stop = cur_budget.get("stop_at_remaining_pct")
                    cur_pct = float(existing_stop) if isinstance(existing_stop, (int, float)) else 0.0
                    cur_budget["stop_at_remaining_pct"] = max(cur_pct, float(def_stop))
            spec_dict["budget"] = cur_budget

        final_spec = WorkflowSpec.from_json(spec_dict)
        return final_spec, source, effective_tools, effective_skills, exclude_tools

    async def _resolve_owned_driver(
        self, parent_sid: str, run_id_or_sid: str
    ) -> tuple[dict[str, Any], str, str, TargetRef, str | None, dict[str, Any] | None]:
        trimmed = str(run_id_or_sid or "").strip()
        if not trimmed:
            raise RuntimeRequestError("invalid_options", "run_id is required")
        store = self.runtime.store
        row = await store.get_workflow_driver_by_run_id(parent_sid, trimmed)
        if row is None:
            by_sid = await self.runtime.client.inputs.db.fetchone(
                f"SELECT * FROM {store.t.sessions} WHERE session_id=?",
                (trimmed,),
            )
            if (
                by_sid is not None
                and str(by_sid["parent_session_id"] or "") == parent_sid
                and str(by_sid["session_kind"]) == "workflow_driver"
            ):
                row = dict(by_sid)
        if row is None:
            raise RuntimeRequestError("not_found", f"workflow run '{trimmed}' not found")
        driver_sid = str(row["session_id"])
        run_id = str(row["start_input_message_id"] or trimmed)
        run_doc = await journal.get(store, store._db, driver_sid, journal.run_key(run_id))
        return (
            row,
            driver_sid,
            run_id,
            TargetRef(store.store_id, driver_sid),
            _extract_workflow_name_from_row(row),
            run_doc,
        )

    @staticmethod
    def _select_node_entry(
        nodes: Sequence[Mapping[str, Any]],
        node_name: str | None,
        node_session_id: str | None,
    ) -> Mapping[str, Any]:
        has_name = isinstance(node_name, str) and bool(node_name.strip())
        has_sid = isinstance(node_session_id, str) and bool(node_session_id.strip())
        if not has_name and not has_sid:
            raise RuntimeRequestError("invalid_options", "specify 'node' or 'node_session_id'")
        if has_sid:
            assert node_session_id is not None
            wanted_sid = node_session_id.strip()
            matches = [n for n in nodes if str(n.get("session_id")) == wanted_sid]
            if has_name and matches:
                assert node_name is not None
                wanted_name = node_name.strip()
                matches = [n for n in matches if str(n.get("path")) == wanted_name]
        else:
            assert node_name is not None
            wanted_name = node_name.strip()
            matches = [n for n in nodes if str(n.get("path")) == wanted_name]

        unique_sids = list(dict.fromkeys(str(m.get("session_id")) for m in matches))
        unique_iters = {canonical(m.get("iteration") or []) for m in matches}
        if not unique_sids:
            raise RuntimeRequestError(
                "not_found",
                f"workflow node '{node_session_id if has_sid else node_name}' not found",
            )
        if not has_sid and len(unique_sids) > 1 and len(unique_iters) > 1:
            raise RuntimeRequestError(
                "invalid_options",
                f"workflow node '{node_name}' has multiple instances ({', '.join(unique_sids)}); "
                "specify --node-session / node_session_id (see 'ps <run_id>')",
            )
        return max(
            matches,
            key=lambda m: (
                int(m.get("continuation_index") or 0),
                int(m.get("attempt") or 0),
                int(m.get("revision") or 0),
            ),
        )

    # ═══════════════════════════════════════════════════════════════════════
    # 1. templates / syntax / check
    # ═══════════════════════════════════════════════════════════════════════

    async def templates(self) -> dict[str, Any]:
        (
            _tool_ctx,
            parent_sid,
            _parent_row,
            parent_desc,
            parent_cfg,
            _parent_target,
            _tenant_id,
            _principal_id,
            _worker,
            _worker_ctx,
        ) = await self._require_parent_context()
        effective_tools, effective_skills, _ = self._compute_effective_ceilings(
            parent_cfg, tool_registry=getattr(_worker_ctx, "tool_registry", None)
        )

        items: list[dict[str, Any]] = []
        cat = self.template_catalog
        if cat is not None:
            allowed = cat.allowed_templates
            if allowed is None or len(allowed) > 0:
                if cat.list_templates is not None:
                    raw_res = cat.list_templates(
                        {
                            "parent_descriptor": parent_desc,
                            "parent_session_id": parent_sid,
                            "allowed_templates": allowed,
                        }
                    )
                    raw_list = (
                        await raw_res
                        if (asyncio.iscoroutine(raw_res) or isinstance(raw_res, Awaitable))
                        else raw_res
                    )
                    for item in raw_list:
                        if allowed is None or item.name in allowed:
                            items.append(item.to_dict())
                elif allowed is not None:
                    for nm in sorted(allowed):
                        items.append({"name": nm})

        return {
            "templates": items,
            "output_mode": self.output_mode,
            "allow_inline_yaml": self.allow_inline_yaml,
            "allow_workspace_files": self.allow_workspace_files,
            "default_background": self.default_background,
            "ceiling": {
                "tools": sorted(effective_tools) if effective_tools is not None else None,
                "skills": sorted(effective_skills) if effective_skills is not None else None,
                "max_concurrency": self.ceiling.max_concurrency if self.ceiling else None,
                "default_budget": dict(self.ceiling.default_budget)
                if self.ceiling and self.ceiling.default_budget
                else None,
            },
        }

    def syntax(self) -> dict[str, Any]:
        return {
            "output_mode": self.output_mode,
            "syntax": WORKFLOW_YAML_SYNTAX_CARD,
        }

    async def check(
        self,
        *,
        template: str | None = None,
        file: str | None = None,
        yaml: str | None = None,
        args: Mapping[str, Any] | None = None,
        input: str | None = None,
        path: Sequence[str] | str | None = None,
    ) -> dict[str, Any]:
        (
            tool_ctx,
            parent_sid,
            _parent_row,
            parent_desc,
            parent_cfg,
            _parent_target,
            _tenant_id,
            _principal_id,
            _worker,
            _worker_ctx,
        ) = await self._require_parent_context()
        from .yaml import WorkflowYamlError

        try:
            spec, source, effective_tools, effective_skills, _ = await self._compile_and_validate(
                template=template,
                file=file,
                yaml_text=yaml,
                args=args,
                input_text=input,
                path=path,
                tool_ctx=tool_ctx,
                parent_sid=parent_sid,
                parent_desc=parent_desc,
                parent_cfg=parent_cfg,
                tool_registry=getattr(_worker_ctx, "tool_registry", None),
            )
            leaf_ids = _collect_agent_ids(spec.root)
            return {
                "valid": True,
                "source": source,
                "name": spec.name,
                "node_count": len(leaf_ids),
                "leaves": leaf_ids,
                "graph": build_workflow_graph_summary(spec),
                "allowed_tools": sorted(effective_tools) if effective_tools is not None else None,
                "allowed_skills": sorted(effective_skills) if effective_skills is not None else None,
            }
        except (WorkflowYamlError, WorkflowSpecError) as exc:
            code = "workflow_yaml_error" if isinstance(exc, WorkflowYamlError) else "workflow_spec_error"
            return {
                "valid": False,
                "code": code,
                "problems": list(exc.problems),
            }

    # ═══════════════════════════════════════════════════════════════════════
    # 2. run
    # ═══════════════════════════════════════════════════════════════════════

    async def run(
        self,
        *,
        template: str | None = None,
        file: str | None = None,
        yaml: str | None = None,
        args: Mapping[str, Any] | None = None,
        input: str | None = None,
        path: Sequence[str] | str | None = None,
        background: bool | None = None,
        timeout_s: float | int | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        started_at = now_ms()
        (
            tool_ctx,
            parent_sid,
            parent_row,
            parent_desc,
            parent_cfg,
            parent_target,
            tenant_id,
            principal_id,
            worker,
            worker_ctx,
        ) = await self._require_parent_context()
        self._assert_can_mutate_or_start(parent_row, parent_cfg, check_depth=True)

        spec, source, effective_tools, effective_skills, exclude_tools = await self._compile_and_validate(
            template=template,
            file=file,
            yaml_text=yaml,
            args=args,
            input_text=input,
            path=path,
            tool_ctx=tool_ctx,
            parent_sid=parent_sid,
            parent_desc=parent_desc,
            parent_cfg=parent_cfg,
            tool_registry=getattr(worker_ctx, "tool_registry", None),
        )

        eff_bg = self.default_background if background is None else bool(background)
        mode: Literal["sync", "bg"] = "bg" if eff_bg else "sync"
        eff_timeout_s = _clamp_timeout_s(timeout_s, self.default_sync_timeout_s)

        before_ctx = WorkflowBeforeRunCtx(
            parent_session_id=parent_sid,
            name=spec.name,
            source=source,
            is_resume=False,
            mode=mode,
            spec=copy.deepcopy(spec.to_dict()),
            resume_meta=None,
            reject_reason=None,
        )
        await self._fire_hook(HookPoint.WORKFLOW_BEFORE_RUN, before_ctx, tool_ctx)
        if before_ctx.directive == HookDirective.SKIP:
            raise RuntimeRequestError(
                "forbidden",
                before_ctx.reject_reason or f"workflow '{spec.name}' rejected by before_run hook",
            )
        spec = WorkflowSpec.from_json(before_ctx.spec)

        tool_call_id = tool_ctx.tool_call_id or f"wf_{secrets.token_hex(4)}"
        eff_send_index = int(worker_ctx.send_index) if worker_ctx is not None else int(parent_row["send_index"] or 1)
        call_ref = MessageRef(
            store_id=self.runtime.store.store_id,
            session_id=parent_sid,
            id=tool_ctx.assistant_seq or 1,
            seq=tool_ctx.assistant_seq or 1,
            role="assistant",
            tool_call_id=tool_call_id,
            send_index=eff_send_index,
            round_index=0,
        )
        actor = TrustedActor(
            tenant_id,
            principal_id,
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
        sync_wait = (
            {
                "parent_owner_epoch": parent_owner_epoch,
                "parent_cancel_seq": parent_cancel_seq,
            }
            if mode == "sync"
            else None
        )

        opts = RequestOptions(
            tools=tuple(sorted(effective_tools)) if effective_tools is not None else None,
        )

        async with self._parent_submit_lock(parent_sid):
            if self.max_active_workflows is not None and self.max_active_workflows > 0:
                active = await self.runtime.store.list_workflow_drivers(
                    parent_sid, active_only=True, limit=self.max_active_workflows + 1
                )
                if len(active) >= self.max_active_workflows:
                    raise RuntimeRequestError(
                        "capacity_exceeded",
                        f"active workflow limit reached ({len(active)}/{self.max_active_workflows}); "
                        "wait for or kill an active workflow first",
                    )
            handle = await submit(
                self.runtime.client,
                parent_target,
                spec,
                message_id=f"workflow:{tool_call_id}",
                actor=actor,
                descriptor=parent_desc,
                options=opts,
                note=note,
                tool_exclude=sorted(exclude_tools) if exclude_tools else None,
                allowed_skills=sorted(effective_skills) if effective_skills is not None else None,
                sync_wait=sync_wait,
                defer_wake=True,
                owner_epoch=parent_owner_epoch if worker_ctx is not None else None,
            )

        graph_summary = build_workflow_graph_summary(spec)
        leaf_ids = _collect_agent_ids(spec.root)
        await self._fire_hook(
            HookPoint.WORKFLOW_STARTED,
            WorkflowStartedCtx(
                    parent_session_id=parent_sid,
                driver_session_id=handle.target.session_id,
                run_id=handle.run_id,
                name=spec.name,
                mode=mode,
                node_count=len(leaf_ids),
                graph_summary=graph_summary,
                newly_created=handle.newly_created,
            ),
            tool_ctx,
        )

        # Publish wake strictly AFTER WORKFLOW_STARTED so listeners see started before driver executes!
        await self.runtime.client._notify(
            handle.target, handle.input_ref.message_id, handle.input_ref, ["work", "activation"]
        )
        if self.runtime.wake_transport is not None:
            try:
                await self.runtime.wake_transport.publish_wake(
                    handle.target.session_id, reason="workflow_submit"
                )
            except Exception:
                pass

        if mode == "bg":
            out: dict[str, Any] = {
                "status": "running",
                "run_id": handle.run_id,
                "driver_session_id": handle.target.session_id,
                "name": spec.name,
                "mode": "bg",
                "node_count": len(leaf_ids),
            }
            if isinstance(note, str) and note.strip():
                out["note"] = note.strip()
            return out

        return await self._await_sync_driver_input(
            parent_sid=parent_sid,
            parent_target=parent_target,
            driver_target=handle.target,
            input_ref=handle.input_ref,
            run_id=handle.run_id,
            name=spec.name,
            actor=actor,
            timeout_s=eff_timeout_s,
            started_at=started_at,
            tool_ctx=tool_ctx,
            worker=worker,
            worker_ctx=worker_ctx,
        )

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
                    {wait_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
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

    async def _await_sync_driver_input(
        self,
        *,
        parent_sid: str,
        parent_target: TargetRef,
        driver_target: TargetRef,
        input_ref: InputRef,
        run_id: str,
        name: str,
        actor: TrustedActor,
        timeout_s: float,
        started_at: int,
        tool_ctx: ToolRuntimeContext,
        worker: Any,
        worker_ctx: Any,
    ) -> dict[str, Any]:
        deadline_ms = now_ms() + int(timeout_s * 1000)
        cancel_token = self._resolve_cancel_token(worker_ctx)

        try:
            async with worker.suspend_execution_slot(
                worker_ctx,
                child_sids=(driver_target.session_id,),
                cancel_token=cancel_token,
            ):
                res = await self._wait_single_input(
                    input_ref,
                    actor=actor,
                    deadline_ms=deadline_ms,
                    cancel_token=cancel_token,
                )
            duration_ms = max(0, now_ms() - started_at)
            run_doc = await journal.get(
                self.runtime.store,
                self.runtime.store._db,
                driver_target.session_id,
                journal.run_key(run_id),
            )
            outcome = _format_compact_outcome(
                run_id=run_id,
                driver_sid=driver_target.session_id,
                name=name,
                result=res,
                run_doc=run_doc,
                duration_ms=duration_ms,
            )
            await self._fire_hook(
                HookPoint.WORKFLOW_SETTLED,
                WorkflowSettledCtx(
                            parent_session_id=parent_sid,
                    driver_session_id=driver_target.session_id,
                    run_id=run_id,
                    name=name,
                    status=str(outcome["status"]),
                    degraded_to_bg=False,
                    duration_ms=duration_ms,
                    error_count=len(outcome.get("errors") or ()),
                ),
                tool_ctx,
            )
            return outcome
        except (CancellationRequested, SessionLeaseLost, asyncio.CancelledError):
            # Invariant 4: NEVER call promote_sync_wait_to_async when parent is aborted or lost lease.
            raise
        except WaitTimeout:
            if cancel_token is not None and cancel_token.is_cancelled():
                raise CancellationRequested(cancel_token.reason or "cancelled") from None
            promo = await self.runtime.client.inputs.promote_sync_wait_to_async(
                driver_target,
                actor=actor,
                expected_message_id=input_ref.message_id,
                parent_target=parent_target,
            )
            duration_ms = max(0, now_ms() - started_at)
            if not promo.promoted and promo.settled_result is not None:
                run_doc = await journal.get(
                    self.runtime.store,
                    self.runtime.store._db,
                    driver_target.session_id,
                    journal.run_key(run_id),
                )
                outcome = _format_compact_outcome(
                    run_id=run_id,
                    driver_sid=driver_target.session_id,
                    name=name,
                    result=promo.settled_result,
                    run_doc=run_doc,
                    duration_ms=duration_ms,
                )
                await self._fire_hook(
                    HookPoint.WORKFLOW_SETTLED,
                    WorkflowSettledCtx(
                                    parent_session_id=parent_sid,
                        driver_session_id=driver_target.session_id,
                        run_id=run_id,
                        name=name,
                        status=str(outcome["status"]),
                        degraded_to_bg=False,
                        duration_ms=duration_ms,
                        error_count=len(outcome.get("errors") or ()),
                    ),
                    tool_ctx,
                )
                return outcome

            await self._fire_hook(
                HookPoint.WORKFLOW_SETTLED,
                WorkflowSettledCtx(
                            parent_session_id=parent_sid,
                    driver_session_id=driver_target.session_id,
                    run_id=run_id,
                    name=name,
                    status="running_in_background",
                    degraded_to_bg=True,
                    duration_ms=duration_ms,
                    error_count=0,
                ),
                tool_ctx,
            )
            return {
                "status": "running_in_background",
                "run_id": run_id,
                "driver_session_id": driver_target.session_id,
                "name": name,
                "timeout_s": timeout_s,
                "duration_ms": duration_ms,
                "message": (
                    "Workflow exceeded sync timeout and continues in the background. "
                    "Use wait or ps to check progress."
                ),
            }

    # ═══════════════════════════════════════════════════════════════════════
    # 3. send (dual semantics: running leaf follow-up/steer vs terminal resume_run)
    # ═══════════════════════════════════════════════════════════════════════

    async def send(
        self,
        *,
        run_id: str,
        node: str,
        message: str,
        node_session_id: str | None = None,
        steer: bool = False,
        background: bool | None = None,
        timeout_s: float | int | None = None,
    ) -> dict[str, Any]:
        started_at = now_ms()
        (
            tool_ctx,
            parent_sid,
            parent_row,
            _parent_desc,
            parent_cfg,
            parent_target,
            tenant_id,
            principal_id,
            worker,
            worker_ctx,
        ) = await self._require_parent_context()
        self._assert_can_mutate_or_start(parent_row, parent_cfg, check_depth=False)

        msg = str(message or "").strip()
        if not msg:
            raise RuntimeRequestError("invalid_options", "send requires a non-empty message")

        driver_row, driver_sid, eff_run_id, driver_target, name, run_doc = (
            await self._resolve_owned_driver(parent_sid, run_id)
        )
        is_terminal = bool(
            run_doc is not None
            and (
                run_doc.get("aggregate_delivered") is True
                or run_doc.get("status") in ("completed", "failed", "cancelled")
            )
        )

        tool_call_id = tool_ctx.tool_call_id or f"wfs_{secrets.token_hex(4)}"
        eff_send_index = int(worker_ctx.send_index) if worker_ctx is not None else int(parent_row["send_index"] or 1)
        call_ref = MessageRef(
            store_id=self.runtime.store.store_id,
            session_id=parent_sid,
            id=tool_ctx.assistant_seq or 1,
            seq=tool_ctx.assistant_seq or 1,
            role="assistant",
            tool_call_id=tool_call_id,
            send_index=eff_send_index,
            round_index=0,
        )
        actor = TrustedActor(
            tenant_id,
            principal_id,
            parent_sid,
            call_ref=call_ref,
            tool_call_id=tool_call_id,
        )
        message_id = "inp_" + sha256_canonical(
            ["workflow_mgr_send", call_ref.to_dict(), tool_call_id, eff_run_id, node]
        )[:56]

        if not is_terminal:
            if timeout_s is not None or background is False:
                raise RuntimeRequestError(
                    "invalid_options",
                    f"Cannot synchronously wait when sending to a running leaf node; send is non-blocking "
                    f"for running leaves — use 'wait {eff_run_id}' to await workflow completion.",
                )
            node_entries = await journal.nodes(self.runtime.store, self.runtime.store._db, driver_sid)
            entry = self._select_node_entry(node_entries, node, node_session_id)
            leaf_target = TargetRef(self.runtime.store.store_id, str(entry["session_id"]))
            delivery = "steer" if steer else "follow_up"
            rcpt = await self.runtime.client.send(
                leaf_target,
                msg,
                message_id=message_id,
                actor=actor,
                priority="urgent" if steer else "normal",
            )
            await self._fire_hook(
                HookPoint.WORKFLOW_SIGNALED,
                WorkflowSignaledCtx(
                            action="steer" if steer else "send",
                    parent_session_id=parent_sid,
                    driver_session_id=driver_sid,
                    run_id=eff_run_id,
                    name=name,
                    node=str(entry["path"]),
                    target_session_id=leaf_target.session_id,
                    driver_voided=False,
                ),
                tool_ctx,
            )
            out: dict[str, Any] = {
                "status": "sent_to_leaf",
                "run_id": eff_run_id,
                "driver_session_id": driver_sid,
                "node": str(entry["path"]),
                "node_session_id": leaf_target.session_id,
                "message_id": rcpt.input_ref.message_id if rcpt.input_ref is not None else message_id,
                "delivery": delivery,
            }
            if name:
                out["name"] = name
            return out

        # Terminal workflow -> validate continuation plan, fire WORKFLOW_BEFORE_RUN(is_resume=True), single-tx resume_run
        driver_desc = RuntimeDescriptor(**json.loads(str(driver_row["descriptor_json"])))
        wf_cfg = driver_desc.config.get("workflow") if isinstance(driver_desc.config, Mapping) else None
        raw_spec = wf_cfg.get("spec") if isinstance(wf_cfg, Mapping) else None
        if not isinstance(raw_spec, Mapping):
            raise RuntimeRequestError("invalid_options", "workflow spec missing from driver descriptor")
        spec = WorkflowSpec.from_json(plain(raw_spec))

        target_node = str(node or "").strip()
        if not target_node and node_session_id:
            node_entries = await journal.nodes(self.runtime.store, self.runtime.store._db, driver_sid)
            target_node = str(self._select_node_entry(node_entries, None, node_session_id)["path"])
        if not target_node:
            raise RuntimeRequestError("invalid_options", "resume send requires 'node'")
        try:
            plan = plan_continuation(spec, target_node)
        except Exception as exc:
            raise RuntimeRequestError("invalid_options", str(exc)) from None

        eff_bg = self.default_background if background is None else bool(background)
        mode: Literal["sync", "bg"] = "bg" if eff_bg else "sync"
        eff_timeout_s = _clamp_timeout_s(timeout_s, self.default_sync_timeout_s)

        before_ctx = WorkflowBeforeRunCtx(
            parent_session_id=parent_sid,
            name=spec.name,
            source="resume",
            is_resume=True,
            mode=mode,
            spec=copy.deepcopy(spec.to_dict()),
            resume_meta={},
            reject_reason=None,
        )
        await self._fire_hook(HookPoint.WORKFLOW_BEFORE_RUN, before_ctx, tool_ctx)
        if before_ctx.directive == HookDirective.SKIP:
            raise RuntimeRequestError(
                "forbidden",
                before_ctx.reject_reason
                or f"workflow resume for '{spec.name}' rejected by before_run hook",
            )
        resume_meta = (
            dict(before_ctx.resume_meta)
            if isinstance(before_ctx.resume_meta, Mapping) and before_ctx.resume_meta
            else None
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
        sync_wait = (
            {
                "parent_owner_epoch": parent_owner_epoch,
                "parent_cancel_seq": parent_cancel_seq,
            }
            if mode == "sync"
            else None
        )

        handle = await resume_run(
            self.runtime.client,
            driver_target,
            node_id=target_node,
            message=msg,
            message_id=message_id,
            actor=actor,
            resume_meta=resume_meta,
            sync_wait=sync_wait,
            defer_wake=True,
        )

        await self._fire_hook(
            HookPoint.WORKFLOW_SIGNALED,
            WorkflowSignaledCtx(
                    action="resume",
                parent_session_id=parent_sid,
                driver_session_id=driver_sid,
                run_id=eff_run_id,
                name=spec.name,
                node=target_node,
                target_session_id=driver_sid,
                driver_voided=False,
            ),
            tool_ctx,
        )

        await self.runtime.client._notify(
            driver_target, handle.input_ref.message_id, handle.input_ref, ["work", "activation"]
        )
        if self.runtime.wake_transport is not None:
            try:
                await self.runtime.wake_transport.publish_wake(driver_sid, reason="workflow_resume")
            except Exception:
                pass

        if mode == "bg":
            return {
                "status": "resumed",
                "run_id": eff_run_id,
                "driver_session_id": driver_sid,
                "name": spec.name,
                "node": target_node,
                "invalidated_nodes": sorted(plan.invalidated),
            }

        return await self._await_sync_driver_input(
            parent_sid=parent_sid,
            parent_target=parent_target,
            driver_target=driver_target,
            input_ref=handle.input_ref,
            run_id=eff_run_id,
            name=spec.name,
            actor=actor,
            timeout_s=eff_timeout_s,
            started_at=started_at,
            tool_ctx=tool_ctx,
            worker=worker,
            worker_ctx=worker_ctx,
        )

    # ═══════════════════════════════════════════════════════════════════════
    # 4. ps
    # ═══════════════════════════════════════════════════════════════════════

    async def ps(
        self,
        *,
        run_id: str | None = None,
        all: bool = False,
        limit: int = DEFAULT_WORKFLOW_PS_LIMIT,
    ) -> dict[str, Any]:
        (
            _tool_ctx,
            parent_sid,
            _parent_row,
            _parent_desc,
            _parent_cfg,
            _parent_target,
            _tenant_id,
            _principal_id,
            _worker,
            _worker_ctx,
        ) = await self._require_parent_context()
        store = self.runtime.store

        if isinstance(run_id, str) and run_id.strip():
            row, driver_sid, eff_run_id, _driver_target, name, run_doc = (
                await self._resolve_owned_driver(parent_sid, run_id.strip())
            )
            node_entries = await journal.nodes(store, store._db, driver_sid)
            nodes_out: list[dict[str, Any]] = []
            for n in node_entries:
                res = n.get("result") if isinstance(n.get("result"), Mapping) else None
                n_status = str(res.get("status") or "unknown") if res is not None else "running"
                ft = (
                    (res.get("final_text") if isinstance(res.get("final_text"), str) else res.get("text"))
                    if res is not None
                    else ""
                )
                n_err = res.get("error") if res is not None else None
                n_item: dict[str, Any] = {
                    "node": str(n.get("path") or ""),
                    "node_session_id": str(n.get("session_id") or ""),
                    "status": n_status,
                    "attempt": int(n.get("attempt") or 1),
                    "continuation": int(n.get("continuation_index") or 0),
                    "preview": _truncate_preview(ft or "", 200),
                }
                if n.get("iteration"):
                    n_item["iteration_path"] = n["iteration"]
                if n_err:
                    n_item["error"] = str(n_err)
                nodes_out.append(n_item)

            detail: dict[str, Any] = {
                "run_id": eff_run_id,
                "driver_session_id": driver_sid,
                "status": str((run_doc or {}).get("status") or row["execution_state"]),
                "execution_state": str(row["execution_state"]),
                "lifecycle": str(row["lifecycle"]),
                "execution_revision": int((run_doc or {}).get("execution_revision") or 0),
                "aggregate_delivered": bool((run_doc or {}).get("aggregate_delivered")),
                "nodes": nodes_out,
            }
            if name:
                detail["name"] = name
            if isinstance((run_doc or {}).get("note"), str) and (run_doc or {}).get("note"):
                detail["note"] = (run_doc or {})["note"]
            return detail

        eff_limit = max(1, min(int(limit), 100))
        rows = await store.list_workflow_drivers(parent_sid, active_only=not all, limit=eff_limit)
        workflows: list[dict[str, Any]] = []
        for r in rows:
            driver_sid = str(r["session_id"])
            eff_run_id = str(r["start_input_message_id"] or driver_sid)
            run_doc = await journal.get(store, store._db, driver_sid, journal.run_key(eff_run_id))
            res_obj = run_doc.get("result") if isinstance(run_doc, Mapping) and isinstance(run_doc.get("result"), Mapping) else None
            errs = res_obj.get("errors") if isinstance(res_obj, Mapping) else None
            wf_item: dict[str, Any] = {
                "run_id": eff_run_id,
                "driver_session_id": driver_sid,
                "name": _extract_workflow_name_from_row(r) or eff_run_id,
                "status": str((run_doc or {}).get("status") or r["execution_state"]),
                "execution_state": str(r["execution_state"]),
                "lifecycle": str(r["lifecycle"]),
                "created_at_ms": int((run_doc or {}).get("created_at_ms") or r["created_at"] or 0),
                "error_count": len(errs) if isinstance(errs, (list, tuple)) else 0,
            }
            if isinstance((run_doc or {}).get("note"), str) and (run_doc or {}).get("note"):
                wf_item["note"] = (run_doc or {})["note"]
            workflows.append(wf_item)

        return {
            "workflows": workflows,
            "count": len(workflows),
            "include_all": bool(all),
        }

    # ═══════════════════════════════════════════════════════════════════════
    # 5. logs
    # ═══════════════════════════════════════════════════════════════════════

    async def logs(
        self,
        *,
        run_id: str,
        node: str | None = None,
        node_session_id: str | None = None,
        tail: int = DEFAULT_WORKFLOW_LOGS_TAIL,
        export_file: str | None = None,
    ) -> dict[str, Any]:
        (
            tool_ctx,
            parent_sid,
            _parent_row,
            _parent_desc,
            parent_cfg,
            _parent_target,
            tenant_id,
            principal_id,
            _worker,
            _worker_ctx,
        ) = await self._require_parent_context()
        _row, driver_sid, eff_run_id, _driver_target, name, _run_doc = (
            await self._resolve_owned_driver(parent_sid, run_id)
        )
        store = self.runtime.store
        node_entries = await journal.nodes(store, store._db, driver_sid)
        entry = self._select_node_entry(node_entries, node, node_session_id)
        leaf_sid = str(entry["session_id"])
        leaf_target = TargetRef(store.store_id, leaf_sid)
        actor = TrustedActor(tenant_id, principal_id, parent_sid)

        await self.runtime.client.inspect(leaf_target, actor=actor)
        eff_tail = max(1, min(MAX_WORKFLOW_LOGS_TAIL, int(tail)))
        rows = list(
            await self.runtime.client.inputs.db.fetchall(
                f"SELECT seq, role, name, content, send_index FROM {store.t.messages} "
                "WHERE session_id=? ORDER BY seq DESC LIMIT ?",
                (leaf_sid, eff_tail),
            )
        )
        rows.reverse()

        export_path = export_file.strip() if isinstance(export_file, str) and export_file.strip() else None
        if export_path is not None:
            if parent_cfg.get("read_only") is True:
                raise RuntimeRequestError("forbidden", "logs --export-file is forbidden in read-only mode")
            if _is_suspicious_workspace_rel_path(export_path):
                raise RuntimeRequestError(
                    "forbidden",
                    f"export path '{export_path}' escapes workspace or targets forbidden path",
                )
            env = self._resolve_env(tool_ctx)
            if env is None:
                raise RuntimeRequestError(
                    "feature_unavailable", "no RuntimeEnv / FileBackend is configured"
                )
            records_dicts = [dict(r) for r in rows]
            text = (
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records_dicts)
                + ("\n" if records_dicts else "")
            )
            data = text.encode("utf-8")
            fb = env.file_backend or DEFAULT_FILE_BACKEND
            if not is_local_file_backend(fb):
                try:
                    target = fb.resolve_target(export_path, env, "write")
                except Exception as exc:
                    raise RuntimeRequestError(
                        "forbidden", f"export path '{export_path}' rejected: {exc}"
                    ) from None
                _assert_strictly_inside_workspace_root(target, env, export_path)
                lst = fb.lstat(target)
                if lst is not None:
                    if lst.is_symlink:
                        raise RuntimeRequestError(
                            "forbidden",
                            f"export path '{export_path}' cannot be a symbolic link",
                        )
                    raise RuntimeRequestError(
                        "workflow_export_path_exists",
                        f"export path '{export_path}' already exists",
                    )
                fb.write_bytes(target, data, mode=0o600, mkdirp=True)
            else:
                try:
                    lex_target = lexical_resolve_target(export_path, env, "write")
                    _assert_strictly_inside_workspace_root(lex_target, env, export_path, is_local=True)
                except RuntimeRequestError:
                    raise
                except Exception as exc:
                    raise RuntimeRequestError(
                        "forbidden", f"export path '{export_path}' rejected: {exc}"
                    ) from None

                # Walk parent segments and reject symlinks before creating file
                cur = Path(lex_target.root_path)
                segs = [s for s in lex_target.rel_path.split("/") if s]
                for seg in segs[:-1]:
                    cur = cur / seg
                    if os.path.islink(cur):
                        raise RuntimeRequestError(
                            "forbidden",
                            f"export path '{export_path}' cannot traverse a symbolic link",
                        )
                raw_logical = target_to_logical_path(lex_target)
                # P2-4: reject symlinks (including dangling symlinks) BEFORE lexists check
                if os.path.islink(raw_logical):
                    raise RuntimeRequestError(
                        "forbidden",
                        f"export path '{export_path}' cannot be a symbolic link",
                    )
                if os.path.lexists(raw_logical):
                    raise RuntimeRequestError(
                        "workflow_export_path_exists",
                        f"export path '{export_path}' already exists",
                    )
                raw_logical.parent.mkdir(parents=True, exist_ok=True)
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                try:
                    fd = os.open(raw_logical, flags, 0o600)
                except FileExistsError:
                    raise RuntimeRequestError(
                        "workflow_export_path_exists",
                        f"export path '{export_path}' already exists",
                    ) from None
                with os.fdopen(fd, "wb") as fp:
                    fp.write(data)
                try:
                    os.chmod(raw_logical, 0o600)
                except OSError:
                    pass
            return {
                "status": "exported",
                "run_id": eff_run_id,
                "node": str(entry["path"]),
                "node_session_id": leaf_sid,
                "path": export_path,
                "records": len(rows),
            }

        res = entry.get("result") if isinstance(entry.get("result"), Mapping) else None
        n_status = str(res.get("status") or "unknown") if res is not None else "running"
        out: dict[str, Any] = {
            "run_id": eff_run_id,
            "driver_session_id": driver_sid,
            "node": str(entry["path"]),
            "node_session_id": leaf_sid,
            "status": n_status,
            "attempt": int(entry.get("attempt") or 1),
            "continuation": int(entry.get("continuation_index") or 0),
            "messages": [
                {
                    "seq": str(r["seq"]),
                    "role": str(r["role"]),
                    **({"name": str(r["name"])} if r["name"] else {}),
                    "preview": _truncate_preview(r["content"] or "", 500),
                }
                for r in rows
            ],
        }
        if name:
            out["name"] = name
        if res is not None and res.get("error"):
            out["error"] = str(res["error"])
        return out

    # ═══════════════════════════════════════════════════════════════════════
    # 6. wait
    # ═══════════════════════════════════════════════════════════════════════

    async def wait(
        self,
        *,
        run_ids: str | Sequence[str] = "all",
        mode: Literal["all", "any"] = "all",
        timeout_s: float | int | None = None,
    ) -> dict[str, Any]:
        started_at = now_ms()
        (
            tool_ctx,
            parent_sid,
            parent_row,
            _parent_desc,
            _parent_cfg,
            parent_target,
            tenant_id,
            principal_id,
            worker,
            worker_ctx,
        ) = await self._require_parent_context()
        store = self.runtime.store
        eff_mode: Literal["all", "any"] = "any" if mode == "any" else "all"
        eff_timeout_s = _clamp_timeout_s(timeout_s, self.default_sync_timeout_s)

        raw_list: list[str]
        if isinstance(run_ids, str):
            raw_list = [s.strip() for s in run_ids.split(",") if s.strip()]
        else:
            raw_list = [
                s.strip()
                for item in run_ids
                for s in str(item).split(",")
                if s.strip()
            ]
        if not raw_list:
            raw_list = ["all"]

        @dataclass(frozen=True)
        class _WaitItem:
            driver_sid: str
            run_id: str
            target: TargetRef
            name: str

        @dataclass(frozen=True)
        class _AttachedItem(_WaitItem):
            input_ref: InputRef

        targets: list[_WaitItem] = []
        if len(raw_list) == 1 and raw_list[0].lower() == "all":
            active_rows = await store.list_workflow_drivers(parent_sid, active_only=True, limit=30)
            if not active_rows:
                return {
                    "mode": eff_mode,
                    "status": "no_active_workflows",
                    "completed": [],
                    "still_running": [],
                }
            for r in active_rows:
                dsid = str(r["session_id"])
                rid = str(r["start_input_message_id"] or dsid)
                targets.append(
                    _WaitItem(
                        driver_sid=dsid,
                        run_id=rid,
                        target=TargetRef(store.store_id, dsid),
                        name=_extract_workflow_name_from_row(r) or rid,
                    )
                )
        else:
            dedup: dict[str, _WaitItem] = {}
            for rid_arg in raw_list:
                _row, dsid, rid, dtarget, nm, _doc = await self._resolve_owned_driver(
                    parent_sid, rid_arg
                )
                dedup[dsid] = _WaitItem(
                    driver_sid=dsid,
                    run_id=rid,
                    target=dtarget,
                    name=nm or rid,
                )
            targets.extend(dedup.values())

        actor = TrustedActor(tenant_id, principal_id, parent_sid)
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
        cancel_token = self._resolve_cancel_token(worker_ctx)

        attached: list[_AttachedItem] = []
        already_completed: list[dict[str, Any]] = []

        async def _rollback_attached(exclude_sids: AbstractSet[str] = frozenset()) -> None:
            for item in attached:
                if item.driver_sid in exclude_sids:
                    continue
                try:
                    await self.runtime.client.inputs.promote_sync_wait_to_async(
                        item.target,
                        actor=actor,
                        expected_message_id=item.input_ref.message_id,
                        parent_target=parent_target,
                    )
                except Exception:
                    pass

        try:
            for item in targets:
                att = await self.runtime.client.inputs.attach_sync_wait(
                    item.target,
                    actor=actor,
                    parent_target=parent_target,
                    parent_owner_epoch=parent_owner_epoch,
                    parent_cancel_seq=parent_cancel_seq,
                )
                if att.already_settled:
                    run_doc = await journal.get(
                        store, store._db, item.driver_sid, journal.run_key(item.run_id)
                    )
                    entry = _format_compact_outcome(
                        run_id=item.run_id,
                        driver_sid=item.driver_sid,
                        name=item.name,
                        result=att.latest_result,
                        run_doc=run_doc,
                    )
                    entry["already_settled"] = True
                    if att.parent_has_unconsumed_result:
                        entry["note"] = (
                            "An async workflow_result for this run is already queued in parent inbox."
                        )
                    already_completed.append(entry)
                    if eff_mode == "any":
                        break
                elif att.input_ref is not None:
                    attached.append(
                        _AttachedItem(
                            driver_sid=item.driver_sid,
                            run_id=item.run_id,
                            target=item.target,
                            name=item.name,
                            input_ref=att.input_ref,
                        )
                    )
        except BaseException as exc:
            if not isinstance(exc, (CancellationRequested, SessionLeaseLost, asyncio.CancelledError)):
                await _rollback_attached()
            raise

        async def _emit_settled(
            item: _WaitItem,
            status: str,
            degraded_to_bg: bool,
            duration_ms: int,
            error_count: int,
        ) -> None:
            await self._fire_hook(
                HookPoint.WORKFLOW_SETTLED,
                WorkflowSettledCtx(
                            parent_session_id=parent_sid,
                    driver_session_id=item.driver_sid,
                    run_id=item.run_id,
                    name=item.name,
                    status=status,
                    degraded_to_bg=degraded_to_bg,
                    duration_ms=duration_ms,
                    error_count=error_count,
                ),
                tool_ctx,
            )

        if eff_mode == "any" and already_completed:
            duration_ms = max(0, now_ms() - started_at)
            also_completed: list[dict[str, Any]] = []
            still_running: list[dict[str, Any]] = []
            for item in attached:
                promo = await self.runtime.client.inputs.promote_sync_wait_to_async(
                    item.target,
                    actor=actor,
                    expected_message_id=item.input_ref.message_id,
                    parent_target=parent_target,
                )
                if not promo.promoted and promo.settled_result is not None:
                    run_doc = await journal.get(
                        store, store._db, item.driver_sid, journal.run_key(item.run_id)
                    )
                    out = _format_compact_outcome(
                        run_id=item.run_id,
                        driver_sid=item.driver_sid,
                        name=item.name,
                        result=promo.settled_result,
                        run_doc=run_doc,
                        duration_ms=duration_ms,
                    )
                    also_completed.append(out)
                    await _emit_settled(
                        item, str(out["status"]), False, duration_ms, len(out.get("errors") or ())
                    )
                else:
                    still_running.append(
                        {
                            "run_id": item.run_id,
                            "driver_session_id": item.driver_sid,
                            "name": item.name,
                            "state": promo.state,
                        }
                    )
                    await _emit_settled(item, "running_in_background", True, duration_ms, 0)
            resp: dict[str, Any] = {
                "mode": eff_mode,
                "completed": already_completed,
                "still_running": still_running,
            }
            if also_completed:
                resp["also_completed"] = also_completed
            return resp

        if not attached:
            return {
                "mode": eff_mode,
                "completed": already_completed,
                "still_running": [],
            }

        deadline_ms = now_ms() + int(eff_timeout_s * 1000)

        if eff_mode == "all":
            settled_map: dict[str, Result] = {}

            async def _wait_one_all(item: _AttachedItem) -> None:
                try:
                    res = await self._wait_single_input(
                        item.input_ref,
                        actor=actor,
                        deadline_ms=deadline_ms,
                        cancel_token=cancel_token,
                    )
                    settled_map[item.driver_sid] = res
                except WaitTimeout:
                    return

            try:
                async with worker.suspend_execution_slot(
                    worker_ctx,
                    child_sids=tuple(a.driver_sid for a in attached),
                    cancel_token=cancel_token,
                ):
                    tasks = [asyncio.create_task(_wait_one_all(a)) for a in attached]
                    try:
                        await asyncio.gather(*tasks)
                    except BaseException:
                        for t in tasks:
                            if not t.done():
                                t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        raise
            except BaseException as exc:
                if not isinstance(
                    exc, (CancellationRequested, SessionLeaseLost, asyncio.CancelledError)
                ):
                    await _rollback_attached(set(settled_map.keys()))
                raise

            duration_ms = max(0, now_ms() - started_at)
            completed = list(already_completed)
            still_running_all: list[dict[str, Any]] = []
            for item in attached:
                direct_res = settled_map.get(item.driver_sid)
                if direct_res is not None:
                    run_doc = await journal.get(
                        store, store._db, item.driver_sid, journal.run_key(item.run_id)
                    )
                    out = _format_compact_outcome(
                        run_id=item.run_id,
                        driver_sid=item.driver_sid,
                        name=item.name,
                        result=direct_res,
                        run_doc=run_doc,
                        duration_ms=duration_ms,
                    )
                    completed.append(out)
                    await _emit_settled(
                        item, str(out["status"]), False, duration_ms, len(out.get("errors") or ())
                    )
                    continue
                promo = await self.runtime.client.inputs.promote_sync_wait_to_async(
                    item.target,
                    actor=actor,
                    expected_message_id=item.input_ref.message_id,
                    parent_target=parent_target,
                )
                if not promo.promoted and promo.settled_result is not None:
                    run_doc = await journal.get(
                        store, store._db, item.driver_sid, journal.run_key(item.run_id)
                    )
                    out = _format_compact_outcome(
                        run_id=item.run_id,
                        driver_sid=item.driver_sid,
                        name=item.name,
                        result=promo.settled_result,
                        run_doc=run_doc,
                        duration_ms=duration_ms,
                    )
                    completed.append(out)
                    await _emit_settled(
                        item, str(out["status"]), False, duration_ms, len(out.get("errors") or ())
                    )
                else:
                    still_running_all.append(
                        {
                            "run_id": item.run_id,
                            "driver_session_id": item.driver_sid,
                            "name": item.name,
                            "state": promo.state,
                        }
                    )
                    await _emit_settled(item, "running_in_background", True, duration_ms, 0)
            return {
                "mode": eff_mode,
                "completed": completed,
                "still_running": still_running_all,
                "duration_ms": duration_ms,
            }

        # mode == "any"
        winner: tuple[_AttachedItem, Result] | None = None

        async def _wait_one_any(item: _AttachedItem) -> tuple[str, _AttachedItem, Result | None]:
            try:
                res = await self._wait_single_input(
                    item.input_ref,
                    actor=actor,
                    deadline_ms=deadline_ms,
                    cancel_token=cancel_token,
                )
                return ("settled", item, res)
            except WaitTimeout:
                return ("timeout", item, None)

        try:
            async with worker.suspend_execution_slot(
                worker_ctx,
                child_sids=tuple(a.driver_sid for a in attached),
                cancel_token=cancel_token,
            ):
                any_tasks: list[asyncio.Task[tuple[str, _AttachedItem, Result | None]]] = [
                    asyncio.create_task(_wait_one_any(a)) for a in attached
                ]
                try:
                    any_done, any_pending = await asyncio.wait(
                        any_tasks, return_when=asyncio.FIRST_COMPLETED
                    )
                    for pending_t in any_pending:
                        pending_t.cancel()
                    if any_pending:
                        await asyncio.gather(*any_pending, return_exceptions=True)
                    for done_t in any_done:
                        kind, it, res = done_t.result()
                        if kind == "settled" and res is not None and winner is None:
                            winner = (it, res)
                except BaseException:
                    for any_t in any_tasks:
                        if not any_t.done():
                            any_t.cancel()
                    await asyncio.gather(*any_tasks, return_exceptions=True)
                    raise
        except BaseException as exc:
            if not isinstance(
                exc, (CancellationRequested, SessionLeaseLost, asyncio.CancelledError)
            ):
                await _rollback_attached({winner[0].driver_sid} if winner is not None else frozenset())
            raise

        if cancel_token is not None and cancel_token.is_cancelled():
            raise CancellationRequested(cancel_token.reason or "cancelled")

        duration_ms = max(0, now_ms() - started_at)
        completed_any: list[dict[str, Any]] = []
        also_completed_any: list[dict[str, Any]] = []
        still_running_any: list[dict[str, Any]] = []

        if winner is not None:
            win_item, win_res = winner
            run_doc = await journal.get(
                store, store._db, win_item.driver_sid, journal.run_key(win_item.run_id)
            )
            out = _format_compact_outcome(
                run_id=win_item.run_id,
                driver_sid=win_item.driver_sid,
                name=win_item.name,
                result=win_res,
                run_doc=run_doc,
                duration_ms=duration_ms,
            )
            completed_any.append(out)
            await _emit_settled(
                win_item, str(out["status"]), False, duration_ms, len(out.get("errors") or ())
            )

        for item in attached:
            if winner is not None and item.driver_sid == winner[0].driver_sid:
                continue
            promo = await self.runtime.client.inputs.promote_sync_wait_to_async(
                item.target,
                actor=actor,
                expected_message_id=item.input_ref.message_id,
                parent_target=parent_target,
            )
            if not promo.promoted and promo.settled_result is not None:
                run_doc = await journal.get(
                    store, store._db, item.driver_sid, journal.run_key(item.run_id)
                )
                out = _format_compact_outcome(
                    run_id=item.run_id,
                    driver_sid=item.driver_sid,
                    name=item.name,
                    result=promo.settled_result,
                    run_doc=run_doc,
                    duration_ms=duration_ms,
                )
                also_completed_any.append(out)
                await _emit_settled(
                    item, str(out["status"]), False, duration_ms, len(out.get("errors") or ())
                )
            else:
                still_running_any.append(
                    {
                        "run_id": item.run_id,
                        "driver_session_id": item.driver_sid,
                        "name": item.name,
                        "state": promo.state,
                    }
                )
                await _emit_settled(item, "running_in_background", True, duration_ms, 0)

        return {
            "mode": eff_mode,
            "completed": completed_any,
            "also_completed": also_completed_any,
            "still_running": still_running_any,
            "duration_ms": duration_ms,
        }

    # ═══════════════════════════════════════════════════════════════════════
    # 7. kill
    # ═══════════════════════════════════════════════════════════════════════

    async def kill(
        self,
        *,
        run_id: str,
        node: str | None = None,
        node_session_id: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        (
            tool_ctx,
            parent_sid,
            parent_row,
            _parent_desc,
            parent_cfg,
            _parent_target,
            tenant_id,
            principal_id,
            _worker,
            _worker_ctx,
        ) = await self._require_parent_context()
        self._assert_can_mutate_or_start(parent_row, parent_cfg, check_depth=False)

        store = self.runtime.store
        actor = TrustedActor(tenant_id, principal_id, parent_sid)
        eff_reason = reason.strip() if isinstance(reason, str) and reason.strip() else "cancelled by user"
        target_raw = str(run_id or "").strip()
        if not target_raw:
            raise RuntimeRequestError("invalid_options", "kill requires run_id or 'all'")

        if target_raw.lower() == "all":
            if node or node_session_id:
                raise RuntimeRequestError(
                    "invalid_options", "cannot combine kill 'all' with node selector"
                )
            active_rows = await store.list_workflow_drivers(parent_sid, active_only=True, limit=100)
            killed: list[dict[str, Any]] = []
            for r in active_rows:
                dsid = str(r["session_id"])
                rid = str(r["start_input_message_id"] or dsid)
                nm = _extract_workflow_name_from_row(r) or rid
                killed.append(
                    await self._kill_whole_driver(
                        parent_sid=parent_sid,
                        driver_sid=dsid,
                        run_id=rid,
                        name=nm,
                        actor=actor,
                        reason=eff_reason,
                        tool_ctx=tool_ctx,
                    )
                )
            return {
                "status": "cancelled",
                "killed": killed,
                "count": len(killed),
            }

        _row, driver_sid, eff_run_id, _driver_target, name, _run_doc = (
            await self._resolve_owned_driver(parent_sid, target_raw)
        )
        if node or node_session_id:
            node_entries = await journal.nodes(store, store._db, driver_sid)
            entry = self._select_node_entry(node_entries, node, node_session_id)
            leaf_sid = str(entry["session_id"])
            leaf_target = TargetRef(store.store_id, leaf_sid)
            rcpt = await self.runtime.client.cancel(
                leaf_target, actor=actor, scope="subtree", reason=eff_reason
            )
            await self._fire_hook(
                HookPoint.WORKFLOW_SIGNALED,
                WorkflowSignaledCtx(
                            action="kill",
                    parent_session_id=parent_sid,
                    driver_session_id=driver_sid,
                    run_id=eff_run_id,
                    name=name,
                    node=str(entry["path"]),
                    target_session_id=leaf_sid,
                    driver_voided=False,
                ),
                tool_ctx,
            )
            return {
                "status": "cancelled",
                "run_id": eff_run_id,
                "driver_session_id": driver_sid,
                "node": str(entry["path"]),
                "node_session_id": leaf_sid,
                "cancel_state": rcpt.state,
            }

        return await self._kill_whole_driver(
            parent_sid=parent_sid,
            driver_sid=driver_sid,
            run_id=eff_run_id,
            name=name or eff_run_id,
            actor=actor,
            reason=eff_reason,
            tool_ctx=tool_ctx,
        )

    async def _kill_whole_driver(
        self,
        *,
        parent_sid: str,
        driver_sid: str,
        run_id: str,
        name: str,
        actor: TrustedActor,
        reason: str,
        tool_ctx: ToolRuntimeContext,
    ) -> dict[str, Any]:
        store = self.runtime.store
        driver_target = TargetRef(store.store_id, driver_sid)
        pre_doc = await journal.get(store, store._db, driver_sid, journal.run_key(run_id))
        pre_open = isinstance(pre_doc, Mapping) and pre_doc.get("aggregate_delivered") is not True

        rcpt = await self.runtime.client.cancel(
            driver_target, actor=actor, scope="subtree", reason=reason
        )

        # Spec 09 §2.3 #2 + P1-3: If driver was queued (never claimed by a worker, so cancel voided
        # start_input_message_id without entering run_driver), ensure workflow:run:<run_id> is
        # marked cancelled + aggregate_delivered=True and report driver_voided=True on
        # WORKFLOW_SIGNALED (NEVER bypass-calling worker._notify_workflow_driver_settled!).
        # When rcpt.state == "voided" and pre_open was True, cancel() atomically voided the
        # pending start input (and closed the journal via _close_workflow_run_journal_tx);
        # otherwise only mark driver_voided=True if we atomically close a still-open non-running
        # journal inside a tx (P2-3: avoids false positive when an already-settled driver had a
        # passive wake=0 pending row).
        driver_voided = bool(rcpt.state == "voided" and pre_open)
        was_running_driver = rcpt.state == "cancel_requested"
        if not was_running_driver and (pre_open or driver_voided):
            async with store._db.transaction() as tx:
                try:
                    locked = await store._db.dialect.lock_state(tx, store.t.sessions, driver_sid)
                except ValueError:
                    locked = None
                after_exec = str(locked["execution_state"]) if locked is not None else "idle"
                if after_exec != "running":
                    existing_doc = await journal.get(store, tx, driver_sid, journal.run_key(run_id))
                    if isinstance(existing_doc, dict) and existing_doc.get("aggregate_delivered") is not True:
                        existing_doc.update(
                            status="cancelled",
                            cancel_by="user",
                            result={
                                "name": name,
                                "status": "cancelled",
                                "results": {},
                                "final": None,
                                "usage": {},
                                "errors": [reason],
                                "tolerated": [],
                                "cancel_by": "user",
                            },
                            aggregate_delivered=True,
                            aggregate_delivered_at=now_ms(),
                            continuation={},
                        )
                        await journal.put(store, tx, driver_sid, journal.run_key(run_id), existing_doc)
                        driver_voided = True

        await self._fire_hook(
            HookPoint.WORKFLOW_SIGNALED,
            WorkflowSignaledCtx(
                    action="kill",
                parent_session_id=parent_sid,
                driver_session_id=driver_sid,
                run_id=run_id,
                name=name,
                node=None,
                target_session_id=driver_sid,
                driver_voided=driver_voided,
            ),
            tool_ctx,
        )
        return {
            "status": "cancelled",
            "run_id": run_id,
            "driver_session_id": driver_sid,
            "name": name,
            "driver_voided": driver_voided,
            "cancel_state": rcpt.state,
        }


def create_workflow_manager(
    *,
    runtime: Any,
    template_catalog: WorkflowTemplateCatalog | None = None,
    ceiling: WorkflowCeiling | None = None,
    runtime_env: RuntimeEnv | None = None,
    output_mode: Literal["text", "file"] = "text",
    allow_inline_yaml: bool = True,
    allow_workspace_files: bool = True,
    default_background: bool = False,
    default_sync_timeout_s: float = DEFAULT_WORKFLOW_SYNC_TIMEOUT_S,
    max_active_workflows: int | None = DEFAULT_MAX_ACTIVE_WORKFLOWS,
    max_yaml_bytes: int = DEFAULT_MAX_YAML_BYTES,
    hooks: AgentHooks | None = None,
) -> WorkflowManager:
    return WorkflowManager(
        runtime=runtime,
        template_catalog=template_catalog,
        ceiling=ceiling,
        runtime_env=runtime_env,
        output_mode=output_mode,
        allow_inline_yaml=allow_inline_yaml,
        allow_workspace_files=allow_workspace_files,
        default_background=default_background,
        default_sync_timeout_s=default_sync_timeout_s,
        max_active_workflows=max_active_workflows,
        max_yaml_bytes=max_yaml_bytes,
        hooks=hooks,
    )


__all__ = [
    "DEFAULT_MAX_ACTIVE_WORKFLOWS",
    "DEFAULT_MAX_YAML_BYTES",
    "DEFAULT_WORKFLOW_LOGS_TAIL",
    "DEFAULT_WORKFLOW_PS_LIMIT",
    "DEFAULT_WORKFLOW_SYNC_TIMEOUT_S",
    "MAX_WORKFLOW_LOGS_TAIL",
    "MAX_WORKFLOW_SYNC_TIMEOUT_S",
    "MIN_WORKFLOW_SYNC_TIMEOUT_S",
    "WORKFLOW_YAML_SYNTAX_CARD",
    "WorkflowCeiling",
    "WorkflowManager",
    "WorkflowTemplateCatalog",
    "WorkflowTemplateSummary",
    "build_workflow_graph_summary",
    "create_workflow_manager",
]
