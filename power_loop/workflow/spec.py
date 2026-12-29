"""WorkflowSpec — a declarative JSON DSL for deterministic multi-agent workflows.

This is the *code-driven* counterpart to the *model-driven* delegation already
provided by ``spawn_agent`` / ``run_agent``: instead of letting the parent LLM
decide each delegation ad-hoc, a :class:`WorkflowSpec` describes a deterministic
control-flow graph (sequence / parallel / foreach / branch) whose leaves are
ordinary sub-agents (each an :class:`~power_loop.runtime.spec.AgentSpec`). The
spec itself is *dynamic* in two ways:

1. the parent LLM can **author it at runtime** (emit the JSON, same idiom as
   emitting an ``AgentSpec`` for ``run_agent``); and
2. its control constructs (``foreach`` over runtime data, ``branch`` on a prior
   step's output) expand dynamically while the deterministic engine interprets
   it.

It is **not** a static precompiled DAG and **not** a router LLM — the engine
just interprets the spec deterministically; the only LLM calls are the leaf
sub-agents.

Validation philosophy mirrors :class:`AgentSpec`: strict dataclasses, unknown
JSON keys rejected, *all* problems aggregated and raised at once from
:meth:`WorkflowSpec.from_json` so a hallucinated payload surfaces every issue in
one shot (see :class:`WorkflowSpecError`).

The node types in this first (minimal) tier:

* ``agent``    — run one sub-agent (an ``AgentSpec`` payload).
* ``sequence`` — run child nodes in order.
* ``parallel`` — run child branches concurrently (barrier; fan-in).
* ``foreach``  — map a node template over a runtime list (optionally concurrent).
* ``branch``   — pick one child node by a prior step's value.

Deferred to later tiers (documented, not yet implemented): ``while`` / ``until``,
``wait_timer``, ``human_gate``, detached execution + completion callbacks, and
orchestration-level resume.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from power_loop.contracts.errors import SpecValidationError
from power_loop.runtime.spec import AgentSpec, AgentSpecError

# Template variable identifier grammar — a subset of engine._VAR_RE's capture (which also allows {{node.key}}), so a
# foreach `as` name validated here is guaranteed substitutable as {{name}} in the body.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_]\w*$")

#: 整个 run 的时限上限（7 天）
MAX_RUN_TIMEOUT_S = 7 * 24 * 3600

__all__ = [
    "WorkflowSpecError",
    "RetryPolicy",
    "RETRY_TRIGGERS",
    "AgentNode",
    "LoopNode",
    "SequenceNode",
    "ParallelNode",
    "ForeachNode",
    "BranchNode",
    "WorkflowNode",
    "WorkflowBudget",
    "WorkflowSpec",
]


class WorkflowSpecError(SpecValidationError):
    """Raised when a :class:`WorkflowSpec` payload fails strict validation.

    Inherits :class:`~power_loop.contracts.errors.SpecValidationError` so
    ``except PowerLoopError`` catches it alongside the rest of the library.

    Unlike a single-message error, this aggregates *all* problems found while
    parsing the spec; :attr:`problems` holds them individually and ``str(err)``
    renders them as a bulleted list.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        body = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"invalid WorkflowSpec — {len(self.problems)} problem(s):\n{body}")


# ── node dataclasses ────────────────────────────────────────────────────────
#
# Each node is a frozen dataclass carrying its ``type`` discriminator. They are
# built by the recursive ``_parse_node`` below, which is where validation lives
# (so construction stays cheap and the public surface is ``WorkflowSpec``).


#: retry.on 的合法取值：``failed`` = executor 返回的 status 不是 completed；
#: ``empty`` = 完成了但没有正文（模型空转收尾）。
#: ``failed`` = 状态既不是 completed 也不是 hit_round_limit（耗尽单列：那不是「没跑好」，
#: 是「没跑完」——新会话重跑只会同预算再耗尽一次，正解是 ContinuationPolicy 原会话续跑）。
#: 需要旧行为（耗尽也从头重跑）就显式加 ``hit_round_limit``。
RETRY_TRIGGERS = frozenset({"failed", "empty", "hit_round_limit"})
_MAX_ATTEMPTS_CAP = 5
_MAX_BACKOFF_FACTOR = 10.0
#: 单次重试等待的封顶秒数。
MAX_BACKOFF_S = 60.0


@dataclass(frozen=True)
class RetryPolicy:
    """叶子重试策略。

    重试**起新的叶子会话**，不续跑失败那个：失败会话的上下文可能已被半截的工具调用污染。
    重试会重跑工具——引擎的 ``idempotency_key``（run_id:node_id）在各次 attempt 之间
    **保持不变**（变了工具就没法去重），另在 metadata 里带 ``attempt`` 供工具区分第几次。
    """

    max_attempts: int = 1
    on: tuple[str, ...] = ("failed", "empty")
    #: 第一次重试前等多久。第 N 次重试等 ``backoff_s * backoff_factor**(N-1)``，
    #: 单次等待封顶 :data:`MAX_BACKOFF_S`（等太久等于把整个 run 挂在那儿）。
    backoff_s: float = 0.0
    #: 1.0 = 固定间隔；2.0 = 指数退避（2s → 4s → 8s）。provider 限流时才真正需要它。
    backoff_factor: float = 1.0


_MAX_CONTINUATIONS_CAP = 3
_MAX_EXTRA_ROUNDS = 50


@dataclass(frozen=True)
class ContinuationPolicy:
    """耗尽续跑（6.7.0）：叶子以 ``hit_round_limit`` 落地时**在原会话上补轮**，接着成果做，
    不起新会话（对比 RetryPolicy：那是「没跑好」的新会话重跑）。

    引擎在续跑前把叶子自己的剩余 todo 读出来拼进续命提示；``gate="todo_remaining"``（默认）
    要求叶子确有未完成 todo 才续（没账本=不知道从哪接，续了也是瞎跑）；``gate="always"``
    无条件续。全程受 run 预算钳制；journal 的 usage 含续跑轮。
    """

    max_continuations: int = 1
    extra_rounds: int = 8
    gate: str = "todo_remaining"  # todo_remaining | always


@dataclass(frozen=True)
class AgentNode:
    """Run a single sub-agent.

    ``spec`` is materialized into an :class:`AgentSpec`. ``input`` is a template
    (``{{var}}`` placeholders) for the user message sent to the sub-agent;
    ``inputs_from`` names earlier node ids whose output text is appended as
    context. ``output_schema`` (``{"name", "schema", "strict"?}``) makes the engine parse
    the sub-agent's final text into a structured payload that downstream
    ``items_from`` / ``branch.on`` references can read.
    """

    type: str
    id: str
    spec: AgentSpec
    input: str = "{{input}}"
    inputs_from: tuple[str, ...] = ()
    output_schema: dict[str, Any] | None = None
    #: 叶子级错误语义（design/64 §1）。容器节点的 ``on_error`` 管的是「兄弟分支要不要被取消」，
    #: 这三个管的是「这个叶子失败了怎么办」——两者正交。
    retry: RetryPolicy | None = None
    #: True = 本叶子失败不算 run 失败（下游仍会拿到一个**显式的失败说明**，不是空字符串——
    #: 空字符串会让下游模型以为上游「没意见」，进而在缺证据的情况下下结论）。
    continue_on_error: bool = False
    #: 所有 attempt 用尽后跑的替代节点；它成功则顶替本节点的结果供下游引用。
    #: 兜底节点自身不得再带 fallback（防递归），解析期拒绝。
    fallback: WorkflowNode | None = None
    #: 本叶子的产出文件（相对 run 工作区）。None = 由 host 的 FileIO 端口按 node_id 默认命名。
    output_file: str | None = None
    #: 耗尽续跑策略（None=关）。与 retry 正交：retry 管 failed/empty（新会话），
    #: continuation 管 hit_round_limit（原会话补轮）。
    continuation: ContinuationPolicy | None = None
    #: 条件表达式：``{"ref": "节点" 或 "节点.键", "op": eq|ne|in|truthy|falsy, "value": …}``。
    #: 不成立 → 这个节点记为 ``skipped``（不算失败、不跑叶子）。引用的节点必须在它之前做完（和 inputs_from 同一套校验）。
    when: dict[str, Any] | None = None


#: when.op 的取值
WHEN_OPS = ("eq", "ne", "in", "truthy", "falsy")


@dataclass(frozen=True)
class SequenceNode:
    type: str
    steps: tuple[WorkflowNode, ...]
    id: str | None = None


@dataclass(frozen=True)
class ParallelNode:
    type: str
    branches: tuple[WorkflowNode, ...]
    id: str | None = None
    max_concurrency: int = 5
    on_error: str = "halt"  # "halt" | "continue"
    concurrency_scope: str = "branch"  # branch | leaf (opt-in)


@dataclass(frozen=True)
class ForeachNode:
    """Map ``body`` over a runtime list.

    The list comes from ``items_from`` (``"node_id.key"`` into a prior agent's
    parsed payload) or a literal ``items`` list. Each element binds to the
    ``as`` variable, available as ``{{as}}`` inside ``body``.
    """

    type: str
    as_var: str
    body: WorkflowNode
    id: str | None = None
    items_from: str | None = None
    items: tuple[Any, ...] | None = None
    parallel: bool = True
    max_concurrency: int = 5
    on_error: str = "halt"


@dataclass(frozen=True)
class BranchNode:
    """Pick one child by a prior step's value (``on`` = ``"node_id.key"``)."""

    type: str
    on: str
    cases: dict[str, WorkflowNode]
    id: str | None = None
    default: WorkflowNode | None = None


@dataclass(frozen=True)
class LoopNode:
    """反复跑 ``body`` 直到 ``until`` 成立（例如：开发 → 审核 → 不过就修）。

    - ``until`` 和 AgentNode.when 同一套（``{ref, op, value}``），通常引用循环体里审核节点的结构化结果（``review.pass``）。
    - ``max_iterations``（1–10）到了还不成立：``on_exhausted="fail"`` 判失败，``"continue"`` 照常往下（结果里 converged=false）。
    - ``continue_nodes``：从第 2 轮起在**上一轮自己的会话**里接着做的节点（开发：它记得自己做过什么），收到上一轮
      ``until`` 引用的那个节点交回的意见；其余节点每轮新开会话（审核保持独立）。
    - 循环体里的节点 id 在循环之后也能引用（最后一轮的结果）；循环自己的 id 交 ``{converged, iterations, why, last}``。
    """

    type: str
    id: str
    body: WorkflowNode
    until: dict[str, Any]
    max_iterations: int = 3
    continue_nodes: tuple[str, ...] = ()
    on_exhausted: str = "fail"


#: 循环的轮数上限
MAX_LOOP_ITERATIONS = 10

WorkflowNode = AgentNode | SequenceNode | ParallelNode | ForeachNode | BranchNode | LoopNode

_NODE_TYPES = {"agent", "sequence", "parallel", "foreach", "branch", "loop"}
_ON_ERROR = {"halt", "continue"}


@dataclass(frozen=True)
class WorkflowBudget:
    """Optional shared token ceiling across all sub-agents of a run.

    ``stop_at_remaining_pct`` lets the engine stop *spawning new* steps once the
    pool is nearly exhausted (soft enforcement; in-flight steps finish).
    """

    max_tokens: int
    stop_at_remaining_pct: float = 0.0


@dataclass(frozen=True)
class WorkflowSpec:
    @classmethod
    def from_yaml(
        cls,
        text,
        *,
        args=None,
        load_file=None,
        read_workspace=None,
        output_mode="text",
        path=None,
    ):
        """Compile GHA-style YAML using optional ``power-loop[workflow]``.

        Readers are host-injected; compilation performs no filesystem/database IO.
        Null input defaults require an explicit value in ``args``.
        Optional ``path`` prunes the YAML graph to a validated executable subgraph.
        """
        from .yaml import compile_workflow_document
        return compile_workflow_document(
            text,
            args,
            load_file=load_file or (lambda _skill, _path: None),
            read_workspace=read_workspace,
            output_mode=output_mode,
            path=path,
        )

    name: str
    root: WorkflowNode
    input: str = ""
    budget: WorkflowBudget | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    #: 整个 run 的时限（秒，6.46）：到点停掉所有在跑的叶子、不再启动新节点，run 判 failed（错误里写明超时）。None = 不限。
    timeout_s: float | None = None

    # ── construction / validation ──────────────────────────────────────────

    @classmethod
    def from_json(cls, payload: str | dict[str, Any]) -> WorkflowSpec:
        """Build (and fully validate) a WorkflowSpec from JSON / a dict.

        Aggregates every problem and raises a single :class:`WorkflowSpecError`.
        """
        if isinstance(payload, str):
            try:
                data = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise WorkflowSpecError([f"JSON parse error: {exc}"]) from exc
        else:
            data = payload
        if not isinstance(data, dict):
            raise WorkflowSpecError(["payload must decode to an object"])

        problems: list[str] = []
        allowed = {"name", "root", "input", "budget", "metadata", "timeout_s"}
        unknown = set(data) - allowed
        if unknown:
            problems.append(f"unknown top-level key(s): {sorted(unknown)}")

        name = data.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append("'name' must be a non-empty string")
            name = "workflow"

        wf_input = data.get("input", "")
        if not isinstance(wf_input, str):
            problems.append("'input' must be a string")
            wf_input = ""

        budget = None
        if "budget" in data and data["budget"] is not None:
            budget = _parse_budget(data["budget"], problems)

        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            problems.append("'metadata' must be an object")
            metadata = {}

        timeout_s = data.get("timeout_s")
        if timeout_s is not None:
            if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 1 <= float(timeout_s) <= MAX_RUN_TIMEOUT_S:
                problems.append(f"'timeout_s' must be a number of seconds in [1, {MAX_RUN_TIMEOUT_S}]")
                timeout_s = None
            else:
                timeout_s = float(timeout_s)

        root = None
        if "root" not in data:
            problems.append("missing required key 'root'")
        else:
            # EVERY node id (agent + every container's id) shares one
            # _results/journal/replay namespace, so they MUST be globally unique —
            # a foreach-aggregate id colliding with an agent id silently corrupts
            # data flow and diverges replay (C5).
            all_ids: list[str] = []
            _collect_all_ids(data["root"], all_ids)
            dupes = sorted({i for i in all_ids if all_ids.count(i) > 1})
            if dupes:
                problems.append(
                    f"duplicate node id(s): {dupes} — every node id (agent and container) "
                    f"must be unique across the workflow"
                )
            # Valid reference targets: agent ids + foreach aggregate ids, excluding
            # anything inside a foreach body (mirrors resume.replayable_node_ids).
            referenceable_ids: set[str] = set()
            _collect_referenceable_ids(data["root"], referenceable_ids, in_body=False)
            # Ids living inside a foreach body are not individually referenceable on
            # resume (C4); collect them so a reference targeting one gets a precise error.
            body_ids: set[str] = set()
            _collect_foreach_body_ids(data["root"], body_ids, in_body=False)
            root = _parse_node(data["root"], "root", problems, referenceable_ids, body_ids)
            # Beyond id-existence: a reference must target a node guaranteed to have COMPLETED
            # before the referencing node runs on the same execution path (M-workflow-engine-4).
            # Forward refs, parallel-sibling refs, and cross-branch-case refs pass existence but
            # fail/silently-drop at runtime. Only meaningful when the tree parsed.
            if root is not None:
                _reach_pass(root, set(), referenceable_ids, problems, "root")

        if problems:
            raise WorkflowSpecError(problems)

        assert root is not None  # guaranteed when no problems
        return cls(name=name, root=root, input=wf_input, budget=budget, metadata=dict(metadata), timeout_s=timeout_s)

    # ── serialization (round-trips through from_json) ───────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize back to the JSON shape ``from_json`` accepts.

        Used to persist the spec in a run's journal so a workflow can be resumed
        across a process restart without the caller re-supplying it. The result
        round-trips: ``WorkflowSpec.from_json(spec.to_dict())`` rebuilds an
        equivalent spec.
        """
        out: dict[str, Any] = {"name": self.name, "root": _node_to_dict(self.root)}
        if self.input:
            out["input"] = self.input
        if self.budget is not None:
            out["budget"] = {
                "max_tokens": self.budget.max_tokens,
                "stop_at_remaining_pct": self.budget.stop_at_remaining_pct,
            }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        if self.timeout_s is not None:
            out["timeout_s"] = self.timeout_s
        return out


# ── serialization helpers ───────────────────────────────────────────────────


def _agent_spec_to_dict(spec: AgentSpec) -> dict[str, Any]:
    """The declared AgentSpec fields, as a dict from_json round-trips."""
    from dataclasses import asdict

    return asdict(spec)


def _node_to_dict(node: WorkflowNode) -> dict[str, Any]:
    if isinstance(node, AgentNode):
        out: dict[str, Any] = {
            "type": "agent",
            "id": node.id,
            "spec": _agent_spec_to_dict(node.spec),
        }
        if node.input != "{{input}}":
            out["input"] = node.input
        if node.inputs_from:
            out["inputs_from"] = list(node.inputs_from)
        if node.output_schema is not None:
            out["output_schema"] = node.output_schema
        # 🔴 resume 从 journal 里的 to_dict() 重建 spec：这几个字段不序列化，
        # 恢复后的 run 就会悄悄丢掉重试/兜底/产出文件配置。
        if node.retry is not None:
            out["retry"] = {
                "max_attempts": node.retry.max_attempts,
                "on": list(node.retry.on),
                "backoff_s": node.retry.backoff_s,
                "backoff_factor": node.retry.backoff_factor,
            }
        if node.continue_on_error:
            out["continue_on_error"] = True
        if node.fallback is not None:
            out["fallback"] = _node_to_dict(node.fallback)
        if node.output_file is not None:
            out["output_file"] = node.output_file
        if node.continuation is not None:
            out["continuation"] = {
                "max_continuations": node.continuation.max_continuations,
                "extra_rounds": node.continuation.extra_rounds,
                "gate": node.continuation.gate,
            }
        if node.when is not None:
            out["when"] = dict(node.when)
        return out
    if isinstance(node, LoopNode):
        out = {"type": "loop", "id": node.id, "body": _node_to_dict(node.body), "until": dict(node.until),
               "max_iterations": node.max_iterations}
        if node.continue_nodes:
            out["continue_nodes"] = list(node.continue_nodes)
        if node.on_exhausted != "fail":
            out["on_exhausted"] = node.on_exhausted
        return out
    if isinstance(node, SequenceNode):
        out = {"type": "sequence", "steps": [_node_to_dict(s) for s in node.steps]}
        if node.id is not None:
            out["id"] = node.id
        return out
    if isinstance(node, ParallelNode):
        out = {
            "type": "parallel",
            "branches": [_node_to_dict(b) for b in node.branches],
            "concurrency_scope": node.concurrency_scope,
            "max_concurrency": node.max_concurrency,
            "on_error": node.on_error,
        }
        if node.id is not None:
            out["id"] = node.id
        return out
    if isinstance(node, ForeachNode):
        out = {
            "type": "foreach",
            "as": node.as_var,
            "body": _node_to_dict(node.body),
            "parallel": node.parallel,
            "max_concurrency": node.max_concurrency,
            "on_error": node.on_error,
        }
        if node.id is not None:
            out["id"] = node.id
        if node.items_from is not None:
            out["items_from"] = node.items_from
        if node.items is not None:
            out["items"] = list(node.items)
        return out
    if isinstance(node, BranchNode):
        out = {
            "type": "branch",
            "on": node.on,
            "cases": {k: _node_to_dict(v) for k, v in node.cases.items()},
        }
        if node.id is not None:
            out["id"] = node.id
        if node.default is not None:
            out["default"] = _node_to_dict(node.default)
        return out
    raise TypeError(f"cannot serialize node of type {type(node).__name__}")


# ── parsing helpers ─────────────────────────────────────────────────────────


def _parse_budget(data: Any, problems: list[str]) -> WorkflowBudget | None:
    if not isinstance(data, dict):
        problems.append("'budget' must be an object")
        return None
    unknown = set(data) - {"max_tokens", "stop_at_remaining_pct"}
    if unknown:
        problems.append(f"'budget' has unknown key(s): {sorted(unknown)}")
    mt = data.get("max_tokens")
    if not isinstance(mt, int) or isinstance(mt, bool) or mt <= 0:
        problems.append("'budget.max_tokens' must be a positive integer")
        return None
    pct = data.get("stop_at_remaining_pct", 0.0)
    if not isinstance(pct, (int, float)) or isinstance(pct, bool) or not 0.0 <= float(pct) <= 100.0:
        problems.append("'budget.stop_at_remaining_pct' must be a number in [0, 100]")
        pct = 0.0
    return WorkflowBudget(max_tokens=int(mt), stop_at_remaining_pct=float(pct))


def _collect_referenceable_ids(data: Any, out: set[str], *, in_body: bool) -> None:
    """Pre-walk the (raw) tree gathering the ids a ``inputs_from`` / ``items_from`` /
    ``branch.on`` reference may legitimately target: agent ids and foreach *aggregate*
    ids, EXCLUDING anything inside a foreach body. Mirrors
    :func:`resume.replayable_node_ids` (the ids whose result lands in ``_results`` and
    is replayed on resume) so the validator accepts exactly what the engine can
    resolve — including referencing a top-level foreach aggregate, not just agents."""
    if not isinstance(data, dict):
        return
    ntype = data.get("type")
    nid = data.get("id")
    if not in_body and isinstance(nid, str) and nid.strip() and ntype in ("agent", "foreach", "loop"):
        out.add(nid)
    for key in ("steps", "branches"):
        for child in data.get(key) or []:
            _collect_referenceable_ids(child, out, in_body=in_body)
    if isinstance(data.get("body"), dict):
        _collect_referenceable_ids(data["body"], out, in_body=in_body or ntype == "foreach")
    if isinstance(data.get("fallback"), dict):
        _collect_referenceable_ids(data["fallback"], out, in_body=in_body)
    if isinstance(data.get("default"), dict):
        _collect_referenceable_ids(data["default"], out, in_body=in_body)
    for child in (data.get("cases") or {}).values():
        _collect_referenceable_ids(child, out, in_body=in_body)


def _collect_all_ids(data: Any, out: list[str]) -> None:
    """Pre-walk the (raw) tree gathering EVERY node ``id`` — agent and container
    alike — with duplicates. A foreach *aggregate* id, an agent id, and a
    sequence/parallel/branch id all share one ``_results``/journal/replay namespace,
    so a collision between any two (e.g. a foreach id equal to an agent id) silently
    corrupts data flow and resume (C5). Used to enforce GLOBAL id uniqueness."""
    if not isinstance(data, dict):
        return
    nid = data.get("id")
    if isinstance(nid, str) and nid.strip():
        out.append(nid)
    for key in ("steps", "branches"):
        for child in data.get(key) or []:
            _collect_all_ids(child, out)
    if isinstance(data.get("body"), dict):
        _collect_all_ids(data["body"], out)
    if isinstance(data.get("fallback"), dict):
        _collect_all_ids(data["fallback"], out)
    if isinstance(data.get("default"), dict):
        _collect_all_ids(data["default"], out)
    for child in (data.get("cases") or {}).values():
        _collect_all_ids(child, out)


def _collect_foreach_body_ids(data: Any, out: set[str], *, in_body: bool) -> None:
    """Pre-walk the (raw) tree gathering ids that live INSIDE a foreach body — every
    agent id and every nested-foreach aggregate id reachable through a foreach body.

    These ids are not individually addressable on resume: a foreach is replayed
    atomically via its aggregate, so a body node's journaled result is never put
    back in ``_results`` (mirrors :func:`resume.replayable_node_ids`'s
    ``in_foreach_body`` walk). Any ``inputs_from`` / ``items_from`` / ``branch.on``
    that targets one of these works on attempt 1 but raises on resume (C4), so the
    validator must reject such references."""
    if not isinstance(data, dict):
        return
    ntype = data.get("type")
    nid = data.get("id")
    if in_body and isinstance(nid, str) and nid.strip() and ntype in ("agent", "foreach"):
        out.add(nid)
    for key in ("steps", "branches"):
        for child in data.get(key) or []:
            _collect_foreach_body_ids(child, out, in_body=in_body)
    if isinstance(data.get("body"), dict):
        # Descending through a foreach's body flips (and keeps) in_body True.
        _collect_foreach_body_ids(data["body"], out, in_body=in_body or ntype == "foreach")
    if isinstance(data.get("fallback"), dict):
        _collect_foreach_body_ids(data["fallback"], out, in_body=in_body)
    if isinstance(data.get("default"), dict):
        _collect_foreach_body_ids(data["default"], out, in_body=in_body)
    for child in (data.get("cases") or {}).values():
        _collect_foreach_body_ids(child, out, in_body=in_body)


def _check_not_body_ref(
    ref: str, path: str, what: str, body_ids: set[str], problems: list[str]
) -> bool:
    """Reject a reference whose target node lives inside a foreach body (C4). Returns
    True if it flagged a problem (so callers can skip the unknown-ref check)."""
    target = _ref_target(ref)
    if target in body_ids:
        problems.append(
            f"{path}: '{what}' references '{target}', which is a node inside a foreach "
            f"body — foreach-body nodes are not individually addressable (their id is "
            f"shared across iterations and not replayed on resume); reference the "
            f"foreach's aggregate id instead"
        )
        return True
    return False


def _ref_target(ref: str) -> str:
    """``"plan.subtopics"`` -> ``"plan"`` (the node id portion)."""
    return ref.split(".", 1)[0]


def _reach_pass(
    node: WorkflowNode, available: set[str], refset: set[str], problems: list[str], path: str
) -> set[str]:
    """Reachability/ordering check (M-workflow-engine-4). Validate that every reference in ``node``
    targets a referenceable id that is guaranteed COMPLETED before ``node`` runs, given ``available``
    (the ids that complete earlier on this execution path). Returns the set of ids ``node`` makes
    guaranteed-available to nodes that run strictly AFTER it.

    Only refs whose target is a real referenceable id (``refset``) are ordering-checked here;
    unknown ids / foreach-body ids are reported by the existing existence/body-scope checks, so
    guarding on ``refset`` avoids double-reporting.

    Execution-order semantics (mirrors the engine):
    - sequence: steps run in order → each step sees the prior steps' outputs.
    - parallel: branches run concurrently → a branch can't see a sibling; after the parallel all
      branch outputs are available downstream.
    - branch: exactly one case runs (runtime-chosen) → cases can't see each other AND nothing a case
      produces is guaranteed available downstream.
    - foreach: the body runs isolated per item (its ids aren't externally referenceable); the
      foreach's own aggregate id becomes available afterward.
    """
    def _need(ref: str, where: str) -> None:
        target = _ref_target(ref)
        if target in refset and target not in available:
            problems.append(
                f"{where} references '{target}', which is not guaranteed to have completed before "
                f"this node runs — it appears later in execution order, or in a parallel sibling / "
                f"another branch case. Reference only ids that complete earlier on the same path."
            )

    if isinstance(node, AgentNode):
        for ref in node.inputs_from or ():
            _need(ref, f"{path}: inputs_from")
        if node.when:
            _need(str(node.when.get("ref") or ""), f"{path}: when")
        if node.fallback is not None:
            _reach_pass(node.fallback, set(available), refset, problems, f"{path}.fallback")
        return {node.id} if node.id else set()
    if isinstance(node, SequenceNode):
        avail = set(available)
        for i, step in enumerate(node.steps):
            avail |= _reach_pass(step, avail, refset, problems, f"{path}.steps[{i}]")
        return avail - available
    if isinstance(node, ParallelNode):
        produced: set[str] = set()
        for i, branch in enumerate(node.branches):
            produced |= _reach_pass(branch, set(available), refset, problems, f"{path}.branches[{i}]")
        return produced
    if isinstance(node, BranchNode):
        _need(node.on, f"{path}: on")
        for key, case in node.cases.items():
            _reach_pass(case, set(available), refset, problems, f"{path}.cases[{key!r}]")
        if node.default is not None:
            _reach_pass(node.default, set(available), refset, problems, f"{path}.default")
        return set()  # only one case runs → nothing it produces is guaranteed available downstream
    if isinstance(node, ForeachNode):
        if node.items_from:
            _need(node.items_from, f"{path}: items_from")
        # body 每次迭代自成一体：体内可以引用体内先跑完的节点，体外看不到体内
        _reach_pass(node.body, set(available), refset | _local_ids(node.body), problems, f"{path}.body")
        return {node.id} if node.id else set()
    if isinstance(node, LoopNode):
        # 循环体至少跑一轮：它产出的 id 在 until 判断时和循环之后都可用
        produced = _reach_pass(node.body, set(available), refset, problems, f"{path}.body")
        target = _ref_target(str(node.until.get("ref") or ""))
        if target in refset and target not in available and target not in produced:
            problems.append(f"{path}: until references '{target}', which is neither in the loop body nor completed before it")
        return produced | {node.id}
    return set()


def _local_ids(node: WorkflowNode) -> set[str]:
    """一个（已解析的）子树里能被同层引用的 id：agent / foreach 聚合 / loop，不进更里层 foreach 的体。"""
    out: set[str] = set()
    if isinstance(node, AgentNode):
        if node.id:
            out.add(node.id)
        if node.fallback is not None:
            out |= _local_ids(node.fallback)
        return out
    if isinstance(node, ForeachNode):
        return {node.id} if node.id else out
    if isinstance(node, LoopNode):
        out.add(node.id)
        return out | _local_ids(node.body)
    for child in (getattr(node, "steps", None) or getattr(node, "branches", None) or ()):
        out |= _local_ids(child)
    if isinstance(node, BranchNode):
        for c in node.cases.values():
            out |= _local_ids(c)
        if node.default is not None:
            out |= _local_ids(node.default)
    return out


def _parse_node(
    data: Any, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> WorkflowNode | None:
    if not isinstance(data, dict):
        problems.append(f"{path}: node must be an object")
        return None
    ntype = data.get("type")
    if ntype not in _NODE_TYPES:
        problems.append(
            f"{path}: 'type' must be one of {sorted(_NODE_TYPES)} (got {ntype!r})"
        )
        return None

    if ntype == "agent":
        return _parse_agent(data, path, problems, ids, body_ids)
    if ntype == "sequence":
        return _parse_sequence(data, path, problems, ids, body_ids)
    if ntype == "parallel":
        return _parse_parallel(data, path, problems, ids, body_ids)
    if ntype == "foreach":
        return _parse_foreach(data, path, problems, ids, body_ids)
    if ntype == "branch":
        return _parse_branch(data, path, problems, ids, body_ids)
    if ntype == "loop":
        return _parse_loop(data, path, problems, ids, body_ids)
    return None  # unreachable


def _check_unknown(data: dict, allowed: set[str], path: str, problems: list[str]) -> None:
    unknown = set(data) - allowed
    if unknown:
        problems.append(f"{path}: unknown key(s): {sorted(unknown)}")


def _parse_agent(
    data: dict, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> AgentNode | None:
    _check_unknown(
        data,
        {"type", "id", "spec", "input", "inputs_from", "output_schema",
         "retry", "continue_on_error", "fallback", "output_file", "continuation", "when"},
        path, problems,
    )
    node_id = data.get("id")
    if not isinstance(node_id, str) or not node_id.strip():
        problems.append(f"{path}: agent node requires a non-empty string 'id'")
        node_id = node_id if isinstance(node_id, str) else "?"

    spec_obj: AgentSpec | None = None
    if "spec" not in data:
        problems.append(f"{path}: agent node requires 'spec'")
    else:
        try:
            spec_obj = AgentSpec.from_json(data["spec"])
        except (AgentSpecError, TypeError, ValueError) as exc:
            # AgentSpec.from_json raises TypeError when a required field
            # (name / system_prompt) is missing; fold it into our aggregate.
            problems.append(f"{path}.spec: {exc}")

    inp = data.get("input", "{{input}}")
    if not isinstance(inp, str):
        problems.append(f"{path}: 'input' must be a string template")
        inp = "{{input}}"

    inputs_from = data.get("inputs_from", [])
    if not (isinstance(inputs_from, list) and all(isinstance(x, str) for x in inputs_from)):
        problems.append(f"{path}: 'inputs_from' must be a list[str]")
        inputs_from = []
    else:
        for ref in inputs_from:
            # Existence check mirrors items_from/branch.on (3.16.1): an unknown
            # ref used to pass validation and be SILENTLY DROPPED at runtime
            # (the engine only appends refs present in _results) — the node ran
            # with missing context and nobody was told.
            if (
                not _check_not_body_ref(ref, path, "inputs_from", body_ids, problems)
                and _ref_target(ref) not in ids
            ):
                problems.append(
                    f"{path}: 'inputs_from' references unknown node "
                    f"'{_ref_target(ref)}' (known: {sorted(ids)})"
                )

    out_schema = data.get("output_schema")
    if out_schema is not None:
        # Validate the {name, schema} shape, not just object-ness (workflow-engine-5): a malformed
        # output_schema otherwise passes parse and only blows up at runtime (structured output +
        # downstream `.key` references). Mirrors the strict-schema philosophy used elsewhere.
        if not isinstance(out_schema, dict):
            problems.append(f"{path}: 'output_schema' must be an object {{name, schema}}")
            out_schema = None
        else:
            # strict (optional bool, default true): false for schemas that don't follow strict-mode
            # rules (e.g. written by an LLM) — a native json_schema provider 400s on those.
            extra = set(out_schema) - {"name", "schema", "strict"}
            name_val = out_schema.get("name")
            schema_val = out_schema.get("schema")
            if not isinstance(name_val, str) or not name_val.strip():
                problems.append(f"{path}: output_schema.name must be a non-empty string")
            if not isinstance(schema_val, dict):
                problems.append(f"{path}: output_schema.schema must be an object")
            if not isinstance(out_schema.get("strict", True), bool):
                problems.append(f"{path}: output_schema.strict must be true or false")
            if extra:
                problems.append(f"{path}: output_schema has unknown key(s): {sorted(extra)}")

    retry = _parse_retry(data.get("retry"), path, problems)
    continuation = _parse_continuation(data.get("continuation"), path, problems)
    when = _parse_when(data.get("when"), path, problems, ids, body_ids)

    cont = data.get("continue_on_error", False)
    if not isinstance(cont, bool):
        problems.append(f"{path}: 'continue_on_error' must be a boolean")
        cont = False

    out_file = data.get("output_file")
    if out_file is not None and (not isinstance(out_file, str) or not out_file.strip()):
        problems.append(f"{path}: 'output_file' must be a non-empty string")
        out_file = None

    fallback = None
    if data.get("fallback") is not None:
        fb_raw = data["fallback"]
        if isinstance(fb_raw, dict) and isinstance(fb_raw.get("fallback"), dict):
            # 兜底的兜底 = 一条没人能推理的失败链;拒绝而不是默默展开(strict-schema 同款立场)。
            problems.append(f"{path}.fallback: a fallback node must not declare its own 'fallback'")
        else:
            fallback = _parse_node(fb_raw, f"{path}.fallback", problems, ids, body_ids)

    if spec_obj is None:
        return None
    return AgentNode(
        type="agent",
        id=node_id,
        spec=spec_obj,
        input=inp,
        inputs_from=tuple(inputs_from),
        output_schema=out_schema,
        retry=retry,
        continuation=continuation,
        continue_on_error=cont,
        fallback=fallback,
        output_file=out_file,
        when=when,
    )


def _parse_when(raw: Any, path: str, problems: list[str], ids: set[str], body_ids: set[str]) -> dict[str, Any] | None:
    """``when: {ref, op?, value?}``：op 缺省 truthy；eq / ne / in 要 value（in 的 value 是列表）。"""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        problems.append(f"{path}: 'when' must be an object {{ref, op?, value?}}")
        return None
    extra = set(raw) - {"ref", "op", "value"}
    if extra:
        problems.append(f"{path}.when: unknown key(s): {sorted(extra)}")
    ref = raw.get("ref")
    if not isinstance(ref, str) or not ref.strip():
        problems.append(f"{path}.when: 'ref' must be a node id or 'node.key'")
        return None
    if not _check_not_body_ref(ref, path, "when", body_ids, problems) and _ref_target(ref) not in ids:
        problems.append(f"{path}.when: references unknown node '{_ref_target(ref)}' (known: {sorted(ids)})")
    op = raw.get("op", "truthy")
    if op not in WHEN_OPS:
        problems.append(f"{path}.when: 'op' must be one of {list(WHEN_OPS)}")
        return None
    if op in ("eq", "ne", "in") and "value" not in raw:
        problems.append(f"{path}.when: op '{op}' needs 'value'")
        return None
    if op == "in" and not isinstance(raw.get("value"), list):
        problems.append(f"{path}.when: op 'in' needs a list 'value'")
        return None
    out: dict[str, Any] = {"ref": ref, "op": op}
    if "value" in raw:
        out["value"] = raw["value"]
    return out


def _parse_continuation(raw: Any, path: str, problems: list[str]) -> ContinuationPolicy | None:
    """``continuation: {max_continuations?, extra_rounds?, gate?}`` → 策略；键名蛇形。"""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        problems.append(f"{path}: 'continuation' must be an object "
                        "{max_continuations?, extra_rounds?, gate?}")
        return None
    extra = set(raw) - {"max_continuations", "extra_rounds", "gate"}
    if extra:
        problems.append(f"{path}.continuation: unknown key(s): {sorted(extra)}")
        return None
    n = raw.get("max_continuations", 1)
    if not isinstance(n, int) or n < 1 or n > _MAX_CONTINUATIONS_CAP:
        problems.append(f"{path}.continuation: 'max_continuations' must be 1..{_MAX_CONTINUATIONS_CAP}")
        return None
    r = raw.get("extra_rounds", 8)
    if not isinstance(r, int) or r < 1 or r > _MAX_EXTRA_ROUNDS:
        problems.append(f"{path}.continuation: 'extra_rounds' must be 1..{_MAX_EXTRA_ROUNDS}")
        return None
    gate = str(raw.get("gate", "todo_remaining"))
    if gate not in ("todo_remaining", "always"):
        problems.append(f"{path}.continuation: 'gate' must be todo_remaining or always")
        return None
    return ContinuationPolicy(max_continuations=n, extra_rounds=r, gate=gate)


def _parse_retry(raw: Any, path: str, problems: list[str]) -> RetryPolicy | None:
    """``{"max_attempts": 3, "on": ["failed"], "backoff_s": 2}`` → RetryPolicy。"""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        problems.append(f"{path}: 'retry' must be an object {{max_attempts, on?, backoff_s?}}")
        return None
    extra = set(raw) - {"max_attempts", "on", "backoff_s", "backoff_factor"}
    if extra:
        problems.append(f"{path}.retry: unknown key(s): {sorted(extra)}")
    attempts = raw.get("max_attempts", 1)
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        problems.append(f"{path}.retry: 'max_attempts' must be an integer >= 1")
        attempts = 1
    elif attempts > _MAX_ATTEMPTS_CAP:
        # 重试烧的是真钱(每次都是一整个叶子 run);无上限的 max_attempts 是个跑飞的入口。
        problems.append(
            f"{path}.retry: 'max_attempts' is capped at {_MAX_ATTEMPTS_CAP} (got {attempts})"
        )
        attempts = _MAX_ATTEMPTS_CAP
    on_raw = raw.get("on", ["failed", "empty"])
    if isinstance(on_raw, str):
        on_raw = [on_raw]
    if not isinstance(on_raw, list) or not all(isinstance(x, str) for x in on_raw):
        problems.append(f"{path}.retry: 'on' must be a list of {sorted(RETRY_TRIGGERS)}")
        on_raw = ["failed", "empty"]
    unknown = [x for x in on_raw if x not in RETRY_TRIGGERS]
    if unknown:
        problems.append(
            f"{path}.retry: unknown trigger(s) {unknown}; allowed: {sorted(RETRY_TRIGGERS)}"
        )
        on_raw = [x for x in on_raw if x in RETRY_TRIGGERS]
    backoff = raw.get("backoff_s", 0.0)
    if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or backoff < 0:
        problems.append(f"{path}.retry: 'backoff_s' must be a number >= 0")
        backoff = 0.0
    factor = raw.get("backoff_factor", 1.0)
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or factor < 1.0:
        problems.append(f"{path}.retry: 'backoff_factor' must be a number >= 1.0 (1.0 = fixed delay)")
        factor = 1.0
    elif factor > _MAX_BACKOFF_FACTOR:
        problems.append(f"{path}.retry: 'backoff_factor' is capped at {_MAX_BACKOFF_FACTOR}")
        factor = _MAX_BACKOFF_FACTOR
    return RetryPolicy(
        max_attempts=attempts, on=tuple(on_raw), backoff_s=float(backoff),
        backoff_factor=float(factor),
    )


def _parse_sequence(
    data: dict, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> SequenceNode | None:
    _check_unknown(data, {"type", "id", "steps"}, path, problems)
    steps_raw = data.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        problems.append(f"{path}: 'steps' must be a non-empty list")
        return None
    steps = [
        _parse_node(s, f"{path}.steps[{i}]", problems, ids, body_ids)
        for i, s in enumerate(steps_raw)
    ]
    if any(s is None for s in steps):
        return None
    return SequenceNode(type="sequence", id=data.get("id"), steps=tuple(s for s in steps if s))


def _parse_parallel(
    data: dict, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> ParallelNode | None:
    _check_unknown(data, {"type", "id", "branches", "max_concurrency", "on_error", "concurrency_scope"}, path, problems)
    scope = data.get("concurrency_scope", "branch")
    if scope not in ("branch", "leaf"):
        problems.append(f"{path}.concurrency_scope must be branch or leaf")
    branches_raw = data.get("branches")
    if not isinstance(branches_raw, list) or not branches_raw:
        problems.append(f"{path}: 'branches' must be a non-empty list")
        return None
    mc = _int_ge1(
        data.get("max_concurrency", 5), f"{path}.max_concurrency", problems, hi=MAX_FANOUT_CONCURRENCY
    )
    on_err = _on_error(data.get("on_error", "halt"), path, problems)
    branches = [
        _parse_node(b, f"{path}.branches[{i}]", problems, ids, body_ids)
        for i, b in enumerate(branches_raw)
    ]
    if any(b is None for b in branches):
        return None
    return ParallelNode(
        type="parallel",
        id=data.get("id"),
        branches=tuple(b for b in branches if b),
        max_concurrency=mc,
        concurrency_scope=scope,
        on_error=on_err,
    )


def _agent_ids_raw(data: Any, out: list[str]) -> None:
    if not isinstance(data, dict):
        return
    if data.get("type") == "agent" and isinstance(data.get("id"), str):
        out.append(data["id"])
    for key in ("steps", "branches"):
        for child in data.get(key) or []:
            _agent_ids_raw(child, out)
    if isinstance(data.get("body"), dict):
        _agent_ids_raw(data["body"], out)
    for child in (data.get("cases") or {}).values():
        _agent_ids_raw(child, out)
    if isinstance(data.get("default"), dict):
        _agent_ids_raw(data["default"], out)


def _parse_loop(
    data: dict, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> LoopNode | None:
    _check_unknown(data, {"type", "id", "body", "until", "max_iterations", "continue_nodes", "on_exhausted"}, path, problems)
    lid = data.get("id")
    if not isinstance(lid, str) or not lid.strip():
        problems.append(f"{path}: loop requires a non-empty string 'id'")
        lid = "loop"
    inner: list[str] = []
    _agent_ids_raw(data.get("body"), inner)
    until = _parse_when(data.get("until"), f"{path}", problems, ids, body_ids) if data.get("until") is not None else None
    if until is None:
        problems.append(f"{path}: loop requires 'until' {{ref, op?, value?}}（通常引用循环体里审核节点的结构化结果）")
    mi = _int_ge1(data.get("max_iterations", 3), f"{path}.max_iterations", problems, hi=MAX_LOOP_ITERATIONS)
    cn = data.get("continue_nodes", [])
    if not (isinstance(cn, list) and all(isinstance(x, str) for x in cn)):
        problems.append(f"{path}: 'continue_nodes' must be a list of agent ids inside the body")
        cn = []
    for x in cn:
        if x not in inner:
            problems.append(f"{path}: continue_nodes '{x}' is not an agent inside this loop's body (have: {inner})")
    oe = data.get("on_exhausted", "fail")
    if oe not in ("fail", "continue"):
        problems.append(f"{path}: 'on_exhausted' must be 'fail' or 'continue'")
        oe = "fail"
    body = None
    if "body" not in data:
        problems.append(f"{path}: loop requires 'body'")
    else:
        body = _parse_node(data["body"], f"{path}.body", problems, ids, body_ids)
    if body is None or until is None:
        return None
    return LoopNode(type="loop", id=lid, body=body, until=until, max_iterations=mi,
                    continue_nodes=tuple(cn), on_exhausted=oe)


def _parse_foreach(
    data: dict, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> ForeachNode | None:
    _check_unknown(
        data,
        {"type", "id", "items_from", "items", "as", "body", "parallel", "max_concurrency", "on_error"},
        path,
        problems,
    )
    as_var = data.get("as")
    if not isinstance(as_var, str) or not as_var.strip():
        problems.append(f"{path}: foreach requires a non-empty string 'as'")
        as_var = "item"
    elif not _IDENTIFIER_RE.match(as_var):
        # The engine binds child_env[as_var]=item, but _render only substitutes {{name}} where
        # name matches the identifier grammar. An 'as' like "my var" / "1x" / "x-y" would never be
        # substituted into the body — silent per-iteration input corruption (M-workflow-engine-3).
        problems.append(
            f"{path}: foreach 'as' must be a valid identifier (letters/digits/_, not starting "
            f"with a digit) to be usable as {{{{{as_var}}}}} (got {as_var!r})"
        )
        as_var = "item"

    items_from = data.get("items_from")
    items = data.get("items")
    if items_from is None and items is None:
        problems.append(f"{path}: foreach requires either 'items_from' or 'items'")
    if items_from is not None and items is not None:
        problems.append(f"{path}: foreach cannot have both 'items_from' and 'items'")
    if items_from is not None:
        if not isinstance(items_from, str):
            problems.append(f"{path}: 'items_from' must be a string 'node_id.key'")
        elif (
            not _check_not_body_ref(items_from, path, "items_from", body_ids, problems)
            and _ref_target(items_from) not in ids
        ):
            problems.append(
                f"{path}: 'items_from' references unknown node "
                f"'{_ref_target(items_from)}' (known: {sorted(ids)})"
            )
    if items is not None and not isinstance(items, list):
        problems.append(f"{path}: 'items' must be a list")
        items = None
    if isinstance(items, list) and len(items) > MAX_FOREACH_ITEMS:
        problems.append(
            f"{path}: 'items' has {len(items)} entries (max {MAX_FOREACH_ITEMS})"
        )
        items = items[:MAX_FOREACH_ITEMS]

    mc = _int_ge1(
        data.get("max_concurrency", 5), f"{path}.max_concurrency", problems, hi=MAX_FANOUT_CONCURRENCY
    )
    par = data.get("parallel", True)
    if not isinstance(par, bool):
        problems.append(f"{path}: 'parallel' must be a boolean")
        par = True
    on_err = _on_error(data.get("on_error", "halt"), path, problems)

    body = None
    if "body" not in data:
        problems.append(f"{path}: foreach requires 'body'")
    else:
        # 体内的节点可以引用同一个体里的节点（6.46.1：每次迭代有自己的结果表，引擎按迭代取值，不会串）；
        # 体外仍然只能引用 foreach 的聚合 id。更里一层 foreach 的体照旧不对这一层开放。
        local: set[str] = set()
        _collect_referenceable_ids(data["body"], local, in_body=False)
        body = _parse_node(data["body"], f"{path}.body", problems, ids | local, body_ids - local)
    if body is None:
        return None
    return ForeachNode(
        type="foreach",
        id=data.get("id"),
        as_var=as_var,
        items_from=items_from if isinstance(items_from, str) else None,
        items=tuple(items) if isinstance(items, list) else None,
        body=body,
        parallel=par,
        max_concurrency=mc,
        on_error=on_err,
    )


def _parse_branch(
    data: dict, path: str, problems: list[str], ids: set[str], body_ids: set[str]
) -> BranchNode | None:
    _check_unknown(data, {"type", "id", "on", "cases", "default"}, path, problems)
    on = data.get("on")
    if not isinstance(on, str) or not on.strip():
        problems.append(f"{path}: branch requires a non-empty string 'on' ('node_id.key')")
        on = "?"
    elif (
        not _check_not_body_ref(on, path, "on", body_ids, problems)
        and _ref_target(on) not in ids
    ):
        problems.append(
            f"{path}: 'on' references unknown node '{_ref_target(on)}' (known: {sorted(ids)})"
        )
    cases_raw = data.get("cases")
    cases: dict[str, WorkflowNode] = {}
    if not isinstance(cases_raw, dict) or not cases_raw:
        problems.append(f"{path}: branch requires a non-empty 'cases' object")
    else:
        for key, child in cases_raw.items():
            parsed = _parse_node(child, f"{path}.cases[{key!r}]", problems, ids, body_ids)
            if parsed is not None:
                cases[str(key)] = parsed
    default = None
    if data.get("default") is not None:
        default = _parse_node(data["default"], f"{path}.default", problems, ids, body_ids)
    if not cases:
        return None
    return BranchNode(type="branch", id=data.get("id"), on=on, cases=cases, default=default)


#: Fanout safety caps (H3 — BUG_REVIEW_3.4). ``create_workflow`` is an LLM-facing tool, so a spec
#: is model-authored (possibly hallucinated/adversarial). Without ceilings, a foreach/parallel can
#: explode into millions of sub-agent sessions + real LLM calls. These bound the STATIC spec; the
#: engine additionally enforces a runtime leaf ceiling for dynamic ``items_from`` and nested fanout.
MAX_FANOUT_CONCURRENCY = 64
MAX_FOREACH_ITEMS = 4096


def _int_ge1(value: Any, path: str, problems: list[str], *, hi: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        problems.append(f"{path} must be an integer >= 1 (got {value!r})")
        return 1
    if hi is not None and value > hi:
        problems.append(f"{path} must be <= {hi} (got {value!r})")
        return hi
    return value


def _on_error(value: Any, path: str, problems: list[str]) -> str:
    if value not in _ON_ERROR:
        problems.append(f"{path}: 'on_error' must be one of {sorted(_ON_ERROR)} (got {value!r})")
        return "halt"
    return value
