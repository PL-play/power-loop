"""Declarative workflows with independently owned drivers and nodes."""

from .api import Workflow, create_workflow
from .engine import Executor, NodeRequest, WorkflowEngine, WorkflowFileIO, WorkflowRunError, in_workflow
from .result import AgentResult, SharedBudget, WorkflowResult
from .runner import WorkflowRunHandle, resume_run
from .spec import (
    AgentNode,
    BranchNode,
    ContinuationPolicy,
    ForeachNode,
    LoopNode,
    ParallelNode,
    RetryPolicy,
    SequenceNode,
    WorkflowBudget,
    WorkflowNode,
    WorkflowSpec,
    WorkflowSpecError,
)
from .tool import register_workflow_tools

__all__ = [
    "Workflow",
    "create_workflow",
    "Executor",
    "NodeRequest",
    "WorkflowEngine",
    "WorkflowFileIO",
    "WorkflowRunError",
    "in_workflow",
    "AgentResult",
    "SharedBudget",
    "WorkflowResult",
    "WorkflowRunHandle",
    "AgentNode",
    "BranchNode",
    "ContinuationPolicy",
    "ForeachNode",
    "LoopNode",
    "ParallelNode",
    "RetryPolicy",
    "SequenceNode",
    "WorkflowBudget",
    "WorkflowNode",
    "WorkflowSpec",
    "WorkflowSpecError",
]

from .facade import WorkflowAdmission, WorkflowToolPorts, register_workflow_tool, submit_workflow, workflow_runtime_tool

__all__ += [
    "WorkflowAdmission",
    "WorkflowToolPorts",
    "register_workflow_tool",
    "submit_workflow",
    "workflow_runtime_tool",
    "resume_run",
    "inspect_workflow_yaml",
    "prune_workflow_data",
    "resolve_workflow_path",
]


def __getattr__(name: str):
    if name in ("inspect_workflow_yaml", "prune_workflow_data", "resolve_workflow_path"):
        from . import yaml as _wf_yaml

        return getattr(_wf_yaml, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ += ["register_workflow_tools"]
