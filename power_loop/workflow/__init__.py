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
from .workflow_cli import (
    WORKFLOW_CTL_APP_SPEC,
    WORKFLOW_CTL_DEFINITION,
    create_workflow_cli_tool,
    execute_workflow_cli,
)
from .workflow_manager import (
    DEFAULT_MAX_ACTIVE_WORKFLOWS,
    DEFAULT_MAX_YAML_BYTES,
    DEFAULT_WORKFLOW_LOGS_TAIL,
    DEFAULT_WORKFLOW_PS_LIMIT,
    DEFAULT_WORKFLOW_SYNC_TIMEOUT_S,
    MAX_WORKFLOW_LOGS_TAIL,
    MAX_WORKFLOW_SYNC_TIMEOUT_S,
    MIN_WORKFLOW_SYNC_TIMEOUT_S,
    WORKFLOW_YAML_SYNTAX_CARD,
    WorkflowCeiling,
    WorkflowManager,
    WorkflowTemplateCatalog,
    WorkflowTemplateSummary,
    build_workflow_graph_summary,
    create_workflow_manager,
)
from .workflow_tools import WorkflowToolset, create_workflow_tools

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
    # Design 299 / Spec 09: Unified WorkflowManager & official dual shells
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
    "WorkflowToolset",
    "create_workflow_tools",
    "WORKFLOW_CTL_APP_SPEC",
    "WORKFLOW_CTL_DEFINITION",
    "create_workflow_cli_tool",
    "execute_workflow_cli",
]


def __getattr__(name: str):
    if name in ("inspect_workflow_yaml", "prune_workflow_data", "resolve_workflow_path"):
        from . import yaml as _wf_yaml

        return getattr(_wf_yaml, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ += ["register_workflow_tools"]
