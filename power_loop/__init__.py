"""power-loop public API.

Stability tiers
---------------

**STABLE** — 跨 minor 版本保证向后兼容；破坏性变更必须升 major 版本 + CHANGELOG。
宿主应用只应依赖这一层。**权威清单是本模块的 ``STABLE_API``
元组**（不在 docstring 里重复罗列以免漂移；测试会校验 ``STABLE_API`` 与 ``__all__`` 一致，
并有 SemVer 守卫：未升 major 而删除/改名 STABLE 符号会让测试失败）。

**PROVISIONAL** — 顶层有 re-export，但 0.x 阶段可能调整。生产代码引用前要确认。
（其余在 ``__all__`` 中、不在上方 STABLE 列表中的所有符号。）

**INTERNAL** — 不从顶层导出；直接 ``from power_loop.core.* import …`` 视为内部 API，
无版本承诺，可随时变更或删除。
"""

__version__ = "14.18.1"

# Public LLM contract (SDK-free) re-exported so callers (e.g. writing llm.* hooks or
# a custom LLMService) don't reach into the internal vendored transport package (H3.4).
# Library logging hygiene (H4.5): attach a NullHandler to the package-root logger so
# importing power-loop never emits "No handlers could be found" noise or logs unless
# the application explicitly configures handlers. All module loggers live under this
# "power_loop.*" subtree (getLogger(__name__)), so one handler routes the whole tree.
import logging as _logging

from power_loop._vendor.llm_client.capabilities import ModelCapabilities, ModelCapabilityError
from power_loop._vendor.llm_client.interface import (
    AnthropicChatConfig,
    LLMRequest,
    LLMResponse,
    LLMService,
    LLMStreamChunk,
    LLMTokenUsage,
    OpenAICompatibleChatConfig,
)
from power_loop._vendor.llm_client.multimodal import AttachmentReader, create_attachment_ref
from power_loop.agent.follow_up import InboxItem

# Design 203: the single ID-addressed execution API (11.0).
from power_loop.agent.runtime import (
    ExecutionEnvironment,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeFactory,
)
from power_loop.agent.runtime_client import OutputSubscription, RuntimeClient
from power_loop.agent.runtime_transport import (
    DatabasePollingTransport,
    DatabasePollingWakeTransport,
    InMemoryWakeTransport,
    MemoryMessageTransport,
    MessageTransport,
    PublishReceipt,
    SubscriptionSpec,
    TransportCapabilities,
    TransportPacket,
    WakeTransport,
)
from power_loop.agent.runtime_types import (
    CancelPropagation as CancelPropagation,
)
from power_loop.agent.runtime_types import (
    CapacityError,
    ContextBudget,
    InputRef,
    MessageRow,
    RebindResult,
    Receipt,
    RepairResult,
    RequestOptions,
    Result,
    RuntimeDescriptor,
    RuntimeRequestError,
    SessionKind,
    ShutdownResult,
    Status,
    StoreError,
    TargetRef,
    TrustedActor,
    WaitTimeout,
)
from power_loop.agent.runtime_types import (
    ExecutionState as ExecutionState,
)
from power_loop.agent.runtime_types import (
    InputState as InputState,
)
from power_loop.agent.runtime_types import (
    Lifecycle as Lifecycle,
)
from power_loop.agent.runtime_types import (
    MessagePage as MessagePage,
)
from power_loop.agent.runtime_types import (
    Priority as Priority,
)
from power_loop.agent.runtime_types import (
    ResultKind as ResultKind,
)
from power_loop.agent.runtime_types import (
    SessionPage as SessionPage,
)
from power_loop.agent.runtime_types import (
    TerminalStatus as TerminalStatus,
)
from power_loop.agent.runtime_types import (
    result_message_id as result_message_id,
)
from power_loop.agent.runtime_worker import RuntimeWorker, WorkflowDriverSettledEvent
from power_loop.agent.sink import MessageSink, NullSink, SQLiteSink
from power_loop.agent.stateful_loop import StatefulAgentLoop
from power_loop.agent.system_prompt import (
    BUILTIN_SECTIONS,
    DEFAULT_AGENT_SYSTEM_PROMPT,
    DEFAULT_EXPLORE_SUBAGENT_SYSTEM_PROMPT,
    DEFAULT_SUBAGENT_SYSTEM_PROMPT,
    SystemPromptBuilder,
    SystemPromptContext,
    build_agent_system_prompt,
    build_explore_subagent_system_prompt,
    build_subagent_system_prompt,
    format_tool_catalog,
)
from power_loop.agent.types import AgentLoopConfig, AgentLoopResult
from power_loop.contracts.context_policy import ToolContextPolicy
from power_loop.contracts.errors import (
    CancellationRequested,
    CompactionFailed,
    LLMNonRetryable,
    LLMRetryExhausted,
    LLMTimeout,
    PowerLoopError,
    SessionBusy,
    SessionLeaseLost,
    SessionNotFoundError,
    SpecValidationError,
    ToolNotFound,
    ToolValidationError,
)
from power_loop.contracts.event_payloads import (
    AgentErrorPayload,
    AutoCompactStatusPayload,
    BaseEventPayload,
    BudgetExceededStatusPayload,
    HitRoundLimitStatusPayload,
    LlmCallCompletedPayload,
    LlmCallStartedPayload,
    LlmDegradedPayload,
    LlmResponseReceivedPayload,
    LlmRetryAttemptedPayload,
    LoopCancelledPayload,
    MemoryFailedPayload,
    MemoryRecalledPayload,
    PhaseEventPayload,
    RoundCompletedPayload,
    RoundStartedPayload,
    RoundToolsPresentPayload,
    RoundUsageStatusPayload,
    SessionEndedPayload,
    SessionStartedPayload,
    StatusChangedPayload,
    SteerInterruptedPayload,
    StreamCompletedPayload,
    StreamDeltaPayload,
    StreamStartedPayload,
    SubagentCompletedPayload,
    SubagentLimitPayload,
    SubagentTaskStartPayload,
    SubagentTextPayload,
    SystemLogPayload,
    TimerFiredPayload,
    TodoUpdatedPayload,
    ToolCallCompletedPayload,
    ToolCallFailedPayload,
    ToolCallStartedPayload,
    UsageUpdatedPayload,
    UserNotificationPayload,
)
from power_loop.contracts.events import AgentEvent, AgentEventType
from power_loop.contracts.handlers import EventHandler, HookHandler, ToolHandler, ToolHandlerResult
from power_loop.contracts.hook_contexts import (
    BaseHookCtx,
    CompactAfterCtx,
    CompactBeforeCtx,
    CompleteDecideCtx,
    LlmAfterCtx,
    LlmBeforeCtx,
    MemoryRecalledCtx,
    MessageAppendCtx,
    RoundDecideCtx,
    RoundEndCtx,
    RoundStartCtx,
    SessionEndCtx,
    SessionStartCtx,
    SubagentBeforeSpawnCtx,
    SubagentSettledCtx,
    SubagentSignaledCtx,
    SubagentSpawnedCtx,
    TimerFireCtx,
    ToolAfterCtx,
    ToolBeforeCtx,
    ToolErrorCtx,
    ToolsBatchAfterCtx,
    ToolsBatchBeforeCtx,
    WorkflowBeforeRunCtx,
    WorkflowSettledCtx,
    WorkflowSignaledCtx,
    WorkflowStartedCtx,
)
from power_loop.contracts.hooks import HookContext, HookDirective, HookPoint
from power_loop.contracts.messages import AgentMessage, MessageRole, ToolCall
from power_loop.contracts.protocols import (
    EventBusProtocol,
    HookManagerProtocol,
)
from power_loop.contracts.tools import ToolDefinition, ToolResult, validate_tool_args
from power_loop.core.agent_context import get_effective_tools
from power_loop.core.events import AgentEventBus
from power_loop.core.execution_context import ExecutionContext, bind_host_context, get_execution_context
from power_loop.core.hooks import AgentHooks
from power_loop.core.pass_turn import PASS_TURN_TOOL, pass_progress, request_pass
from power_loop.core.pipeline import AgentPipeline
from power_loop.core.runner import AgentRunner
from power_loop.runtime.agent_messaging import (
    AdjacentParentChildPolicy,
    AgentMessagePolicy,
    MessageAuthorization,
    MessageParentHookContext,
    send_agent_message,
)
from power_loop.runtime.blackboard import (
    Blackboard,
    BlackboardEntry,
    BlackboardError,
    StoreBlackboard,
    render_entries,
)
from power_loop.runtime.budget import estimate_text_tokens, estimate_tokens, trim_history
from power_loop.runtime.cancellation import CancellationLike, CancellationToken
from power_loop.runtime.cli_kit import (
    CliAppSpec,
    CliFlagSpec,
    CliSubcommandSpec,
    ParsedCliFlags,
    VirtualCliError,
    parse_subcommand_flags,
    render_app_help,
    render_subcommand_help,
    resolve_subcommand,
    strip_cli_prefix,
    suggest_closest,
    tokenize_virtual_cli,
)
from power_loop.runtime.definition_lookup import (
    CatalogDefinitionLookup,
    DefinitionCatalog,
    DefinitionLookup,
    DefinitionLookupContext,
    ResolvedAgentDefinition,
    SubagentRoleSummary,
    merge_resolved_definition,
)
from power_loop.runtime.env import RuntimeEnv, RuntimeEnvError, runtime_env_context
from power_loop.runtime.event_subscriptions import (
    EventSubscriptionRecord,
    EventWakeHook,
    EventWakeHookContext,
    subscribe_subtree,
    unsubscribe_subtree,
)
from power_loop.runtime.exec_backend import (
    DEFAULT_SHELL_BACKEND,
    LocalShellBackend,
    ShellBackend,
)
from power_loop.runtime.file_backend import (
    DEFAULT_FILE_BACKEND,
    DirEntry,
    FileBackend,
    FileRootKind,
    FileStat,
    LocalFileBackend,
    ResolvedFileTarget,
    is_local_file_backend,
    lexical_canonicalize_path,
    lexical_resolve_target,
    target_to_logical_path,
)
from power_loop.runtime.fold import (
    AgenticFold,
    FoldContext,
    FoldResult,
    FoldStrategy,
    LLMSummaryFold,
    NoteOp,
)
from power_loop.runtime.memory import (
    MemoryProvider,
    MemoryRecallHook,
    MemorySnapshot,
    tag_as_memory,
)
from power_loop.runtime.notes import (
    DEFAULT_NOTES_POLICY,
    NoteMemory,
    NotesFullError,
    NotesPolicy,
    render_notes,
)
from power_loop.runtime.provider import (
    LLMProviderConfig,
    create_llm_service_from_config,
    create_llm_service_from_env,
)
from power_loop.runtime.representation import (
    ProjectedRepresentation,
    ProjectedRow,
    ProjectedSend,
    ProjectionRenderConfig,
    Representation,
)
from power_loop.runtime.retry import LLMRetryPolicy, is_permanent_llm_error, with_retry
from power_loop.runtime.runtime_state import (
    RuntimeMessage,
    RuntimeProjector,
    TodoRuntimeProjector,
    ToolRuntimeContext,
    default_runtime_projectors,
    get_tool_runtime_context,
)
from power_loop.runtime.session_ownership import (
    MemorySessionOwnershipCoordinator,
    SessionOwnership,
    SessionOwnershipCoordinator,
)
from power_loop.runtime.skills import (
    LOAD_SKILL_DEFINITION,
    SkillLoader,
    get_default_loader,
    register_skill_tools,
)
from power_loop.runtime.spec import AgentSpec, AgentSpecError, compose_system_prompt, run_agent_spec
from power_loop.runtime.stop_policy import StopPolicy
from power_loop.runtime.store.factory import open_store
from power_loop.runtime.store.schema import SchemaPolicy, StoreSchemaError
from power_loop.runtime.store.store import (
    DEFAULT_DB_PATH,
    MAX_SPAWN_DEPTH,
    SessionStore,
)
from power_loop.runtime.store.types import (
    HookEventRow,
    MessageState,
    ProjectMessageRow,
    SessionRow,
    SessionStatsRow,
    SessionStatus,
    TimerRow,
)
from power_loop.runtime.store_session_ownership import StoreSessionOwnershipCoordinator
from power_loop.runtime.structured import (
    StructuredOutputError,
    StructuredOutputSpec,
    parse_structured,
)
from power_loop.runtime.subagent_cli import (
    AGENT_CTL_APP_SPEC,
    AGENT_CTL_DEFINITION,
    LEAF_AGENT_CTL_APP_SPEC,
    LEAF_AGENT_CTL_DEFINITION,
    create_subagent_cli_tool,
    execute_subagent_cli,
    wrap_leaf_agent_cli_handler,
)
from power_loop.runtime.subagent_manager import (
    AdHocCeiling,
    ReadOnlyPolicy,
    SubagentManager,
    create_subagent_manager,
)
from power_loop.runtime.subagent_tools import (
    SubagentToolset,
    create_subagent_tools,
)
from power_loop.runtime.timer_backend import (
    StoreTimerBackend,
    TimerBackend,
    TimerContext,
    TimerDriver,
    TimerDriverStatus,
    timer_context,
)
from power_loop.runtime.timers import TimerRunner
from power_loop.runtime.tool_context import ToolContextConfig
from power_loop.tools import (
    DEFAULT_TOOL_HANDLERS,
    ToolRegistry,
    build_registry,
    create_default_tool_registry,
)
from power_loop.tools.blackboard import register_blackboard_tools
from power_loop.tools.default_manifest import (
    CORE_TOOL_NAMES,
    EXPLORE_TOOL_NAMES,
    FULL_TOOL_NAMES,
    TOOL_PRESETS,
    get_tool_definitions,
)
from power_loop.tools.message_agent import (
    MESSAGE_AGENT_DEFINITION,
    build_message_agent_tool,
    register_message_agent,
)
from power_loop.tools.registry import AsyncToolInSyncContext
from power_loop.tools.spawn_agent import (
    SPAWN_AGENT_DEFINITION,
    register_spawn_agent,
)
from power_loop.workflow.workflow_cli import (
    WORKFLOW_CTL_APP_SPEC,
    WORKFLOW_CTL_DEFINITION,
    create_workflow_cli_tool,
    execute_workflow_cli,
)
from power_loop.workflow.workflow_manager import (
    WORKFLOW_YAML_SYNTAX_CARD,
    WorkflowCeiling,
    WorkflowManager,
    WorkflowTemplateCatalog,
    WorkflowTemplateSummary,
    build_workflow_graph_summary,
    create_workflow_manager,
)
from power_loop.workflow.workflow_tools import WorkflowToolset, create_workflow_tools

from .llm_metrics import (
    CostExtractor,
    DefaultCostExtractor,
    DefaultTokenUsageExtractor,
    FieldCostExtractor,
    FieldTokenUsageExtractor,
    ProviderCost,
    ResponseExtractionError,
    ResponseMetrics,
    TokenUsageExtractor,
)

_logging.getLogger("power_loop").addHandler(_logging.NullHandler())


# The authoritative STABLE tier (single source of truth — tests assert the module
# docstring and __all__ agree, and a SemVer guard fails if a symbol is dropped/renamed
# without a major bump). Add freely; never remove/rename within a major version.
STABLE_API = ('AgentEventBus', 'AgentHooks', 'AgentLoopConfig', 'AgentLoopResult', 'CancellationRequested', 'CancellationToken', 'CapacityError', 'CancelPropagation', 'CostExtractor', 'DatabasePollingTransport', 'DatabasePollingWakeTransport', 'DefaultCostExtractor', 'DefaultTokenUsageExtractor', 'ExecutionContext', 'ExecutionEnvironment', 'ExecutionState', 'FieldCostExtractor', 'FieldTokenUsageExtractor', 'HookDirective', 'HookPoint', 'InMemoryWakeTransport', 'InputRef', 'InputState', 'Lifecycle', 'LLMProviderConfig', 'LLMRequest', 'LLMResponse', 'LLMRetryExhausted', 'LLMRetryPolicy', 'LLMService', 'LLMStreamChunk', 'LLMTimeout', 'MemoryMessageTransport', 'MemorySessionOwnershipCoordinator', 'MessagePage', 'MessageRow', 'MessageState', 'MessageTransport', 'ModelCapabilities', 'ModelCapabilityError', 'OutputSubscription', 'PowerLoopError', 'Priority', 'ProviderCost', 'PublishReceipt', 'Receipt', 'RegistryRuntimeFactory', 'RequestOptions', 'ResponseExtractionError', 'ResponseMetrics', 'Result', 'ResultKind', 'Runtime', 'RuntimeClient', 'RuntimeDescriptor', 'RuntimeFactory', 'RuntimeRequestError', 'RuntimeWorker', 'SessionBusy', 'SessionKind', 'SessionLeaseLost', 'SessionNotFoundError', 'SessionOwnership', 'SessionOwnershipCoordinator', 'SessionPage', 'SessionStore', 'ShutdownResult', 'StatefulAgentLoop', 'Status', 'StoreBlackboard', 'StoreError', 'StoreSessionOwnershipCoordinator', 'StoreTimerBackend', 'SubscriptionSpec', 'TargetRef', 'TerminalStatus', 'TimerBackend', 'TimerContext', 'TimerDriver', 'TimerDriverStatus', 'TimerRunner', 'TokenUsageExtractor', 'ToolDefinition', 'ToolRegistry', 'TransportCapabilities', 'TransportPacket', 'TrustedActor', 'WaitTimeout', 'WakeTransport', 'create_llm_service_from_config', 'create_llm_service_from_env', 'result_message_id', 'timer_context')

__all__ = [
    "SessionOwnership",
    "SessionOwnershipCoordinator",
    "MemorySessionOwnershipCoordinator",
    "StoreSessionOwnershipCoordinator",
    "ResponseMetrics",
    "ProviderCost",
    "TokenUsageExtractor",
    "CostExtractor",
    "DefaultTokenUsageExtractor",
    "DefaultCostExtractor",
    "FieldTokenUsageExtractor",
    "FieldCostExtractor",
    "ResponseExtractionError",
    "PASS_TURN_TOOL",
    "request_pass",
    "pass_progress",
    "ToolContextPolicy",
    "ToolContextConfig",
	"__version__",
	"STABLE_API",
	"StatefulAgentLoop",
	"AgentLoopConfig",
	"AgentLoopResult",
	# LLM contract (STABLE as of 1.0 — see STABLE_API)
	"LLMService",
	"LLMRequest",
	"LLMResponse",
	"LLMStreamChunk",
	"LLMTokenUsage",
	"OpenAICompatibleChatConfig",
	"AnthropicChatConfig",
	"SessionStore",
	"open_store",
	"SchemaPolicy",
	"StoreSchemaError",
	"SessionRow",
	"SessionStatsRow",
	"TimerRow",
	"TimerRunner",
	"TimerBackend", "TimerContext", "timer_context", "TimerDriver", "TimerDriverStatus", "StoreTimerBackend",
	"WakeTransport", "InMemoryWakeTransport", "DatabasePollingWakeTransport",
	"ContextBudget", "RebindResult", "RepairResult",
	"TimerFireCtx",
	"TimerFiredPayload",
	"SessionStatus",
	"SessionKind",
	"MessageRow",
	"HookEventRow",
	"MessageState",
	"MAX_SPAWN_DEPTH",
	"DEFAULT_DB_PATH",
	"PowerLoopError",
	"SessionBusy",
	"SessionLeaseLost",
	"SessionNotFoundError",
	"ToolNotFound",
	"ToolValidationError",
	"SpecValidationError",
	"LLMTimeout",
	"LLMNonRetryable",
	"LLMRetryExhausted",
	"CancellationRequested",
	"CompactionFailed",
	"StopPolicy",
	"is_permanent_llm_error",
	"LLMRetryPolicy",
	"with_retry",
	"RuntimeMessage",
	"RuntimeProjector",
	"ToolRuntimeContext",
	"TodoRuntimeProjector",
	"default_runtime_projectors",
	"get_tool_runtime_context",
	"Representation",
	"ProjectedRepresentation",
	"ProjectionRenderConfig",
	"FoldStrategy",
	"FoldContext",
	"FoldResult",
	"NoteOp",
	"LLMSummaryFold",
	"AgenticFold",
	"ProjectedSend",
	"ProjectedRow",
	"ProjectMessageRow",
	"CancellationToken",
	"CancellationLike",
	"RuntimeEnv",
	"RuntimeEnvError",
	"runtime_env_context",
	"ShellBackend",
	"LocalShellBackend",
	"DEFAULT_SHELL_BACKEND",
	"Blackboard",
	"BlackboardEntry",
	"BlackboardError",
	"StoreBlackboard",
	"render_entries",
	"register_blackboard_tools",
	"LlmCallStartedPayload",
	"LlmCallCompletedPayload",
	"LlmResponseReceivedPayload",
	"LlmRetryAttemptedPayload",
	"SteerInterruptedPayload",
	"LlmDegradedPayload",
	"LoopCancelledPayload",
	"MemoryProvider",
	"MemoryRecallHook",
	"MemorySnapshot",
	"tag_as_memory",
	"NotesPolicy",
	"NotesFullError",
	"NoteMemory",
	"DEFAULT_NOTES_POLICY",
	"render_notes",
	"MemoryRecalledCtx",
	"MemoryRecalledPayload",
	"MemoryFailedPayload",
	"StructuredOutputSpec",
	"StructuredOutputError",
	"parse_structured",
	"estimate_tokens",
	"estimate_text_tokens",
	"trim_history",
	"LLMProviderConfig",
	"ModelCapabilities",
	"ModelCapabilityError",
	"create_attachment_ref",
	"create_llm_service_from_config",
	"create_llm_service_from_env",
	"MessageSink",
	"NullSink",
	"SQLiteSink",
	"AgentMessage",
	"MessageRole",
	"ToolCall",
	"AgentEvent",
	"AgentEventType",
	"AgentEventBus",
	"AgentHooks",
	"AgentPipeline",
	"AgentRunner",
	"HookContext",
	"HookDirective",
	"HookPoint",
	"BaseHookCtx",
	"CompactAfterCtx",
	"CompactBeforeCtx",
	"CompleteDecideCtx",
	"LlmAfterCtx",
	"LlmBeforeCtx",
	"MessageAppendCtx",
	"RoundDecideCtx",
	"RoundEndCtx",
	"RoundStartCtx",
	"SessionEndCtx",
	"SessionStartCtx",
	"ToolAfterCtx",
	"ToolBeforeCtx",
	"ToolErrorCtx",
	"ToolsBatchAfterCtx",
	"ToolsBatchBeforeCtx",
	"BaseEventPayload",
	"SessionStartedPayload",
	"SessionEndedPayload",
	"RoundStartedPayload",
	"RoundCompletedPayload",
	"RoundToolsPresentPayload",
	"StreamStartedPayload",
	"StreamDeltaPayload",
	"StreamCompletedPayload",
	"ToolCallStartedPayload",
	"ToolCallCompletedPayload",
	"ToolCallFailedPayload",
	"StatusChangedPayload",
	"AutoCompactStatusPayload",
	"RoundUsageStatusPayload",
	"BudgetExceededStatusPayload",
	"HitRoundLimitStatusPayload",
	"PhaseEventPayload",
	"UsageUpdatedPayload",
	"TodoUpdatedPayload",
	"UserNotificationPayload",
	"AgentErrorPayload",
	"SystemLogPayload",
	"SubagentTaskStartPayload",
	"SubagentTextPayload",
	"SubagentLimitPayload",
	"SubagentCompletedPayload",
	"EventHandler",
	"HookHandler",
	"ToolHandler",
	"ToolHandlerResult",
	"EventBusProtocol",
	"HookManagerProtocol",
	"get_effective_tools",
	"ToolDefinition",
	"ToolResult",
	"validate_tool_args",
	"ToolRegistry",
	"AsyncToolInSyncContext",
	"build_registry",
	"create_default_tool_registry",
	"DEFAULT_TOOL_HANDLERS",
	"InboxItem",
	"get_tool_definitions",
	"CORE_TOOL_NAMES",
	"EXPLORE_TOOL_NAMES",
	"FULL_TOOL_NAMES",
	"TOOL_PRESETS",
	"SystemPromptBuilder",
	"SystemPromptContext",
	"BUILTIN_SECTIONS",
	"DEFAULT_AGENT_SYSTEM_PROMPT",
	"DEFAULT_SUBAGENT_SYSTEM_PROMPT",
	"DEFAULT_EXPLORE_SUBAGENT_SYSTEM_PROMPT",
	"build_agent_system_prompt",
	"build_subagent_system_prompt",
	"build_explore_subagent_system_prompt",
	"format_tool_catalog",
	"register_spawn_agent",
	"SPAWN_AGENT_DEFINITION",
	"MESSAGE_AGENT_DEFINITION",
	"build_message_agent_tool",
	"register_message_agent",
	"AgentMessagePolicy",
	"AdjacentParentChildPolicy",
	"MessageParentHookContext",
	"MessageAuthorization",
	"send_agent_message",
	"EventSubscriptionRecord",
	"EventWakeHook",
	"EventWakeHookContext",
	"subscribe_subtree",
	"unsubscribe_subtree",
	"LOAD_SKILL_DEFINITION",
	"SkillLoader",
	"get_default_loader",
	"register_skill_tools",
	"AgentSpec",
	"AgentSpecError",
	"DefinitionLookup",
	"DefinitionLookupContext",
	"ResolvedAgentDefinition",
	"merge_resolved_definition",
	"compose_system_prompt",
	"run_agent_spec",
]

__all__ += [
    "Runtime", "RuntimeFactory", "RegistryRuntimeFactory", "ExecutionEnvironment",
    "RuntimeClient", "RuntimeWorker", "ExecutionContext", "bind_host_context", "get_execution_context", "OutputSubscription",
    "TargetRef", "InputRef", "RequestOptions", "RuntimeDescriptor", "TrustedActor",
    "Receipt", "Status", "Result", "ShutdownResult", "RuntimeRequestError", "CapacityError", "WaitTimeout", "StoreError",
    "MessageTransport", "MemoryMessageTransport", "DatabasePollingTransport",
    "TransportPacket", "TransportCapabilities", "SubscriptionSpec", "PublishReceipt",
    "FileBackend", "LocalFileBackend", "DEFAULT_FILE_BACKEND",
    "FileRootKind", "ResolvedFileTarget", "FileStat", "DirEntry",
    "is_local_file_backend", "lexical_canonicalize_path", "lexical_resolve_target", "target_to_logical_path",
    "AttachmentReader",
    # Design 297 / Spec 08: Unified SubagentManager, cli_kit & dual shells
    "SubagentBeforeSpawnCtx", "SubagentSpawnedCtx", "SubagentSettledCtx", "SubagentSignaledCtx",
    "CatalogDefinitionLookup", "DefinitionCatalog", "SubagentRoleSummary",
    "AdHocCeiling", "ReadOnlyPolicy", "SubagentManager", "create_subagent_manager",
    "SubagentToolset", "create_subagent_tools",
    "AGENT_CTL_APP_SPEC", "AGENT_CTL_DEFINITION", "LEAF_AGENT_CTL_APP_SPEC", "LEAF_AGENT_CTL_DEFINITION",
    "create_subagent_cli_tool", "execute_subagent_cli", "wrap_leaf_agent_cli_handler",
    "CliAppSpec", "CliFlagSpec", "CliSubcommandSpec", "ParsedCliFlags", "VirtualCliError",
    "tokenize_virtual_cli", "parse_subcommand_flags", "resolve_subcommand",
    "strip_cli_prefix", "suggest_closest", "render_app_help", "render_subcommand_help",
]

# Session-native public row/enumeration contracts.
__all__ += [
    # Design 299 / Spec 09: Unified WorkflowManager & official dual shells
    "WorkflowDriverSettledEvent",
    "WorkflowBeforeRunCtx", "WorkflowStartedCtx", "WorkflowSettledCtx", "WorkflowSignaledCtx",
    "WORKFLOW_YAML_SYNTAX_CARD", "WorkflowCeiling", "WorkflowManager",
    "WorkflowTemplateCatalog", "WorkflowTemplateSummary",
    "build_workflow_graph_summary", "create_workflow_manager",
    "WorkflowToolset", "create_workflow_tools",
    "WORKFLOW_CTL_APP_SPEC", "WORKFLOW_CTL_DEFINITION",
    "create_workflow_cli_tool", "execute_workflow_cli",
]

__all__ = list(dict.fromkeys([*__all__, *STABLE_API]))
