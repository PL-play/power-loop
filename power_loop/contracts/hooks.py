from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class HookPoint(str, Enum):
    SESSION_START = "session.start"
    SESSION_END = "session.end"
    ROUND_START = "round.start"
    ROUND_END = "round.end"
    LLM_BEFORE = "llm.before"
    LLM_AFTER = "llm.after"
    TOOLS_BATCH_BEFORE = "tools.batch.before"
    TOOLS_BATCH_AFTER = "tools.batch.after"
    TOOL_BEFORE = "tool.before"
    TOOL_AFTER = "tool.after"
    TOOL_ERROR = "tool.error"
    ROUND_DECIDE = "round.decide"
    COMPLETE_DECIDE = "complete.decide"
    COMPACT_BEFORE = "compact.before"
    COMPACT_AFTER = "compact.after"
    MESSAGE_APPEND = "message.append"
    MEMORY_RECALLED = "memory.recalled"
    TIMER_FIRE = "timer.fire"
    EXECUTION_ACQUIRED = "execution_acquired"
    EXECUTION_LOST = "execution_lost"
    EXECUTION_RELEASED = "execution_released"
    MESSAGE_ACCEPTED = "message_accepted"
    EXECUTION_FINISHED = "execution_finished"
    SESSION_TAKEOVER = "session_takeover"
    TURN_REPAIR = "turn_repair"
    RESULT_UNDELIVERABLE = "result_undeliverable"
    SUBAGENT_BEFORE_SPAWN = "subagent.before_spawn"
    SUBAGENT_SPAWNED = "subagent.spawned"
    SUBAGENT_SETTLED = "subagent.settled"
    SUBAGENT_SIGNALED = "subagent.signaled"
    WORKFLOW_BEFORE_RUN = "workflow.before_run"
    WORKFLOW_STARTED = "workflow.started"
    WORKFLOW_SETTLED = "workflow.settled"
    WORKFLOW_SIGNALED = "workflow.signaled"


class HookDirective(str, Enum):
    """Control-flow directives that hooks can return to influence the agent loop.

    Not every directive is valid at every hook point. The agent loop checks
    the directive returned by ``hooks.run_async`` and acts accordingly.

    Supported combinations:
        ROUND_START        -> BREAK (end loop), SKIP (skip this round)
        LLM_BEFORE         -> SHORT_CIRCUIT (use values["response"] instead of calling LLM)
        LLM_AFTER          -> BREAK (end loop, ignore tool calls)
        ROUND_DECIDE       -> SKIP (skip tool execution), BREAK (end loop)
        COMPLETE_DECIDE    -> SHORT_CIRCUIT (set ``inject`` — append it as a durable
                              user message and keep looping with ``extra_rounds``
                              more rounds instead of ending)
        TOOLS_BATCH_BEFORE -> SKIP (skip all tools this round)
        TOOL_BEFORE        -> SKIP (skip this tool, use values["tool_output"] as result)
        TOOL_ERROR         -> SKIP (swallow error, use values["tool_output"]),
                              SHORT_CIRCUIT (retry — re-invoke the tool)
        TOOL_AFTER         -> BREAK (stop executing remaining tools, proceed to next round)
        COMPACT_BEFORE     -> SKIP (skip compaction this round)
    """

    CONTINUE = "continue"
    SKIP = "skip"
    BREAK = "break"
    SHORT_CIRCUIT = "short_circuit"


@dataclass
class HookContext:
    """Mutable notification context carrying a values dictionary and optional control directive."""

    values: dict[str, Any] = field(default_factory=dict)
    directive: HookDirective = HookDirective.CONTINUE
