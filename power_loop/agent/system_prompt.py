"""Composable system prompt builder for power-loop agents.

Design goals
------------
* **Library-friendly**: nothing is hard-coded.  Users can fully replace the
  prompt, cherry-pick built-in sections, or append custom sections.
* **Runtime-aware**: ``SystemPromptContext`` carries workspace paths, tool
  list, skill descriptions, model name, etc.  Sections that need this info
  receive it automatically.
* **Backward-compatible**: the old ``build_agent_system_prompt(ctx)`` API
  still works.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from power_loop.contracts.tools import ToolDefinition
    from power_loop.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# Context that sections can reference
# ---------------------------------------------------------------------------

@dataclass
class SystemPromptContext:
    """Runtime context injected into prompt sections.

    All fields are optional so callers only supply what they have.
    """

    model: str = ""
    workspace_dir: str = ""
    agent_dir: str = ""
    skills_dir: str = ""
    skill_descriptions: str = ""
    tool_names: Sequence[str] = ()
    extra: str = ""
    # Tool definitions for auto-generated catalog (M1.10).
    # Accepts a list of ToolDefinition objects or a ToolRegistry.
    tool_definitions: Any = None
    tool_catalog_header: str = "# Available Tools"


# ---------------------------------------------------------------------------
# Built-in prompt sections  (each is a plain function: ctx -> str | None)
# ---------------------------------------------------------------------------
SectionRenderer = Callable[[SystemPromptContext], str | None]


def section_identity(ctx: SystemPromptContext) -> str:
    parts = ["You are an interactive coding agent."]
    if ctx.model:
        parts.append(f"Model: {ctx.model}")
    return "\n".join(parts)


def section_style(_ctx: SystemPromptContext) -> str:
    return (
        "# Tone and Style\n"
        "- Be concise and direct; use markdown sparingly.\n"
        "- Prioritize technical accuracy. Respectful correction is more valuable than false agreement.\n"
        "- Never propose changes to code you haven't read. Always read first, then modify.\n"
        "- Avoid over-engineering. Only make changes directly requested or clearly necessary.\n"
        "  - Don't add features, refactoring, comments, or type annotations beyond what was asked.\n"
        "  - Don't add error handling for scenarios that can't happen.\n"
        "  - Don't create abstractions for one-time operations."
    )


def section_workflow(_ctx: SystemPromptContext) -> str:
    return (
        "# Workflow\n"
        "1. Understand: read relevant files before acting. Use glob/grep to find files, not bash.\n"
        "2. Plan: for multi-step tasks (3+ steps), create a todo list FIRST.\n"
        "3. Execute: work through items one at a time. Mark each in_progress before starting, completed when done.\n"
        "4. Verify: after edits, run tests or linters when appropriate."
    )


def section_security(_ctx: SystemPromptContext) -> str:
    return (
        "# Security\n"
        "- Never request passwords, tokens, API keys, or any secrets via chat.\n"
        "- Do NOT simulate interactive password prompts. If a command needs sudo, explain what the user should run manually."
    )


def section_tool_guide(ctx: SystemPromptContext) -> str | None:
    """Render each registered definition's own presentation metadata.

    Without definitions this is a preview of the SDK built-in catalog only;
    passing an actual registry never falls back to a same-named built-in.
    """
    tools = ctx.tool_definitions
    if tools is None:
        from power_loop.tools.default_manifest import get_tool_definitions
        definitions = get_tool_definitions()
    else:
        definitions = tools.definitions() if hasattr(tools, "definitions") else tools
    selected = set(ctx.tool_names) if ctx.tool_names else None
    lines = ["# Tool Usage",
        "CRITICAL — File path fidelity: When passing file paths to ANY tool, "
        "use the EXACT path string as given. NEVER rename, re-space, or re-punctuate file names."]
    for definition in definitions:
        if (selected is None or definition.name in selected) and definition.usage_hint:
            lines.append(f"- {definition.name}: {definition.usage_hint}")
    return "\n".join(lines)


def section_paths(ctx: SystemPromptContext) -> str | None:
    if not ctx.workspace_dir:
        return None
    lines = [
        "# Paths — CRITICAL",
        f"- **Workspace (working directory)**: {ctx.workspace_dir}",
        "  All file operations default to this directory. Relative paths resolve here.",
    ]
    if ctx.agent_dir:
        lines.append(
            f"- Runtime home: {ctx.agent_dir}\n"
            "  Runtime-home internals are restricted. "
            "Allowlisted paths: .cache, logs, and skills directory."
        )
        lines.append(
            f"- IMPORTANT: Do NOT confuse workspace ({ctx.workspace_dir}) with runtime home ({ctx.agent_dir})."
        )
    if ctx.skills_dir:
        lines.append(f"- Skills directory: {ctx.skills_dir}")
    lines.append(
        "- Use @workspace/<path> or @home/<path> when an explicit root is needed, "
        "but prefer plain relative paths (they default to workspace)."
    )
    return "\n".join(lines)


def section_todo_discipline(ctx: SystemPromptContext) -> str | None:
    from power_loop.runtime.tool_contracts import capability_tools
    from power_loop.tools.registry import ToolRegistry

    if ctx.tool_definitions is None:
        instruction = "Keep a task list for any task with 3+ steps."
    else:
        if not isinstance(ctx.tool_definitions, ToolRegistry):
            return None
        selected = set(ctx.tool_names) if ctx.tool_names else None
        names = [tool.definition.name for tool in capability_tools(ctx.tool_definitions, "task.progress.v1")
                 if selected is None or tool.definition.name in selected]
        if not names:
            return None
        instruction = f"Track tasks with {', '.join(names)} for any task with 3+ steps."
    return (
        "# Todo Discipline\n"
        f"- {instruction}\n"
        "- Mark a todo in_progress BEFORE you start working on it.\n"
        "- Mark it completed IMMEDIATELY when done — do not batch.\n"
        "- Only one item should be in_progress at any time."
    )


def section_skills(ctx: SystemPromptContext) -> str | None:
    if not ctx.skill_descriptions or ctx.skill_descriptions == "(no skills available)":
        return None
    from power_loop.runtime.tool_contracts import capability_tools
    from power_loop.tools.registry import ToolRegistry

    names = []
    if isinstance(ctx.tool_definitions, ToolRegistry):
        selected = set(ctx.tool_names) if ctx.tool_names else None
        names = [tool.definition.name for tool in capability_tools(ctx.tool_definitions, "skill.read.v1")
                 if selected is None or tool.definition.name in selected]
    instruction = (f"Read skill instructions with {', '.join(names)}; follow the registered tool schemas."
                   if names else "Consult the skill files when their instructions are needed.")
    lines = ["# Skills", f"Skills directory: {ctx.skills_dir or '(default)'}", instruction, ctx.skill_descriptions]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool catalog auto-injection (M1.10)
# ---------------------------------------------------------------------------

def format_tool_catalog(
    tools: Sequence[ToolDefinition] | ToolRegistry,
    *,
    header: str = "# Available Tools",
) -> str:
    """Generate a human-readable tool catalog from definitions or a registry.

    The returned string is designed to be appended to a system prompt so
    the agent always knows which tools are registered and what they do.

    **Parameter schema is intentionally omitted** — it is already sent to
    the LLM via the structured ``tools=`` API parameter, so duplicating
    it in the system prompt wastes tokens and risks drift.

    Parameters
    ----------
    tools
        A ``ToolRegistry`` (uses ``.definitions()``) or any sequence of
        ``ToolDefinition`` objects.
    header
        Section header line.  Customise via ``AgentLoopConfig.tool_catalog_header``.

    Returns
    -------
    str
        Empty string when *tools* is empty; otherwise a multi-line section
        starting with *header*.

    Example output::

        # Available Tools

        - **bash**: Execute a shell command and return its output
        - **read_file**: Read file contents with optional offset and limit
        - **spawn_agent**: Delegate to sub-agent
    """
    # Accept both ToolRegistry and plain sequences.
    if hasattr(tools, "definitions"):
        defs: Sequence[ToolDefinition] = tools.definitions()
    else:
        defs = tools

    if not defs:
        return ""

    lines = [header, ""]
    for defn in defs:
        lines.append(f"- **{defn.name}**: {defn.description}")

    return "\n".join(lines)


def section_tool_catalog(ctx: SystemPromptContext) -> str | None:
    """Auto-generated tool catalog section for :class:`SystemPromptBuilder`.

    Reads ``ctx.tool_definitions`` (a list of ``ToolDefinition`` or a
    ``ToolRegistry``).  Returns ``None`` when no definitions are provided,
    so the section is silently omitted.

    This is the builder-compatible wrapper around :func:`format_tool_catalog`.
    The pipeline's auto-injection path calls ``format_tool_catalog`` directly
    and does NOT go through this section.
    """
    if ctx.tool_definitions is None:
        return None
    result = format_tool_catalog(ctx.tool_definitions, header=ctx.tool_catalog_header)
    return result if result else None


_CONTEXT_PROJECTION_CORE_LINES = [
    "# Context Projection & Memory Recall",
    "- Earlier completed turns (`[#N]`) may be projected to save context:",
    "  - Short-argument tool calls appear as native tool calls with their exact original arguments.",
    "  - Turns with oversized tool arguments appear as a read-only `[History digest · send #N]` block inside `user` context, listing each call's `seq`, concise argument cue, and summary result.",
    "  - During a long turn, older non-exempt tool calls may be compacted in place with `[archived from send #N seq=S]` (while exempt tools such as `todo`, `note`, `load_skill`, and `bash` calls marked `context_policy=\"keep\"` stay intact).",
    "- NEVER imitate `[History digest ...]`, `[archived from ...]`, `[truncated]`, or abbreviated argument cues in your own replies or tool calls. Always pass complete, genuine arguments when invoking tools.",
]

_CONTEXT_PROJECTION_RECALL_LINE = (
    "- All original arguments and outputs remain stored verbatim; whenever a cue reminds you of "
    "details you need, call `recall_send(send_index=N, seq=S)` (or `recall_send(send_index=N)`) "
    "to load the full original call and result."
)

CONTEXT_PROJECTION_GUIDANCE = "\n".join([
    *_CONTEXT_PROJECTION_CORE_LINES,
    _CONTEXT_PROJECTION_RECALL_LINE,
])


def section_context_projection(ctx: SystemPromptContext) -> str:
    include_recall = True
    if ctx.tool_definitions is not None:
        defs = (
            ctx.tool_definitions.definitions()
            if hasattr(ctx.tool_definitions, "definitions")
            else ctx.tool_definitions
        )
        selected = set(ctx.tool_names) if ctx.tool_names else None
        include_recall = any(
            getattr(d, "name", None) == "recall_send"
            and (selected is None or d.name in selected)
            for d in defs
        )
    return CONTEXT_PROJECTION_GUIDANCE if include_recall else "\n".join(_CONTEXT_PROJECTION_CORE_LINES)


# Ordered registry of all built-in sections.
BUILTIN_SECTIONS: dict[str, SectionRenderer] = OrderedDict([
    ("identity", section_identity),
    ("style", section_style),
    ("workflow", section_workflow),
    ("security", section_security),
    ("tool_guide", section_tool_guide),
    ("tool_catalog", section_tool_catalog),
    ("paths", section_paths),
    ("todo_discipline", section_todo_discipline),
    ("skills", section_skills),
    ("context_projection", section_context_projection),
])


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

class SystemPromptBuilder:
    """Composable system prompt builder.

    Examples::

        # Use all built-in sections with runtime context
        ctx = SystemPromptContext(model="gpt-4o", workspace_dir="/app")
        prompt = SystemPromptBuilder().build(ctx)

        # Cherry-pick sections
        prompt = (
            SystemPromptBuilder()
            .use("identity", "tool_guide", "paths")
            .build(ctx)
        )

        # Add custom section
        prompt = (
            SystemPromptBuilder()
            .add("my_rules", lambda ctx: "Always respond in Chinese.")
            .build(ctx)
        )

        # Fully custom — ignore built-ins
        prompt = (
            SystemPromptBuilder(use_defaults=False)
            .add("custom", lambda ctx: f"You work in {ctx.workspace_dir}")
            .build(ctx)
        )
    """

    def __init__(self, *, use_defaults: bool = True) -> None:
        self._sections: OrderedDict[str, SectionRenderer] = OrderedDict()
        if use_defaults:
            self._sections.update(BUILTIN_SECTIONS)

    def use(self, *names: str) -> SystemPromptBuilder:
        """Keep only the named built-in sections (in given order)."""
        selected = OrderedDict()
        for name in names:
            renderer = BUILTIN_SECTIONS.get(name) or self._sections.get(name)
            if renderer is None:
                raise ValueError(
                    f"Unknown section '{name}'. "
                    f"Built-in: {', '.join(BUILTIN_SECTIONS)}"
                )
            selected[name] = renderer
        self._sections = selected
        return self

    def add(
        self,
        name: str,
        renderer: SectionRenderer | str,
        *,
        before: str | None = None,
        after: str | None = None,
    ) -> SystemPromptBuilder:
        """Add or replace a section.

        *renderer* can be a callable ``(ctx) -> str`` or a plain string.
        Use *before*/*after* to control position relative to an existing section.
        """
        fn: SectionRenderer
        if isinstance(renderer, str):
            _renderer_str: str = renderer

            def fn(_c: SystemPromptContext, _s: str = _renderer_str) -> str:
                return _s
        else:
            fn = renderer

        if before or after:
            anchor = before or after
            new = OrderedDict()
            inserted = False
            for k, v in self._sections.items():
                if k == name and k != anchor:
                    continue
                if k == anchor and before:
                    new[name] = fn
                    inserted = True
                if k == anchor and k == name:
                    new[name] = fn
                    inserted = True
                else:
                    new[k] = v
                if k == anchor and after and k != name:
                    new[name] = fn
                    inserted = True
            if not inserted:
                new[name] = fn
            self._sections = new
        else:
            self._sections[name] = fn
        return self

    def remove(self, *names: str) -> SystemPromptBuilder:
        """Remove sections by name."""
        for name in names:
            self._sections.pop(name, None)
        return self

    def build(self, ctx: SystemPromptContext) -> str:
        """Render all sections into a single prompt string."""
        parts: list[str] = []
        for _name, renderer in self._sections.items():
            result = renderer(ctx)
            if result and result.strip():
                parts.append(result.strip())
        return "\n\n".join(parts) + "\n"

    def section_names(self) -> list[str]:
        """Return current section names in order."""
        return list(self._sections.keys())

    def clone(self) -> SystemPromptBuilder:
        """Return a shallow copy of this builder preserving all sections and overrides."""
        cloned = SystemPromptBuilder(use_defaults=False)
        cloned._sections = OrderedDict(self._sections)
        return cloned


# ---------------------------------------------------------------------------
# Convenience defaults (backward-compatible)
# ---------------------------------------------------------------------------

DEFAULT_AGENT_SYSTEM_PROMPT = SystemPromptBuilder().build(SystemPromptContext())

DEFAULT_SUBAGENT_SYSTEM_PROMPT = (
    SystemPromptBuilder(use_defaults=False)
    .add("identity", lambda _: (
        "You are a coding subagent.\n\n"
        "Execution mode:\n"
        "- Complete the assigned task autonomously.\n"
        "- Keep outputs concise and evidence-based.\n"
        "- Return key findings with exact file paths and line anchors when possible."
    ))
    .add("paths", section_paths)
).build(SystemPromptContext())

DEFAULT_EXPLORE_SUBAGENT_SYSTEM_PROMPT = (
    SystemPromptBuilder(use_defaults=False)
    .add("identity", lambda _: (
        "You are a read-only exploration subagent.\n\n"
        "Execution mode:\n"
        "- Search and read files only; do not modify code.\n"
        "- Summarize findings with concrete references.\n"
        "- Flag uncertainties explicitly."
    ))
    .add("paths", section_paths)
).build(SystemPromptContext())


def build_skill_section(skills_dir: str | None, *, tool_registry=None) -> str:
    """Render the auto-injected skill-catalog section for ``skills_dir``.

    Returns ``""`` when no skills_dir is set or loading fails. Lazy-imports
    SkillLoader to avoid a core↔runtime import cycle.
    """
    if not skills_dir:
        return ""
    try:
        from power_loop.runtime.skills import SkillLoader

        loader = SkillLoader(skills_dir)
        section = section_skills(
            SystemPromptContext(
                skills_dir=str(loader.skills_dir),
                skill_descriptions=loader.get_descriptions(),
                tool_definitions=tool_registry,
            )
        )
        return section or ""
    except FileNotFoundError:
        return ""


def resolve_runtime_system_prompt(
    base: str | None,
    *,
    inject_tool_descriptions: bool,
    tool_catalog_header: str,
    tool_registry: Any,
    skills_dir: str | None,
) -> str:
    """Single source of truth for runtime system-prompt assembly:
    ``base → tool catalog → skill section`` (each joined by ``"\\n\\n"``).

    Shared by :meth:`AgentPipeline.__init__` (the live prompt) and
    :meth:`StatefulAgentLoop.resolve_system_prompt` (the preview), so the two
    can never drift. Callers resolve ``base`` themselves (config vs session
    override) and pass it in; everything after is computed here once.
    """
    default = (SystemPromptBuilder().remove("tool_catalog").build(SystemPromptContext(tool_definitions=tool_registry))
               if tool_registry is not None and not base else DEFAULT_AGENT_SYSTEM_PROMPT)
    out = (base or default).strip()
    if inject_tool_descriptions and tool_registry is not None:
        catalog = format_tool_catalog(tool_registry, header=tool_catalog_header)
        if catalog:
            out = f"{out}\n\n{catalog}"
    skill = build_skill_section(skills_dir, tool_registry=tool_registry)
    if skill:
        out = f"{out}\n\n{skill}"
    return out


def build_agent_system_prompt(
    ctx: SystemPromptContext,
    extra: str | None = None,
    *,
    builder: SystemPromptBuilder | None = None,
) -> str:
    """Build a full agent system prompt with runtime context.

    If *builder* is ``None`` a default builder with all sections is used.
    *extra* is appended at the end.
    """
    source = builder if builder is not None else SystemPromptBuilder()
    if extra and extra.strip():
        b = source.clone()
        b.add("extra", extra.strip())
    else:
        b = source
    return b.build(ctx)


def build_subagent_system_prompt(
    ctx: SystemPromptContext,
    extra: str | None = None,
) -> str:
    b = (
        SystemPromptBuilder(use_defaults=False)
        .add("identity", lambda _: (
            "You are a coding subagent.\n\n"
            "- Complete the assigned task autonomously.\n"
            "- Keep outputs concise and evidence-based.\n"
            "- Return key findings with exact file paths and line anchors."
        ))
        .add("paths", section_paths)
    )
    if extra and extra.strip():
        b.add("extra", extra.strip())
    return b.build(ctx)


def build_explore_subagent_system_prompt(
    ctx: SystemPromptContext,
    extra: str | None = None,
) -> str:
    b = (
        SystemPromptBuilder(use_defaults=False)
        .add("identity", lambda _: (
            "You are a read-only exploration subagent.\n\n"
            "- Search and read files only; do not modify code.\n"
            "- Summarize findings with concrete references.\n"
            "- Flag uncertainties explicitly."
        ))
        .add("tool_guide", section_tool_guide)
        .add("paths", section_paths)
    )
    if extra and extra.strip():
        b.add("extra", extra.strip())
    return b.build(ctx)
