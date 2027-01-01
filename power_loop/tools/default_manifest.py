from __future__ import annotations

from collections.abc import Sequence

from power_loop.contracts.context_policy import ToolContextPolicy
from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.pricing import Free

DEFAULT_TOOL_DEFINITIONS: list[ToolDefinition] = [
    ToolDefinition(pricing=Free("local"),
        usage_hint="create or overwrite a UTF-8 text file with complete content ('path' and 'content' required).",
        name="write_file",
        description=(
            "Create a new UTF-8 text file or overwrite an existing one with the complete provided content. "
            "Parent directories are created automatically. Set overwrite=false to refuse overwriting an existing file."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path, absolute workspace path, or @workspace/..."},
                "content": {"type": "string", "description": "Complete UTF-8 file content to write."},
                "overwrite": {
                    "type": "boolean",
                    "description": "Whether an existing file may be overwritten. Defaults to true.",
                },
            },
            "required": ["path", "content"],
        },
        required_params=("path", "content"),
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint='returns numbered lines ("  1|code"). Use offset/limit for large files. Pass a directory path to list contents.',
        background_hint=False,
        name="read_file",
        description=(
            "Read a UTF-8 text file with stable line numbers, or list a directory. "
            "Large files are paged by line range using offset and limit. "
            "Binary-looking files are refused."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path, absolute workspace path, or @workspace/..."},
                "offset": {"type": "integer", "description": "1-based starting line. Defaults to 1."},
                "limit": {"type": "integer", "description": "Maximum number of lines to return."},
            },
            "required": ["path"],
        },
        required_params=("path",),
        # 可异步：纯只读。单次快，但一轮里读 8 个文件时并发才有意义——真实日志里一个 send 把 read_file 摊成 8 轮（design/95）
        async_capable=True,
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint='str_replace (old_text -> new_text). old_text must be unique — include more context if ambiguous. Set replace_all=true to replace every occurrence.',
        name="edit_file",
        description=(
            "Replace text in an existing UTF-8 file using an exact, unique old_text snippet. Include enough surrounding "
            "context so old_text matches once, or set replace_all=true to replace every occurrence. "
            "Preserves BOM and dominant line endings and returns a diff."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File to edit."},
                "old_text": {"type": "string", "description": "Exact current text to replace. Must not be empty."},
                "new_text": {"type": "string", "description": "Replacement text."},
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every exact occurrence instead of requiring uniqueness. Defaults to false.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
        required_params=("path", "old_text", "new_text"),
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint='apply unified-diff hunks using @@ context lines and +/- line changes.',
        name="apply_patch",
        description=(
            "Apply one or more unified-diff style hunks to an existing file. Each hunk includes context "
            "lines beginning with a space, deleted lines beginning with '-', and added lines beginning with '+'. Ambiguous "
            "or non-matching hunks are rejected."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File to patch."},
                "patch": {
                    "type": "string",
                    "description": "Unified diff hunks, e.g. @@ -1,2 +1,2 @@ followed by context/delete/add lines.",
                },
            },
            "required": ["path", "patch"],
        },
        required_params=("path", "patch"),
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint='persistent bash session — cwd and env vars survive across calls. Set restart=true to reset.',
        name="bash",
        description=(
            "Run a shell command in a persistent bash session rooted at the workspace. Output is truncated, timeouts restart "
            "the shell to prevent leftover commands, and obviously dangerous privileged/device-level commands are blocked. Set "
            "restart=true to reset the session."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run."},
                "description": {"type": "string", "minLength": 1, "maxLength": 1000, "description": "One sentence describing the purpose. Required by context policy v2; retained in archives."},
                "context_policy": {"type": "string", "enum": ["retire", "keep"], "default": "retire", "description": "Default retire. keep only for reading persistent instructions/skills needed throughout this send; not tests, listings, logs or temporary findings. keep is soft protection: capacity fallback can archive it."},
                "restart": {"type": "boolean", "description": "Restart the persistent bash session instead of running command."},
                "timeout": {"type": "integer", "description": "Seconds to wait before timing out. Range: 1-600."},
            },
            "required": ["command"],
        },
        required_params=("command",),
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint="find files or directories by glob pattern (e.g. '*.py', '**/*.ts').",
        background_hint=False,
        name="glob",
        description=(
            "Find files or directories by glob pattern, sorted by modification time newest first. "
            "A bare name like '*.py' searches recursively as '**/*.py'. Common bulky directories such "
            "as .git, node_modules, build, and dist are skipped. Hidden paths are skipped unless include_hidden=true or the "
            "pattern explicitly mentions a hidden segment."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern. Bare filenames are searched recursively."},
                "path": {"type": "string", "description": "Directory to search. Defaults to workspace root."},
                "max_results": {"type": "integer", "description": "Maximum paths to return. Defaults to 100, max 500."},
                "include_hidden": {"type": "boolean", "description": "Include hidden files and directories. Defaults to false."},
            },
            "required": ["pattern"],
        },
        required_params=("pattern",),
        # 可异步：纯只读的路径匹配（design/95）
        async_capable=True,
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint='search UTF-8 file contents by regex or literal string, with optional include glob filter.',
        background_hint=False,
        name="grep",
        description=(
            "Search UTF-8 text file contents by regex, returning file:line:content matches with workspace scoping, "
            "result caps, and binary/bulky directory filtering. "
            "Use include for a glob filter such as '*.py' or 'src/**/*.ts', or set literal=true for plain-text matching."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern unless literal=true."},
                "path": {"type": "string", "description": "File or directory to search. Defaults to workspace root."},
                "include": {"type": "string", "description": "Optional glob filter, e.g. '*.py' or 'src/**/*.ts'."},
                "max_results": {"type": "integer", "description": "Maximum matches to return. Defaults to 50, max 500."},
                "literal": {"type": "boolean", "description": "Treat pattern as plain text instead of regex. Defaults to false."},
                "case_sensitive": {"type": "boolean", "description": "Case-sensitive search. Defaults to true."},
                "include_hidden": {"type": "boolean", "description": "Include hidden files and directories. Defaults to false."},
            },
            "required": ["pattern"],
        },
        required_params=("pattern",),
        # 可异步：纯只读的内容检索（design/95）
        async_capable=True,
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint="load a skill's full content by name.",
        background_hint=False,
        name="load_skill",
        context_policy=ToolContextPolicy(insend_fuse="preserve"),
        description="Load the full content of a skill by name.",
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string"},
            },
            "required": ["name"],
        },
        required_params=("name",),
        # 可异步：只读：把技能文件读进来（design/95）
        async_capable=True,
    ),
    ToolDefinition(pricing=Free("local"),
        usage_hint='update the session task checklist (replaces the full list). At most one owner="self" item may be in_progress.',
        name="todo",
        description=(
            "Update the session's structured task checklist (replaces the full list, max 20 items). "
            "Each item has status ('pending' | 'in_progress' | 'completed') and owner ('self' | 'background' | 'subagent' | 'workflow'). "
            "At most one item with owner='self' may have status='in_progress'. "
            "Delegated items (owner != 'self') require a non-empty ref (task_id / run_id / sub_session_id)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                            "owner": {
                                "type": "string",
                                "enum": ["self", "background", "subagent", "workflow"],
                                "description": "谁在做（缺省 self）。不是 self 就必须给 ref。",
                            },
                            "ref": {
                                "type": "string",
                                "description": "派出去的句柄：background 的 task_id / workflow 的 run id / 子 agent 的会话 id。",
                            },
                        },
                        "required": ["id", "text", "status"],
                    }
                }
            },
            "required": ["items"],
        },
        required_params=("items",),
    ),
    ToolDefinition(pricing=Free("local"),
        name="note",
        description=(
            "Manage durable per-session notes that survive context projection & compaction (action: 'add' | 'update' | 'delete' | 'list'). "
            "Supports optional semantic key for in-place upsert/lookup, pinned notes (protected from eviction/budget elision), "
            "and optional ttl_minutes expiry (pass 0 on update to clear expiry)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "update", "delete", "list"],
                    "description": "Operation to perform.",
                },
                "note_id": {
                    "type": "integer",
                    "description": "Note #id for update/delete (optional when `key` is provided).",
                },
                "key": {
                    "type": "string",
                    "description": "Optional semantic key (<=64 single-line chars) for in-place upsert on add/update, or target lookup on update/delete.",
                },
                "content": {
                    "type": "string",
                    "description": "Required for add; optional replacement text for update.",
                },
                "pinned": {
                    "type": "boolean",
                    "description": "Optional pin state for add/update.",
                },
                "ttl_minutes": {
                    "type": "integer",
                    "description": "Optional auto-expiry in minutes (1..43200) for temporary hypotheses/reminders; pass 0 on update to clear expiry.",
                },
            },
            "required": ["action"],
        },
        required_params=("action",),
    ),
    ToolDefinition(pricing=Free("local"),
        name="schedule_wakeup",
        description=(
            "Schedule, list, or cancel durable future wake-up timers for this session (action: 'schedule' | 'list' | 'cancel'; inferred from args if omitted). "
            "action=schedule arms a wake-up returning note after delay_seconds; every_seconds repeats until cancelled. "
            "On sub-agents, after_delivery=false (default) suspends task delivery until the timer fires; "
            "after_delivery=true arms a post-delivery timer that does not block current task delivery. "
            "action=list shows active wake-ups; action=cancel disarms timer_id. "
            "Available to main and sub-agent sessions (not workflow leaves)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["schedule", "list", "cancel"],
                    "description": "Operation to perform.",
                },
                "delay_seconds": {"type": "integer", "description": "Required for action=schedule: seconds until the FIRST fire (min 5, max 30 days)."},
                "note": {"type": "string", "description": "Required for action=schedule: what future-you should do when woken. Be specific."},
                "every_seconds": {"type": "integer", "description": "Optional for action=schedule: repeat every N seconds after each fire (fixed-delay) until cancelled. Omit for one-shot."},
                "after_delivery": {
                    "type": "boolean",
                    "description": "Optional for action=schedule (default false): on a sub-agent session, set true for post-delivery follow-up checks so this timer does NOT block delivering your current result to the parent and is NOT cancelled upon delivery.",
                },
                "timer_id": {"type": "integer", "description": "Required for action=cancel: the #id from action=list or the schedule confirmation."},
            },
            "required": [],
        },
        required_params=(),
    ),
    ToolDefinition(pricing=Free("local"),
        name="current_time",
        description="Return the current local date, time, weekday, and UTC timestamp.",
        input_schema={"type": "object", "properties": {}},
    ),
    ToolDefinition(pricing=Free("local"),
        background_hint=False,
        name="recall_compacted",
        description=(
            "Retrieve original messages that context compaction folded out ('compacted_out') in this session. "
            "Read-only; filter by case-insensitive substring query and/or from_seq/to_seq range; "
            "limit caps how many are returned (most recent first)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Case-insensitive substring to match in folded message content."},
                "from_seq": {"type": "integer", "description": "Only return folded messages with seq >= this."},
                "to_seq": {"type": "integer", "description": "Only return folded messages with seq <= this."},
                "limit": {"type": "integer", "description": "Max messages to return (most recent first). Default 20, max 50."},
            },
        },
        required_params=(),
        # 可异步：只读：回看被折叠掉的历史（design/95）
        async_capable=True,
    ),
    ToolDefinition(pricing=Free("local"),
        background_hint=False,
        name="recall_send",
        description=(
            "Read stored messages or projections from your session or a direct child (including full "
            "original call arguments & tool output for any [History digest · send #N] or [archived from send #N seq=S] entry). "
            "Use sub_session from spawn_agent; source='messages' with seq=N reads one original, "
            "source='projection' with id=N reads one projection; ids=[lo,hi] lists a range. "
            "Defaults: 20 records, 8000 characters; follow next_cursor for lists or "
            "next_char_offset for one record. output_file exports all selected stored records "
            "as JSONL to a NEW workspace file and returns only its path/count. Never re-executes tools."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "sub_session": {"type": "string", "description": "Direct child session_id from spawn_agent. Omit for your own session; ownership is checked."},
                "source": {"type": "string", "enum": ["messages", "projection"], "default": "messages", "description": "messages=original records (seq); projection=stored summaries (id)."},
                "ids": {"type": "array", "items": {"oneOf": [{"type": "integer", "minimum": 1}, {"type": "string", "pattern": "^[0-9]+$"}]}, "minItems": 2, "maxItems": 2, "description": "Inclusive [start,end] from messages (seq) or projection (id). Decimal strings preserve precision. Do not combine with seq/id."},
                "seq": {"oneOf": [{"type": "integer", "minimum": 1}, {"type": "string", "pattern": "^[0-9]+$"}], "description": "One original message; source=messages. Accepts a decimal string."},
                "id": {"oneOf": [{"type": "integer", "minimum": 1}, {"type": "string", "pattern": "^[0-9]+$"}], "description": "One projection record; source=projection. Accepts a decimal string."},
                "send_index": {"type": "integer", "minimum": 1, "description": "Existing #N send coordinate. Selects its records; may combine with seq, not ids."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20, "description": "Maximum listed records per page, also bounded by char_limit. File export includes the full selection."},
                "cursor": {"type": "string", "description": "next_cursor from a list; repeat the same session/source/selection."},
                "char_offset": {"type": "integer", "minimum": 0, "description": "For one record: next_char_offset (default 0)."},
                "char_limit": {"type": "integer", "minimum": 256, "maximum": 32000, "description": "Total text budget per response, default 8000; not per listed record."},
                "output_file": {"type": "string", "description": "Export full selected records as UTF-8 JSONL to this new workspace-relative path; existing files are refused. Omit cursor/char_offset/char_limit."},
                "group_id": {"type": "string", "description": "Existing archived group; requires send_index. Omit item to list members."},
                "offset": {"type": "integer", "minimum": 0, "description": "Archived group member offset, default 0."},
                "item": {"type": "integer", "minimum": 0, "description": "Archived group member index; requires group_id and send_index."},
            },
        },
        required_params=(),
        async_capable=True,
    ),
    ToolDefinition(pricing=Free("composite"),
        name="view_image",
        description=(
            "Attach one workspace image file (png / jpg / webp / gif / bmp) to the next model turn for visual inspection. "
            "Returns an error if the current model does not support image input."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path, absolute workspace path, or @workspace/..."},
                "question": {"type": "string", "description": "Optional: what to look for — shown with the image."},
            },
            "required": ["path"],
        },
        required_params=("path",),
    ),
    ToolDefinition(pricing=Free("composite"),
        usage_hint='action=run/tool submits a background task asynchronously; action=check/list/wait/cancel manages tasks.',
        name="background_run",
        description=(
            "Run a shell command or async-capable tool in an isolated background session whose result is delivered automatically on completion. "
            "Actions: 'run' (shell command), 'tool' (named async-capable tool + args), 'check' (status/output by task_id), "
            "'list' (all tasks), 'wait' (block until task_ids or all running tasks finish, bounded by timeout_s), 'cancel' (stop task_id)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    # list = check 不带 task_id 的显式别名（6.17.0）。原来「列出全部」这件事
                    # 藏在「check 不带参数」这个隐式约定里，模型要先知道才用得上——同一件事
                    # 该只有一个名字（design/96 §6.4）。
                    "enum": ["run", "tool", "check", "list", "wait", "cancel"],
                    "description": "Operation to perform.",
                },
                "command": {"type": "string", "description": "Required for action=run: shell command to execute."},
                "tool": {"type": "string", "description": "Required for action=tool: name of an async-capable tool (marked in its description)."},
                "args": {"type": "object", "description": "action=tool: the tool's arguments, exactly as you would pass them when calling it directly."},
                "task_id": {"type": "string", "description": "For action=check/cancel: original task ID."},
                "task_ids": {"type": "array", "items": {"type": "string"}, "description": "For action=wait: tasks to wait for; omit to wait for all your running tasks."},
                "timeout_s": {"type": "number", "description": "For action=wait: give up waiting after this many seconds (default 600, max 3600); tasks keep running."},
            },
            "required": ["action"],
        },
        required_params=("action",),
    ),
]

# Indexed lookup for selective registration.
DEFAULT_TOOL_DEFINITIONS_MAP: dict[str, ToolDefinition] = {d.name: d for d in DEFAULT_TOOL_DEFINITIONS}

# ---------------------------------------------------------------------------
# Tool presets (matching zero-code's BASE_TOOLS / EXPLORE_TOOLS categories)
# ---------------------------------------------------------------------------

# Core coding tools — the minimal set for an agent that reads, writes, and runs code.
CORE_TOOL_NAMES: tuple[str, ...] = (
    "bash",
    "read_file",
    "write_file",
    "edit_file",
    "apply_patch",
    "glob",
    "grep",
    "load_skill",
)

# Read-only / exploration tools — no file mutation.  Matches zero-code EXPLORE_TOOLS.
EXPLORE_TOOL_NAMES: tuple[str, ...] = (
    "bash",
    "read_file",
    "glob",
    "grep",
    "load_skill",
)

# Full set — everything including todo and background tasks.
FULL_TOOL_NAMES: tuple[str, ...] = tuple(d.name for d in DEFAULT_TOOL_DEFINITIONS)

TOOL_PRESETS: dict[str, tuple[str, ...]] = {
    "core": CORE_TOOL_NAMES,
    "explore": EXPLORE_TOOL_NAMES,
    "full": FULL_TOOL_NAMES,
}


def get_tool_definitions(
    *,
    preset: str | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
) -> list[ToolDefinition]:
    """Return a filtered list of default tool definitions.

    Priority: *include* > *preset* > all.
    *exclude* is applied last regardless.

    Args:
        preset: One of "core", "explore", "full".
        include: Explicit tool names to include (ignores preset).
        exclude: Tool names to drop from the result.
    """
    if include is not None:
        names = list(include)
    elif preset is not None:
        names_tuple = TOOL_PRESETS.get(preset)
        if names_tuple is None:
            raise ValueError(f"Unknown preset '{preset}'. Choose from: {', '.join(TOOL_PRESETS)}")
        names = list(names_tuple)
    else:
        names = [d.name for d in DEFAULT_TOOL_DEFINITIONS]

    if exclude:
        exclude_set = set(exclude)
        names = [n for n in names if n not in exclude_set]

    result: list[ToolDefinition] = []
    for name in names:
        defn = DEFAULT_TOOL_DEFINITIONS_MAP.get(name)
        if defn is None:
            raise ValueError(f"Unknown default tool: '{name}'")
        result.append(defn)
    return result
