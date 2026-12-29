"""Opt-in independent text previews; originals remain in the audit store."""
from __future__ import annotations

import json

from power_loop.contracts.context_policy import ToolContextPolicy


def truncate_pair(raw: str, result: str, policy: ToolContextPolicy, recall: str) -> tuple[str, str] | None:
    from power_loop.runtime.representation import (
        _clean_args_dict,
        has_legacy_placeholder,
        summarize_tool_args,
    )

    args = json.loads(raw)
    if not isinstance(args, dict) or has_legacy_placeholder(args):
        return None
    output = result
    # Bash archives can expose a bounded preview; only use a complete capture.
    try:
        receipt = json.loads(result)
    except (ValueError, TypeError):
        receipt = None
    if isinstance(receipt, dict) and 'capture_complete' in receipt:
        if not receipt.get('capture_complete') or receipt.get('truncated') or not isinstance(receipt.get('output'), str):
            return None
        output = receipt['output']
        if receipt.get('output_chars', len(output)) != len(output):
            return None
    a, r = policy.argument_max_chars, policy.result_max_chars
    clip_a = policy.argument_truncation_enabled and a is not None and len(raw) > a
    clip_r = policy.result_truncation_enabled and r is not None and len(output) > r
    if not clip_a and not clip_r:
        return None

    # Anti-imitation Plan B (Design 288 Rev.4): NEVER emit synthetic keys or partial/stripped
    # schema arguments inside assistant.tool_calls[].function.arguments. When arguments exceed the
    # budget, emit "{}" on the assistant side and carry the concise Memory Cue + recall coordinate
    # on the role="tool" output side.
    new_raw = "{}" if clip_a else raw
    notices: list[str] = []
    if clip_a:
        clean_args = _clean_args_dict(args)
        safe_args = {k: v for k, v in clean_args.items() if not has_legacy_placeholder(v)}
        cue = summarize_tool_args(safe_args, preview_chars=64, max_summary_chars=160) if safe_args else ""
        cue_part = f"；input: {cue}" if cue else ""
        notices.append(f"参数已归档（原{len(raw)}字符{cue_part}）；{recall}")
    if clip_r:
        body = output[:r]
        notices.append(f"输出已截断，仅保留前{r}字符（原{len(output)}字符）；不是完整原文；{recall}")
    else:
        body = result
    new_result = f"{body}\n[" + " | ".join(notices) + "]" if notices else body
    return new_raw, new_result


def bash_exit(result: str) -> str:
    """The exit line bash writes first (``exit_code=N``, maybe with a timeout note), or ''."""
    first = (result or '').split('\n', 1)[0]
    return first if first.startswith('exit_code=') else ''


def truncate_bash(arguments: dict, result: str, policy: ToolContextPolicy, recall: str) -> tuple[str, str] | None:
    """In-send bash view (Design 288 Rev.4 Plan B): NEVER place truncated command text or partial
    schema keys inside assistant.tool_calls; keep verbatim arguments when within budget, or emit
    "{}" and carry description/command-length/output cues on the role="tool" side."""
    from power_loop.runtime.tool_context import recall_note
    command = str(arguments.get('command') or '')
    description = str(arguments.get('description') or '')
    exit_line = bash_exit(result)
    output = result.split('\n', 1)[1] if exit_line and '\n' in result else ('' if exit_line else result)
    a, r = policy.argument_max_chars, policy.result_max_chars
    clip_a = policy.argument_truncation_enabled and a is not None and len(command) > a
    clip_r = policy.result_truncation_enabled and r is not None and len(output) > r
    if not clip_a and not clip_r:
        return None
    new_raw = "{}" if clip_a else json.dumps(arguments, ensure_ascii=False, separators=(',', ':'))
    header_parts: list[str] = []
    if clip_a:
        desc_prefix = f"{description} — " if description else ""
        header_parts.append(f"[{desc_prefix}command archived ({len(command)} chars)]")
    body = output[:r] + f'…（输出共 {len(output)} 字，只留前 {r} 字）' if clip_r else output
    text = '\n'.join(x for x in (*header_parts, exit_line, body, recall_note(recall)) if x)
    return new_raw, text


def truncate_view(name: str, raw: str, arguments: dict, result: str, policy: ToolContextPolicy,
                  recall: str) -> tuple[str, str] | None:
    # Compatibility helper: names carry no presentation authority.
    return truncate_pair(raw, result, policy, recall)
