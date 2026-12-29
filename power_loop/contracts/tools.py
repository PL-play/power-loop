from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from power_loop.contracts.context_policy import ToolContextPolicy
from power_loop.runtime.pricing import BillingReceipt, PricingSpec


@dataclass(frozen=True)
class ToolResult:
    """Model-visible content and separate, host-only provider billing facts."""

    content: Any
    billing_receipt: BillingReceipt | None = None

    def __post_init__(self):
        if self.billing_receipt is not None and not isinstance(self.billing_receipt, BillingReceipt):
            raise TypeError('billing_receipt must be BillingReceipt or None')


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    required_params: tuple[str, ...] = ()
    #: Optional self-projection for the send-context layer: ``project(args, result)`` returns
    #: a compact summary (dict or str) of one tool call for the projected history, so each
    #: tool decides what matters (a file tool → its path, bash → exit+head, …). A
    #: ``HistoryProjector`` calls it when present and falls back to truncation otherwise.
    #: ``result`` is ``None`` when the call produced no result row (unfinished/failed) — distinct
    #: from a produced-but-empty ``""``. ``compare=False`` keeps ToolDefinition equality/hash
    #: independent of the callable.
    project: Callable[[Mapping[str, Any], str | None], dict[str, Any] | str] | None = field(
        default=None, compare=False
    )
    #: 6.8.0：标记本工具可被 ``background_run(action="tool")`` 异步执行（无副作用、可安全
    #: 并发/重跑的长耗时调用，如生成图像、抓网页）。标记后，只要 background_run 同在
    #: 工具集里，渲染给模型的描述会自动追加「可异步」用法后缀（registry.to_openai_tools）。
    #:
    #: 6.15.0：支持 **action 粒度**。很多多义工具在同一个入口下既有只读 action 也有写
    #: action（``design_reference`` 的 ``get``/``list`` 只读、``freeze`` 写），工具级的
    #: 一个布尔值只能二选一：整体不标 → 纯读的那几个 action 也没法并发；整体标上 → 写
    #: action 会被并发或被后台重跑。给一组 action 名即可只放行这几个：
    #:
    #:     async_capable=frozenset({"get", "list", "download"})
    #:
    #: ``True`` 仍表示整个工具都可异步，``False`` 表示都不可——旧写法完全不受影响。
    async_capable: bool | frozenset[str] = False
    #: 任务被停止（design/124 §8.4）时本工具怎么收尾：
    #:
    #: - ``"finish"``（默认）：最多等 ``finish_tool_s`` 拿到真实结果。
    #: - ``"abort"``：立即取消。只给可以安全重跑、取消后不留半截副作用的工具。
    #: - ``"background"``：作为独立后台任务执行；停止时最多等 ``subtask_s`` 让它自己收尾。
    #:
    #: 加急消息不打断正在执行的工具，只让同一批里还没开始的调用不再开始。
    interrupt: str = "finish"
    context_policy: ToolContextPolicy | None = None
    #: Optional presentation metadata; neither field grants execution authority.
    usage_hint: str = ""
    background_hint: bool = True
    # Required at registration, separate from the model-facing tool schema.
    pricing: PricingSpec | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if type(self.usage_hint) is not str or len(self.usage_hint) > 4096:
            raise TypeError("usage_hint must be a string of at most 4096 characters")
        if type(self.background_hint) is not bool:
            raise TypeError("background_hint must be bool")
        if self.context_policy is not None and not isinstance(self.context_policy, ToolContextPolicy):
            raise TypeError("context_policy must be ToolContextPolicy or None")
        if self.interrupt not in ("finish", "abort", "background"):
            raise ValueError(
                f"ToolDefinition.interrupt must be finish/abort/background, got {self.interrupt!r}")

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.input_schema),
            },
        }


DEFAULT_REQUIRED_PARAMS: dict[str, tuple[str, ...]] = {
    "write_file": ("path", "content"),
    "read_file": ("path",),
    "edit_file": ("path", "old_text", "new_text"),
    "apply_patch": ("path", "patch"),
    "bash": ("command",),
    "glob": ("pattern",),
    "grep": ("pattern",),
    "load_skill": ("name",),
    "todo": ("items",),
    "background_run": ("action",),
    # schedule_wakeup 的 action 不再必填（6.13.0）：模型按「给了 delay_seconds+note 就是排闹钟」的
    # 直觉省略它，被硬拒后每次白烧一轮（实测高频触发参数校验失败，且同族的
    # schedule_followup 的 operation 本来就可省略）。改由 handler 从参数形状推断，见 default_tools。
    "note": ("action",),
    "web_search": ("query",),
    "generate_image": ("prompt",),
    "edit_image": ("image_paths", "prompt"),
}


def validate_tool_args(tool_name: str | ToolDefinition, args: Mapping[str, Any]) -> str | None:
    """Validate an explicit definition, or the legacy default-catalog shorthand.

    The string form only describes that catalog; it is never a registry lookup,
    lifecycle classification or execution gate. Runtime callers must validate
    their actual ToolRegistry registration, including renamed/overridden tools.
    """
    required: tuple[str, ...] | None
    if isinstance(tool_name, ToolDefinition):
        required = tuple(dict.fromkeys((*tool_name.required_params, *tool_name.input_schema.get('required', ()))))
        tool_name = tool_name.name
    else:
        required = DEFAULT_REQUIRED_PARAMS.get(tool_name)
    if not required:
        return None
    missing = [param for param in required if param not in args]
    if not missing:
        return None
    req = ", ".join(required)
    miss = ", ".join(missing)
    return (
        f"Error: missing required parameter(s): {miss}. "
        f"{tool_name} requires: {req}. "
        "Please provide all required parameters as a valid JSON object."
    )
