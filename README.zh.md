# power-loop

**基于关系型数据库的嵌入式持久化 Agent 执行内核。**

[![PyPI version](https://img.shields.io/pypi/v/power-loop?color=3775a9&label=PyPI)](https://pypi.org/project/power-loop/)
[![npm version](https://img.shields.io/npm/v/@power-loop/sdk?color=cb3837&label=npm)](https://www.npmjs.com/package/@power-loop/sdk)
[![CI](https://github.com/PL-play/power-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/PL-play/power-loop/actions/workflows/ci.yml)
[![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Zero Core Dependencies](https://img.shields.io/badge/core-pure%20stdlib%20(zero%20deps)-003b57)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[English](README.md) · [可运行示例 (`examples/`)](examples/) · [专题文档 (`docs/`)](docs/) · [语言无关规范 (`power-loop-spec`)](https://github.com/PL-play/power-loop-spec) · [TypeScript SDK (`power-loop-ts`)](https://github.com/PL-play/power-loop-ts)

---

**一套内核，两种尺度。** 既可以按工作区嵌入式挂载单个 SQLite 文件（纯 Python 标准库 `sqlite3`，核心零第三方依赖），也可以直接跑在多 Worker 的 PostgreSQL 16 / MySQL 8.4 集群上并通过 `owner_epoch` 租约围栏防脑裂——共用同一套 **6 张 SQL 表**，无需外部编排集群，不依赖 Redis。

| 核心维度 | 工程保证 |
|---|---|
| **Schema 体量** | **6 张表**（`pl_*`，Schema 18）统一承载会话、子 Agent 树、定时器、工作流、上下文投影与笔记/待办 |
| **每额外工具轮控制面 SQL** | **`+0`** —— 严格的每轮 SQL 预算在 SQLite / PostgreSQL 16 / MySQL 8.4 三库持续门禁验证 |
| **并发防脑裂** | **`owner_epoch` 租约围栏** —— 节点崩溃接管后，旧节点滞后写入被原子拦死（`SessionLeaseLost`） |
| **跨语言实时互操作** | **Python ↔ TypeScript 同库直连** —— 双语言 Worker 与 Client 直接读写同一份数据库表 |
| **核心运行时依赖** | **0 个必需依赖** —— 核心为纯 Python 标准库；LLM 传输层、数据库驱动、YAML、MCP、OTel 均按需可选安装 |

```mermaid
flowchart LR
  Host["你的 Python 进程 (FastAPI · CLI · 后端 Worker)"] --> Kernel["power-loop (Client · Worker · Timers · YAML DAG)"]
  Kernel -->|"可插拔传输层 (OpenAI · Anthropic · 自定义)"| LLM["OpenAI 兼容 / Anthropic API"]
  Kernel -->|"16 个内置工具 + Stdio MCP"| Tools["Shell · 文件 · 笔记 · 子 Agent · 黑板"]
  Kernel <-->|"6 张表 (pl_*) · owner_epoch 围栏"| DB[("SQLite (stdlib) · PostgreSQL 16 · MySQL 8.4")]
  TS["TypeScript Worker (@power-loop/sdk)"] <-->|"同库实时互操作 (Schema 18 · Protocol 43)"| DB
```

---

## 为什么做 `power-loop`？

当前市面上的 Agent 基础设施断成了两截：

1. **Prompt 与工具胶水框架**（`LangChain`、`CrewAI`、`OpenAI Agents SDK`、`Vercel AI SDK`）：擅长把大模型和工具串起来，但默认是内存态或弱持久状态。一旦进入真实生产场景——进程崩溃恢复、多实例并发抢占防脑裂、异步子 Agent 树级联取消、跨天持久化定时唤醒、长上下文自动折叠与回溯——业务只能自己从头手搓状态机。
2. **重型分布式工作流集群**（`Temporal`、`Restate`、`Inngest`）：持久化和恢复能力强，但第一天就要部署维护独立的外部编排 Server 集群，而且完全不懂 Agent 原生原语（多轮工具循环、按轮上下文投影折叠、多模态视觉降级、笔记/待办/黑板）。

**`power-loop` 精准卡在中间空白带**：直接嵌入宿主进程，复用你已有的关系型数据库。

| 维度 | `power-loop` | LangChain / CrewAI / OpenAI Agents SDK | LangGraph | Temporal / Restate |
|---|---|---|---|---|
| **部署形态** | 嵌入宿主进程的库 | 嵌入宿主进程的库 | 库或独立 LangGraph Server | 独立外部集群 |
| **状态后端** | SQLite（标准库）/ PostgreSQL 16 / MySQL 8.4 | 以内存或自定义回调为主 | Checkpointer（SQLite / PG） | 引擎托管存储 |
| **多实例防脑裂围栏** | 内置 `owner_epoch` 原子租约围栏 | 需手写 | 需手写或依赖 Server | 内置 |
| **Agent 原生原语** | 工具循环、按轮折叠/回溯、定时唤醒、子 Agent 树、笔记/待办/黑板 | 工具循环、流式输出 | 图状态、工具循环 | 通用工作流（无 Agent 原语） |
| **工作流完成后局部 `resume()`** | 仅重算失效下游闭包，未受影响分支复用落盘结果 | 不支持 | Checkpoint 分叉回放 | 基于历史重放 |
| **Python ↔ TS 同库互操作** | 支持（Schema 18 + Protocol 43 一致性测试背书） | 不支持 | 不支持 | 需经外部集群 RPC |
| **额外外部基础设施** | 零（单 SQLite 文件）或复用现有 SQL 库 | 零 | 可选 Server | 必需独立集群 |

### `power-loop` 刻意**不做**的事情

- **不盲目重放不确定的外部副作用。** 进程在工具调用中途崩溃时，内核绝不静默重跑非幂等外部动作，而是诚实暴露 `interrupted` / `unknown` 状态，并通过 `SessionOwnership` 与 `ManagedTool` 为副作用加围栏。
- **不做隐式 Schema 自动迁移。** 打开版本不匹配的库会直接抛出 `StoreSchemaError`，不在后台偷偷修改线上表结构。
- **不捆绑托管控制台或前端 UI。** 它是一个克制的内核库，干净地嵌入你的后端服务、Worker 集群或本地 CLI。

---

## 30 秒快速上手

环境要求：**Python `>= 3.11`**（核心零第三方依赖，按需勾选扩展包）。

```bash
pip install power-loop                  # 纯标准库核心 + SQLite
pip install 'power-loop[openai]'        # + OpenAI 兼容传输层
pip install 'power-loop[anthropic]'     # + Anthropic Messages 传输层
pip install 'power-loop[all]'           # + OpenAI / Anthropic / YAML 工作流 / PG & MySQL / MCP / OTel
```

### 方式 A：15 行持久化 Agent（`StatefulAgentLoop.open`）

将多轮对话、工具执行与定时唤醒统一持久化到本地 SQLite（或 PostgreSQL / MySQL），底层共用同一套 6 表 Schema，无需手写 `RuntimeDescriptor` / `TrustedActor` 样板代码：

```python
import asyncio
import os

from power_loop import (
    StatefulAgentLoop,
    create_default_tool_registry,
    create_llm_service_from_env,
)


async def main() -> None:
    # 配置 POWER_LOOP_BASE_URL / POWER_LOOP_API_KEY / POWER_LOOP_MODEL，
    # 或设置 POWER_LOOP_PROVIDER=echo 零密钥离线运行。
    async with StatefulAgentLoop.open(
        "sqlite:///./agent.db",
        llm=create_llm_service_from_env(),
        tool_registry=create_default_tool_registry(preset="core", workspace_dir=os.getcwd()),
        system_prompt="You are a concise, durable coding agent.",
    ) as agent:
        turn1 = await agent.send("List the files in this workspace.")
        turn2 = await agent.send("Summarize README.md in 3 bullets.", session_id=turn1.session_id)
        print(turn2.final_text)


asyncio.run(main())
```

### 方式 B：多 Worker 共享部署（`Runtime` + `DatabasePollingTransport`）

多个进程（或需要显式多租户 `RuntimeDescriptor` / `TrustedActor` 身份的宿主服务）直连同一份 SQLite、PostgreSQL 16（`power-loop[postgres]`）或 MySQL 8.4（`power-loop[mysql]`），内置 `owner_epoch` 原子租约围栏，不依赖 Redis：

```python
from power_loop import (
    AgentLoopConfig,
    DatabasePollingTransport,
    ExecutionEnvironment,
    RegistryRuntimeFactory,
    Runtime,
    RuntimeDescriptor,
    TrustedActor,
    open_store,
)
from power_loop.agent.runtime_store import RuntimeInputStore

store = await open_store("postgresql://user:pass@127.0.0.1:5432/app", table_prefix="pl_")
async def build_agent(desc, ctx):
    return ExecutionEnvironment(llm=llm, tool_registry=tools, config=AgentLoopConfig())

factory = RegistryRuntimeFactory()
factory.register("assistant/default@215", build_agent)
runtime = Runtime(
    store=store,
    factory=factory,
    node_id="worker-1",
    shared_execution=True,
    transport=DatabasePollingTransport(RuntimeInputStore(store), interval_s=0.1),
)
await runtime.worker.start()

actor = TrustedActor(tenant_id="tenant-1", principal_id="user-1", session_id=None)
target = await runtime.open_session(
    RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref="assistant/default@215",
        model_profile_ref=None,
        tool_profile_ref="tools/default@215",
        hook_profile_ref="hooks/default@215",
        resource_profile_ref="resources/default@215",
        config={},
        host_context={},
    ),
    actor=actor,
)
receipt = await runtime.client.send(target, "Check the workspace and report status.", message_id="msg-1", actor=actor)
result = await runtime.client.wait(receipt.input_ref, actor=actor)
print(result.final_text)
```

### 规范与跨语言版本兼容矩阵

各语言 SDK 均遵循同一份语言无关协议规范（`power-loop-spec`），支持直接共用同一数据库实时互通：

| 组件 | 包名 / 仓库 | 协议基线 | 运行环境 |
|---|---|---|---|
| **规范与一致性套件** | [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) | Schema 18 · Protocol 43 | 语言无关 DDL + JSON 测试向量 |
| **Python SDK** | `power-loop`（`14.17.x`） | Schema 18 · Protocol 43 | Python `>= 3.11`（核心零依赖） |
| **TypeScript SDK** | `@power-loop/sdk`（`2.1.x`） | Schema 18 · Protocol 43 | Node.js `>= 22.13.0`（原生 `node:sqlite`） |

可离线运行脚本：[`examples/runtime_single_process.py`](examples/runtime_single_process.py) · [`examples/runtime_shared_workers.py`](examples/runtime_shared_workers.py)

---

## 核心能力实景

下方 5 个场景均在 [`examples/`](examples/) 中提供可运行示例。

### 1. 崩溃恢复与 `owner_epoch` 租约围栏

每个运行中的会话由 `(owner_node_id, owner_boot_id, owner_lease_until_ms)` 三元组和单调递增的 `owner_epoch` 保护。Worker 崩溃后，任意存活节点以 `owner_epoch + 1` 原子接管；若旧节点稍后苏醒并试图回写结果，所有条件写都会被数据库直接拦截并抛出 `SessionLeaseLost`。

```python
import asyncio
from power_loop import SessionLeaseLost
from power_loop.agent.runtime_store import RuntimeInputStore

port = RuntimeInputStore(store)

# Worker A 以 owner_epoch = 1 抢占会话（短租约）
batch_a = await port.claim(target, node_id="worker-a", boot_id="boot-1", ttl_s=0.05)

# 模拟 Worker A 失联，租约过期后 Worker B 以 owner_epoch = 2 原子接管
await asyncio.sleep(0.08)
batch_b = await port.reclaim_running(target, node_id="worker-b", boot_id="boot-2", ttl_s=30.0)

# 旧节点滞后提交被 owner_epoch 原子拦死
try:
    await port.final(batch_a, status="completed", final_text="stale write")
except SessionLeaseLost:
    print("fenced stale worker-a")

# Worker B 正常提交终态
await port.final(batch_b, status="completed", final_text="recovered by worker-b")
```

完整示例：[`examples/05_pending_recovery.py`](examples/05_pending_recovery.py) · [`examples/11_cross_process_resume.py`](examples/11_cross_process_resume.py)

### 2. 异步子 Agent 树、子树事件订阅与持久化定时唤醒

父会话可通过 `spawn_agent` 派生异步子会话（支持 `auto_close`、fail-closed 工具上限、`linked`/`independent` 级联取消）、通过 `message_agent` 与运行中的子孙会话通信，并订阅子树生命周期与工具事件（`subscribe_subtree`，支持 `coalesced` 合并唤醒、`immediate` 即时唤醒或 `passive` 被动记录）。内置持久化定时器 `schedule_wakeup` 落在 SQL 中，进程重启后依然准时唤醒。

```python
import os
from power_loop import (
    create_default_tool_registry,
    register_message_agent,
    register_spawn_agent,
)

registry = create_default_tool_registry(preset="full", workspace_dir=os.getcwd())
register_spawn_agent(registry)
register_message_agent(registry)

# 一键级联取消整棵关联子 Agent 树：
await runtime.client.cancel(target, actor=actor, scope="subtree", only_linked=True)
```

完整示例：[`examples/03_subagent_delegation.py`](examples/03_subagent_delegation.py) · [`examples/26_timers.py`](examples/26_timers.py)

### 3. YAML 1.2 DAG 工作流与完成后局部 `resume()`

支持严格 YAML 1.2 编译器与 6 种编排节点（`agent` / `sequence` / `parallel` / `foreach` / `branch` / `loop`），由零 LLM 占用的 `workflow_driver` 和 `owner_epoch` 围栏日志驱动（安装 `power-loop[workflow]` 支持 YAML，JSON/字典 IR 零额外依赖即可运行）。工作流完成后可从任意节点发起 `resume()`：**仅重跑该节点及其下游失效闭包，未受影响的并行分支直接复用历史结果**。

```python
from power_loop.workflow import WorkflowSpec

spec = WorkflowSpec.from_yaml(
    """
name: fanout_review
jobs:
  left:
    prompt: Draft API design notes.
  right:
    prompt: Audit database schema constraints.
  merge:
    needs: [left, right]
    with:
      api: ${{ needs.left.output }}
      db: ${{ needs.right.output }}
    prompt: Combine both tracks into a final engineering summary.
""",
    output_mode="file",
)

handle = await runtime.client.workflow(target, spec.to_dict(), message_id="wf-1", actor=actor)
first = await handle.wait()

# 仅修改并重跑 left：right 不会重复执行，只重跑 left 与下游 merge
resumed = await handle.resume(
    node_id="left",
    message="Tighten the API notes to 3 bullets.",
    message_id="wf-1-resume",
)
second = await resumed.wait()
```

完整示例：[`examples/27_dynamic_workflow.py`](examples/27_dynamic_workflow.py) · 专题文档：[`docs/workflow-yaml.md`](docs/workflow-yaml.md)

### 4. Python ↔ TypeScript 同库实时互操作

Python 与 TypeScript SDK 完整实现同一套 Schema 18 DDL、Protocol 43 Unicode 码点序规范 JSON 哈希、确定性 SHA-256 ID 与 RFC 7693 BLAKE2b-64 建表咨询锁。TypeScript 网关/服务端（`@power-loop/sdk`）写入 SQLite / PostgreSQL 16 / MySQL 8.4 的任务，可直接由 Python Worker（`power-loop`）抢占、执行并落库（反之亦然），无需额外的跨语言 RPC 胶水层。

参考规范与测试套件：[`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) · [`PL-play/power-loop-ts`](https://github.com/PL-play/power-loop-ts)

### 5. 可插拔 LLM 传输层、思考强度控制与精确计费契约

核心层零 LLM SDK 绑定，按需安装 `power-loop[openai]` / `power-loop[anthropic]` 或接入自定义 `LLMService`：内置统一 `reasoning_effort`（`none | minimal | low | medium | high | xhigh`）与 HTTP 400/422 自动回退缓存、Anthropic 签名 `thinking_blocks` 多轮原样回放、模型能力与上下文窗口实测探针（`probe_capabilities`），以及精确计费契约（`PricingSpec` / `ResponseMetrics`）。

```python
import os
from power_loop import LLMProviderConfig, create_llm_service_from_config
from power_loop.runtime.capability_probe import probe_capabilities

cfg = LLMProviderConfig(
    provider="openai",  # 或 "anthropic"
    base_url=os.environ["POWER_LOOP_BASE_URL"],
    api_key=os.environ["POWER_LOOP_API_KEY"],
    model=os.environ["POWER_LOOP_MODEL"],
    reasoning_effort="medium",  # 按供应商自动适配，遇 400/422 自动回退
)

llm = create_llm_service_from_config(cfg)
report = await probe_capabilities(cfg)  # 探测 image_input、json_schema、tools、thinking
```

专题文档：[`docs/providers.md`](docs/providers.md)

---

## 每轮 SQL 预算

所有热路径均通过 `tests/unit/test_send_sql_profile.py` 在 SQLite、PostgreSQL 16 与 MySQL 8.4 上做严格计数门禁：

| 操作 | SQLite | PostgreSQL 16 | MySQL 8.4 |
|---|---:|---:|---:|
| 融合单轮 `send`（2 事务） | `<= 7` | `<= 7` | `<= 8` |
| 标准单轮 `send`（3 事务） | `<= 10` | `<= 10` | `<= 11` |
| 每额外工具轮 `session_control` 增量 | **`+0`** | **`+0`** | **`+0`** |
| `RuntimeWorker` 稳态周期巡检 | `<= 3` | `<= 3` | `<= 4` |

---

## 6 表架构总览（Schema 18）

全部核心能力统一落在 **6 张表**（默认前缀 `pl_`），配 **4 个唯一索引**、**15 个二级索引**（PostgreSQL 强制 `text_pattern_ops`）与 **24 条 DDL `CHECK` 约束**，启动时自动核验：

| 表名 | 职责 |
|---|---|
| `pl_schema_migrations` | 单行校验表（`id = 1`），锁死 Schema `18`、Protocol `43` 与 `store_id` |
| `pl_sessions` | 会话树、生命周期、描述符哈希、`owner_epoch` 租约三元组、内联 `fold_stats_json` |
| `pl_follow_up_queue` | 幂等收件箱与结果状态机（`pending` → `delivered` / `waiting_continuation` / `void`）、优先级与续跑链 |
| `pl_messages` | 有序追加的消息与工具调用日志（`active` / `compacted`） |
| `pl_session_runtime_state` | 持久化定时器（`timer:*`）、笔记、待办、共享黑板（`shared:*`）、工作流日志与子树订阅 |
| `pl_project_messages` | Send 级上下文投影与折叠摘要（支持 `recall_send` / `recall_compacted` 按需回溯） |

详见：[`docs/architecture.md`](docs/architecture.md) · [`docs/zh/runtime-12.md`](docs/zh/runtime-12.md)

---

## 内置工具、上下文折叠与生产可观测

- **16 个内置工具 + 可选工具与 Stdio MCP**：提供 `explore`（5）、`core`（8）、`full`（16）预设——含带命令安全策略的持久化 `bash`、文件读写补丁、技能加载、图片查看、定时器、笔记、待办、折叠回溯与后台命令；可选 `board`（`register_blackboard_tools`）、`workflow`、`spawn_agent`（`register_spawn_agent`）、`message_agent`（`register_message_agent`）、`pass_turn`，以及 `StdioMCPClient`（`power_loop.contrib.mcp`）。→ [`docs/runtime-tool-contracts.md`](docs/runtime-tool-contracts.md)
- **上下文投影、压缩与修复**：`ContextBudget`、`LLMSummaryFold`、`AgenticFold`、无视觉模型占位降级，以及 `RuntimeClient.repair()`（`compact` / `heal_broken` / `fold_tools_to_text` / `transform`）。→ [`docs/compaction-coordination-design.md`](docs/compaction-coordination-design.md)
- **可观测与数据留存**：自动脱敏 `JsonlSink`（`attach_jsonl_sink`）、`attach_logging_sink`、`attach_metrics_sink`（`PrometheusBackend` / `StatsDBackend`）、`attach_otel_sink`（`OtelSpanBridge`）与游标分页数据留存清理。→ [`docs/events.md`](docs/events.md) · [`docs/hooks.md`](docs/hooks.md)

---

## 多语言生态矩阵

| 仓库 | 版本 | 角色与定位 |
|---|---|---|
| **[`PL-play/power-loop`](https://github.com/PL-play/power-loop)**（`power-loop`） | **`14.17.x`** | Python SDK —— 纯标准库核心（Python `>= 3.11`），与 TS 100% 同库实时互操作 |
| [`PL-play/power-loop-ts`](https://github.com/PL-play/power-loop-ts)（`@power-loop/sdk`） | `2.1.x` | TypeScript 原生 SDK（Node.js `>= 22.13.0`，内置 `node:sqlite`，零原生编译） |
| [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) | `Schema 18 · Protocol 43` | 语言无关 Schema 18 + Protocol 43 规范、三方言 DDL、一致性向量与黑盒互操作测试框架 |

---

## 基准性能与 SQL 预算基线

本机 16 vCPU Linux 实测结果（SQLite WAL，Schema 18 / Protocol 43，零延迟 Stub LLM），均可通过 [`bench/sql_budget.py`](bench/sql_budget.py) 与 `power-loop-ts` `bench/sql_budget_and_throughput.ts` 一键复现：

| 指标 | Python (`power-loop`) | TypeScript (`@power-loop/sdk`) | 强制预算门禁 |
|---|---:|---:|---|
| 标准发送（`accept` + `claim` + `final`） | **8 SQL** / 3 tx | **9 SQL** / 3 tx | `<= 10 SQL, 3 tx, 0 legacy` |
| 融合发送（`accept_and_claim` + `final`） | **6 SQL** / 2 tx | **5 SQL** / 2 tx | `<= 7 SQL, 2 tx, 0 legacy` |
| 3 轮工具调用控制面 SQL 增量 | **`+0`**（4 → 4） | **`+0`**（3 → 3） | 每工具轮严格 **`+0`** |
| 单会话顺序持久化吞吐（SQLite WAL，200 轮） | `72.3 turns/sec` | `365.2 turns/sec` | — |
| 8 会话并发持久化吞吐（SQLite WAL，200 轮） | `118.8 turns/sec` | `781.7 turns/sec` | — |

一条命令复现基准表或演示真实 OS `SIGKILL` 跨语言崩溃接管：

```bash
python -m bench.sql_budget                        # 输出 Markdown 表格（支持 --json）
python examples/46_cross_lang_crash_takeover.py   # SIGKILL 强杀 Worker -> owner_epoch 接管 + inspect
```

---

## 轻量只读调试 CLI（`power-loop inspect`）

无需部署后台面板，直接在终端检查任意 SQLite / PostgreSQL 16 / MySQL 8.4 存储的会话树、`owner_epoch` 租约、活跃订阅、定时器与待处理队列（严格以 `SchemaPolicy.VERIFY` 只读打开，绝不建表或改数）：

```bash
# 总览：会话树、租约剩余/过期状态、已武装定时器与 pending 队列
power-loop inspect ./agent.db

# 单会话详情：活跃订阅、定时器、最近消息与用量/折叠统计
power-loop inspect ./agent.db --session sess_abc123 --messages 20

# 输出结构化 JSON 供脚本/管道处理（亦支持 `python -m power_loop inspect`）
power-loop inspect postgresql://user:pass@127.0.0.1:5432/app --prefix pl_ --json
```

---

## 本地验证与开发

`power-loop` 与 `power-loop-ts` 采用统一的 **4 层精简测试体系**：
- **L1 Spec 一致性**（`tests/conformance/test_spec_vectors.py`）：接入共享 `power-loop-spec` 6 组 JSON 向量与三方言 DDL 一致性校验（需初始化 `spec` 子模块）。
- **L2 跨语言互操作**：Python ↔ TypeScript 同库实时互操作由 `PL-play/power-loop-ts` CI 持续验证。
- **L3 按子系统精简单测与契约**（`tests/unit/`）：各子系统核心单测 + 三库 SQL 预算门禁（`test_send_sql_profile.py`）、`STABLE_API` SemVer 冻结（`test_packaging.py`）与零 SDK 导入检查（`test_provider_lazy_import.py`）。
- **L4 可选专项**（`tests/real/test_real_smoke.py` + `tests/bench/test_bench_smoke.py`）：按需运行的真模型端到端冒烟与 SCALE-1 压测冒烟。

```bash
git submodule update --init --recursive
python -m pip install -e '.[dev]'
ruff check .
mypy power_loop

# L1 Spec 一致性 + L3 精简单测与 SQL 预算门禁（约 15 秒）
pytest --no-real -m "not bench" -n auto -q
pytest tests/unit/test_send_sql_profile.py -q

# 完整三方言测试（SQLite + PostgreSQL 16 + MySQL 8.4）
# 非 SQLite 测试库名称必须以 '_test' 结尾
POWER_LOOP_TEST_PG_DSN="postgresql://user:pass@127.0.0.1:5432/power_loop_spec_test" \
POWER_LOOP_TEST_MYSQL_DSN="mysql://root:pass@127.0.0.1:33306/power_loop_spec_test" \
pytest --no-real -m "not bench" -n auto -q
```

直接运行离线示例或可复现的 SQL 预算与吞吐基准测试：

```bash
# 单进程持久化运行时示例
python examples/runtime_single_process.py

# 真实 OS SIGKILL 进程崩溃与跨语言 owner_epoch 接管演示
python examples/46_cross_lang_crash_takeover.py

# 可复现 SQL 语句预算与持久化吞吐基准（输出 Markdown 表格，支持 --json）
python -m bench.sql_budget
```

---

## 文档与社区

- [架构原理与 6 表 Schema](docs/architecture.md)
- [当前 API 与启动方式](docs/zh/runtime-12.md)
- [YAML 1.2 工作流与局部 `resume()`](docs/workflow-yaml.md)
- [LLM 传输层、思考控制与探针](docs/providers.md)
- [内置工具与运行时工具契约](docs/runtime-tool-contracts.md)
- [Hook 机制](docs/hooks.md) · [事件流参考](docs/events.md)
- [公共稳定导出清单（`STABLE_API`）](power_loop/__init__.py)
- [变更日志](CHANGELOG.md) · [参与贡献](CONTRIBUTING.md) · [安全策略](SECURITY.md)

## 许可证

[MIT](LICENSE)
