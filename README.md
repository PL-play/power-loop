# power-loop

**Embeddable, SQL-backed durable execution kernel for AI agents.**

[![PyPI version](https://img.shields.io/pypi/v/power-loop?color=3775a9&label=PyPI)](https://pypi.org/project/power-loop/)
[![npm version](https://img.shields.io/npm/v/@power-loop/sdk?color=cb3837&label=npm)](https://www.npmjs.com/package/@power-loop/sdk)
[![CI](https://github.com/PL-play/power-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/PL-play/power-loop/actions/workflows/ci.yml)
[![Python >= 3.11](https://img.shields.io/badge/python-%3E%3D3.11-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Zero Core Dependencies](https://img.shields.io/badge/core-pure%20stdlib%20(zero%20deps)-003b57)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[中文文档 (Chinese)](README.zh.md) · [Examples](examples/) · [Docs](docs/) · [Specification (`power-loop-spec`)](https://github.com/PL-play/power-loop-spec) · [TypeScript SDK (`power-loop-ts`)](https://github.com/PL-play/power-loop-ts)

---

**One kernel, two scales.** Embed it as a single SQLite file per workspace (pure stdlib `sqlite3`, zero core runtime dependencies) or run multi-worker services on PostgreSQL 16 / MySQL 8.4 with atomic `owner_epoch` lease fencing — using the exact same **6 SQL tables**, zero external orchestration cluster, and zero Redis.

| Metric / Invariant | Guarantee |
|---|---|
| **Schema footprint** | **6 tables** (`pl_*`, Schema 18) for sessions, subagents, timers, workflows, projections, notes/todos |
| **Control-plane SQL per tool round** | **`+0`** — strict per-round SQL budgets enforced across SQLite, PostgreSQL 16, and MySQL 8.4 |
| **Split-brain protection** | **`owner_epoch` lease fencing** — crashed workers are atomically fenced out on takeover (`SessionLeaseLost`) |
| **Polyglot interoperability** | **Live Python ↔ TypeScript interop** — workers in both languages share the exact same database tables |
| **Core dependencies** | **0 required runtime packages** — pure Python stdlib core; transports, drivers, YAML, MCP, and OTel are opt-in extras |

```mermaid
flowchart LR
  Host["Your Python Process (FastAPI · CLI · Worker Service)"] --> Kernel["power-loop (Client · Worker · Timers · YAML DAG)"]
  Kernel -->|"Pluggable Transports (OpenAI · Anthropic · Custom)"| LLM["OpenAI-Compatible / Anthropic APIs"]
  Kernel -->|"16 Built-in Tools + Stdio MCP"| Tools["Shell · FS · Notes · Subagents · Board"]
  Kernel <-->|"6 Tables (pl_*) · owner_epoch Fencing"| DB[("SQLite (stdlib) · PostgreSQL 16 · MySQL 8.4")]
  TS["TypeScript Worker (@power-loop/sdk)"] <-->|"Live Same-DB Interop (Schema 18 · Protocol 43)"| DB
```

---

## Why `power-loop`?

Agent infrastructure today splits into two disconnected halves:

1. **Prompt & tool-glue frameworks** (`LangChain`, `CrewAI`, `OpenAI Agents SDK`, `Vercel AI SDK`) are great at wiring models to tools, but default to in-memory or loosely persisted state. The moment your agents need crash recovery across restarts, concurrent worker lease fencing, cascading cancellation of async subagent trees, durable multi-day timers, or automatic send-level context compaction, your application has to hand-roll a state machine.
2. **Distributed workflow clusters** (`Temporal`, `Restate`, `Inngest`) provide strong durability, but require running and operating an external orchestration server from day one — and know nothing about native agent primitives like multi-round tool loops, send-level context projection/folding, vision degradation, or agent notes/todos/blackboards.

**`power-loop` occupies the exact middle ground:** an embedded durable execution kernel that lives inside your process and talks directly to the relational database you already run.

| Dimension | `power-loop` | LangChain / CrewAI / OpenAI Agents SDK | LangGraph | Temporal / Restate |
|---|---|---|---|---|
| **Deployment** | Embedded library inside your process | Embedded library | Library or LangGraph Server | Dedicated external server cluster |
| **State backend** | SQLite (stdlib) / PostgreSQL 16 / MySQL 8.4 | Mostly in-memory / custom callbacks | Checkpointers (SQLite / Postgres) | Engine-managed persistence |
| **Split-brain lease fencing** | Built-in `owner_epoch` atomic fencing | Manual | Manual / Server-managed | Built-in |
| **Native agent primitives** | Tool loop, send-level fold/recall, timers, subagent tree, notes/todos/board | Tool loop, streaming | Graph state, tool loop | Generic workflows (no agent primitives) |
| **Selective DAG `resume()`** | Post-completion downstream-only rerun | No | Time-travel / checkpoint fork | Replay-based |
| **Live Python ↔ TS same-DB interop** | Yes (Schema 18 + Protocol 43 conformance suite) | No | No | Via gRPC/HTTP worker clusters |
| **External infra required** | None (SQLite file) or existing SQL DB | None | Optional server | Required cluster |

### What `power-loop` deliberately does NOT do

- **No blind replay of uncertain side effects.** When a process crashes mid-tool-call, `power-loop` never silently re-executes non-idempotent external actions. It surfaces `interrupted` / `unknown` honestly to the caller and fences managed side effects behind `SessionOwnership` tokens (`ManagedTool`).
- **No silent schema migrations.** Opening a database with a mismatched schema or protocol version fails fast (`StoreSchemaError`) instead of mutating production tables behind your back.
- **No hosted control plane or bundled UI.** It is a disciplined library meant to embed cleanly into your backend, worker fleet, or local runtime.

---

## 30-Second Quickstart

Requires **Python `>= 3.11`** (zero required core dependencies; install only the extras you need).

```bash
pip install power-loop                  # pure stdlib core + SQLite
pip install 'power-loop[openai]'        # + OpenAI-compatible transport
pip install 'power-loop[anthropic]'     # + Anthropic Messages transport
pip install 'power-loop[all]'           # + OpenAI, Anthropic, YAML workflows, PG/MySQL, MCP, OTel
```

### Option A: 15-Line Durable Agent (`StatefulAgentLoop.open`)

Persists full multi-turn history, tool calls, and timers to a local SQLite file (or PostgreSQL / MySQL DSN) using the exact same 6-table schema — no manual `RuntimeDescriptor` or `TrustedActor` boilerplate required:

```python
import asyncio
import os

from power_loop import (
    StatefulAgentLoop,
    create_default_tool_registry,
    create_llm_service_from_env,
)


async def main() -> None:
    # Set POWER_LOOP_BASE_URL, POWER_LOOP_API_KEY, POWER_LOOP_MODEL
    # — or set POWER_LOOP_PROVIDER=echo to run offline with zero API keys.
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

### Option B: Multi-Worker Shared Execution (`Runtime` + `DatabasePollingTransport`)

Run multiple worker processes (or multi-tenant hosts with explicit `RuntimeDescriptor` / `TrustedActor` identity) against the same SQLite, PostgreSQL 16 (`power-loop[postgres]`), or MySQL 8.4 (`power-loop[mysql]`) database with atomic `owner_epoch` lease fencing and zero Redis:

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

### Spec & Cross-Language Compatibility

All SDKs implement the same language-neutral wire and storage contract (`power-loop-spec`) and interoperate live over the same database:

| Component | Package / Repo | Contract Baseline | Runtime |
|---|---|---|---|
| **Specification** | [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) | Schema 18 · Protocol 43 | Language-neutral DDL + JSON vectors |
| **Python SDK** | `power-loop` (`14.17.x`) | Schema 18 · Protocol 43 | Python `>= 3.11` (pure stdlib core) |
| **TypeScript SDK** | `@power-loop/sdk` (`2.1.x`) | Schema 18 · Protocol 43 | Node.js `>= 22.13.0` (`node:sqlite`) |

Runnable offline scripts: [`examples/runtime_single_process.py`](examples/runtime_single_process.py) · [`examples/runtime_shared_workers.py`](examples/runtime_shared_workers.py)

---

## Core Capabilities in Action

Every scenario below has complete runnable scripts in [`examples/`](examples/).

### 1. Crash Recovery & `owner_epoch` Lease Fencing

Each active session is owned by a single `(owner_node_id, owner_boot_id, owner_lease_until_ms)` triad paired with a monotonically increasing `owner_epoch`. When a worker dies mid-turn, any surviving worker atomically reclaims the session at `owner_epoch + 1`. If the stalled worker wakes up later, every conditional write is rejected with `SessionLeaseLost`.

```python
import asyncio
from power_loop import SessionLeaseLost
from power_loop.agent.runtime_store import RuntimeInputStore

port = RuntimeInputStore(store)

# Worker A claims the session at owner_epoch = 1 with a short lease
batch_a = await port.claim(target, node_id="worker-a", boot_id="boot-1", ttl_s=0.05)

# Worker A hangs / crashes; after lease expiry, Worker B atomically reclaims at owner_epoch = 2
await asyncio.sleep(0.08)
batch_b = await port.reclaim_running(target, node_id="worker-b", boot_id="boot-2", ttl_s=30.0)

# Stale Worker A tries to commit — atomically fenced out by owner_epoch
try:
    await port.final(batch_a, status="completed", final_text="stale write")
except SessionLeaseLost:
    print("fenced stale worker-a")

# Worker B commits cleanly
await port.final(batch_b, status="completed", final_text="recovered by worker-b")
```

Examples: [`examples/05_pending_recovery.py`](examples/05_pending_recovery.py) · [`examples/11_cross_process_resume.py`](examples/11_cross_process_resume.py)

### 2. Async Subagent Trees, Subtree Event Subscriptions & Durable Timers

Parent agents can spawn asynchronous child sessions (`spawn_agent`), message running descendants (`message_agent`), auto-close leaf workers (`auto_close=True`), cancel entire linked subtrees in one call, and subscribe to descendant lifecycle/tool events (`subscribe_subtree` with `coalesced`, `immediate`, or `passive` wakeup modes). Durable timers (`schedule_wakeup`) persist in SQL and fire automatically even after process restarts.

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

# Inside a session, the model can invoke:
# - spawn_agent(task="...", auto_close=True)
# - schedule_wakeup(delay_seconds=3600, note="follow up on build")
# Cascading cancellation across all linked descendants:
await runtime.client.cancel(target, actor=actor, scope="subtree", only_linked=True)
```

Examples: [`examples/03_subagent_delegation.py`](examples/03_subagent_delegation.py) · [`examples/26_timers.py`](examples/26_timers.py)

### 3. YAML 1.2 DAG Workflows & Selective Post-Completion `resume()`

Compile strict YAML 1.2 DAGs (`agent`, `sequence`, `parallel`, `foreach`, `branch`, `loop`) with zero-LLM-slot orchestration (`workflow_driver`) and an `owner_epoch`-fenced journal (install `power-loop[workflow]` for YAML; JSON/dict IR works with zero extra deps). After a workflow finishes, you can resume from any node — **only that node and its invalidated downstream closure re-execute; untouched sibling branches keep their persisted outputs**.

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

# Revise only 'left': 'right' is NOT re-run; only 'left' and 'merge' execute again
resumed = await handle.resume(
    node_id="left",
    message="Tighten the API notes to 3 bullets.",
    message_id="wf-1-resume",
)
second = await resumed.wait()
```

Examples: [`examples/27_dynamic_workflow.py`](examples/27_dynamic_workflow.py) · Deep dive: [`docs/workflow-yaml.md`](docs/workflow-yaml.md)

### 4. Live Python ↔ TypeScript Same-Database Interop

Python and TypeScript SDKs implement the exact same Schema 18 DDL, Protocol 43 Unicode-code-point canonical JSON hashing, deterministic SHA-256 IDs, and RFC 7693 BLAKE2b-64 provisioning locks. A TypeScript API process (`@power-loop/sdk`) can enqueue work into SQLite, PostgreSQL 16, or MySQL 8.4 while a Python worker (`power-loop`) claims, executes, and writes results back to the **same `pl_*` tables** — or vice versa — with zero RPC glue.

```python
# Python side: connect to the exact same SQLite / PostgreSQL / MySQL database & table_prefix="pl_"
store = await open_store("sqlite:///./shared.db", table_prefix="pl_")
# Claims sessions submitted by TypeScript (@power-loop/sdk), executes tools/LLM,
# commits at owner_epoch + 1, and lets either language wait() or inspect messages directly.
```

Reference harness: [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) · [`PL-play/power-loop-ts`](https://github.com/PL-play/power-loop-ts)

### 5. Pluggable LLM Transports, Reasoning Control & Exact-Decimal Billing

Core imports stay SDK-free; install `power-loop[openai]` or `power-loop[anthropic]` for built-in transports (or implement `LLMService`). Includes provider-aware `reasoning_effort` (`none | minimal | low | medium | high | xhigh`) with HTTP 400/422 auto-fallback caching, Anthropic signed `thinking_blocks` preservation across tool rounds, capability & context-window probes (`probe_capabilities`), and exact-decimal `PricingSpec` / `ResponseMetrics` billing contracts.

```python
import os
from power_loop import LLMProviderConfig, create_llm_service_from_config
from power_loop.runtime.capability_probe import probe_capabilities

cfg = LLMProviderConfig(
    provider="openai",  # or "anthropic"
    base_url=os.environ["POWER_LOOP_BASE_URL"],
    api_key=os.environ["POWER_LOOP_API_KEY"],
    model=os.environ["POWER_LOOP_MODEL"],
    reasoning_effort="medium",  # auto-adapts per vendor & falls back on 400/422
)

llm = create_llm_service_from_config(cfg)
report = await probe_capabilities(cfg)  # tests image_input, json_schema, tools, thinking
```

Deep dive: [`docs/providers.md`](docs/providers.md)

---

## Per-Round SQL Budgets

Every hot-path operation has a hard upper bound on SQL statements verified automatically via `tests/unit/test_send_sql_profile.py` across SQLite, PostgreSQL 16, and MySQL 8.4:

| Operation | SQLite | PostgreSQL 16 | MySQL 8.4 |
|---|---:|---:|---:|
| Fused single-round `send` (2 transactions) | `<= 7` | `<= 7` | `<= 8` |
| Standard single-round `send` (3 transactions) | `<= 10` | `<= 10` | `<= 11` |
| Extra tool-loop round (`session_control` SQL delta) | **`+0`** | **`+0`** | **`+0`** |
| `RuntimeWorker` periodic tick (steady-state) | `<= 3` | `<= 3` | `<= 4` |

How it stays bounded:
- **Fused local fast path**: `accept_and_claim` collapses enqueue + lease claim into a single transaction when a local worker has capacity.
- **Zero control-plane chatter inside tool loops**: multi-round tool calls append directly to `pl_messages` without polling or mutating control rows per round.
- **Inline fold statistics**: `fold_stats_json` lives on `pl_sessions` instead of triggering extra KV reads/writes.

---

## 6-Table Architecture (Schema 18)

Everything — conversations, async subagent trees, background processes, durable timers, notes/todos/blackboards, YAML workflows, and compacted projections — runs on exactly **6 tables** (`pl_*` by default), guarded by **4 unique indexes**, **15 secondary indexes** (including PostgreSQL `text_pattern_ops`), and **24 DDL `CHECK` constraints** verified on startup:

| Table | Role |
|---|---|
| `pl_schema_migrations` | Single-row guard (`id = 1`) enforcing Schema `18`, Protocol `43`, and `store_id` identity |
| `pl_sessions` | Session tree (`parent_session_id`, `root_session_id`, `depth`), lifecycle, descriptor hash, `owner_epoch` lease triad, inline `fold_stats_json` |
| `pl_follow_up_queue` | Idempotent inbox/outbox state machine (`pending` → `delivered` / `waiting_continuation` / `void`), priority, continuation links |
| `pl_messages` | Ordered append-only conversation and tool-call history (`active` / `compacted`) |
| `pl_session_runtime_state` | Scoped KV store for durable timers (`timer:*`), notes, todos, shared blackboards (`shared:*`), workflow journals, and subtree subscriptions |
| `pl_project_messages` | Send-level projected context representations and compaction folds (supports `recall_send` / `recall_compacted`) |

Full architecture & startup guide: [`docs/architecture.md`](docs/architecture.md) · [`docs/runtime-12.md`](docs/runtime-12.md)

---

## Built-in Tools, Context Folding & Production Ops

- **16 Built-in Tools + Opt-in & Stdio MCP**: `explore` (5), `core` (8), and `full` (16) presets via `create_default_tool_registry` — persistent `bash` with command policy guards, `read_file`, `write_file`, `edit_file`, `apply_patch`, `glob`, `grep`, `load_skill`, `view_image`, `current_time`, `schedule_wakeup`, `note`, `todo`, `recall_compacted`, `recall_send`, `background_run`, plus opt-in `board` (`register_blackboard_tools`), `workflow`, `spawn_agent` (`register_spawn_agent`), `message_agent` (`register_message_agent`), `pass_turn`, and `StdioMCPClient` (`power_loop.contrib.mcp`). → [`docs/runtime-tool-contracts.md`](docs/runtime-tool-contracts.md)
- **Context Projection, Compaction & Repair**: `ContextBudget`, `LLMSummaryFold`, `AgenticFold`, non-vision multimodal degradation, and `RuntimeClient.repair()` (`compact` / `heal_broken` / `fold_tools_to_text` / `transform`). → [`docs/compaction-coordination-design.md`](docs/compaction-coordination-design.md)
- **Observability & Retention**: secret-redacting `JsonlSink` (`attach_jsonl_sink`), `attach_logging_sink`, `attach_metrics_sink` (`PrometheusBackend`, `StatsDBackend`), `attach_otel_sink` (`OtelSpanBridge`), and cursor-paginated retention cleanup. → [`docs/events.md`](docs/events.md) · [`docs/hooks.md`](docs/hooks.md)

---

## Multi-Language Ecosystem

| Repository | Version | Role |
|---|---|---|
| **[`PL-play/power-loop`](https://github.com/PL-play/power-loop)** (`power-loop`) | **`14.17.x`** | Python SDK — Pure stdlib core (Python `>= 3.11`), 100% live same-DB interop with TS |
| [`PL-play/power-loop-ts`](https://github.com/PL-play/power-loop-ts) (`@power-loop/sdk`) | `2.1.x` | TypeScript native SDK (Node.js `>= 22.13.0`, built-in `node:sqlite`, zero native addons) |
| [`PL-play/power-loop-spec`](https://github.com/PL-play/power-loop-spec) | `Schema 18 · Protocol 43` | Language-neutral Schema 18 + Protocol 43 spec, 3-dialect DDLs, conformance vectors & interop harness |

---

## Benchmarks & SQL Budget Baseline

Measured locally on 16 vCPU Linux (`SQLite` WAL, Schema 18 / Protocol 43, zero-latency stub LLM) via [`bench/sql_budget.py`](bench/sql_budget.py) and `power-loop-ts` `bench/sql_budget_and_throughput.ts`:

| Metric | Python (`power-loop`) | TypeScript (`@power-loop/sdk`) | Enforced Budget |
|---|---:|---:|---|
| Standard send (`accept` + `claim` + `final`) | **8 SQL** / 3 tx | **9 SQL** / 3 tx | `<= 10 SQL, 3 tx, 0 legacy` |
| Fused send (`accept_and_claim` + `final`) | **6 SQL** / 2 tx | **5 SQL** / 2 tx | `<= 7 SQL, 2 tx, 0 legacy` |
| Control-plane SQL delta across 3 tool rounds | **`+0`** (4 → 4) | **`+0`** (3 → 3) | Strict **`+0`** per tool round |
| Sequential durable turns (SQLite WAL, 200 turns) | `72.3 turns/sec` | `365.2 turns/sec` | — |
| 8-session concurrent fan-out (SQLite WAL, 200 turns) | `118.8 turns/sec` | `781.7 turns/sec` | — |

Reproduce the full table or watch real OS `SIGKILL` cross-language takeover in one command:

```bash
python -m bench.sql_budget                        # Markdown table (or --json)
python examples/46_cross_lang_crash_takeover.py   # SIGKILL worker -> owner_epoch takeover + inspect
```

---

## Read-Only Store Inspection CLI

Inspect any SQLite, PostgreSQL 16, or MySQL 8.4 `power-loop` store directly from the terminal — opens strictly in `SchemaPolicy.VERIFY` mode and never creates or mutates tables/rows:

```bash
# Overview: session tree, owner_epoch leases, armed timers, pending inbox
power-loop inspect ./agent.db

# Single-session detail: active subscriptions, timers, recent messages, usage/fold stats
power-loop inspect ./agent.db --session sess_abc123 --messages 20

# Machine-readable JSON against PostgreSQL / MySQL (also available via `python -m power_loop`)
power-loop inspect postgresql://user:pass@127.0.0.1:5432/app --prefix pl_ --json
```

---

## Verification & Development

`power-loop` shares the same **4-layer test architecture** with `power-loop-ts`:
- **L1 Spec Conformance** (`tests/conformance/test_spec_vectors.py`): shared `power-loop-spec` 6 JSON suites + 3-dialect DDL parity (`git submodule update --init`).
- **L2 Cross-Language Interop**: live Python ↔ TypeScript same-DB verification continuously executed in `PL-play/power-loop-ts` CI.
- **L3 Focused Unit & Contract Suite** (`tests/unit/`): per-subsystem tests + frozen SQL budget gate (`test_send_sql_profile.py`), `STABLE_API` SemVer freeze (`test_packaging.py`), and zero-SDK import check (`test_provider_lazy_import.py`).
- **L4 Optional Specialized** (`tests/real/test_real_smoke.py` + `tests/bench/test_bench_smoke.py`): opt-in live-LLM smoke and SCALE-1 benchmark smoke.

```bash
git submodule update --init --recursive
python -m pip install -e '.[dev]'
ruff check .
mypy power_loop

# L1 Spec Conformance + L3 Focused Unit & SQL Budget Suite (~15s)
pytest --no-real -m "not bench" -n auto -q
pytest tests/unit/test_send_sql_profile.py -q

# Full 3-dialect suite (SQLite + PostgreSQL 16 + MySQL 8.4)
# Non-SQLite test database names MUST end with '_test'.
POWER_LOOP_TEST_PG_DSN="postgresql://user:pass@127.0.0.1:5432/power_loop_spec_test" \
POWER_LOOP_TEST_MYSQL_DSN="mysql://root:pass@127.0.0.1:33306/power_loop_spec_test" \
pytest --no-real -m "not bench" -n auto -q
```

Run an offline example or reproducible SQL budget & throughput benchmark directly:

```bash
# Single-process durable runtime
python examples/runtime_single_process.py

# Real OS SIGKILL crash & cross-language owner_epoch takeover demo
python examples/46_cross_lang_crash_takeover.py

# Reproducible SQL statement budget & durable throughput benchmark (Markdown or --json)
python -m bench.sql_budget
```

---

## Documentation & Community

- [Architecture & 6-Table Schema](docs/architecture.md)
- [Runtime API & Startup Guide](docs/runtime-12.md)
- [YAML 1.2 Workflows & Selective `resume()`](docs/workflow-yaml.md)
- [LLM Providers, Reasoning Control & Probes](docs/providers.md)
- [Built-in Tools & Runtime Tool Contracts](docs/runtime-tool-contracts.md)
- [Hooks & Event Streams](docs/hooks.md) · [Events Reference](docs/events.md)
- [Authoritative Stable Exports (`STABLE_API`)](power_loop/__init__.py)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md)

## License

[MIT](LICENSE)
