# Changelog

All notable public releases of `power-loop` (`PL-play/power-loop`) are documented here.
This project follows Semantic Versioning and implements **Schema 18 + Protocol 43** (`PL-play/power-loop-spec`).

## [Unreleased]

## [14.19.0] - 2027-01-02

### Added
- **Unified Subagent Engine (`SubagentManager`) & Dual Surfaces (`2+1` JSON / `agent_ctl` Virtual CLI)**:
  - Protocol-agnostic `SubagentManager` (Spec 08) implementing 7 lifecycle primitives (`roles`, `run`, `send`, `ps`, `logs`, `wait`, `kill`), unified distributed routing, zero-DDL `sync_wait` suppression with atomic `promote_sync_wait_to_async` timeout promotion, ref-counted `suspend_execution_slot`, strict monotonic read-only inheritance, 3-state `allowed_definitions`, per-parent spawn mutex, post-commit LRU cleanup via `inputs.close()`, and SQL-level `lifecycle='open'` filtering.
  - Compact `2+1` JSON tools (`spawn_agent`, `message_agent`, `manage_agents`) and in-process virtual CLI `agent_ctl({ command, input? })` on shared `cli_kit` (zero shell execution, built-in `--help` & typo hints, depth-trimmed `LEAF_AGENT_CTL_DEFINITION`).
  - Four subagent lifecycle hook points (`SUBAGENT_BEFORE_SPAWN`, `SUBAGENT_SPAWNED`, `SUBAGENT_SETTLED`, `SUBAGENT_SIGNALED`), with legacy `create_spawn_agent_tool` preserved for backward compatibility.
- **Unified Workflow Engine (`WorkflowManager`) & Dual Surfaces (`2+1` JSON / `workflow_ctl` Virtual CLI)**:
  - Protocol-agnostic `WorkflowManager` (Spec 09) implementing 9 primitives (`templates`, `syntax`, `check`, `run`, `send`, `ps`, `logs`, `wait`, `kill`), template allowlisting, workspace/inline YAML execution, strict fail-closed ceilings (`tool_exclude`, `allowed_skills`, `stop_at_remaining_pct`, depth limits), and single-transaction `resume_run` with structured `resume_meta`.
  - Compact `2+1` JSON tools (`run_workflow`, `message_workflow`, `manage_workflows`) and in-process virtual CLI `workflow_ctl({ command, input? })` supporting multi-line YAML via `input` and explicit `--bg=false`.
  - Zero-DDL `workflow_driver` / `workflow_result` `sync_wait` suppression, continuation-chain-aware `attach_sync_wait`, single-source `RuntimeWorker` `on_workflow_driver_settled` terminal callback, leaf-node `awaited` priority handoff in `DurableExecutor`, and four workflow lifecycle hook points (`WORKFLOW_BEFORE_RUN`, `WORKFLOW_STARTED`, `WORKFLOW_SETTLED`, `WORKFLOW_SIGNALED`), with legacy `register_workflow_tool(s)` and `STABLE_API` preserved unchanged.
- **Pluggable `FileBackend`, Async Multimodal Attachments & `on_before_final` Hook**:
  - Multi-root `FileBackend` abstraction (Spec 07, default `LocalFileBackend`) wired across built-in filesystem/search tools, skills loader, and workflow facade for stateless/remote-sandbox hosts.
  - Async `AttachmentReader` multimodal loading and `ExecutionEnvironment.on_before_final` lifecycle hook invoked before lease release.
- `StatefulAgentLoop.open(...)` one-line async context manager and `Result.session_id` for 15-line quickstart ergonomics.
- Read-only operational CLI `power-loop inspect` (`python -m power_loop inspect`) for inspecting SQLite / PostgreSQL 16 / MySQL 8.4 session trees, leases, timers, pending inbox items, and per-session details (`--json`, strictly `SchemaPolicy.VERIFY`).
- Real PostgreSQL 16 & MySQL 8.4 CI job (`db-conformance`) in GitHub Actions.
- Tag-triggered release workflow (`.github/workflows/release.yml`) with PyPI OIDC Trusted Publishing, clean-venv wheel smoke tests, SHA256 checksums, and automated GitHub Releases (see `RELEASING.md`).
- Real OS `SIGKILL` cross-language crash takeover demo (`examples/46_cross_lang_crash_takeover.py`) and reproducible SQL budget & durable throughput benchmark (`python -m bench.sql_budget`).

### Changed
- Repository hygiene cleanup: consolidated development onto `main`, neutralized built-in tool descriptions, removed internal design/history notes and personal tool artifacts, renamed internal-numbered examples (`timers_durable.py`, `runtime_single_process.py`, `runtime_shared_workers.py`), added GitHub issue/PR templates, and synced `spec` submodule (Specs 07–09).

### Fixed
- Comprehensive runtime security, storage, cancellation/recovery, pipeline, and CLI hardening across SQLite, PostgreSQL 16, and MySQL 8.4 with zero hot-path SQL budget regressions (`test_send_sql_profile.py`).
- `multimodal._check_regular_file`: evaluate `MAX_ATTACHMENT_BYTES` dynamically at call time rather than binding at function definition time (fixes size enforcement in environments without Pillow).
- Resolved all `ruff` and `mypy` strict checks across the package.

## [14.18.0] - 2026-12-29

### Changed
- **Strictly Non-Blocking `message_agent` & Unified `auto_close` Rewake Quota (`0 / 1 / ∞`)**:
  - Removed blocking Condition 4 (`awaiting_reply_send_index` / `waiting_reply`) suspension and legacy `continuation_mode` / `default_if_continuing` parameters so `message_agent` never suspends an agent loop or withholds `agent_result`.
  - Accepted both `target_session_id` (primary) and `target` (backward-compatible alias) with strict conflict validation (`invalid_options`).
  - Tracked unclosed child-to-parent `message_agent` turns across `accept_and_claim`, `claim`, `reclaim`, `claim_follow_up`, and queued replies (`+0` hot-path SQL, zero Schema 18 DDL), delivering structured `unclosed_message_agent`, `rewake_remaining`, and normative `notice` fields in `agent_result`.
  - Granted a 1-shot automatic `rewake_quota` (`1 -> 0`) when an `auto_close=True` child finishes with an unclosed parent message, allowing the direct parent to reopen the closed child in place via `message_agent` with full history (or ignore with zero active-list clutter), while `close()`, `set_lifecycle('closed')`, and `cancel()` clear any remaining quota and subtree event subscriptions stay synchronized across revivable closed children.
  - Surfaced `rewake_remaining` in `list(include_closed=True)`, `status`, `tree`, and `power-loop inspect` (both overview and detail modes).

## [14.17.1] - 2026-12-29

### Fixed
- **Subtree Event Subscriptions & Lifecycle Hardening**:
  - Enforced cross-subtree/sibling/self subscription authorization and `subscriber_session_id` anti-spoofing at `RuntimeInputStore` (`create_child` / `update_subtree_subscriptions`), fail-closed `max_active_children` & `default_coalesce_seconds` validation, closed-caller rejection, escaped `LIKE` matching (`ESCAPE '!'`), and target close/rebind/depth-shift TOCTOU retries.
  - Reclaimed expired TTL rules before quota checks, penetrated closed historical children with fast `CapacityError` above 256 active nodes, isolated `passive` + `steer` aggregation, added PostgreSQL `40P01` / MySQL `1213` deadlock retries, staged `next_descriptor_json` cleanup, and accurate `future:off` `active_count`.
  - Skipped `host_managed_wake: true` rows in default wake scans/promotion, enforced `depth <= 64` / 8-clause / 16-identifier / 128-char / non-empty `tools` bounds, unified `cancel_by="removed"` / `error_code="unsubscribed"` / `corrupt_sub_evt`, and synced non-BMP `sub.v2` hash vectors with `power-loop-spec` and `@power-loop/sdk`.

## [14.17.0] - 2026-12-29

### Added
- **Query-Based Subtree Event Subscriptions (`sub.v2`)**: compact Query DSL (`L0`, `L2+`, `L2..3`, `def:`, `name:`, `on:`, `tools:`, `passive:`, `wake:`, `delivery:`, `ttl:`, `future:on|off`, `;`) and JSON fallback with cross-language Unicode code-point hashing, TTL expiration, `future:on|off`, cascading `unsubscribe` penetrating closed intermediate nodes, unclaimed wake/timer voiding, `owner_epoch` lease fencing, and host controls (`max_active_children`, `default_coalesce_seconds`, `enable_subscriptions=False`).
- **Fidelity-Split Anti-Imitation Projection (`ProjectedRepresentation` v2)** & **13-Rule Pre-LLM History Sanitizer**: eliminates synthetic argument placeholders from `assistant.tool_calls`, renders oversized/condensed sends as read-only `[History digest · send #N]` user blocks with `recall_send` coordinates, protects KV prompt caches, and preserves strict 3-dialect SQL budgets (`+0` control-plane SQL per tool round).
- **Durable Execution Core**: 6-table Schema 18 (`pl_*`) across SQLite (stdlib), PostgreSQL 16, and MySQL 8.4; atomic `owner_epoch` lease fencing; durable `schedule_wakeup` timers; async subagent trees with cascading cancel; YAML 1.2 DAG workflows with selective downstream `resume()`; Stdio/HTTP MCP tools; and live Python ↔ TypeScript same-DB interoperability.
