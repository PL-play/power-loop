"""Reproducible SQL statement budget & durable throughput benchmark for `power-loop`.

Measures:
  1. Control-plane SQL budgets on SQLite (stdlib ``sqlite3``):
     - Standard 3-tx path (``accept`` + ``claim`` + ``final``): budget <= 10 SQL, 3 tx, 0 legacy
     - Fused 2-tx path (``accept_and_claim`` + ``final``): budget <= 7 SQL, 2 tx, 0 legacy
     - End-to-end ``StatefulAgentLoop`` 0 tool rounds vs 3 tool rounds:
       verifies ``+0`` control-plane SQL (``sessions``/``follow_up_queue``/``timers``) per tool round.
  2. Durable end-to-end throughput & latency on on-disk SQLite WAL:
     - Sequential turns (1 session x N turns)
     - Concurrent fan-out (K sessions x M turns each)

Run:
    python -m bench.sql_budget             # full benchmark (Markdown table)
    python -m bench.sql_budget --smoke     # fast CI check
    python -m bench.sql_budget --json      # machine-readable JSON output
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import re
import tempfile
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import power_loop
from power_loop import (
    AgentLoopConfig,
    LLMResponse,
    RuntimeDescriptor,
    StatefulAgentLoop,
    ToolDefinition,
    ToolRegistry,
    TrustedActor,
)
from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.runtime.pricing import Free
from power_loop.runtime.store.factory import open_store

_LEGACY_TABLES = (
    "task_store",
    "jobs",
    "job_events",
    "execution_checkpoints",
    "session_controls",
    "session_obligations",
)


class _CountingTx:
    """Proxy around a transaction handle so inner calls count SQL without re-entering DB locks."""

    def __init__(self, parent: _CountingDB, tx: Any) -> None:
        self._parent = parent
        self._tx = tx
        self.dialect = parent.dialect

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tx, name)

    async def execute(self, sql: str, params: Any = ()) -> Any:
        self._parent.sql_log.append(" ".join(sql.split()))
        return await self._tx.execute(sql, params)

    async def executemany(self, sql: str, param_seq: Any) -> Any:
        self._parent.sql_log.append(" ".join(sql.split()))
        return await self._tx.executemany(sql, param_seq)

    async def fetchone(self, sql: str, params: Any = ()) -> Any:
        self._parent.sql_log.append(" ".join(sql.split()))
        return await self._tx.fetchone(sql, params)

    async def fetchall(self, sql: str, params: Any = ()) -> Any:
        self._parent.sql_log.append(" ".join(sql.split()))
        return await self._tx.fetchall(sql, params)


class _CountingDB:
    """Thin proxy around a power-loop DB adapter that counts SQL statements and transactions."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.dialect = inner.dialect
        self.sql_log: list[str] = []
        self.transactions: int = 0
        self._tx_depth: int = 0

    def reset(self) -> None:
        self.sql_log.clear()
        self.transactions = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def execute(self, sql: str, params: Any = ()) -> Any:
        self.sql_log.append(" ".join(sql.split()))
        return await self._inner.execute(sql, params)

    async def executemany(self, sql: str, param_seq: Any) -> Any:
        self.sql_log.append(" ".join(sql.split()))
        return await self._inner.executemany(sql, param_seq)

    async def fetchone(self, sql: str, params: Any = ()) -> Any:
        self.sql_log.append(" ".join(sql.split()))
        return await self._inner.fetchone(sql, params)

    async def fetchall(self, sql: str, params: Any = ()) -> Any:
        self.sql_log.append(" ".join(sql.split()))
        return await self._inner.fetchall(sql, params)

    @asynccontextmanager
    async def transaction(self) -> Any:
        if self._tx_depth == 0:
            self.transactions += 1
        self._tx_depth += 1
        try:
            async with self._inner.transaction() as tx:
                yield _CountingTx(self, tx)
        finally:
            self._tx_depth -= 1


_TARGET_TABLE_RE = re.compile(
    r"^\s*(?:insert\s+(?:or\s+\w+\s+|ignore\s+)?into|update|delete\s+from)\s+([a-z0-9_]+)",
    re.I,
)
_SELECT_TABLE_RE = re.compile(r"^\s*select\b.*?\bfrom\s+([a-z0-9_]+)", re.I)


def _primary_table(sql: str) -> str:
    m = _TARGET_TABLE_RE.match(sql) or _SELECT_TABLE_RE.match(sql)
    return m.group(1).lower() if m else ""


def _is_control_plane_sql(sql: str) -> bool:
    return _primary_table(sql) in {"pl_sessions", "pl_follow_up_queue", "pl_timers"}


def _is_legacy_sql(sql: str) -> bool:
    low = sql.lower()
    return any(f"pl_{tbl}" in low for tbl in _LEGACY_TABLES)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


@dataclass
class SqlBudgetRow:
    scenario: str
    total_sql: int
    control_sql: int
    transactions: int
    legacy_sql: int
    budget: str
    passed: bool


@dataclass
class ThroughputRow:
    scenario: str
    sessions: int
    total_turns: int
    elapsed_ms: float
    turns_per_sec: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


class _StubLLM:
    def __init__(self, tool_rounds: int = 0) -> None:
        self._tool_rounds = tool_rounds
        self._calls = 0

    def reset(self) -> None:
        self._calls = 0

    async def complete(self, request: Any, **kwargs: Any) -> LLMResponse:
        self._calls += 1
        if self._calls <= self._tool_rounds:
            return LLMResponse(
                raw_text="",
                tool_calls=[
                    {
                        "id": f"tc_{self._calls}",
                        "type": "function",
                        "function": {
                            "name": "ping_tool",
                            "arguments": json.dumps({"step": self._calls}),
                        },
                    }
                ],
            )
        return LLMResponse(raw_text=f"done-after-{self._tool_rounds}-tool-rounds")

    async def close(self) -> None:
        return None


async def measure_sql_budgets() -> list[SqlBudgetRow]:
    store = await open_store(":memory:", table_prefix="pl_")
    counted = _CountingDB(store._db)
    store._db = counted
    port = RuntimeInputStore(store)
    actor = TrustedActor(tenant_id="bench-tenant", principal_id="bench-user", session_id=None)
    descriptor = RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref="bench/sql@215",
        model_profile_ref=None,
        tool_profile_ref="tools/default@215",
        hook_profile_ref="hooks/default@215",
        resource_profile_ref="resources/default@215",
        config={},
        host_context={},
    )
    target = await port.create_session(descriptor, actor=actor)
    rows: list[SqlBudgetRow] = []

    try:
        # 1. Standard 3-tx path: accept + claim + final
        counted.reset()
        await port.accept(target, "standard hello", message_id="m_std", actor=actor)
        std_batch = await port.claim(target, node_id="bench-n1", boot_id="b1", ttl_s=30.0)
        if std_batch is None:
            raise RuntimeError("expected claim batch")
        await port.final(std_batch, status="completed", final_text="standard reply")
        std_total = len(counted.sql_log)
        std_ctrl = sum(1 for s in counted.sql_log if _is_control_plane_sql(s))
        std_legacy = sum(1 for s in counted.sql_log if _is_legacy_sql(s))
        rows.append(
            SqlBudgetRow(
                scenario="Standard send (accept + claim + final)",
                total_sql=std_total,
                control_sql=std_ctrl,
                transactions=counted.transactions,
                legacy_sql=std_legacy,
                budget="<= 10 SQL, 3 tx, 0 legacy",
                passed=std_total <= 10 and counted.transactions == 3 and std_legacy == 0,
            )
        )

        # 2. Fused 2-tx path: accept_and_claim + final
        counted.reset()
        _, fused_batch, _ = await port.accept_and_claim(
            target,
            "fused hello",
            message_id="m_fused",
            actor=actor,
            node_id="bench-n1",
            boot_id="b1",
            ttl_s=30.0,
        )
        if fused_batch is None:
            raise RuntimeError("expected fused batch")
        await port.final(fused_batch, status="completed", final_text="fused reply")
        fused_total = len(counted.sql_log)
        fused_ctrl = sum(1 for s in counted.sql_log if _is_control_plane_sql(s))
        fused_legacy = sum(1 for s in counted.sql_log if _is_legacy_sql(s))
        rows.append(
            SqlBudgetRow(
                scenario="Fused send (accept_and_claim + final)",
                total_sql=fused_total,
                control_sql=fused_ctrl,
                transactions=counted.transactions,
                legacy_sql=fused_legacy,
                budget="<= 7 SQL, 2 tx, 0 legacy",
                passed=fused_total <= 7 and counted.transactions == 2 and fused_legacy == 0,
            )
        )

        # 3. End-to-end StatefulAgentLoop: 0 tool rounds vs 3 tool rounds -> +0 control SQL/round
        registry = ToolRegistry()

        async def _ping_tool(step: int = 0) -> dict[str, Any]:
            return {"ok": True, "step": step}

        registry.register(
            ToolDefinition(
                name="ping_tool",
                description="Minimal benchmark tool",
                input_schema={"type": "object", "properties": {"step": {"type": "integer"}}},
                pricing=Free("benchmark"),
            ),
            _ping_tool,
        )

        cfg = AgentLoopConfig(context_budget_tokens=10**9)

        llm0 = _StubLLM(tool_rounds=0)
        async with StatefulAgentLoop.open(
            store=store,
            llm=llm0,
            tool_registry=registry,
            config=cfg,
            timers_enabled=False,
            recovery_interval_s=None,
        ) as loop0:
            warm0 = await loop0.send("warmup")
            llm0.reset()
            counted.reset()
            res0 = await loop0.send("zero-tool turn", session_id=warm0.session_id)
            if res0.status != "completed":
                raise RuntimeError(f"0-tool turn failed: {res0!r}")
            loop0_total = len(counted.sql_log)
            loop0_ctrl = sum(1 for s in counted.sql_log if _is_control_plane_sql(s))
            loop0_tx = counted.transactions
            loop0_legacy = sum(1 for s in counted.sql_log if _is_legacy_sql(s))

        llm3 = _StubLLM(tool_rounds=3)
        async with StatefulAgentLoop.open(
            store=store,
            llm=llm3,
            tool_registry=registry,
            config=cfg,
            timers_enabled=False,
            recovery_interval_s=None,
        ) as loop3:
            warm3 = await loop3.send("warmup")
            llm3.reset()
            counted.reset()
            res3 = await loop3.send("three-tool turn", session_id=warm3.session_id)
            if res3.status != "completed":
                raise RuntimeError(f"3-tool turn failed: {res3!r}")
            loop3_total = len(counted.sql_log)
            loop3_ctrl = sum(1 for s in counted.sql_log if _is_control_plane_sql(s))
            loop3_tx = counted.transactions
            loop3_legacy = sum(1 for s in counted.sql_log if _is_legacy_sql(s))

        ctrl_delta = loop3_ctrl - loop0_ctrl
        rows.append(
            SqlBudgetRow(
                scenario="StatefulAgentLoop (0 tool rounds)",
                total_sql=loop0_total,
                control_sql=loop0_ctrl,
                transactions=loop0_tx,
                legacy_sql=loop0_legacy,
                budget="baseline (0 legacy)",
                passed=loop0_legacy == 0,
            )
        )
        rows.append(
            SqlBudgetRow(
                scenario="StatefulAgentLoop (3 tool rounds)",
                total_sql=loop3_total,
                control_sql=loop3_ctrl,
                transactions=loop3_tx,
                legacy_sql=loop3_legacy,
                budget=f"control delta {ctrl_delta:+d} (must be +0)",
                passed=ctrl_delta == 0 and loop3_legacy == 0,
            )
        )
    finally:
        await store.close()

    return rows


async def measure_throughput(
    seq_turns: int,
    fanout_sessions: int,
    fanout_turns_per_session: int,
) -> list[ThroughputRow]:
    with tempfile.TemporaryDirectory(prefix="power-loop-bench-") as tmp:
        dsn = f"sqlite:///{Path(tmp) / 'bench.db'}"
        cfg = AgentLoopConfig(context_budget_tokens=10**9)
        async with StatefulAgentLoop.open(
            dsn,
            llm=_StubLLM(tool_rounds=0),
            config=cfg,
            timers_enabled=False,
            recovery_interval_s=None,
        ) as loop:
            warm = await loop.send("warmup")
            seq_sid = warm.session_id

            # 1. Sequential durable turns on 1 session
            seq_lat: list[float] = []
            t_seq_start = time.perf_counter()
            for i in range(seq_turns):
                t0 = time.perf_counter()
                res = await loop.send(f"turn-{i}", session_id=seq_sid)
                if res.status != "completed":
                    raise RuntimeError(f"seq turn {i} failed: {res!r}")
                seq_lat.append((time.perf_counter() - t0) * 1000.0)
            seq_elapsed_ms = (time.perf_counter() - t_seq_start) * 1000.0
            seq_lat.sort()

            # 2. Concurrent multi-session fan-out on the same SQLite WAL database
            fan_lat: list[float] = []

            async def _run_session(idx: int) -> None:
                first = await loop.send(f"s{idx}-init")
                sid = first.session_id
                for t in range(fanout_turns_per_session):
                    t0 = time.perf_counter()
                    res = await loop.send(f"s{idx}-t{t}", session_id=sid)
                    if res.status != "completed":
                        raise RuntimeError(f"fanout s{idx} t{t} failed: {res!r}")
                    fan_lat.append((time.perf_counter() - t0) * 1000.0)

            t_fan_start = time.perf_counter()
            await asyncio.gather(*(_run_session(i) for i in range(fanout_sessions)))
            fan_elapsed_ms = (time.perf_counter() - t_fan_start) * 1000.0
            fan_lat.sort()
            fan_total = fanout_sessions * fanout_turns_per_session

    return [
        ThroughputRow(
            scenario="Sequential durable turns (SQLite WAL)",
            sessions=1,
            total_turns=seq_turns,
            elapsed_ms=round(seq_elapsed_ms, 1),
            turns_per_sec=round((seq_turns / seq_elapsed_ms) * 1000.0, 1),
            p50_ms=round(_percentile(seq_lat, 50), 2),
            p95_ms=round(_percentile(seq_lat, 95), 2),
            p99_ms=round(_percentile(seq_lat, 99), 2),
        ),
        ThroughputRow(
            scenario=f"Concurrent fan-out ({fanout_sessions} sessions, SQLite WAL)",
            sessions=fanout_sessions,
            total_turns=fan_total,
            elapsed_ms=round(fan_elapsed_ms, 1),
            turns_per_sec=round((fan_total / fan_elapsed_ms) * 1000.0, 1),
            p50_ms=round(_percentile(fan_lat, 50), 2),
            p95_ms=round(_percentile(fan_lat, 95), 2),
            p99_ms=round(_percentile(fan_lat, 99), 2),
        ),
    ]


def format_markdown(
    env: dict[str, Any],
    sql_rows: list[SqlBudgetRow],
    tp_rows: list[ThroughputRow],
) -> str:
    lines = [
        f"# power-loop Benchmark ({env['sdk_version']})",
        "",
        f"- Runtime: Python {env['python_version']} on {env['os']} ({env['cpu_count']} vCPU)",
        "- Storage: SQLite (`sqlite3`, Schema 18 / Protocol 43, zero-latency stub LLM)",
        "",
        "## 1. Control-Plane SQL Budgets",
        "",
        "| Scenario | Total SQL | Control SQL | Tx | Legacy SQL | Budget | Pass |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in sql_rows:
        lines.append(
            f"| {r.scenario} | {r.total_sql} | {r.control_sql} | {r.transactions} "
            f"| {r.legacy_sql} | {r.budget} | {'PASS' if r.passed else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## 2. Durable End-to-End Throughput & Latency",
            "",
            "| Scenario | Sessions | Turns | Elapsed (ms) | Turns/sec | p50 (ms) | p95 (ms) | p99 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in tp_rows:
        lines.append(
            f"| {r.scenario} | {r.sessions} | {r.total_turns} | {r.elapsed_ms} "
            f"| {r.turns_per_sec} | {r.p50_ms} | {r.p95_ms} | {r.p99_ms} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m bench.sql_budget",
        description="Reproducible SQL statement budget & durable throughput benchmark.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run fast CI smoke subset")
    parser.add_argument("--turns", type=int, default=None, help="Sequential durable turns count")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    args = parser.parse_args(list(argv) if argv is not None else None)

    seq_turns = args.turns if args.turns is not None else (25 if args.smoke else 200)
    fanout_sessions = 4 if args.smoke else 8
    fanout_turns_per_session = 6 if args.smoke else 25

    env = {
        "sdk_version": power_loop.__version__,
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count() or 1,
        "mode": "smoke" if args.smoke else "full",
    }

    async def _run() -> tuple[list[SqlBudgetRow], list[ThroughputRow]]:
        sql_rows = await measure_sql_budgets()
        tp_rows = await measure_throughput(seq_turns, fanout_sessions, fanout_turns_per_session)
        return sql_rows, tp_rows

    sql_rows, tp_rows = asyncio.run(_run())
    all_passed = all(r.passed for r in sql_rows)

    if args.json:
        payload = {
            "env": env,
            "sql_budgets": [asdict(r) for r in sql_rows],
            "throughput": [asdict(r) for r in tp_rows],
            "all_passed": all_passed,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_markdown(env, sql_rows, tp_rows))

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
