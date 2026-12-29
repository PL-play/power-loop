"""Layer 1: Language-neutral Schema 18 + Protocol 43 conformance suite.

Runs the shared ``power-loop-spec`` conformance verifier (static 3-dialect DDL
parity + all 6 JSON vector suites: canonical_hash, descriptor_validation,
inbox_transitions, lease_fencing, projection_fold, workflow_dag) over SQLite
and—when *_test DSNs are configured—PostgreSQL 16 and MySQL 8.4.

This is the exact Python counterpart of ``power-loop-ts/tests/conformance/vectors.test.ts``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_VERIFIER = REPO_ROOT / "spec" / "harness" / "verify_python_ref.py"


@pytest.mark.unit
def test_power_loop_spec_conformance_vectors() -> None:
    if not SPEC_VERIFIER.is_file():
        pytest.skip("spec submodule not initialized (run `git submodule update --init`)")

    dialects = ["sqlite"]
    cmd = [
        sys.executable,
        "-B",
        str(SPEC_VERIFIER),
        "--power-loop-path",
        str(REPO_ROOT),
    ]

    pg_dsn = os.environ.get("POWER_LOOP_TEST_PG_DSN") or os.environ.get("POWER_LOOP_TASK_PG_DSN") or ""
    mysql_dsn = os.environ.get("POWER_LOOP_TEST_MYSQL_DSN") or os.environ.get("POWER_LOOP_TASK_MYSQL_DSN") or ""
    if pg_dsn:
        dialects.append("postgres")
        cmd.extend(["--pg-dsn", pg_dsn])
    if mysql_dsn:
        dialects.append("mysql")
        cmd.extend(["--mysql-dsn", mysql_dsn])

    cmd.extend(["--dialects", ",".join(dialects)])
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "POWER_LOOP_PY_ROOT": str(REPO_ROOT)}
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"spec conformance failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "failed=0" in proc.stdout, proc.stdout
