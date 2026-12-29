"""Example 46: Real OS-level SIGKILL crash & cross-language owner_epoch takeover.

Demonstrates durable crash recovery on a shared Schema 18 SQLite database:
  1. Spawns a real child worker OS process (TypeScript `@power-loop/sdk` when Node.js
     and a built sibling `power-loop-ts` repo are available, otherwise a separate child
     Python `power-loop` process).
  2. The child worker opens the shared SQLite DB, creates a session, accepts a user turn,
     claims the session at ``owner_epoch = 1`` with a 250ms lease, and stalls.
  3. The parent process kills the child with ``SIGKILL`` (hard crash, zero cleanup).
  4. Read-only ``power-loop inspect`` prints the orphaned ``running`` session.
  5. After the 250ms lease expires, a Python ``power-loop`` rescue worker opens the EXACT
     same SQLite DB (``schema="verify"``), discovers the expired lease, atomically reclaims
     at ``owner_epoch = 2``, proves a stale ``owner_epoch = 1`` commit is rejected with
     ``SessionLeaseLost``, and finishes the turn cleanly.

Run:
    python examples/46_cross_lang_crash_takeover.py
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from power_loop import SessionLeaseLost, TargetRef, TrustedActor
from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.cli import format_inspection, inspect_store
from power_loop.runtime.store.factory import open_store

_TS_CRASHING_WORKER = """
import { pathToFileURL } from "node:url";

const sdkPath = process.argv[1];
const dsn = process.argv[2];
const sdk = await import(pathToFileURL(sdkPath).href);
const store = await sdk.openStore(dsn, { tablePrefix: "pl_" });
const port = new sdk.RuntimeInputStore(store);
const actor = sdk.createTrustedActor("tenant-1", "user-1", null);
const target = await port.createSession(
  sdk.validateRuntimeDescriptor({
    schema_version: 2,
    kind: "agent",
    definition_ref: "demo/crash-takeover@215",
    model_profile_ref: null,
    tool_profile_ref: "tools/default@215",
    hook_profile_ref: "hooks/default@215",
    resource_profile_ref: "resources/default@215",
    config: {},
    host_context: {},
  }),
  { actor },
);
const receipt = await port.accept(target, "Analyze Q4 risk exposure", {
  messageId: "msg-sigkill-demo",
  actor,
});
const batch = await port.claim(target, { nodeId: "ts-worker-crash", bootId: "ts-boot-1", ttlS: 0.25 });
if (!batch) throw new Error("expected TypeScript worker to claim session");
console.log(JSON.stringify({
  ready: true,
  lang: "typescript",
  pid: process.pid,
  store_id: target.store_id,
  session_id: target.session_id,
  message_id: receipt.message_id,
  owner_epoch: batch.ownerEpoch,
}));
setInterval(() => {}, 60_000);
"""

_PY_FALLBACK_CRASHING_WORKER = """
import asyncio, json, os, sys
from power_loop import RuntimeDescriptor, TrustedActor
from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.runtime.store.factory import open_store

async def main(dsn: str) -> None:
    store = await open_store(dsn, table_prefix="pl_")
    port = RuntimeInputStore(store)
    actor = TrustedActor(tenant_id="tenant-1", principal_id="user-1", session_id=None)
    descriptor = RuntimeDescriptor(
        schema_version=2,
        kind="agent",
        definition_ref="demo/crash-takeover@215",
        model_profile_ref=None,
        tool_profile_ref="tools/default@215",
        hook_profile_ref="hooks/default@215",
        resource_profile_ref="resources/default@215",
        config={},
        host_context={},
    )
    target = await port.create_session(descriptor, actor=actor)
    receipt = await port.accept(
        target,
        "Analyze Q4 risk exposure",
        message_id="msg-sigkill-demo",
        actor=actor,
    )
    batch = await port.claim(target, node_id="py-worker-crash", boot_id="py-boot-crash", ttl_s=0.25)
    if batch is None:
        raise RuntimeError("expected child Python worker to claim session")
    print(json.dumps({
        "ready": True,
        "lang": "python",
        "pid": os.getpid(),
        "store_id": target.store_id,
        "session_id": target.session_id,
        "message_id": receipt.message_id,
        "owner_epoch": batch.owner_epoch,
    }), flush=True)
    await asyncio.sleep(60)

asyncio.run(main(sys.argv[1]))
"""


def _detect_ts_sdk() -> tuple[str, Path] | None:
    node = shutil.which("node")
    if not node:
        return None
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        Path(os.environ["POWER_LOOP_TS_DIST"]) if os.environ.get("POWER_LOOP_TS_DIST") else None,
        repo_root.parent / "power-loop-ts" / "dist" / "index.js",
    ]
    for path in candidates:
        if path and path.is_file():
            return node, path
    return None


def _spawn_and_kill_worker(dsn: str) -> dict[str, object]:
    ts = _detect_ts_sdk()
    if ts is not None:
        node_bin, sdk_dist = ts
        cmd = [node_bin, "--input-type=module", "-e", _TS_CRASHING_WORKER, "--", str(sdk_dist), dsn]
    else:
        print("[info] Built `@power-loop/sdk` not detected nearby; using a separate Python worker process.")
        cmd = [sys.executable, "-B", "-u", "-c", _PY_FALLBACK_CRASHING_WORKER, dsn]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None and proc.stderr is not None

    ready: dict[str, object] | None = None
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            parsed = json.loads(line)
            if parsed.get("ready"):
                ready = parsed
                break
    finally:
        if ready is None:
            proc.kill()
            _, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Worker exited before becoming ready:\n{err}")

    print(
        f"[step 1] {ready['lang']} worker (pid={ready['pid']}) claimed "
        f"session={ready['session_id']} at owner_epoch={ready['owner_epoch']}"
    )

    # Deliver hard OS crash (SIGKILL) — zero graceful cleanup.
    proc.kill()
    rc = proc.wait(timeout=5)
    print(f"[step 2] sent SIGKILL to pid={ready['pid']} -> process terminated (returncode={rc})")
    return ready


async def main() -> None:
    with tempfile.TemporaryDirectory(prefix="power-loop-ex46-") as tmp:
        dsn = f"sqlite:///{Path(tmp) / 'crash-takeover.db'}"
        crashed = _spawn_and_kill_worker(dsn)

        mid_crash = await inspect_store(dsn, table_prefix="pl_")
        print("\n[step 3] Read-only `power-loop inspect` immediately after SIGKILL:")
        print(format_inspection(mid_crash))

        await asyncio.sleep(0.34)

        store = await open_store(dsn, table_prefix="pl_", schema="verify")
        port = RuntimeInputStore(store)
        actor = TrustedActor(tenant_id="tenant-1", principal_id="user-1", session_id=None)
        target = TargetRef(store_id=str(crashed["store_id"]), session_id=str(crashed["session_id"]))
        crashed_epoch = int(crashed["owner_epoch"])  # type: ignore[arg-type]

        try:
            expired = await port.discover_expired_leases(limit=16)
            print(
                f"\n[step 4] Python rescue worker discovered {len(expired)} expired lease(s) "
                "in shared SQLite DB"
            )
            if not expired:
                raise RuntimeError("Expected at least 1 expired lease after SIGKILL + TTL")

            rescued = await port.reclaim_running(
                target,
                node_id="py-rescue-worker",
                boot_id="py-rescue-boot-1",
                ttl_s=30.0,
            )
            if rescued is None:
                raise RuntimeError("Expected Python rescue worker to reclaim the crashed session")
            if rescued.owner_epoch != crashed_epoch + 1:
                raise RuntimeError(
                    f"Expected owner_epoch={crashed_epoch + 1}, got {rescued.owner_epoch}"
                )
            print(
                f"[step 4] Python worker reclaimed session={target.session_id} "
                f"at owner_epoch={rescued.owner_epoch}"
            )

            stale_batch = dataclasses.replace(rescued, owner_epoch=crashed_epoch)
            fenced = False
            try:
                await port.final(
                    stale_batch,
                    status="completed",
                    final_text="stale result from dead epoch 1",
                )
            except SessionLeaseLost as exc:
                fenced = True
                print(
                    f"[step 5] stale owner_epoch={crashed_epoch} commit fenced out: "
                    f"{type(exc).__name__} ({exc})"
                )
            if not fenced:
                raise RuntimeError("Expected SessionLeaseLost for stale owner_epoch=1 write")

            await port.final(
                rescued,
                status="completed",
                final_text=(
                    f"Recovered by Python worker at owner_epoch={rescued.owner_epoch} "
                    f"after {crashed['lang']} SIGKILL."
                ),
            )

            from power_loop import InputRef

            result = await port.get_result(
                InputRef(
                    store_id=str(crashed["store_id"]),
                    session_id=str(crashed["session_id"]),
                    message_id=str(crashed["message_id"]),
                ),
                actor=actor,
            )
            if result is None or result.status != "completed":
                raise RuntimeError(f"Unexpected final result: {result!r}")
            print(f"[step 6] final status={result.status} text={result.final_text!r}")
        finally:
            await store.close()

        after_recovery = await inspect_store(
            dsn,
            table_prefix="pl_",
            session_id=str(crashed["session_id"]),
            messages_limit=10,
        )
        print("\n[step 7] Read-only `power-loop inspect --session` after recovery:")
        print(format_inspection(after_recovery))


if __name__ == "__main__":
    asyncio.run(main())
