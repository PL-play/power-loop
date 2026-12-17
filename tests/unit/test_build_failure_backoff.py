"""Regression tests for factory.build() failure backoff and max-attempts terminalization."""
from __future__ import annotations

import asyncio

import pytest

from power_loop import RegistryRuntimeFactory, Runtime
from power_loop.agent.runtime_store import RuntimeInputStore
from power_loop.agent.runtime_types import InputRef, RuntimeRequestError

from .session_native_fixture import ACTOR, target

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _failing_factory(calls: list[int], code: str = "definition_unavailable"):
    factory = RegistryRuntimeFactory()

    async def build(descriptor, context):
        calls.append(1)
        raise RuntimeRequestError(code, "fixed profile mismatch")

    factory.register("test.agent@215", build)
    return factory


async def test_build_failure_backoff_stops_periodic_tick_spin(registry_store):
    """When factory.build() fails, repeated periodic_tick/recover calls during backoff
    must not re-claim or increment owner_epoch, while leaving the session queued for
    any capable node."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    root = await target(port)
    await port.accept(root, "go", message_id="m1", actor=ACTOR)

    calls: list[int] = []
    runtime = Runtime(
        store=store,
        factory=_failing_factory(calls),
        node_id="node-a",
        boot_id="b1",
        recovery_interval_s=None,
        timers_enabled=False,
        build_failure_backoff_s=60.0,
        build_failure_max_backoff_s=300.0,
        build_failure_max_attempts=None,
    )
    try:
        await runtime.worker.start()
        await runtime.worker.periodic_tick()
        async with asyncio.timeout(5):
            while not calls:
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.08)

        row_after_first = await store._db.fetchone(
            f"SELECT execution_state, owner_epoch FROM {store.t.sessions} WHERE session_id=?",
            (root.session_id,),
        )
        assert row_after_first["execution_state"] == "queued"
        first_epoch = int(row_after_first["owner_epoch"])
        assert len(calls) == 1

        # Subsequent periodic ticks and recover scans during backoff must not re-claim.
        for _ in range(5):
            await runtime.worker.periodic_tick()
            await runtime.worker.recover()
        await asyncio.sleep(0.08)

        row_after_ticks = await store._db.fetchone(
            f"SELECT execution_state, owner_epoch FROM {store.t.sessions} WHERE session_id=?",
            (root.session_id,),
        )
        assert row_after_ticks["execution_state"] == "queued"
        assert int(row_after_ticks["owner_epoch"]) == first_epoch
        assert len(calls) == 1
    finally:
        await runtime.worker.shutdown(timeout_s=2)
        await runtime.client.aclose()
        await runtime.transport.aclose()


async def test_build_failure_max_attempts_terminalizes_unbuildable_session(registry_store):
    """With build_failure_max_attempts set, an unbuildable session settles cleanly as
    failed/idle instead of staying queued forever on a single-node deployment."""
    store, _ = registry_store
    port = RuntimeInputStore(store)
    root = await target(port)
    await port.accept(root, "go", message_id="m1", actor=ACTOR)

    calls: list[int] = []
    runtime = Runtime(
        store=store,
        factory=_failing_factory(calls),
        node_id="single-node",
        boot_id="b1",
        recovery_interval_s=None,
        timers_enabled=False,
        build_failure_backoff_s=0.0,
        build_failure_max_backoff_s=0.0,
        build_failure_max_attempts=3,
    )
    try:
        await runtime.worker.start()
        for expected in (1, 2, 3):
            await runtime.worker.periodic_tick()
            async with asyncio.timeout(5):
                while len(calls) < expected:
                    await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)

        row = await store._db.fetchone(
            f"SELECT execution_state FROM {store.t.sessions} WHERE session_id=?",
            (root.session_id,),
        )
        assert row["execution_state"] == "idle"
        status = await port.inspect(InputRef(store.store_id, root.session_id, "m1"), actor=ACTOR)
        assert status.terminal_status == "failed"
        assert status.error_code == "definition_unavailable"
        assert len(calls) == 3

        # Further ticks must remain quiet.
        await runtime.worker.periodic_tick()
        await asyncio.sleep(0.05)
        assert len(calls) == 3
    finally:
        await runtime.worker.shutdown(timeout_s=2)
        await runtime.client.aclose()
        await runtime.transport.aclose()
