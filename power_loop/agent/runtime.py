"""The default single-process composition uses the same client/worker ports."""
from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from power_loop.agent.types import AgentLoopConfig

from .runtime_client import RuntimeClient
from .runtime_transport import MemoryMessageTransport
from .runtime_types import RuntimeRequestError, identifier

_PROCESS_BOOT_ID = uuid.uuid4().hex


@dataclass
class ExecutionEnvironment:
    llm: object
    tool_registry: object
    config: AgentLoopConfig
    hooks: object = None
    resources: object = None
    # A trusted factory may resolve an explicit host command instead of an LLM
    # turn. The registered name/arguments come from the frozen descriptor.
    command: tuple[str, dict] | None = None
    runtime_env: object = None
    workflow_file_io: object = None
    process_control: object = None
    resource_profile_ref: str | None = None
    resource_scope: str = "process"
    # Optional host event bus, resolved by the factory on this worker.
    event_bus: object = None
    # When False, ``llm`` is shared across turns/sessions (e.g. StatefulAgentLoop.open)
    # and must not be closed by per-turn ``env.aclose()``.
    owns_llm: bool = True
    # Optional pre-finalization hook invoked strictly BEFORE ``inputs.final()`` commits
    # the turn (and before ``aclose()``). Used for durable workspace flush / dehydrate.
    on_before_final: Callable[[], Awaitable[None]] | None = None

    async def aclose(self):
        if self.llm is not None and self.owns_llm:
            await self.llm.close()
        if self.resources is not None:
            await self.resources.aclose()


class RuntimeFactory(Protocol):
    """Resolve fixed profiles and execution_context.options.representation_ref.

    Builders receive the frozen request options; a missing referenced profile
    must raise definition_unavailable rather than silently use another profile.
    A factory may also expose a synchronous ``can_execute(descriptor)`` predicate
    for capability checks that must not construct execution resources.
    """
    async def preflight(self, required_profiles: frozenset[str]) -> None: ...
    async def build(self, descriptor, execution_context) -> ExecutionEnvironment: ...


class RegistryRuntimeFactory:
    def __init__(self):
        self._builders = {}
        self._capabilities = {}
        self.profiles = {"builtin.none@215", "builtin.empty@215"}
        self._preflights = {}

    def register_profile(self, name, *, preflight=None):
        """Declare a versioned port/resource and its async startup check.

        Checks resolve deployment configuration and resource references only;
        they must not invoke models or chargeable tools. No check runs per send.
        """
        if not name or "@" not in name:
            raise ValueError("a versioned profile name is required")
        self.profiles.add(name)
        if preflight is not None:
            self._preflights[name] = preflight

    def register(self, name, builder, *, profiles=(), can_execute=None):
        if not name or "@" not in name:
            raise ValueError("a versioned definition name is required")
        if name in self._builders:
            raise ValueError("definition already registered: " + name)
        self._builders[name] = builder
        self._capabilities[name] = can_execute
        self.profiles.update((name, *profiles))

    def can_execute(self, descriptor):
        predicate = self._capabilities.get(descriptor.definition_ref)
        if descriptor.definition_ref not in self._builders:
            return False
        return True if predicate is None else predicate(descriptor)

    async def preflight(self, required_profiles):
        missing = set(required_profiles) - self.profiles
        if missing:
            raise RuntimeRequestError("capability_unavailable", "missing profiles: " + ", ".join(sorted(missing)))
        for check in self._preflights.values():
            await check()

    async def build(self, descriptor, execution_context):
        builder = self._builders.get(descriptor.definition_ref)
        if builder is None:
            raise RuntimeRequestError("definition_unavailable", descriptor.definition_ref)
        return await builder(descriptor, execution_context)


class Runtime:
    def __init__(self, *, store, factory, node_id, boot_id=None, coordinator=None, transport=None,
                 wake_transport=None, fuse_local_send=True,
                 namespace="power-loop", capacity=8, session_lease_ttl_s=90.0,
                 recovery_interval_s=30.0, claim_limit=100, shared_execution=False, host_context_fields=None, hooks=None, hook_timeout_s=1.0,
                 timer_backend=None, timer_driver=None, timers_enabled=True, required_profiles=(),
                 definition_lookup=None,
                 build_failure_backoff_s=5.0, build_failure_max_backoff_s=300.0,
                 build_failure_max_attempts=None, event_wake_hook=None,
                 on_workflow_driver_settled=None):
        from .runtime_worker import RuntimeWorker
        if store.store_id is None:
            raise RuntimeRequestError("invalid_options", "current task store required")
        if not 1 <= claim_limit <= 100 or capacity < 1 or session_lease_ttl_s <= 0:
            raise ValueError("invalid runtime limits")
        identifier(node_id)
        boot_id = boot_id or _PROCESS_BOOT_ID
        identifier(boot_id)
        if hook_timeout_s <= 0:
            raise ValueError("hook_timeout_s must be positive")
        if recovery_interval_s is not None and recovery_interval_s <= 0:
            raise ValueError("recovery_interval_s must be positive or None")
        if build_failure_backoff_s < 0 or build_failure_max_backoff_s < build_failure_backoff_s:
            raise ValueError("invalid build failure backoff bounds")
        if build_failure_max_attempts is not None and build_failure_max_attempts < 1:
            raise ValueError("build_failure_max_attempts must be >= 1 or None")
        self.store, self.factory = store, factory
        self.definition_lookup = definition_lookup
        self.event_wake_hook = event_wake_hook
        self.build_failure_backoff_s = float(build_failure_backoff_s)
        self.build_failure_max_backoff_s = float(build_failure_max_backoff_s)
        self.build_failure_max_attempts = (
            None if build_failure_max_attempts is None else int(build_failure_max_attempts)
        )
        self.shared_execution = shared_execution
        self.fuse_local_send = bool(fuse_local_send)
        self.wake_transport = wake_transport
        self.required_profiles = frozenset(required_profiles)
        self.hooks, self.hook_timeout_s = hooks, hook_timeout_s
        self.node_id, self.boot_id, self.namespace = node_id, boot_id, namespace
        # The database lock is the default. Pass coordinator= for another service.
        if coordinator is None:
            from power_loop.runtime.store_session_ownership import StoreSessionOwnershipCoordinator
            coordinator = StoreSessionOwnershipCoordinator(store)
        self.coordinator = coordinator
        self.transport = transport or MemoryMessageTransport()
        shared_lock = coordinator is None or getattr(coordinator, "scope", "process") == "shared"
        if shared_execution and not (shared_lock and self.transport.capabilities.scope == "shared"):
            raise RuntimeRequestError("invalid_options", "shared_execution requires shared adapters")
        if shared_execution and not getattr(coordinator, "installs_session_fence", False):
            raise RuntimeRequestError("invalid_options", "shared coordinator must install the database session fence")
        self.host_context_fields = {k: frozenset(v) for k, v in (host_context_fields or {}).items()}
        self.capacity, self.claim_limit = capacity, claim_limit
        self.session_lease_ttl_s, self.recovery_interval_s = session_lease_ttl_s, recovery_interval_s
        self.client = RuntimeClient(
            store=store, transport=self.transport, namespace=namespace,
            hooks=hooks, hook_timeout_s=hook_timeout_s, wake_transport=wake_transport,
        )
        self.client._accepting = False
        from power_loop.runtime.timer_backend import StoreTimerBackend
        from power_loop.runtime.timers import TimerRunner
        if timer_backend is not None and timer_driver is None:
            raise RuntimeRequestError("invalid_options", "host timer_backend requires timer_driver")
        if not timers_enabled and (timer_backend is not None or timer_driver is not None):
            raise RuntimeRequestError("invalid_options", "disabled timers cannot have a backend/driver")
        self.timer_backend = (timer_backend or StoreTimerBackend(store)) if timers_enabled else None
        self.timer_driver = (timer_driver or TimerRunner(store=store, client=self.client, hooks=hooks)) if timers_enabled else None
        from power_loop.runtime.store.process_guard import ProcessStoreGuard
        # Create process guard when using default (non-shared) runtime configuration.
        # The guard prevents multiple independent processes from using the same store,
        # independent of whether the session-level coordinator scope is shared or process.
        self.process_guard = (ProcessStoreGuard(store, self.coordinator, self.transport)
            if not shared_execution and self.transport.capabilities.scope != "shared" else None)
        self.worker = RuntimeWorker(self)
        if on_workflow_driver_settled is not None:
            self.worker.on_workflow_driver_settled(on_workflow_driver_settled)
        self.client._local_worker = self.worker
        self._closed = False

    def status(self):
        from dataclasses import asdict
        return {"accepting": self.client._accepting, "required_profiles": sorted(self.required_profiles),
            "timer": asdict(self.timer_driver.status()) if self.timer_driver else None,
            "last_error": self.worker.last_error, "pending_sessions": len(self.worker._pending),
            "active_sessions": len(self.worker._active),
            "oldest_pending_ms": min(self.worker._pending.values(), default=None),
            "pending_reason": "capacity" if self.worker._pending else None,
            "ports": {"timer_backend": type(self.timer_backend).__name__ if self.timer_backend else None,
                      "coordination": self.coordinator.scope, "transport": self.transport.capabilities.scope}}

    async def open_session(self, descriptor, *, actor):
        self.client._require_open()
        if descriptor.kind != "agent":
            raise RuntimeRequestError("capability_unavailable", f"unsupported root session kind: {descriptor.kind}")
        if actor.session_id is not None:
            raise RuntimeRequestError("forbidden", "host identity required to open a root session")
        return await self.client.create_session(descriptor, actor=actor)

    async def aclose(self, *, timeout_s=30.0, drain_timeout=None, cancel_running=False):
        if self._closed:
            return self.worker.shutdown_result
        effective_timeout = timeout_s if drain_timeout is None else drain_timeout
        result = await self.worker.shutdown(timeout_s=effective_timeout, cancel_running=cancel_running)
        await self.client.aclose()
        await self.transport.aclose()
        if self.wake_transport is not None:
            await self.wake_transport.aclose()
        await self.store.close()
        self._closed = True
        return result
