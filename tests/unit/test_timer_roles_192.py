"""Timer authority under Design 265: open non-workflow_node agent sessions (any depth) may
schedule their own timers; workflow_node, workflow_driver, background, and cross-session
child->parent timer attempts remain forbidden."""

from dataclasses import replace

import pytest

from power_loop import RuntimeRequestError, StoreTimerBackend, TimerContext, TrustedActor

from .session_native_fixture import DESCRIPTOR, fixture


@pytest.mark.parametrize('orphan', [False, True])
async def test_child_agent_timer_is_allowed_and_marks_route(registry_store, orphan):
    store, _ = registry_store
    _, parent, actor = await fixture(store)
    child = await store.create_session(
        DESCRIPTOR,
        actor=actor,
        parent_session_id=None if orphan else parent.session_id,
        created_by_session_id=parent.session_id,
    )
    backend = StoreTimerBackend(store)
    source = TimerContext(store.store_id, child, actor)
    created = await backend.create(source, delay_s=10, note='child', interval_s=60)
    assert created.session_id == child
    assert len(await store.list_timers(child)) == 1
    assert await store.list_timers(parent.session_id) == []


@pytest.mark.parametrize('role', ['workflow_driver', 'background'])
@pytest.mark.parametrize('orphan', [False, True])
async def test_non_agent_child_timer_cannot_be_created(registry_store, role, orphan):
    store, _ = registry_store
    _, parent, actor = await fixture(store)
    child = await store.create_session(
        replace(DESCRIPTOR, kind=role),
        actor=actor,
        parent_session_id=None if orphan else parent.session_id,
        created_by_session_id=parent.session_id,
    )
    backend = StoreTimerBackend(store)
    source = TimerContext(store.store_id, child, actor)
    with pytest.raises(RuntimeRequestError, match='only non-workflow agent'):
        await backend.create(source, delay_s=10, note='child', interval_s=60)
    assert await store.list_timers(child) == []
    assert await store.list_timers(parent.session_id) == []


async def test_workflow_node_timer_cannot_be_created(registry_store):
    store, _ = registry_store
    _, parent, actor = await fixture(store)
    wf_leaf_desc = replace(DESCRIPTOR, config={**dict(DESCRIPTOR.config), 'workflow_node': {'id': 'n1'}})
    child = await store.create_session(
        wf_leaf_desc,
        actor=actor,
        parent_session_id=parent.session_id,
        created_by_session_id=parent.session_id,
    )
    backend = StoreTimerBackend(store)
    source = TimerContext(store.store_id, child, actor)
    with pytest.raises(RuntimeRequestError, match='only non-workflow agent'):
        await backend.create(source, delay_s=10, note='leaf timer')
    assert await store.list_timers(child) == []


async def test_child_actor_cannot_schedule_for_parent(registry_store):
    store, _ = registry_store
    _, parent, actor = await fixture(store)
    child = await store.create_session(DESCRIPTOR, actor=actor,
        parent_session_id=parent.session_id, created_by_session_id=parent.session_id)
    source = TimerContext(store.store_id, parent.session_id, TrustedActor(actor.tenant_id, actor.principal_id, child))
    with pytest.raises(RuntimeRequestError, match='forbidden'):
        await StoreTimerBackend(store).create(source, delay_s=10, note='not your parent')
    assert await store.list_timers(parent.session_id) == []


async def test_session_actor_cannot_schedule_timer_for_descendant(registry_store):
    """B-M1-4: A session actor (L1) may only schedule timers for itself, never for L2."""
    store, _ = registry_store
    _, parent, actor = await fixture(store)
    l1 = await store.create_session(
        DESCRIPTOR, actor=actor, parent_session_id=parent.session_id, created_by_session_id=parent.session_id,
    )
    l2 = await store.create_session(
        DESCRIPTOR, actor=actor, parent_session_id=l1, created_by_session_id=l1,
    )
    l1_actor = TrustedActor(actor.tenant_id, actor.principal_id, l1)
    source = TimerContext(store.store_id, l2, l1_actor)
    with pytest.raises(RuntimeRequestError, match='forbidden'):
        await StoreTimerBackend(store).create(source, delay_s=10, note='not your child')
    assert await store.list_timers(l2) == []
