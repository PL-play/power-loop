"""Session closure and bounded deletion, serialized with admission on sessions."""
from __future__ import annotations

import json
import time
from typing import Any

from power_loop.contracts.errors import SessionBusy

from .retention import batch_limit, delete_batch


async def busy(store, tx, session_id, state=None):
    """Check whether a session has active/queued work based on ``sessions`` state.

    Readiness for closing depends on ``sessions`` state (``execution_state='idle' AND
    wake_pending_count=0``, no unresolved ``pending_tool_seq`` or active lease) and active
    ``waiting_continuation`` rows.
    """
    if state is None:
        state = await tx.fetchone(
            f'SELECT * FROM {store.t.sessions} WHERE session_id=?', (session_id,))
    if state is not None and (
        state['execution_state'] != 'idle'
        or state['pending_tool_seq'] is not None
        or int(state['wake_pending_count']) > 0
        or (state['owner_node_id'] is not None
            and state['owner_lease_until_ms'] is not None
            and state['owner_lease_until_ms'] > time.time_ns() // 1_000_000)
    ):
        return True
    return bool(await tx.fetchone(
        f'SELECT id FROM {store.t.follow_up_queue} WHERE session_id=? '
        "AND status='waiting_continuation' LIMIT 1",
        (session_id,),
    ))


class _CloseTreeChanged(Exception):
    """Internal retry signal when linked descendants mutate before deep-first lock completes."""


async def _discover_linked_tree(store, tx, seed_ids, cascade):
    """Unlocked BFS discovery of target session(s) and their linked descendants."""
    discovered: dict[str, dict] = {}
    pending = list(sorted(set(seed_ids)))
    while pending:
        sid = pending.pop()
        if sid in discovered:
            continue
        state = await tx.fetchone(f'SELECT * FROM {store.t.sessions} WHERE session_id=?', (sid,))
        if state is None:
            continue
        discovered[sid] = dict(state)
        if cascade:
            children = await tx.fetchall(
                f'SELECT session_id FROM {store.t.sessions} WHERE parent_session_id=? '
                "AND cancel_propagation='linked' ORDER BY session_id",
                (sid,),
            )
            pending.extend(r['session_id'] for r in reversed(children))
    return discovered


async def lock_sessions(
    store, tx, session_id, cascade, *, stop_on_busy=False, lock_unbound_children=True,
):
    """Lock linked tree (and direct children to be unbound) strictly deep-first (depth DESC, session_id ASC).

    Matches Final/cancel/set_lifecycle/rebind lock order so unbinding ``independent`` children
    or direct children under ``cascade=False`` never deadlocks against child ``final``/``cancel``.
    When ``stop_on_busy=True``, returns ``None`` immediately if any unlocked target/linked row is
    already busy (preventing unnecessary lock waits when closing an in-flight Driver or leaf).
    """
    seed_ids = [session_id] if isinstance(session_id, str) else list(session_id)
    discovered = await _discover_linked_tree(store, tx, seed_ids, cascade)
    if not discovered:
        return []
    if stop_on_busy:
        for sid, row in discovered.items():
            if await busy(store, tx, sid, row):
                return None

    unbound_children: dict[str, dict] = {}
    if lock_unbound_children:
        d_ids = sorted(discovered.keys())
        ph = ','.join('?' for _ in d_ids)
        direct_children = await tx.fetchall(
            f'SELECT * FROM {store.t.sessions} WHERE parent_session_id IN ({ph}) ORDER BY session_id ASC',
            tuple(d_ids),
        )
        frontier: list[str] = []
        for ch in direct_children:
            ch_sid = str(ch['session_id'])
            if ch_sid not in discovered:
                if cascade and ch.get('cancel_propagation') == 'linked':
                    # A linked child was attached after _discover_linked_tree; retry so it enters
                    # discovered (and its own linked subtree is discovered & checked for busy).
                    raise _CloseTreeChanged()
                unbound_children[ch_sid] = dict(ch)
                frontier.append(ch_sid)
        # Also lock all surviving descendants under unbound children in the same deep-first pass so
        # re-rooting grandchildren in delete_sessions never acquires out-of-order locks (AB-BA deadlock).
        while frontier:
            f_ids = sorted(frontier)
            f_ph = ','.join('?' for _ in f_ids)
            sub_rows = await tx.fetchall(
                f'SELECT * FROM {store.t.sessions} WHERE parent_session_id IN ({f_ph}) '
                'ORDER BY session_id ASC',
                tuple(f_ids),
            )
            frontier = []
            for sr in sub_rows:
                s_sid = str(sr['session_id'])
                if s_sid not in discovered and s_sid not in unbound_children:
                    unbound_children[s_sid] = dict(sr)
                    frontier.append(s_sid)

    all_to_lock = {**discovered, **unbound_children}
    by_depth: dict[int, list[str]] = {}
    for sid, row in all_to_lock.items():
        by_depth.setdefault(int(row.get('depth') or 0), []).append(sid)

    suffix = '' if store._db.dialect.name == 'sqlite' else ' FOR UPDATE'
    locked: dict[str, dict] = {}
    for d_val in sorted(by_depth, reverse=True):
        lvl_ids = sorted(by_depth[d_val])
        ph = ','.join('?' for _ in lvl_ids)
        lvl_rows = await tx.fetchall(
            f'SELECT * FROM {store.t.sessions} WHERE session_id IN ({ph}) '
            f'ORDER BY session_id ASC{suffix}',
            tuple(lvl_ids),
        )
        for st in lvl_rows:
            locked[str(st['session_id'])] = {**dict(st), 'state': st}

    if set(locked.keys()) != set(all_to_lock.keys()):
        raise _CloseTreeChanged()
    if (cascade or lock_unbound_children) and locked:
        # Verify under locks that no concurrent create_many/rebind added, moved, unlinked,
        # or reparented any discovered target/linked session or direct child to be unbound.
        for sid, row in locked.items():
            orig = all_to_lock[sid]
            if (
                int(row.get('depth') or 0) != int(orig.get('depth') or 0)
                or row.get('parent_session_id') != orig.get('parent_session_id')
                or row.get('cancel_propagation') != orig.get('cancel_propagation')
            ):
                raise _CloseTreeChanged()
        if cascade:
            reachable = {sid for sid in seed_ids if sid in discovered}
            grew = True
            while grew:
                grew = False
                for sid in discovered:
                    row = locked[sid]
                    if (
                        sid not in reachable
                        and row.get('parent_session_id') in reachable
                        and row.get('cancel_propagation') == 'linked'
                    ):
                        reachable.add(sid)
                        grew = True
            if reachable != set(discovered.keys()):
                raise _CloseTreeChanged()
        check_ids = sorted(all_to_lock.keys()) if lock_unbound_children else sorted(discovered.keys())
        ph = ','.join('?' for _ in check_ids)
        if lock_unbound_children:
            recheck = await tx.fetchall(
                f'SELECT session_id,parent_session_id,cancel_propagation FROM {store.t.sessions} '
                f'WHERE parent_session_id IN ({ph})',
                tuple(check_ids),
            )
        else:
            recheck = await tx.fetchall(
                f'SELECT session_id,parent_session_id,cancel_propagation FROM {store.t.sessions} '
                f"WHERE parent_session_id IN ({ph}) AND cancel_propagation='linked'",
                tuple(check_ids),
            )
        for r in recheck:
            r_sid = str(r['session_id'])
            if r_sid not in locked:
                raise _CloseTreeChanged()
            if (
                cascade
                and r.get('parent_session_id') in discovered
                and r.get('cancel_propagation') == 'linked'
                and r_sid not in discovered
            ):
                raise _CloseTreeChanged()

    # Return only target/linked sessions parent-first (depth ASC, session_id ASC) so delete_sessions'
    # reversed(rows) deletes children first while unbound direct children remain locked in tx.
    return sorted(
        (locked[sid] for sid in discovered),
        key=lambda r: (int(r.get('depth') or 0), str(r['session_id'])),
    )


def _strip_rewake_from_route_json(raw_route: Any) -> tuple[str | None, bool]:
    if not raw_route:
        return None, False
    try:
        obj = json.loads(raw_route) if isinstance(raw_route, str) else dict(raw_route)
    except Exception:
        return None, False
    if not isinstance(obj, dict):
        return None, False
    changed = False
    for key in (
        "rewake_quota",
        "last_outbound_msg_seq",
        "last_outbound_msg_id",
        "last_inbound_parent_msg_seq",
    ):
        if key in obj:
            obj.pop(key, None)
            changed = True
    if not changed:
        return None, False
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")), True


async def mark_closing(store, tx, row):
    now = time.time_ns() // 1_000_000
    next_route, route_changed = _strip_rewake_from_route_json(row.get('result_route_json'))
    route_sql = ",result_route_json=?" if route_changed else ""
    route_params = (next_route,) if route_changed else ()
    changed = await tx.execute(
        f"UPDATE {store.t.sessions} SET lifecycle='closing',"
        f"pending_count=0,pending_bytes=0{route_sql},updated_at=? "
        "WHERE session_id=? AND lifecycle IN ('open','suspended')",
        (*route_params, now, row['session_id']),
    )
    if changed:
        if int(row.get('pending_count') or 0) > 0:
            # Void any residual wake=0 pending notices so retention can purge the closed session.
            await tx.execute(
                f"UPDATE {store.t.follow_up_queue} SET status='void',terminal_status='cancelled',"
                "cancel_by='removed',error_code='session_closed',completed_at=? "
                "WHERE session_id=? AND status='pending'",
                (now, row['session_id']),
            )
        await store.cancel_session_timers_tx(tx, [row['session_id']], keep_after_delivery=False)
    return changed


async def close_if_idle(store, session_ids, *, cascade=True, limit=1000, resource_guard=None):
    remaining = batch_limit(limit)
    seeds = sorted(set(session_ids))
    for _attempt in range(8):
        try:
            async with store._db.transaction() as tx:
                rows = await lock_sessions(
                    store, tx, seeds, cascade, stop_on_busy=True, lock_unbound_children=False,
                )
                if rows is None:
                    return 'busy'
                for row in rows:
                    if await busy(store, tx, row['session_id'], row['state']):
                        return 'busy'
                if resource_guard is not None and not resource_guard([row['session_id'] for row in rows]):
                    return 'busy'
                now = time.time_ns() // 1_000_000
                for row in rows:
                    if row['lifecycle'] == 'closed':
                        next_route, route_changed = _strip_rewake_from_route_json(row.get('result_route_json'))
                        if route_changed:
                            await tx.execute(
                                f"UPDATE {store.t.sessions} SET result_route_json=?,updated_at=? "
                                "WHERE session_id=? AND lifecycle='closed'",
                                (next_route, now, row['session_id']),
                            )
                        continue
                    if row['lifecycle'] not in ('open', 'suspended'):
                        continue
                    if not remaining:
                        return 'cleanup_pending'
                    remaining -= await mark_closing(store, tx, row)
            return 'closed'
        except _CloseTreeChanged:
            continue
    return 'busy'


SESSION_TABLE_KEYS = (
    ('follow_up_queue', ('id',)), ('project_messages', ('id',)),
    ('session_runtime_state', ('state_key',)), ('messages', ('id',)),
)


async def delete_sessions(store, session_id, *, cascade=True, limit=1000, resource_guard=None):
    """One row allowance includes closure, dependents, reparenting and session rows."""
    remaining, deleted = batch_limit(limit), []
    if remaining < 1:
        raise ValueError('session deletion requires a limit of at least 1')
    for _attempt in range(8):
        try:
            async with store._db.transaction() as tx:
                rows = await lock_sessions(store, tx, session_id, cascade, stop_on_busy=True)
                if rows is None:
                    raise SessionBusy('session or descendant has unfinished work')
                for row in rows:
                    if await busy(store, tx, row['session_id'], row['state']):
                        raise SessionBusy('session or descendant has unfinished work')
                if resource_guard is not None and not resource_guard([row['session_id'] for row in rows]):
                    raise SessionBusy('session resources still in use')
                for row in rows:
                    if row['lifecycle'] in ('open', 'suspended'):
                        if not remaining:
                            return deleted
                        remaining -= await mark_closing(store, tx, row)
                for row in reversed(rows):
                    sid = row['session_id']
                    if not remaining:
                        break
                    if cascade and await tx.fetchone(
                        f'SELECT session_id FROM {store.t.sessions} WHERE parent_session_id=? '
                        "AND cancel_propagation='linked' LIMIT 1", (sid,),
                    ):
                        continue
                    for name, keys in SESSION_TABLE_KEYS:
                        remaining -= await delete_batch(
                            tx, store.table_prefix + name, keys, 'session_id=?', (sid,), remaining)
                        if not remaining:
                            return deleted
                    children = await tx.fetchall(
                        f'SELECT session_id,depth,descriptor_json,descriptor_hash,'
                        f'next_descriptor_json,next_descriptor_hash,result_route_json '
                        f'FROM {store.t.sessions} WHERE parent_session_id=? '
                        'ORDER BY session_id ASC LIMIT ?',
                        (sid, remaining),
                    )
                    if children:
                        import json

                        from power_loop.agent.runtime_types import (
                            RuntimeDescriptor,
                            canonical,
                            sha256_canonical,
                        )
                        removing_ids = {r['session_id'] for r in rows}

                        from power_loop.runtime.event_subscriptions import (
                            shift_subscriptions_for_depth_change,
                        )

                        def _clean_desc_for_reroot(
                            raw_json: str | None,
                            depth_shift: int,
                            allowed_subscribers: set[str],
                            new_node_depth: int,
                            new_root_sid: str,
                        ) -> tuple[str | None, str | None, bool]:
                            if not raw_json:
                                return None, None, False
                            try:
                                obj = json.loads(raw_json)
                            except Exception:
                                return None, None, False
                            if not isinstance(obj, dict):
                                return None, None, False
                            cfg = dict(obj.get('config') or {})
                            changed_d = False
                            subs = cfg.get('event_subscriptions')
                            if isinstance(subs, list):
                                next_subs, sub_chg = shift_subscriptions_for_depth_change(
                                    subs,
                                    allowed_subscribers=allowed_subscribers,
                                    moved_subscribers=allowed_subscribers,
                                    depth_delta=-depth_shift,
                                    new_node_depth=new_node_depth,
                                    new_root_sid=new_root_sid,
                                )
                                if sub_chg:
                                    if next_subs:
                                        cfg['event_subscriptions'] = next_subs
                                    else:
                                        cfg.pop('event_subscriptions', None)
                                    changed_d = True
                            if depth_shift > 0 and isinstance(cfg.get('agent_depth'), int) and not isinstance(cfg.get('agent_depth'), bool):
                                shifted = max(0, int(cfg['agent_depth']) - depth_shift)
                                if shifted != int(cfg['agent_depth']):
                                    cfg['agent_depth'] = shifted
                                    changed_d = True
                            if not changed_d:
                                return None, None, False
                            updated_obj = {**obj, 'config': cfg}
                            if 'schema_version' in obj and 'definition_ref' in obj:
                                desc_obj = RuntimeDescriptor(**updated_obj)
                                return canonical(desc_obj), sha256_canonical(desc_obj), True
                            return canonical(updated_obj), sha256_canonical(updated_obj), True

                        def _clean_route_for_reroot(
                            raw_route: str | None,
                            allowed_targets: set[str],
                            _removing: set[str] = removing_ids,
                        ) -> tuple[str | None, bool]:
                            if not raw_route:
                                return raw_route, False
                            try:
                                robj = json.loads(raw_route)
                            except Exception:
                                return raw_route, False
                            if isinstance(robj, dict):
                                t = robj.get('target')
                                target_sid = (
                                    t.get('session_id') if isinstance(t, dict)
                                    else robj.get('target_session_id')
                                )
                                if target_sid is not None and (
                                    target_sid in _removing or target_sid not in allowed_targets
                                ):
                                    return None, True
                            return raw_route, False

                        for child in children:
                            child_sid = child['session_id']
                            old_depth = int(child['depth'] or 0)
                            # Detached child becomes a root (depth=0): preserve its own seed rules & shift depths.
                            root_self_subs = {child_sid}
                            c_desc, c_hash, c_d_chg = _clean_desc_for_reroot(
                                child['descriptor_json'], old_depth, root_self_subs, 0, child_sid,
                            )
                            c_ndesc, c_nhash, c_nd_chg = _clean_desc_for_reroot(
                                child['next_descriptor_json'], old_depth, root_self_subs, 0, child_sid,
                            )
                            remaining -= await tx.execute(
                                f'UPDATE {store.t.sessions} SET parent_session_id=NULL,'
                                'root_session_id=?,depth=0,result_route_json=NULL,'
                                'descriptor_json=?,descriptor_hash=?,'
                                'next_descriptor_json=?,next_descriptor_hash=? '
                                'WHERE session_id=?',
                                (
                                    child_sid,
                                    c_desc if c_d_chg else child['descriptor_json'],
                                    c_hash if c_d_chg else child['descriptor_hash'],
                                    c_ndesc if c_nd_chg else child['next_descriptor_json'],
                                    c_nhash if c_nd_chg else child['next_descriptor_hash'],
                                    child_sid,
                                ),
                            )
                            # Re-root all surviving descendants (already locked deep-first above).
                            desc_nodes: list[tuple[dict, int, set[str]]] = []
                            subtree_sids: set[str] = {child_sid}
                            bfs: list[tuple[str, int, set[str]]] = [(child_sid, 0, set())]
                            while bfs:
                                cur_sid, cur_depth, cur_anc = bfs.pop(0)
                                d_rows = await tx.fetchall(
                                    f'SELECT session_id,depth,descriptor_json,descriptor_hash,'
                                    f'next_descriptor_json,next_descriptor_hash,result_route_json '
                                    f'FROM {store.t.sessions} WHERE parent_session_id=? '
                                    'ORDER BY session_id ASC',
                                    (cur_sid,),
                                )
                                for dr in d_rows:
                                    dsid = dr['session_id']
                                    if dsid in subtree_sids or dsid in removing_ids:
                                        continue
                                    subtree_sids.add(dsid)
                                    d_anc = set(cur_anc)
                                    d_anc.add(cur_sid)
                                    new_d = cur_depth + 1
                                    desc_nodes.append((dr, new_d, d_anc))
                                    bfs.append((dsid, new_d, d_anc))
                            for dr, new_d, d_anc in desc_nodes:
                                dsid = dr['session_id']
                                allowed_for_d = d_anc | {dsid}
                                d_desc, d_hash, d_chg = _clean_desc_for_reroot(
                                    dr['descriptor_json'], old_depth, allowed_for_d, new_d, child_sid,
                                )
                                d_ndesc, d_nhash, d_nchg = _clean_desc_for_reroot(
                                    dr['next_descriptor_json'], old_depth, allowed_for_d, new_d, child_sid,
                                )
                                d_route, _ = _clean_route_for_reroot(
                                    dr['result_route_json'], subtree_sids,
                                )
                                await tx.execute(
                                    f'UPDATE {store.t.sessions} SET root_session_id=?,depth=?,'
                                    'result_route_json=?,descriptor_json=?,descriptor_hash=?,'
                                    'next_descriptor_json=?,next_descriptor_hash=? '
                                    'WHERE session_id=?',
                                    (
                                        child_sid,
                                        new_d,
                                        d_route,
                                        d_desc if d_chg else dr['descriptor_json'],
                                        d_hash if d_chg else dr['descriptor_hash'],
                                        d_ndesc if d_nchg else dr['next_descriptor_json'],
                                        d_nhash if d_nchg else dr['next_descriptor_hash'],
                                        dsid,
                                    ),
                                )
                    if remaining < 1:
                        return deleted
                    count = await tx.execute(f'DELETE FROM {store.t.sessions} WHERE session_id=?', (sid,))
                    remaining -= count
                    if count:
                        deleted.append(sid)
                        store._forget_appended(sid)
            return deleted
        except _CloseTreeChanged:
            continue
    raise SessionBusy('session tree changed concurrently')
