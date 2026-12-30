"""SQLite backend (default, zero-dependency).

Wraps a single stdlib ``sqlite3`` connection (``check_same_thread=False``, autocommit
so transaction boundaries are explicit) and runs every statement in a worker thread via
the event loop executor so the async store never blocks the event loop. An ``asyncio.Lock``
serializes writers IN-PROCESS — preserving SQLite's one-writer model — so a transaction's
``SELECT next_seq → … → UPDATE`` is atomic without DB row locks. ACROSS processes (two
handles to one file) ``transaction()`` uses ``BEGIN IMMEDIATE`` so the RESERVED write lock
is taken up front and ``busy_timeout`` serializes contenders instead of deadlocking on a
lock upgrade. WAL keeps readers non-blocking. (A dedicated read pool can be layered later;
for now reads share the write connection under the lock.)
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from power_loop.runtime.store.db import Params, ReadSnapshot, Row
from power_loop.runtime.store.dialect import Dialect, SqliteDialect

logger = logging.getLogger(__name__)


async def _finish_worker(task):
    """Cancellation cannot abandon a thread still using the shared connection.

    Keep the caller's lock until the actual worker finishes, including repeated
    cancellation. Observe its error before propagating the caller's cancellation.
    This does not turn a cancelled COMMIT into a proven rollback.
    """
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except BaseException:
            break
    try:
        result = task.result()
    except BaseException:
        if cancelled is not None:
            raise cancelled from None
        raise
    if cancelled is not None:
        raise cancelled
    return result


def _worker(function, *args):
    # Keep the actual executor future, rather than a cancellable wrapper Task:
    # a host cancelling all asyncio Tasks must still let the worker drain.
    return asyncio.get_running_loop().run_in_executor(None, contextvars.copy_context().run, function, *args)


async def _offload(function, *args):
    return await _finish_worker(_worker(function, *args))


class _SqliteTransaction:
    """Lock-free statement runner; the owning Database holds its write lock for the
    whole ``transaction()`` block, so these never interleave with another transaction."""

    def __init__(self, db: SqliteDatabase) -> None:
        self._db = db

    async def execute(self, sql: str, params: Params = ()) -> int:
        return await self._db._exec(self._db.dialect.translate(sql), params)

    async def fetchone(self, sql: str, params: Params = ()) -> Row | None:
        return await self._db._fetchone(self._db.dialect.translate(sql), params)

    async def fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        return await self._db._fetchall(self._db.dialect.translate(sql), params)

    async def execute_packed(self, sql: str, params: Params = ()) -> tuple[int, int]:
        rc = await self.execute(sql, params)
        return rc, 0


class SqliteDatabase:
    def __init__(self, conn: sqlite3.Connection, *, path: str, read_only: bool = False) -> None:
        self._conn = conn
        self.path = path
        self._read_only = read_only
        self.dialect: Dialect = SqliteDialect()
        self._lock = asyncio.Lock()
        self._closed = False
        self._unusable = False

    @classmethod
    def open(cls, path: str | object = ":memory:", *, read_only: bool = False) -> SqliteDatabase:
        import os

        path_str = os.fspath(path) if isinstance(path, os.PathLike) else str(path)
        use_uri = False
        connect_target = path_str
        if path_str != ":memory:":
            from pathlib import Path

            if read_only:
                use_uri = True
                if path_str.startswith("file:"):
                    from urllib.parse import parse_qsl, urlencode

                    base_uri, _, raw_query = path_str.partition("?")
                    params = parse_qsl(raw_query, keep_blank_values=True)
                    has_memory_mode = any(k.lower() == "mode" and v.lower() == "memory" for k, v in params)
                    if not has_memory_mode:
                        params = [(k, v) for k, v in params if k.lower() != "mode"]
                        params.append(("mode", "ro"))
                    connect_target = f"{base_uri}?{urlencode(params)}" if params else base_uri
                else:
                    p = Path(path_str).expanduser().resolve()
                    path_str = str(p)
                    encoded = path_str.replace("%", "%25").replace("?", "%3F").replace("#", "%23")
                    connect_target = f"file:{encoded}?mode=ro"
            else:
                if path_str.startswith("file:"):
                    use_uri = True
                    connect_target = path_str
                else:
                    p = Path(path_str).expanduser()
                    p.parent.mkdir(parents=True, exist_ok=True)
                    path_str = str(p)
                    connect_target = path_str
        # isolation_level=None → autocommit; we issue explicit BEGIN/COMMIT/ROLLBACK so
        # the transaction boundary is uniform with the server backends.
        conn = sqlite3.connect(
            connect_target,
            uri=use_uri,
            check_same_thread=False,
            isolation_level=None,
        )
        try:
            conn.row_factory = sqlite3.Row
            if read_only:
                conn.execute("PRAGMA query_only=ON")
            elif path_str != ":memory:":
                # auto_vacuum MUST be chosen before the db header is initialized — i.e. before
                # WAL touches it / before the first table is created — otherwise the PRAGMA is a
                # silent no-op (mode stays NONE) and incremental_vacuum reclaims nothing. So it
                # has to run BEFORE journal_mode=WAL. (DBs created by an older build where the
                # order was reversed need a one-time full VACUUM to switch the mode.)
                if conn.execute("PRAGMA auto_vacuum").fetchone()[0] != 2:
                    conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            return cls(conn, path=path_str, read_only=read_only)
        except BaseException:
            with suppress(Exception):
                conn.close()
            raise

    @classmethod
    async def connect(cls, path: str = ":memory:", *, read_only: bool = False) -> SqliteDatabase:
        """Async construction; an interrupted open closes its late connection."""
        task = _worker(lambda: cls.open(path, read_only=read_only))
        try:
            return await _finish_worker(task)
        except BaseException:
            if task.done() and not task.cancelled() and task.exception() is None:
                with suppress(Exception, asyncio.CancelledError):
                    await task.result().close()
            raise

    # ── blocking primitives (run in a worker thread) ───────────────────────────
    def _b_exec(self, sql: str, params: Params) -> int:
        return self._conn.execute(sql, tuple(params)).rowcount

    def _b_fetchone(self, sql: str, params: Params) -> Row | None:
        r = self._conn.execute(sql, tuple(params)).fetchone()
        return dict(r) if r is not None else None

    def _b_fetchall(self, sql: str, params: Params) -> list[Row]:
        return [dict(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    async def _exec(self, sql: str, params: Params = ()) -> int:
        return await _offload(self._b_exec, sql, params)

    async def _fetchone(self, sql: str, params: Params = ()) -> Row | None:
        return await _offload(self._b_fetchone, sql, params)

    async def _fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        return await _offload(self._b_fetchall, sql, params)

    # ── transaction ────────────────────────────────────────────────────────────
    async def _safe_rollback(self) -> None:
        """Return the shared connection to a no-open-transaction state without letting a
        failing ROLLBACK mask the original error. Leaving an open transaction here would
        wedge the one shared writer permanently ('cannot start a transaction within a
        transaction') for the rest of the process."""
        if not self._conn.in_transaction:
            return
        try:
            await self._exec("ROLLBACK")
        except (Exception, asyncio.CancelledError):
            # A repeated cancellation may arrive after the real rollback already
            # finished. Only a still-open transaction quarantines the connection.
            if self._conn.in_transaction:
                self._unusable = True
                logger.warning("sqlite: ROLLBACK failed; closing unusable connection", exc_info=True)
                with suppress(Exception, asyncio.CancelledError):
                    await _offload(self._close_connection)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[_SqliteTransaction]:
        async with self._lock:
            self._check_open()
            try:
                # Include BEGIN in cleanup: its worker can finish acquiring the
                # write transaction after the awaiting coroutine is cancelled.
                await self._exec("BEGIN" if self._read_only else "BEGIN IMMEDIATE")
                yield _SqliteTransaction(self)
                await self._exec("COMMIT")
            except BaseException:
                await self._safe_rollback()
                raise

    @asynccontextmanager
    async def read_snapshot(self) -> AsyncIterator[ReadSnapshot]:
        async with self._lock:
            self._check_open()
            try:
                # Deferred BEGIN takes no RESERVED writer lock. File-backed
                # stores use WAL, so another connection can commit meanwhile.
                await self._exec("BEGIN")
                yield ReadSnapshot(_SqliteTransaction(self))
            finally:
                await self._safe_rollback()

    # ── autocommit reads / single writes (lock-guarded) ────────────────────────
    async def fetchone(self, sql: str, params: Params = ()) -> Row | None:
        async with self._lock:
            self._check_open()
            return await self._fetchone(self.dialect.translate(sql), params)

    async def fetchall(self, sql: str, params: Params = ()) -> list[Row]:
        async with self._lock:
            self._check_open()
            return await self._fetchall(self.dialect.translate(sql), params)

    async def execute(self, sql: str, params: Params = ()) -> int:
        async with self._lock:
            self._check_open()
            return await self._exec(self.dialect.translate(sql), params)

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            await _offload(self._close_connection)

    def _close_connection(self) -> None:
        self._conn.close()
        self._closed = True

    def _check_open(self) -> None:
        # Guard maintenance ops the way close()/the read path are guarded: a statement on a
        # closed sqlite3 connection raises an opaque ProgrammingError; surface a clear one.
        if self._unusable:
            raise RuntimeError("operation on an unusable SQLite store")
        if self._closed:
            raise RuntimeError("operation on a closed SQLite store")

    # ── Maintenance capability (SQLite-only; see store/capabilities.py) ─────────
    async def checkpoint(self, *, mode: str = "TRUNCATE") -> None:
        if mode not in ("PASSIVE", "FULL", "RESTART", "TRUNCATE"):
            raise ValueError(f"invalid checkpoint mode: {mode!r}")
        async with self._lock:
            self._check_open()
            await _offload(self._conn.execute, f"PRAGMA wal_checkpoint({mode})")

    async def vacuum(self, *, incremental: bool = True) -> None:
        async with self._lock:
            self._check_open()
            # VACUUM cannot run inside a transaction; this conn is in autocommit mode.
            sql = "PRAGMA incremental_vacuum" if incremental else "VACUUM"
            await _offload(self._conn.execute, sql)

    async def backup(self, dest_path: str) -> None:
        def _backup() -> None:
            dest = sqlite3.connect(dest_path)
            try:
                self._conn.backup(dest)
            finally:
                dest.close()

        async with self._lock:
            self._check_open()
            await _offload(_backup)


__all__ = ["SqliteDatabase"]
