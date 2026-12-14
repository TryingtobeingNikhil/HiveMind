"""
Event stores.

SQLiteStore is the durable one. Each append is its own committed transaction
in WAL mode with synchronous=FULL, so once ``append`` returns, the event
survives a SIGKILL or power loss. That's the whole durability contract the
runtime relies on, and the chaos suite tests it by actually SIGKILLing
processes.

MemoryStore is for unit tests. ``CrashingStore`` wraps either and raises
``SimulatedCrash`` after N appends, so tests can "kill the process" at an exact
point without spawning one.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from hivemind.state.events import Event

Listener = Callable[[Event], None]


class SimulatedCrash(BaseException):
    """BaseException so no ``except Exception`` in the runtime can swallow it,
    the same way nothing can catch a SIGKILL."""


class EventStore(Protocol):
    def append(self, event: Event) -> Event: ...
    def events(self, run_id: str) -> list[Event]: ...
    def runs(self, limit: int = 50) -> list[dict[str, Any]]: ...
    def exists(self, run_id: str) -> bool: ...
    def subscribe(self, fn: Listener) -> Callable[[], None]: ...


class _ListenerMixin:
    def __init__(self) -> None:
        self._listeners: list[Listener] = []

    def subscribe(self, fn: Listener) -> Callable[[], None]:
        self._listeners.append(fn)
        return lambda: self._listeners.remove(fn) if fn in self._listeners else None

    def _emit(self, e: Event) -> None:
        for fn in list(self._listeners):
            try:
                fn(e)
            except Exception:  # a broken listener must never break a run
                pass


class MemoryStore(_ListenerMixin):
    def __init__(self) -> None:
        super().__init__()
        self._events: dict[str, list[Event]] = defaultdict(list)
        self._lock = threading.Lock()

    def append(self, event: Event) -> Event:
        with self._lock:
            log = self._events[event.run_id]
            event = event.model_copy(update={"seq": len(log) + 1})
            log.append(event)
        self._emit(event)
        return event

    def events(self, run_id: str) -> list[Event]:
        return list(self._events.get(run_id, []))

    def exists(self, run_id: str) -> bool:
        return run_id in self._events

    def runs(self, limit: int = 50) -> list[dict[str, Any]]:
        out = []
        for rid, evs in self._events.items():
            out.append(_summarise(rid, evs))
        return sorted(out, key=lambda r: r["created_at"], reverse=True)[:limit]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    seq    INTEGER NOT NULL,
    ts     REAL NOT NULL,
    type   TEXT NOT NULL,
    data   TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    parent_run_id TEXT,
    agent         TEXT,
    task          TEXT,
    status        TEXT,
    created_at    REAL,
    updated_at    REAL
);
CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at DESC);
"""


class SQLiteStore(_ListenerMixin):
    def __init__(self, path: str | Path = "hivemind.db") -> None:
        super().__init__()
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.executescript(_SCHEMA)

    def append(self, event: Event) -> Event:
        with self._lock:
            # BEGIN IMMEDIATE takes the write lock up front, so two processes
            # appending to the same run can't both read the same max(seq).
            self._db.execute("BEGIN IMMEDIATE")
            try:
                (seq,) = self._db.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE run_id = ?",
                    (event.run_id,),
                ).fetchone()
                event = event.model_copy(update={"seq": seq})
                self._db.execute(
                    "INSERT INTO events (run_id, seq, ts, type, data) VALUES (?, ?, ?, ?, ?)",
                    (event.run_id, seq, event.ts, event.type, json.dumps(event.data, default=str)),
                )
                self._index(event)
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
        self._emit(event)
        return event

    def _index(self, e: Event) -> None:
        if e.type == "run_started":
            self._db.execute(
                "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, 'running', ?, ?)",
                (e.run_id, e.data.get("parent_run_id"), e.data.get("agent"), e.data.get("task"), e.ts, e.ts),
            )
        elif e.type in ("run_finished", "approval_requested", "run_resumed"):
            status = {
                "run_finished": e.data.get("status"),
                "approval_requested": "awaiting_approval",
                "run_resumed": "running",
            }[e.type]
            self._db.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?", (status, e.ts, e.run_id)
            )

    def events(self, run_id: str) -> list[Event]:
        with self._lock:
            rows = self._db.execute(
                "SELECT run_id, seq, ts, type, data FROM events WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
        return [Event(run_id=r[0], seq=r[1], ts=r[2], type=r[3], data=json.loads(r[4])) for r in rows]

    def exists(self, run_id: str) -> bool:
        with self._lock:
            return (
                self._db.execute("SELECT 1 FROM events WHERE run_id = ? LIMIT 1", (run_id,)).fetchone()
                is not None
            )

    def runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT run_id, parent_run_id, agent, task, status, created_at, updated_at "
                "FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        keys = ["run_id", "parent_run_id", "agent", "task", "status", "created_at", "updated_at"]
        return [dict(zip(keys, r)) for r in rows]

    def close(self) -> None:
        self._db.close()


class CrashingStore:
    """Delegates to ``inner`` but raises SimulatedCrash on append number ``crash_on``.

    ``when="before"`` crashes before the event is written (it's lost);
    ``when="after"`` crashes after it's durable (the caller never sees success).
    Both happen in real life; they produce different recovery paths.
    """

    def __init__(self, inner: Any, crash_on: int, when: str = "before",
                 match: Callable[[Event], bool] | None = None) -> None:
        self.inner = inner
        self.crash_on = crash_on
        self.when = when
        self.match = match or (lambda e: True)
        self.n = 0

    def append(self, event: Event) -> Event:
        if self.match(event):
            self.n += 1
            if self.n == self.crash_on:
                if self.when == "after":
                    self.inner.append(event)
                raise SimulatedCrash(f"crash at append #{self.n} ({event.type})")
        return self.inner.append(event)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def _summarise(run_id: str, evs: list[Event]) -> dict[str, Any]:
    first = evs[0] if evs else None
    status = "running"
    for e in evs:
        if e.type == "run_finished":
            status = e.data.get("status", status)
        elif e.type == "approval_requested":
            status = "awaiting_approval"
        elif e.type == "run_resumed":
            status = "running"
    return {
        "run_id": run_id,
        "parent_run_id": first.data.get("parent_run_id") if first else None,
        "agent": first.data.get("agent") if first else None,
        "task": first.data.get("task") if first else None,
        "status": status,
        "created_at": first.ts if first else time.time(),
        "updated_at": evs[-1].ts if evs else time.time(),
    }
