"""
Long-term memory: facts that outlive a single run.

Four kinds of "memory" in this runtime, kept deliberately separate:

  context window   what the model sees right now          (ContextManager)
  execution state  where the run is, what's pending       (RunState, from the log)
  tool results     raw observations, paged in on demand   (event log + read_artifact)
  long-term memory distilled facts across runs            (this module)

Storing more isn't automatically useful. Every memory injected into the prompt
costs tokens and attention, and an irrelevant one actively misleads. So:
  - the agent writes memories explicitly (``remember``), it doesn't log everything
  - injection is gated by a relevance score threshold, not "top-k always"
  - near-duplicates are merged on write instead of piling up

Retrieval is BM25 over a tiny inverted index. No embedding model, no vector DB:
for a few thousand short notes it's competitive and you can read every line of
it. Swap ``search`` for embeddings once you can measure that it helps.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[a-z0-9_]+")
_STOP = set(
    "a an the of to in on for and or is are was were be been it this that with as at by from "
    "i you we they he she do does did not no yes can will would should could".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 1]


@dataclass
class MemoryItem:
    id: int
    namespace: str
    text: str
    tags: str
    created_at: float
    score: float = 0.0


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, namespace TEXT, text TEXT, "
            "tags TEXT, created_at REAL, source_key TEXT UNIQUE)"
        )

    def add(self, text: str, *, namespace: str = "default", tags: str = "", key: str | None = None) -> tuple[int, str]:
        """Returns (id, outcome). ``key`` makes the write idempotent across retries/resumes."""
        text = text.strip()
        dup = self._near_duplicate(text, namespace)
        if dup is not None:
            return dup.id, "duplicate"
        with self._lock:
            try:
                cur = self._db.execute(
                    "INSERT INTO memories (namespace, text, tags, created_at, source_key) VALUES (?,?,?,?,?)",
                    (namespace, text, tags, time.time(), key),
                )
                return int(cur.lastrowid or 0), "stored"
            except sqlite3.IntegrityError:  # same idempotency key: already written
                (mid,) = self._db.execute("SELECT id FROM memories WHERE source_key = ?", (key,)).fetchone()
                return int(mid), "already stored"

    def _all(self, namespace: str | None) -> list[MemoryItem]:
        with self._lock:
            q = "SELECT id, namespace, text, tags, created_at FROM memories"
            rows = self._db.execute(q + (" WHERE namespace = ?" if namespace else ""), (namespace,) if namespace else ()).fetchall()
        return [MemoryItem(*r) for r in rows]

    def _near_duplicate(self, text: str, namespace: str) -> MemoryItem | None:
        toks = set(tokenize(text))
        if not toks:
            return None
        for m in self._all(namespace):
            other = set(tokenize(m.text))
            if other and len(toks & other) / len(toks | other) >= 0.85:
                return m
        return None

    def search(self, query: str, *, namespace: str | None = None, k: int = 5, min_score: float = 0.0) -> list[MemoryItem]:
        docs = self._all(namespace)
        if not docs:
            return []
        q = tokenize(query)
        toks = [tokenize(d.text + " " + d.tags) for d in docs]
        n = len(docs)
        avgdl = sum(len(t) for t in toks) / n or 1
        df: Counter[str] = Counter()
        for t in toks:
            df.update(set(t))
        k1, b = 1.5, 0.75
        for d, t in zip(docs, toks):
            tf = Counter(t)
            s = 0.0
            for w in set(q):
                if w not in tf:
                    continue
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avgdl))
            d.score = s
        ranked = sorted((d for d in docs if d.score > min_score), key=lambda d: d.score, reverse=True)
        return ranked[:k]

    def count(self, namespace: str | None = None) -> int:
        return len(self._all(namespace))
