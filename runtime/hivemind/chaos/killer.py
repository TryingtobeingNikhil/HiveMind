"""
Kill -9 testing.

For each trial:
  1. start the scenario in a fresh OS process
  2. SIGKILL it at a random moment (no cleanup, no finally blocks, no flush)
  3. start a new process that resumes the run; with some probability kill
     that one too; repeat until a process finishes
  4. check invariants against the durable world:

     I1  the run and its child run completed
     I2  each intended email exists exactly once (no loss, no duplicate)
     I3  every file has its final intended content (edit applied exactly once)
     I4  the log is well-formed: contiguous seqs, one run_started per run,
         no call_id finished twice, no step number responded twice
"""

from __future__ import annotations

import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from hivemind.chaos.scenario import EXPECTED_EMAILS, RUN_ID, setup
from hivemind.state.store import SQLiteStore

WORKER = [sys.executable, "-m", "hivemind.chaos.worker"]


@dataclass
class TrialResult:
    trial: int
    kills: int
    killed_after: list[str] = field(default_factory=list)  # last durable event type before each kill
    violations: list[str] = field(default_factory=list)
    recovered_in_doubt: int = 0
    seconds: float = 0.0


def _spawn(root: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen([*WORKER, str(root)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _event_count(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    try:
        store = SQLiteStore(db_path)
        try:
            return int(store._db.execute("SELECT COUNT(*) FROM events").fetchone()[0])
        finally:
            store.close()
    except Exception:  # noqa: BLE001 - db mid-creation
        return 0


def _wait_for_progress(p: subprocess.Popen[bytes], db: Path, baseline: int, timeout: float = 10.0) -> bool:
    """Block until the worker has appended at least one new event (or exited).
    Kills are timed from here, so they land during agent work, not interpreter start-up."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if p.poll() is not None:
            return False
        if _event_count(db) > baseline:
            return True
        time.sleep(0.005)
    return True


def _last_event(db_path: Path) -> str:
    if not db_path.exists():
        return "(nothing written)"
    store = SQLiteStore(db_path)
    try:
        row = store._db.execute("SELECT run_id, type FROM events ORDER BY ts DESC LIMIT 1").fetchone()
        return f"{'child' if row and '.' in row[0] else 'parent'}:{row[1]}" if row else "(nothing written)"
    finally:
        store.close()


def check(root: Path) -> tuple[list[str], int]:
    v: list[str] = []
    store = SQLiteStore(root / "runs.db")
    from hivemind.state.run import RunState

    run_ids = [r["run_id"] for r in store.runs(100)]
    recovered = 0
    for rid in run_ids:
        evs = store.events(rid)
        st = RunState.fold(rid, evs)
        recovered += len(st.recovered_calls)
        if [e.seq for e in evs] != list(range(1, len(evs) + 1)):
            v.append(f"I4 {rid}: non-contiguous seqs")
        if sum(e.type == "run_started" for e in evs) != 1:
            v.append(f"I4 {rid}: run_started count != 1")
        fin = Counter(e.data["call_id"] for e in evs if e.type == "tool_finished")
        if any(n > 1 for n in fin.values()):
            v.append(f"I4 {rid}: call finished twice {[k for k, n in fin.items() if n > 1]}")
        steps = Counter(e.data["step"] for e in evs if e.type == "model_responded")
        if any(n > 1 for n in steps.values()):
            v.append(f"I4 {rid}: step responded twice")
        if st.status.value != "completed":
            v.append(f"I1 {rid}: status {st.status.value}")
    if RUN_ID not in run_ids or f"{RUN_ID}.p4" not in run_ids:
        v.append(f"I1 missing runs: {run_ids}")
    store.close()

    emails = json.loads((root / "outbox.json").read_text()) if (root / "outbox.json").exists() else []
    got = Counter((e["to"], e["subject"]) for e in emails)
    for key in EXPECTED_EMAILS:
        if got[key] != 1:
            v.append(f"I2 email {key} sent {got[key]} times")
    if set(got) - EXPECTED_EMAILS:
        v.append(f"I2 unexpected emails {set(got) - EXPECTED_EMAILS}")

    ws = root / "ws"
    expect = {"a.txt": "from parent", "b.txt": "from helper", "done.txt": "ok", "config.ini": "mode = final\n"}
    for f, content in expect.items():
        p = ws / f
        if not p.exists() or p.read_text() != content:
            v.append(f"I3 {f} = {p.read_text()!r}" if p.exists() else f"I3 {f} missing")
    return v, recovered


def clean_duration() -> float:
    """Agent-work time of a clean run: from its first durable event to exit."""
    root = Path(tempfile.mkdtemp(prefix="hm-chaos-clean-"))
    setup(root)
    p = _spawn(root)
    _wait_for_progress(p, root / "runs.db", 0)
    t0 = time.perf_counter()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"clean run failed: {p.stderr.read().decode() if p.stderr else ''}")
    return time.perf_counter() - t0


def trial(i: int, duration: float, rng: random.Random, rekill: float = 0.35, max_procs: int = 12) -> TrialResult:
    root = Path(tempfile.mkdtemp(prefix=f"hm-chaos-{i}-"))
    setup(root)
    res = TrialResult(trial=i, kills=0)
    t0 = time.perf_counter()
    for attempt in range(max_procs):
        db = root / "runs.db"
        baseline = _event_count(db)
        p = _spawn(root)
        kill = attempt == 0 or rng.random() < rekill
        if kill and _wait_for_progress(p, db, baseline):
            try:
                p.wait(timeout=rng.uniform(0.0, duration))
            except subprocess.TimeoutExpired:
                os.kill(p.pid, signal.SIGKILL)
                p.wait()
                res.kills += 1
                res.killed_after.append(_last_event(root / "runs.db"))
                continue
        else:
            p.wait(timeout=120)
        if p.returncode == 0:
            break
        err = p.stderr.read().decode()[-500:] if p.stderr else ""
        res.violations.append(f"worker exited {p.returncode}: {err}")
        break
    res.violations += check(root)[0]
    res.recovered_in_doubt = check(root)[1]
    res.seconds = round(time.perf_counter() - t0, 2)
    return res


def run(n: int = 30, seed: int = 0, progress=print) -> list[TrialResult]:  # type: ignore[no-untyped-def]
    rng = random.Random(seed)
    d = clean_duration()
    progress(f"clean run: {d:.2f}s of agent work; each kill lands uniformly in [first event, +{d:.2f}s]")
    out = []
    for i in range(n):
        r = trial(i, d, rng)
        out.append(r)
        mark = "ok " if not r.violations else "BAD"
        progress(f"  {mark} trial {i:>3}: {r.kills} kill(s) after {', '.join(r.killed_after) or '-'}"
                 + (f"  ({r.recovered_in_doubt} in-doubt call(s) reconciled)" if r.recovered_in_doubt else "")
                 + ("".join(f"\n        {v}" for v in r.violations)))
    return out


def report(results: list[TrialResult]) -> str:
    kills = sum(r.kills for r in results)
    bad = [r for r in results if r.violations]
    where = Counter(k for r in results for k in r.killed_after)
    mid = sum(n for k, n in where.items() if k.endswith("tool_started"))
    lines = [
        "# Chaos report: SIGKILL at random points",
        "",
        f"- trials: **{len(results)}**, processes killed: **{kills}** "
        f"(max {max((r.kills for r in results), default=0)} kills in one run)",
        f"- kills that landed **mid-tool-call** (intent logged, result not yet): **{mid}**",
        f"- non-idempotent calls reconciled after a kill (`reconcile` / IN_DOUBT path): "
        f"**{sum(r.recovered_in_doubt for r in results)}**",
        f"- invariant violations: **{sum(len(r.violations) for r in results)}** in {len(bad)} trials",
        "",
        "Invariants: I1 runs complete · I2 each email sent exactly once · I3 files have final content "
        "(edit applied exactly once) · I4 log well-formed (contiguous, no double-finish, no double-step)",
        "",
        "| last durable event before the kill | kills |",
        "|---|---|",
    ]
    lines += [f"| `{k}` | {n} |" for k, n in where.most_common()]
    if bad:
        lines += ["", "## Violations", ""] + [f"- trial {r.trial}: {v}" for r in bad for v in r.violations]
    return "\n".join(lines) + "\n"
