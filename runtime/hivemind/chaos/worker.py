"""Subprocess entry point for the chaos suite: run-or-resume the scenario."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from hivemind.chaos.scenario import RUN_ID, build
from hivemind.runtime import Runtime
from hivemind.state.store import SQLiteStore


def main() -> int:
    root = Path(sys.argv[1])
    rt = Runtime(SQLiteStore(root / "runs.db"))
    state = asyncio.run(rt.run(build(root), "chaos scenario", run_id=RUN_ID))  # run() resumes if it exists
    return 0 if state.status.value == "completed" else 3


if __name__ == "__main__":
    raise SystemExit(main())
