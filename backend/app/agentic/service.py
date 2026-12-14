from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from hivemind import Agent, Runtime, SQLiteStore
from hivemind.runtime import new_run_id

logger = logging.getLogger(__name__)


class AgentRunService:
    """Owns the runtime for the API: starts runs in the background and, on startup,
    resumes any run a previous server process didn't get to finish."""

    def __init__(self, db_path: str | Path, agent: Agent) -> None:
        self.runtime = Runtime(SQLiteStore(db_path))
        self.agent = agent
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def start(self, query: str) -> str:
        run_id = new_run_id()
        self._spawn(run_id, self.runtime.run(self.agent, query, run_id=run_id))
        return run_id

    def resume(self, run_id: str) -> None:
        if run_id not in self._tasks:
            self._spawn(run_id, self.runtime.resume(self.agent, run_id))

    def _spawn(self, run_id: str, coro: Any) -> None:
        task = asyncio.create_task(coro)
        self._tasks[run_id] = task

        def done(t: asyncio.Task[Any]) -> None:
            self._tasks.pop(run_id, None)
            if not t.cancelled() and t.exception():
                logger.error("agent run crashed", extra={"run_id": run_id, "error": str(t.exception())})

        task.add_done_callback(done)

    def recover(self) -> list[str]:
        """Resume top-level runs left 'running' by a crashed/restarted server."""
        resumed = []
        for r in self.runtime.store.runs(200):
            if r["status"] == "running" and not r["parent_run_id"]:
                self.resume(r["run_id"])
                resumed.append(r["run_id"])
        if resumed:
            logger.info("resumed interrupted agent runs", extra={"run_ids": resumed})
        return resumed

    async def shutdown(self) -> None:
        # Cancelling is safe: the next startup resumes from the log.
        for t in list(self._tasks.values()):
            t.cancel()
