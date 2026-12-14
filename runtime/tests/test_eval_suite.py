"""The eval suite's own sanity: an untouched workspace must FAIL every check.
(A check that passes on unsolved work measures nothing.)"""

from __future__ import annotations

import pytest

from hivemind.env import Outbox, Workspace
from hivemind.eval.tasks import SUITE
from hivemind.state import RunState


@pytest.mark.parametrize("task", SUITE, ids=[t.id for t in SUITE])
def test_unsolved_task_fails_its_check(task, tmp_path):
    ws, ob = Workspace(tmp_path / "ws"), Outbox(tmp_path / "ob.json")
    task.setup(ws, ob)
    ok, _ = task.check(ws, ob, RunState(run_id="x"))
    assert not ok


def test_task_ids_unique():
    assert len({t.id for t in SUITE}) == len(SUITE)
