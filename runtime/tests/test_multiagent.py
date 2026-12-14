"""Delegation: nesting, parallelism, failure propagation, crash-resume of children."""

from __future__ import annotations

import pytest

from hivemind import Budget, Runtime, RunStatus
from hivemind.llm import ScriptedLLM, call, calls, say
from hivemind.memory import MemoryStore
from hivemind.multiagent import Team
from hivemind.observability import build_trace, text_tree, to_html
from hivemind.state import CrashingStore, SimulatedCrash, SQLiteStore
from hivemind.types import ToolStatus
from tests.conftest import make_agent


def team_of(ws, worker_script, **kw):
    worker = make_agent(worker_script, ws=ws, name="worker")
    return Team("t", {"worker": worker}, **kw)


async def test_delegation_returns_child_answer_and_rolls_up_usage(rt, ws):
    team = team_of(ws, ScriptedLLM([call("write_file", path="x", content="1"), say("wrote x")]))
    boss = make_agent(ScriptedLLM([call("delegate", agent="worker", task="write x"), say("all done")]),
                      tools=[team.delegate_tool()], name="boss")
    s = await rt.run(boss, "go")
    assert s.answer == "all done" and ws.read("x") == "1"
    child_id = next(r for r in rt.store.runs() if r["parent_run_id"] == s.run_id)["run_id"]
    child = rt.load(child_id)
    assert child.answer == "wrote x"
    assert s.usage.total > child.usage.total > 0  # parent includes child tokens


async def test_parallel_delegation(rt, ws):
    team = team_of(ws, ScriptedLLM([say("done")]))
    boss = make_agent(ScriptedLLM([
        calls(call("delegate", agent="worker", task="a"), call("delegate", agent="worker", task="b")),
        say("both"),
    ]), tools=[team.delegate_tool()], name="boss")
    s = await rt.run(boss, "go")
    types = [e.type for e in rt.store.events(s.run_id)]
    i = types.index("tool_started")
    assert types[i : i + 2] == ["tool_started", "tool_started"]
    assert s.answer == "both"


async def test_child_failure_propagates_as_tool_error(rt, ws):
    looping = ScriptedLLM([call("list_files", path=".")], repeat_last=True)
    worker = make_agent(looping, ws=ws, name="worker", budget=Budget(max_steps=3),
                        loop_guard={"max_repeats": 99, "window": 99})
    team = Team("t", {"worker": worker})
    boss = make_agent(ScriptedLLM([call("delegate", _id="d1", agent="worker", task="x"), say("worker failed, reporting")]),
                      tools=[team.delegate_tool()], name="boss")
    s = await rt.run(boss, "go")
    r = s.finished["d1"]
    assert r.status == ToolStatus.ERROR and "max_steps" in r.output
    assert s.status == RunStatus.COMPLETED


async def test_unknown_member_is_invalid(rt, ws):
    team = team_of(ws, ScriptedLLM([say("x")]))
    boss = make_agent(ScriptedLLM([call("delegate", _id="d1", agent="ghost", task="x"), say("ok")]),
                      tools=[team.delegate_tool()], name="boss")
    s = await rt.run(boss, "go")
    assert s.finished["d1"].status == ToolStatus.INVALID


async def test_crash_inside_child_resumes_child_not_restart(tmp_path, ws):
    db = SQLiteStore(tmp_path / "t.db")

    def build():
        worker_llm = ScriptedLLM([
            call("write_file", _id="w1", path="a", content="1"),
            call("write_file", _id="w2", path="b", content="2"),
            say("wrote a and b"),
        ])
        team = team_of(ws, worker_llm)
        return make_agent(ScriptedLLM([call("delegate", _id="d1", agent="worker", task="write"), say("done")]),
                          tools=[team.delegate_tool()], name="boss"), worker_llm

    boss, _ = build()
    # crash when the child records its 2nd model response
    crash = CrashingStore(db, 2, match=lambda e: "." in e.run_id and e.type == "model_responded")
    with pytest.raises(SimulatedCrash):
        await Runtime(crash).run(boss, "go", run_id="p")
    child_events_before = len(db.events("p.d1"))

    boss2, worker2 = build()
    s = await Runtime(db).resume(boss2, "p")
    assert s.answer == "done" and ws.read("b") == "2"
    child = RunStatus(Runtime(db).load("p.d1").status)
    assert child == RunStatus.COMPLETED
    # the child continued its own log instead of starting a fresh run
    evs = db.events("p.d1")
    assert sum(e.type == "run_started" for e in evs) == 1 and len(evs) > child_events_before


async def test_shared_vs_isolated_memory(ws):
    mem = MemoryStore()
    a = make_agent(ScriptedLLM([say("x")]), ws=ws, name="a")
    b = make_agent(ScriptedLLM([say("x")]), ws=ws, name="b")
    shared = Team("s", {"a": a, "b": b}, memory=mem, memory_mode="shared")
    iso = Team("i", {"a": a, "b": b}, memory=mem, memory_mode="isolated")
    assert shared.members["a"].memory_namespace == shared.members["b"].memory_namespace
    assert iso.members["a"].memory_namespace != iso.members["b"].memory_namespace


async def test_trace_nests_child_runs(rt, ws):
    team = team_of(ws, ScriptedLLM([call("write_file", path="x", content="1"), say("ok")]))
    boss = make_agent(ScriptedLLM([call("delegate", agent="worker", task="w"), say("done")]),
                      tools=[team.delegate_tool()], name="boss")
    s = await rt.run(boss, "go")
    root = build_trace(rt.store, s.run_id)
    depths = {sp.name.split(":")[0]: d for d, sp in root.walk() if sp.kind == "run"}
    assert depths == {"boss": 0, "worker": 2}
    txt = text_tree(root)
    assert "delegate" in txt and "write_file" in txt
    assert "<html" in to_html([root])
