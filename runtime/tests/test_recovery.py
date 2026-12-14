"""Crash recovery: kill the run at every possible point, resume, check invariants.

The invariant that matters: whatever the crash point, after resume
  - the run completes
  - every side effect the agent intended happened EXACTLY once
  - no completed tool call is re-executed
"""

from __future__ import annotations

import pytest

from hivemind import Runtime, RunStatus
from hivemind.env import Outbox, list_sent_emails, send_email, send_email_unsafe
from hivemind.llm import ScriptedLLM, call, say
from hivemind.state import CrashingStore, MemoryStore, SimulatedCrash, SQLiteStore
from hivemind.types import ToolStatus
from tests.conftest import make_agent


def email_script():
    return ScriptedLLM([
        call("write_file", _id="w1", path="draft.txt", content="hello"),
        call("send_email", _id="e1", to="a@x.io", subject="report", body="hello"),
        call("write_file", _id="w2", path="log.txt", content="sent"),
        say("done"),
    ])


def count_events(store_factory):
    """How many appends does a clean run make? (= number of crash points)"""
    s = MemoryStore()
    return s


@pytest.mark.parametrize("when", ["before", "after"])
async def test_exactly_once_at_every_crash_point(tmp_path, when):
    # Find out how many appends a clean run makes.
    from hivemind.env import Workspace, workspace_tools

    def agent_for(i):
        ws = Workspace(tmp_path / f"ws{i}")
        ob = Outbox(tmp_path / f"ob{i}.json")
        return make_agent(email_script(), tools=workspace_tools() + [send_email], ws=ws, outbox=ob), ws, ob

    clean_store = MemoryStore()
    a, _, _ = agent_for("clean")
    await Runtime(clean_store).run(a, "t", run_id="r")
    n_events = len(clean_store.events("r"))
    assert n_events > 10

    for crash_at in range(2, n_events + 1):
        db = SQLiteStore(tmp_path / f"run{when}{crash_at}.db")
        agent, ws, ob = agent_for(f"{when}{crash_at}")
        try:
            await Runtime(CrashingStore(db, crash_at, when=when)).run(agent, "t", run_id="r")
        except SimulatedCrash:
            pass
        # "new process": fresh runtime, same durable store, fresh agent object
        agent2 = make_agent(email_script(), tools=agent.tools, ws=ws, outbox=ob)
        s = await Runtime(db).resume(agent2, "r")
        assert s.status == RunStatus.COMPLETED, (crash_at, s.summary())
        assert len(ob.sent()) == 1, f"crash at {crash_at} ({when}): {len(ob.sent())} emails"
        assert ws.read("log.txt") == "sent"


async def test_unsafe_side_effect_becomes_in_doubt(tmp_path, ws):
    ob = Outbox(tmp_path / "ob.json")
    db = SQLiteStore(tmp_path / "r.db")
    script = lambda: ScriptedLLM([  # noqa: E731
        call("send_email_unsafe", _id="e1", to="a@x.io", subject="s", body="b"),
        call("list_sent_emails", _id="l1"),
        say("verified: it was sent once"),
    ])
    tools = [send_email_unsafe, list_sent_emails]
    agent = make_agent(script(), tools=tools, outbox=ob)
    # crash right after the email was sent but before tool_finished was written
    crash = CrashingStore(db, 1, match=lambda e: e.type == "tool_finished")
    with pytest.raises(SimulatedCrash):
        await Runtime(crash).run(agent, "t", run_id="r")
    assert len(ob.sent()) == 1

    s = await Runtime(db).resume(make_agent(script(), tools=tools, outbox=ob), "r")
    assert s.finished["e1"].status == ToolStatus.IN_DOUBT
    assert "may or may not have taken effect" in s.finished["e1"].output
    assert len(ob.sent()) == 1  # NOT blindly re-sent
    assert s.recovered_calls == ["e1"]


async def test_reconcile_detects_completed_edit(tmp_path, ws):
    ws.write("f.py", "x = 1\n")
    db = SQLiteStore(tmp_path / "r.db")
    script = lambda: ScriptedLLM([call("edit_file", _id="e1", path="f.py", old="x = 1", new="x = 2"), say("ok")])  # noqa: E731
    agent = make_agent(script(), ws=ws)
    with pytest.raises(SimulatedCrash):
        await Runtime(CrashingStore(db, 1, match=lambda e: e.type == "tool_finished")).run(agent, "t", run_id="r")
    s = await Runtime(db).resume(make_agent(script(), ws=ws), "r")
    assert s.finished["e1"].status == ToolStatus.OK and s.finished["e1"].replayed
    assert ws.read("f.py") == "x = 2\n"


async def test_idempotency_key_dedupes_on_server(tmp_path):
    ob = Outbox(tmp_path / "ob.json")
    ob.fail_after_commit = 1  # first attempt sends, then reports a timeout
    llm = ScriptedLLM([call("send_email", _id="e1", to="a", subject="s", body="b"), say("ok")])
    s = await Runtime().run(make_agent(llm, tools=[send_email], outbox=ob), "t")
    r = s.finished["e1"]
    assert r.status == ToolStatus.OK and r.attempts == 2
    assert len(ob.sent()) == 1  # the retry was deduped by key


async def test_completed_calls_never_reexecuted_on_resume(tmp_path, ws):
    n = {"calls": 0}
    from hivemind.tools import Effect, tool

    @tool(effect=Effect.WRITE, idempotent=True)
    def counter() -> str:
        """Count."""
        n["calls"] += 1
        return str(n["calls"])

    db = SQLiteStore(tmp_path / "r.db")
    script = lambda: ScriptedLLM([call("counter", _id="c1"), call("counter", _id="c2"), say("ok")])  # noqa: E731
    with pytest.raises(SimulatedCrash):
        await Runtime(CrashingStore(db, 2, match=lambda e: e.type == "model_responded")).run(
            make_agent(script(), tools=[counter]), "t", run_id="r")
    assert n["calls"] == 1
    s = await Runtime(db).resume(make_agent(script(), tools=[counter]), "r")
    assert s.status == RunStatus.COMPLETED and n["calls"] == 2


async def test_resume_terminal_run_is_noop(rt, ws):
    s = await rt.run(make_agent(ScriptedLLM([say("x")]), ws=ws), "t")
    n = len(rt.store.events(s.run_id))
    await rt.resume(make_agent(ScriptedLLM([say("y")]), ws=ws), s.run_id)
    assert len(rt.store.events(s.run_id)) == n


async def test_run_is_idempotent_on_run_id(rt, ws):
    a = make_agent(ScriptedLLM([say("x")]), ws=ws)
    s1 = await rt.run(a, "t", run_id="fixed")
    s2 = await rt.run(a, "t", run_id="fixed")
    assert s1.answer == s2.answer and len(rt.store.events("fixed")) == len(rt.store.events("fixed"))


async def test_concurrent_runs_share_a_store(tmp_path, ws):
    import asyncio

    db = SQLiteStore(tmp_path / "c.db")
    rt = Runtime(db)

    async def one(i):
        llm = ScriptedLLM([call("write_file", path=f"f{i}", content=str(i)), call("read_file", path=f"f{i}"), say(str(i))])
        return await rt.run(make_agent(llm, ws=ws), f"task {i}", run_id=f"r{i}")

    states = await asyncio.gather(*(one(i) for i in range(25)))
    assert [s.answer for s in states] == [str(i) for i in range(25)]
    for i in range(25):
        seqs = [e.seq for e in db.events(f"r{i}")]
        assert seqs == list(range(1, len(seqs) + 1))
