"""The loop: stopping, budgets, retries, loop detection, permissions, planning."""

from __future__ import annotations

from hivemind import Budget, Decision, Policy, RunStatus, StopReason
from hivemind.env import list_sent_emails, send_email
from hivemind.llm import ProviderTimeout, RateLimited, BadRequest, ScriptedLLM, call, calls, say
from hivemind.state import RunState
from hivemind.types import LLMResponse, Message, ToolStatus
from tests.conftest import make_agent


async def test_text_answer_finishes(rt, ws):
    s = await rt.run(make_agent(ScriptedLLM([say("42")]), ws=ws), "q")
    assert s.status == RunStatus.COMPLETED and s.answer == "42"


async def test_finish_tool_runs_after_other_calls_in_same_turn(rt, ws):
    llm = ScriptedLLM([calls(call("write_file", path="x", content="1"), call("finish", answer="done"))])
    s = await rt.run(make_agent(llm, ws=ws), "q")
    assert s.answer == "done" and ws.read("x") == "1"


async def test_state_is_a_pure_fold_of_the_log(rt, ws):
    llm = ScriptedLLM([call("write_file", path="x", content="1"), call("read_file", path="x"), say("ok")])
    s = await rt.run(make_agent(llm, ws=ws), "q")
    again = RunState.fold(s.run_id, rt.store.events(s.run_id))
    assert again.summary() == s.summary()
    assert [m.model_dump() for m in again.messages] == [m.model_dump() for m in s.messages]


async def test_max_steps(rt, ws):
    llm = ScriptedLLM([call("list_files", path=".")], repeat_last=True)
    s = await rt.run(make_agent(llm, ws=ws, budget=Budget(max_steps=4), loop_guard={"max_repeats": 99, "window": 99}), "q")
    assert s.status == RunStatus.STOPPED and s.stop_reason == StopReason.MAX_STEPS and s.step == 4


async def test_budget_warning_injected(rt, ws):
    llm = ScriptedLLM([call("list_files", path=".")], repeat_last=True)
    s = await rt.run(make_agent(llm, ws=ws, budget=Budget(max_steps=5), loop_guard={"max_repeats": 99, "window": 99}), "q")
    assert any("3 steps remain" in (m.content or "") for m in s.messages)


async def test_model_errors_are_retried(rt, ws):
    llm = ScriptedLLM([ProviderTimeout("t"), say("fine")])

    class Flaky:
        name = "flaky"
        n = 0

        async def complete(self, messages, tools):
            self.n += 1
            if self.n <= 2:
                raise RateLimited("slow down", retry_after=0)
            return LLMResponse(message=Message(role="assistant", content="fine"))

    s = await rt.run(make_agent(Flaky(), ws=ws), "q")
    assert s.answer == "fine" and s.model_failures == 2
    del llm


async def test_non_retryable_model_error_fails_run(rt, ws):
    class Bad:
        name = "bad"

        async def complete(self, messages, tools):
            raise BadRequest("400 context too long")

    s = await rt.run(make_agent(Bad(), ws=ws), "q")
    assert s.status == RunStatus.FAILED and s.stop_reason == StopReason.MODEL_ERROR


async def test_invalid_call_is_observation_and_model_recovers(rt, ws):
    llm = ScriptedLLM([
        call("wirte_file", path="x", content="1"),  # typo
        call("write_file", _raw='{"path": "x"}'),  # missing arg
        call("write_file", path="x", content="1"),
        say("done"),
    ])
    s = await rt.run(make_agent(llm, ws=ws), "q")
    assert s.answer == "done" and s.tool_counts == {"invalid": 2, "ok": 1}
    assert "Did you mean: write_file" in s.messages[2].content


async def test_loop_guard_nudges_then_stops(rt, ws):
    ws.write("a.txt", "same")
    llm = ScriptedLLM([call("read_file", path="a.txt")], repeat_last=True)
    s = await rt.run(make_agent(llm, ws=ws), "q")
    assert s.status == RunStatus.STOPPED and s.stop_reason == StopReason.STUCK
    assert s.nudges == 1 and s.step < 8


async def test_loop_guard_nudge_lets_model_recover(rt, ws):
    ws.write("a.txt", "same")
    r = call("read_file", path="a.txt")
    llm = ScriptedLLM([r, r, r, say("changed approach")])
    s = await rt.run(make_agent(llm, ws=ws), "q")
    assert s.status == RunStatus.COMPLETED and s.nudges == 1
    assert any("Loop detected" in (m.content or "") for m in s.messages)


async def test_permission_deny(rt, ws):
    llm = ScriptedLLM([call("write_file", path="x", content="1"), say("could not")])
    s = await rt.run(make_agent(llm, ws=ws, policy=Policy.read_only()), "q")
    assert s.tool_counts == {"denied": 1} and not ws.exists("x")


async def test_ask_pauses_then_approval_resumes(rt, outbox):
    llm = ScriptedLLM([call("send_email", _id="c1", to="a@b.c", subject="hi", body="yo"), say("sent")])
    agent = make_agent(llm, tools=[send_email], outbox=outbox, policy=Policy())  # EXTERNAL -> ASK
    s = await rt.run(agent, "email a")
    assert s.status == RunStatus.AWAITING_APPROVAL and outbox.sent() == []

    # resuming without a decision is a no-op
    s = await rt.resume(agent, s.run_id)
    assert s.status == RunStatus.AWAITING_APPROVAL

    rt.approve(s.run_id, "c1", True)
    s = await rt.resume(agent, s.run_id)
    assert s.status == RunStatus.COMPLETED and len(outbox.sent()) == 1


async def test_rejection_is_observation(rt, outbox):
    llm = ScriptedLLM([call("send_email", _id="c1", to="a@b.c", subject="hi", body="yo"), say("ok, not sending")])
    agent = make_agent(llm, tools=[send_email], outbox=outbox, policy=Policy())
    s = await rt.run(agent, "email a")
    rt.approve(s.run_id, "c1", False)
    s = await rt.resume(agent, s.run_id)
    assert s.status == RunStatus.COMPLETED and outbox.sent() == []
    assert s.finished["c1"].status == ToolStatus.DENIED


async def test_policy_rule_beats_default(rt, ws):
    def no_secrets(tool, args):
        if "secret" in str(args.get("path", "")):
            return Decision.DENY, "secrets are off limits"
        return None

    llm = ScriptedLLM([call("write_file", path="secret.txt", content="x"), say("no")])
    s = await rt.run(make_agent(llm, ws=ws, policy=Policy(rules=[no_secrets])), "q")
    assert "secrets are off limits" in s.messages[2].content


async def test_cancel(rt, ws):
    agent = make_agent(ScriptedLLM([say("x")]), ws=ws)
    s = await rt.run(agent, "q")
    # cancellation of a running run: simulate by cancelling before resume
    llm = ScriptedLLM([call("list_files", path=".")], repeat_last=True)
    a2 = make_agent(llm, ws=ws, budget=Budget(max_steps=2))
    s = await rt.run(a2, "q")  # stops at max steps
    assert s.terminal
    rid = "run_cancel"
    rt.store.append(__import__("hivemind.state.events", fromlist=["Event"]).Event(
        run_id=rid, type="run_started", data={"task": "t", "agent": "a", "system_prompt": ""}))
    rt.cancel(rid)
    s = await rt.resume(a2, rid)
    assert s.stop_reason == StopReason.CANCELLED


async def test_parallel_reads_and_ordered_writes(rt, ws):
    ws.write("a", "A")
    ws.write("b", "B")
    llm = ScriptedLLM([
        calls(call("read_file", path="a"), call("read_file", path="b"), call("write_file", path="c", content="C")),
        say("ok"),
    ])
    s = await rt.run(make_agent(llm, ws=ws), "q")
    types = [e.type for e in rt.store.events(s.run_id)]
    # both reads started before either finished (concurrent), write after
    i = types.index("tool_started")
    assert types[i : i + 4] == ["tool_started", "tool_started", "tool_finished", "tool_finished"]
    assert ws.read("c") == "C"


async def test_incremental_plan_is_tracked_and_pinned(rt, ws):
    plan = [{"id": 1, "description": "look", "status": "in_progress"}, {"id": 2, "description": "fix"}]
    seen = {}

    def check(messages):
        seen["tail"] = messages[-1].content
        return say("done")

    llm = ScriptedLLM([call("update_plan", steps=plan), check])
    s = await rt.run(make_agent(llm, ws=ws, planning="incremental"), "q")
    assert s.plan[0]["description"] == "look"
    assert "Current plan" in seen["tail"] and "[>] 1. look" in seen["tail"]


async def test_upfront_planning(rt, ws):
    class Planner:
        name = "p"

        async def complete(self, messages, tools):
            if not tools:  # the planning call has no tools
                return LLMResponse(message=Message(role="assistant", content='["read it", "fix it", "test it"]'))
            return LLMResponse(message=Message(role="assistant", content="done"))

    s = await rt.run(make_agent(Planner(), ws=ws, planning="upfront"), "q")
    assert [p["description"] for p in s.plan] == ["read it", "fix it", "test it"]
    assert s.answer == "done"


async def test_require_finish_nudges_once(rt, ws):
    llm = ScriptedLLM([say("I think I'm done?"), call("finish", answer="final")])
    s = await rt.run(make_agent(llm, ws=ws, require_finish=True), "q")
    assert s.answer == "final"


async def test_list_sent_emails(rt, outbox):
    llm = ScriptedLLM([call("list_sent_emails"), say("none")])
    s = await rt.run(make_agent(llm, tools=[list_sent_emails], outbox=outbox), "q")
    assert "no emails sent" in s.messages[2].content


async def test_reused_tool_call_ids_are_made_unique(rt, ws):
    # some local models emit "call_0" on every turn
    llm = ScriptedLLM([
        call("write_file", _id="call_0", path="a", content="1"),
        call("write_file", _id="call_0", path="b", content="2"),
        say("ok"),
    ])
    s = await rt.run(make_agent(llm, ws=ws), "q")
    assert ws.read("a") == "1" and ws.read("b") == "2" and len(s.finished) == 2
