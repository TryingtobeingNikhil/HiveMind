"""Context view construction, compaction, and long-term memory."""

from __future__ import annotations

from hivemind import Agent, ContextConfig, Runtime
from hivemind.context import ContextManager, split_turns
from hivemind.memory import MemoryStore
from hivemind.state import RunState
from hivemind.state.events import Event
from hivemind.types import LLMResponse, Message, ToolCall, ToolResult, ToolStatus
from tests.conftest import make_agent


def build_state(n_turns: int, out_len: int = 3000) -> RunState:
    evs = [Event(run_id="r", type="run_started", data={"task": "the task", "system_prompt": "sys"})]
    for i in range(n_turns):
        cid = f"c{i}"
        msg = Message(role="assistant", tool_calls=[ToolCall(id=cid, name="read_file", arguments="{}")])
        evs.append(Event(run_id="r", type="model_responded", data={"step": i + 1, "message": msg.model_dump()}))
        r = ToolResult(call_id=cid, name="read_file", status=ToolStatus.OK, output=f"out{i} " + "x" * out_len)
        evs.append(Event(run_id="r", type="tool_finished", data={"call_id": cid, "result": r.model_dump()}))
    return RunState.fold("r", evs)


def assert_tool_messages_follow_their_call(view: list[Message]) -> None:
    open_ids: set[str] = set()
    for m in view:
        if m.role == "assistant":
            open_ids = {c.id for c in m.tool_calls}
        elif m.role == "tool":
            assert m.tool_call_id in open_ids, f"orphan tool message {m.tool_call_id}"


def test_view_pins_task_first_and_state_last():
    s = build_state(8)
    s.plan = [{"id": 1, "description": "do it", "status": "in_progress"}]
    v = ContextManager().build(s, "SYS", budget_line="Steps used: 8/30.")
    assert v[0].role == "system" and v[1].content == "the task"
    assert "Current plan" in v[-1].content and "Reminder, your task" in v[-1].content
    assert_tool_messages_follow_their_call(v)


def test_old_tool_outputs_are_elided_recent_kept():
    s = build_state(10)
    v = ContextManager(ContextConfig(keep_recent_turns=3)).build(s, "SYS")
    tools = [m for m in v if m.role == "tool"]
    assert all("elided" in m.content for m in tools[:-3])
    assert all("elided" not in m.content for m in tools[-3:])
    assert "read_artifact(call_id='c0')" in tools[0].content


def test_compaction_cut_is_on_a_turn_boundary():
    s = build_state(10)
    cm = ContextManager(ContextConfig(keep_recent_turns=4))
    cut = cm.compaction_cut(s)
    assert s.messages[cut].role == "assistant"
    assert [b for b, _ in split_turns(s.messages)][-4] == cut


def test_view_after_compaction():
    s = build_state(10)
    cm = ContextManager(ContextConfig(keep_recent_turns=4))
    s.compaction = {"summary": "FACTS: found x", "upto_index": cm.compaction_cut(s)}
    v = cm.build(s, "SYS")
    assert "FACTS: found x" in v[2].content
    assert len([m for m in v if m.role == "assistant"]) == 4
    assert_tool_messages_follow_their_call(v)


async def test_runtime_compacts_when_over_budget(ws):
    """End to end: a small context budget forces a compaction event, and the run
    still finishes with the full history preserved in the log."""
    for i in range(12):
        ws.write(f"f{i}.txt", f"file {i} " + "y" * 2500)

    class Model:
        name = "m"
        reads = 0

        async def complete(self, messages, tools):
            if not tools:  # the compaction request
                return LLMResponse(message=Message(role="assistant", content="FACTS: read files 0..N"))
            if self.reads >= 12:
                return LLMResponse(message=Message(role="assistant", content="all read"))
            self.reads += 1
            return LLMResponse(message=Message(role="assistant", tool_calls=[
                ToolCall(id=f"k{self.reads}", name="read_file", arguments=f'{{"path": "f{self.reads - 1}.txt"}}')]))

    rt = Runtime()
    agent = make_agent(Model(), ws=ws, context=ContextConfig(max_tokens=2000, keep_recent_turns=2))
    s = await rt.run(agent, "read the files")
    assert s.compaction is not None and s.answer == "all read"
    assert any(e.type == "context_compacted" for e in rt.store.events(s.run_id))
    # nothing was lost from the log: every tool output is still there
    assert len(s.finished) == sum(1 for m in s.messages if m.role == "tool")


def test_memory_bm25_ranking_and_threshold():
    m = MemoryStore()
    m.add("The staging database is Postgres 15 on port 5433", tags="infra db")
    m.add("Nikhil prefers concise reports with bullet points")
    m.add("Deploys happen on Tuesdays")
    hits = m.search("which port does the staging postgres database use", k=3)
    assert hits[0].text.startswith("The staging database")
    assert m.search("quantum chromodynamics", min_score=0.5) == []


def test_memory_dedupes_and_is_idempotent_by_key():
    m = MemoryStore()
    a, o1 = m.add("API rate limit is 100 requests per minute", key="run1:c1")
    b, o2 = m.add("API rate limit is 100 requests per minute.", key="run1:c2")  # near dup
    c, o3 = m.add("something else entirely different here", key="run1:c1")  # same key = retry
    assert o1 == "stored" and o2 == "duplicate" and b == a and o3 == "already stored" and c == a
    assert m.count() == 1


async def test_auto_recall_is_gated_by_relevance(rt, ws):
    from hivemind.llm import ScriptedLLM, say

    mem = MemoryStore()
    mem.add("The deploy script lives at scripts/deploy.sh and needs AWS_PROFILE=prod", namespace="ops")
    mem.add("Office plants need water on Fridays", namespace="ops")
    agent: Agent = make_agent(ScriptedLLM([say("ok")]), ws=ws, memory=mem, memory_namespace="ops")
    s = await rt.run(agent, "How do I run the deploy script?")
    assert "scripts/deploy.sh" in s.system_prompt
    assert "plants" not in s.system_prompt  # irrelevant memory not injected
