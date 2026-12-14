"""The research workflow on the hivemind runtime: tools, agent wiring, crash recovery."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.agentic.research import build_research_agent, list_documents, search_documents
from app.agentic.service import AgentRunService
from hivemind import ToolContext
from hivemind.state.events import Event
from hivemind.types import LLMResponse, Message, ToolCall


class FakeMemory:
    async def retrieve(self, query, top_k=5, score_threshold=0.0):
        if "nothing" in query:
            return []
        return [SimpleNamespace(filename="paper.pdf", chunk_index=3, retrieval_score=0.81,
                                content="LLM hallucination rates fall with retrieval grounding.")]


class FakeRepo:
    async def list_all(self, limit=100):
        return [SimpleNamespace(filename="paper.pdf", status=SimpleNamespace(value="ready"))]


def ctx():
    return ToolContext(run_id="r", call_id="c", step=1, idempotency_key="r:c",
                       services={"memory_service": FakeMemory(), "doc_repository": FakeRepo()})


async def test_search_documents_formats_citations():
    out = await search_documents.fn(query="hallucination", ctx=ctx())
    assert "[paper.pdf#3]" in out and "0.81" in out


async def test_search_documents_empty_is_informative():
    out = await search_documents.fn(query="nothing here", ctx=ctx())
    assert "No matching passages" in out


async def test_list_documents():
    assert "paper.pdf (ready)" in await list_documents.fn(ctx=ctx())


class RoleLLM:
    """Responds by role (system prompt), so parent and child runs each get a sensible script."""

    name = "role-fake"

    async def complete(self, messages, tools):
        sys_prompt = messages[0].content or ""
        n = sum(1 for m in messages if m.role == "assistant")
        if sys_prompt.startswith("Fact checker"):
            return LLMResponse(message=Message(role="assistant", content="All claims supported.\nVERDICT: PASS"))
        script = [
            [ToolCall(id="a", name="list_documents", arguments="{}")],
            [ToolCall(id="b", name="search_documents", arguments='{"query": "hallucination"}')],
            [ToolCall(id="c", name="fact_check", arguments='{"draft": "Grounding helps [paper.pdf#3]"}')],
            [ToolCall(id="d", name="finish", arguments='{"answer": "## Summary\\nGrounding helps [paper.pdf#3]"}')],
        ]
        return LLMResponse(message=Message(role="assistant", tool_calls=script[min(n, 3)]))


async def test_research_agent_end_to_end(tmp_path):
    agent = build_research_agent(SimpleNamespace(), FakeMemory(), FakeRepo(), llm=RoleLLM())
    svc = AgentRunService(tmp_path / "runs.db", agent)
    st = await svc.runtime.run(agent, "Does retrieval reduce hallucination?")
    assert st.status.value == "completed" and "[paper.pdf#3]" in st.answer
    child = [r for r in svc.runtime.store.runs() if r["parent_run_id"] == st.run_id]
    assert len(child) == 1 and child[0]["status"] == "completed"


async def test_service_recovers_interrupted_runs(tmp_path):
    agent = build_research_agent(SimpleNamespace(), FakeMemory(), FakeRepo(), llm=RoleLLM())
    svc = AgentRunService(tmp_path / "runs.db", agent)
    # simulate a server that died right after starting a run
    svc.runtime.store.append(Event(run_id="run_dead", type="run_started",
                                   data={"task": "q", "agent": agent.name, "system_prompt": "x"}))
    assert svc.recover() == ["run_dead"]
    for _ in range(100):
        if svc.runtime.load("run_dead").terminal:
            break
        await asyncio.sleep(0.02)
    assert svc.runtime.load("run_dead").status.value == "completed"


async def test_fact_check_sends_the_draft_not_an_instruction(tmp_path):
    agent = build_research_agent(SimpleNamespace(), FakeMemory(), FakeRepo(), llm=RoleLLM())
    svc = AgentRunService(tmp_path / "runs.db", agent)
    st = await svc.runtime.run(agent, "q")
    child = next(r for r in svc.runtime.store.runs() if r["parent_run_id"] == st.run_id)
    assert child["task"].startswith("Verify every cited claim") and "Grounding helps [paper.pdf#3]" in child["task"]
