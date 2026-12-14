from __future__ import annotations

import os
from typing import Any

from hivemind import Agent, Budget, Policy, ToolContext, ToolError, tool
from hivemind.llm import OpenAICompatLLM, from_spec
from hivemind.multiagent import Team

RESEARCHER = """\
You are HiveMind, a deep-research agent. You answer questions using ONLY the user's document collection.

Method:
1. list_documents to see what the collection contains.
2. Plan sub-questions with update_plan.
3. For each sub-question, call search_documents. If results are weak, rephrase (synonyms, narrower or broader
   terms) instead of giving up after one query. Several searches can go in one turn.
4. Draft a structured report in markdown: Executive summary, one section per sub-question, and a final
   "Gaps & limitations" section. Cite every factual claim inline as [filename#chunk_index].
5. Call fact_check(draft=<your complete draft>). If it reports unsupported claims, fix or remove them
   (search again if needed).
6. finish(answer=<final report>).

Never state a fact you did not find in a search result. If the collection doesn't cover something, say so in
Gaps & limitations rather than filling it from general knowledge."""

CHECKER = """\
Fact checker: verifies a research draft against the document collection. You did not write it; be skeptical.
For each cited claim, search the documents and confirm the cited source actually supports it.
Return a list of problems (claim → why unsupported / wrong citation) and end with exactly one line:
VERDICT: PASS   or   VERDICT: FAIL - <n> unsupported claims"""


@tool
async def search_documents(query: str, ctx: ToolContext, top_k: int = 6) -> str:
    """Semantic search over the user's uploaded documents (vector search + reranking).

    Args:
        query: What to look for. Rephrase and retry if results are weak.
        top_k: Number of chunks to return (max 12).
    """
    memory = ctx.get("memory_service")
    try:
        chunks = await memory.retrieve(query=query, top_k=min(top_k, 12), score_threshold=0.2)
    except Exception as e:  # noqa: BLE001
        raise ToolError(f"retrieval failed: {e}", retryable=True) from e
    if not chunks:
        return "No matching passages. Try different wording, or the collection may not cover this."
    out = []
    for c in chunks:
        out.append(f"[{c.filename}#{c.chunk_index}] (score {c.retrieval_score:.2f})\n{c.content.strip()}")
    return "\n\n---\n\n".join(out)


@tool
async def list_documents(ctx: ToolContext) -> str:
    """List the documents in the collection (filename and status)."""
    repo = ctx.get("doc_repository")
    docs = await repo.list_all(limit=200)
    if not docs:
        return "The collection is empty. Ask the user to upload documents."
    return "\n".join(f"- {d.filename} ({d.status.value if hasattr(d.status, 'value') else d.status})" for d in docs)


def llm_from_settings(settings: Any):  # type: ignore[no-untyped-def]
    """AGENT_MODEL (e.g. openai:gpt-4.1-mini) wins; otherwise reuse the app's provider settings.
    The agent needs native tool calling, which both Groq and Ollama's /v1 endpoint support."""
    spec = os.environ.get("AGENT_MODEL")
    if spec:
        return from_spec(spec)
    if settings.llm_provider == "groq":
        model = os.environ.get("AGENT_GROQ_MODEL", "llama-3.3-70b-versatile")
        return OpenAICompatLLM(model, provider="groq", api_key=settings.groq_api_key, timeout=settings.groq_timeout)
    return OpenAICompatLLM(settings.ollama_model, provider="ollama",
                           base_url=settings.ollama_base_url.rstrip("/") + "/v1", timeout=settings.ollama_timeout)


def build_research_agent(settings: Any, memory_service: Any, doc_repository: Any, llm: Any = None) -> Agent:
    llm = llm or llm_from_settings(settings)
    services = {"memory_service": memory_service, "doc_repository": doc_repository}
    checker = Agent("fact_checker", llm, CHECKER, tools=[search_documents], planning="none",
                    budget=Budget(max_steps=14), policy=Policy.read_only(), services=services)
    team = Team("hivemind", {"fact_checker": checker})
    return Agent(
        "hivemind-researcher", llm, RESEARCHER,
        tools=[list_documents, search_documents, team.role_tool(
            "fact_checker", name="fact_check", param="draft",
            description="Have an independent fact-checker verify every cited claim in your draft report.",
            param_description="The COMPLETE draft report text, with its [filename#chunk] citations.",
            framing="Verify every cited claim in this draft against the document collection.\n\n"
                    "--- DRAFT ---\n{draft}",
        )],
        planning="incremental",
        budget=Budget(max_steps=int(os.environ.get("AGENT_MAX_STEPS", 30)),
                      max_cost_usd=float(os.environ.get("AGENT_MAX_COST_USD", 1.0))),
        policy=Policy.permissive(),
        services=services,
    )
