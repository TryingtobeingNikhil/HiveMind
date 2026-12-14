"""
A ready-made crew: a coordinator that delegates to a researcher, an executor
and a verifier. The verifier exists because "the agent said it's done" and
"it's done" are different claims. A separate agent, with no stake in the
executor's work and no write tools, checks the outcome independently.
"""

from __future__ import annotations

from hivemind.agent import Agent
from hivemind.env.workspace import list_files, read_file, search_files, shell, workspace_tools
from hivemind.llm.base import LLM
from hivemind.memory.store import MemoryStore
from hivemind.multiagent.team import Team
from hivemind.recovery.budget import Budget
from hivemind.tools.base import Effect, Tool
from hivemind.tools.permissions import Policy

RESEARCHER = """\
Researcher: investigates the workspace and answers questions with evidence. Read-only.
Read files, search, and report concrete findings with file paths and line numbers.
Never guess: if something isn't in the workspace, say so."""

EXECUTOR = """\
Executor: makes changes in the workspace (edit/write files, run commands) to complete a precise task.
Make the minimal change that satisfies the task, then check it works (e.g. run the relevant command).
Report exactly what you changed."""

VERIFIER = """\
Verifier: independently checks whether a task was actually completed. Cannot modify files.
Inspect the workspace and run read-only checks (tests, scripts, grep). Be skeptical; check the
real outcome, not the claim. End your answer with exactly one line:
VERDICT: PASS
or
VERDICT: FAIL - <what is wrong>"""

COORDINATOR = """\
You are the coordinator of a small team. You do not touch the workspace yourself; you delegate.
1. If you need facts about the workspace, delegate to the researcher (several questions can go in parallel).
2. Delegate the change to the executor with a precise, self-contained task.
3. ALWAYS delegate verification to the verifier, describing what "done" means.
4. If the verdict is FAIL, send the specific problem back to the executor, then verify again (max 2 rounds).
5. finish() with a short report: what was done and the final verdict. Never claim success the verifier did not confirm."""


def crew(llm: LLM, *, workspace, memory: MemoryStore | None = None, child_llm: LLM | None = None,
         memory_mode: str = "isolated", budget: Budget | None = None, extra_tools: list[Tool] | None = None,
         services: dict | None = None) -> Agent:
    """``extra_tools`` go to the executor; the read-only ones also go to researcher and verifier."""
    child_llm = child_llm or llm
    extra = list(extra_tools or [])
    extra_ro = [t for t in extra if t.effect == Effect.READ]
    services = {"workspace": workspace, **(services or {})}
    researcher = Agent("researcher", child_llm, RESEARCHER, tools=[list_files, read_file, search_files, *extra_ro],
                       planning="none", budget=Budget(max_steps=15), services=services)
    executor = Agent("executor", child_llm, EXECUTOR, tools=workspace_tools() + extra, planning="incremental",
                     budget=Budget(max_steps=25), policy=Policy.permissive(), services=services)
    verifier = Agent("verifier", child_llm, VERIFIER, tools=[list_files, read_file, search_files, shell, *extra_ro],
                     planning="none", budget=Budget(max_steps=15), policy=Policy.permissive(), services=services)
    team = Team("crew", {"researcher": researcher, "executor": executor, "verifier": verifier},
                memory=memory, memory_mode=memory_mode)  # type: ignore[arg-type]
    return Agent("coordinator", llm, COORDINATOR, tools=[team.delegate_tool()], planning="incremental",
                 budget=budget or Budget(max_steps=20, max_cost_usd=3.0), policy=Policy.permissive(),
                 services=services)
