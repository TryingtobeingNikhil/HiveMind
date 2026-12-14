"""
An Agent is pure configuration: which model, which tools, which limits.

It holds no run state. The same Agent object can drive a thousand concurrent
runs, and a run can be resumed by a *different* process that constructs an
equivalent Agent, because everything about the run lives in the event log.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hivemind.context.manager import ContextConfig
from hivemind.llm.base import LLM
from hivemind.memory.store import MemoryStore
from hivemind.planning.plan import Strategy
from hivemind.recovery.budget import Budget
from hivemind.recovery.retry import RetryPolicy
from hivemind.tools.base import Tool
from hivemind.tools.permissions import Policy

DEFAULT_INSTRUCTIONS = "You are a capable, careful autonomous agent. Complete the user's task."


@dataclass
class Agent:
    name: str
    llm: LLM
    instructions: str = DEFAULT_INSTRUCTIONS
    tools: list[Tool] = field(default_factory=list)
    policy: Policy = field(default_factory=Policy)
    budget: Budget = field(default_factory=Budget)
    context: ContextConfig = field(default_factory=ContextConfig)
    planning: Strategy = "incremental"
    llm_retry: RetryPolicy = field(default_factory=RetryPolicy)
    tool_retry: RetryPolicy = field(default_factory=lambda: RetryPolicy(max_attempts=3, base_delay=0.2, max_delay=2.0))
    loop_guard: dict[str, Any] = field(default_factory=dict)  # LoopGuard kwargs
    require_finish: bool = False  # if True, plain-text replies get nudged toward finish()

    # long-term memory (optional)
    memory: MemoryStore | None = None
    memory_namespace: str | None = None  # default: agent name. Teams set a shared one.
    auto_recall: int = 3  # inject up to N memories at run start...
    recall_threshold: float = 1.5  # ...but only ones scoring above this (BM25)

    # anything tools need: a Workspace, an API client, a Team...
    services: dict[str, Any] = field(default_factory=dict)
