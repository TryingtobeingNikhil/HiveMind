"""
Multi-agent: delegation as a tool.

There's no separate "multi-agent framework" here. A child agent is just another
run in the same event store, started by a tool call. That one decision answers
most of the hard questions:

  message passing     the task goes in as the child's prompt, the answer comes
                      back as the tool observation. Nothing else is shared
                      implicitly; context isolation is the default.
  shared memory       opt-in: point agents at the same MemoryStore namespace.
  parallelism         several ``delegate`` calls in one turn run concurrently
                      (delegate is parallel-safe; children have their own logs).
  crash safety        the child's run id is derived from the parent's call id
                      (``<parent>.<call_id>``), so re-invoking delegate after a
                      crash *resumes* the child instead of starting a duplicate.
  failure propagation a child that fails or gets stopped becomes a tool error in
                      the parent, with its partial answer, and the parent decides:
                      retry with better instructions, reassign, or give up.
  observability       child traces nest under the parent's tool span.
  cost                child token usage and cost roll up into the parent's totals.

Why not start with multi-agent? Because every problem above is a single-agent
problem first. Delegation multiplies failure modes; it doesn't fix them.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Literal

from pydantic import Field, create_model

from hivemind.agent import Agent
from hivemind.memory.store import MemoryStore
from hivemind.tools.base import Effect, Tool, ToolContext, ToolError
from hivemind.types import RunStatus


class Team:
    def __init__(
        self,
        name: str,
        members: dict[str, Agent],
        *,
        memory: MemoryStore | None = None,
        memory_mode: Literal["shared", "isolated"] = "isolated",
    ) -> None:
        self.name = name
        self.members: dict[str, Agent] = {}
        for key, a in members.items():
            if memory is not None:
                ns = name if memory_mode == "shared" else f"{name}/{key}"
                a = replace(a, memory=memory, memory_namespace=ns)
            self.members[key] = a

    def descriptions(self) -> str:
        return "\n".join(f"- {k}: {a.instructions.strip().splitlines()[0][:160]}" for k, a in self.members.items())

    def role_tool(self, member: str, *, name: str, description: str, param: str, param_description: str,
                  framing: str) -> Tool:
        """A delegation tool with a fixed role and a single typed input.

        Free-form ``delegate(agent, task)`` lets the caller send *anything*, and models do send the
        wrong thing (observed: a researcher asked its fact-checker to *write* the report instead of
        passing the draft to check). A dedicated ``fact_check(draft)`` tool makes the right call the
        only call the schema allows. ``framing`` is formatted with ``{<param>}``.
        """
        inner = self.delegate_tool().fn

        async def fn(ctx: ToolContext, **kw: str) -> str:
            return await inner(agent=member, task=framing.format(**kw), ctx=ctx)

        args = create_model(f"{name}_args", **{param: (str, Field(description=param_description))})
        return Tool(name=name, description=description, fn=fn, args_model=args, effect=Effect.WRITE,
                    idempotent=True, parallel_safe=True, timeout=1800, max_output_chars=12_000, wants_ctx=True)

    def delegate_tool(self) -> Tool:
        names = tuple(self.members)
        team = self

        async def delegate(agent: str, task: str, ctx: ToolContext) -> str:
            if agent not in team.members:
                raise ToolError(f"unknown agent '{agent}'. Team: {', '.join(names)}")
            runtime = ctx.get("runtime")
            child_id = f"{ctx.run_id}.{ctx.call_id}"
            child = await runtime.run(team.members[agent], task, run_id=child_id, parent_run_id=ctx.run_id)
            ctx.report.update(
                child_run_id=child_id,
                child_usage=child.usage.model_dump(),
                child_cost=child.cost_usd,
            )
            if child.status == RunStatus.COMPLETED:
                return f"[{agent} finished in {child.step} steps]\n{child.answer}"
            if child.status == RunStatus.AWAITING_APPROVAL:
                raise ToolError(f"{agent} is waiting for human approval in run {child_id}; it cannot continue yet")
            partial = f" Partial answer: {child.answer}" if child.answer else ""
            reason = child.stop_reason.value if child.stop_reason else "unknown"
            raise ToolError(f"{agent} did not complete ({child.status.value}: {reason}).{partial}")

        args = create_model(
            "delegate_args",
            agent=(Literal[names], Field(description="Which team member should do this.")),  # type: ignore[valid-type]
            task=(str, Field(description="A complete, self-contained task. The member sees ONLY this text, "
                                         "not your conversation, so include every detail they need.")),
        )
        return Tool(
            name="delegate",
            description=(
                "Hand a self-contained sub-task to a team member and get their final answer back. "
                "Several delegate calls in one turn run in parallel.\nTeam:\n" + self.descriptions()
            ),
            fn=delegate,
            args_model=args,
            effect=Effect.WRITE,
            idempotent=True,  # deterministic child run id: re-invoking resumes, never duplicates
            parallel_safe=True,
            timeout=1800,
            max_output_chars=12_000,
            wants_ctx=True,
        )


def _first_line(s: str) -> str:  # pragma: no cover
    return json.dumps(s.splitlines()[0] if s else "")
