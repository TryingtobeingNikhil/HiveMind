"""
Planning and task decomposition.

Two strategies, selectable per agent, because the trade-off is the point:

  upfront      One planning call before acting. The plan is visible from step 1
               and the agent works through it. Cheap and coherent when the task
               is predictable; brittle when early observations change everything
               (the plan is confidently wrong and the agent follows it anyway).

  incremental  No upfront call. The agent owns an ``update_plan`` tool and is told
               to write a plan when the task needs one and revise it as it learns,
               especially after failures. Adapts better; costs extra steps and
               sometimes the agent skips planning when it shouldn't.

  none         Pure ReAct. The baseline every plan strategy should beat.

The eval suite runs all three on the same tasks (see ``hivemind eval --ablate planning``).

Either way the plan lives in the event log (``plan_updated``) and is pinned at
the end of the context by the ContextManager, so it survives compaction.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field

from hivemind.context.manager import render_plan
from hivemind.tools.base import Effect, tool

Strategy = Literal["none", "upfront", "incremental"]


class PlanStep(BaseModel):
    id: int
    description: str
    status: Literal["pending", "in_progress", "done", "failed", "skipped"] = "pending"
    note: str | None = None


@tool(effect=Effect.READ, name="update_plan")
def update_plan(steps: list[PlanStep]) -> str:
    """Create or replace your plan. Send the FULL list every time (it replaces the old one).
    Mark one step in_progress while you work on it; mark steps done/failed as you go;
    add, remove or reorder steps when you learn something that changes the approach.

    Args:
        steps: Ordered plan steps with id, description, status and an optional short note.
    """
    if not steps:
        return "Plan cleared."
    active = [s for s in steps if s.status == "in_progress"]
    warn = "\nWarning: more than one step is in_progress." if len(active) > 1 else ""
    return "Plan updated:\n" + render_plan([s.model_dump() for s in steps]) + warn


INCREMENTAL_GUIDANCE = """\
Planning: for any task that needs more than ~3 actions, call update_plan early with a short \
step list, keep it current as you work (one step in_progress at a time), and REVISE it when a \
step fails or you learn something that changes the approach. Don't plan trivial tasks."""

UPFRONT_PROMPT = """\
Break this task into a short ordered plan of concrete steps (3-8 steps) that an agent with \
these tools can execute: {tools}.

Task: {task}

Reply with ONLY a JSON array of strings, one per step. No prose."""


def parse_plan(text: str) -> list[dict]:
    """Best-effort: JSON array of strings, else numbered/bulleted lines."""
    text = (text or "").strip()
    m = re.search(r"\[.*\]", text, re.S)
    items: list[str] = []
    if m:
        try:
            raw = json.loads(m.group(0))
            items = [s if isinstance(s, str) else s.get("description", str(s)) for s in raw]
        except (json.JSONDecodeError, AttributeError):
            items = []
    if not items:
        items = [
            re.sub(r"^\s*(?:\d+[.)]|[-*])\s*", "", ln).strip()
            for ln in text.splitlines()
            if ln.strip()
        ]
    return [PlanStep(id=i + 1, description=s).model_dump() for i, s in enumerate(items[:12]) if s]
