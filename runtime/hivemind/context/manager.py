"""
Context management: deciding what the model sees on each step.

The event log keeps *everything*. The context window is a curated *view* of it,
rebuilt every step. Separating the two is the key idea: compression can be
aggressive because nothing is actually deleted; the agent can page any old
tool output back in with ``read_artifact``.

The view, top to bottom:

    system       instructions + tool rules + relevant long-term memories
    user         the original task                      (pinned: never pruned)
    user         summary of compacted earlier turns     (if any)
    ...          recent turns, verbatim; older turns with big tool outputs elided
    user         [runtime] current plan, budget, task reminder  (pinned at the END)

Why pin things at both ends: "Lost in the Middle" (Liu et al., 2023) shows
models use information at the start and end of a long context far better than
the middle. The task goes first, the live state goes last, and the bulky,
least-important material ends up in the middle.

Three escalating strategies, cheapest first:
  1. elide old tool outputs (free, lossless thanks to read_artifact)
  2. compact: summarise old turns with an LLM call (costs tokens, lossy)
  3. never: drop the task or split an assistant tool-call from its results.
     Providers reject orphaned tool messages, so pruning is always by *turn*.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from hivemind.context.tokens import count_messages
from hivemind.state.run import RunState
from hivemind.types import Message, Usage


@dataclass
class ContextConfig:
    max_tokens: int = 24_000  # target prompt budget
    keep_recent_turns: int = 6  # always verbatim
    elide_after_chars: int = 1_200  # older tool outputs above this get previewed
    preview_chars: int = 300
    compact_at: float = 0.75  # compact when the view exceeds this fraction of max_tokens
    pin_state: bool = True


def split_turns(messages: list[Message], start: int = 1) -> list[tuple[int, int]]:
    """[(begin, end)) index ranges of turns in ``messages[start:]``.

    A turn = one assistant message + the tool results and runtime notes after it.
    """
    out: list[tuple[int, int]] = []
    begin = None
    for i in range(start, len(messages)):
        if messages[i].role == "assistant":
            if begin is not None:
                out.append((begin, i))
            begin = i
        elif begin is None:
            begin = i  # notes before the first assistant turn
    if begin is not None:
        out.append((begin, len(messages)))
    return out


def render_plan(plan: list[dict[str, Any]] | None) -> str:
    if not plan:
        return "(no plan yet)"
    marks = {"done": "x", "in_progress": ">", "failed": "!", "skipped": "-", "pending": " "}
    return "\n".join(
        f"  [{marks.get(s.get('status', 'pending'), ' ')}] {s.get('id')}. {s.get('description')}"
        + (f"  ({s['note']})" if s.get("note") else "")
        for s in plan
    )


COMPACT_PROMPT = """\
You are compressing the working history of an AI agent so it can keep working \
with a smaller context. The agent will see ONLY your summary in place of these turns.

Write a dense summary with these sections:
FACTS: concrete findings, values, file paths, identifiers the agent learned.
ACTIONS: what was done and its outcome, especially any changes made to files or external systems.
FAILED: approaches that did not work and why (so they are not retried).
OPEN: what remains unresolved.

Preserve exact values (numbers, names, paths). Do not invent anything.

{previous}History to compress:
{history}
"""


class ContextManager:
    def __init__(self, config: ContextConfig | None = None) -> None:
        self.config = config or ContextConfig()

    # ── view ──
    def build(
        self,
        state: RunState,
        system_prompt: str,
        *,
        budget_line: str | None = None,
    ) -> list[Message]:
        cfg = self.config
        msgs = state.messages
        out = [Message.system(system_prompt), msgs[0]]

        start = 1
        if state.compaction:
            start = state.compaction["upto_index"]
            out.append(
                Message.user(
                    "[runtime] Summary of your earlier work (older turns were compacted; "
                    "use read_artifact to see any old tool output in full):\n"
                    + state.compaction["summary"]
                )
            )

        turns = split_turns(msgs, start)
        recent_from = max(0, len(turns) - cfg.keep_recent_turns)
        for ti, (b, e) in enumerate(turns):
            old = ti < recent_from
            for m in msgs[b:e]:
                if old and m.role == "tool" and len(m.content or "") > cfg.elide_after_chars:
                    c = m.content or ""
                    m = m.model_copy(
                        update={
                            "content": c[: cfg.preview_chars]
                            + f"\n... [{len(c) - cfg.preview_chars} chars elided from context; "
                            f"read_artifact(call_id='{m.tool_call_id}') returns the full output]"
                        }
                    )
                out.append(m)

        if cfg.pin_state:
            tail = []
            if state.plan:
                tail.append("Current plan:\n" + render_plan(state.plan))
            if budget_line:
                tail.append(budget_line)
            if state.step >= 4:
                # restate the goal at the end, where it's most likely to be used
                task = state.task if len(state.task) < 600 else state.task[:600] + "..."
                tail.append(f"Reminder, your task: {task}")
            if tail and msgs[-1].role != "assistant":
                out.append(Message.user("[runtime state]\n" + "\n\n".join(tail)))
        return out

    def needs_compaction(self, view: list[Message]) -> bool:
        return count_messages(view) > self.config.max_tokens * self.config.compact_at

    # ── compaction ──
    def compaction_cut(self, state: RunState) -> int | None:
        """Message index to compact up to (a turn boundary), or None if nothing to do."""
        start = state.compaction["upto_index"] if state.compaction else 1
        turns = split_turns(state.messages, start)
        keep = self.config.keep_recent_turns
        if len(turns) <= keep:
            # still over budget with only recent turns: compact all but the last 2
            keep = 2
        if len(turns) <= keep:
            return None
        return turns[len(turns) - keep][0]

    def compaction_request(self, state: RunState, upto: int) -> list[Message]:
        start = state.compaction["upto_index"] if state.compaction else 1
        lines = []
        for m in state.messages[start:upto]:
            if m.role == "assistant":
                if m.content:
                    lines.append(f"ASSISTANT: {m.content}")
                for c in m.tool_calls:
                    lines.append(f"CALL {c.name}({c.arguments[:500]})")
            elif m.role == "tool":
                lines.append(f"RESULT[{m.name}]: {(m.content or '')[:2500]}")
            else:
                lines.append(f"NOTE: {(m.content or '')[:500]}")
        previous = (
            f"Summary of even earlier work (merge it into yours):\n{state.compaction['summary']}\n\n"
            if state.compaction
            else ""
        )
        return [
            Message.system("You summarise agent work histories precisely."),
            Message.user(
                f"The agent's task: {state.task}\n\n"
                + COMPACT_PROMPT.format(previous=previous, history="\n".join(lines))
            ),
        ]

    @staticmethod
    def event_data(summary: str, upto: int, usage: Usage, cost: float) -> dict[str, Any]:
        return {"summary": summary, "upto_index": upto, "usage": json.loads(usage.model_dump_json()), "cost": cost}
