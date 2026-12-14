"""
RunState = fold(events).

This is the only place that knows how to turn the log into "where are we".
It's a pure function: same events in, same state out. The runtime never
mutates a RunState; it appends an event and re-applies it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hivemind.state.events import Event
from hivemind.types import Message, RunStatus, StopReason, ToolCall, ToolResult, Usage


@dataclass
class RunState:
    run_id: str
    task: str = ""
    agent: str = ""
    parent_run_id: str | None = None
    system_prompt: str = ""
    status: RunStatus = RunStatus.RUNNING
    stop_reason: StopReason | None = None
    answer: str | None = None

    messages: list[Message] = field(default_factory=list)  # full history, no system prompt
    step: int = 0  # model turns completed
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    active_seconds: float = 0.0
    _seg_start: float | None = None
    _last_ts: float | None = None

    # tool-call bookkeeping: the idempotency ledger
    requested: dict[str, ToolCall] = field(default_factory=dict)  # from the last model turn
    started: dict[str, dict[str, Any]] = field(default_factory=dict)
    finished: dict[str, ToolResult] = field(default_factory=dict)

    awaiting_approval: dict[str, dict[str, Any]] = field(default_factory=dict)
    approvals: dict[str, bool] = field(default_factory=dict)

    plan: list[dict[str, Any]] | None = None
    compaction: dict[str, Any] | None = None  # latest {summary, upto_index}
    cancel_requested: bool = False

    # counters for metrics / evals
    model_failures: int = 0
    tool_counts: dict[str, int] = field(default_factory=dict)  # status -> count
    nudges: int = 0
    recovered_calls: list[str] = field(default_factory=list)

    # ── derived ──
    @property
    def pending_calls(self) -> list[ToolCall]:
        """Calls the model asked for that have no recorded result yet, in order."""
        return [c for cid, c in self.requested.items() if cid not in self.finished]

    @property
    def in_doubt(self) -> list[str]:
        """Started but never finished: the process died mid-execution."""
        return [cid for cid in self.started if cid not in self.finished]

    @property
    def terminal(self) -> bool:
        return self.status in (RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.STOPPED)

    # ── fold ──
    def apply(self, e: Event) -> None:
        # active time: sum gaps between consecutive events, except across a
        # resume (that gap is downtime or a human thinking, not agent time)
        if self._last_ts is not None and e.type != "run_resumed":
            self.active_seconds += max(0.0, e.ts - self._last_ts)
        self._last_ts = e.ts
        d = e.data
        t = e.type

        if t == "run_started":
            self.task = d["task"]
            self.agent = d.get("agent", "")
            self.parent_run_id = d.get("parent_run_id")
            self.system_prompt = d.get("system_prompt", "")
            self.messages.append(Message.user(d["task"]))

        elif t == "model_responded":
            msg = Message.model_validate(d["message"])
            self.messages.append(msg)
            self.step = d["step"]
            self.usage = self.usage + Usage.model_validate(d.get("usage", {}))
            self.cost_usd += d.get("cost", 0.0)
            self.requested = {c.id: c for c in msg.tool_calls}

        elif t == "model_failed":
            self.model_failures += 1

        elif t == "tool_started":
            self.started[d["call_id"]] = d

        elif t == "tool_finished":
            r = ToolResult.model_validate(d["result"])
            self.finished[r.call_id] = r
            self.tool_counts[r.status.value] = self.tool_counts.get(r.status.value, 0) + 1
            self.messages.append(Message.tool(r.call_id, r.name, r.to_observation()))
            if "child_usage" in d:
                self.usage = self.usage + Usage.model_validate(d["child_usage"])
                self.cost_usd += d.get("child_cost", 0.0)
            self.awaiting_approval.pop(r.call_id, None)

        elif t == "approval_requested":
            self.awaiting_approval[d["call_id"]] = d
            self.status = RunStatus.AWAITING_APPROVAL

        elif t == "approval_resolved":
            self.approvals[d["call_id"]] = bool(d["approved"])

        elif t == "note":
            # Sent as a user message: the most portable way to give a model
            # mid-run instructions (mid-conversation system messages aren't
            # supported everywhere).
            self.messages.append(Message.user(d["text"]))
            if d.get("kind") == "loop_nudge":
                self.nudges += 1

        elif t == "plan_updated":
            self.plan = d["plan"]
            self.usage = self.usage + Usage.model_validate(d.get("usage", {}))
            self.cost_usd += d.get("cost", 0.0)

        elif t == "context_compacted":
            self.compaction = d
            self.usage = self.usage + Usage.model_validate(d.get("usage", {}))
            self.cost_usd += d.get("cost", 0.0)

        elif t == "run_resumed":
            self.status = RunStatus.RUNNING
            self.recovered_calls.extend(d.get("recovered", []))

        elif t == "cancel_requested":
            self.cancel_requested = True

        elif t == "run_finished":
            self.status = RunStatus(d["status"])
            self.stop_reason = StopReason(d["stop_reason"]) if d.get("stop_reason") else None
            self.answer = d.get("answer")

    @classmethod
    def fold(cls, run_id: str, events: list[Event]) -> "RunState":
        s = cls(run_id=run_id)
        for e in events:
            s.apply(e)
        return s

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "agent": self.agent,
            "status": self.status.value,
            "stop_reason": self.stop_reason.value if self.stop_reason else None,
            "steps": self.step,
            "tokens": self.usage.total,
            "cost_usd": round(self.cost_usd, 5),
            "active_seconds": round(self.active_seconds, 2),
            "tool_calls": dict(self.tool_counts),
            "model_failures": self.model_failures,
            "loop_nudges": self.nudges,
            "recovered_calls": len(self.recovered_calls),
        }
