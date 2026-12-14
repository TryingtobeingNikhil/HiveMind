"""
Event sourcing for agent runs.

The run's state is never stored directly. We store an append-only log of what
happened, and *derive* state by folding over it. Three things fall out of that
design for free:

  1. Crash recovery. Kill the process at any instant, fold the log, continue.
     There's no "save state" call to forget, and no half-written state blob.
  2. Exactly-once side effects. A side-effecting tool writes ``tool_started``
     (its intent) *before* running and ``tool_finished`` after. On resume, a
     started-but-not-finished call is detectably "in doubt", and the runtime
     can reconcile instead of blindly re-running it.
  3. Observability. The trace *is* the log. Nothing to keep in sync.

Event types (``Event.type``):

    run_started        task, agent, model, budget, parent_run_id
    model_responded    step, message, usage, cost, latency_ms, model
    model_failed       step, error, attempt, retryable
    tool_started       step, call_id, name, args, effect, idempotency_key
    tool_finished      step, call_id, result (ToolResult), child_usage?
    approval_requested call_id, name, args, reason
    approval_resolved  call_id, approved, note
    note               text, kind      (runtime -> model messages: nudges, warnings)
    plan_updated       plan
    context_compacted  summary, upto_step, usage
    run_resumed        recovered (list of call ids reconciled)
    cancel_requested   reason
    run_finished       status, stop_reason, answer
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field


class Event(BaseModel):
    run_id: str
    seq: int = 0  # assigned by the store, monotonic per run
    ts: float = Field(default_factory=time.time)
    type: str
    data: dict[str, Any] = Field(default_factory=dict)
