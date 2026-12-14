"""
Execution limits: the "know when to stop" part.

An agent loop has no natural termination. Every run carries hard ceilings on
steps, tokens, dollars and wall-clock time, checked before every model call.
Wall-clock is measured across resumes using the *active* time recorded in the
event log, so a run paused for approval overnight isn't killed for it.
"""

from __future__ import annotations

from dataclasses import dataclass

from hivemind.types import StopReason


@dataclass
class Budget:
    max_steps: int = 30
    max_tokens: int = 400_000
    max_cost_usd: float = 2.0
    max_seconds: float = 900.0

    def check(self, *, steps: int, tokens: int, cost: float, seconds: float) -> StopReason | None:
        if steps >= self.max_steps:
            return StopReason.MAX_STEPS
        if tokens >= self.max_tokens:
            return StopReason.TOKEN_BUDGET
        if cost >= self.max_cost_usd:
            return StopReason.COST_BUDGET
        if seconds >= self.max_seconds:
            return StopReason.WALL_CLOCK
        return None

    def remaining_note(self, *, steps: int) -> str | None:
        """Warn the model when it's running out of steps so it can wrap up."""
        left = self.max_steps - steps
        if left == 3:
            return f"[runtime] {left} steps remain. Prioritise finishing: call finish() with your best answer soon."
        return None
