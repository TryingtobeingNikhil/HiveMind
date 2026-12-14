"""
Loop detection.

The most common way an agent wastes money: calling the same tool with the same
arguments, getting the same result, and trying again forever. Models do this
when an observation doesn't contain what they expected and they have no better
idea.

We fingerprint (tool, normalised args, result) and track two signals:

  1. exact repeats: the identical call producing the identical observation.
     Re-asking a question you already have the answer to is never progress.
  2. a sliding window with no new information: the last N actions produced
     only observations we've already seen (catches A,B,A,B oscillation).

On the first trip we *nudge*: inject a message telling the model what it's
doing. Models usually recover from this. If it keeps going, we stop the run
with StopReason.STUCK rather than burning the remaining budget.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field


def _fp(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


def _norm_args(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw), sort_keys=True)
    except (json.JSONDecodeError, TypeError):
        return raw.strip()


@dataclass
class LoopGuard:
    max_repeats: int = 3  # same call + same result this many times -> trip
    window: int = 6  # last N observations all seen before -> trip
    max_nudges: int = 1  # after this many nudges, the next trip stops the run
    _calls: Counter[str] = field(default_factory=Counter)
    _seen_obs: set[str] = field(default_factory=set)
    _recent_novel: deque[bool] = field(default_factory=deque)
    nudges: int = 0

    def observe(self, name: str, args: str, output: str) -> str | None:
        """Record one action. Returns a reason string if the agent looks stuck."""
        call_fp = _fp(name, _norm_args(args), output)
        obs_fp = _fp(output)
        self._calls[call_fp] += 1
        novel = obs_fp not in self._seen_obs
        self._seen_obs.add(obs_fp)
        self._recent_novel.append(novel)
        if len(self._recent_novel) > self.window:
            self._recent_novel.popleft()

        if self._calls[call_fp] >= self.max_repeats:
            return f"called {name} with identical arguments {self._calls[call_fp]} times and got the same result each time"
        if len(self._recent_novel) == self.window and not any(self._recent_novel):
            return f"the last {self.window} actions produced no new information"
        return None

    def should_stop(self) -> bool:
        return self.nudges > self.max_nudges

    def nudge_message(self, reason: str) -> str:
        self.nudges += 1
        return (
            f"[runtime] Loop detected: you {reason}. Repeating it will not produce a different "
            "result. Change approach: use a different tool or arguments, re-read the task, "
            "or call finish() if you have enough information or cannot make progress."
        )
