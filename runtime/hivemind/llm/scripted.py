"""
Deterministic stand-ins for a real model.

Why this matters: you cannot test failure recovery against a real model,
because you can't make GPT do the same wrong thing twice on demand. A scripted
model lets the test suite assert exact runtime behaviour (e.g. "after a crash at
step 3 the file is written exactly once") without network or API keys.

ScriptedLLM picks its next move from the *conversation*, not an internal
counter: step N is chosen by counting assistant turns already present. That
makes it stateless like a real provider, so a run that crashes and resumes in
a brand-new process gets the same script position.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Sequence
from typing import Any, Union

from hivemind.types import LLMResponse, Message, ToolCall, ToolSpec, Usage

Step = Union[Message, Exception, Callable[[list[Message]], Union[Message, Exception]]]


def say(text: str) -> Message:
    """A final text answer."""
    return Message(role="assistant", content=text)


def call(name: str, _id: str | None = None, _raw: str | None = None, **args: Any) -> Message:
    """A single tool call. ``_raw`` lets you inject broken JSON on purpose."""
    return Message(
        role="assistant",
        tool_calls=[
            ToolCall(
                id=_id or f"call_{uuid.uuid4().hex[:8]}",
                name=name,
                arguments=_raw if _raw is not None else json.dumps(args),
            )
        ],
    )


def calls(*msgs: Message) -> Message:
    """Several tool calls in one assistant turn (parallel tool calling)."""
    out: list[ToolCall] = []
    for m in msgs:
        out.extend(m.tool_calls)
    return Message(role="assistant", tool_calls=out)


def _estimate(text: str) -> int:
    return max(1, len(text) // 4)


class ScriptedLLM:
    name = "scripted"

    def __init__(self, steps: Sequence[Step], *, repeat_last: bool = False) -> None:
        self.steps = list(steps)
        self.repeat_last = repeat_last
        self.calls_made = 0

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        self.calls_made += 1
        idx = sum(1 for m in messages if m.role == "assistant")
        if idx >= len(self.steps):
            if not self.repeat_last:
                return LLMResponse(message=say("(script exhausted)"), model=self.name)
            idx = len(self.steps) - 1
        step = self.steps[idx]
        if callable(step) and not isinstance(step, (Message, Exception)):
            step = step(messages)
        if isinstance(step, Exception):
            raise step
        # deep copy so tool-call ids aren't shared between replays
        msg = step.model_copy(deep=True)
        prompt = sum(_estimate(m.content or "") for m in messages)
        completion = _estimate((msg.content or "") + "".join(c.arguments for c in msg.tool_calls))
        return LLMResponse(
            message=msg,
            usage=Usage(prompt_tokens=prompt, completion_tokens=completion),
            model=self.name,
        )


class FlakyLLM:
    """Wraps any LLM and injects failures on chosen call numbers (1-based).

    >>> FlakyLLM(real, failures={1: ProviderTimeout("boom"), 3: RateLimited("slow down")})
    """

    def __init__(self, inner: Any, failures: dict[int, Exception]) -> None:
        self.inner = inner
        self.name = f"flaky({inner.name})"
        self.failures = dict(failures)
        self.n = 0

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        self.n += 1
        if self.n in self.failures:
            raise self.failures[self.n]
        return await self.inner.complete(messages, tools)
