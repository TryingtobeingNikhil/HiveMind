"""
Core value types shared by every layer of the runtime.

These are deliberately plain pydantic models with no behaviour. Everything that
crosses a boundary (model <-> runtime, runtime <-> tools, runtime <-> store) is
one of these, so every boundary is serialisable and therefore replayable.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


# ── Messages ──────────────────────────────────────────────────────────────────


class ToolCall(BaseModel):
    """A tool invocation requested by the model.

    ``arguments`` is kept as the *raw string* the model produced. Parsing is the
    tool executor's job, because parsing is where models fail most often and we
    want that failure to become an observation, not an exception.
    """

    id: str
    name: str
    arguments: str = "{}"


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None  # set on role="tool"
    name: str | None = None  # tool name on role="tool"

    @classmethod
    def system(cls, text: str) -> "Message":
        return cls(role="system", content=text)

    @classmethod
    def user(cls, text: str) -> "Message":
        return cls(role="user", content=text)

    @classmethod
    def tool(cls, call_id: str, name: str, content: str) -> "Message":
        return cls(role="tool", tool_call_id=call_id, name=name, content=content)


class ToolSpec(BaseModel):
    """What the model sees: name, description, JSON schema."""

    name: str
    description: str
    parameters: dict[str, Any]


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


class LLMResponse(BaseModel):
    message: Message
    usage: Usage = Field(default_factory=Usage)
    model: str = "unknown"
    latency_ms: float = 0.0
    finish_reason: str | None = None


# ── Tool results ──────────────────────────────────────────────────────────────


class ToolStatus(str, Enum):
    OK = "ok"
    ERROR = "error"  # tool ran and failed
    INVALID = "invalid"  # bad name / bad arguments; tool never ran
    DENIED = "denied"  # permission policy said no
    TIMEOUT = "timeout"
    IN_DOUBT = "in_doubt"  # crashed mid side-effect; outcome unknown


class ToolResult(BaseModel):
    call_id: str
    name: str
    status: ToolStatus
    output: str
    retryable: bool = False
    duration_ms: float = 0.0
    attempts: int = 1
    replayed: bool = False  # served from the idempotency ledger, not re-executed

    def to_observation(self) -> str:
        if self.status == ToolStatus.OK:
            return self.output
        hint = " (this may succeed if retried)" if self.retryable else ""
        return f"[{self.status.value.upper()}] {self.output}{hint}"


# ── Run lifecycle ─────────────────────────────────────────────────────────────


class RunStatus(str, Enum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"  # a limit tripped: budget, steps, loop guard


class StopReason(str, Enum):
    FINISHED = "finished"  # model called finish() / answered
    MAX_STEPS = "max_steps"
    TOKEN_BUDGET = "token_budget"
    COST_BUDGET = "cost_budget"
    WALL_CLOCK = "wall_clock"
    STUCK = "stuck"  # loop guard tripped
    MODEL_ERROR = "model_error"  # provider failed after all retries
    CANCELLED = "cancelled"
