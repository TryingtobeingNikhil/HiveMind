"""
The model interface.

The runtime only needs one thing from a model: given messages and tool specs,
return the next assistant message. Everything else (streaming, logprobs, ...)
is out of scope on purpose.

Errors are *classified* here, at the edge, because the retry layer has to make a
decision the provider can't: is this worth trying again?
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from hivemind.types import LLMResponse, Message, ToolSpec


class LLMError(Exception):
    """Base for all provider failures."""

    retryable: bool = False

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class RateLimited(LLMError):
    retryable = True


class ProviderTimeout(LLMError):
    retryable = True


class ProviderUnavailable(LLMError):
    """5xx, connection reset, DNS... the network or the provider is sad."""

    retryable = True


class BadRequest(LLMError):
    """4xx that isn't a rate limit. Retrying the same request is pointless."""

    retryable = False


class MalformedResponse(LLMError):
    """The provider returned 200 but the body isn't something we can use.

    Retryable: sampling is stochastic, the next attempt is often fine.
    """

    retryable = True


@runtime_checkable
class LLM(Protocol):
    name: str

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse: ...
