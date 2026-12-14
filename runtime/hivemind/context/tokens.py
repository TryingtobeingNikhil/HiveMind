"""Token estimation.

A ~4 chars/token heuristic, deliberately dependency-free. It only has to be good
enough to decide *when* to compact; the provider's reported usage is what we
bill and evaluate on. Swap in tiktoken via ``set_counter`` if you need precision.
"""

from __future__ import annotations

from collections.abc import Callable

from hivemind.types import Message

_counter: Callable[[str], int] = lambda s: (len(s) + 3) // 4  # noqa: E731


def set_counter(fn: Callable[[str], int]) -> None:
    global _counter
    _counter = fn


def count(text: str | None) -> int:
    return _counter(text or "")


def count_message(m: Message) -> int:
    n = 4 + count(m.content)
    for c in m.tool_calls:
        n += 4 + count(c.name) + count(c.arguments)
    return n


def count_messages(ms: list[Message]) -> int:
    return sum(count_message(m) for m in ms)
