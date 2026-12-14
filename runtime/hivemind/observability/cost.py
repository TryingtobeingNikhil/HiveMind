"""USD per 1M tokens (input, output). Approximate list prices; edit freely."""

from __future__ import annotations

from hivemind.types import Usage

PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "qwen/qwen3-32b": (0.29, 0.59),
}


def price_for(model: str) -> tuple[float, float]:
    model = model.split(":", 1)[-1]
    # longest prefix wins: "gpt-4.1-mini-2025-04-14" -> gpt-4.1-mini
    best = max((k for k in PRICES if model.startswith(k)), key=len, default=None)
    return PRICES[best] if best else (0.0, 0.0)


def cost_of(model: str, usage: Usage) -> float:
    pin, pout = price_for(model)
    return (usage.prompt_tokens * pin + usage.completion_tokens * pout) / 1_000_000
