"""
One client for every OpenAI-compatible chat API: OpenAI, Groq, Ollama (/v1),
OpenRouter, vLLM, Together, LM Studio...

Built on raw httpx rather than an SDK so you can see exactly what goes over the
wire, and so error classification is explicit instead of hidden in SDK retries
(we turn SDK-style retries off: the runtime owns retry policy, not the client).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from hivemind.llm.base import (
    BadRequest,
    MalformedResponse,
    ProviderTimeout,
    ProviderUnavailable,
    RateLimited,
)
from hivemind.types import LLMResponse, Message, ToolCall, ToolSpec, Usage

PRESETS: dict[str, dict[str, str]] = {
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": "OLLAMA_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
}


def _to_wire(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in m.tool_calls
        ]
    if m.role == "tool":
        out["tool_call_id"] = m.tool_call_id
    return out


class OpenAICompatLLM:
    def __init__(
        self,
        model: str,
        *,
        provider: str = "openai",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        timeout: float = 60.0,
        max_tokens: int | None = 2048,
    ) -> None:
        preset = PRESETS.get(provider, {})
        self.model = model
        self.name = f"{provider}:{model}"
        self.base_url = (base_url or preset.get("base_url") or "").rstrip("/")
        self.api_key = api_key or os.environ.get(preset.get("key_env", ""), "") or "none"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.AsyncClient(timeout=timeout)

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [_to_wire(m) for m in messages],
            "temperature": self.temperature,
        }
        if self.max_tokens:
            body["max_tokens"] = self.max_tokens
        if tools:
            body["tools"] = [
                {"type": "function", "function": t.model_dump()} for t in tools
            ]
            body["tool_choice"] = "auto"

        start = time.perf_counter()
        try:
            r = await self._client.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
        except httpx.TimeoutException as e:
            raise ProviderTimeout(f"{self.name} timed out: {e}") from e
        except httpx.TransportError as e:
            raise ProviderUnavailable(f"{self.name} transport error: {e}") from e
        latency = (time.perf_counter() - start) * 1000

        if r.status_code == 429:
            ra = r.headers.get("retry-after")
            raise RateLimited(f"{self.name} rate limited", retry_after=float(ra) if ra else None)
        if r.status_code >= 500:
            raise ProviderUnavailable(f"{self.name} {r.status_code}: {r.text[:300]}")
        if r.status_code >= 400:
            raise BadRequest(f"{self.name} {r.status_code}: {r.text[:500]}")

        try:
            data = r.json()
            choice = data["choices"][0]
            msg = choice["message"]
        except (ValueError, KeyError, IndexError) as e:
            raise MalformedResponse(f"{self.name} returned unusable body: {r.text[:300]}") from e

        calls = [
            ToolCall(
                id=tc.get("id") or f"call_{i}",
                name=tc["function"]["name"],
                arguments=tc["function"].get("arguments") or "{}",
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        u = data.get("usage") or {}
        return LLMResponse(
            message=Message(role="assistant", content=msg.get("content"), tool_calls=calls),
            usage=Usage(
                prompt_tokens=u.get("prompt_tokens", 0),
                completion_tokens=u.get("completion_tokens", 0),
            ),
            model=data.get("model", self.model),
            latency_ms=latency,
            finish_reason=choice.get("finish_reason"),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def from_spec(spec: str, **kw: Any) -> OpenAICompatLLM:
    """``"groq:llama-3.3-70b-versatile"`` -> client. Bare model names default to openai."""
    provider, _, model = spec.partition(":")
    if not model:
        provider, model = "openai", provider
    return OpenAICompatLLM(model, provider=provider, **kw)


def _json_preview(obj: Any) -> str:  # pragma: no cover - debugging helper
    return json.dumps(obj, indent=2)[:2000]
