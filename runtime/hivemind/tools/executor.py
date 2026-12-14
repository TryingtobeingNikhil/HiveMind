"""
The tool execution layer: the boundary between the model's *intent* and code
that actually runs.

Every failure mode here becomes an observation the model can react to,
never an exception that kills the run:

  model calls a tool that doesn't exist   -> INVALID + "did you mean ...?"
  arguments aren't valid JSON             -> repair if obvious, else INVALID
  arguments don't match the schema        -> INVALID + the precise field errors
  tool raises                             -> ERROR (retryable or not)
  tool hangs                              -> TIMEOUT
  tool returns 2MB of output              -> truncated, with a note saying so

Retries happen here only for idempotent tools. Retrying a non-idempotent tool
on a timeout is how you charge a card twice: the first call may have
succeeded and only the *response* was lost.
"""

from __future__ import annotations

import asyncio
import difflib
import inspect
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from hivemind.recovery.retry import RetryPolicy
from hivemind.tools.base import Tool, ToolContext, ToolError
from hivemind.types import ToolCall, ToolResult, ToolSpec, ToolStatus


class Registry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.add(t)

    def add(self, t: Tool) -> None:
        if t.name in self._tools:
            raise ValueError(f"duplicate tool name: {t.name}")
        self._tools[t.name] = t

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __iter__(self):  # type: ignore[no-untyped-def]
        return iter(self._tools.values())


# ── Argument parsing ──────────────────────────────────────────────────────────

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def parse_arguments(raw: str) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Returns (args, error, repaired).

    Only *unambiguous* repairs: code fences, trailing commas, double-encoded
    JSON, empty string. Anything cleverer risks silently calling a tool with
    arguments the model didn't mean.
    """
    raw = (raw or "").strip()
    if not raw:
        return {}, None, False
    try:
        val = json.loads(raw)
        if isinstance(val, str):  # double-encoded: "{\"a\": 1}"
            val = json.loads(val)
            return (val, None, True) if isinstance(val, dict) else (None, "arguments must be a JSON object", False)
        if isinstance(val, dict):
            return val, None, False
        return None, f"arguments must be a JSON object, got {type(val).__name__}", False
    except json.JSONDecodeError:
        pass
    fixed = _TRAILING_COMMA.sub(r"\1", _FENCE.sub("", raw))
    try:
        val = json.loads(fixed)
        if isinstance(val, dict):
            return val, None, True
    except json.JSONDecodeError as e:
        return None, f"arguments are not valid JSON ({e.msg} at char {e.pos})", False
    return None, "arguments must be a JSON object", False


def _format_validation(e: ValidationError) -> str:
    parts = []
    for err in e.errors()[:6]:
        loc = ".".join(str(x) for x in err["loc"]) or "(root)"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def _stringify(value: Any) -> str:
    if value is None:
        return "(no output)"
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, indent=2, default=str)
    except TypeError:
        return str(value)


def truncate(text: str, limit: int) -> str:
    """Keep head and tail. The end of a log or stack trace is usually the useful part."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    cut = len(text) - limit
    return f"{text[:head]}\n... [{cut} chars truncated] ...\n{text[-tail:]}"


@dataclass
class Prepared:
    call: ToolCall
    tool: Tool
    args: dict[str, Any]  # JSON-safe, for the event log
    values: dict[str, Any] | None = None  # typed (pydantic models etc.), for the tool
    repaired: bool = False


class ToolExecutor:
    def __init__(self, registry: Registry, retry: RetryPolicy | None = None) -> None:
        self.registry = registry
        self.retry = retry or RetryPolicy(max_attempts=3, base_delay=0.2, max_delay=2.0)

    def prepare(self, call: ToolCall) -> Prepared | ToolResult:
        """Resolve + validate. Returns a ToolResult(INVALID) if the call can't run."""
        tool = self.registry.get(call.name)
        if tool is None:
            close = difflib.get_close_matches(call.name, self.registry.names(), n=3, cutoff=0.5)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            return ToolResult(
                call_id=call.id,
                name=call.name,
                status=ToolStatus.INVALID,
                output=f"Unknown tool '{call.name}'.{hint} Available tools: {', '.join(self.registry.names())}.",
            )
        args, err, repaired = parse_arguments(call.arguments)
        if err is not None or args is None:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                status=ToolStatus.INVALID,
                output=f"Could not parse arguments for '{call.name}': {err}. "
                f"Expected schema: {json.dumps(tool.spec().parameters)}",
            )
        try:
            validated = tool.args_model.model_validate(args)
        except ValidationError as e:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                status=ToolStatus.INVALID,
                output=f"Invalid arguments for '{call.name}': {_format_validation(e)}. "
                f"Expected schema: {json.dumps(tool.spec().parameters)}",
            )
        return Prepared(
            call=call,
            tool=tool,
            args=validated.model_dump(mode="json"),
            values={k: getattr(validated, k) for k in type(validated).model_fields},
            repaired=repaired,
        )

    async def _invoke_once(self, p: Prepared, ctx: ToolContext) -> Any:
        kwargs = dict(p.values if p.values is not None else p.args)
        if p.tool.wants_ctx:
            kwargs["ctx"] = ctx
        if inspect.iscoroutinefunction(p.tool.fn):
            return await asyncio.wait_for(p.tool.fn(**kwargs), timeout=p.tool.timeout)
        # Sync tools run in a thread. Note: a timed-out thread is abandoned, not
        # killed; Python can't kill threads. Long-running sync tools should be
        # subprocesses (see env.shell) so a timeout can actually stop them.
        return await asyncio.wait_for(asyncio.to_thread(p.tool.fn, **kwargs), timeout=p.tool.timeout)

    async def run(self, p: Prepared, ctx: ToolContext) -> ToolResult:
        start = time.perf_counter()
        max_attempts = 1 + (p.tool.retries if p.tool.idempotent else 0)
        attempt = 0
        while True:
            attempt += 1
            status, output, retryable = ToolStatus.OK, "", False
            try:
                value = await self._invoke_once(p, ctx)
                output = truncate(_stringify(value), p.tool.max_output_chars)
            except asyncio.TimeoutError:
                status, retryable = ToolStatus.TIMEOUT, p.tool.idempotent
                output = f"'{p.tool.name}' timed out after {p.tool.timeout:.0f}s"
                if not p.tool.idempotent:
                    output += ". It may or may not have taken effect; verify before calling it again"
            except ToolError as e:
                status, output, retryable = ToolStatus.ERROR, str(e), e.retryable
            except Exception as e:  # tool bug: report, don't crash the run
                status, output = ToolStatus.ERROR, f"{type(e).__name__}: {e}"
            if status == ToolStatus.OK or not retryable or attempt >= max_attempts:
                break
            await asyncio.sleep(self.retry.delay(attempt))
        if p.repaired and status == ToolStatus.OK:
            output = "(note: your arguments were malformed JSON and were auto-repaired)\n" + output
        return ToolResult(
            call_id=p.call.id,
            name=p.tool.name,
            status=status,
            output=output,
            retryable=retryable,
            attempts=attempt,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
