"""
Tools: a Python function plus everything the runtime needs to call it *safely*.

A tool declares:
  - its JSON schema (derived from type hints, so it can't drift from the code)
  - its *effect*: READ, WRITE or EXTERNAL. This single field drives permission
    checks, whether retries are allowed, and what happens after a crash.
  - whether it's idempotent (safe to run twice with the same args)
  - a timeout, a retry budget and an output size cap

The ``ctx: ToolContext`` parameter is injected by the runtime and hidden from
the model. It carries the idempotency key, which is how a side-effecting tool
can make "retry" safe against a real external API.
"""

from __future__ import annotations

import inspect
import re
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, create_model

from hivemind.types import ToolSpec


class Effect(str, Enum):
    READ = "read"  # observes only. Always safe to retry or replay.
    WRITE = "write"  # changes local/sandboxed state.
    EXTERNAL = "external"  # changes the outside world: APIs, email, money.


class ToolError(Exception):
    """Raise from a tool to report a failure the model should see.

    ``retryable=True`` means "transient, same call may work later" (a 503,
    a lock). The executor only acts on it for idempotent tools.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class ToolContext:
    run_id: str
    call_id: str
    step: int
    idempotency_key: str
    agent: str = "agent"
    services: dict[str, Any] = field(default_factory=dict)  # workspace, memory, team...
    report: dict[str, Any] = field(default_factory=dict)  # tool -> runtime side channel (e.g. child_usage)

    def get(self, name: str) -> Any:
        if name not in self.services:
            raise ToolError(f"service '{name}' is not available to this agent")
        return self.services[name]


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]
    effect: Effect = Effect.READ
    idempotent: bool = True
    timeout: float = 30.0
    retries: int = 0
    max_output_chars: int = 8_000
    wants_ctx: bool = False
    parallel_safe: bool = False  # may run concurrently with other calls in the same turn
    # Called after a crash left this tool "in doubt": returns the result if the
    # side effect actually happened, or None if it did not.
    reconcile: Callable[..., Any] | None = None

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for p in schema.get("properties", {}).values():
            p.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)


# ── @tool decorator ───────────────────────────────────────────────────────────

_ARG_LINE = re.compile(r"^(\w+)\s*(?:\([^)]*\))?:\s*(.+)$")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """Google-style docstring -> (summary, {arg: description})."""
    if not doc:
        return "", {}
    doc = inspect.cleandoc(doc)
    head, _, rest = doc.partition("\nArgs:")
    params: dict[str, str] = {}
    current: str | None = None
    for line in rest.splitlines():
        if line and not line[0].isspace():  # next section (Returns:, Raises:)
            break
        s = line.strip()
        m = _ARG_LINE.match(s)
        if m:
            current = m.group(1)
            params[current] = m.group(2).strip()
        elif current and s:
            params[current] += " " + s
    return head.strip(), params


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    effect: Effect = Effect.READ,
    idempotent: bool | None = None,
    timeout: float = 30.0,
    retries: int = 0,
    max_output_chars: int = 8_000,
    reconcile: Callable[..., Any] | None = None,
) -> Any:
    """Turn a typed function into a :class:`Tool`.

    >>> @tool(effect=Effect.WRITE)
    ... def write_file(path: str, content: str) -> str:
    ...     '''Write a file.
    ...
    ...     Args:
    ...         path: Relative path inside the workspace.
    ...         content: Full file contents.
    ...     '''
    """

    def wrap(f: Callable[..., Any]) -> Tool:
        summary, arg_docs = _parse_docstring(f.__doc__ or "")
        hints = typing.get_type_hints(f)
        sig = inspect.signature(f)
        fields: dict[str, Any] = {}
        wants_ctx = False
        for pname, p in sig.parameters.items():
            ann = hints.get(pname, Any)
            if pname == "ctx" or ann is ToolContext:
                wants_ctx = True
                continue
            default = ... if p.default is inspect.Parameter.empty else p.default
            fields[pname] = (ann, Field(default, description=arg_docs.get(pname)))
        model = create_model(  # type: ignore[call-overload]
            f"{f.__name__}_args",
            __config__=ConfigDict(extra="forbid"),
            **fields,
        )
        return Tool(
            name=name or f.__name__,
            description=description or summary or f.__name__,
            fn=f,
            args_model=model,
            effect=effect,
            idempotent=(effect == Effect.READ) if idempotent is None else idempotent,
            timeout=timeout,
            retries=retries,
            max_output_chars=max_output_chars,
            wants_ctx=wants_ctx,
            reconcile=reconcile,
        )

    return wrap(fn) if fn is not None else wrap
