"""The tool execution layer: every way a model can hold a tool wrong."""

from __future__ import annotations

import asyncio

import pytest

from hivemind.tools import Effect, Registry, ToolContext, ToolError, ToolExecutor, parse_arguments, tool
from hivemind.tools.executor import truncate
from hivemind.types import ToolCall, ToolResult, ToolStatus
from tests.conftest import FAST


@tool
def add(a: int, b: int = 1) -> int:
    """Add numbers.

    Args:
        a: First number.
        b: Second number,
            with a wrapped description.
    """
    return a + b


def ctx() -> ToolContext:
    return ToolContext(run_id="r", call_id="c", step=1, idempotency_key="r:c")


def ex(*tools):
    return ToolExecutor(Registry(list(tools)), FAST)


def test_schema_from_type_hints_and_docstring():
    spec = add.spec()
    assert spec.description == "Add numbers."
    props = spec.parameters["properties"]
    assert props["a"]["type"] == "integer"
    assert props["a"]["description"] == "First number."
    assert props["b"]["description"] == "Second number, with a wrapped description."
    assert spec.parameters["required"] == ["a"]


def test_ctx_param_is_hidden_from_schema():
    @tool
    def f(x: str, ctx: ToolContext) -> str:
        """F."""
        return x

    assert "ctx" not in f.spec().parameters["properties"]
    assert f.wants_ctx


def test_effect_defaults_idempotency():
    @tool(effect=Effect.EXTERNAL)
    def pay(amount: int) -> str:
        """Pay."""
        return "ok"

    assert add.idempotent and not pay.idempotent


@pytest.mark.parametrize(
    "raw,expected,repaired",
    [
        ('{"a": 1}', {"a": 1}, False),
        ("", {}, False),
        ('```json\n{"a": 1}\n```', {"a": 1}, True),
        ('{"a": 1,}', {"a": 1}, True),
        ('"{\\"a\\": 1}"', {"a": 1}, True),  # double-encoded
    ],
)
def test_argument_repair(raw, expected, repaired):
    args, err, rep = parse_arguments(raw)
    assert err is None and args == expected and rep == repaired


def test_unrepairable_arguments():
    args, err, _ = parse_arguments("{a: 1")
    assert args is None and "not valid JSON" in err
    args, err, _ = parse_arguments("[1, 2]")
    assert args is None and "JSON object" in err


def test_unknown_tool_suggests_close_match():
    r = ex(add).prepare(ToolCall(id="1", name="ad", arguments="{}"))
    assert isinstance(r, ToolResult) and r.status == ToolStatus.INVALID
    assert "Did you mean: add" in r.output


def test_schema_violation_is_precise():
    r = ex(add).prepare(ToolCall(id="1", name="add", arguments='{"a": "seven", "zzz": 1}'))
    assert r.status == ToolStatus.INVALID
    assert "a:" in r.output and "zzz" in r.output and "Expected schema" in r.output


async def test_success_and_coercion():
    e = ex(add)
    p = e.prepare(ToolCall(id="1", name="add", arguments='{"a": "2", "b": 3}'))
    r = await e.run(p, ctx())
    assert r.status == ToolStatus.OK and r.output == "5"


async def test_timeout():
    @tool(timeout=0.05)
    async def slow() -> str:
        """Slow."""
        await asyncio.sleep(5)
        return "never"

    e = ex(slow)
    r = await e.run(e.prepare(ToolCall(id="1", name="slow")), ctx())
    assert r.status == ToolStatus.TIMEOUT


async def test_transient_errors_retried_only_when_idempotent():
    n = {"read": 0, "write": 0}

    @tool(retries=2)
    def flaky_read() -> str:
        """R."""
        n["read"] += 1
        if n["read"] < 3:
            raise ToolError("503", retryable=True)
        return "ok"

    @tool(effect=Effect.EXTERNAL, retries=2)
    def flaky_write() -> str:
        """W."""
        n["write"] += 1
        raise ToolError("503", retryable=True)

    e = ex(flaky_read, flaky_write)
    r1 = await e.run(e.prepare(ToolCall(id="1", name="flaky_read")), ctx())
    r2 = await e.run(e.prepare(ToolCall(id="2", name="flaky_write")), ctx())
    assert r1.status == ToolStatus.OK and r1.attempts == 3
    assert r2.status == ToolStatus.ERROR and n["write"] == 1  # never retried: not idempotent


async def test_tool_bug_becomes_observation():
    @tool
    def buggy() -> str:
        """B."""
        return {}["missing"]

    e = ex(buggy)
    r = await e.run(e.prepare(ToolCall(id="1", name="buggy")), ctx())
    assert r.status == ToolStatus.ERROR and "KeyError" in r.output


def test_truncate_keeps_head_and_tail():
    t = truncate("A" * 1000 + "B" * 1000, 200)
    assert t.startswith("A") and t.endswith("B") and "truncated" in t


def test_workspace_path_escape(ws):
    with pytest.raises(ToolError):
        ws.path("../../etc/passwd")
