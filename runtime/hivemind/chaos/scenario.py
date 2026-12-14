"""
The chaos scenario: a deterministic multi-agent run full of side effects.

    parent:  write a.txt → send email to alice → edit config → delegate to helper
             → read a.txt + b.txt in parallel → write done.txt → finish
    helper:  write b.txt → send email to bob → finish

The model is scripted (so every resumed process makes the same decisions) and
slowed down slightly, and the outbox sleeps *after* committing an email and
before returning. That widens the most dangerous window, "the side effect
happened but nobody recorded it", so random kills actually land in it.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from hivemind.agent import Agent
from hivemind.env.services import Outbox, send_email
from dataclasses import replace

from hivemind.env.workspace import Workspace, edit_file, workspace_tools
from hivemind.llm.scripted import ScriptedLLM, call, calls, say
from hivemind.multiagent.team import Team
from hivemind.recovery.budget import Budget
from hivemind.recovery.retry import RetryPolicy
from hivemind.tools.permissions import Policy
from hivemind.types import LLMResponse, Message, ToolSpec

RUN_ID = "chaos"
EXPECTED_EMAILS = {("alice@x.io", "status"), ("bob@x.io", "hello")}


class SlowLLM:
    def __init__(self, inner: ScriptedLLM, delay: float) -> None:
        self.inner, self.delay, self.name = inner, delay, "scripted-slow"

    async def complete(self, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        await asyncio.sleep(self.delay)
        return await self.inner.complete(messages, tools)


class SlowOutbox(Outbox):
    def __init__(self, path: Path, delay: float) -> None:
        super().__init__(path)
        self.delay = delay

    def send(self, *a, **kw):  # type: ignore[no-untyped-def]
        item = super().send(*a, **kw)
        time.sleep(self.delay)  # committed, not yet acknowledged: the danger zone
        return item


def slow_edit(delay: float):  # type: ignore[no-untyped-def]
    """edit_file that lingers after applying the edit: widens the applied-but-unrecorded window
    so kills land there and exercise ``reconcile``."""

    def fn(path: str, old: str, new: str, ctx):  # type: ignore[no-untyped-def]
        out = edit_file.fn(path=path, old=old, new=new, ctx=ctx)
        time.sleep(delay)
        return out

    return replace(edit_file, fn=fn)


def setup(root: Path) -> None:
    ws = Workspace(root / "ws")
    ws.write("config.ini", "mode = draft\n")


def build(root: Path, delay: float = 0.02) -> Agent:
    ws = Workspace(root / "ws")
    outbox = SlowOutbox(root / "outbox.json", delay * 2)
    services = {"workspace": ws, "outbox": outbox}
    fast = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=False)
    helper = Agent(
        "helper",
        SlowLLM(ScriptedLLM([
            call("write_file", _id="h1", path="b.txt", content="from helper"),
            call("send_email", _id="h2", to="bob@x.io", subject="hello", body="hi bob"),
            say("helper done"),
        ]), delay),
        tools=workspace_tools() + [send_email], policy=Policy.permissive(), planning="none",
        budget=Budget(max_steps=10), services=services, llm_retry=fast,
    )
    team = Team("chaos", {"helper": helper})
    return Agent(
        "parent",
        SlowLLM(ScriptedLLM([
            call("write_file", _id="p1", path="a.txt", content="from parent"),
            call("send_email", _id="p2", to="alice@x.io", subject="status", body="all good"),
            call("edit_file", _id="p3", path="config.ini", old="mode = draft", new="mode = final"),
            call("delegate", _id="p4", agent="helper", task="write b.txt and email bob"),
            calls(call("read_file", _id="p5", path="a.txt"), call("read_file", _id="p6", path="b.txt")),
            call("write_file", _id="p7", path="done.txt", content="ok"),
            call("finish", _id="p8", answer="all steps complete"),
        ]), delay),
        tools=[t for t in workspace_tools() if t.name != "edit_file"]
        + [slow_edit(delay * 4), send_email, team.delegate_tool()],
        policy=Policy.permissive(), planning="none", budget=Budget(max_steps=20),
        services=services, llm_retry=fast,
    )
