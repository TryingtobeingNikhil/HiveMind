from __future__ import annotations

import pytest

from hivemind import Agent, Budget, Policy, Runtime
from hivemind.env import Outbox, Workspace, workspace_tools
from hivemind.recovery import RetryPolicy
from hivemind.state import MemoryStore


@pytest.fixture
def ws(tmp_path):
    return Workspace(tmp_path / "ws")


@pytest.fixture
def outbox(tmp_path):
    return Outbox(tmp_path / "outbox.json")


@pytest.fixture
def store():
    return MemoryStore()


@pytest.fixture
def rt(store):
    return Runtime(store)


FAST = RetryPolicy(max_attempts=3, base_delay=0.0, max_delay=0.0, jitter=False)


def make_agent(llm, *, tools=None, ws=None, outbox=None, **kw):
    services = {}
    if ws is not None:
        services["workspace"] = ws
    if outbox is not None:
        services["outbox"] = outbox
    kw.setdefault("policy", Policy.permissive())
    kw.setdefault("budget", Budget(max_steps=20))
    kw.setdefault("planning", "none")
    kw.setdefault("llm_retry", FAST)
    kw.setdefault("tool_retry", FAST)
    return Agent(
        name=kw.pop("name", "test"),
        llm=llm,
        tools=tools if tools is not None else workspace_tools(),
        services=services,
        **kw,
    )
