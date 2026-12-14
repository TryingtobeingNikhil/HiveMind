"""
Permission policy: decides, per call, whether a tool may run.

Three outcomes:
  ALLOW  run it
  DENY   don't, and tell the model why (it can pick another approach)
  ASK    pause the whole run and wait for a human. The run is persisted in
         ``awaiting_approval`` and resumes when someone answers, possibly in
         a different process days later. That's only possible because state
         lives in the event log, not in Python stack frames.

Rules are evaluated in order; the first one that returns a decision wins.
Then per-tool overrides, then the default for the tool's effect.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from hivemind.tools.base import Effect, Tool


class Decision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


Rule = Callable[[Tool, dict[str, Any]], "tuple[Decision, str] | None"]


@dataclass
class Policy:
    defaults: dict[Effect, Decision] = field(
        default_factory=lambda: {
            Effect.READ: Decision.ALLOW,
            Effect.WRITE: Decision.ALLOW,
            Effect.EXTERNAL: Decision.ASK,
        }
    )
    overrides: dict[str, Decision] = field(default_factory=dict)
    rules: list[Rule] = field(default_factory=list)

    def check(self, tool: Tool, args: dict[str, Any]) -> tuple[Decision, str]:
        for rule in self.rules:
            verdict = rule(tool, args)
            if verdict is not None:
                return verdict
        if tool.name in self.overrides:
            return self.overrides[tool.name], f"override for '{tool.name}'"
        d = self.defaults.get(tool.effect, Decision.ASK)
        return d, f"default for {tool.effect.value} tools"

    # ── Presets ──
    @classmethod
    def permissive(cls) -> "Policy":
        return cls(defaults={e: Decision.ALLOW for e in Effect})

    @classmethod
    def read_only(cls) -> "Policy":
        return cls(
            defaults={
                Effect.READ: Decision.ALLOW,
                Effect.WRITE: Decision.DENY,
                Effect.EXTERNAL: Decision.DENY,
            }
        )


def deny_shell_patterns(*patterns: str) -> Rule:
    """Rule factory: refuse shell commands containing any of ``patterns``."""

    def rule(tool: Tool, args: dict[str, Any]) -> tuple[Decision, str] | None:
        if tool.name != "shell":
            return None
        cmd = str(args.get("command", ""))
        for p in patterns:
            if p in cmd:
                return Decision.DENY, f"command matches blocked pattern '{p}'"
        return None

    return rule
