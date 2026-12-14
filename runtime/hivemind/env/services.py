"""
A fake "external system" with real failure semantics, for testing side effects.

``Outbox`` stands in for an email/payment/ticketing API. It persists to a JSON
file (so it survives process kills, like a real remote service would), it can
fail *after* committing (the nastiest case: the effect happened but the client
saw an error), and it optionally honours idempotency keys, like Stripe's
``Idempotency-Key`` header.

Two tools wrap it, deliberately:
  send_email         passes the idempotency key -> safe to retry after a crash
  send_email_unsafe  doesn't -> after a crash its outcome is IN_DOUBT

The chaos suite kills the runtime at random points and asserts the invariant
that matters: every email the agent meant to send exists exactly once.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from hivemind.tools.base import Effect, ToolContext, ToolError, tool


class Outbox:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.fail_after_commit: int = 0  # next N sends raise *after* persisting
        self.fail_before_commit: int = 0  # next N sends raise without persisting
        if not self.path.exists():
            self._save([])

    def _load(self) -> list[dict[str, Any]]:
        return json.loads(self.path.read_text())

    def _save(self, items: list[dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=1))
        tmp.replace(self.path)  # atomic rename: never a half-written file

    def send(self, to: str, subject: str, body: str, key: str | None = None) -> dict[str, Any]:
        with self._lock:
            if self.fail_before_commit > 0:
                self.fail_before_commit -= 1
                raise ConnectionError("outbox: 503 service unavailable")
            items = self._load()
            if key is not None:
                for it in items:
                    if it.get("key") == key:
                        return it  # dedupe: same key, same result, no second email
            item = {"id": len(items) + 1, "to": to, "subject": subject, "body": body, "key": key}
            items.append(item)
            self._save(items)
            if self.fail_after_commit > 0:
                self.fail_after_commit -= 1
                raise TimeoutError("outbox: gateway timeout (but the email was sent)")
            return item

    def sent(self) -> list[dict[str, Any]]:
        return self._load()

    def find(self, key: str) -> dict[str, Any] | None:
        return next((i for i in self._load() if i.get("key") == key), None)


def _ob(ctx: ToolContext) -> Outbox:
    return ctx.get("outbox")


@tool(effect=Effect.EXTERNAL, idempotent=True, retries=2)
def send_email(to: str, subject: str, body: str, ctx: ToolContext) -> str:
    """Send an email.

    Args:
        to: Recipient address.
        subject: Subject line.
        body: Plain-text body.
    """
    try:
        item = _ob(ctx).send(to, subject, body, key=ctx.idempotency_key)
    except (ConnectionError, TimeoutError) as e:
        raise ToolError(str(e), retryable=True) from e
    return f"sent email #{item['id']} to {to}"


def _send_reconcile(to: str, subject: str, body: str, ctx: ToolContext) -> str | None:
    item = _ob(ctx).find(ctx.idempotency_key)
    return f"sent email #{item['id']} to {to}" if item else None


send_email.reconcile = _send_reconcile


@tool(effect=Effect.EXTERNAL, idempotent=False)
def send_email_unsafe(to: str, subject: str, body: str, ctx: ToolContext) -> str:
    """Send an email (legacy API without idempotency support).

    Args:
        to: Recipient address.
        subject: Subject line.
        body: Plain-text body.
    """
    try:
        item = _ob(ctx).send(to, subject, body)
    except (ConnectionError, TimeoutError) as e:
        raise ToolError(f"{e}. Outcome unknown: check list_sent_emails before retrying.") from e
    return f"sent email #{item['id']} to {to}"


@tool
def list_sent_emails(ctx: ToolContext) -> str:
    """List emails already sent (to verify before re-sending)."""
    items = _ob(ctx).sent()
    if not items:
        return "no emails sent"
    return "\n".join(f"#{i['id']} to={i['to']} subject={i['subject']!r}" for i in items)
