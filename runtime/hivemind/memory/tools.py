"""Memory tools. The namespace comes from the agent's services, so a team can
share one namespace (shared memory) or give each agent its own (isolated)."""

from __future__ import annotations

from hivemind.tools.base import Effect, ToolContext, tool


def _ns(ctx: ToolContext) -> str:
    return ctx.services.get("memory_namespace", ctx.agent)


@tool(effect=Effect.WRITE, idempotent=True)
def remember(fact: str, ctx: ToolContext, tags: str = "") -> str:
    """Save a durable fact for future runs: a decision, a user preference, a hard-won
    finding. Not for scratch notes; your history already holds those.

    Args:
        fact: One self-contained sentence that will make sense with no other context.
        tags: Optional space-separated keywords to help retrieval.
    """
    store = ctx.get("memory")
    mid, outcome = store.add(fact, namespace=_ns(ctx), tags=tags, key=ctx.idempotency_key)
    return f"memory #{mid}: {outcome}"


@tool(effect=Effect.READ)
def recall(query: str, ctx: ToolContext, k: int = 5) -> str:
    """Search long-term memory from previous runs.

    Args:
        query: What you want to know, in keywords.
        k: Max results.
    """
    hits = ctx.get("memory").search(query, namespace=_ns(ctx), k=k, min_score=0.5)
    if not hits:
        return "No relevant memories."
    return "\n".join(f"- (#{m.id}, score {m.score:.1f}) {m.text}" for m in hits)
