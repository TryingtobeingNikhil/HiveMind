"""
The runtime: the loop that turns a model into an agent.

    ┌──────────────────────────────────────────────────────────────────────┐
    │  fold(event log) ─▶ state                                             │
    │     │                                                                 │
    │     ├─ cancel requested?             ─▶ stop                          │
    │     ├─ tool calls pending?           ─▶ validate ▶ permit ▶ execute   │
    │     │                                    ▶ observe ▶ loop-guard       │
    │     ├─ budget exhausted?             ─▶ stop                          │
    │     ├─ context too big?              ─▶ compact                       │
    │     └─ call model (with retries)     ─▶ answer? finish : loop         │
    └──────────────────────────────────────────────────────────────────────┘

Every arrow that changes anything appends an event first. The loop never holds
state the log doesn't have, which is why ``resume`` is just "fold and keep
going", from any process, after any crash.

A normal request/response app maps one input to one output. An agent maps one
input to an *unbounded* sequence of decisions, each depending on the results
of the last. Everything in this file exists because of that difference:
the loop needs a stopping rule, a budget, failure handling at every step,
and durable state, because it can run for minutes and break anywhere.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from hivemind.agent import Agent
from hivemind.context.manager import ContextManager
from hivemind.llm.base import LLMError
from hivemind.observability.cost import cost_of
from hivemind.planning.plan import INCREMENTAL_GUIDANCE, UPFRONT_PROMPT, parse_plan, update_plan
from hivemind.recovery.loop_guard import LoopGuard
from hivemind.state.events import Event
from hivemind.state.run import RunState
from hivemind.state.store import EventStore, MemoryStore
from hivemind.tools.base import Effect, Tool, ToolContext, ToolError, tool
from hivemind.tools.executor import Prepared, Registry, ToolExecutor
from hivemind.tools.permissions import Decision
from hivemind.types import Message, RunStatus, StopReason, ToolCall, ToolResult, ToolStatus

# ── Built-in tools every agent gets ───────────────────────────────────────────


@tool(name="finish")
def finish_tool(answer: str) -> str:
    """Finish the task. Call this exactly once, when the task is complete or you are certain
    it cannot be completed. Explain what you did, what you found, and anything left undone.

    Args:
        answer: Your final answer / report for the user.
    """
    return "ok"


@tool(name="read_artifact")
def read_artifact(call_id: str, ctx: ToolContext, offset: int = 0, limit: int = 4000) -> str:
    """Read the full stored output of an earlier tool call whose output was elided or
    truncated in your context.

    Args:
        call_id: The call_id shown in the elision note.
        offset: Character offset to start from.
        limit: Max characters to return.
    """
    lookup = ctx.get("artifacts")
    res: ToolResult | None = lookup(call_id)
    if res is None:
        raise ToolError(f"no stored output for call_id '{call_id}'")
    chunk = res.output[offset : offset + limit]
    more = len(res.output) - (offset + len(chunk))
    return chunk + (f"\n[{more} more chars; continue with offset={offset + len(chunk)}]" if more > 0 else "")


BASE_RULES = """\
## How you work
- You act by calling tools. Each result comes back to you as an observation.
- Tool errors are information. Read them and adjust; never repeat a failing call unchanged.
- Prefer verifying over assuming: check results of actions that matter.
- When the task is complete, or you are certain it cannot be completed, call finish(answer).
  If something could not be done, say so plainly in the answer; never claim success you did not verify.
- Messages starting with [runtime] come from the execution environment, not the user."""


def new_run_id() -> str:
    return "run_" + uuid.uuid4().hex[:12]


class Runtime:
    def __init__(self, store: EventStore | None = None) -> None:
        self.store: EventStore = store or MemoryStore()
        self.ctx_managers: dict[str, ContextManager] = {}

    # ── public API ────────────────────────────────────────────────────────────

    async def run(
        self,
        agent: Agent,
        task: str,
        *,
        run_id: str | None = None,
        parent_run_id: str | None = None,
    ) -> RunState:
        """Start a run. Idempotent on ``run_id``: if it already exists, this resumes it.
        (Delegation relies on that: re-invoking a delegate after a crash resumes
        the child instead of starting it over.)"""
        run_id = run_id or new_run_id()
        if self.store.exists(run_id):
            return await self.resume(agent, run_id)

        registry = self._registry(agent)
        memories = self._recall(agent, task)
        system = self._system_prompt(agent, memories)
        self._emit(
            None,
            run_id,
            "run_started",
            task=task,
            agent=agent.name,
            model=agent.llm.name,
            parent_run_id=parent_run_id,
            system_prompt=system,
            memories=memories,
            tools=registry.names(),
            planning=agent.planning,
            budget=vars(agent.budget),
        )
        state = self.load(run_id)
        if agent.planning == "upfront":
            await self._plan_upfront(agent, state, registry)
        return await self._drive(agent, state, registry)

    async def resume(self, agent: Agent, run_id: str) -> RunState:
        """Continue a run from its log. Safe to call on any run in any state."""
        state = self.load(run_id)
        if not state.task:
            raise KeyError(f"unknown run {run_id}")
        if state.terminal:
            return state
        unresolved = [c for c in state.awaiting_approval if c not in state.approvals]
        if unresolved:
            return state  # still waiting on a human
        registry = self._registry(agent)
        recovered = await self._recover_in_doubt(agent, state, registry)
        self._emit(state, run_id, "run_resumed", recovered=recovered)
        return await self._drive(agent, state, registry)

    def approve(self, run_id: str, call_id: str, approved: bool = True, note: str = "") -> None:
        state = self.load(run_id)
        if call_id not in state.awaiting_approval:
            raise KeyError(f"call {call_id} is not awaiting approval in {run_id}")
        self._emit(None, run_id, "approval_resolved", call_id=call_id, approved=approved, note=note)

    def cancel(self, run_id: str, reason: str = "cancelled by user") -> None:
        self._emit(None, run_id, "cancel_requested", reason=reason)

    def load(self, run_id: str) -> RunState:
        return RunState.fold(run_id, self.store.events(run_id))

    # ── the loop ──────────────────────────────────────────────────────────────

    async def _drive(self, agent: Agent, state: RunState, registry: Registry) -> RunState:
        cm = ContextManager(agent.context)
        executor = ToolExecutor(registry, agent.tool_retry)
        guard = self._rebuild_guard(agent, state)
        empty_replies = 0
        text_nudged = False
        system = state.system_prompt

        while True:
            if state.cancel_requested:
                return self._finish(state, RunStatus.STOPPED, StopReason.CANCELLED)

            # 1. Execute whatever the model asked for last turn.
            if state.pending_calls:
                outcome = await self._execute_calls(agent, state, registry, executor, guard)
                if outcome != "continue":
                    return state
                continue

            # 2. Hard limits, checked before spending anything.
            stop = agent.budget.check(
                steps=state.step, tokens=state.usage.total, cost=state.cost_usd, seconds=state.active_seconds
            )
            if stop is not None:
                return self._finish(state, RunStatus.STOPPED, stop, answer=self._last_text(state))
            warn = agent.budget.remaining_note(steps=state.step)
            if warn and not any((m.content or "") == warn for m in state.messages[-3:]):
                self._emit(state, state.run_id, "note", text=warn, kind="budget")

            # 3. Build the context view; compact if it's getting big.
            budget_line = f"Steps used: {state.step}/{agent.budget.max_steps}."
            view = cm.build(state, system, budget_line=budget_line)
            if cm.needs_compaction(view):
                if await self._compact(agent, state, cm):
                    view = cm.build(state, system, budget_line=budget_line)

            # 4. Ask the model what to do next.
            try:
                resp = await agent.llm_retry.run(
                    lambda: agent.llm.complete(view, registry.specs()),
                    is_retryable=lambda e: isinstance(e, LLMError) and e.retryable,
                    on_retry=lambda n, e, wait: self._emit(
                        state, state.run_id, "model_failed",
                        step=state.step + 1, attempt=n, error=f"{type(e).__name__}: {e}",
                        retryable=True, wait_s=round(wait, 2),
                    ),
                )
            except Exception as e:  # noqa: BLE001 - provider gave up or a bug; fail the run, not the process
                self._emit(
                    state, state.run_id, "model_failed",
                    step=state.step + 1, error=f"{type(e).__name__}: {e}", retryable=False, final=True,
                )
                return self._finish(state, RunStatus.FAILED, StopReason.MODEL_ERROR, error=str(e))

            msg = self._dedupe_call_ids(state, resp.message)
            self._emit(
                state, state.run_id, "model_responded",
                step=state.step + 1,
                message=json.loads(msg.model_dump_json()),
                usage=resp.usage.model_dump(),
                cost=cost_of(resp.model, resp.usage),
                latency_ms=round(resp.latency_ms, 1),
                model=resp.model,
                prompt_messages=len(view),
            )

            if msg.tool_calls:
                continue
            text = (msg.content or "").strip()
            if not text:
                empty_replies += 1
                if empty_replies > 2:
                    return self._finish(state, RunStatus.FAILED, StopReason.MODEL_ERROR, error="empty responses")
                self._emit(state, state.run_id, "note", kind="empty",
                           text="[runtime] Your last reply was empty. Call a tool, or finish(answer) if done.")
                continue
            if agent.require_finish and not text_nudged:
                text_nudged = True
                self._emit(state, state.run_id, "note", kind="finish_nudge",
                           text="[runtime] You replied with text but no tool call. If you are done, call "
                                "finish(answer); otherwise continue with a tool call.")
                continue
            return self._finish(state, RunStatus.COMPLETED, StopReason.FINISHED, answer=text)

    async def _execute_calls(
        self, agent: Agent, state: RunState, registry: Registry, executor: ToolExecutor, guard: LoopGuard
    ) -> str:
        """Run the pending calls of the current turn. Returns 'continue', 'paused' or 'finished'."""
        notes: list[tuple[str, str]] = []
        finish_answer: str | None = None
        stuck_reason: str | None = None
        failure_noted = False

        calls = state.pending_calls
        i = 0
        while i < len(calls):
            # Collect a batch: consecutive READ calls run concurrently; anything
            # with side effects runs alone, in the order the model asked.
            batch: list[Prepared] = []
            while i < len(calls):
                call = calls[i]
                prepared = executor.prepare(call)
                if isinstance(prepared, ToolResult):  # unknown tool / bad args: never ran
                    if batch:
                        break
                    self._record_result(state, prepared)
                    i += 1
                    continue
                decision, why = self._permission(agent, state, prepared)
                if decision == Decision.DENY:
                    if batch:
                        break
                    self._record_result(state, ToolResult(
                        call_id=call.id, name=call.name, status=ToolStatus.DENIED,
                        output=f"Permission denied ({why}). Find another way or explain in finish().",
                    ))
                    i += 1
                    continue
                if decision == Decision.ASK:
                    if batch:
                        break
                    self._emit(state, state.run_id, "approval_requested",
                               call_id=call.id, name=call.name, args=prepared.args, reason=why)
                    return "paused"
                parallel = prepared.tool.effect == Effect.READ or getattr(prepared.tool, "parallel_safe", False)
                if batch and not parallel:
                    break
                batch.append(prepared)
                i += 1
                if not parallel:
                    break

            if not batch:
                continue

            for p in batch:  # intent first: this is what makes a crash detectable
                self._emit(state, state.run_id, "tool_started",
                           step=state.step, call_id=p.call.id, name=p.tool.name, args=p.args,
                           effect=p.tool.effect.value, idempotency_key=self._idem_key(state, p.call))
            ctxs = [self._tool_ctx(agent, state, p.call) for p in batch]
            results = await asyncio.gather(*(executor.run(p, c) for p, c in zip(batch, ctxs)))

            for p, c, r in zip(batch, ctxs, results):
                self._record_result(state, r, extra=c.report)
                if r.status == ToolStatus.OK and p.tool.name == "update_plan":
                    self._emit(state, state.run_id, "plan_updated", plan=p.args["steps"])
                if r.status == ToolStatus.OK and p.tool.name == "finish":
                    finish_answer = p.args["answer"]
                if r.status in (ToolStatus.ERROR, ToolStatus.TIMEOUT) and state.plan and not failure_noted:
                    failure_noted = True
                    notes.append(("replan", "[runtime] A tool call failed. If this breaks your current plan, "
                                            "revise it with update_plan before continuing."))
                if p.tool.name != "finish":
                    reason = guard.observe(p.tool.name, p.call.arguments, r.output)
                    if reason and stuck_reason is None:
                        if guard.should_stop() or guard.nudges >= guard.max_nudges:
                            stuck_reason = reason
                        else:
                            notes.append(("loop_nudge", guard.nudge_message(reason)))

        for kind, text in notes:
            self._emit(state, state.run_id, "note", text=text, kind=kind)
        if stuck_reason:
            self._finish(state, RunStatus.STOPPED, StopReason.STUCK,
                         answer=self._last_text(state), error=f"loop guard: {stuck_reason}")
            return "finished"
        if finish_answer is not None:
            self._finish(state, RunStatus.COMPLETED, StopReason.FINISHED, answer=finish_answer)
            return "finished"
        return "continue"

    # ── crash recovery ────────────────────────────────────────────────────────

    async def _recover_in_doubt(self, agent: Agent, state: RunState, registry: Registry) -> list[str]:
        """Resolve tool calls that were started but never finished (the process died mid-call).

        READ / idempotent tools  -> leave pending; they simply run again.
        tools with ``reconcile`` -> ask the outside world whether it happened.
        everything else          -> record IN_DOUBT and let the model verify.
        Blindly re-running is never the default for a side effect.
        """
        recovered: list[str] = []
        for cid in state.in_doubt:
            started = state.started[cid]
            t = registry.get(started["name"])
            if t is None or t.idempotent:
                continue
            call = state.requested.get(cid) or ToolCall(id=cid, name=started["name"], arguments=json.dumps(started["args"]))
            if t.reconcile is not None:
                ctx = self._tool_ctx(agent, state, call)
                try:
                    found = t.reconcile(**started["args"], ctx=ctx)
                    if asyncio.iscoroutine(found):
                        found = await found
                except Exception as e:  # noqa: BLE001
                    found, err = None, e
                else:
                    err = None
                if err is None and found is not None:
                    self._record_result(state, ToolResult(
                        call_id=cid, name=t.name, status=ToolStatus.OK,
                        output=f"{found}\n(recovered after a crash: the action had already completed)",
                        replayed=True,
                    ))
                    recovered.append(cid)
                    continue
                if err is None:
                    recovered.append(cid)
                    continue  # reconcile says it never happened: safe to run again
            self._record_result(state, ToolResult(
                call_id=cid, name=t.name, status=ToolStatus.IN_DOUBT,
                output=(f"The runtime crashed while '{t.name}' was executing. It may or may not have taken "
                        "effect. Check the current state before calling it again."),
            ))
            recovered.append(cid)
        return recovered

    # ── helpers ───────────────────────────────────────────────────────────────

    def _emit(self, state: RunState | None, run_id: str, type: str, **data: Any) -> Event:
        e = self.store.append(Event(run_id=run_id, type=type, data=data))
        if state is not None:
            state.apply(e)
        return e

    def _record_result(self, state: RunState, r: ToolResult, extra: dict[str, Any] | None = None) -> None:
        data: dict[str, Any] = {"step": state.step, "call_id": r.call_id, "result": json.loads(r.model_dump_json())}
        if extra:
            data.update(extra)
        self._emit(state, state.run_id, "tool_finished", **data)

    def _finish(self, state: RunState, status: RunStatus, reason: StopReason,
                answer: str | None = None, error: str | None = None) -> RunState:
        self._emit(state, state.run_id, "run_finished", status=status.value, stop_reason=reason.value,
                   answer=answer, error=error, summary=None)
        return state

    @staticmethod
    def _dedupe_call_ids(state: RunState, msg: Message) -> Message:
        """Tool-call ids key the idempotency ledger, so they must be unique per run.
        Real providers don't guarantee that: some local models emit ``call_0`` every
        turn, and a reused id would look like an already-finished call and be skipped."""
        seen = set(state.started) | set(state.finished)
        used: set[str] = set()
        fixed = []
        for c in msg.tool_calls:
            cid = c.id or "call"
            if cid in seen or cid in used:
                cid = f"{cid}~{state.step + 1}.{len(used)}"
            used.add(cid)
            fixed.append(c.model_copy(update={"id": cid}))
        return msg.model_copy(update={"tool_calls": fixed}) if msg.tool_calls else msg

    @staticmethod
    def _last_text(state: RunState) -> str | None:
        for m in reversed(state.messages):
            if m.role == "assistant" and m.content:
                return m.content
        return None

    @staticmethod
    def _idem_key(state: RunState, call: ToolCall) -> str:
        return f"{state.run_id}:{call.id}"

    def _permission(self, agent: Agent, state: RunState, p: Prepared) -> tuple[Decision, str]:
        if p.call.id in state.approvals:
            ok = state.approvals[p.call.id]
            return (Decision.ALLOW, "approved by human") if ok else (Decision.DENY, "rejected by human")
        if p.tool.name in ("finish", "read_artifact", "update_plan"):
            return Decision.ALLOW, "built-in"
        return agent.policy.check(p.tool, p.args)

    def _tool_ctx(self, agent: Agent, state: RunState, call: ToolCall) -> ToolContext:
        services = dict(agent.services)
        services.setdefault("runtime", self)
        services["artifacts"] = lambda cid: state.finished.get(cid)
        if agent.memory is not None:
            services["memory"] = agent.memory
            services["memory_namespace"] = agent.memory_namespace or agent.name
        ctx = ToolContext(
            run_id=state.run_id, call_id=call.id, step=state.step,
            idempotency_key=self._idem_key(state, call), agent=agent.name, services=services,
        )
        return ctx

    def _registry(self, agent: Agent) -> Registry:
        tools: list[Tool] = list(agent.tools)
        names = {t.name for t in tools}
        builtins = [finish_tool, read_artifact]
        if agent.planning != "none":
            builtins.append(update_plan)
        if agent.memory is not None:
            from hivemind.memory.tools import recall, remember

            builtins += [remember, recall]
        tools += [b for b in builtins if b.name not in names]
        return Registry(tools)

    def _recall(self, agent: Agent, task: str) -> list[str]:
        if agent.memory is None or agent.auto_recall <= 0:
            return []
        hits = agent.memory.search(
            task, namespace=agent.memory_namespace or agent.name, k=agent.auto_recall,
            min_score=agent.recall_threshold,
        )
        return [h.text for h in hits]

    def _system_prompt(self, agent: Agent, memories: list[str]) -> str:
        parts = [agent.instructions.strip(), BASE_RULES]
        if agent.require_finish:
            parts.append("Always end by calling finish(answer). Do not end with plain text.")
        if agent.planning == "incremental":
            parts.append(INCREMENTAL_GUIDANCE)
        elif agent.planning == "upfront":
            parts.append("You were given a plan (see [runtime state]). Follow it, keep it current with "
                         "update_plan, and revise it if a step fails or turns out to be wrong.")
        if memories:
            parts.append("## Possibly relevant notes from earlier runs\n" + "\n".join(f"- {m}" for m in memories))
        return "\n\n".join(parts)

    def _rebuild_guard(self, agent: Agent, state: RunState) -> LoopGuard:
        """The guard's memory is derived from the log too, so a resumed run is still
        protected against the loop it was in before the crash."""
        guard = LoopGuard(**agent.loop_guard)
        guard.nudges = state.nudges
        for cid, r in state.finished.items():
            started = state.started.get(cid)
            if started and r.name != "finish":
                guard.observe(r.name, json.dumps(started["args"]), r.output)
        return guard

    async def _plan_upfront(self, agent: Agent, state: RunState, registry: Registry) -> None:
        tools = ", ".join(n for n in registry.names() if n not in ("finish", "read_artifact", "update_plan"))
        msgs = [Message.system("You are a precise planner."),
                Message.user(UPFRONT_PROMPT.format(tools=tools, task=state.task))]
        try:
            resp = await agent.llm_retry.run(
                lambda: agent.llm.complete(msgs, []),
                is_retryable=lambda e: isinstance(e, LLMError) and e.retryable,
            )
        except Exception as e:  # noqa: BLE001 - planning is an optimisation; act without it
            self._emit(state, state.run_id, "note", kind="plan_failed",
                       text=f"[runtime] Upfront planning failed ({e}); plan as you go with update_plan.")
            return
        plan = parse_plan(resp.message.content or "")
        if plan:
            self._emit(state, state.run_id, "plan_updated", plan=plan, source="upfront",
                       usage=resp.usage.model_dump(), cost=cost_of(resp.model, resp.usage))

    async def _compact(self, agent: Agent, state: RunState, cm: ContextManager) -> bool:
        upto = cm.compaction_cut(state)
        if upto is None:
            return False
        try:
            resp = await agent.llm_retry.run(
                lambda: agent.llm.complete(cm.compaction_request(state, upto), []),
                is_retryable=lambda e: isinstance(e, LLMError) and e.retryable,
            )
        except Exception:  # noqa: BLE001 - compaction failing shouldn't kill the run
            return False
        summary = (resp.message.content or "").strip()
        if not summary:
            return False
        self._emit(state, state.run_id, "context_compacted",
                   **cm.event_data(summary, upto, resp.usage, cost_of(resp.model, resp.usage)))
        return True


RunHook = Callable[[Event], Awaitable[None] | None]
