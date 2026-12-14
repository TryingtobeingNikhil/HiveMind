<div align="center">

# ⬢ hivemind runtime

### An agent runtime built from first principles.<br>Event-sourced, crash-safe, observable, and measured.

**No LangChain. No LangGraph. No AutoGen.** About 4,900 lines of Python on `pydantic` + `httpx`,
written to understand what those frameworks do underneath.

[Why](#why) · [60-second tour](#60-second-tour) · [Architecture](#architecture) · [The 11 stages](#the-11-stages) · [Results](#results) · [Lessons](docs/LESSONS.md)

</div>

---

## Why

Getting the happy path working is the easy part. This runtime is built around everything else:

- the model calls a tool that doesn't exist, or passes `{"path": }`
- the API times out *after* charging the card
- the agent reads the same file for the fifth time
- the context fills up with stale tool output
- the process gets `kill -9`'d halfway through sending an email

Every one of those has a mechanism in the code **and a test that forces it to happen.**

## 60-second tour

```bash
cd runtime && pip install -e '.[dev]'
export OPENAI_API_KEY=...                # or GROQ_API_KEY + -m groq:llama-3.3-70b-versatile, or -m ollama:qwen2.5

hivemind run "The tests in test_calc.py fail. Fix the bug." -w ./some/repo
hivemind trace <run_id> --html trace.html  # waterfall of every model call, tool call, retry, recovery
hivemind chaos -n 50                       # SIGKILL the runtime at random points, check invariants
hivemind eval -k 3 --ablate planning       # 15 verifiable tasks, k trials, pass@1 and pass^k
pytest                                     # 78 tests, no API key needed
```

```python
from hivemind import Agent, Runtime, SQLiteStore, tool, Effect, ToolContext
from hivemind.llm import from_spec

@tool(effect=Effect.EXTERNAL, idempotent=True)     # EXTERNAL -> asks a human by default
def refund(order_id: str, amount: float, ctx: ToolContext) -> str:
    """Refund an order.

    Args:
        order_id: The order to refund.
        amount: Amount in USD.
    """
    return payments.refund(order_id, amount, idempotency_key=ctx.idempotency_key)

agent = Agent("support", from_spec("openai:gpt-4.1-mini"), tools=[refund])
rt = Runtime(SQLiteStore("runs.db"))
state = await rt.run(agent, "Customer 1182 was double charged; fix it.")   # pauses: awaiting_approval
rt.approve(state.run_id, state.pending_calls[0].id)
state = await rt.resume(agent, state.run_id)        # any process, any time later
```

## Architecture

```
                         ┌──────────────────────────────────────────────┐
     task ──────────────▶│                 Runtime._drive                │
                         │                                               │
                         │  state = fold(event log)                      │
                         │    ├─ cancelled?            → stop            │
                         │    ├─ tool calls pending?   → ToolExecutor    │──┐
                         │    ├─ over budget?          → stop            │  │
                         │    ├─ context too big?      → compact         │  │
                         │    └─ ask the model         → LLM (+ retry)   │  │
                         └──────────────┬───────────────────────────────┘  │
                                        │ every change is an event          │
                                        ▼                                   ▼
   ┌───────────────────────────────────────────────────┐    ┌──────────────────────────────┐
   │ Event log (SQLite WAL, synchronous=FULL)           │    │ ToolExecutor                  │
   │ run_started · model_responded · tool_started ·     │    │  resolve → validate → permit  │
   │ tool_finished · note · plan_updated ·              │    │  → run (timeout, retry if     │
   │ context_compacted · approval_* · run_resumed · …   │    │    idempotent) → observation  │
   └───────┬──────────────┬──────────────┬─────────────┘    └──────────────────────────────┘
           │              │              │
      RunState        Trace tree     ContextManager view
   (resume, metrics)  (CLI, HTML,    (task first · elided history ·
                       SSE in UI)     plan + budget last)
```

**One idea carries the design: state is a fold over an append-only log.** Resume, exactly-once side
effects, tracing, the live UI stream, and the eval metrics all read the same events. Nothing is
stored twice, so nothing can disagree.

| package | what's in it |
|---|---|
| [`runtime.py`](hivemind/runtime.py) | the loop, crash recovery, built-in tools (`finish`, `read_artifact`) |
| [`state/`](hivemind/state) | events, SQLite/in-memory stores, `RunState.fold`, `CrashingStore` for tests |
| [`tools/`](hivemind/tools) | `@tool` (schema from type hints), executor, JSON repair, permission policy |
| [`llm/`](hivemind/llm) | one raw-httpx client for every OpenAI-compatible API, scripted + flaky fakes |
| [`recovery/`](hivemind/recovery) | retry with full jitter, loop guard, budgets |
| [`context/`](hivemind/context) | the context *view*: elision, compaction, pinning |
| [`planning/`](hivemind/planning) | `none` / `upfront` / `incremental` |
| [`memory/`](hivemind/memory) | long-term notes, BM25, relevance-gated recall |
| [`env/`](hivemind/env) | workspace (fs + shell), `Outbox`: a fake external API with real failure modes |
| [`multiagent/`](hivemind/multiagent) | delegation-as-a-tool, typed role tools, a coordinator/executor/verifier crew |
| [`observability/`](hivemind/observability) | trace tree, terminal + HTML viewers, cost table |
| [`eval/`](hivemind/eval) · [`chaos/`](hivemind/chaos) | the measurement harnesses |

## The 11 stages

| # | stage | how it's done here | proven by |
|---|---|---|---|
| 1 | **Agent loop** | re-entrant: each iteration asks the log what's pending, so run and resume are one code path | `test_runtime.py` |
| 2 | **Tool layer** | schemas from type hints, pydantic validation, "did you mean", unambiguous JSON repair, timeouts that really kill (process groups), output caps, ALLOW/DENY/ASK | `test_tools.py` |
| 3 | **State & memory** | event sourcing; 4 kinds of memory kept apart; long-term memory is relevance-gated and dedup'd | `test_context_memory.py` |
| 4 | **Planning** | 3 strategies behind one flag, plan pinned at end of context, re-plan nudge on failure | [ablation](evals/planning-ablation/REPORT.md) |
| 5 | **Retries & recovery** | classified errors, full-jitter backoff, idempotency keys, `reconcile`, IN_DOUBT, loop guard, budgets | `test_recovery.py` |
| 6 | **Context management** | elide (free, lossless) → compact (LLM) → never orphan a tool message; task first, state last | `test_context_memory.py` |
| 7 | **Evaluation** | 15 world-checked tasks, anti-cheat, traps, hidden tests, pass@1 + pass^k | [reports](evals/) |
| 8 | **Environment** | jailed workspace + real shell + `Outbox` with fail-after-commit | `eval/tasks.py` |
| 9 | **Observability** | the trace *is* the log: CLI tree, HTML waterfall, SSE stream | `test_multiagent.py` |
| 10 | **Multi-agent** | delegation is a tool; child run id = `parent.call_id`, so crash → resume child, never duplicate | `test_multiagent.py` |
| 11 | **Realistic conditions** | kill at *every* event boundary in-process; real `SIGKILL` out-of-process | [chaos report](docs/chaos-report.md) |

## Results

### Chaos: `kill -9` at random moments

200 trials, **223 SIGKILLs** (up to 3 per run), 75 of them mid-tool-call, 31 non-idempotent calls reconciled.
**0 invariant violations**: every email sent exactly once, every edit applied exactly once, every log well-formed.
[Full report](docs/chaos-report.md)

<img src="docs/img/crash-recovery-trace.png" width="820" alt="crash recovery trace">

### Evals

15 world-checked tasks. Real OpenAI models. Every number below comes from an actual run; raw results in [`evals/`](evals).

**Planning ablation** (k=3, 270 trials, $1.75):

| config | pass@1 | pass^k | steps | cost/task |
|---|---|---|---|---|
| gpt-4.1-mini · none | **100%** | 100% | 6.8 | $0.0053 |
| gpt-4.1-mini · incremental | 93% | 93% | 8.0 | $0.0070 |
| gpt-4.1-mini · upfront | 89% | 73% | 8.7 | $0.0076 |
| gpt-4o-mini · none | 69% | 67% | 9.2 | $0.0063 |
| gpt-4o-mini · incremental | 69% | 60% | 9.9 | $0.0071 |
| gpt-4o-mini · upfront | 67% | 53% | 10.4 | $0.0054 |

*Planning didn't help on these tasks.* Pure ReAct was as good or better, and upfront plans hurt
reliability most (pass^k drops): a plan written before reading the code is confidently wrong. These
tasks take ~7 steps, so the planning overhead isn't repaid. That's a finding about this suite, not a law.

**Single agent vs. crew** (coordinator + researcher/executor/verifier, k=2):

| config | pass@1 | pass^k | tokens | cost/task | p50 latency |
|---|---|---|---|---|---|
| gpt-4.1-mini · single | 90% | 80% | 18.8k | $0.0083 | 20s |
| gpt-4.1-mini · crew | 90% | **87%** | 39.2k | $0.0179 | 34s |
| gpt-4o-mini · single | 63% | 60% | 46.3k | $0.0073 | 15s |
| gpt-4o-mini · crew | **77%** | 67% | 101.1k | $0.0165 | 46s |

*The verifier earns its cost for the weaker model* (+14 points on gpt-4o-mini, winning the hidden-test
tasks) at ~2.2x the cost and ~3x latency. For the stronger model it buys reliability (pass^k), not accuracy.
The crew's failure mode is coordination: on `email-once` the coordinator re-delegated the send after a gateway
error, but each child run has its own idempotency keys, so the email went out twice. Idempotency keys
scoped per run don't cover retries across agents. That's the next thing to fix.

## Design decisions worth arguing about

- **Event sourcing over checkpoints.** A checkpoint is a snapshot you must remember to take, at the
  right moments, atomically. A log can't be "forgotten", and partial writes are impossible (one
  event = one transaction). The cost: state is recomputed by folding. For runs of hundreds of
  events that's microseconds. Snapshots would be a pure optimisation on top.
- **Idempotency is declared, not guessed.** Every tool says READ / WRITE / EXTERNAL and whether
  it's idempotent. The runtime never retries a side effect it can't prove is safe. When it can't
  tell, it says so to the model (`IN_DOUBT`) instead of guessing for it.
- **The model sees failures; the process never does.** Unknown tools, bad JSON, schema errors,
  timeouts, permission denials and tool bugs all become observations. Only provider failures that
  survive retries end a run, and they end it as `failed`, not as a stack trace.
- **Scripted models for tests, real models for evals.** You can't make GPT do the same wrong thing
  twice, so the recovery tests use a deterministic model that picks its move from the conversation
  (stateless, so it survives a process restart). Behaviour is measured on real models.
- **No framework.** Not because frameworks are bad. The point was to see what's underneath them.

## Limits (honest list)

- The workspace path-jail stops mistakes, not attackers. Run untrusted tasks in a container.
- Python can't kill a timed-out *thread*; long-running tools should be subprocesses or async.
- Approvals inside a child run surface to the parent as an error, not as a parent-level pause.
- Token counting is a 4-chars/token heuristic (only used to decide *when* to compact; billing uses provider usage).
- Child budgets aren't capped by the parent's remaining budget yet.
