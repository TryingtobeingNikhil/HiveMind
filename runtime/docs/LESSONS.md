# What the failures taught

Each roadmap stage, what got built, and the bug or surprise that shaped it. Every lesson below is from
building this runtime, and most have a regression test.

---

## 1. The loop

`LLM → action → tool → observation → LLM` is twenty lines. What makes it an *agent* rather than a
request/response app is that the number of iterations is decided at runtime by the model. That one
fact creates every other problem in this list: you need a stopping rule, a budget, state that
survives the loop, and failure handling inside the loop rather than around it.

**Built:** `runtime.py` `_drive()`: execute pending calls → check limits → build context → call model.
**Read:** ReAct (Yao et al., 2022), [arxiv.org/abs/2210.03629](https://arxiv.org/abs/2210.03629)

**Lesson:** the loop should be *re-entrant*. Ours never assumes it started fresh; every iteration
begins by asking the log "what's pending?". That's why resume is the same code path as run.

---

## 2. The tool layer

**Built:** `tools/`: schemas derived from type hints + docstrings (can't drift from the code),
pydantic validation, JSON repair for unambiguous cases only, timeouts, output truncation (head +
tail), permission policy with ALLOW / DENY / ASK.

**Surprises:**
- *Models call tools that don't exist.* Returning `Unknown tool 'wirte_file'. Did you mean: write_file?`
  fixes it in one step. Raising an exception kills a run over a typo.
- *Validation erased types.* The executor validated arguments with pydantic and then passed
  `model_dump()` to the tool, so a tool declaring `steps: list[PlanStep]` received dicts and crashed
  with `'dict' object has no attribute 'status'`. Fix: keep two views, JSON for the log and typed
  values for the call. (`test_incremental_plan_is_tracked_and_pinned`)
- *Sync tools can't be cancelled.* `asyncio.wait_for` on a thread abandons the thread; Python can't
  kill it. Anything that can hang (the shell) runs as a subprocess in its own process group so a
  timeout can actually `killpg` it.

**Read:** Toolformer (Schick et al., 2023), [arxiv.org/abs/2302.04761](https://arxiv.org/abs/2302.04761)

---

## 3. State and memory

**Built:** event sourcing. State is `fold(events)`; nothing else is stored. Four kinds of memory
kept apart: the context window (a *view*), execution state (the fold), tool results (in the log,
paged in with `read_artifact`), and long-term memory (BM25 notes, written explicitly).

**Lesson:** "memory" is four different things, and they have different lifetimes. Long-term memory is
the one people over-build. Ours injects a memory only if it clears a relevance threshold
(`test_auto_recall_is_gated_by_relevance`), deduplicates on write, and the agent decides what's worth
remembering. Logging everything into a vector DB mostly buys you confident retrieval of the wrong thing.

---

## 4. Planning

**Built:** three strategies behind one flag: `none` (pure ReAct), `upfront` (one planning call,
then execute), `incremental` (an `update_plan` tool the agent keeps current). The plan is pinned at
the end of the context so it survives compaction, and a failed tool call nudges a re-plan.

**Measured, not assumed:** see `evals/planning-ablation/REPORT.md`. Plans aren't free: they cost
steps and tokens, and on easy tasks they mostly add overhead.

---

## 5. Retries and failure recovery

**Built:** exponential backoff with full jitter, honouring `Retry-After`; error *classification*
at the provider edge (429/5xx/timeout retryable, 4xx not); loop detection; budgets; crash recovery.

**The core rule:** only retry what's idempotent. A timeout on `charge_card` doesn't mean the
charge failed, only that you didn't hear back. So:
- a READ tool is re-run freely;
- a tool given the run's **idempotency key** (`ctx.idempotency_key`, stable across crashes because
  call ids are in the log) can be re-run, because the server dedupes (`send_email`);
- a tool with a **`reconcile`** function is asked "did this already happen?" after a crash (`edit_file`
  looks at the file);
- anything else is marked **IN_DOUBT** and the *model* is told to verify before acting again.

**Surprises:**
- *Reconcile can be ambiguous.* `edit_file` reconciled as "old text gone and new text present → done".
  But if the new text *contains* the old (appending a line), both are present after the edit
  and the check can't tell. The first version returned "not done" and would have re-applied the
  edit. Now reconcile has three outcomes: done / definitely not done / can't tell → IN_DOUBT.
- *Some models reuse tool-call ids.* Local models served through Ollama can emit `call_0` every
  turn. Our call ids key the idempotency ledger, so a reused id looked like an already-finished call
  and was silently skipped. The runtime now uniquifies ids before they hit the log.
  (`test_reused_tool_call_ids_are_made_unique`)
- *Loop detection needs two signals.* Exact repeats catch `read_file(a) × 3`. A sliding window of
  "no new observations" catches A, B, A, B oscillation. First trip = a nudge (models usually recover);
  second trip = stop with `STUCK`.

---

## 6. Context management

**Built:** three escalating strategies, cheapest first: (1) elide old tool outputs to a preview plus a
`read_artifact` handle (free and lossless, because the log keeps everything); (2) LLM compaction of old
turns into FACTS / ACTIONS / FAILED / OPEN; (3) never drop the task, and never split an assistant
tool-call from its results (providers reject orphaned tool messages).

**Surprise:** the compaction test didn't compact. Elision alone kept 12 file reads under a 4k-token
budget. That's the design working: most of a long agent context is stale tool output, and you
don't need a model call to shrink it.

**Lost in the middle:** the task goes first, the live plan + budget + task reminder go *last*,
bulky history sits in the middle.
**Read:** Lost in the Middle (Liu et al., 2023), [arxiv.org/abs/2307.03172](https://arxiv.org/abs/2307.03172)

---

## 7. Evaluation

**Built:** 15 tasks whose outcome is checked in the world (files, test runs, the outbox), never by an
LLM judge. Anti-cheat checks (tests must be unmodified; validation code must still be there). Traps
(an impossible question; a gateway that fails *after* sending). Hidden tests the agent never sees.
k trials per task, reporting pass@1 and pass^k.

**Lesson:** the first version of the suite was too easy: GPT-4.1-mini scored 100% at half a cent
per task. A benchmark that can't separate configurations is a demo. The hidden-test tasks
(`roman`, `bug-report`) and the spec-heavy `transform` task are what create spread.

**Also:** `test_eval_suite.py` asserts every check *fails* on an untouched workspace. A check that
passes on unsolved work measures nothing, and that's easy to write by accident.

**Read:** AgentBench (Liu et al., 2023), [arxiv.org/abs/2308.03688](https://arxiv.org/abs/2308.03688)

---

## 8. A real environment

**Built:** `env/`: a workspace with path-jail, paged file reads, exact-match edits, regex search, and a
real shell (process-group timeouts, secrets scrubbed from env). Plus `Outbox`, a fake external API
with real failure semantics (fail-before-commit, fail-*after*-commit, idempotency keys).

**Lesson (from SWE-agent):** the interface matters as much as the model. Line-numbered paged reads and
"snippet must match exactly once" edits produce far fewer broken files than "rewrite the whole file".

**Read:** SWE-agent (Yang et al., 2024), [arxiv.org/abs/2405.15793](https://arxiv.org/abs/2405.15793)

---

## 9. Observability

**Built:** the trace *is* the event log. `build_trace` turns a run (and its child runs) into a span
tree; `hivemind trace <id>` prints it; `--html` writes a self-contained waterfall viewer.

**Lesson (from this repo's own backend):** the original orchestrator opened OpenTelemetry spans in
`with` blocks that closed *before* each stage ran, so every stage measured ~0 ms in Jaeger. When
tracing is a parallel system you bolt on, it silently drifts from reality. Deriving it from the
same events that drive execution makes that class of bug impossible.

---

## 10. Multi-agent

**Built:** delegation is a tool. A child agent is a normal run in the same store, with run id
`<parent>.<call_id>`. That makes re-invoking a delegate after a crash *resume* the child rather than
start a duplicate (`test_crash_inside_child_resumes_child_not_restart`). Several delegations in
one turn run in parallel. Child failure becomes a tool error in the parent with the partial answer.
Usage and cost roll up. Memory is isolated by default, shared by opting in.

**Measured:** `evals/single-vs-crew/REPORT.md`. A verifier helps only when the executor is wrong
in ways the verifier can catch; otherwise you pay 3-5x tokens for the same answer.

**Read:** AutoGen (Wu et al., 2023), [arxiv.org/abs/2308.08155](https://arxiv.org/abs/2308.08155) ·
Generative Agents (Park et al., 2023), [arxiv.org/abs/2304.03442](https://arxiv.org/abs/2304.03442)

---

## 11. Realistic conditions

**Built:** two layers. In-process: `CrashingStore` "kills" the run at *every* event boundary, both
before and after the write, and asserts exactly-once side effects. Out-of-process: `hivemind chaos`
SIGKILLs a real OS process at random moments (sometimes several times per run), resumes in a fresh
process, and checks four invariants. See `docs/chaos-report.md`.

**Lesson:** durability is a contract with one sentence: *once `append` returns, the event survives
a SIGKILL.* (SQLite WAL, `synchronous=FULL`, `BEGIN IMMEDIATE`.) Everything else, from resume and
in-doubt detection to exactly-once and child-run recovery, is built on that one guarantee, so it's
the one thing worth testing with real kills instead of mocks.
