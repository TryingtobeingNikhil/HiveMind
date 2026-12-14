# Chaos report: SIGKILL at random points

- trials: **200**, processes killed: **223** (max 3 kills in one run)
- kills that landed **mid-tool-call** (intent logged, result not yet): **75**
- non-idempotent calls reconciled after a kill (`reconcile` / IN_DOUBT path): **31**
- invariant violations: **0** in 0 trials

Invariants: I1 runs complete · I2 each email sent exactly once · I3 files have final content (edit applied exactly once) · I4 log well-formed (contiguous, no double-finish, no double-step)

| last durable event before the kill | kills |
|---|---|
| `parent:tool_finished` | 72 |
| `parent:tool_started` | 53 |
| `child:tool_finished` | 34 |
| `parent:run_finished` | 23 |
| `child:tool_started` | 22 |
| `parent:run_started` | 7 |
| `child:run_started` | 6 |
| `parent:run_resumed` | 2 |
| `child:model_responded` | 2 |
| `parent:model_responded` | 2 |
