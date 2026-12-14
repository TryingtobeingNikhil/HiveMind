# Chaos report: SIGKILL at random points

- trials: **100**, processes killed: **132** (max 5 kills in one run)
- in-doubt tool calls reconciled after a kill: **0**
- invariant violations: **0** in 0 trials

Invariants: I1 runs complete · I2 each email sent exactly once · I3 files have final content (edit applied exactly once) · I4 log well-formed (contiguous, no double-finish, no double-step)

| last durable event before the kill | kills |
|---|---|
| `parent:tool_finished` | 40 |
| `(nothing written)` | 30 |
| `parent:run_finished` | 15 |
| `parent:tool_started` | 13 |
| `child:tool_finished` | 10 |
| `child:tool_started` | 9 |
| `child:run_started` | 7 |
| `parent:run_started` | 6 |
| `parent:run_resumed` | 2 |
