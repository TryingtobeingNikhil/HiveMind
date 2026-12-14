"""
HiveMind's research workflow, rebuilt on the hivemind runtime.

The original pipeline (app/orchestration) runs a fixed sequence:
plan → research each task → critique → write → evaluate → maybe loop.
Every decision about *what to do next* is hard-coded.

Here the same capabilities are tools, and the model decides:
  search_documents   (the old ResearchAgent's retrieval, now callable many times
                      with different phrasings as the agent learns what's there)
  list_documents     (know what's in the corpus before searching blind)
  delegate→checker   (the old Critic + Evaluator, now an independent agent that
                      re-checks every claim in the draft against the sources)

What the runtime adds that the pipeline never had: crash-safe resumable runs
(the server resumes interrupted runs on startup), per-step traces, budgets,
loop detection, and a live event stream.
"""
