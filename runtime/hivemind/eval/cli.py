from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path


def add_parser(sub) -> None:  # type: ignore[no-untyped-def]
    p = sub.add_parser("eval", help="run the verifiable task suite")
    p.add_argument("-m", "--model", action="append", help="model spec (repeatable)")
    p.add_argument("-k", "--trials", type=int, default=1)
    p.add_argument("-t", "--task", action="append", help="task id (repeatable); default all")
    p.add_argument("--planning", default="incremental", choices=["none", "upfront", "incremental"])
    p.add_argument("--ablate", choices=["planning"], help="run every planning strategy")
    p.add_argument("--crew", action="store_true", help="also run the multi-agent crew")
    p.add_argument("-j", "--concurrency", type=int, default=6)
    p.add_argument("--out", default="evals/latest")
    p.add_argument("--title", default=None)
    p.set_defaults(fn=_run)


def _run(args: argparse.Namespace) -> int:
    from hivemind.eval.runner import Config, aggregate, run_suite, save
    from hivemind.eval.tasks import BY_ID, SUITE
    from hivemind.llm.openai_compat import from_spec

    models = args.model or ["openai:gpt-4.1-mini"]
    configs: list[Config] = []
    for m in models:
        short = m.split(":", 1)[-1]
        if args.ablate == "planning":
            configs += [Config(f"{short}/{s}", m, planning=s) for s in ("none", "upfront", "incremental")]
        else:
            configs.append(Config(f"{short}/{args.planning}", m, planning=args.planning))
        if args.crew:
            configs.append(Config(f"{short}/crew", m, crew=True))
    llms = {c.label: from_spec(c.model) for c in configs}
    tasks = [BY_ID[t] for t in args.task] if args.task else SUITE
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"{len(configs)} config(s) x {len(tasks)} task(s) x {args.trials} trial(s)")
    results = asyncio.run(run_suite(configs, llms, tasks=tasks, trials=args.trials,
                                    concurrency=args.concurrency, db=out / "runs.db"))
    agg = aggregate(results)
    md = save(results, agg, out, args.title or f"Eval: {', '.join(models)}")
    print("\n" + md.read_text())
    print(f"done in {time.time() - t0:.0f}s · report: {md} · traces: hivemind trace <run_id> --db {out / 'runs.db'}")
    return 0
