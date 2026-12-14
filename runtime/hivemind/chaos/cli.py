from __future__ import annotations

import argparse
from pathlib import Path


def add_parser(sub) -> None:  # type: ignore[no-untyped-def]
    p = sub.add_parser("chaos", help="SIGKILL the runtime at random points and check invariants")
    p.add_argument("-n", "--kills", type=int, default=30, help="number of trials")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write a markdown report here")
    p.set_defaults(fn=_run)


def _run(args: argparse.Namespace) -> int:
    from hivemind.chaos.killer import report, run

    results = run(args.kills, args.seed)
    md = report(results)
    print("\n" + md)
    if args.out:
        Path(args.out).write_text(md)
    return 1 if any(r.violations for r in results) else 0
