"""
hivemind CLI

  hivemind run "fix the failing test" -w ./repo            run an agent on a workspace
  hivemind run "..." --crew                                 coordinator + researcher/executor/verifier
  hivemind runs                                             list recent runs
  hivemind resume <run_id>                                  continue a crashed / paused run
  hivemind trace <run_id> [--html trace.html]               inspect what happened
  hivemind eval [--model ...] [--trials 3] [--ablate planning]
  hivemind chaos [--kills 30]                               SIGKILL the runtime, check invariants

Model specs look like ``openai:gpt-4.1-mini``, ``groq:llama-3.3-70b-versatile``,
``ollama:qwen2.5:14b``. Keys come from OPENAI_API_KEY / GROQ_API_KEY / ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from hivemind.agent import Agent
from hivemind.env.services import Outbox, list_sent_emails, send_email
from hivemind.env.workspace import Workspace, workspace_tools
from hivemind.llm.openai_compat import from_spec
from hivemind.memory.store import MemoryStore
from hivemind.observability.console import ConsolePrinter
from hivemind.observability.trace import build_trace, text_tree, to_html
from hivemind.recovery.budget import Budget
from hivemind.runtime import Runtime
from hivemind.state.run import RunState
from hivemind.state.store import SQLiteStore
from hivemind.tools.base import Effect
from hivemind.tools.permissions import Decision, Policy
from hivemind.types import RunStatus

HOME = Path(os.environ.get("HIVEMIND_HOME", ".hivemind"))
DEFAULT_MODEL = os.environ.get("HIVEMIND_MODEL", "openai:gpt-4.1-mini")


def _agent(args: argparse.Namespace, ws: Workspace) -> Agent:
    llm = from_spec(args.model)
    memory = MemoryStore(HOME / "memory.db")
    policy = Policy.permissive() if args.yes else Policy()
    if args.ask_writes:
        policy.defaults[Effect.WRITE] = Decision.ASK
    outbox = Outbox(HOME / "outbox.json")
    services = {"workspace": ws, "outbox": outbox}
    if args.crew:
        from hivemind.multiagent.presets import crew

        return crew(llm, workspace=ws, memory=memory)
    return Agent(
        name="hivemind",
        llm=llm,
        instructions=args.instructions or "You are a capable, careful autonomous agent working in a code/data workspace.",
        tools=workspace_tools() + [send_email, list_sent_emails],
        policy=policy,
        budget=Budget(max_steps=args.max_steps, max_cost_usd=args.max_cost),
        planning=args.planning,
        memory=memory,
        services=services,
    )


async def _interactive(rt: Runtime, agent: Agent, state: RunState) -> RunState:
    """Answer approval requests on the terminal, then resume."""
    while state.status == RunStatus.AWAITING_APPROVAL:
        for cid, req in list(state.awaiting_approval.items()):
            if cid in state.approvals:
                continue
            print(f"\n  approve {req['name']}({json.dumps(req['args'])[:300]})? [{req['reason']}] (y/N) ",
                  end="", file=sys.stderr, flush=True)
            ok = sys.stdin.readline().strip().lower() in ("y", "yes")
            rt.approve(state.run_id, cid, ok)
        state = await rt.resume(agent, state.run_id)
    return state


def _store() -> SQLiteStore:
    HOME.mkdir(parents=True, exist_ok=True)
    return SQLiteStore(HOME / "runs.db")


def cmd_run(args: argparse.Namespace) -> int:
    ws = Workspace(args.workspace)
    rt = Runtime(_store())
    rt.store.subscribe(ConsolePrinter())
    agent = _agent(args, ws)
    state = asyncio.run(rt.run(agent, args.task))
    state = asyncio.run(_interactive(rt, agent, state))
    print(f"\n{state.answer or ''}\n")
    print(json.dumps(state.summary()), file=sys.stderr)
    print(f"trace: hivemind trace {state.run_id}", file=sys.stderr)
    return 0 if state.status == RunStatus.COMPLETED else 1


def cmd_resume(args: argparse.Namespace) -> int:
    rt = Runtime(_store())
    first = rt.store.events(args.run_id)
    if not first:
        print(f"no such run: {args.run_id}", file=sys.stderr)
        return 2
    rt.store.subscribe(ConsolePrinter())
    agent = _agent(args, Workspace(args.workspace))
    agent.name = first[0].data.get("agent", agent.name)
    state = asyncio.run(rt.resume(agent, args.run_id))
    state = asyncio.run(_interactive(rt, agent, state))
    print(f"\n{state.answer or ''}")
    return 0 if state.status == RunStatus.COMPLETED else 1


def cmd_runs(args: argparse.Namespace) -> int:
    for r in _store().runs(args.limit):
        if r["parent_run_id"] and not args.all:
            continue
        t = time.strftime("%m-%d %H:%M", time.localtime(r["created_at"]))
        print(f"{r['run_id']:<20} {t}  {r['status']:<18} {r['agent'] or '':<12} {(r['task'] or '')[:60]}")
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    store = _store() if not args.db else SQLiteStore(args.db)
    root = build_trace(store, args.run_id)
    if args.html:
        Path(args.html).write_text(to_html([root], title=f"run {args.run_id}"))
        print(f"wrote {args.html}", file=sys.stderr)
    else:
        print(text_tree(root))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hivemind", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def agent_flags(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("-w", "--workspace", default=".")
        sp.add_argument("-m", "--model", default=DEFAULT_MODEL)
        sp.add_argument("--planning", choices=["none", "upfront", "incremental"], default="incremental")
        sp.add_argument("--max-steps", type=int, default=30)
        sp.add_argument("--max-cost", type=float, default=1.0)
        sp.add_argument("--crew", action="store_true", help="coordinator + researcher/executor/verifier")
        sp.add_argument("-y", "--yes", action="store_true", help="auto-approve everything")
        sp.add_argument("--ask-writes", action="store_true", help="ask before any write")
        sp.add_argument("--instructions")

    r = sub.add_parser("run")
    r.add_argument("task")
    agent_flags(r)
    r.set_defaults(fn=cmd_run)

    rs = sub.add_parser("resume")
    rs.add_argument("run_id")
    agent_flags(rs)
    rs.set_defaults(fn=cmd_resume)

    ls = sub.add_parser("runs")
    ls.add_argument("-n", "--limit", type=int, default=20)
    ls.add_argument("-a", "--all", action="store_true", help="include child runs")
    ls.set_defaults(fn=cmd_runs)

    t = sub.add_parser("trace")
    t.add_argument("run_id")
    t.add_argument("--html")
    t.add_argument("--db")
    t.set_defaults(fn=cmd_trace)

    from hivemind.chaos.cli import add_parser as add_chaos
    from hivemind.eval.cli import add_parser as add_eval

    add_eval(sub)
    add_chaos(sub)

    args = p.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
