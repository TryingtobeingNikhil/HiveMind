"""
Eval runner: run every task k times per configuration, check outcomes, and
report the numbers that matter.

Why k trials: agents are stochastic. One lucky trace proves nothing. We report
  pass@1    mean success over all trials
  pass^k    fraction of tasks solved in ALL k trials (reliability, not luck)
plus efficiency (steps, tokens, cost, latency) and robustness:
  tool-call accuracy   share of tool calls that were valid (right name, valid args)
  error recovery rate  of trials that hit a tool error, how many still succeeded
"""

from __future__ import annotations

import asyncio
import json
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hivemind.agent import Agent
from hivemind.env.services import Outbox
from hivemind.env.workspace import Workspace, workspace_tools
from hivemind.eval.tasks import SUITE, EvalTask
from hivemind.llm.base import LLM
from hivemind.recovery.budget import Budget
from hivemind.runtime import Runtime
from hivemind.state.store import SQLiteStore
from hivemind.tools.permissions import Policy

EVAL_INSTRUCTIONS = (
    "You are an autonomous engineering agent working in a sandboxed workspace. Complete the task fully, "
    "verify your work where possible, and report precisely what you did."
)


@dataclass
class Config:
    label: str
    model: str
    planning: str = "incremental"
    crew: bool = False


@dataclass
class Trial:
    task: str
    config: str
    trial: int
    success: bool
    detail: str
    run_id: str
    status: str
    stop_reason: str | None
    steps: int
    tokens: int
    cost_usd: float
    seconds: float
    tool_calls: int
    invalid_calls: int
    tool_errors: int
    model_failures: int
    nudges: int
    tags: list[str] = field(default_factory=list)


def make_agent(cfg: Config, llm: LLM, task: EvalTask, ws: Workspace, outbox: Outbox) -> Agent:
    if cfg.crew:
        from hivemind.multiagent.presets import crew

        return crew(llm, workspace=ws, extra_tools=task.extra_tools(), services={"outbox": outbox})
    return Agent(
        name="eval-agent",
        llm=llm,
        instructions=EVAL_INSTRUCTIONS,
        tools=workspace_tools() + task.extra_tools(),
        policy=Policy.permissive(),
        budget=Budget(max_steps=task.max_steps, max_cost_usd=0.5),
        planning=cfg.planning,  # type: ignore[arg-type]
        services={"workspace": ws, "outbox": outbox},
    )


async def run_trial(cfg: Config, llm: LLM, task: EvalTask, i: int, rt: Runtime) -> Trial:
    tmp = Path(tempfile.mkdtemp(prefix=f"hm-{task.id}-"))
    ws = Workspace(tmp / "ws")
    ob = Outbox(tmp / "outbox.json")
    task.setup(ws, ob)
    agent = make_agent(cfg, llm, task, ws, ob)
    t0 = time.perf_counter()
    rid = f"eval_{cfg.label}_{task.id}_{i}_{int(time.time() * 1000) % 10**8}".replace(".", "-").replace(":", "-")
    try:
        st = await rt.run(agent, task.prompt, run_id=rid)
        ok, detail = task.check(ws, ob, st)
    except Exception as e:  # noqa: BLE001 - a harness error is a failed trial, not a crashed eval
        st = rt.load(rid)
        ok, detail = False, f"harness error: {type(e).__name__}: {e}"
    tc = st.tool_counts
    return Trial(
        task=task.id, config=cfg.label, trial=i, success=bool(ok), detail=str(detail)[:300], run_id=rid,
        status=st.status.value, stop_reason=st.stop_reason.value if st.stop_reason else None, steps=st.step,
        tokens=st.usage.total, cost_usd=round(st.cost_usd, 6), seconds=round(time.perf_counter() - t0, 2),
        tool_calls=sum(tc.values()), invalid_calls=tc.get("invalid", 0),
        tool_errors=tc.get("error", 0) + tc.get("timeout", 0), model_failures=st.model_failures,
        nudges=st.nudges, tags=task.tags,
    )


async def preflight(llms: dict[str, LLM]) -> None:
    """One cheap call per model before launching hundreds of trials. (Learned the hard way: a
    deprecated model id returned 404 on every call and produced 120 silently-failed trials.)"""
    from hivemind.types import Message

    for label, llm in llms.items():
        try:
            await llm.complete([Message.user("Reply with OK.")], [])
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"preflight failed for {label} ({llm.name}): {e}") from e


async def run_suite(configs: list[Config], llms: dict[str, LLM], *, tasks: list[EvalTask] | None = None,
                    trials: int = 1, concurrency: int = 6, db: Path, progress=print) -> list[Trial]:  # type: ignore[no-untyped-def]
    tasks = tasks or SUITE
    await preflight(llms)
    rt = Runtime(SQLiteStore(db))
    sem = asyncio.Semaphore(concurrency)
    results: list[Trial] = []

    async def one(cfg: Config, task: EvalTask, i: int) -> None:
        async with sem:
            t = await run_trial(cfg, llms[cfg.label], task, i, rt)
            results.append(t)
            progress(f"  {'PASS' if t.success else 'FAIL'}  {cfg.label:<28} {task.id:<14} #{i}  "
                     f"{t.steps:>2} steps  {t.tokens:>6} tok  ${t.cost_usd:.4f}  {t.seconds:>5.1f}s"
                     + ("" if t.success else f"   ({t.detail[:70]})"))

    await asyncio.gather(*(one(c, t, i) for c in configs for t in tasks for i in range(trials)))
    return sorted(results, key=lambda r: (r.config, r.task, r.trial))


def aggregate(results: list[Trial]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for cfg in sorted({r.config for r in results}):
        rs = [r for r in results if r.config == cfg]
        by_task: dict[str, list[Trial]] = {}
        for r in rs:
            by_task.setdefault(r.task, []).append(r)
        calls = sum(r.tool_calls for r in rs)
        hit_err = [r for r in rs if r.tool_errors or r.model_failures]
        out[cfg] = {
            "trials": len(rs),
            "pass@1": round(sum(r.success for r in rs) / len(rs), 3),
            "pass^k": round(sum(all(t.success for t in ts) for ts in by_task.values()) / len(by_task), 3),
            "mean_steps": round(statistics.mean(r.steps for r in rs), 1),
            "mean_tokens": int(statistics.mean(r.tokens for r in rs)),
            "mean_cost_usd": round(statistics.mean(r.cost_usd for r in rs), 5),
            "total_cost_usd": round(sum(r.cost_usd for r in rs), 4),
            "p50_seconds": round(statistics.median(r.seconds for r in rs), 1),
            "tool_call_accuracy": round(1 - sum(r.invalid_calls for r in rs) / calls, 3) if calls else None,
            "error_recovery_rate": round(sum(r.success for r in hit_err) / len(hit_err), 3) if hit_err else None,
            "loop_nudges": sum(r.nudges for r in rs),
            "stop_reasons": {k: sum(1 for r in rs if r.stop_reason == k) for k in {r.stop_reason for r in rs}},
            "per_task": {t: round(sum(x.success for x in ts) / len(ts), 2) for t, ts in sorted(by_task.items())},
        }
    return out


def markdown(agg: dict[str, dict[str, Any]], results: list[Trial], title: str) -> str:
    cfgs = list(agg)
    lines = [f"# {title}", "", f"{len(results)} trials · {len({r.task for r in results})} tasks · "
             f"total cost ${sum(r.cost_usd for r in results):.3f}", "",
             "| config | pass@1 | pass^k | steps | tokens | cost/task | p50 latency | tool-call acc. | error recovery |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in cfgs:
        a = agg[c]
        acc = "-" if a["tool_call_accuracy"] is None else f"{a['tool_call_accuracy']:.1%}"
        rec = "-" if a["error_recovery_rate"] is None else f"{a['error_recovery_rate']:.0%}"
        lines.append(
            f"| {c} | **{a['pass@1']:.0%}** | {a['pass^k']:.0%} | {a['mean_steps']} | {a['mean_tokens']:,} | "
            f"${a['mean_cost_usd']:.4f} | {a['p50_seconds']}s | {acc} | {rec} |"
        )
    tasks = sorted({r.task for r in results})
    lines += ["", "### Per task (success rate)", "", "| task | " + " | ".join(cfgs) + " |",
              "|---|" + "---|" * len(cfgs)]
    for t in tasks:
        lines.append(f"| {t} | " + " | ".join(f"{agg[c]['per_task'].get(t, 0):.0%}" for c in cfgs) + " |")
    fails = [r for r in results if not r.success]
    if fails:
        lines += ["", "### Failures", ""]
        for r in fails:
            lines.append(f"- `{r.config}` **{r.task}** #{r.trial} ({r.stop_reason}, {r.steps} steps): {r.detail[:160]}")
    return "\n".join(lines) + "\n"


def save(results: list[Trial], agg: dict[str, Any], out_dir: Path, title: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({"aggregate": agg, "trials": [asdict(r) for r in results]}, indent=2))
    md = out_dir / "REPORT.md"
    md.write_text(markdown(agg, results, title))
    return md
