"""Live, one-line-per-event console output for interactive runs."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from hivemind.state.events import Event

DIM, RESET, BLUE, GREEN, RED, YELLOW, PURPLE = "\033[2m", "\033[0m", "\033[34m", "\033[32m", "\033[31m", "\033[33m", "\033[35m"


class ConsolePrinter:
    def __init__(self, out: TextIO = sys.stderr, color: bool | None = None, width: int = 110) -> None:
        self.out = out
        self.color = out.isatty() if color is None else color
        self.width = width

    def _c(self, code: str, s: str) -> str:
        return f"{code}{s}{RESET}" if self.color else s

    def __call__(self, e: Event) -> None:
        d = e.data
        indent = "  " * e.run_id.count(".")  # child runs are "<parent>.<call>"
        line = None
        if e.type == "run_started":
            line = self._c(BLUE, f"▶ {d.get('agent')} ({d.get('model')})") + f"  {d['task'][:80]}"
        elif e.type == "model_responded":
            m = d["message"]
            u = d.get("usage", {})
            tok = self._c(DIM, f"[{u.get('prompt_tokens', 0)}+{u.get('completion_tokens', 0)} tok, {d.get('latency_ms', 0):.0f}ms]")
            if m.get("content"):
                line = f"  {self._c(BLUE, 'think')} {m['content'].strip().splitlines()[0][:90]} {tok}"
            else:
                line = f"  {self._c(BLUE, 'model')} {tok}"
        elif e.type == "tool_started":
            args = json.dumps(d.get("args", {}))
            line = f"  {self._c(GREEN, '→')} {d['name']}({args[:90]}{'…' if len(args) > 90 else ''})"
        elif e.type == "tool_finished":
            r = d["result"]
            first = (r["output"].strip().splitlines() or [""])[0][:100]
            ok = r["status"] == "ok"
            mark = self._c(GREEN, "✓") if ok else self._c(RED if r["status"] != "in_doubt" else YELLOW, f"✗ {r['status']}")
            line = f"    {mark} {self._c(DIM, first)}"
        elif e.type == "model_failed":
            line = self._c(RED, f"  model error: {d.get('error', '')[:100]}") + (
                self._c(DIM, f" (retrying in {d['wait_s']}s)") if d.get("wait_s") is not None else "")
        elif e.type == "note":
            line = self._c(PURPLE, f"  [{d.get('kind', 'note')}] ") + self._c(DIM, d["text"][:100])
        elif e.type == "plan_updated":
            steps = "; ".join(f"{s['id']}.{s['description'][:30]}" for s in d["plan"][:6])
            line = self._c(PURPLE, "  plan ") + self._c(DIM, steps)
        elif e.type == "context_compacted":
            line = self._c(PURPLE, f"  context compacted (up to message {d['upto_index']})")
        elif e.type == "approval_requested":
            line = self._c(YELLOW, f"  ⏸ approval needed: {d['name']}({json.dumps(d['args'])[:80]})")
        elif e.type == "run_resumed":
            rec = d.get("recovered") or []
            line = self._c(YELLOW, "  ↻ resumed" + (f", reconciled {len(rec)} in-doubt call(s)" if rec else ""))
        elif e.type == "run_finished":
            col = GREEN if d["status"] == "completed" else RED
            line = self._c(col, f"■ {d['status']} ({d['stop_reason']})")
        if line:
            print(indent + line, file=self.out, flush=True)
