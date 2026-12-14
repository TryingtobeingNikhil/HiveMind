"""
Traces, reconstructed from the event log.

There is no separate tracing pipeline to keep in sync: a span tree is derived
from the same events that drive execution. If the log says it happened, it's
in the trace; if it's not in the log, it didn't happen. Child runs (delegation)
are linked through ``child_run_id`` and nested under the tool call that
spawned them, so a multi-agent run is one tree.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from typing import Any

from hivemind.state.run import RunState
from hivemind.state.store import EventStore


@dataclass
class Span:
    name: str
    kind: str  # run | model | tool | note | plan | compact | approval | resume | error
    start: float
    end: float
    status: str = "ok"
    attrs: dict[str, Any] = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)

    @property
    def ms(self) -> float:
        return max(0.0, (self.end - self.start) * 1000)

    def walk(self, depth: int = 0):  # type: ignore[no-untyped-def]
        yield depth, self
        for c in self.children:
            yield from c.walk(depth + 1)


def build_trace(store: EventStore, run_id: str, _depth: int = 0) -> Span:
    evs = store.events(run_id)
    if not evs:
        raise KeyError(run_id)
    state = RunState.fold(run_id, evs)
    first = evs[0]
    root = Span(
        name=f"{first.data.get('agent', 'agent')}: {first.data.get('task', '')[:80]}",
        kind="run",
        start=first.ts,
        end=evs[-1].ts,
        status=state.status.value,
        attrs={**state.summary(), "model": first.data.get("model"), "task": first.data.get("task"),
               "system_prompt": first.data.get("system_prompt"), "answer": state.answer},
    )
    prev_ts = first.ts
    open_tools: dict[str, tuple[Span, Any]] = {}
    for e in evs[1:]:
        d = e.data
        if e.type == "model_responded":
            lat = d.get("latency_ms", 0) / 1000
            msg = d["message"]
            calls = [c["name"] for c in msg.get("tool_calls", [])]
            u = d.get("usage", {})
            root.children.append(Span(
                name=f"step {d['step']} · model → " + (", ".join(calls) if calls else "answer"),
                kind="model", start=max(prev_ts, e.ts - lat) if lat else prev_ts, end=e.ts,
                attrs={"model": d.get("model"), "prompt_tokens": u.get("prompt_tokens"),
                       "completion_tokens": u.get("completion_tokens"), "cost_usd": d.get("cost"),
                       "content": msg.get("content"), "tool_calls": msg.get("tool_calls"),
                       "context_messages": d.get("prompt_messages")},
            ))
        elif e.type == "model_failed":
            root.children.append(Span(name=f"model error (attempt {d.get('attempt', '-')})", kind="error",
                                      start=prev_ts, end=e.ts, status="error", attrs=d))
        elif e.type == "tool_started":
            if d["call_id"] in open_tools:  # started again: the previous attempt died with the process
                old, _ = open_tools.pop(d["call_id"])
                old.status, old.name = "interrupted", old.name + "  (interrupted by crash, re-run safely)"
            sp = Span(name=f"{d['name']}", kind="tool", start=e.ts, end=e.ts, status="running",
                      attrs={"args": d.get("args"), "effect": d.get("effect"), "call_id": d["call_id"],
                             "idempotency_key": d.get("idempotency_key")})
            open_tools[d["call_id"]] = (sp, None)
            root.children.append(sp)
        elif e.type == "tool_finished":
            r = d["result"]
            if r["call_id"] in open_tools:
                sp, _ = open_tools.pop(r["call_id"])
                sp.end = e.ts
            else:  # never started: invalid / denied / recovered
                sp = Span(name=r["name"], kind="tool", start=e.ts, end=e.ts, attrs={"call_id": r["call_id"]})
                root.children.append(sp)
            sp.status = r["status"]
            sp.attrs.update(output=r["output"], attempts=r.get("attempts"), replayed=r.get("replayed"))
            if r.get("replayed"):
                sp.name += "  (reconciled after crash: already done, not re-run)"
            elif r["status"] == "in_doubt":
                sp.name += "  (crashed mid-call: outcome unknown, model told to verify)"
            if d.get("child_run_id") and _depth < 6:
                try:
                    sp.children.append(build_trace(store, d["child_run_id"], _depth + 1))
                except KeyError:
                    pass
        elif e.type in ("note", "plan_updated", "context_compacted", "approval_requested",
                        "approval_resolved", "run_resumed", "cancel_requested"):
            kind = {"note": "note", "plan_updated": "plan", "context_compacted": "compact",
                    "approval_requested": "approval", "approval_resolved": "approval",
                    "run_resumed": "resume", "cancel_requested": "note"}[e.type]
            label = {
                "note": f"note: {d.get('kind', '')}",
                "plan_updated": f"plan ({len(d.get('plan', []))} steps{', upfront' if d.get('source') else ''})",
                "context_compacted": f"context compacted (up to msg {d.get('upto_index')})",
                "approval_requested": f"approval needed: {d.get('name')}",
                "approval_resolved": f"approval {'granted' if d.get('approved') else 'rejected'}",
                "run_resumed": "resumed" + (f" · reconciled {len(d['recovered'])} in-doubt call(s)" if d.get("recovered") else ""),
                "cancel_requested": "cancel requested",
            }[e.type]
            root.children.append(Span(name=label, kind=kind, start=e.ts, end=e.ts, attrs=d,
                                      status="warn" if e.type in ("approval_requested", "run_resumed") else "ok"))
        # tool calls of a still-open batch must not move prev_ts back
        prev_ts = max(prev_ts, e.ts)
    for sp, _ in open_tools.values():
        sp.status = "in_doubt"
    return root


# ── terminal ──────────────────────────────────────────────────────────────────

_ICON = {"ok": "✓", "completed": "✓", "error": "✗", "failed": "✗", "invalid": "?", "denied": "⊘",
         "timeout": "⏱", "in_doubt": "⚠", "interrupted": "↯", "stopped": "■", "warn": "!", "running": "…",
         "awaiting_approval": "⏸"}


def text_tree(root: Span, *, width: int = 100) -> str:
    lines = []
    for depth, sp in root.walk():
        icon = _ICON.get(sp.status, "·")
        extra = ""
        if sp.kind == "model":
            a = sp.attrs
            extra = f"  {a.get('prompt_tokens') or 0}+{a.get('completion_tokens') or 0} tok"
        elif sp.kind == "tool" and sp.attrs.get("attempts", 1) and (sp.attrs.get("attempts") or 1) > 1:
            extra = f"  ({sp.attrs['attempts']} attempts)"
        elif sp.kind == "run":
            a = sp.attrs
            extra = (f"  [{a['steps']} steps · {a['tokens']} tok · ${a['cost_usd']:.4f} · "
                     f"stop={a['stop_reason']}]")
        dur = f"{sp.ms:>8.0f}ms" if sp.kind in ("model", "tool", "run", "error") else " " * 10
        label = ("  " * depth + f"{icon} {sp.name}")[: width - 30]
        lines.append(f"{dur}  {label}{extra}")
        if sp.kind == "tool" and sp.status not in ("ok",) and sp.attrs.get("output"):
            lines.append(" " * 12 + "  " * (depth + 1) + "↳ " + str(sp.attrs["output"]).splitlines()[0][:110])
    return "\n".join(lines)


# ── HTML ──────────────────────────────────────────────────────────────────────


def _flat(root: Span) -> list[dict[str, Any]]:
    out = []
    for depth, sp in root.walk():
        out.append({"name": sp.name, "kind": sp.kind, "start": sp.start, "end": sp.end, "status": sp.status,
                    "depth": depth, "ms": round(sp.ms, 1), "attrs": sp.attrs})
    return out


def to_html(roots: list[Span], title: str = "HiveMind trace") -> str:
    data = [_flat(r) for r in roots]
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    return _HTML.replace("__TITLE__", html.escape(title)).replace("__DATA__", payload)


_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0b0d12;--panel:#12151c;--line:#1f2430;--text:#d7dce5;--dim:#7d8597;--model:#7c9cff;--tool:#3ecf8e;
--err:#ff6b6b;--warn:#ffb454;--note:#a78bfa;--plan:#4fd1c5;--approval:#f6c177;--run:#e5e7eb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}
header{padding:18px 22px;border-bottom:1px solid var(--line);display:flex;gap:28px;align-items:baseline;flex-wrap:wrap}
header h1{font-size:15px;margin:0;font-weight:600;letter-spacing:.3px}header .m{color:var(--dim)}header .m b{color:var(--text);font-weight:600}
main{display:grid;grid-template-columns:minmax(0,1fr) 440px;height:calc(100vh - 62px)}
#rows{overflow:auto;border-right:1px solid var(--line)}
.row{display:grid;grid-template-columns:minmax(260px,38%) 1fr 70px;align-items:center;height:26px;padding:0 12px;cursor:pointer;border-bottom:1px solid #0f1218}
.row:hover{background:#151925}.row.sel{background:#1a2030}
.lbl{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.lbl .i{display:inline-block;width:16px;text-align:center}
.track{position:relative;height:12px;margin:0 10px}.bar{position:absolute;height:12px;border-radius:3px;min-width:2px;opacity:.9}
.tick{position:absolute;width:2px;height:16px;top:-2px;border-radius:1px}
.dur{text-align:right;color:var(--dim)}
.k-run .bar{background:var(--run);opacity:.18}.k-model .bar{background:var(--model)}.k-tool .bar{background:var(--tool)}
.k-error .bar,.s-error .bar,.s-failed .bar,.s-invalid .bar,.s-timeout .bar{background:var(--err)}
.s-denied .bar,.s-in_doubt .bar,.s-interrupted .bar{background:var(--warn)}
.k-note .tick{background:var(--note)}.k-plan .tick{background:var(--plan)}.k-compact .tick{background:var(--note)}
.k-approval .tick{background:var(--approval)}.k-resume .tick{background:var(--warn)}
.c-model{color:var(--model)}.c-tool{color:var(--tool)}.c-error,.c-bad{color:var(--err)}.c-warn{color:var(--warn)}.c-note,.c-compact{color:var(--note)}.c-plan{color:var(--plan)}.c-approval{color:var(--approval)}.c-resume{color:var(--warn)}
#detail{overflow:auto;padding:16px 18px;background:var(--panel)}#detail h2{font-size:13px;margin:0 0 10px}
#detail .kv{color:var(--dim);margin:10px 0 3px;text-transform:uppercase;font-size:10.5px;letter-spacing:.8px}
#detail pre{white-space:pre-wrap;word-break:break-word;background:#0d1016;border:1px solid var(--line);border-radius:6px;padding:9px;margin:0;max-height:420px;overflow:auto}
.tabs{display:flex;gap:8px;padding:10px 12px;border-bottom:1px solid var(--line);flex-wrap:wrap}.tabs button{background:#151925;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit}
.tabs button.on{border-color:var(--model)}
.legend{display:flex;gap:14px;color:var(--dim)}.legend span:before{content:"";display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;background:var(--c)}
</style></head><body>
<header><h1>⬢ __TITLE__</h1><div class="m" id="meta"></div>
<div class="legend"><span style="--c:var(--model)">model</span><span style="--c:var(--tool)">tool</span><span style="--c:var(--err)">error</span><span style="--c:var(--warn)">in doubt / denied</span><span style="--c:var(--note)">runtime note</span><span style="--c:var(--plan)">plan</span></div></header>
<main><div id="rows"><div class="tabs" id="tabs"></div><div id="list"></div></div><div id="detail"><div class="m" style="color:var(--dim)">Click a row to inspect it.</div></div></main>
<script>
const DATA=__DATA__;const ICON={ok:"✓",completed:"✓",error:"✗",failed:"✗",invalid:"?",denied:"⊘",timeout:"⏱",in_doubt:"⚠",interrupted:"↯",stopped:"■",warn:"!",running:"…",awaiting_approval:"⏸"};
let cur=0;const esc=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
function tabs(){const t=document.getElementById("tabs");if(DATA.length<2){t.style.display="none";return}
t.innerHTML=DATA.map((d,i)=>`<button class="${i==cur?"on":""}" onclick="cur=${i};render()">${esc(d[0].name.slice(0,48))}</button>`).join("")}
function render(){tabs();const rows=DATA[cur];const r0=rows[0];const t0=Math.min(...rows.map(r=>r.start)),t1=Math.max(...rows.map(r=>r.end),t0+0.001);const span=t1-t0;
const a=r0.attrs;document.getElementById("meta").innerHTML=`<b>${esc(a.status)}</b> · stop=${esc(a.stop_reason)} · <b>${a.steps}</b> steps · <b>${a.tokens}</b> tokens · <b>$${(+a.cost_usd).toFixed(4)}</b> · ${(span).toFixed(1)}s · ${esc(a.model)}`;
document.getElementById("list").innerHTML=rows.map((r,i)=>{const l=(r.start-t0)/span*100,w=Math.max(.25,(r.end-r.start)/span*100);
const mark=["note","plan","compact","approval","resume"].includes(r.kind)?`<div class="tick" style="left:${l}%"></div>`:`<div class="bar" style="left:${l}%;width:${w}%"></div>`;
const bad=["error","failed","invalid","timeout"].includes(r.status)?"c-bad":["denied","in_doubt","warn","interrupted"].includes(r.status)?"c-warn":"c-"+r.kind;
return `<div class="row k-${r.kind} s-${r.status}" onclick="show(${i},this)"><div class="lbl" style="padding-left:${r.depth*16}px"><span class="i ${bad}">${ICON[r.status]||"·"}</span> ${esc(r.name)}</div><div class="track">${mark}</div><div class="dur">${["note","plan","compact","approval","resume"].includes(r.kind)?"":r.ms.toFixed(0)+"ms"}</div></div>`}).join("");show(0)}
function show(i,el){document.querySelectorAll(".row").forEach(x=>x.classList.remove("sel"));(el||document.querySelector(".row"))?.classList.add("sel");
const r=DATA[cur][i];let h=`<h2>${esc(r.name)}</h2><div style="color:var(--dim)">${r.kind} · ${esc(r.status)}${r.ms?` · ${r.ms.toFixed(0)}ms`:""}</div>`;
for(const [k,v] of Object.entries(r.attrs||{})){if(v===null||v===undefined||v===""||(Array.isArray(v)&&!v.length))continue;const s=typeof v=="string"?v:JSON.stringify(v,null,2);h+=`<div class="kv">${esc(k)}</div><pre>${esc(s)}</pre>`}
document.getElementById("detail").innerHTML=h}
render();
</script></body></html>"""
