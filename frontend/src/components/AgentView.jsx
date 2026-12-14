import { useEffect, useMemo, useRef, useState } from 'react'

// ── AgentView ─────────────────────────────────────────────────────────
// Live view of a hivemind runtime run: every model step, tool call,
// observation, plan update and recovery event, streamed over SSE from
// /api/v1/agent/runs/{id}/events (history is replayed first, so a
// refresh or a resumed-after-crash run renders identically).
// ──────────────────────────────────────────────────────────────────────

const BASE = '/api/v1/agent/runs'

const STATUS_COLOR = {
  ok: 'var(--stage-completed)',
  completed: 'var(--stage-completed)',
  error: 'var(--stage-failed)',
  failed: 'var(--stage-failed)',
  invalid: 'var(--stage-failed)',
  timeout: 'var(--stage-failed)',
  denied: 'var(--stage-critiquing)',
  in_doubt: 'var(--stage-critiquing)',
  stopped: 'var(--stage-critiquing)',
  running: 'var(--stage-researching)',
  awaiting_approval: 'var(--stage-critiquing)',
}

function fold(events) {
  // The same idea as the runtime's RunState.fold, just for display.
  const s = { steps: [], plan: null, status: 'running', answer: null, tokens: 0, cost: 0, task: '', notes: 0 }
  const byCall = {}
  for (const e of events) {
    const d = e.data
    if (e.type === 'run_started') s.task = d.task
    else if (e.type === 'model_responded') {
      const u = d.usage || {}
      s.tokens += (u.prompt_tokens || 0) + (u.completion_tokens || 0)
      s.cost += d.cost || 0
      const step = { kind: 'step', n: d.step, thought: d.message.content, calls: [], latency: d.latency_ms }
      for (const c of d.message.tool_calls || []) {
        const call = { id: c.id, name: c.name, args: c.arguments, status: 'running', output: null }
        byCall[c.id] = call
        step.calls.push(call)
      }
      s.steps.push(step)
    } else if (e.type === 'tool_finished') {
      const r = d.result
      const call = byCall[r.call_id] || { id: r.call_id, name: r.name, args: '' }
      Object.assign(call, { status: r.status, output: r.output, attempts: r.attempts, child: d.child_run_id })
      if (d.child_usage) {
        s.tokens += (d.child_usage.prompt_tokens || 0) + (d.child_usage.completion_tokens || 0)
        s.cost += d.child_cost || 0
      }
    } else if (e.type === 'plan_updated') s.plan = d.plan
    else if (e.type === 'note') { s.notes += 1; s.steps.push({ kind: 'note', text: d.text, noteKind: d.kind }) }
    else if (e.type === 'run_resumed') s.steps.push({ kind: 'note', text: `Resumed${d.recovered?.length ? `, reconciled ${d.recovered.length} in-doubt call(s)` : ''}`, noteKind: 'resume' })
    else if (e.type === 'model_failed') s.steps.push({ kind: 'note', text: `Model error: ${d.error}`, noteKind: 'error' })
    else if (e.type === 'context_compacted') s.steps.push({ kind: 'note', text: 'Context compacted (older turns summarised)', noteKind: 'compact' })
    else if (e.type === 'run_finished') { s.status = d.status; s.answer = d.answer; s.stop = d.stop_reason }
  }
  return s
}

function useRunEvents(runId) {
  // Events are tagged with the run they belong to, so switching runs never
  // shows a stale list (and no setState-in-effect reset is needed).
  const [store, setStore] = useState({ id: null, events: [] })
  useEffect(() => {
    if (!runId) return
    const es = new EventSource(`${BASE}/${runId}/events`)
    const onAny = (msg) => {
      try {
        const e = JSON.parse(msg.data)
        setStore((prev) => (prev.id === runId ? { id: runId, events: [...prev.events, e] } : { id: runId, events: [e] }))
      } catch { /* ignore malformed frames */ }
    }
    const types = ['run_started', 'model_responded', 'model_failed', 'tool_started', 'tool_finished', 'note',
      'plan_updated', 'context_compacted', 'approval_requested', 'approval_resolved', 'run_resumed', 'run_finished']
    types.forEach((t) => es.addEventListener(t, onAny))
    es.addEventListener('run_finished', () => es.close())
    es.onerror = () => es.close()
    return () => es.close()
  }, [runId])
  return store.id === runId ? store.events : []
}

function Pill({ status }) {
  return (
    <span className="text-[10px] font-mono px-1.5 py-0.5 rounded"
      style={{ color: STATUS_COLOR[status] || 'var(--text-muted)', border: `1px solid ${STATUS_COLOR[status] || 'var(--border-subtle)'}` }}>
      {status}
    </span>
  )
}

function ToolCall({ call }) {
  const [open, setOpen] = useState(false)
  let args = call.args
  try { args = JSON.stringify(JSON.parse(call.args)) } catch { /* raw */ }
  return (
    <div className="rounded-md text-xs font-mono" style={{ backgroundColor: 'var(--bg-raised)', border: '1px solid var(--border-subtle)' }}>
      <button className="w-full flex items-center gap-2 px-2.5 py-1.5 text-left" onClick={() => setOpen(!open)}>
        <span style={{ color: 'var(--accent)' }}>{call.name}</span>
        <span className="truncate flex-1" style={{ color: 'var(--text-muted)' }}>{args}</span>
        {call.attempts > 1 && <span style={{ color: 'var(--text-muted)' }}>×{call.attempts}</span>}
        <Pill status={call.status} />
      </button>
      {open && call.output && (
        <pre className="px-2.5 pb-2 whitespace-pre-wrap break-words max-h-72 overflow-auto" style={{ color: 'var(--text-secondary)' }}>
          {call.output}
        </pre>
      )}
    </div>
  )
}

export default function AgentView() {
  const [query, setQuery] = useState('')
  const [runs, setRuns] = useState([])
  const [runId, setRunId] = useState(() => new URLSearchParams(window.location.search).get('run'))
  const [error, setError] = useState(null)
  const events = useRunEvents(runId)
  const s = useMemo(() => fold(events), [events])
  const bottom = useRef(null)

  const refresh = () => fetch(BASE).then((r) => r.json()).then(setRuns).catch(() => {})
  useEffect(() => { refresh() }, [s.status])
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth' }) }, [events.length])

  const start = async () => {
    setError(null)
    try {
      const r = await fetch(BASE, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query }) })
      if (!r.ok) throw new Error(await r.text())
      const { run_id } = await r.json()
      setRunId(run_id)
      setQuery('')
      refresh()
    } catch (e) { setError(String(e.message || e)) }
  }

  return (
    <div className="flex flex-1 min-h-0">
      {/* Left: composer + runs */}
      <aside className="hidden lg:flex flex-col w-[280px] shrink-0 p-4 gap-4" style={{ borderRight: '1px solid var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}>
        <div className="flex flex-col gap-2">
          <textarea value={query} onChange={(e) => setQuery(e.target.value)} rows={4}
            onKeyDown={(e) => { if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && query.trim()) start() }}
            placeholder="Ask the research agent…"
            className="w-full text-sm rounded-lg p-3 resize-none outline-none"
            style={{ backgroundColor: 'var(--bg-raised)', color: 'var(--text-primary)', border: '1px solid var(--border-subtle)' }} />
          <button onClick={start} disabled={!query.trim()} className="text-sm font-medium rounded-lg py-2 disabled:opacity-40"
            style={{ backgroundColor: 'var(--accent)', color: 'var(--bg-base)' }}>Run agent</button>
          {error && <p className="text-xs" style={{ color: 'var(--stage-failed)' }}>{error}</p>}
        </div>
        <div className="flex flex-col gap-1 overflow-y-auto">
          <p className="text-[11px] uppercase tracking-wider" style={{ color: 'var(--text-muted)' }}>Runs</p>
          {runs.map((r) => (
            <button key={r.run_id} onClick={() => setRunId(r.run_id)}
              className="text-left text-xs rounded-md px-2 py-1.5"
              style={{ backgroundColor: r.run_id === runId ? 'var(--bg-hover)' : 'transparent', color: 'var(--text-secondary)' }}>
              <div className="truncate">{r.task}</div>
              <div className="font-mono text-[10px]" style={{ color: STATUS_COLOR[r.status] || 'var(--text-muted)' }}>{r.status}</div>
            </button>
          ))}
        </div>
      </aside>

      {/* Center: live timeline */}
      <main className="flex-1 min-w-0 overflow-y-auto p-6 flex flex-col gap-3">
        {!runId && (
          <div className="m-auto text-center max-w-md" style={{ color: 'var(--text-muted)' }}>
            <p className="text-sm">The agent decides its own steps: what to search, when to re-query, when to ask the fact-checker, when to stop.</p>
            <p className="text-xs mt-2">Every step is durable. Kill the server mid-run and it resumes on restart.</p>
          </div>
        )}
        {runId && <h2 className="text-sm font-medium" style={{ color: 'var(--text-primary)' }}>{s.task}</h2>}
        {s.steps.map((st, i) => st.kind === 'note' ? (
          <div key={i} className="text-xs italic pl-3" style={{ color: st.noteKind === 'error' ? 'var(--stage-failed)' : 'var(--stage-evaluating)', borderLeft: '2px solid var(--border-subtle)' }}>
            {st.text}
          </div>
        ) : (
          <div key={i} className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2 text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
              <span>step {st.n}</span><span>·</span><span>{Math.round(st.latency || 0)}ms</span>
            </div>
            {st.thought && <p className="text-sm whitespace-pre-wrap" style={{ color: 'var(--text-secondary)' }}>{st.thought}</p>}
            {st.calls.map((c) => <ToolCall key={c.id} call={c} />)}
          </div>
        ))}
        {s.answer && (
          <article className="mt-2 rounded-lg p-4 text-sm whitespace-pre-wrap" style={{ backgroundColor: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', color: 'var(--text-primary)' }}>
            {s.answer}
          </article>
        )}
        <div ref={bottom} />
      </main>

      {/* Right: status, plan, metrics */}
      {runId && (
        <aside className="hidden lg:flex flex-col w-[300px] shrink-0 p-4 gap-4 overflow-y-auto" style={{ borderLeft: '1px solid var(--border-subtle)', backgroundColor: 'var(--bg-surface)' }}>
          <div className="flex items-center justify-between">
            <Pill status={s.status} />
            <a href={`${BASE}/${runId}/trace`} target="_blank" rel="noreferrer" className="text-xs underline" style={{ color: 'var(--accent)' }}>Open trace ↗</a>
          </div>
          <dl className="grid grid-cols-2 gap-y-1 text-xs font-mono" style={{ color: 'var(--text-secondary)' }}>
            <dt style={{ color: 'var(--text-muted)' }}>steps</dt><dd>{s.steps.filter((x) => x.kind === 'step').length}</dd>
            <dt style={{ color: 'var(--text-muted)' }}>tokens</dt><dd>{s.tokens.toLocaleString()}</dd>
            <dt style={{ color: 'var(--text-muted)' }}>cost</dt><dd>${s.cost.toFixed(4)}</dd>
            <dt style={{ color: 'var(--text-muted)' }}>runtime notes</dt><dd>{s.notes}</dd>
            {s.stop && <><dt style={{ color: 'var(--text-muted)' }}>stop</dt><dd>{s.stop}</dd></>}
          </dl>
          {s.plan && (
            <div>
              <p className="text-[11px] uppercase tracking-wider mb-2" style={{ color: 'var(--text-muted)' }}>Plan</p>
              <ol className="flex flex-col gap-1.5 text-xs">
                {s.plan.map((p) => (
                  <li key={p.id} className="flex gap-2" style={{ color: p.status === 'done' ? 'var(--text-muted)' : 'var(--text-secondary)' }}>
                    <span className="font-mono" style={{ color: STATUS_COLOR[p.status === 'done' ? 'ok' : p.status === 'in_progress' ? 'running' : p.status] || 'var(--text-muted)' }}>
                      {p.status === 'done' ? '✓' : p.status === 'in_progress' ? '▸' : p.status === 'failed' ? '✗' : '○'}
                    </span>
                    <span className={p.status === 'done' ? 'line-through' : ''}>{p.description}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}
        </aside>
      )}
    </div>
  )
}
