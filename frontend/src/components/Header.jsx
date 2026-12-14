import { useHealthCheck } from '../hooks/useHealthCheck'

export default function Header({ mode = 'pipeline', onModeChange = () => {} }) {
  const { isOnline } = useHealthCheck()

  return (
    <header
      className="flex items-center justify-between px-5 shrink-0"
      style={{
        height: '48px',
        borderBottom: '1px solid var(--border-subtle)',
        backgroundColor: 'var(--bg-surface)',
      }}
    >
      {/* Left — logo */}
      <div className="flex items-center gap-2.5">
        <span
          className="font-mono font-bold text-sm tracking-tight"
          style={{ color: 'var(--accent)' }}
        >
          ⬢ HiveMind
        </span>
        <div
          className="flex items-center rounded-md p-0.5 ml-3 text-xs"
          style={{ backgroundColor: 'var(--bg-raised)', border: '1px solid var(--border-subtle)' }}
          role="tablist"
        >
          {[['pipeline', 'Pipeline'], ['agent', 'Agent']].map(([id, label]) => (
            <button
              key={id}
              role="tab"
              aria-selected={mode === id}
              onClick={() => onModeChange(id)}
              className="px-2.5 py-1 rounded"
              style={{
                backgroundColor: mode === id ? 'var(--bg-hover)' : 'transparent',
                color: mode === id ? 'var(--text-primary)' : 'var(--text-muted)',
              }}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* Right — backend status */}
      <div className="flex items-center gap-2">
        <span
          className="relative flex h-2 w-2"
          aria-label={isOnline ? 'Backend online' : 'Backend offline'}
        >
          {isOnline && (
            <span
              className="animate-ping absolute inline-flex h-full w-full rounded-full opacity-75"
              style={{ backgroundColor: 'var(--stage-completed)' }}
            />
          )}
          <span
            className="relative inline-flex rounded-full h-2 w-2"
            style={{
              backgroundColor: isOnline
                ? 'var(--stage-completed)'
                : 'var(--stage-failed)',
            }}
          />
        </span>
        <span
          className="text-xs"
          style={{ color: 'var(--text-secondary)' }}
        >
          {isOnline ? 'API Connected' : 'API Offline'}
        </span>
      </div>
    </header>
  )
}
