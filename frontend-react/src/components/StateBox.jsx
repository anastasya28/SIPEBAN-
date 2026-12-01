import { Link } from 'react-router-dom'

// mode: 'loading' | 'empty' | 'error'
export default function StateBox({
  mode = 'empty',
  title = 'Belum ada data',
  message = '',
  to = '',
  toLabel = 'Mulai training',
  style,
}) {
  return (
    <div className="state-box" style={style}>
      {mode === 'loading' ? (
        <div className="spinner" aria-label="Memuat"></div>
      ) : mode === 'empty' ? (
        <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" strokeWidth="1.6">
          <path d="M13 2 5 14h6l-1 8 9-13h-6z" strokeLinejoin="round" strokeLinecap="round" />
        </svg>
      ) : (
        <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#fb7185" strokeWidth="1.6">
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v5M12 16h.01" strokeLinecap="round" />
        </svg>
      )}
      <h3>{title}</h3>
      {message && <p>{message}</p>}
      {to && (
        <Link to={to} className="btn btn-primary btn-sm" style={{ marginTop: 6 }}>
          {toLabel}
        </Link>
      )}
    </div>
  )
}
