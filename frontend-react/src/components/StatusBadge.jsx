const MAP = {
  idle: { cls: 'badge-idle', label: 'Belum ada training' },
  pending: { cls: 'badge-running', label: 'Menunggu' },
  running: { cls: 'badge-running', label: 'Training berjalan' },
  success: { cls: 'badge-success', label: 'Model siap' },
  failed: { cls: 'badge-failed', label: 'Training gagal' },
}

// status: idle | pending | running | success | failed
export default function StatusBadge({ status = 'idle' }) {
  const { cls, label } = MAP[status] || MAP.idle
  return (
    <span className={`badge ${cls}`}>
      <span className="badge-dot"></span>
      {label}
    </span>
  )
}
