import { Link } from 'react-router-dom'

export default function NotFoundView() {
  return (
    <div className="state-box" style={{ paddingTop: 80 }}>
      <h3>Halaman tidak ditemukan</h3>
      <p>Halaman yang Anda cari tidak tersedia.</p>
      <Link to="/" className="btn btn-primary btn-sm">Kembali ke Dashboard</Link>
    </div>
  )
}
