import { useEffect, useState } from 'react'
import api from '../api'
import StateBox from '../components/StateBox'
import { addDaysIso, fmtDateTime, fmtHourMinute, fmtNum } from '../utils/format'
import './QuickCheckView.css'

function todayIso() {
  return new Date().toISOString().slice(0, 10)
}

function currentSlot() {
  const now = new Date()
  return now.getHours() * 2 + (now.getMinutes() >= 30 ? 1 : 0)
}

export default function QuickCheckView() {
  const [date, setDate] = useState(todayIso)
  const [timeSlot, setTimeSlot] = useState(currentSlot)
  const [loading, setLoading] = useState(false)
  const [checked, setChecked] = useState(false)
  const [result, setResult] = useState(null)
  const [errorStatus, setErrorStatus] = useState(null)
  const [errorMessage, setErrorMessage] = useState('')

  async function check() {
    setLoading(true)
    setChecked(true)
    setErrorStatus(null)
    setErrorMessage('')
    setResult(null)
    try {
      // Minta rentang sampai awal hari berikutnya (bukan end = tanggal yang sama),
      // karena sebagian backend memperlakukan "end" sebagai batas 00:00 hari itu —
      // yang membuat hanya jam 00 saja yang pernah terambil. Hasilnya lalu disaring
      // ulang ke tanggal & jam yang benar-benar dipilih di sisi klien.
      const res = await api.getForecast30Min({ start: date, end: addDaysIso(date, 1), limit: 96 })
      const hour = String(Math.floor(timeSlot / 2)).padStart(2, '0')
      const minute = timeSlot % 2 === 0 ? '00' : '30'
      const selectedTimestamp = `${date}T${hour}:${minute}`
      setResult(
        (res.data || []).find(
          (r) => String(r.timestamp).replace(' ', 'T').slice(0, 16) === selectedTimestamp,
        ) || null,
      )
    } catch (e) {
      if (e instanceof api.ApiError && e.status === 404) {
        setErrorStatus(404)
      } else {
        setErrorStatus('other')
        setErrorMessage(e.message)
      }
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    check()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return (
    <div className="quick-page">
      <div className="page-head">
        <span className="page-eyebrow">Alat Cepat</span>
        <h1 className="page-title">Cek Cepat Beban per 30 Menit</h1>
        <p className="page-sub">Pilih tanggal &amp; jam untuk langsung melihat prediksi beban listrik pada momen tersebut.</p>
      </div>

      <div className="grid grid-cols-2" style={{ alignItems: 'flex-start' }}>
        <div className="card card-pad">
          <div className="card-head">
            <div className="card-title">Pilih Waktu</div>
          </div>

          <div className="field" style={{ marginBottom: 12 }}>
            <label>Tanggal</label>
            <input className="input" type="date" value={date} onChange={(e) => setDate(e.target.value)} />
          </div>
          <div className="field" style={{ marginBottom: 16 }}>
            <label>Waktu</label>
            <select className="input" value={timeSlot} onChange={(e) => setTimeSlot(Number(e.target.value))}>
              {Array.from({ length: 48 }, (_, slot) => (
                <option key={slot} value={slot}>
                  {fmtHourMinute(Math.floor(slot / 2), slot % 2 === 0 ? 0 : 30)}
                </option>
              ))}
            </select>
          </div>
          <button
            className="btn btn-accent"
            style={{ width: '100%', justifyContent: 'center' }}
            disabled={loading}
            onClick={check}
          >
            {loading ? 'Mengecek…' : 'Cek Beban Sekarang'}
          </button>

          {errorStatus === 404 ? (
            <StateBox mode="empty" title="Belum ada hasil forecast" to="/upload-training" style={{ marginTop: 12 }} />
          ) : errorStatus === 'other' ? (
            <StateBox mode="error" title="Gagal mengambil data" message={errorMessage} style={{ marginTop: 12 }} />
          ) : checked && !result ? (
            <p className="hint-text">Tidak ada data forecast untuk tanggal &amp; jam tersebut. Coba tanggal lain dalam periode forecast.</p>
          ) : null}
        </div>

        {result ? (
          <div className="meter meter-big">
            <div className="meter-label">
              <span>Prediksi Beban</span>
              <span>{fmtDateTime(result.timestamp)}</span>
            </div>
            <div className="meter-value" style={{ fontSize: 44 }}>
              {fmtNum(result.prediksi_beban_mw)}
              <span className="unit">MW</span>
            </div>
            <div className="meter-foot">
              <span
                className="chip"
                style={{ background: 'rgba(255,255,255,0.08)', borderColor: 'rgba(255,255,255,0.18)', color: '#eaf4fc' }}
              >
                {result.status_hari || (result.is_libur ? 'Hari Libur' : 'Hari Kerja')}
              </span>
            </div>
          </div>
        ) : (
          <div className="card card-pad meter-placeholder">
            <p>Hasil pengecekan beban akan tampil di sini.</p>
          </div>
        )}
      </div>
    </div>
  )
}
