import { useEffect, useMemo, useState } from 'react'
import api from '../api'
import BaseChart from '../components/BaseChart'
import StateBox from '../components/StateBox'
import { useApiResource } from '../hooks/useApiResource'
import { addDaysIso, fmtDate, fmtDateTime, fmtHourMinute, fmtNum } from '../utils/format'
import { expandBlocksToHourly } from '../utils/weather'
import './HourlyView.css'

function todayIso() {
  return new Date().toISOString().slice(0, 10)
}

const weatherKey = (row) => `${row.jam}:${row.menit || 0}`

const fetch30Min = (params) => api.getForecast30Min(params)

export default function HourlyView() {
  // ======================================================
  // TANGGAL
  // ======================================================
  const [defDate, setDefDate] = useState(todayIso)
  const [date, setDate] = useState(defDate)

  // ======================================================
  // FORECAST 30 MENIT
  // ======================================================
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetch30Min)

  function applyFilter(d = date) {
    load({ start: d, end: addDaysIso(d, 1), limit: 60 })
  }
  function resetFilter() {
    setDate(defDate)
    applyFilter(defDate)
  }

  // ======================================================
  // KOEFISIEN CUACA — diambil dari backend (bukan hardcode)
  // ======================================================
  const [coefficients, setCoefficients] = useState({}) // { 'Cerah': 1.00, 'Hujan': 0.95, ... }
  const conditions = useMemo(() => Object.keys(coefficients), [coefficients])

  // ======================================================
  // BLOK WAKTU BMKG
  // ======================================================
  const [timeBlocks, setTimeBlocks] = useState({}) // { '01-07': {start_hour, end_hour}, ... }
  const timeBlockLabels = useMemo(() => Object.keys(timeBlocks), [timeBlocks])
  const [blockDraft, setBlockDraft] = useState({}) // draft yang sedang diedit
  const [currentBlocksSource, setCurrentBlocksSource] = useState('')
  const [currentBlocksUpdatedAt, setCurrentBlocksUpdatedAt] = useState('')
  const [bmkgError, setBmkgError] = useState('')
  const [fetchingBmkg, setFetchingBmkg] = useState(false)
  const [savingBlocks, setSavingBlocks] = useState(false)

  // ======================================================
  // KONDISI CUACA PER 30 MENIT  { '8:0': 'Cerah', '8:30': 'Cerah', ... }
  // ======================================================
  const [weatherByHour, setWeatherByHour] = useState({})

  function applyHourlyFromBlocks(blocks, tblocks, fallback) {
    const expanded = expandBlocksToHourly(blocks, tblocks, fallback)
    const next = {}
    for (let jam = 0; jam < 24; jam++) {
      const condition = expanded[jam] || fallback
      next[`${jam}:0`] = condition
      next[`${jam}:30`] = condition
    }
    setWeatherByHour(next)
  }

  // Parameter opsional: dipakai saat init (state belum ter-update), default ke state saat ini.
  async function loadCurrentBlocks(coefs = coefficients, tblocks = timeBlocks) {
    const fallback = Object.keys(coefs)[0] || 'Cerah'
    const labels = Object.keys(tblocks)
    try {
      const res = await api.getCurrentBmkgWeather()
      setCurrentBlocksSource(res.sumber || '')
      setCurrentBlocksUpdatedAt(res.updated_at || '')
      const draft = {}
      labels.forEach((label) => {
        draft[label] = (res.blocks && res.blocks[label]) || fallback
      })
      setBlockDraft(draft)
      applyHourlyFromBlocks(res.blocks, tblocks, fallback)
    } catch {
      // Belum pernah ada data cuaca di-ingest — pakai default "Cerah" di semua blok.
      setCurrentBlocksSource('')
      setCurrentBlocksUpdatedAt('')
      setBlockDraft((prev) => {
        const next = { ...prev }
        labels.forEach((label) => {
          if (next[label] === undefined) next[label] = fallback
        })
        return next
      })
    }
  }

  async function handleFetchBmkg() {
    setFetchingBmkg(true)
    setBmkgError('')
    try {
      await api.fetchBmkgWeather()
      await loadCurrentBlocks()
    } catch (e) {
      setBmkgError(e.message || 'Gagal menarik data BMKG.')
    } finally {
      setFetchingBmkg(false)
    }
  }

  async function handleSaveBlocks() {
    setSavingBlocks(true)
    setBmkgError('')
    try {
      const blocksPayload = {}
      timeBlockLabels.forEach((label) => {
        blocksPayload[label] = blockDraft[label]
      })
      const res = await api.ingestBmkgWeather(blocksPayload, 'manual')
      setCurrentBlocksSource(res.sumber || 'manual')
      setCurrentBlocksUpdatedAt(res.updated_at || '')
      applyHourlyFromBlocks(res.blocks, timeBlocks, conditions[0] || 'Cerah')
    } catch (e) {
      setBmkgError(e.message || 'Gagal menyimpan kondisi cuaca.')
    } finally {
      setSavingBlocks(false)
    }
  }

  function resetWeather() {
    applyHourlyFromBlocks(currentBlocksSource ? blockDraft : null, timeBlocks, conditions[0] || 'Cerah')
  }

  const weatherFor = (row) => weatherByHour[weatherKey(row)] || conditions[0] || 'Cerah'

  function adjustedPrediction(row) {
    const coefficient = coefficients[weatherFor(row)] ?? 1
    return Number(row.prediksi_beban_mw) * coefficient
  }

  // ======================================================
  // DATA 30 MENIT
  // ======================================================
  const hourlyRows = useMemo(() => {
    const raw = data?.data || []
    const rows = raw.filter((r) => String(r.timestamp).slice(0, 10) === date)
    const bySlot = new Map(rows.map((r) => [`${Number(r.jam)}:${Number(r.menit || 0)}`, r]))
    return Array.from({ length: 48 }, (_, index) => {
      const jam = Math.floor(index / 2)
      const menit = index % 2 === 0 ? 0 : 30
      return bySlot.get(`${jam}:${menit}`) || null
    })
  }, [data, date])
  const sortedRows = useMemo(() => hourlyRows.filter(Boolean), [hourlyRows])

  // ======================================================
  // VERIFIKASI KE BACKEND (POST /api/weather/predict-hourly)
  // ======================================================
  const [verifying, setVerifying] = useState(false)
  const [verifyMessage, setVerifyMessage] = useState('')
  const [verifyHasError, setVerifyHasError] = useState(false)

  async function handleVerify() {
    if (!sortedRows.length) return
    setVerifying(true)
    setVerifyMessage('')
    setVerifyHasError(false)
    try {
      const items = sortedRows.map((row) => ({
        timestamp: row.timestamp,
        kondisi_cuaca: weatherFor(row),
      }))
      const res = await api.predictHourlyWeather(items)
      setVerifyHasError(res.gagal > 0)
      setVerifyMessage(`Backend memverifikasi ${res.berhasil}/${res.total} interval 30 menit sesuai koefisien cuaca aktif.`)
    } catch (e) {
      setVerifyHasError(true)
      setVerifyMessage(e.message || 'Gagal memverifikasi ke backend.')
    } finally {
      setVerifying(false)
    }
  }

  // ======================================================
  // INIT
  // ======================================================
  useEffect(() => {
    async function init() {
      // koefisien & blok waktu — dipegang sebagai variabel lokal karena state belum ter-update
      let coefs = {}
      let tblocks = {}
      await Promise.all([
        api.getWeatherCoefficients()
          .then((res) => { coefs = res.coefficients || {} })
          .catch(() => { /* Backend belum tersedia — biarkan kosong (koefisien 1.00 default). */ }),
        api.getWeatherTimeBlocks()
          .then((res) => { tblocks = res.time_blocks || {} })
          .catch(() => { tblocks = {} }),
      ])
      setCoefficients(coefs)
      setTimeBlocks(tblocks)

      try { await api.fetchBmkgWeather() } catch { /* gunakan data cuaca terakhir */ }
      await loadCurrentBlocks(coefs, tblocks)

      let startDate = date
      try {
        const probe = await api.getForecast30Min({ limit: 1 })
        if (probe?.data?.length) {
          startDate = String(probe.data[0].timestamp).slice(0, 10)
          setDefDate(startDate)
          setDate(startDate)
        }
      } catch {
        // Gunakan tanggal default
      }

      applyFilter(startDate)
    }
    init()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ======================================================
  // CHART 30 MENIT
  // ======================================================
  const chartData = useMemo(() => {
    if (!sortedRows.length) return null
    return {
      labels: Array.from({ length: 48 }, (_, index) => fmtHourMinute(Math.floor(index / 2), index % 2 === 0 ? 0 : 30)),
      datasets: [
        {
          label: 'Prediksi Dasar (XGBoost)',
          data: hourlyRows.map((row) => (row ? Number(row.prediksi_beban_mw) : null)),
          borderColor: '#38bdf8',
          backgroundColor: '#38bdf8',
          borderWidth: 2,
          tension: 0.3,
          pointRadius: 3,
          fill: false,
        },
        {
          label: 'Prediksi Setelah Cuaca',
          data: hourlyRows.map((row) => (row ? adjustedPrediction(row) : null)),
          borderColor: '#ffc42d',
          backgroundColor: '#ffc42d',
          borderWidth: 3,
          tension: 0.3,
          pointRadius: 4,
          pointHoverRadius: 6,
          fill: false,
        },
      ],
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hourlyRows, sortedRows, weatherByHour, coefficients, conditions])

  // ======================================================
  // RENDER
  // ======================================================
  let body = null
  if (loading) {
    body = <StateBox mode="loading" title="Memuat forecast per 30 menit…" />
  } else if (errorStatus === 404) {
    body = (
      <StateBox
        mode="empty"
        title="Belum ada hasil forecast"
        message="Jalankan training terlebih dahulu agar forecast per 30 menit tersedia."
        to="/upload-training"
      />
    )
  } else if (errorStatus === 'other') {
    body = <StateBox mode="error" title="Gagal memuat data" message={errorMessage} />
  } else if (data && !sortedRows.length) {
    body = (
      <StateBox
        mode="empty"
        title="Tidak ada data pada tanggal ini"
        message="Coba pilih tanggal lain dalam periode forecast."
      />
    )
  } else if (data && sortedRows.length) {
    body = (
      <>
        {/* GRAFIK */}
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Forecast Beban per 30 Menit — {fmtDate(date)}</div>
              <div className="card-desc">Line chart — 48 interval prediksi dasar dan prediksi setelah penyesuaian faktor cuaca</div>
            </div>
          </div>
          {chartData && <BaseChart type="line" data={chartData} height={340} />}
        </div>

        {/* INFORMASI KOEFISIEN (dari backend, bukan hardcode) */}
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Faktor Penyesuaian Cuaca</div>
              <div className="card-desc">
                Koefisien aktif dari backend (<code>app/config.py:WEATHER_COEFFICIENTS</code>) —
                ubah di sana untuk mengganti nilai, tanpa retraining model.
              </div>
            </div>
          </div>

          <div
            className="weather-factor-grid"
            style={{ gridTemplateColumns: `repeat(${conditions.length || 1}, 1fr)` }}
          >
            {conditions.map((cond) => (
              <div className="weather-info" key={cond}>
                <span>{cond}</span>
                <strong>× {(coefficients[cond] ?? 1).toFixed(2)}</strong>
              </div>
            ))}
          </div>
        </div>

        {/* TABEL */}
        <div className="card card-pad">
          <div className="card-head">
            <div>
              <div className="card-title">Prediksi Beban &amp; Kondisi Cuaca per 30 Menit</div>
              <div className="card-desc">Kondisi cuaca diterapkan pada setiap interval 30 menit.</div>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button className="btn btn-ghost btn-sm" onClick={resetWeather}>Reset ke Blok BMKG</button>
              <button className="btn btn-primary btn-sm" disabled={verifying} onClick={handleVerify}>
                {verifying ? 'Memverifikasi…' : 'Verifikasi ke Backend'}
              </button>
            </div>
          </div>

          {verifyMessage && (
            <p className={`verify-message${verifyHasError ? ' verify-error' : ''}`}>{verifyMessage}</p>
          )}

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Waktu</th>
                  <th>Waktu</th>
                  <th>Prediksi Dasar (MW)</th>
                  <th>Cuaca</th>
                  <th>Koefisien</th>
                  <th>Prediksi Setelah Cuaca (MW)</th>
                  <th>Status Hari</th>
                </tr>
              </thead>
              <tbody>
                {sortedRows.map((row) => (
                  <tr key={row.timestamp}>
                    <td>{fmtHourMinute(row.jam, row.menit)}</td>
                    <td>{fmtDateTime(row.timestamp)}</td>
                    <td>{fmtNum(row.prediksi_beban_mw)}</td>
                    <td>
                      <select
                        className="input weather-select"
                        value={weatherFor(row)}
                        onChange={(e) => {
                          const value = e.target.value
                          setWeatherByHour((w) => ({ ...w, [weatherKey(row)]: value }))
                        }}
                      >
                        {conditions.map((cond) => (
                          <option key={cond} value={cond}>{cond}</option>
                        ))}
                      </select>
                    </td>
                    <td>{(coefficients[weatherFor(row)] ?? 1).toFixed(2)}</td>
                    <td className="prediction-final">{fmtNum(adjustedPrediction(row))}</td>
                    <td>
                      <span
                        className="chip"
                        style={row.is_libur ? { color: 'var(--warn-600)' } : undefined}
                        title={row.nama_hari_besar || ''}
                      >
                        {row.status_hari || (row.is_libur ? 'Hari Libur' : 'Hari Kerja')}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </>
    )
  }

  return (
    <div className="hourly-page">
      {/* HEADER */}
      <div className="page-head">
        <span className="page-eyebrow">Prediksi · Per 30 Menit</span>
        <h1 className="page-title">Forecast Beban per 30 Menit</h1>
        <p className="page-sub">
          Prediksi beban listrik selama 24 jam pada 48 interval dengan penyesuaian berdasarkan kondisi
          cuaca (terhubung langsung ke <code>/api/weather</code> di backend).
        </p>
      </div>

      {/* FILTER TANGGAL */}
      <div className="card card-pad" style={{ marginBottom: 18 }}>
        <div className="filter-row">
          <div className="field">
            <label>Pilih Tanggal</label>
            <input className="input" type="date" value={date} onChange={(e) => setDate(e.target.value)} />
          </div>
          <button className="btn btn-primary" onClick={() => applyFilter()}>Tampilkan</button>
          <button className="btn btn-ghost" onClick={resetFilter}>Reset</button>
        </div>
      </div>

      {/* BLOK WAKTU BMKG */}
      <div className="card card-pad" style={{ marginBottom: 18 }}>
        <div className="card-head">
          <div>
            <div className="card-title">Prakiraan Cuaca Bintan — BMKG</div>
            <div className="card-desc">
              4 kelompok waktu ({timeBlockLabels.join(' / ')}) — sumber terakhir:{' '}
              <strong>{currentBlocksSource || 'belum ada'}</strong>
              {currentBlocksUpdatedAt && <span> · {fmtDateTime(currentBlocksUpdatedAt)}</span>}
            </div>
          </div>
          <button className="btn btn-accent btn-sm" disabled={fetchingBmkg} onClick={handleFetchBmkg}>
            {fetchingBmkg ? 'Menarik data BMKG…' : 'Tarik Prakiraan BMKG'}
          </button>
        </div>

        {bmkgError && <p className="error-text">{bmkgError}</p>}

        <div className="block-grid">
          {timeBlockLabels.map((label) => (
            <div key={label} className="field">
              <label>Blok {label}</label>
              <select
                className="input"
                value={blockDraft[label] ?? conditions[0] ?? ''}
                onChange={(e) => {
                  const value = e.target.value
                  setBlockDraft((d) => ({ ...d, [label]: value }))
                }}
              >
                {conditions.map((cond) => (
                  <option key={cond} value={cond}>{cond}</option>
                ))}
              </select>
            </div>
          ))}
        </div>

        <button
          className="btn btn-ghost btn-sm"
          style={{ marginTop: 12 }}
          disabled={savingBlocks}
          onClick={handleSaveBlocks}
        >
          {savingBlocks ? 'Menyimpan…' : 'Simpan & Terapkan ke Semua Jam'}
        </button>
      </div>

      {body}
    </div>
  )
}
