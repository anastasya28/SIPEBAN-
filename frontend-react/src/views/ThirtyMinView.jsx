import { useEffect, useMemo, useState } from 'react'
import api from '../api'
import BaseChart from '../components/BaseChart'
import StateBox from '../components/StateBox'
import { useApiResource } from '../hooks/useApiResource'
import { addDaysIso, fmtDate, fmtDateTime, fmtHourMinute, fmtNum } from '../utils/format'
import { expandBlocksToHourly } from '../utils/weather'
import './ThirtyMinView.css'

function todayIso() {
  return new Date().toISOString().slice(0, 10)
}

function rowTimeParts(row) {
  const match = String(row?.timestamp ?? '').match(/(?:T|\s)(\d{1,2}):(\d{2})/)
  const jam = match ? Number(match[1]) : Number(row?.jam)
  const menit = match ? Number(match[2]) : Number(row?.menit)
  return Number.isFinite(jam) && Number.isFinite(menit) ? { jam, menit } : null
}

function formatRowTime(row) {
  const time = rowTimeParts(row)
  return time ? fmtHourMinute(time.jam, time.menit) : '—'
}

function weatherKey(row) {
  const time = rowTimeParts(row)
  return time ? `${time.jam}:${time.menit}` : ''
}

const chartOptions = { plugins: { legend: { display: false } } }
const fetch30Min = (params) => api.getForecast30Min(params)

export default function ThirtyMinView() {
  // ======================================================
  // TANGGAL
  // ======================================================
  const [defDate, setDefDate] = useState(todayIso)
  const [date, setDate] = useState(defDate)
  const isHistoricalDate = Number(date.slice(0, 4)) < 2026

  // ======================================================
  // CUACA (BMKG)
  // ======================================================
  const [coefficients, setCoefficients] = useState({})
  const conditions = useMemo(() => Object.keys(coefficients), [coefficients])
  const [timeBlocks, setTimeBlocks] = useState({})
  const timeBlockLabels = useMemo(() => Object.keys(timeBlocks), [timeBlocks])
  const [blockDraft, setBlockDraft] = useState({})
  const [currentBlocksSource, setCurrentBlocksSource] = useState('')
  const [currentBlocksUpdatedAt, setCurrentBlocksUpdatedAt] = useState('')
  const [bmkgError, setBmkgError] = useState('')
  const [fetchingBmkg, setFetchingBmkg] = useState(false)
  const [savingBlocks, setSavingBlocks] = useState(false)
  const [weatherByHour, setWeatherByHour] = useState({})

  // Parameter opsional dipakai saat state belum ter-update (mis. di loadWeatherSetup).
  function applyWeatherBlocks(blocks, tblocks = timeBlocks, fallback = conditions[0] || 'Cerah') {
    const expanded = expandBlocksToHourly(blocks, tblocks, fallback)
    const next = {}
    for (let hour = 0; hour < 24; hour += 1) {
      const condition = expanded[hour] || fallback
      next[`${hour}:0`] = condition
      next[`${hour}:30`] = condition
    }
    setWeatherByHour(next)
  }

  async function loadWeatherSetup() {
    // dipegang sebagai variabel lokal supaya tetap tersedia di blok catch
    let coefs = {}
    let tblocks = {}
    try {
      const [coefficientRes, blockRes] = await Promise.all([
        api.getWeatherCoefficients(),
        api.getWeatherTimeBlocks(),
      ])
      coefs = coefficientRes.coefficients || {}
      tblocks = blockRes.time_blocks || {}
      setCoefficients(coefs)
      setTimeBlocks(tblocks)

      const current = await api.getCurrentBmkgWeather()
      setCurrentBlocksSource(current.sumber || '')
      setCurrentBlocksUpdatedAt(current.updated_at || '')
      const fallback = Object.keys(coefs)[0] || 'Cerah'
      const draft = {}
      Object.keys(tblocks).forEach((label) => {
        draft[label] = current.blocks?.[label] || fallback
      })
      setBlockDraft(draft)
      applyWeatherBlocks(current.blocks, tblocks, fallback)
    } catch {
      const fallback = Object.keys(coefs)[0] || 'Cerah'
      setBlockDraft((prev) => {
        const next = { ...prev }
        Object.keys(tblocks).forEach((label) => {
          next[label] = next[label] || fallback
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
      await loadWeatherSetup()
    } catch (error) {
      setBmkgError(error.message || 'Gagal menarik data BMKG.')
    } finally {
      setFetchingBmkg(false)
    }
  }

  async function handleSaveBlocks() {
    setSavingBlocks(true)
    setBmkgError('')
    try {
      const blocks = Object.fromEntries(timeBlockLabels.map((label) => [label, blockDraft[label]]))
      const result = await api.ingestBmkgWeather(blocks, 'manual')
      setCurrentBlocksSource(result.sumber || 'manual')
      setCurrentBlocksUpdatedAt(result.updated_at || '')
      applyWeatherBlocks(result.blocks)
    } catch (error) {
      setBmkgError(error.message || 'Gagal menyimpan kondisi cuaca.')
    } finally {
      setSavingBlocks(false)
    }
  }

  const weatherFor = (row) => weatherByHour[weatherKey(row)] || conditions[0] || 'Cerah'
  const adjustedPrediction = (row) =>
    Number(row.prediksi_beban_mw) * (coefficients[weatherFor(row)] ?? 1)

  // ======================================================
  // FORECAST 30 MENIT
  // ======================================================
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetch30Min)

  function applyFilter(d = date) {
    // Ambil hanya titik sumber pada tanggal yang dipilih.
    load({ start: d, end: addDaysIso(d, 1), limit: 60 })
  }
  function resetFilter() {
    setDate(defDate)
    applyFilter(defDate)
  }

  // ======================================================
  // INIT — pakai tanggal pertama yang tersedia di forecast_hourly
  // (forecast/30min dibangun dari sumber yang sama)
  // ======================================================
  useEffect(() => {
    async function init() {
      await loadWeatherSetup()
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
  // DATA SUMBER (tidak membuat slot yang tidak ada)
  // ======================================================
  const sortedRows = useMemo(() => {
    const raw = data?.data || []
    return raw
      .filter((r) => String(r.timestamp).slice(0, 10) === date)
      .sort((a, b) => String(a.timestamp).localeCompare(String(b.timestamp)))
  }, [data, date])

  // ======================================================
  // RINGKASAN
  // ======================================================
  const { peakLoad, baseLoad, avgLoad, peakTime, baseTime } = useMemo(() => {
    if (!sortedRows.length) {
      return { peakLoad: null, baseLoad: null, avgLoad: null, peakTime: '—', baseTime: '—' }
    }
    const values = sortedRows.map((r) => Number(r.prediksi_beban_mw))
    const peak = Math.max(...values)
    const base = Math.min(...values)
    const avg = values.reduce((a, v) => a + v, 0) / values.length
    const peakRow = sortedRows.find((r) => Number(r.prediksi_beban_mw) === peak)
    const baseRow = sortedRows.find((r) => Number(r.prediksi_beban_mw) === base)
    return {
      peakLoad: peak,
      baseLoad: base,
      avgLoad: avg,
      peakTime: peakRow ? formatRowTime(peakRow) : '—',
      baseTime: baseRow ? formatRowTime(baseRow) : '—',
    }
  }, [sortedRows])

  // ======================================================
  // CHART
  // ======================================================
  const chartData = useMemo(() => {
    if (!sortedRows.length) return null
    return {
      labels: sortedRows.map(formatRowTime),
      datasets: [
        {
          label: isHistoricalDate ? 'Beban aktual dan estimasi (MW)' : 'Prediksi Dasar (MW)',
          data: sortedRows.map((row) => Number(row.prediksi_beban_mw)),
          borderColor: '#38bdf8',
          backgroundColor: '#38bdf8',
          borderWidth: 2,
          tension: 0.3,
          spanGaps: true,
          pointRadius: sortedRows.map((row) => (isHistoricalDate && row.is_interpolated ? 2 : 4)),
          pointStyle: 'circle',
          pointBackgroundColor: sortedRows.map((row) => (isHistoricalDate && row.is_interpolated ? '#ffc42d' : '#38bdf8')),
          pointBorderColor: '#38bdf8',
          pointBorderWidth: 1.5,
          fill: false,
        },
        ...(!isHistoricalDate
          ? [{
              label: 'Setelah Cuaca (MW)',
              data: sortedRows.map((row) => adjustedPrediction(row)),
              borderColor: '#ffc42d',
              backgroundColor: '#ffc42d',
              borderWidth: 2,
              tension: 0.3,
              pointRadius: 3,
              fill: false,
            }]
          : []),
      ],
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sortedRows, isHistoricalDate, weatherByHour, coefficients, conditions])

  // ======================================================
  // RENDER
  // ======================================================
  const weatherCard = !isHistoricalDate && (
    <div className="card card-pad weather-card" style={{ marginBottom: 18 }}>
      <div className="card-head">
        <div>
          <div className="card-title">Prakiraan Cuaca Bintan — BMKG</div>
          <div className="card-desc">
            4 kelompok waktu ({timeBlockLabels.join(' / ')}) — sumber terakhir: <strong>{currentBlocksSource || 'belum ada'}</strong>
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
              {conditions.map((condition) => (
                <option key={condition} value={condition}>{condition}</option>
              ))}
            </select>
          </div>
        ))}
      </div>
      <button className="btn btn-ghost btn-sm" style={{ marginTop: 12 }} disabled={savingBlocks} onClick={handleSaveBlocks}>
        {savingBlocks ? 'Menyimpan…' : 'Simpan & Terapkan ke Semua Jam'}
      </button>
    </div>
  )

  let body = null
  if (loading) {
    body = (
      <StateBox
        mode="loading"
        title={isHistoricalDate ? 'Memuat data historis per 30 menit…' : 'Memuat forecast per 30 menit…'}
      />
    )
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
        message={isHistoricalDate ? 'Data aktual tidak tersedia untuk tanggal ini.' : 'Coba pilih tanggal lain dalam periode forecast.'}
      />
    )
  } else if (data && sortedRows.length) {
    body = (
      <>
        {/* GRAFIK */}
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">
                {isHistoricalDate ? 'Beban Historis per 30 Menit' : 'Forecast Beban per 30 Menit'} — {fmtDate(date)}
              </div>
              <div className="card-desc">
                {isHistoricalDate ? 'Titik biru: aktual per jam; titik kuning: estimasi sela.' : 'Line chart — nilai Excel per 30 menit.'}
              </div>
            </div>
          </div>
          {chartData && <BaseChart type="line" data={chartData} options={chartOptions} height={340} />}
        </div>

        {/* RINGKASAN */}
        <div className="summary-grid" style={{ marginBottom: 18 }}>
          <div className="card card-pad summary-item">
            <span className="summary-label">Beban Puncak</span>
            <strong className="summary-value">{fmtNum(peakLoad)} MW</strong>
            <span className="summary-sub">{peakTime}</span>
          </div>
          <div className="card card-pad summary-item">
            <span className="summary-label">Beban Dasar</span>
            <strong className="summary-value">{fmtNum(baseLoad)} MW</strong>
            <span className="summary-sub">{baseTime}</span>
          </div>
          <div className="card card-pad summary-item">
            <span className="summary-label">Rata-rata Hari Ini</span>
            <strong className="summary-value">{fmtNum(avgLoad)} MW</strong>
            <span className="summary-sub">{sortedRows.length} titik sumber</span>
          </div>
        </div>

        {!isHistoricalDate && conditions.length > 0 && (
          <div className="card card-pad weather-card" style={{ marginBottom: 18 }}>
            <div className="card-head">
              <div>
                <div className="card-title">Faktor Penyesuaian Cuaca</div>
                <div className="card-desc">Koefisien aktif dari backend untuk perhitungan prediksi setelah cuaca.</div>
              </div>
            </div>
            <div className="weather-factor-grid" style={{ gridTemplateColumns: `repeat(${conditions.length}, 1fr)` }}>
              {conditions.map((condition) => (
                <div key={condition} className="weather-info">
                  <span>{condition}</span><strong>× {(coefficients[condition] ?? 1).toFixed(2)}</strong>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* TABEL */}
        <div className="card card-pad">
          <div className="card-head">
            <div>
              <div className="card-title">{isHistoricalDate ? 'Beban Historis per 30 Menit' : 'Prediksi Beban per 30 Menit'}</div>
              <div className="card-desc">
                {isHistoricalDate ? 'Aktual pada jam penuh; estimasi pada titik sela.' : 'Tabel menampilkan interval 30 menit dari forecast Excel.'}
              </div>
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Waktu</th>
                  <th>{isHistoricalDate ? 'Beban (MW)' : 'Prediksi Beban (MW)'}</th>
                  <th>Sumber</th>
                  {!isHistoricalDate && <th>Cuaca BMKG</th>}
                  {!isHistoricalDate && <th>Setelah Cuaca (MW)</th>}
                  <th>Status Hari</th>
                </tr>
              </thead>
              <tbody>
                {sortedRows.map((row) => (
                  <tr key={row.timestamp}>
                    <td>{formatRowTime(row)}</td>
                    <td>{fmtNum(row.prediksi_beban_mw)}</td>
                    <td>
                      <span className="chip" style={{ color: 'var(--success-600)' }}>
                        {isHistoricalDate && row.is_interpolated ? 'Estimasi sela' : 'Aktual'}
                      </span>
                    </td>
                    {!isHistoricalDate && (
                      <td>
                        <select
                          className="input weather-select"
                          value={weatherFor(row)}
                          onChange={(e) => {
                            const value = e.target.value
                            setWeatherByHour((w) => ({ ...w, [weatherKey(row)]: value }))
                          }}
                        >
                          {conditions.map((condition) => (
                            <option key={condition} value={condition}>{condition}</option>
                          ))}
                        </select>
                      </td>
                    )}
                    {!isHistoricalDate && <td className="prediction-final">{fmtNum(adjustedPrediction(row))}</td>}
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
    <div className="thirty-page">
      {/* HEADER */}
      <div className="page-head">
        <span className="page-eyebrow">{isHistoricalDate ? 'Historis · Per 30 Menit' : 'Prediksi · Per 30 Menit'}</span>
        <h1 className="page-title">{isHistoricalDate ? 'Beban Historis per 30 Menit' : 'Forecast Beban per 30 Menit'}</h1>
        <p className="page-sub">
          {isHistoricalDate
            ? 'Nilai pada jam penuh berasal dari pengukuran aktual; titik sela merupakan estimasi dari data per jam.'
            : 'Menampilkan profil Excel per 30 menit, termasuk estimasi sela, dengan penyesuaian cuaca BMKG.'}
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

      {/* BMKG tetap digabung di halaman Per 30 Menit; halaman Per Jam tidak dihapus. */}
      {weatherCard}

      {body}
    </div>
  )
}
