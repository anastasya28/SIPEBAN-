import { useEffect, useMemo, useState } from 'react'
import api from '../api'
import AggregatePanel from '../components/AggregatePanel'
import { useApiResource } from '../hooks/useApiResource'
import { fmtDate, fmtNum } from '../utils/format'
import './DailyView.css'

// Kolom tabel: hanya tanggal + beban puncak + status hari
const columns = [
  { key: 'tanggal', label: 'Tanggal', fmt: (value) => fmtDate(value) },
  { key: 'beban_maks', label: 'Beban Puncak (MW)', fmt: (value) => fmtNum(value) },
  {
    key: 'status_hari',
    label: 'Status Hari',
    fmt: (value, row) => (row?.nama_hari_besar ? `${value} — ${row.nama_hari_besar}` : value),
  },
]

const chartOptions = {
  scales: {
    y: {
      ticks: { stepSize: 100 },
    },
  },
}

function movingAverage(values, windowSize = 5) {
  if (!values.length) return []
  const half = Math.floor(windowSize / 2)
  return values.map((_, index) => {
    const start = Math.max(0, index - half)
    const end = Math.min(values.length, index + half + 1)
    const slice = values.slice(start, end)
    const sum = slice.reduce((acc, value) => acc + Number(value), 0)
    return sum / slice.length
  })
}

const fetchDaily = async () => (await api.getForecastDaily()).data

export default function DailyView() {
  // ===== Ambil data forecast harian =====
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetchDaily)
  useEffect(() => {
    load()
  }, [load])

  const allRows = useMemo(() => data || [], [data])

  // ===== Filter bulan (format YYYY-MM) =====
  const [selectedMonth, setSelectedMonth] = useState('')

  const firstAvailableMonth = () => (allRows.length ? String(allRows[0].tanggal).slice(0, 7) : '')

  // Default ke bulan pertama yang tersedia begitu data masuk
  useEffect(() => {
    setSelectedMonth((current) => current || firstAvailableMonth())
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [allRows])

  const resetMonth = () => setSelectedMonth(firstAvailableMonth())

  const filteredRows = useMemo(() => {
    if (!selectedMonth) return allRows
    return allRows
      .filter((row) => String(row.tanggal).slice(0, 10).slice(0, 7) === selectedMonth)
      .sort((a, b) => String(a.tanggal).localeCompare(String(b.tanggal)))
  }, [allRows, selectedMonth])

  const chartDesc = selectedMonth
    ? `MW — beban puncak per hari · bulan ${selectedMonth}`
    : 'MW — beban puncak per hari'

  const chartData = useMemo(() => {
    const rawValues = filteredRows.map((row) => Number(row.beban_maks))
    return {
      labels: filteredRows.map((row) => fmtDate(row.tanggal)),
      datasets: [
        {
          type: 'bar',
          label: 'Beban Puncak (MW)',
          data: movingAverage(rawValues, 5),
          backgroundColor: '#38bdf8',
          borderRadius: 6,
          maxBarThickness: 28,
        },
      ],
    }
  }, [filteredRows])

  return (
    <div className="daily-page">
      <div className="page-head">
        <span className="page-eyebrow">Prediksi · Per Hari</span>
        <h1 className="page-title">Forecast Beban Harian</h1>
        <p className="page-sub">
          Menampilkan beban puncak listrik setiap hari. Pilih bulan untuk
          melihat beban puncak dari awal hingga akhir bulan.
        </p>
      </div>

      {/* FILTER BULAN */}
      <div className="card card-pad" style={{ marginBottom: 18 }}>
        <div className="filter-row">
          <div className="field">
            <label>Pilih Bulan</label>
            <input
              className="input"
              type="month"
              value={selectedMonth}
              onChange={(e) => setSelectedMonth(e.target.value)}
            />
          </div>

          <button className="btn btn-ghost" onClick={resetMonth}>
            Reset (Bulan Awal Forecast)
          </button>
        </div>

        {selectedMonth && (
          <p className="dl-hint">Menampilkan beban puncak harian pada bulan {selectedMonth}.</p>
        )}
      </div>

      {/* HASIL FORECAST */}
      <AggregatePanel
        loading={loading}
        errorStatus={errorStatus}
        errorMessage={errorMessage}
        loadingLabel="forecast harian"
        rows={filteredRows}
        columns={columns}
        chartType="bar"
        chartTitle="Beban Puncak per Hari"
        chartDesc={chartDesc}
        chartData={chartData}
        chartOptions={chartOptions}
      />
    </div>
  )
}
