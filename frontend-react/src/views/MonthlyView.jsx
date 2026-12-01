import { useEffect, useMemo, useState } from 'react'
import api from '../api'
import AggregatePanel from '../components/AggregatePanel'
import { useApiResource } from '../hooks/useApiResource'
import { fmtNum } from '../utils/format'
import './MonthlyView.css'

// 2021–2025 = AKTUAL, 2026 = FORECAST
const availableYears = [2021, 2022, 2023, 2024, 2025, 2026]

const monthOrder = {
  Januari: 1, Februari: 2, Maret: 3, April: 4, Mei: 5, Juni: 6,
  Juli: 7, Agustus: 8, September: 9, Oktober: 10, November: 11, Desember: 12,
  // backend (app/pipeline/aggregation.py) memakai singkatan 3-huruf
  // untuk kolom nama_bulan (Jan, Feb, Mar, ...), bukan nama lengkap.
  Jan: 1, Feb: 2, Mar: 3, Apr: 4, Mei_: 5, Jun: 6,
  Jul: 7, Agu: 8, Sep: 9, Okt: 10, Nov: 11, Des: 12,
}

// Nama kolom load factor disesuaikan dengan field yang benar-benar dikirim backend:
// `load_factor_persen` (lihat app/pipeline/aggregation.py:_hitung_load_factor).
const columns = [
  { key: 'nama_bulan', label: 'Bulan' },
  { key: 'beban_rata2', label: 'Beban Rata-rata (MW)', fmt: (v) => fmtNum(v) },
  { key: 'beban_maks', label: 'Beban Puncak (MW)', fmt: (v) => fmtNum(v) },
  { key: 'load_factor_persen', label: 'Load Factor', fmt: (v) => (v == null ? '-' : `${fmtNum(v, 2)}%`) },
]

const chartOptions = {
  scales: {
    x: {
      grid: { display: false },
      ticks: {
        font: { family: 'Inter, system-ui, sans-serif', size: 11.5 },
        color: '#8b97a8',
        maxRotation: 0,
        autoSkipPadding: 12,
      },
    },
    y: {
      grid: { color: 'rgba(255,255,255,0.07)' },
      border: { display: false },
      ticks: {
        font: { family: 'Inter, system-ui, sans-serif', size: 11.5 },
        color: '#8b97a8',
      },
      beginAtZero: true,
    },
  },
}

const fetchMonthly = async () => (await api.getForecastMonthly()).data

export default function MonthlyView() {
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetchMonthly)
  useEffect(() => {
    load()
  }, [load])

  const allRows = useMemo(() => data || [], [data])

  const [selectedYear, setSelectedYear] = useState(2026)
  const resetYear = () => setSelectedYear(2026)

  const sortedRows = useMemo(() => {
    const filtered = allRows.filter((row) => {
      const rowYear = Number(
        row.tahun ?? row.year ?? (row.tanggal ? String(row.tanggal).slice(0, 4) : NaN),
      )
      return rowYear === Number(selectedYear)
    })

    // Urutkan Januari → Desember
    return [...filtered].sort((a, b) => {
      const monthA = monthOrder[a.nama_bulan] ?? Number(a.bulan) ?? 0
      const monthB = monthOrder[b.nama_bulan] ?? Number(b.bulan) ?? 0
      return monthA - monthB
    })
  }, [allRows, selectedYear])

  const chartData = useMemo(
    () => ({
      labels: sortedRows.map((r) => r.nama_bulan),
      datasets: [
        {
          type: 'bar',
          label: 'Beban Rata-rata (MW)',
          data: sortedRows.map((r) => r.beban_rata2),
          backgroundColor: '#38bdf8',
          borderRadius: 6,
          maxBarThickness: 40,
        },
        {
          type: 'line',
          label: 'Beban Puncak (MW)',
          data: sortedRows.map((r) => r.beban_maks),
          borderColor: '#ffc42d',
          backgroundColor: '#ffc42d',
          borderWidth: 3,
          tension: 0.3,
          pointRadius: 4,
          pointHoverRadius: 6,
          fill: false,
        },
      ],
    }),
    [sortedRows],
  )

  return (
    <div className="monthly-page">
      <div className="page-head">
        <span className="page-eyebrow">Prediksi · Per Bulan</span>
        <h1 className="page-title">Forecast Beban Bulanan</h1>
        <p className="page-sub">
          Menampilkan trend beban rata-rata, beban puncak, dan load factor
          setiap bulan. Pilih tahun untuk melihat trend beban dari Januari
          hingga Desember.
        </p>
      </div>

      {/* FILTER TAHUN */}
      <div className="card card-pad" style={{ marginBottom: 18 }}>
        <div className="filter-row">
          <div className="field">
            <label>Pilih Tahun</label>
            <select
              className="input"
              value={selectedYear}
              onChange={(e) => setSelectedYear(Number(e.target.value))}
            >
              {availableYears.map((year) => (
                <option key={year} value={year}>{year}</option>
              ))}
            </select>
          </div>

          <button className="btn btn-ghost" onClick={resetYear}>Reset</button>
        </div>

        <p className="dl-hint">Menampilkan trend beban bulanan tahun {selectedYear}.</p>
      </div>

      {/* DATA FORECAST */}
      <AggregatePanel
        loading={loading}
        errorStatus={errorStatus}
        errorMessage={errorMessage}
        loadingLabel="forecast bulanan"
        rows={sortedRows}
        columns={columns}
        chartType="bar"
        chartTitle="Trend Beban Bulanan"
        chartDesc={`MW — batang: rata-rata, garis: puncak · tahun ${selectedYear}`}
        chartData={chartData}
        chartOptions={chartOptions}
      />
    </div>
  )
}
