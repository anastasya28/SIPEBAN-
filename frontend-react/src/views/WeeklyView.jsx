import { useEffect, useMemo, useState } from 'react'
import api from '../api'
import BaseChart from '../components/BaseChart'
import StateBox from '../components/StateBox'
import { useApiResource } from '../hooks/useApiResource'
import { fmtNum } from '../utils/format'
import './WeeklyView.css'

const availableYears = [2021, 2022, 2023, 2024, 2025, 2026]

const chartOptions = {
  scales: {
    y: {
      ticks: { stepSize: 100 },
    },
  },
}

// YYYY-MM-DD -> DD/MM
function fmtTanggal(v) {
  if (!v) return '-'
  const s = String(v).slice(0, 10)
  const [, m, d] = s.split('-')
  return d && m ? `${d}/${m}` : s
}

// Sumber: GET /api/results/forecast/weekly — tanggal dan nomor minggu sudah dihitung
// backend (AKTUAL 2021-2025 + FORECAST tahun forecast, lengkap dengan tahun_iso &
// load_factor_persen). Frontend TIDAK menghitung ulang minggu dari data harian supaya
// konsisten dengan endpoint lain & tidak salah di sekitar pergantian tahun.
const fetchWeekly = async () => (await api.getForecastWeekly()).data

export default function WeeklyView() {
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetchWeekly)
  useEffect(() => {
    load()
  }, [load])

  const allRows = useMemo(() => data || [], [data])

  const [selectedYear, setSelectedYear] = useState(2026)
  const resetYear = () => setSelectedYear(2026)

  // Data sudah dihitung backend — di sini tinggal filter tahun & urutkan
  const weekRows = useMemo(() => {
    const year = Number(selectedYear)
    if (!year) return []
    return allRows
      .filter((row) => Number(row.tahun_iso) === year)
      .sort((a, b) => Number(a.minggu_ke_iso) - Number(b.minggu_ke_iso))
  }, [allRows, selectedYear])

  const chartData = useMemo(
    () => ({
      labels: weekRows.map((row) => `Minggu ${row.minggu_ke_iso}`),
      datasets: [
        {
          type: 'bar',
          label: 'Beban Rata-rata (MW)',
          data: weekRows.map((row) => row.beban_rata2),
          backgroundColor: '#38bdf8',
          borderRadius: 6,
          maxBarThickness: 32,
        },
        {
          type: 'line',
          label: 'Beban Puncak (MW)',
          data: weekRows.map((row) => row.beban_maks),
          borderColor: '#ffc42d',
          backgroundColor: '#ffc42d',
          borderWidth: 3,
          tension: 0.3,
          pointRadius: 3,
          pointHoverRadius: 5,
          fill: false,
        },
      ],
    }),
    [weekRows],
  )

  let body
  if (loading) {
    body = <StateBox mode="loading" title="Memuat forecast mingguan…" />
  } else if (errorStatus === 404) {
    body = (
      <StateBox
        mode="empty"
        title="Belum ada hasil forecast"
        message="Jalankan training terlebih dahulu agar data mingguan tersedia."
        to="/upload-training"
      />
    )
  } else if (errorStatus === 'other') {
    body = <StateBox mode="error" title="Gagal memuat data" message={errorMessage} />
  } else if (weekRows.length) {
    body = (
      <>
        {/* GRAFIK */}
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Trend Beban Mingguan — {selectedYear}</div>
              <div className="card-desc">
                MW — batang: beban rata-rata, garis: beban puncak ·
                Periode Minggu–Sabtu ({weekRows[0]?.tipe})
              </div>
            </div>
          </div>
          <BaseChart type="bar" data={chartData} options={chartOptions} height={320} />
        </div>

        {/* TABEL */}
        <div className="card card-pad">
          <div className="card-head">
            <div className="card-title">Tabel Ringkasan Mingguan</div>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Minggu</th>
                  <th>Periode</th>
                  <th>Beban Rata-rata (MW)</th>
                  <th>Beban Puncak (MW)</th>
                  <th>Load Factor</th>
                </tr>
              </thead>
              <tbody>
                {weekRows.map((row) => (
                  <tr key={row.minggu_tahun}>
                    <td>Minggu {row.minggu_ke_iso}</td>
                    <td>{fmtTanggal(row.tanggal_mulai)} – {fmtTanggal(row.tanggal_akhir)}</td>
                    <td>{fmtNum(row.beban_rata2)}</td>
                    <td>{fmtNum(row.beban_maks)}</td>
                    <td>{row.load_factor_persen == null ? '-' : `${fmtNum(row.load_factor_persen, 2)}%`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </>
    )
  } else {
    body = (
      <StateBox
        mode="empty"
        title="Tidak ada data mingguan"
        message="Coba pilih tahun lain yang memiliki data forecast."
      />
    )
  }

  return (
    <div className="weekly-page">
      <div className="page-head">
        <span className="page-eyebrow">Prediksi · Per Minggu</span>
        <h1 className="page-title">Forecast Beban Mingguan</h1>
        <p className="page-sub">
          Menampilkan trend beban listrik per minggu (Minggu–Sabtu). Pilih tahun untuk melihat dan
          membandingkan trend beban antarperiode.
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

        <p className="dl-hint">Menampilkan trend beban mingguan tahun {selectedYear}.</p>
      </div>

      {body}
    </div>
  )
}
