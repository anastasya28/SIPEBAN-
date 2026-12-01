import { useEffect, useMemo } from 'react'
import { Link, useLocation } from 'react-router-dom'
import api from '../api'
import BaseChart from '../components/BaseChart'
import StateBox from '../components/StateBox'
import { useApiResource } from '../hooks/useApiResource'
import { fmtNum } from '../utils/format'
import './YearlyView.css'

const chartOptions = {
  responsive: true,
  maintainAspectRatio: false,
  animation: false,
  plugins: {
    legend: { display: false },
    tooltip: { enabled: true },
  },
  scales: {
    x: {
      grid: { display: false },
      ticks: { color: '#8b97a8', font: { size: 11 }, padding: 8 },
      border: { display: false },
    },
    y: {
      beginAtZero: false,
      min: 0,
      max: 1400,
      grid: { color: 'rgba(255,255,255,0.06)' },
      ticks: { color: '#8b97a8', stepSize: 200, padding: 8 },
      border: { display: false },
    },
  },
}

const fetchYearly = async () => (await api.getForecastYearly()).data

export default function YearlyView() {
  const route = useLocation()
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetchYearly)
  useEffect(() => {
    load()
  }, [load])

  const summaryRows = useMemo(() => {
    const rows = [...(data || [])].sort((a, b) => Number(a.tahun) - Number(b.tahun))
    const mapped = rows.map((row) => ({
      ...row,
      tahun: Number(row.tahun),
      beban_rata2: Number(row.beban_rata2 ?? 0),
      beban_maks: Number(row.beban_maks ?? 0),
      beban_min: Number(row.beban_min ?? 0),
      energi_mwh: Number(row.energi_mwh ?? 0),
      isForecast: Number(row.tahun) === 2026,
      growth: null,
    }))

    return mapped.map((row, index) => {
      const prev = index > 0 ? mapped[index - 1] : null
      const growth = prev ? ((row.beban_maks - prev.beban_maks) / prev.beban_maks) * 100 : null
      return { ...row, growth }
    })
  }, [data])

  const chartData = useMemo(
    () => ({
      labels: summaryRows.map((row) => (row.isForecast ? `${row.tahun} (Forecast)` : String(row.tahun))),
      datasets: [
        {
          type: 'bar',
          label: 'Beban puncak (MW)',
          data: summaryRows.map((row) => row.beban_maks),
          backgroundColor: summaryRows.map((row) => (row.isForecast ? '#f2a900' : '#38bdf8')),
          borderRadius: 6,
          borderSkipped: false,
          maxBarThickness: 42,
        },
      ],
    }),
    [summaryRows],
  )

  let body
  if (loading) {
    body = <StateBox mode="loading" title="Memuat ringkasan tahunan…" />
  } else if (errorStatus === 404) {
    body = (
      <StateBox
        mode="empty"
        title="Belum ada hasil forecast"
        message="Jalankan training terlebih dahulu agar data tahunan tersedia."
        to="/upload-training"
      />
    )
  } else if (errorStatus === 'other') {
    body = <StateBox mode="error" title="Gagal memuat data" message={errorMessage} />
  } else if (summaryRows.length) {
    body = (
      <>
        <div className="card chart-card">
          <div className="chart-toolbar">
            <div className="chart-tabs">
              <Link to="/" className={`tab-btn${route.pathname === '/' ? ' active' : ''}`}>Dashboard</Link>
              <Link to="/prediksi/tahun" className={`tab-btn${route.pathname.startsWith('/prediksi/') ? ' active' : ''}`}>Prediksi</Link>
              <Link to="/cek-cepat" className={`tab-btn${['/cek-cepat', '/unduh-data'].includes(route.pathname) ? ' active' : ''}`}>Analisis</Link>
              <Link to="/upload-training" className={`tab-btn${route.pathname === '/upload-training' ? ' active' : ''}`}>Training</Link>
            </div>
            <div className="chart-actions">
              <span className="mini-label">•</span>
              <span className="mini-label">Beban puncak</span>
            </div>
          </div>

          <div className="chart-wrap">
            <BaseChart type="bar" data={chartData} options={chartOptions} height={220} />
          </div>
        </div>

        <div className="card yearly-main-table">
          <div className="table-wrap">
            <table className="data-table yearly-table">
              <colgroup>
                <col style={{ width: '20%' }} />
                <col style={{ width: '20%' }} />
                <col style={{ width: '20%' }} />
                <col style={{ width: '20%' }} />
                <col style={{ width: '20%' }} />
              </colgroup>
              <thead>
                <tr>
                  <th>Tahun</th>
                  <th>Status</th>
                  <th>Beban rata-rata (MW)</th>
                  <th>Beban puncak (MW)</th>
                  <th>Growth (%)</th>
                </tr>
              </thead>
              <tbody>
                {summaryRows.map((row) => (
                  <tr key={row.tahun} className={row.isForecast ? 'is-forecast' : ''}>
                    <td className="year-col">{row.tahun}</td>
                    <td>
                      <span className={`status-pill ${row.isForecast ? 'forecast' : 'actual'}`}>
                        {row.isForecast ? 'Forecast' : 'Aktual'}
                      </span>
                    </td>
                    <td>{fmtNum(row.beban_rata2)}</td>
                    <td>{fmtNum(row.beban_maks)}</td>
                    <td className={`growth-cell ${row.growth === null ? 'neutral' : row.growth >= 0 ? 'up' : 'down'}`}>
                      {row.growth === null
                        ? '—'
                        : `${row.growth >= 0 ? '+' : ''}${fmtNum(Math.abs(row.growth), 2)}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </>
    )
  } else {
    body = <StateBox mode="empty" title="Belum ada data tahunan" />
  }

  return (
    <div className="yearly-page">
      <div className="page-head">
        <h1 className="page-title">Ringkasan Tahunan</h1>
        <p className="page-sub">Total &amp; karakteristik beban hasil forecast</p>
      </div>

      {body}
    </div>
  )
}
