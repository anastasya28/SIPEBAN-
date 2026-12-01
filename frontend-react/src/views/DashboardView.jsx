import { Link } from 'react-router-dom'
import { useEffect, useMemo } from 'react'
import api from '../api'
import BaseChart from '../components/BaseChart'
import MeterCard from '../components/MeterCard'
import StateBox from '../components/StateBox'
import { useApiResource } from '../hooks/useApiResource'
import { fmtNum, METRIC_META } from '../utils/format'
import './DashboardView.css'

const fetchDashboard = () => api.getDashboard()
const fetchDlBacktestMetrics = () => api.getDlBacktestMetrics()
const holidayChartOptions = {}
const DL_MODELS = [
  'DeepAR',
  'DLinear',
  'PatchTST',
  'SimpleFeedForward',
  'Temporal Fusion Transformer',
  'TiDE',
  'WaveNet',
]

export default function DashboardView() {
  const { data, loading, errorStatus, errorMessage, load } = useApiResource(fetchDashboard)
  const dlBacktest = useApiResource(fetchDlBacktestMetrics)
  useEffect(() => {
    load()
    dlBacktest.load()
  }, [load, dlBacktest.load])

  const metricCards = useMemo(() => {
    if (!data || !data.metrics) return []
    const order = ['MAE', 'RMSE', 'MAPE', 'R2']
    return order
      .filter((k) => data.metrics[k] !== undefined)
      .map((k) => {
        const meta = METRIC_META[k] || { label: k, unit: '', desc: '' }
        return {
          key: k,
          label: meta.label,
          unit: meta.unit,
          desc: meta.desc,
          value: fmtNum(data.metrics[k], k === 'R2' ? 3 : 2),
        }
      })
  }, [data])

  const monthlyChart = useMemo(() => {
    const rows = data?.monthly
    if (!rows || !rows.length) return null
    return {
      labels: rows.map((r) => r.nama_bulan || r.bulan),
      datasets: [
        {
          label: 'Rata-rata (MW)',
          data: rows.map((r) => r.beban_rata2),
          borderColor: '#38bdf8',
          backgroundColor: 'rgba(56,189,248,0.16)',
          fill: true,
          tension: 0.35,
          pointRadius: 2,
        },
        {
          label: 'Puncak (MW)',
          data: rows.map((r) => r.beban_maks),
          borderColor: '#ffc42d',
          backgroundColor: 'rgba(255,196,45,0.14)',
          fill: false,
          tension: 0.35,
          pointRadius: 2,
          borderDash: [4, 3],
        },
      ],
    }
  }, [data])

  const baselineChart = useMemo(() => {
    const rows = data?.baseline_comparison
    if (!rows || !rows.length) return null
    return {
      labels: rows.map((r) => r.Model),
      datasets: [
        {
          label: 'MAE (MW)',
          data: rows.map((r) => r.MAE),
          backgroundColor: rows.map((r) =>
            r.Model && r.Model.toLowerCase().includes('xgboost') ? '#ffc42d' : '#64748b',
          ),
          borderRadius: 6,
          maxBarThickness: 56,
        },
      ],
    }
  }, [data])

  const historicalForecastChart = useMemo(() => {
    const rows = data?.historical_forecast
    if (!rows || !rows.length) return null
    return {
      labels: rows.map((row) => `${row.tahun}-${String(row.bulan).padStart(2, '0')}`),
      datasets: [
        {
          label: 'Aktual (MW)',
          data: rows.map((row) => row.aktual_rata2),
          borderColor: '#38bdf8',
          backgroundColor: 'rgba(56,189,248,0.12)',
          tension: 0.25,
        },
        {
          label: 'Forecast backtest (MW)',
          data: rows.map((row) => row.forecast_rata2),
          borderColor: '#ffc42d',
          backgroundColor: 'rgba(255,196,45,0.12)',
          tension: 0.25,
        },
      ],
    }
  }, [data])

  const holidayChart = useMemo(() => {
    const rows = data?.holiday
    if (!rows || !rows.length) return null
    return {
      labels: rows.map((r) => r.kategori),
      datasets: [
        { label: 'Rata-rata (MW)', data: rows.map((r) => r.beban_rata2), backgroundColor: '#38bdf8' },
        { label: 'Puncak (MW)', data: rows.map((r) => r.beban_maks), backgroundColor: '#ffc42d' },
      ],
    }
  }, [data])

  const horizonChart = useMemo(() => {
    const rows = data?.validation_horizon
    if (!rows || !rows.length) return null
    return {
      labels: rows.map((r) => `${r.horizon_jam} jam`),
      datasets: [
        {
          label: 'RMSE (MW)',
          data: rows.map((r) => r.RMSE),
          borderColor: '#38bdf8',
          backgroundColor: 'rgba(56,189,248,0.16)',
          fill: true,
          tension: 0.3,
          pointRadius: 3,
        },
      ],
    }
  }, [data])

  const dlMetricsByModel = useMemo(
    () => new Map((dlBacktest.data?.data || []).map((row) => [row.Model, row])),
    [dlBacktest.data],
  )
  const dlBestModel = dlBacktest.data?.model_terbaik
  const hasDlMetrics = dlMetricsByModel.size > 0

  let body = null
  if (loading) {
    body = <StateBox mode="loading" title="Memuat ringkasan…" />
  } else if (errorStatus === 404) {
    body = (
      <StateBox
        mode="empty"
        title="Belum ada hasil training"
        message="Upload data mentah dan jalankan training terlebih dahulu untuk melihat dashboard prediksi."
        to="/upload-training"
        toLabel="Upload & mulai training"
      />
    )
  } else if (errorStatus === 'other') {
    body = <StateBox mode="error" title="Gagal memuat dashboard" message={errorMessage} />
  } else if (data) {
    body = (
      <>
        {/* KPI meters */}
        {data.model_terbaik && (
          <p className="kpi-model-note">
            Metrik di bawah dihitung dari model terbaik berdasarkan R² test tertinggi: <strong>{data.model_terbaik}</strong>
          </p>
        )}
        <section className="grid grid-cols-4" style={{ marginBottom: 20 }}>
          {metricCards.map((m) => (
            <MeterCard key={m.key} label={m.label} value={m.value} unit={m.unit} foot={m.desc} />
          ))}
        </section>

        <section className="card card-pad dl-model-comparison" style={{ marginBottom: 20 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Perbandingan 7 Model Deep Learning</div>
              <div className="card-desc">Akurasi backtest AutoGluon TimeSeries pada periode uji</div>
            </div>
            {dlBestModel && <span className="badge badge-best">{dlBestModel} · MAE terbaik</span>}
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>MAE (MW)</th>
                  <th>RMSE (MW)</th>
                  <th>MAPE (%)</th>
                  <th>R²</th>
                </tr>
              </thead>
              <tbody>
                {DL_MODELS.map((model) => {
                  const metrics = dlMetricsByModel.get(model)
                  const isBest = model === dlBestModel && Boolean(metrics)
                  return (
                    <tr key={model} className={isBest ? 'row-best' : ''}>
                      <td>
                        {model}
                        {isBest && <span className="chip chip-best">Terbaik</span>}
                      </td>
                      <td>{fmtNum(metrics?.MAE, 2)}</td>
                      <td>{fmtNum(metrics?.RMSE, 2)}</td>
                      <td>{fmtNum(metrics?.MAPE, 2)}</td>
                      <td>{fmtNum(metrics?.R2, 3)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {!dlBacktest.loading && !hasDlMetrics && (
            <p className="dl-model-status">
              {dlBacktest.errorStatus === 'other'
                ? `Gagal memuat metrik backtest: ${dlBacktest.errorMessage}`
                : 'Metrik belum tersedia. Jalankan training agar tujuh model dapat dievaluasi.'}
              {dlBacktest.errorStatus !== 'other' && (
                <> <Link to="/upload-training">Buka Upload & Training</Link>.</>
              )}
            </p>
          )}
        </section>

        <section className="grid grid-cols-2" style={{ marginBottom: 20 }}>
          <div className="card card-pad">
            <div className="card-head">
              <div>
                <div className="card-title">Tren Bulanan (Tahun Forecast)</div>
                <div className="card-desc">Rata-rata &amp; puncak beban per bulan</div>
              </div>
            </div>
            {monthlyChart && <BaseChart type="line" data={monthlyChart} height={260} />}
          </div>

          <div className="card card-pad">
            <div className="card-head">
              <div>
                <div className="card-title">Model vs Baseline</div>
                <div className="card-desc">MAE (MW) — makin rendah makin baik</div>
              </div>
            </div>
            {baselineChart && <BaseChart type="bar" data={baselineChart} height={260} />}
          </div>
        </section>

        {historicalForecastChart && (
          <section className="card card-pad" style={{ marginBottom: 20 }}>
            <div className="card-head">
              <div>
                <div className="card-title">Backtest Forecast Tahun Sebelumnya</div>
                <div className="card-desc">Perbandingan forecast historis dengan aktual pada periode test yang tersedia</div>
              </div>
            </div>
            <BaseChart type="line" data={historicalForecastChart} height={260} />
          </section>
        )}

        <section className="grid grid-cols-2">
          <div className="card card-pad">
            <div className="card-head">
              <div>
                <div className="card-title">Hari Biasa vs Hari Libur</div>
                <div className="card-desc">Rata-rata &amp; puncak beban (MW)</div>
              </div>
            </div>
            {holidayChart ? (
              <BaseChart type="bar" data={holidayChart} options={holidayChartOptions} height={240} />
            ) : (
              <StateBox mode="empty" title="Data hari libur belum tersedia" />
            )}
          </div>

          <div className="card card-pad">
            <div className="card-head">
              <div>
                <div className="card-title">Akurasi per Horizon Validasi</div>
                <div className="card-desc">RMSE walk-forward pada jarak prediksi (jam)</div>
              </div>
            </div>
            {horizonChart ? (
              <BaseChart type="line" data={horizonChart} height={240} />
            ) : (
              <StateBox mode="empty" title="Data validasi horizon belum tersedia" />
            )}
          </div>
        </section>

        {data.yearly && data.yearly.length > 0 && (
          <section className="card card-pad" style={{ marginTop: 20 }}>
            <div className="card-head">
              <div>
                <div className="card-title">Ringkasan Tahunan</div>
                <div className="card-desc">Total &amp; karakteristik beban hasil forecast</div>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table yearly-dashboard-table">
                <thead>
                  <tr>
                    <th>Tahun</th>
                    <th>Beban Rata-rata (MW)</th>
                    <th>Beban Puncak (MW)</th>
                    <th>Beban Minimum (MW)</th>
                    <th>Total Energi (MWh)</th>
                  </tr>
                </thead>
                <tbody>
                  {data.yearly.map((row) => (
                    <tr key={row.tahun}>
                      <td>{row.tahun}</td>
                      <td>{fmtNum(row.beban_rata2)}</td>
                      <td>{fmtNum(row.beban_maks)}</td>
                      <td>{fmtNum(row.beban_min)}</td>
                      <td>{fmtNum(row.energi_mwh, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </>
    )
  }

  return (
    <div className="dashboard-page">
      <div className="page-head">
        <span className="page-eyebrow">Ringkasan Sistem</span>
        <h1 className="page-title">Dashboard Prediksi Beban Listrik</h1>
        <p className="page-sub">Gambaran umum hasil forecast dan perbandingan akurasi tujuh model deep learning AutoGluon untuk beban PLN UP2D RIAU.</p>
      </div>
      {body}
    </div>
  )
}
