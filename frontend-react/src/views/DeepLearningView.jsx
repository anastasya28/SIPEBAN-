import { useEffect, useMemo, useState } from 'react'
import api from '../api'
import BaseChart from '../components/BaseChart'
import StateBox from '../components/StateBox'
import { useApiResource } from '../hooks/useApiResource'
import { exportRowsAsCsv, numCsv } from '../utils/csv'
import { fmtDate, fmtDateTime, fmtNum } from '../utils/format'
import './DeepLearningView.css'

// Urutan & warna tetap untuk 7 model (key = nama kolom dari backend).
const MODELS = [
  { key: 'deepar', label: 'DeepAR', color: '#38bdf8' },
  { key: 'dlinear', label: 'DLinear', color: '#4ade80' },
  { key: 'patchtst', label: 'PatchTST', color: '#ffc42d' },
  { key: 'simplefeedforward', label: 'SimpleFeedForward', color: '#fb7185' },
  { key: 'tft', label: 'Temporal Fusion Transformer', color: '#a78bfa' },
  { key: 'tide', label: 'TiDE', color: '#f97316' },
  { key: 'wavenet', label: 'WaveNet', color: '#2dd4bf' },
]

const RESOLUTIONS = [
  { value: 'hourly', label: 'Per Jam' },
  { value: 'daily', label: 'Per Hari (rata-rata)' },
  { value: 'monthly', label: 'Per Bulan (rata-rata)' },
]

const DEFAULT_START = '2026-01-01'
const DEFAULT_END = '2026-01-07'

const fetchDl = (params) => api.getForecastDlModels(params)
const fetchSummary = () => api.getForecastDlSummary()
const fetchMetrics = () => api.getDlBacktestMetrics()

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']

function rowLabel(row, resolution) {
  if (resolution === 'monthly') return `${MONTHS[(row.bulan ?? 1) - 1]} ${row.tahun}`
  if (resolution === 'daily') return fmtDate(row.tanggal)
  return fmtDateTime(row.timestamp)
}

export default function DeepLearningView() {
  const [resolution, setResolution] = useState('hourly')
  const [start, setStart] = useState(DEFAULT_START)
  const [end, setEnd] = useState(DEFAULT_END)
  const [view, setView] = useState('gabungan') // 'gabungan' | 'per-model'
  const [activeModel, setActiveModel] = useState(MODELS[0].key)

  const dl = useApiResource(fetchDl)
  const summary = useApiResource(fetchSummary)
  const metrics = useApiResource(fetchMetrics)

  const apply = (res = resolution, s = start, e = end) => {
    const params = { resolution: res, limit: 20000 }
    if (res !== 'monthly') {
      if (s) params.start = s
      // end inklusif sampai akhir hari tsb (backend memfilter timestamp <= end)
      if (e) params.end = `${e} 23:59:59`
    }
    dl.load(params)
  }

  useEffect(() => {
    apply()
    summary.load()
    metrics.load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const rows = useMemo(() => dl.data?.data || [], [dl.data])
  const hasExcel = rows.length > 0 && 'excel_reference_mw' in rows[0]
  // Model yang benar-benar ada di respons (model yang gagal training tidak punya kolom).
  const availableModels = useMemo(
    () => MODELS.filter((m) => rows.length && m.key in rows[0]),
    [rows],
  )
  const metricRows = useMemo(() => metrics.data?.data || [], [metrics.data])
  const bestModelLabel = metrics.data?.model_terbaik

  const chartData = useMemo(
    () => ({
      labels: rows.map((r) => rowLabel(r, resolution)),
      datasets: [
        ...availableModels.map((m) => ({
          label: m.label,
          data: rows.map((r) => r[m.key]),
          borderColor: m.color,
          backgroundColor: m.color,
          borderWidth: 2,
          tension: 0.25,
          pointRadius: rows.length > 200 ? 0 : 2,
          fill: false,
        })),
        ...(hasExcel
          ? [{
              label: 'Excel (referensi)',
              data: rows.map((r) => r.excel_reference_mw),
              borderColor: '#94a3b8',
              borderDash: [6, 4],
              borderWidth: 2,
              pointRadius: 0,
              fill: false,
            }]
          : []),
      ],
    }),
    [rows, availableModels, hasExcel, resolution],
  )

  const exportCsv = () => {
    const cols = [
      { key: '_waktu', label: 'Waktu', fmt: (_, r) => rowLabel(r, resolution) },
      ...availableModels.map((m) => ({ key: m.key, label: `${m.label} (MW)`, fmt: (v) => numCsv(v, 3) })),
      { key: 'prediksi_beban_mw', label: 'Rata-rata 7 Model (MW)', fmt: (v) => numCsv(v, 3) },
      ...(hasExcel ? [{ key: 'excel_reference_mw', label: 'Excel (MW)', fmt: (v) => numCsv(v, 3) }] : []),
    ]
    exportRowsAsCsv(rows, cols, `prediksi_7_model_dl_${resolution}_${start}_${end}.csv`)
  }

  const activeMeta = MODELS.find((m) => m.key === activeModel) || MODELS[0]
  const bestPerRow = (r) => {
    const vals = availableModels.map((m) => ({ k: m.key, d: Math.abs((r[m.key] ?? NaN) - (r.excel_reference_mw ?? NaN)) }))
      .filter((v) => !Number.isNaN(v.d))
    return vals.length ? vals.sort((a, b) => a.d - b.d)[0].k : null
  }

  let body
  if (dl.loading) {
    body = <StateBox mode="loading" title="Memuat prediksi 7 model…" />
  } else if (dl.errorStatus === 404) {
    body = (
      <StateBox
        mode="empty"
        title="Belum ada hasil 7 model deep learning"
        message="Jalankan training terlebih dahulu agar tabel prediksi tersedia."
        to="/upload-training"
      />
    )
  } else if (dl.errorStatus === 'other') {
    body = <StateBox mode="error" title="Gagal memuat data" message={dl.errorMessage} />
  } else if (!rows.length) {
    body = <StateBox mode="empty" title="Tidak ada data pada rentang ini" message="Ubah rentang tanggal lalu klik Terapkan." />
  } else {
    body = (
      <>
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Perbandingan 7 Model</div>
              <div className="card-desc">MW — satu garis per model{hasExcel ? ', garis putus = Excel' : ''}</div>
            </div>
          </div>
          <BaseChart type="line" data={chartData} height={320} />
        </div>

        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Tabel Prediksi</div>
              <div className="card-desc">{rows.length.toLocaleString('id-ID')} baris · satuan MW</div>
            </div>
            <button className="btn btn-ghost btn-sm" onClick={exportCsv}>Unduh CSV</button>
          </div>

          <div className="tab-row">
            <button className={`btn btn-ghost btn-sm${view === 'gabungan' ? ' is-active' : ''}`} onClick={() => setView('gabungan')}>
              Tabel Gabungan (7 kolom)
            </button>
            <button className={`btn btn-ghost btn-sm${view === 'per-model' ? ' is-active' : ''}`} onClick={() => setView('per-model')}>
              7 Tabel Terpisah
            </button>
          </div>

          {view === 'per-model' && (
            <div className="tab-row">
              {availableModels.map((m) => (
                <button
                  key={m.key}
                  className={`btn btn-ghost btn-sm${activeModel === m.key ? ' is-active' : ''}`}
                  onClick={() => setActiveModel(m.key)}
                >
                  {m.label}
                </button>
              ))}
            </div>
          )}

          <div className="table-wrap table-scroll">
            {view === 'gabungan' ? (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Waktu</th>
                    {availableModels.map((m) => <th key={m.key} className="num">{m.label}</th>)}
                    <th className="num">Rata-rata</th>
                    {hasExcel && <th className="num">Excel</th>}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r, i) => {
                    const best = hasExcel ? bestPerRow(r) : null
                    return (
                      <tr key={i}>
                        <td>{rowLabel(r, resolution)}</td>
                        {availableModels.map((m) => (
                          <td key={m.key} className={`num${best === m.key ? ' best-cell' : ''}`}>{fmtNum(r[m.key])}</td>
                        ))}
                        <td className="num">{fmtNum(r.prediksi_beban_mw)}</td>
                        {hasExcel && <td className="num">{fmtNum(r.excel_reference_mw)}</td>}
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Waktu</th>
                    <th className="num">{activeMeta.label} (MW)</th>
                    {hasExcel && <th className="num">Excel (MW)</th>}
                    {hasExcel && <th className="num">Selisih (MW)</th>}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r, i) => (
                    <tr key={i}>
                      <td>{rowLabel(r, resolution)}</td>
                      <td className="num">{fmtNum(r[activeModel])}</td>
                      {hasExcel && <td className="num">{fmtNum(r.excel_reference_mw)}</td>}
                      {hasExcel && <td className="num">{fmtNum((r[activeModel] ?? NaN) - (r.excel_reference_mw ?? NaN))}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
          {hasExcel && view === 'gabungan' && (
            <p className="dl-hint">Sel hijau = model yang paling dekat dengan Excel pada baris tersebut.</p>
          )}
        </div>
      </>
    )
  }

  return (
    <div className="dl-page">
      <div className="page-head">
        <span className="page-eyebrow">Prediksi · Deep Learning</span>
        <h1 className="page-title">Prediksi 7 Model Deep Learning</h1>
        <p className="page-sub">
          Hasil forecast AutoGluon TimeSeries: DeepAR, DLinear, PatchTST, SimpleFeedForward,
          Temporal Fusion Transformer, TiDE, dan WaveNet.
        </p>
      </div>

      <div className="card card-pad" style={{ marginBottom: 18 }}>
        <div className="filter-row">
          <div className="field">
            <label>Resolusi</label>
            <select
              className="input"
              value={resolution}
              onChange={(e) => {
                const v = e.target.value
                setResolution(v)
                // Per hari/bulan butuh rentang lebih lebar agar tabel tidak kosong.
                if (v === 'hourly') { setStart(DEFAULT_START); setEnd(DEFAULT_END); apply(v, DEFAULT_START, DEFAULT_END) }
                else if (v === 'daily') { setStart('2026-01-01'); setEnd('2026-12-31'); apply(v, '2026-01-01', '2026-12-31') }
                else { apply(v) }
              }}
            >
              {RESOLUTIONS.map((r) => <option key={r.value} value={r.value}>{r.label}</option>)}
            </select>
          </div>

          {resolution !== 'monthly' && (
            <>
              <div className="field">
                <label>Tanggal Mulai</label>
                <input className="input" type="date" value={start} onChange={(e) => setStart(e.target.value)} />
              </div>
              <div className="field">
                <label>Tanggal Akhir</label>
                <input className="input" type="date" value={end} onChange={(e) => setEnd(e.target.value)} />
              </div>
            </>
          )}

          <button className="btn btn-primary" onClick={() => apply()}>Terapkan</button>
          <button
            className="btn btn-ghost"
            onClick={() => { setResolution('hourly'); setStart(DEFAULT_START); setEnd(DEFAULT_END); apply('hourly', DEFAULT_START, DEFAULT_END) }}
          >
            Reset
          </button>
        </div>
        <p className="dl-hint">Rentang per jam sebaiknya ≤ 31 hari agar tabel tetap ringan.</p>
      </div>

      {body}

      {/* RINGKASAN PER MODEL */}
      {summary.data?.data?.length > 0 && (
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">Ringkasan Forecast Tahun 2026 per Model</div>
              <div className="card-desc">Rata-rata, puncak, beban dasar, dan energi tahunan</div>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">Rata-rata (MW)</th>
                  <th className="num">Puncak (MW)</th>
                  <th>Waktu Puncak</th>
                  <th className="num">Beban Dasar (MW)</th>
                  <th className="num">Energi (MWh)</th>
                </tr>
              </thead>
              <tbody>
                {summary.data.data.map((r) => (
                  <tr key={r.key}>
                    <td>{r.model}</td>
                    <td className="num">{fmtNum(r.beban_rata2)}</td>
                    <td className="num">{fmtNum(r.beban_maks)}</td>
                    <td>{fmtDateTime(r.waktu_beban_maks)}</td>
                    <td className="num">{fmtNum(r.beban_min)}</td>
                    <td className="num">{fmtNum(r.energi_mwh, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* AKURASI BACKTEST */}
      {metricRows.length > 0 && (
        <div className="card card-pad">
          <div className="card-head">
            <div>
              <div className="card-title">Akurasi Backtest (150 hari terakhir)</div>
              <div className="card-desc">
                Diurutkan dari MAE terkecil{bestModelLabel ? ` · terbaik: ${bestModelLabel}` : ''}
              </div>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">MAE</th>
                  <th className="num">RMSE</th>
                  <th className="num">MAPE (%)</th>
                  <th className="num">R²</th>
                </tr>
              </thead>
              <tbody>
                {metricRows.map((r, i) => (
                  <tr key={r.Model}>
                    <td className={i === 0 ? 'best-cell' : ''}>{r.Model}</td>
                    <td className="num">{fmtNum(r.MAE)}</td>
                    <td className="num">{fmtNum(r.RMSE)}</td>
                    <td className="num">{fmtNum(r.MAPE)}</td>
                    <td className="num">{fmtNum(r.R2, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
