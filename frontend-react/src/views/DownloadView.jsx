import { useEffect, useState } from 'react'
import api from '../api'
import { exportRowsAsCsv, numCsv } from '../utils/csv'
import { fmtDate, fmtDateTime, fmtNum } from '../utils/format'
import './DownloadView.css'

const INITIAL_STATE = {
  hourly: { loading: false, error: '' },
  daily: { loading: false, error: '' },
  weekly: { loading: false, error: '' },
  monthly: { loading: false, error: '' },
  yearly: { loading: false, error: '' },
  test: { loading: false, error: '' },
  fi: { loading: false, error: '' },
}

const pickRows = (res) =>
  Array.isArray(res) ? res : res?.data || res?.predictions || res?.test_predictions || res?.results || []

export default function DownloadView() {
  const [testPreview, setTestPreview] = useState([])
  const [testPreviewError, setTestPreviewError] = useState('')
  const [state, setState] = useState(INITIAL_STATE)

  const patch = (key, values) =>
    setState((s) => ({ ...s, [key]: { ...s[key], ...values } }))

  useEffect(() => {
    async function loadTestPreview() {
      try {
        const result = await api.getTestPredictions({ limit: 25 })
        setTestPreview(result?.data || [])
      } catch (error) {
        if (!(error instanceof api.ApiError && error.status === 404)) {
          setTestPreviewError(error?.message || 'Gagal memuat tabel prediksi test set.')
        }
      }
    }
    loadTestPreview()
  }, [])

  async function runDownload(key, fetchFn, columns, filename) {
    patch(key, { loading: true, error: '' })
    try {
      const rows = await fetchFn()
      const ok = exportRowsAsCsv(rows, columns, filename)
      if (!ok) {
        patch(key, { error: 'Tidak ada data untuk diunduh. Jalankan training terlebih dahulu.' })
      }
    } catch (e) {
      if (e instanceof api.ApiError && e.status === 404) {
        patch(key, { error: 'Belum ada hasil forecast. Jalankan training terlebih dahulu.' })
      } else {
        patch(key, { error: e?.message || 'Gagal mengunduh data.' })
      }
    } finally {
      patch(key, { loading: false })
    }
  }

  function downloadHourly() {
    patch('hourly', { loading: true, error: '' })
    try {
      window.open(api.downloadUrl('forecast_hourly.csv'), '_blank')
    } catch (e) {
      patch('hourly', { error: e?.message || 'Gagal membuka file forecast per jam.' })
    } finally {
      patch('hourly', { loading: false })
    }
  }

  const downloadDaily = () =>
    runDownload(
      'daily',
      async () => (await api.getForecastDaily()).data,
      [
        { key: 'tanggal', label: 'Tanggal', fmt: (v) => fmtDate(v) },
        { key: 'beban_rata2', label: 'Rata-rata (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_maks', label: 'Puncak (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_min', label: 'Minimum (MW)', fmt: (v) => numCsv(v) },
        { key: 'energi_mwh', label: 'Energi (MWh)', fmt: (v) => numCsv(v, 0) },
      ],
      'prediksi_beban_per_hari.csv',
    )

  const downloadWeekly = () =>
    runDownload(
      'weekly',
      async () => (await api.getForecastWeekly()).data,
      [
        { key: 'minggu_tahun', label: 'Minggu' },
        { key: 'tanggal_mulai', label: 'Mulai', fmt: (v) => fmtDate(v) },
        { key: 'tanggal_akhir', label: 'Akhir', fmt: (v) => fmtDate(v) },
        { key: 'beban_rata2', label: 'Rata-rata (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_maks', label: 'Puncak (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_min', label: 'Minimum (MW)', fmt: (v) => numCsv(v) },
        { key: 'energi_mwh', label: 'Energi (MWh)', fmt: (v) => numCsv(v, 0) },
      ],
      'prediksi_beban_per_minggu.csv',
    )

  const downloadMonthly = () =>
    runDownload(
      'monthly',
      async () => (await api.getForecastMonthly()).data,
      [
        { key: 'nama_bulan', label: 'Bulan' },
        { key: 'beban_rata2', label: 'Rata-rata (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_maks', label: 'Puncak (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_min', label: 'Minimum (MW)', fmt: (v) => numCsv(v) },
        { key: 'energi_mwh', label: 'Energi (MWh)', fmt: (v) => numCsv(v, 0) },
      ],
      'prediksi_beban_per_bulan.csv',
    )

  const downloadYearly = () =>
    runDownload(
      'yearly',
      async () => (await api.getForecastYearly()).data,
      [
        { key: 'tahun', label: 'Tahun' },
        { key: 'beban_rata2', label: 'Rata-rata (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_maks', label: 'Puncak (MW)', fmt: (v) => numCsv(v) },
        { key: 'beban_min', label: 'Minimum (MW)', fmt: (v) => numCsv(v) },
        { key: 'energi_mwh', label: 'Energi (MWh)', fmt: (v) => numCsv(v, 0) },
      ],
      'prediksi_beban_per_tahun.csv',
    )

  const downloadTest = () =>
    runDownload(
      'test',
      async () => {
        let res
        try {
          res = await api.getTestPredictions()
        } catch (e) {
          if (e instanceof api.ApiError && e.status === 404) throw e
          res = await api.getTestPredictions({ limit: 100000 })
        }

        let rows = pickRows(res)
        const total = res?.total ?? res?.count

        if (!Array.isArray(res) && typeof total === 'number' && rows.length < total) {
          try {
            const res2 = await api.getTestPredictions({ limit: Math.max(total, 100000) })
            const rows2 = pickRows(res2)
            if (rows2.length > rows.length) rows = rows2
          } catch {
            // Gunakan hasil pertama jika percobaan kedua gagal.
          }
        }
        return rows
      },
      null,
      'hasil_prediksi_test_set.csv',
    )

  const downloadFeatureImportance = () =>
    runDownload(
      'fi',
      async () => {
        const res = await api.getFeatureImportance()
        const rows = res?.feature_importance || res?.data || res || []
        return [...rows].sort((a, b) => (b.importance ?? 0) - (a.importance ?? 0))
      },
      [
        { key: 'fitur', label: 'Fitur' },
        { key: 'importance', label: 'Importance', fmt: (v) => numCsv(v, 4) },
      ],
      'feature_importance.csv',
    )

  // Satu kartu unduhan. `hint` memakai paragraf; tanpa hint dipakai spacer.
  const renderCard = ({ stateKey, title, desc, hint, onClick, label }) => (
    <div key={stateKey} className="card card-pad dl-card">
      <div className="card-head">
        <div>
          <div className="card-title">{title}</div>
          <div className="card-desc">{desc}</div>
        </div>
      </div>

      {hint ? <p className="dl-hint">{hint}</p> : <div className="dl-spacer"></div>}

      <button
        className="btn btn-primary"
        style={{ width: '100%', justifyContent: 'center' }}
        disabled={state[stateKey].loading}
        onClick={onClick}
      >
        {state[stateKey].loading ? 'Menyiapkan…' : label}
      </button>

      {state[stateKey].error && <p className="dl-error">{state[stateKey].error}</p>}
    </div>
  )

  const cards = [
    {
      stateKey: 'hourly',
      title: 'Prediksi per Jam',
      desc: 'Timestamp, beban prediksi (MW), jam, status hari',
      hint: 'Mengunduh seluruh periode forecast per jam (1 tahun penuh), tanpa filter tanggal.',
      onClick: downloadHourly,
      label: 'Unduh CSV Per Jam',
    },
    {
      stateKey: 'daily',
      title: 'Prediksi per Hari',
      desc: 'Rata-rata, puncak, minimum, dan total energi harian',
      onClick: downloadDaily,
      label: 'Unduh CSV Per Hari',
    },
    {
      stateKey: 'weekly',
      title: 'Prediksi per Minggu',
      desc: 'Agregasi mingguan berbasis minggu ISO',
      onClick: downloadWeekly,
      label: 'Unduh CSV Per Minggu',
    },
    {
      stateKey: 'monthly',
      title: 'Prediksi per Bulan',
      desc: 'Agregasi bulanan rata-rata, puncak, minimum, energi',
      onClick: downloadMonthly,
      label: 'Unduh CSV Per Bulan',
    },
    {
      stateKey: 'yearly',
      title: 'Prediksi per Tahun',
      desc: 'Ringkasan tahunan hasil forecast',
      onClick: downloadYearly,
      label: 'Unduh CSV Per Tahun',
    },
    {
      stateKey: 'test',
      title: 'Hasil Prediksi Test Set',
      desc: 'Perbandingan nilai aktual vs prediksi model pada data test',
      onClick: downloadTest,
      label: 'Unduh CSV Test Predictions',
    },
    {
      stateKey: 'fi',
      title: 'Feature Importance',
      desc: 'Kontribusi setiap fitur pada model XGBoost final',
      onClick: downloadFeatureImportance,
      label: 'Unduh CSV Feature Importance',
    },
  ]

  return (
    <div className="download-page">
      <div className="page-head">
        <span className="page-eyebrow">Analisis · Ekspor</span>
        <h1 className="page-title">Download Data Hasil Forecasting</h1>
        <p className="page-sub">
          Unduh hasil prediksi beban listrik dalam format CSV — per jam, per hari, per minggu,
          per bulan, per tahun, hasil prediksi pada test set, serta feature importance model.
        </p>
      </div>

      <div className="grid grid-cols-2" style={{ gap: 18 }}>
        {cards.map(renderCard)}
      </div>

      <section className="card card-pad prediction-preview">
        <div className="card-head">
          <div>
            <div className="card-title">Tabel Perbandingan Prediksi Test Set</div>
            <div className="card-desc">XGBoost dan LSTM pada timestamp yang sama; nilai LSTM kosong selama sequence belum terbentuk.</div>
          </div>
        </div>
        {testPreviewError ? (
          <p className="dl-error">{testPreviewError}</p>
        ) : testPreview.length ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Waktu</th>
                  <th>Aktual (MW)</th>
                  <th>XGBoost (MW)</th>
                  <th>LSTM (MW)</th>
                </tr>
              </thead>
              <tbody>
                {testPreview.map((row) => (
                  <tr key={row.timestamp}>
                    <td>{fmtDateTime(row.timestamp)}</td>
                    <td>{fmtNum(row.aktual)}</td>
                    <td>{fmtNum(row.prediksi)}</td>
                    <td>{row.prediksi_lstm == null ? '-' : fmtNum(row.prediksi_lstm)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="dl-hint">Belum ada hasil test set. Jalankan training terlebih dahulu.</p>
        )}
      </section>
    </div>
  )
}
