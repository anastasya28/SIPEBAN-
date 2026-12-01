import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { jobFlags, useTrainStore } from '../stores/train'
import StatusBadge from '../components/StatusBadge'
import ModelComparisonCard from '../components/ModelComparisonCard'
import './UploadTrainView.css'

const NAMA_MODEL = {
  xgboost_koreksi: 'XGBoost + Koreksi',
  autogluon: 'AutoGluon',
  ensemble_xgboost_autogluon: 'Ensemble (XGBoost+AutoGluon)',
}

const INITIAL_CFG = {
  forecast_year: null,
  test_size_days: null,
  n_iter_search: null,
  cv_splits: null,
  max_lag: null,
  max_gap_interpolasi_jam: null,
  early_stopping_rounds: null,
  n_estimators_max: null,
  test_annual_growth_features: true,
}

// Ringkasan perbandingan AutoGluon vs XGBoost+Koreksi vs Ensemble, diambil dari
// result_summary.autogluon (dikirim job status setelah training sukses — lihat
// app/pipeline/runner.py). Dibentuk ulang ke format yang sama dengan ModelComparisonCard
// (dan endpoint /api/results/autogluon-comparison) supaya konsisten dengan Dashboard.
function buildAutogluonInfo(job) {
  const ag = job?.result_summary?.autogluon
  if (!ag || !ag.enabled || !ag.metrics_xgboost_koreksi) return null
  const lstm = job?.result_summary?.lstm
  const comparison = [
    { Model: 'XGBoost + Koreksi', ...ag.metrics_xgboost_koreksi },
    { Model: 'AutoGluon', ...ag.metrics_autogluon },
    { Model: 'Ensemble (XGBoost+AutoGluon)', ...ag.metrics_ensemble },
    ...(lstm?.metrics_lstm ? [{ Model: 'LSTM', ...lstm.metrics_lstm }] : []),
  ].filter((r) => r.MAE !== undefined && r.MAE !== null)
  if (!comparison.length) return null
  return {
    comparison,
    modelTerbaik: NAMA_MODEL[ag.model_terpilih] || ag.model_terpilih || '',
    autogluonDipakai: !!ag.dipakai,
    leaderboard: ag.leaderboard_top5 || [],
  }
}

export default function UploadTrainView() {
  const store = useTrainStore()
  const { isRunning, isSuccess, isFailed } = jobFlags(store.job)

  const autogluonInfo = useMemo(() => buildAutogluonInfo(store.job), [store.job])
  const autogluonError = store.job?.result_summary?.autogluon?.error || ''

  const [selectedFile, setSelectedFile] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [cfg, setCfg] = useState(INITIAL_CFG)

  // Input angka: kosong → null (dipakai default pipeline), selain itu Number.
  const numField = (key) => ({
    value: cfg[key] ?? '',
    onChange: (e) => {
      const v = e.target.value
      setCfg((c) => ({ ...c, [key]: v === '' ? null : Number(v) }))
    },
  })

  function onFilePick(e) {
    setSelectedFile(e.target.files[0] || null)
  }
  function onDrop(e) {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) setSelectedFile(f)
  }

  async function handleUpload() {
    if (!selectedFile) return
    setUploading(true)
    setUploadError('')
    try {
      await store.doUpload(selectedFile)
    } catch (e) {
      setUploadError(e.message)
    } finally {
      setUploading(false)
    }
  }

  async function handleTrain() {
    const overrides = {}
    Object.entries(cfg).forEach(([k, v]) => {
      if (v !== null && v !== '' && v !== undefined) overrides[k] = v
    })
    try {
      await store.startTraining(overrides)
    } catch (e) {
      store.setError(e.message)
    }
  }

  return (
    <div className="train-page">
      <div className="page-head">
        <span className="page-eyebrow">Alur Data → Model</span>
        <h1 className="page-title">Upload &amp; Training Model</h1>
        <p className="page-sub">
          Unggah data mentah beban listrik (ZIP per tahun atau CSV bersih), lalu jalankan pipeline
          pelatihan XGBoost. Proses berjalan di background — pantau progresnya di halaman ini.
        </p>
      </div>

      <div className="grid grid-cols-2" style={{ alignItems: 'flex-start' }}>
        {/* Step 1: Upload */}
        <div className="card card-pad">
          <div className="card-head">
            <div>
              <div className="card-title">1 · Upload Data Mentah</div>
              <div className="card-desc">.zip (folder per tahun, CSV bulanan format PLN) atau .csv bersih (timestamp, beban_mw)</div>
            </div>
          </div>

          <label
            className={`dropzone${dragOver ? ' is-dragover' : ''}`}
            onDragOver={(e) => {
              e.preventDefault()
              setDragOver(true)
            }}
            onDragLeave={(e) => {
              e.preventDefault()
              setDragOver(false)
            }}
            onDrop={onDrop}
          >
            <input type="file" accept=".zip,.csv" hidden onChange={onFilePick} />
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#38bdf8" strokeWidth="1.7" strokeLinecap="round">
              <path d="M12 16V4M7 9l5-5 5 5M4 20h16" />
            </svg>
            <p><strong>Klik untuk pilih file</strong> atau seret ke sini</p>
            <span className="chip">.zip / .csv</span>
          </label>

          {selectedFile && (
            <div className="file-row">
              <span>{selectedFile.name}</span>
              <span className="chip">{(selectedFile.size / 1024).toFixed(1)} KB</span>
            </div>
          )}

          <button
            className="btn btn-primary"
            style={{ marginTop: 14 }}
            disabled={!selectedFile || uploading}
            onClick={handleUpload}
          >
            {uploading && <span className="spinner" style={{ width: 14, height: 14, borderWidth: 2 }}></span>}
            {uploading ? 'Mengunggah…' : 'Upload File'}
          </button>

          {store.upload && (
            <div className="upload-result">
              <div className="badge badge-success"><span className="badge-dot"></span> Terupload</div>
              <dl>
                <dt>Filename</dt><dd>{store.upload.filename}</dd>
                <dt>Mode</dt><dd>{store.upload.input_mode}</dd>
                <dt>Ukuran</dt><dd>{(store.upload.size_bytes / 1024).toFixed(1)} KB</dd>
              </dl>
            </div>
          )}
          {uploadError && <p className="error-text">{uploadError}</p>}
        </div>

        {/* Step 2: Configure & Train */}
        <div className="card card-pad">
          <div className="card-head">
            <div>
              <div className="card-title">2 · Jalankan Training</div>
              <div className="card-desc">Konfigurasi opsional — kosongkan untuk memakai nilai default pipeline</div>
            </div>
          </div>

          <div className="grid grid-cols-2" style={{ gap: 12 }}>
            <div className="field">
              <label>Tahun Forecast</label>
              <input className="input" type="number" placeholder="2026" {...numField('forecast_year')} />
            </div>
            <div className="field">
              <label>Test Size (hari)</label>
              <input className="input" type="number" placeholder="default" {...numField('test_size_days')} />
            </div>
            <div className="field">
              <label>n_iter_search</label>
              <input className="input" type="number" placeholder="cth. 5 utk uji cepat" {...numField('n_iter_search')} />
            </div>
            <div className="field">
              <label>cv_splits</label>
              <input className="input" type="number" placeholder="cth. 2 utk uji cepat" {...numField('cv_splits')} />
            </div>
          </div>

          <button className="btn btn-ghost btn-sm" style={{ marginTop: 12 }} onClick={() => setShowAdvanced((v) => !v)}>
            {showAdvanced ? 'Sembunyikan' : 'Tampilkan'} opsi lanjutan
          </button>

          {showAdvanced && (
            <div className="grid grid-cols-2" style={{ gap: 12, marginTop: 12 }}>
              <div className="field">
                <label>Max Lag (jam)</label>
                <input className="input" type="number" placeholder="default" {...numField('max_lag')} />
              </div>
              <div className="field">
                <label>Batas Data Kosong (jam)</label>
                <input className="input" type="number" placeholder="default" {...numField('max_gap_interpolasi_jam')} />
              </div>
              <div className="field">
                <label>Early Stopping Rounds</label>
                <input className="input" type="number" placeholder="default" {...numField('early_stopping_rounds')} />
              </div>
              <div className="field">
                <label>n_estimators_max</label>
                <input className="input" type="number" placeholder="default" {...numField('n_estimators_max')} />
              </div>
              <div className="field" style={{ gridColumn: '1 / -1' }}>
                <label>
                  <input
                    type="checkbox"
                    checked={cfg.test_annual_growth_features}
                    onChange={(e) => setCfg((c) => ({ ...c, test_annual_growth_features: e.target.checked }))}
                    style={{ marginRight: 6 }}
                  />
                  Uji fitur pertumbuhan tahunan (growth features)
                </label>
              </div>
            </div>
          )}

          <button
            className="btn btn-accent"
            style={{ marginTop: 16, width: '100%', justifyContent: 'center' }}
            disabled={!store.upload || isRunning}
            onClick={handleTrain}
          >
            {isRunning ? 'Training sedang berjalan…' : 'Mulai Training'}
          </button>
          {store.error && <p className="error-text">{store.error}</p>}
        </div>
      </div>

      {/* Step 3: Progress */}
      {store.job && (
        <div className="card card-pad" style={{ marginTop: 20 }}>
          <div className="card-head">
            <div>
              <div className="card-title">3 · Status Training</div>
              <div className="card-desc">Job ID: {store.job.job_id}</div>
            </div>
            <StatusBadge status={store.job.status} />
          </div>

          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${store.job.progress || 0}%` }}></div>
          </div>
          <div className="progress-meta">
            <span>{store.job.stage || '—'}</span>
            <span>{store.job.progress || 0}%</span>
          </div>

          {store.job.logs && store.job.logs.length > 0 && (
            <div className="log-box">
              {store.job.logs.map((line, i) => (
                <div key={i} className="log-line">{line}</div>
              ))}
            </div>
          )}

          {isSuccess && (
            <div className="success-cta">
              <p>Training berhasil — hasil forecast siap dilihat.</p>
              <Link to="/" className="btn btn-primary btn-sm">Buka Dashboard</Link>
            </div>
          )}
          {isFailed && (
            <div className="error-text">{store.job.error || 'Training gagal, cek log di atas.'}</div>
          )}

          {isSuccess && autogluonInfo ? (
            <ModelComparisonCard {...autogluonInfo} style={{ marginTop: 16 }} />
          ) : isSuccess && autogluonError ? (
            <p className="autogluon-note">
              ⚠ AutoGluon dilewati saat training ini ({autogluonError}) — hanya XGBoost+Koreksi yang dipakai.
            </p>
          ) : null}
        </div>
      )}
    </div>
  )
}
