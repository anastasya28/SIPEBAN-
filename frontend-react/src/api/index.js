// Klien API tipis untuk backend "API Prediksi Beban Listrik PLN Langgam".
// Base URL dikonfigurasi lewat VITE_API_BASE_URL (lihat .env / .env.example).

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000'

class ApiError extends Error {
  constructor(message, status, payload) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.payload = payload
  }
}

async function request(path, options = {}) {
  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: {
      ...(options.body && !(options.body instanceof FormData)
        ? { 'Content-Type': 'application/json' }
        : {}),
      ...(options.headers || {}),
    },
  })

  let payload = null
  const text = await res.text()
  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      payload = text
    }
  }

  if (!res.ok) {
    const message = (payload && payload.detail) || res.statusText || 'Terjadi kesalahan pada server'
    throw new ApiError(message, res.status, payload)
  }
  return payload
}

function qs(params = {}) {
  const usp = new URLSearchParams()
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') usp.set(k, v)
  })
  const s = usp.toString()
  return s ? `?${s}` : ''
}

export const api = {
  baseUrl: BASE_URL,
  ApiError,

  health: () => request('/api/health'),

  // ---- Upload ----
  uploadFile: (file) => {
    const form = new FormData()
    form.append('file', file)
    return request('/api/upload', { method: 'POST', body: form })
  },

  // ---- Training ----
  startTraining: (payload) =>
    request('/api/train', { method: 'POST', body: JSON.stringify(payload) }),
  getTrainStatus: (jobId, logs = false) =>
    request(`/api/train/${jobId}/status${qs({ logs })}`),
  getLatestJob: () => request('/api/train/latest'),

  // ---- Results ----
  getEvaluation: () => request('/api/results/evaluation'),
  getBaselineComparison: () => request('/api/results/baseline-comparison'),
  getAutogluonComparison: () => request('/api/results/autogluon-comparison'),
  getFeatureImportance: () => request('/api/results/feature-importance'),
  getTestPredictions: (params) => request(`/api/results/test-predictions${qs(params)}`),
  getValidationHorizon: () => request('/api/results/validation-horizon'),

  getForecastHourly: (params) => request(`/api/results/forecast/hourly${qs(params)}`),
  getForecast30Min: (params) => request(`/api/results/forecast/30min${qs(params)}`),
  getForecastDaily: () => request('/api/results/forecast/daily'),
  getForecastWeekly: () => request('/api/results/forecast/weekly'),
  getForecastMonthly: () => request('/api/results/forecast/monthly'),
  getForecastYearly: () => request('/api/results/forecast/yearly'),
  // 7 model deep learning AutoGluon TimeSeries
  getForecastDlModels: (params) => request(`/api/results/forecast/dl-models${qs(params)}`),
  getForecastDlSummary: () => request('/api/results/forecast/dl-models/summary'),
  getDlBacktestMetrics: () => request('/api/results/dl-backtest-metrics'),

  getForecastHoliday: () => request('/api/results/forecast/holiday'),
  getForecastHourlyPattern: () => request('/api/results/forecast/hourly-pattern'),

  getRunConfig: () => request('/api/results/config'),
  getDashboard: () => request('/api/results/dashboard'),

  downloadUrl: (filename) => `${BASE_URL}/api/results/download/${filename}`,

  // ---- Cuaca (BMKG) — penyesuaian prediksi per jam ----
  getWeatherCoefficients: () => request('/api/weather/coefficients'),
  getWeatherTimeBlocks: () => request('/api/weather/time-blocks'),
  predictHourlyWeather: (items) =>
    request('/api/weather/predict-hourly', { method: 'POST', body: JSON.stringify({ items }) }),
  ingestBmkgWeather: (blocks, sumber = 'manual') =>
    request('/api/weather/bmkg/ingest', { method: 'POST', body: JSON.stringify({ blocks, sumber }) }),
  getCurrentBmkgWeather: () => request('/api/weather/bmkg/current'),
  fetchBmkgWeather: (adm4Code) => request(`/api/weather/bmkg/fetch${qs({ adm4_code: adm4Code })}`, { method: 'POST' }),

}

export default api
