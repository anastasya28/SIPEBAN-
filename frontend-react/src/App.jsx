import { Suspense, lazy, useEffect } from 'react'
import { Route, Routes, useLocation } from 'react-router-dom'
import AppNavbar from './components/AppNavbar'
import StateBox from './components/StateBox'
import { useTrainStore } from './stores/train'
import './App.css'

// Setiap halaman dimuat malas (lazy), seperti route `() => import(...)` di Vue Router.
const DashboardView = lazy(() => import('./views/DashboardView'))
const UploadTrainView = lazy(() => import('./views/UploadTrainView'))
const HourlyView = lazy(() => import('./views/HourlyView'))
const ThirtyMinView = lazy(() => import('./views/ThirtyMinView'))
const DailyView = lazy(() => import('./views/DailyView'))
const WeeklyView = lazy(() => import('./views/WeeklyView'))
const MonthlyView = lazy(() => import('./views/MonthlyView'))
const YearlyView = lazy(() => import('./views/YearlyView'))
const DeepLearningView = lazy(() => import('./views/DeepLearningView'))
const DownloadView = lazy(() => import('./views/DownloadView'))
const QuickCheckView = lazy(() => import('./views/QuickCheckView'))
const NotFoundView = lazy(() => import('./views/NotFoundView'))

function ScrollToTop() {
  const { pathname } = useLocation()
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [pathname])
  return null
}

export default function App() {
  const location = useLocation()
  const checkExistingResults = useTrainStore((s) => s.checkExistingResults)
  const loadLatestJob = useTrainStore((s) => s.loadLatestJob)

  useEffect(() => {
    checkExistingResults()
    loadLatestJob()
  }, [checkExistingResults, loadLatestJob])

  return (
    <div className="app-shell">
      <AppNavbar />
      <ScrollToTop />

      <div className="main-col">
        <main className="main-content">
          <div className="page-transition" key={location.pathname}>
            <Suspense fallback={<StateBox mode="loading" title="Memuat halaman…" />}>
              <Routes location={location}>
                <Route path="/" element={<DashboardView />} />
                <Route path="/upload-training" element={<UploadTrainView />} />
                <Route path="/prediksi/jam" element={<HourlyView />} />
                <Route path="/prediksi/30-menit" element={<ThirtyMinView />} />
                <Route path="/prediksi/hari" element={<DailyView />} />
                <Route path="/prediksi/minggu" element={<WeeklyView />} />
                <Route path="/prediksi/bulan" element={<MonthlyView />} />
                <Route path="/prediksi/tahun" element={<YearlyView />} />
                <Route path="/prediksi/deep-learning" element={<DeepLearningView />} />
                <Route path="/unduh-data" element={<DownloadView />} />
                <Route path="/cek-cepat" element={<QuickCheckView />} />
                <Route path="*" element={<NotFoundView />} />
              </Routes>
            </Suspense>
          </div>
        </main>

        <footer className="app-foot">
          <span>SIPEBAN · Sistem Informasi Prediksi Beban — PLN UP2D Riau</span>
          <span className="chip">v1.1 · AutoGluon Deep Learning</span>
        </footer>
      </div>
    </div>
  )
}
