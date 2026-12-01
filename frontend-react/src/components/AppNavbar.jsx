import { useEffect, useState } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { jobFlags, useTrainStore } from '../stores/train'
import StatusBadge from './StatusBadge'
import {
  IconBolt, IconChevron, IconDash, IconDay, IconDownload,
  IconHalfHour, IconMonth, IconUpload, IconWeek, IconYear,
} from './icons'
import './AppNavbar.css'

const prediksiLinks = [
  { to: '/prediksi/deep-learning', label: '7 Model Deep Learning', desc: 'Tabel prediksi tiap model', icon: IconBolt },
  { to: '/prediksi/tahun', label: 'Per Tahun', desc: 'Tren & pertumbuhan tahunan', icon: IconYear },
  { to: '/prediksi/bulan', label: 'Per Bulan', desc: 'Rekap beban bulanan', icon: IconMonth },
  { to: '/prediksi/minggu', label: 'Per Minggu', desc: 'Pola mingguan', icon: IconWeek },
  { to: '/prediksi/hari', label: 'Per Hari', desc: 'Beban harian & puncak', icon: IconDay },
  { to: '/prediksi/30-menit', label: 'Per 30 Menit', desc: 'Resolusi paling detail', icon: IconHalfHour },
]

const analisisLinks = [
  { to: '/cek-cepat', label: 'Cek Cepat / Jam', desc: 'Prediksi instan per jam', icon: IconBolt },
  { to: '/unduh-data', label: 'Download Data', desc: 'Ekspor hasil ke CSV', icon: IconDownload },
]

const linkClass = (base) => ({ isActive }) => `${base}${isActive ? ' is-active' : ''}`

export default function AppNavbar() {
  const store = useTrainStore()
  const { isRunning } = jobFlags(store.job)
  const location = useLocation()

  const [openMenu, setOpenMenu] = useState(null)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [scrolled, setScrolled] = useState(false)

  const statusKey = store.job ? store.job.status : store.hasResults ? 'success' : 'idle'
  const isPrediksi = location.pathname.startsWith('/prediksi')
  const isAnalisis = ['/cek-cepat', '/unduh-data'].includes(location.pathname)

  const toggleMenu = (name) => setOpenMenu((cur) => (cur === name ? null : name))
  const closeAll = () => {
    setOpenMenu(null)
    setMobileOpen(false)
  }

  // tutup menu setiap rute berubah
  useEffect(() => {
    closeAll()
  }, [location.pathname, location.search])

  // kunci scroll body saat drawer mobile terbuka
  useEffect(() => {
    document.body.style.overflow = mobileOpen ? 'hidden' : ''
    return () => {
      document.body.style.overflow = ''
    }
  }, [mobileOpen])

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 6)
    const onKey = (e) => {
      if (e.key === 'Escape') closeAll()
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('keydown', onKey)
    onScroll()
    return () => {
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('keydown', onKey)
    }
  }, [])

  const renderDropdown = (name, label, Icon, active, links, panelClass, heading) => (
    <div
      className="nav-dd"
      onMouseEnter={() => setOpenMenu(name)}
      onMouseLeave={() => setOpenMenu(null)}
    >
      <button
        className={`nav-item${active ? ' is-active' : ''}${openMenu === name ? ' is-open' : ''}`}
        onClick={() => toggleMenu(name)}
      >
        <Icon />
        <span>{label}</span>
        <IconChevron className="chev" />
      </button>
      {openMenu === name && (
        <div className={`dd-panel ${panelClass}`}>
          <p className="dd-label">{heading}</p>
          {links.map((item) => {
            const LinkIcon = item.icon
            return (
              <NavLink key={item.to} to={item.to} className={linkClass('dd-link')} onClick={closeAll}>
                <LinkIcon />
                <span>
                  <strong>{item.label}</strong>
                  <em>{item.desc}</em>
                </span>
              </NavLink>
            )
          })}
        </div>
      )}
    </div>
  )

  return (
    <header className={`navbar${scrolled ? ' is-scrolled' : ''}`}>
      <div className="nav-inner">
        {/* Brand */}
        <Link to="/" className="brand" onClick={closeAll}>
          <span className="brand-mark">
            <img src="/LOGO-PLN.png" alt="Logo PLN" className="brand-logo" />
          </span>
          <span className="brand-text">
            <span className="brand-title">SIPEBAN</span>
            <span className="brand-sub">Beban Listrik · UP2D Riau</span>
          </span>
        </Link>

        {/* Desktop nav */}
        <nav className="nav-menu">
          <NavLink to="/" end className={linkClass('nav-item')}>
            <IconDash />
            <span>Dashboard</span>
          </NavLink>

          {renderDropdown('prediksi', 'Prediksi', IconYear, isPrediksi, prediksiLinks, '', 'Horizon Prediksi')}
          {renderDropdown('analisis', 'Analisis', IconBolt, isAnalisis, analisisLinks, 'dd-panel-sm', 'Alat Bantu')}

          <NavLink to="/upload-training" className={linkClass('nav-item')}>
            <IconUpload />
            <span>Training</span>
          </NavLink>
        </nav>

        {/* Right actions */}
        <div className="nav-actions">
          <span className={`live-pill${isRunning ? ' on' : ''}`}>
            <span className="dot-live"></span>
            {isRunning ? 'Proses berjalan' : 'Sistem siap'}
          </span>
          <StatusBadge status={statusKey} />
          <Link to="/upload-training" className="btn btn-accent btn-sm cta">
            Training Baru
          </Link>

          <button
            className={`menu-btn${mobileOpen ? ' is-open' : ''}`}
            onClick={() => setMobileOpen((v) => !v)}
            aria-label="Menu"
          >
            <span></span><span></span><span></span>
          </button>
        </div>
      </div>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="mobile-panel">
          <p className="dd-label">Ringkasan</p>
          <NavLink to="/" end className={linkClass('m-link')} onClick={closeAll}>
            <IconDash /> Dashboard
          </NavLink>
          <NavLink to="/upload-training" className={linkClass('m-link')} onClick={closeAll}>
            <IconUpload /> Upload &amp; Training
          </NavLink>

          <p className="dd-label">Prediksi Beban</p>
          {prediksiLinks.map((item) => {
            const LinkIcon = item.icon
            return (
              <NavLink key={item.to} to={item.to} className={linkClass('m-link')} onClick={closeAll}>
                <LinkIcon /> {item.label}
              </NavLink>
            )
          })}

          <p className="dd-label">Analisis</p>
          {analisisLinks.map((item) => {
            const LinkIcon = item.icon
            return (
              <NavLink key={item.to} to={item.to} className={linkClass('m-link')} onClick={closeAll}>
                <LinkIcon /> {item.label}
              </NavLink>
            )
          })}

          <div className="m-foot">
            <span className="chip">v1.0 · XGBoost</span>
          </div>
        </div>
      )}

      {mobileOpen && <div className="nav-scrim" onClick={closeAll}></div>}
    </header>
  )
}
