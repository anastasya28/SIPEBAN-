export function fmtNum(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return Number(v).toLocaleString('id-ID', { minimumFractionDigits: digits, maximumFractionDigits: digits })
}

export function fmtInt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return Number(v).toLocaleString('id-ID', { maximumFractionDigits: 0 })
}

export function fmtDate(v, opts = {}) {
  if (!v) return '—'
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return String(v)
  return d.toLocaleDateString('id-ID', { day: '2-digit', month: 'short', year: 'numeric', ...opts })
}

export function fmtDateTime(v) {
  if (!v) return '—'
  const d = new Date(v)
  if (Number.isNaN(d.getTime())) return String(v)
  return d.toLocaleString('id-ID', {
    day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
  })
}

export function fmtHour(h) {
  return `${String(h).padStart(2, '0')}:00`
}

/** Format label waktu 'HH:MM' dari jam & menit (untuk tampilan per-30-menit). */
export function fmtHourMinute(jam, menit) {
  return `${String(jam).padStart(2, '0')}:${String(menit).padStart(2, '0')}`
}

/**
 * Tambah/kurangi n hari dari tanggal ISO 'YYYY-MM-DD', hasil dalam ISO juga.
 *
 * PENTING (bug lama): implementasi sebelumnya membuat `new Date(dateStr+'T00:00:00')`
 * (diparse sebagai WAKTU LOKAL browser), lalu memanggil `.toISOString()` (yang
 * mengonversi ke UTC) untuk membaca kembali tanggalnya. Di timezone dengan offset
 * positif terhadap UTC (mis. WIB/WITA/WIT, semua UTC+7/+8/+9), tengah malam lokal
 * jatuh pada sore hari SEBELUMNYA dalam UTC, sehingga hasil `.toISOString().slice(0,10)`
 * selalu mundur 1 hari dari yang seharusnya. Akibatnya `addDaysIso(date, 1)` diam-diam
 * mengembalikan tanggal yang SAMA dengan `date` (bukan +1 hari) untuk pengguna di
 * Indonesia — ini yang menyebabkan filter `end` di HourlyView/QuickCheckView/DownloadView
 * jadi sama dengan `start`, sehingga backend hanya mengembalikan 1 baris (jam 00:00).
 *
 * Perbaikan: lakukan seluruh aritmatika tanggal dalam UTC murni (parse komponen
 * angka secara manual + `setUTCDate`/`toISOString`), tanpa pernah melewati waktu
 * lokal browser sama sekali.
 */
export function addDaysIso(dateStr, days) {
  const [y, m, d] = dateStr.split('-').map(Number)
  const dt = new Date(Date.UTC(y, m - 1, d))
  dt.setUTCDate(dt.getUTCDate() + days)
  return dt.toISOString().slice(0, 10)
}

export const DAY_NAMES_ID = ['Minggu', 'Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu']

/** Nama hari (Indonesia) dari tanggal ISO 'YYYY-MM-DD' atau objek Date/timestamp. */
export function dayNameID(v) {
  const d = typeof v === 'string' && /^\d{4}-\d{2}-\d{2}/.test(v) ? new Date(`${v.slice(0, 10)}T00:00:00`) : new Date(v)
  if (Number.isNaN(d.getTime())) return '—'
  return DAY_NAMES_ID[d.getDay()]
}

/**
 * Hitung rentang Senin–Minggu (ISO 8601) untuk sebuah tanggal.
 * @param {string} dateStr - tanggal 'YYYY-MM-DD'
 * @returns {{ start: string, end: string }} tanggal Senin & Minggu (ISO)
 */
export function getWeekRange(dateStr) {
  // UTC murni, sama seperti addDaysIso() -- lihat catatan bug timezone di sana.
  const [y, m, d] = dateStr.split('-').map(Number)
  const dt = new Date(Date.UTC(y, m - 1, d))
  const day = dt.getUTCDay() // 0=Minggu..6=Sabtu
  const diffToMonday = day === 0 ? -6 : 1 - day
  const monday = new Date(dt)
  monday.setUTCDate(dt.getUTCDate() + diffToMonday)
  const sunday = new Date(monday)
  sunday.setUTCDate(monday.getUTCDate() + 6)
  const iso = (x) => x.toISOString().slice(0, 10)
  return { start: iso(monday), end: iso(sunday) }
}

export const METRIC_META = {
  MAE: { label: 'MAE', unit: 'MW', desc: 'Rata-rata selisih absolut prediksi vs aktual' },
  MSE: { label: 'MSE', unit: 'MW²', desc: 'Rata-rata kuadrat error' },
  RMSE: { label: 'RMSE', unit: 'MW', desc: 'Akar rata-rata kuadrat error' },
  MAPE: { label: 'MAPE', unit: '%', desc: 'Rata-rata persentase error absolut' },
  R2: { label: 'R²', unit: '', desc: 'Proporsi variansi yang dijelaskan model' },
}
