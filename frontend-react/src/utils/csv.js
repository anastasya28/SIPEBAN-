// Util kecil untuk mengekspor data hasil forecast (array of object) menjadi
// file CSV yang diunduh langsung dari browser, tanpa bergantung pada nama
// file statis di backend.

function escapeCell(val) {
  if (val === null || val === undefined) return ''
  const s = String(val)
  if (/[",\n;]/.test(s)) return `"${s.replace(/"/g, '""')}"`
  return s
}

/**
 * @param {Array<object>} rows - data mentah
 * @param {Array<{key: string, label: string, fmt?: (v: any, row: object) => any}>} [columns]
 *   Jika tidak diberikan, kolom diambil otomatis dari key baris pertama.
 */
export function toCsv(rows, columns) {
  if (!rows || !rows.length) return ''
  const cols = columns && columns.length
    ? columns
    : Object.keys(rows[0]).map((k) => ({ key: k, label: k }))

  const header = cols.map((c) => escapeCell(c.label)).join(',')
  const lines = rows.map((row) =>
    cols.map((c) => escapeCell(c.fmt ? c.fmt(row[c.key], row) : row[c.key])).join(',')
  )
  return [header, ...lines].join('\r\n')
}

export function downloadCsv(filename, csvContent) {
  // Tambahkan BOM agar Excel membaca karakter UTF-8 (mis. "²") dengan benar.
  const blob = new Blob(['\uFEFF' + csvContent], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function exportRowsAsCsv(rows, columns, filename) {
  const csv = toCsv(rows, columns)
  if (!csv) return false
  downloadCsv(filename, csv)
  return true
}

export function numCsv(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return ''
  return Number(v).toFixed(digits)
}
