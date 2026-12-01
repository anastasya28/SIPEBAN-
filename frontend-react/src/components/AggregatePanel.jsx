import BaseChart from './BaseChart'
import StateBox from './StateBox'
import './AggregatePanel.css'

function statusClass(value) {
  if (value === 'Tahun Baru' || value === 'Libur Nasional' || value === 'Cuti Bersama' || value === 'Hari Raya') return 'hari-raya'
  if (value === 'Hari Libur') return 'hari-libur'
  return 'hari-kerja'
}

export default function AggregatePanel({
  loading = false,
  errorStatus = null,
  errorMessage = '',
  loadingLabel = 'data',
  rows = null,
  columns,
  chartData,
  chartOptions,
  chartType = 'bar',
  chartTitle = 'Grafik',
  chartDesc = '',
}) {
  let body
  if (loading) {
    body = <StateBox mode="loading" title={`Memuat ${loadingLabel}…`} />
  } else if (errorStatus === 404) {
    body = (
      <StateBox
        mode="empty"
        title="Belum ada hasil forecast"
        message="Jalankan training terlebih dahulu agar data agregasi tersedia."
        to="/upload-training"
      />
    )
  } else if (errorStatus === 'other') {
    body = <StateBox mode="error" title="Gagal memuat data" message={errorMessage} />
  } else if (rows && rows.length) {
    body = (
      <>
        <div className="card card-pad" style={{ marginBottom: 18 }}>
          <div className="card-head">
            <div>
              <div className="card-title">{chartTitle}</div>
              <div className="card-desc">{chartDesc}</div>
            </div>
          </div>
          <BaseChart type={chartType} data={chartData} options={chartOptions} height={300} />
        </div>

        <div className="card card-pad">
          <div className="card-head">
            <div className="card-title">Tabel Ringkasan</div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  {columns.map((col) => (
                    <th key={col.key}>{col.label}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row, i) => (
                  <tr key={i}>
                    {columns.map((col) => (
                      <td key={col.key}>
                        {col.key === 'status_hari' ? (
                          <>
                            <span className={`status-badge ${statusClass(row[col.key])}`}>{row[col.key]}</span>
                            {row.nama_hari_besar && <small className="holiday-name">{row.nama_hari_besar}</small>}
                          </>
                        ) : col.fmt ? (
                          col.fmt(row[col.key], row)
                        ) : (
                          row[col.key]
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </>
    )
  } else {
    body = <StateBox mode="empty" title="Belum ada data" />
  }

  return <div className="agg-panel">{body}</div>
}
