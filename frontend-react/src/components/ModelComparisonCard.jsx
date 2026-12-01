import { fmtNum } from '../utils/format'
import './ModelComparisonCard.css'

export default function ModelComparisonCard({
  comparison = [],
  modelTerbaik = '',
  autogluonDipakai = false,
  leaderboard = [],
  style,
}) {
  const hasLeaderboard = leaderboard && leaderboard.length > 0
  const first = hasLeaderboard ? leaderboard[0] : null

  return (
    <div className="card card-pad cmp-card" style={style}>
      <div className="card-head">
        <div>
          <div className="card-title">Model Terbaik</div>
          <div className="card-desc">Perbandingan head-to-head test — model dengan R² tertinggi yang dipakai</div>
        </div>
        {modelTerbaik && (
          <span className="badge badge-best">
            <span className="badge-dot"></span> {modelTerbaik}
          </span>
        )}
      </div>

      {autogluonDipakai ? (
        <p className="best-note best-note-ag">
          ✓ <strong>{modelTerbaik}</strong>
          {' '}memiliki R² test tertinggi dibanding model lain, sehingga dipilih sebagai model terbaik saat ini.
        </p>
      ) : (
        <p className="best-note">
          XGBoost + Koreksi memiliki R² test tertinggi pada test set ini; model lain tidak menggantikannya.
        </p>
      )}

      <div className="table-wrap" style={{ marginTop: 12 }}>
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
            {comparison.map((row) => (
              <tr key={row.Model} className={row.Model === modelTerbaik ? 'row-best' : ''}>
                <td>
                  {row.Model}
                  {row.Model === modelTerbaik && <span className="chip chip-best">Terbaik</span>}
                </td>
                <td>{fmtNum(row.MAE, 2)}</td>
                <td>{fmtNum(row.RMSE, 2)}</td>
                <td>{fmtNum(row.MAPE, 2)}</td>
                <td>{fmtNum(row.R2, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {hasLeaderboard && (
        <>
          <div className="card-desc" style={{ marginTop: 16 }}>Top 5 model kandidat di dalam AutoGluon</div>
          <div className="table-wrap" style={{ marginTop: 6 }}>
            <table className="data-table data-table-sm">
              <thead>
                <tr>
                  <th>Model</th>
                  {first.score_val !== undefined && <th>Score (val)</th>}
                  {first.pred_time_val !== undefined && <th>Waktu Prediksi (s)</th>}
                  {first.fit_time !== undefined && <th>Waktu Fit (s)</th>}
                </tr>
              </thead>
              <tbody>
                {leaderboard.map((row) => (
                  <tr key={row.model}>
                    <td>{row.model}</td>
                    {row.score_val !== undefined && <td>{fmtNum(row.score_val, 3)}</td>}
                    {row.pred_time_val !== undefined && <td>{fmtNum(row.pred_time_val, 3)}</td>}
                    {row.fit_time !== undefined && <td>{fmtNum(row.fit_time, 2)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  )
}
