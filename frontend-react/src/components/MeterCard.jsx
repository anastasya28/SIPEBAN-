export default function MeterCard({ label, value, unit = '', foot = '', icon = '', trend = null }) {
  const hasTrend = trend !== null && trend !== undefined
  return (
    <div className="meter">
      <div className="meter-label">
        <span>{label}</span>
        {icon && <span>{icon}</span>}
      </div>
      <div className="meter-value">
        {value}
        {unit && <span className="unit">{unit}</span>}
      </div>
      {(foot || trend) && (
        <div className="meter-foot">
          {hasTrend && (
            <span className={`meter-trend ${trend >= 0 ? 'trend-up' : 'trend-down'}`}>
              {trend >= 0 ? '▲' : '▼'} {Math.abs(trend).toFixed(1)}%
            </span>
          )}
          {foot && <span> {foot}</span>}
        </div>
      )}
    </div>
  )
}
