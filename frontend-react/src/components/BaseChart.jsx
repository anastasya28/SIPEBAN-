import { useEffect, useRef } from 'react'
import {
  Chart,
  LineController, LineElement, PointElement,
  BarController, BarElement,
  DoughnutController, ArcElement,
  CategoryScale, LinearScale, TimeScale,
  Filler, Legend, Tooltip, Title,
} from 'chart.js'
import './BaseChart.css'

Chart.register(
  LineController, LineElement, PointElement,
  BarController, BarElement,
  DoughnutController, ArcElement,
  CategoryScale, LinearScale, TimeScale,
  Filler, Legend, Tooltip, Title,
)

const baseFont = { family: 'Inter, system-ui, sans-serif', size: 11.5 }
const NO_OPTIONS = {}

function buildOptions(type, data, options) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: {
        display: !!(data.datasets && data.datasets.length > 1),
        position: 'top',
        align: 'end',
        labels: { boxWidth: 10, boxHeight: 10, usePointStyle: true, font: baseFont, color: '#c3ccd9' },
      },
      tooltip: {
        backgroundColor: 'rgba(16, 20, 25, 0.96)',
        borderColor: 'rgba(255,255,255,0.14)',
        borderWidth: 1,
        titleColor: '#ffffff',
        bodyColor: '#c3ccd9',
        titleFont: { ...baseFont, weight: '700' },
        bodyFont: baseFont,
        padding: 10,
        cornerRadius: 8,
        boxPadding: 4,
      },
      title: { display: false },
    },
    scales: type === 'doughnut' ? {} : {
      x: {
        grid: { display: false },
        ticks: { font: baseFont, color: '#8b97a8', maxRotation: 0, autoSkipPadding: 12 },
      },
      y: {
        grid: { color: 'rgba(255,255,255,0.07)' },
        border: { display: false },
        ticks: { font: baseFont, color: '#8b97a8' },
        beginAtZero: false,
      },
    },
    ...options,
  }
}

/**
 * Pembungkus Chart.js. Grafik dibuat ulang setiap `type`, `data`, atau `options`
 * berubah identitasnya — jadi `data` sebaiknya dibuat dengan useMemo di pemanggil.
 */
export default function BaseChart({ type = 'line', data, options = NO_OPTIONS, height = 280 }) {
  const canvasRef = useRef(null)

  useEffect(() => {
    if (!canvasRef.current) return undefined
    const chart = new Chart(canvasRef.current, {
      type,
      data,
      options: buildOptions(type, data, options),
    })
    return () => chart.destroy()
  }, [type, data, options])

  return (
    <div className="base-chart" style={{ height: `${height}px` }}>
      <canvas ref={canvasRef}></canvas>
    </div>
  )
}
