/**
 * Petakan jam (0-23) ke label blok waktu BMKG (mis. '01-07').
 * Mencerminkan app/pipeline/weather.py:get_time_block() di backend —
 * jam 00 dianggap representasi jam ke-24 (akhir blok malam) sehingga
 * masuk blok '18-24'.
 *
 * @param {number} hour - jam 0-23
 * @param {Record<string, {start_hour:number, end_hour:number}>} timeBlocks - dari GET /api/weather/time-blocks
 * @returns {string|null}
 */
export function getTimeBlockForHour(hour, timeBlocks) {
  if (!timeBlocks) return null
  if (hour === 0) return '18-24' in timeBlocks ? '18-24' : null
  for (const [label, range] of Object.entries(timeBlocks)) {
    if (hour >= range.start_hour && hour <= range.end_hour) return label
  }
  return null
}

/** Bangun map { jam(0-23): kondisi_cuaca } dari kondisi per blok waktu. */
export function expandBlocksToHourly(blocks, timeBlocks, fallback) {
  const out = {}
  for (let jam = 0; jam < 24; jam++) {
    const blockLabel = getTimeBlockForHour(jam, timeBlocks)
    out[jam] = (blockLabel && blocks && blocks[blockLabel]) || fallback
  }
  return out
}
