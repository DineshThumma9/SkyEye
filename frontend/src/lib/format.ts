/** Format seconds into mm:ss (or hh:mm:ss when >= 1 hour). */
export function formatTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00'
  const total = Math.floor(seconds)
  const hrs = Math.floor(total / 3600)
  const mins = Math.floor((total % 3600) / 60)
  const secs = total % 60
  const paddedSecs = secs.toString().padStart(2, '0')
  if (hrs > 0) {
    return `${hrs}:${mins.toString().padStart(2, '0')}:${paddedSecs}`
  }
  return `${mins}:${paddedSecs}`
}

/** Match a stored video name against the active clip by basename. */
export function matchesVideoName(name: string, active: string | null): boolean {
  if (!active) return true
  if (name === active) return true
  const base = (value: string) => value.split(/[\\/]/).pop()!.toLowerCase()
  return base(name) === base(active)
}

/** Format byte count into human-readable file size. */
export function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  const idx = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const value = bytes / 1024 ** idx
  return `${value.toFixed(value >= 10 || idx === 0 ? 0 : 1)} ${units[idx]}`
}
