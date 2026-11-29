import { AlertCircle, AlertTriangle, Loader2, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { matchesVideoName } from '@/lib/format'
import { useAppStore } from '@/store/useAppStore'

/** Non-intrusive status strip: visible even while the response panel is collapsed. */
export function PipelineStatusBanner() {
  const isUploading = useAppStore((s) => s.isUploading)
  const uploadProgress = useAppStore((s) => s.uploadProgress)
  const isRunning = useAppStore((s) => s.isRunning)
  const status = useAppStore((s) => s.processingStatus)
  const error = useAppStore((s) => s.pipelineError)
  const captions = useAppStore((s) => s.captions)
  const latestAlert = useAppStore((s) => s.latestAlert)
  const serverVideo = useAppStore((s) => s.serverVideo)
  const videoMeta = useAppStore((s) => s.videoMeta)
  const cancelPipeline = useAppStore((s) => s.cancelPipeline)
  const activeVideo =
    serverVideo?.videoPath?.split(/[\\/]/).pop() ??
    serverVideo?.filename ??
    videoMeta?.name ??
    null
  const visibleAlert =
    latestAlert && matchesVideoName(latestAlert.video, activeVideo)
      ? latestAlert
      : null

  if (error) {
    return (
      <div
        role="alert"
        className="flex shrink-0 items-start gap-3 rounded-xl border border-destructive/40 bg-destructive/5 px-3.5 py-2.5"
      >
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-destructive" strokeWidth={1.5} />
        <p className="flex-1 text-xs text-foreground">{error}</p>
      </div>
    )
  }

  if (isUploading) {
    return (
      <div className="flex shrink-0 flex-col gap-2 rounded-xl border border-border bg-card px-3.5 py-2.5">
        <div className="flex items-center gap-2 text-xs text-foreground">
          <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground" strokeWidth={1.5} />
          <span>Uploading video to the backend… {uploadProgress}%</span>
        </div>
        <div className="h-1 overflow-hidden rounded-full bg-muted">
          <div
            className="h-full bg-foreground transition-[width] duration-150"
            style={{ width: `${uploadProgress}%` }}
          />
        </div>
      </div>
    )
  }

  if (!isRunning || !status) return null

  const latest = captions[captions.length - 1]
  const detail = [
    status.estimatedTotal > 0
      ? `Frame ${status.sampled}/${status.estimatedTotal}`
      : null,
    `${status.percent}%`,
    `${status.elapsedSec}s elapsed`,
    status.etaSec !== null ? `~${status.etaSec}s left` : null,
    status.lastLatencyMs !== null
      ? `${(status.lastLatencyMs / 1000).toFixed(1)}s/frame`
      : null,
  ]
    .filter(Boolean)
    .join(' · ')

  return (
    <div className="flex shrink-0 flex-col gap-2 rounded-xl border border-border bg-card px-3.5 py-2.5">
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-muted-foreground" strokeWidth={1.5} />
          <span className="truncate text-xs font-medium text-foreground">
            {status.message}
          </span>
        </div>
        <Button variant="ghost" size="sm" onClick={() => void cancelPipeline()}>
          <X className="h-3.5 w-3.5" strokeWidth={1.5} />
          Cancel
        </Button>
      </div>
      <div className="h-1 overflow-hidden rounded-full bg-muted">
        <div
          className="h-full bg-foreground transition-[width] duration-150"
          style={{ width: `${status.percent}%` }}
        />
      </div>
      <p className="font-mono text-[11px] tabular-nums text-muted-foreground">{detail}</p>
      {visibleAlert && (
        <div
          className={`flex items-center gap-2 rounded-md border px-2.5 py-1.5 ${
            visibleAlert.severity === 'high'
              ? 'border-destructive/40 bg-destructive/5'
              : 'border-amber-500/30 bg-amber-500/5'
          }`}
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-500" strokeWidth={1.5} />
          <span className="truncate text-xs text-foreground" title={visibleAlert.message}>
            <span className="font-medium uppercase">{visibleAlert.severity}</span> ·{' '}
            {visibleAlert.message}
          </span>
        </div>
      )}
      {latest && (
        <p className="truncate text-xs text-muted-foreground" title={latest.caption}>
          <span className="text-foreground">Latest:</span> {latest.caption}
        </p>
      )}
    </div>
  )
}
