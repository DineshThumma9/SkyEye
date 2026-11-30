import { useEffect, useRef, useState } from 'react'
import { AlertCircle, ChevronDown, ChevronUp, Film, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible'
import { formatBytes, formatTimestamp } from '@/lib/format'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/store/useAppStore'

export function VideoPlayer() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const videoUrl = useAppStore((s) => s.videoUrl)
  const videoMeta = useAppStore((s) => s.videoMeta)
  const currentTime = useAppStore((s) => s.currentTime)
  const duration = useAppStore((s) => s.duration)
  const videoCollapsed = useAppStore((s) => s.videoCollapsed)
  const responseCollapsed = useAppStore((s) => s.responseCollapsed)
  const setVideoCollapsed = useAppStore((s) => s.setVideoCollapsed)
  const setPlaybackTime = useAppStore((s) => s.setPlaybackTime)
  const setVideoDuration = useAppStore((s) => s.setVideoDuration)
  const seekRequest = useAppStore((s) => s.seekRequest)
  const clearVideo = useAppStore((s) => s.clearVideo)
  const [errorUrl, setErrorUrl] = useState<string | null>(null)
  const decodeError = Boolean(videoUrl && errorUrl === videoUrl)

  useEffect(() => {
    if (!seekRequest || !videoRef.current) return
    videoRef.current.currentTime = seekRequest.time
  }, [seekRequest])

  if (!videoUrl) return null

  return (
    <Collapsible
      open={!videoCollapsed}
      onOpenChange={(open) => setVideoCollapsed(!open)}
      className={cn(
        'flex flex-col overflow-hidden rounded-xl border border-border bg-card',
        !videoCollapsed && responseCollapsed ? 'min-h-0 flex-1' : 'shrink-0',
      )}
    >
      <div className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-border px-3.5">
        <div className="flex min-w-0 items-center gap-2.5">
          <Film className="h-4 w-4 shrink-0 text-muted-foreground" strokeWidth={1.5} />
          <span className="truncate text-sm font-medium text-foreground">
            {videoMeta?.name ?? 'Video'}
          </span>
          {videoMeta && (
            <span className="hidden text-xs text-muted-foreground sm:inline">
              {formatBytes(videoMeta.size)}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs tabular-nums text-muted-foreground">
            {formatTimestamp(currentTime)} / {formatTimestamp(duration)}
          </span>

          <CollapsibleTrigger asChild>
            <Button variant="outline" size="sm">
              {videoCollapsed ? (
                <>
                  <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.5} />
                  Expand
                </>
              ) : (
                <>
                  <ChevronUp className="h-3.5 w-3.5" strokeWidth={1.5} />
                  Collapse
                </>
              )}
            </Button>
          </CollapsibleTrigger>

          <Button
            variant="ghost"
            size="icon"
            onClick={clearVideo}
            aria-label="Close video"
            title="Close video"
          >
            <X className="h-4 w-4" strokeWidth={1.5} />
          </Button>
        </div>
      </div>

      <CollapsibleContent className="min-h-0 flex-1">
        {decodeError ? (
          <div className="flex h-56 flex-col items-center justify-center gap-2 bg-muted/30 px-6 text-center">
            <AlertCircle className="h-5 w-5 text-muted-foreground" strokeWidth={1.5} />
            <p className="text-sm font-medium text-foreground">
              Browser cannot decode this video format
            </p>
            <p className="max-w-md text-xs text-muted-foreground">
              HTML5 video supports MP4 (H.264) and WebM natively. Files like .mpg require backend transcoding once wired.
            </p>
          </div>
        ) : (
          <div className="flex h-full items-center justify-center bg-black">
            <video
              ref={videoRef}
              src={videoUrl}
              controls
              playsInline
              onError={() => setErrorUrl(videoUrl)}
              onTimeUpdate={(e) => setPlaybackTime(e.currentTarget.currentTime)}
              onLoadedMetadata={(e) => setVideoDuration(e.currentTarget.duration)}
              className={cn(
                'w-full object-contain',
                responseCollapsed ? 'h-full max-h-full' : 'max-h-[400px]',
              )}
            />
          </div>
        )}
      </CollapsibleContent>
    </Collapsible>
  )
}
