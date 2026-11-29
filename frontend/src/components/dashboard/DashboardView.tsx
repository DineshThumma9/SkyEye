import { Fragment, useMemo, useState } from 'react'
import { Eye, Inbox, RefreshCw, X } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { MarkdownText } from '@/components/workspace/MarkdownText'
import { formatTimestamp, matchesVideoName } from '@/lib/format'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/store/useAppStore'
import type {
  IndexedFrame,
  QueryItem,
  SecurityAlert,
  SecurityEvent,
} from '@/types/workspace'

type Section = 'captions' | 'queries' | 'events' | 'alerts'

const SECTIONS: { key: Section; label: string }[] = [
  { key: 'captions', label: 'View indexed captions' },
  { key: 'queries', label: 'Query logs' },
  { key: 'events', label: 'View events' },
  { key: 'alerts', label: 'View alerts' },
]

function EmptyDetail({ label }: { label: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 py-10 text-center">
      <Inbox className="h-6 w-6 text-muted-foreground" strokeWidth={1.25} />
      <p className="text-xs text-muted-foreground">{label}</p>
    </div>
  )
}

interface VideoRow {
  name: string
  frames: IndexedFrame[]
  events: SecurityEvent[]
  alerts: SecurityAlert[]
  queries: QueryItem[]
}

function DetailSection({
  section,
  row,
}: {
  section: Section
  row: VideoRow
}) {
  if (section === 'captions') {
    if (row.frames.length === 0) {
      return <EmptyDetail label="No indexed captions for this video" />
    }
    return (
      <div className="flex flex-col divide-y divide-border">
        {row.frames.map((frame) => (
          <div key={frame.id} className="py-2.5 first:pt-0">
            <div className="flex items-center justify-between gap-3">
              <span className="font-mono text-xs tabular-nums text-foreground">
                {formatTimestamp(frame.timestamp_sec)}
              </span>
              <span className="text-xs text-muted-foreground">
                {frame.backend} · {frame.model}
              </span>
            </div>
            <p className="mt-1 text-sm leading-relaxed text-muted-foreground">
              {frame.caption}
            </p>
          </div>
        ))}
      </div>
    )
  }

  if (section === 'queries') {
    if (row.queries.length === 0) {
      return <EmptyDetail label="No query logs for this video" />
    }
    return (
      <div className="flex flex-col gap-2.5">
        {row.queries.map((query) => (
          <div key={query.id} className="rounded-lg border border-border/60 bg-muted/20 p-3">
            <div className="flex items-start justify-between gap-3">
              <p className="text-sm font-medium text-foreground">{query.question}</p>
              <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
                {formatTimestamp(query.timestamp)} · {query.createdAt}
              </span>
            </div>
            <MarkdownText text={query.answer || 'Waiting for answer…'} className="mt-2" />
          </div>
        ))}
      </div>
    )
  }

  if (section === 'events') {
    if (row.events.length === 0) {
      return <EmptyDetail label="No security events for this video" />
    }
    return (
      <div className="flex flex-col divide-y divide-border">
        {row.events.map((event) => (
          <div key={event.id} className="flex items-center justify-between gap-3 py-2 first:pt-0">
            <div className="flex min-w-0 items-center gap-2.5">
              <span className="font-mono text-xs tabular-nums text-muted-foreground">
                {formatTimestamp(event.timestamp_sec)}
              </span>
              <Badge variant="outline">{event.object_label}</Badge>
              <span className="truncate text-xs text-muted-foreground">{event.detail}</span>
            </div>
            <span className="shrink-0 text-xs text-muted-foreground">
              {event.zone ?? 'unspecified'} · ×{event.count}
            </span>
          </div>
        ))}
      </div>
    )
  }

  if (row.alerts.length === 0) {
    return <EmptyDetail label="No alerts fired for this video" />
  }
  return (
    <div className="flex flex-col gap-2">
      {row.alerts.map((alert) => (
        <div key={alert.id} className="rounded-lg border border-border/60 bg-muted/20 p-3">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-center gap-2">
              <span
                className={cn(
                  'rounded-full px-2 py-0.5 text-[10px] font-medium uppercase',
                  alert.severity === 'high'
                    ? 'bg-destructive/15 text-destructive'
                    : 'bg-amber-500/15 text-amber-500',
                )}
              >
                {alert.severity}
              </span>
              <span className="text-xs text-muted-foreground">{alert.rule}</span>
            </div>
            <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
              {formatTimestamp(alert.timestamp_sec)}
            </span>
          </div>
          <p className="mt-2 text-sm text-foreground">{alert.message}</p>
          <p className="mt-1 text-xs text-muted-foreground">
            {alert.zone ?? 'unspecified'} · {alert.object_label}
          </p>
        </div>
      ))}
    </div>
  )
}

export function DashboardView() {
  const indexedFrames = useAppStore((s) => s.indexedFrames)
  const events = useAppStore((s) => s.events)
  const alerts = useAppStore((s) => s.alerts)
  const queries = useAppStore((s) => s.queries)
  const serverVideo = useAppStore((s) => s.serverVideo)
  const videoMeta = useAppStore((s) => s.videoMeta)
  const isRunning = useAppStore((s) => s.isRunning)
  const securityLoading = useAppStore((s) => s.securityLoading)
  const loadSecurityData = useAppStore((s) => s.loadSecurityData)
  const clearHistory = useAppStore((s) => s.clearHistory)
  const setActiveView = useAppStore((s) => s.setActiveView)
  const previewVideo = useAppStore((s) => s.previewVideo)
  const showToast = useAppStore((s) => s.showToast)
  const [expanded, setExpanded] = useState<{ video: string; section: Section } | null>(null)
  const activeVideo =
    serverVideo?.videoPath?.split(/[\\/]/).pop() ??
    serverVideo?.filename ??
    videoMeta?.name ??
    null

  const rows = useMemo(() => {
    const byName = new Map<string, VideoRow>()
    const ensure = (name: string): VideoRow => {
      let row = byName.get(name)
      if (!row) {
        row = { name, frames: [], events: [], alerts: [], queries: [] }
        byName.set(name, row)
      }
      return row
    }
    indexedFrames.forEach((frame) => ensure(frame.video).frames.push(frame))
    events.forEach((event) => ensure(event.video).events.push(event))
    alerts.forEach((alert) => ensure(alert.video).alerts.push(alert))
    queries.forEach((query) =>
      ensure(query.video ?? 'Unassigned').queries.push(query),
    )
    if (activeVideo) ensure(activeVideo)
    const lastActivity = (row: VideoRow) =>
      Math.max(
        0,
        ...row.frames.map((item) => item.timestamp_sec),
        ...row.events.map((item) => item.timestamp_sec),
        ...row.alerts.map((item) => item.timestamp_sec),
      )
    return [...byName.values()].sort((a, b) => {
      const aRunning = isRunning && matchesVideoName(a.name, activeVideo) ? 1 : 0
      const bRunning = isRunning && matchesVideoName(b.name, activeVideo) ? 1 : 0
      if (aRunning !== bRunning) return bRunning - aRunning
      return lastActivity(b) - lastActivity(a) || a.name.localeCompare(b.name)
    })
  }, [indexedFrames, events, alerts, queries, activeVideo, isRunning])

  const toggle = (video: string, section: Section) => {
    setExpanded((current) =>
      current?.video === video && current.section === section
        ? null
        : { video, section },
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-medium tracking-tight text-foreground">Dashboard</h1>
          <p className="mt-0.5 text-xs text-muted-foreground">
            Processed videos, indexed captions, events, alerts, and query history
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => void loadSecurityData()}>
            <RefreshCw className={cn('h-3.5 w-3.5', securityLoading && 'animate-spin')} strokeWidth={1.5} />
            Refresh
          </Button>
          <Button variant="outline" size="sm" onClick={() => setActiveView('workspace')}>
            Back to preview
          </Button>
          <Button variant="ghost" size="sm" onClick={clearHistory}>
            Clear local history
          </Button>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-border bg-card">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-border text-left text-xs text-muted-foreground">
              <th className="px-3 py-2.5 font-medium">Video</th>
              <th className="px-3 py-2.5 font-medium">Status</th>
              <th className="px-3 py-2.5 font-medium">Captions</th>
              <th className="px-3 py-2.5 font-medium">Events</th>
              <th className="px-3 py-2.5 font-medium">Alerts</th>
              <th className="px-3 py-2.5 font-medium">Queries</th>
              <th className="px-3 py-2.5 text-right font-medium">Actions</th>
            </tr>
          </thead>
          <tbody>
            {rows.length === 0 && (
              <tr>
                <td colSpan={7} className="px-3 py-10 text-center text-xs text-muted-foreground">
                  No processed videos yet — load a clip in Preview and run the pipeline.
                </td>
              </tr>
            )}
            {rows.map((row) => (
              <Fragment key={row.name}>
                <tr className="border-b border-border/60 hover:bg-muted/20">
                  <td className="max-w-[280px] truncate px-3 py-2.5 font-medium text-foreground" title={row.name}>
                    {row.name}
                  </td>
                  <td className="px-3 py-2.5">
                    {isRunning && matchesVideoName(row.name, activeVideo) ? (
                      <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-500">
                        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-500" />
                        Running
                      </span>
                    ) : (
                      <span className="rounded-full border border-border px-2 py-0.5 text-[11px] text-muted-foreground">
                        {row.frames.length > 0 ? 'Indexed' : 'Pending'}
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2.5 font-mono tabular-nums text-muted-foreground">{row.frames.length}</td>
                  <td className="px-3 py-2.5 font-mono tabular-nums text-muted-foreground">{row.events.length}</td>
                  <td className="px-3 py-2.5 font-mono tabular-nums text-muted-foreground">{row.alerts.length}</td>
                  <td className="px-3 py-2.5 font-mono tabular-nums text-muted-foreground">{row.queries.length}</td>
                  <td className="px-3 py-2.5">
                    <div className="flex flex-wrap items-center justify-end gap-1.5">
                      <Button
                        variant="ghost"
                        size="icon"
                        title="Open in Preview"
                        aria-label={`Preview ${row.name}`}
                        onClick={() => {
                          if (isRunning) {
                            showToast('A job is running — preview is disabled until it finishes')
                            return
                          }
                          void previewVideo(row.name)
                        }}
                      >
                        <Eye className="h-3.5 w-3.5" strokeWidth={1.5} />
                      </Button>
                      {SECTIONS.map((section) => (
                        <Button
                          key={section.key}
                          variant="outline"
                          size="sm"
                          onClick={() => toggle(row.name, section.key)}
                        >
                          {section.label}
                        </Button>
                      ))}
                    </div>
                  </td>
                </tr>
                {expanded?.video === row.name && (
                  <tr className="border-b border-border/60 bg-muted/10">
                    <td colSpan={7} className="p-3">
                      <div className="rounded-lg border border-border bg-card p-3.5">
                        <div className="mb-3 flex items-center justify-between gap-3">
                          <h2 className="text-sm font-medium text-foreground">
                            {row.name} ·{' '}
                            {SECTIONS.find((item) => item.key === expanded.section)?.label}
                          </h2>
                          <Button variant="ghost" size="sm" onClick={() => setExpanded(null)}>
                            <X className="h-3.5 w-3.5" strokeWidth={1.5} />
                            Close
                          </Button>
                        </div>
                        <div className="max-h-[420px] w-full overflow-y-auto">
                          <DetailSection section={expanded.section} row={row} />
                        </div>
                      </div>
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
