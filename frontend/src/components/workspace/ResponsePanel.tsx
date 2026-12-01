import { useEffect, useRef, useState } from 'react'
import {
  Activity,
  Bell,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  List,
  Loader2,
  MapPin,
  MessageSquareText,
  X,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { formatTimestamp, matchesVideoName } from '@/lib/format'
import { cn } from '@/lib/utils'
import { MarkdownText } from './MarkdownText'
import { useAppStore } from '@/store/useAppStore'
import type { ResponseTab } from '@/types/workspace'

const STEP_LABELS: Record<string, string> = {
  list_videos: 'Listing available videos…',
  search_frames: 'Searching indexed captions…',
  search_nearby: 'Searching nearby coordinates…',
  get_timeline: 'Reading the frame timeline…',
  find_object: 'Finding object events…',
  get_events: 'Checking indexed events…',
  get_alerts: 'Checking triggered alerts…',
  summarize_video: 'Summarizing video…',
  inspect_frame: 'Inspecting frame with the VLM…',
}

function QueryStepsCollapsible({
  steps,
  vlmModel,
}: {
  steps: string[]
  vlmModel: string
}) {
  const [open, setOpen] = useState(false)

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="mt-2.5">
      <div className="flex items-center gap-2">
        <CollapsibleTrigger asChild>
          <button
            type="button"
            className="inline-flex items-center gap-1.5 rounded-md border border-border/70 bg-background/60 px-2 py-1 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
          >
            {open ? (
              <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.5} />
            ) : (
              <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.5} />
            )}
            <span>
              Tool steps ({steps.length})
            </span>
          </button>
        </CollapsibleTrigger>
        <Badge variant="secondary" className="text-[10px]">
          {vlmModel}
        </Badge>
      </div>

      <CollapsibleContent>
        <ol className="mt-2 ml-2 flex flex-col gap-1.5 border-l border-border/80 pl-3">
          {steps.map((step, index) => (
            <li
              key={`${step}-${index}`}
              className="flex items-baseline gap-2 text-xs text-muted-foreground"
            >
              <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground/70">
                {index + 1}.
              </span>
              <span className="text-foreground/90">
                {STEP_LABELS[step] ?? `Used ${step}`}
              </span>
            </li>
          ))}
        </ol>
      </CollapsibleContent>
    </Collapsible>
  )
}

export function ResponsePanel() {
  const activeTab = useAppStore((s) => s.activeTab)
  const setActiveTab = useAppStore((s) => s.setActiveTab)
  const responseCollapsed = useAppStore((s) => s.responseCollapsed)
  const setResponseCollapsed = useAppStore((s) => s.setResponseCollapsed)
  const queries = useAppStore((s) => s.queries)
  const captions = useAppStore((s) => s.captions)
  const isRunning = useAppStore((s) => s.isRunning)
  const streamProgress = useAppStore((s) => s.streamProgress)
  const pendingQueryId = useAppStore((s) => s.pendingQueryId)
  const querySteps = useAppStore((s) => s.querySteps)
  const events = useAppStore((s) => s.events)
  const alerts = useAppStore((s) => s.alerts)
  const seekTo = useAppStore((s) => s.seekTo)
  const serverVideo = useAppStore((s) => s.serverVideo)
  const videoMeta = useAppStore((s) => s.videoMeta)
  const serverTelemetry = useAppStore((s) => s.serverTelemetry)
  const isUploadingTelemetry = useAppStore((s) => s.isUploadingTelemetry)
  const loadTelemetryFile = useAppStore((s) => s.loadTelemetryFile)
  const clearTelemetry = useAppStore((s) => s.clearTelemetry)
  const telemetryInputRef = useRef<HTMLInputElement>(null)
  const responseScrollRef = useRef<HTMLDivElement>(null)
  const activeVideo =
    serverVideo?.videoPath?.split(/[\\/]/).pop() ??
    serverVideo?.filename ??
    videoMeta?.name ??
    null
  const videoEvents = events.filter((event) =>
    matchesVideoName(event.video, activeVideo),
  )
  const videoAlerts = alerts.filter((alert) =>
    matchesVideoName(alert.video, activeVideo),
  )
  const latestAnswer = queries[queries.length - 1]?.answer

  useEffect(() => {
    const element = responseScrollRef.current
    if (element) element.scrollTop = element.scrollHeight
  }, [queries.length, latestAnswer, pendingQueryId])

  return (
    <Collapsible
      open={!responseCollapsed}
      onOpenChange={(open) => setResponseCollapsed(!open)}
      className={cn(
        'flex flex-col rounded-xl border border-border bg-card',
        responseCollapsed ? 'shrink-0' : 'min-h-0 flex-1',
      )}
    >
      <Tabs
        value={activeTab}
        onValueChange={(v) => {
          setActiveTab(v as ResponseTab)
          if (responseCollapsed) setResponseCollapsed(false)
        }}
        className="flex min-h-0 flex-1 flex-col p-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <TabsList>
            <TabsTrigger value="response">
              <MessageSquareText className="h-3.5 w-3.5" strokeWidth={1.5} />
              Response
              {queries.length > 0 && (
                <span className="ml-1 text-[11px] tabular-nums text-muted-foreground">
                  {queries.length}
                </span>
              )}
            </TabsTrigger>
            <TabsTrigger value="stream">
              {isRunning ? (
                <>
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse" />
                  Live stream
                </>
              ) : (
                <>
                  <Activity className="h-3.5 w-3.5" strokeWidth={1.5} />
                  Frame captions
                </>
              )}
              {captions.length > 0 && (
                <span className="ml-1 text-[11px] tabular-nums text-muted-foreground">
                  {captions.length}
                </span>
              )}
            </TabsTrigger>
            <TabsTrigger value="alerts">
              <Bell className="h-3.5 w-3.5" strokeWidth={1.5} />
              Alerts
              {videoAlerts.length > 0 && (
                <span className="ml-1 text-[11px] tabular-nums text-muted-foreground">
                  {videoAlerts.length}
                </span>
              )}
            </TabsTrigger>
            <TabsTrigger value="events">
              <List className="h-3.5 w-3.5" strokeWidth={1.5} />
              Events
              {videoEvents.length > 0 && (
                <span className="ml-1 text-[11px] tabular-nums text-muted-foreground">
                  {videoEvents.length}
                </span>
              )}
            </TabsTrigger>
          </TabsList>

          <div className="flex items-center gap-2">
            {streamProgress > 0 && (
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <span className="tabular-nums">{streamProgress}%</span>
                <div className="h-1 w-20 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full bg-foreground transition-[width] duration-150"
                    style={{ width: `${streamProgress}%` }}
                  />
                </div>
              </div>
            )}

            <input
              ref={telemetryInputRef}
              type="file"
              accept=".json,.jsonl,application/json"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (file) void loadTelemetryFile(file)
              }}
            />

            {serverTelemetry ? (
              <div
                className="flex h-8 items-center gap-1 rounded-md border border-border bg-background pl-2.5 pr-1 text-xs"
                title={`${serverTelemetry.filename} (${serverTelemetry.pointCount} pts, ${serverTelemetry.minTs.toFixed(1)}s–${serverTelemetry.maxTs.toFixed(1)}s)`}
              >
                <button
                  type="button"
                  disabled={isRunning || isUploadingTelemetry}
                  onClick={() => telemetryInputRef.current?.click()}
                  className="flex items-center gap-1.5 text-foreground hover:text-foreground/80 disabled:opacity-50"
                >
                  <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-500" />
                  <span className="max-w-[120px] truncate">{serverTelemetry.filename}</span>
                  <span className="text-muted-foreground">({serverTelemetry.pointCount})</span>
                </button>
                <button
                  type="button"
                  disabled={isRunning}
                  onClick={clearTelemetry}
                  aria-label="Clear telemetry"
                  title="Remove telemetry (fall back to simulated)"
                  className="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground disabled:opacity-50"
                >
                  <X className="h-3 w-3" strokeWidth={1.5} />
                </button>
              </div>
            ) : (
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={isRunning || isUploadingTelemetry}
                onClick={() => telemetryInputRef.current?.click()}
                title="Upload drone telemetry (.json or .jsonl)"
              >
                {isUploadingTelemetry ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
                ) : (
                  <MapPin className="h-3.5 w-3.5 text-muted-foreground" strokeWidth={1.5} />
                )}
                {isUploadingTelemetry ? 'Telemetry…' : 'Telemetry'}
              </Button>
            )}

            <CollapsibleTrigger asChild>
              <Button variant="outline" size="sm">
                {responseCollapsed ? (
                  <>
                    <ChevronUp className="h-3.5 w-3.5" strokeWidth={1.5} />
                    Expand
                  </>
                ) : (
                  <>
                    <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.5} />
                    Collapse
                  </>
                )}
              </Button>
            </CollapsibleTrigger>
          </div>
        </div>

        <CollapsibleContent className="min-h-0 flex-1 flex flex-col">
          <TabsContent
            ref={responseScrollRef}
            value="response"
            className="min-h-0 flex-1 overflow-y-auto"
          >
            {queries.length === 0 ? (
              <div className="flex h-full min-h-[100px] items-center justify-center rounded-lg bg-muted/40 px-4 text-center">
                <p className="text-xs text-muted-foreground">
                  Seek to any frame and submit a query below
                </p>
              </div>
            ) : (
              <div className="flex flex-col gap-2.5">
                {queries.map((item) => {
                  const steps =
                    item.steps ?? (item.id === pendingQueryId ? querySteps : [])
                  return (
                    <div
                      key={item.id}
                      className="rounded-lg border border-border/60 bg-muted/20 p-3"
                    >
                      <div className="flex items-start justify-between gap-3">
                        <p className="text-sm font-medium text-foreground">{item.question}</p>
                        <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">
                          {formatTimestamp(item.timestamp)}
                        </span>
                      </div>
                      <div className="mt-2">
                        {item.answer ? (
                          <MarkdownText text={item.answer} />
                        ) : (
                          <p className="flex items-center gap-2 text-sm text-muted-foreground">
                            <Loader2
                              className="h-3.5 w-3.5 animate-spin"
                              strokeWidth={1.5}
                            />
                            {item.id === pendingQueryId
                              ? 'Analyst is thinking…'
                              : 'Waiting for answer…'}
                          </p>
                        )}
                      </div>
                      {steps.length > 0 && (
                        <QueryStepsCollapsible steps={steps} vlmModel={item.vlmModel} />
                      )}
                    </div>
                  )
                })}
              </div>
            )}
          </TabsContent>

          <TabsContent value="stream" className="min-h-0 flex-1 overflow-y-auto">
            {captions.length === 0 ? (
              <div className="flex h-full min-h-[100px] items-center justify-center rounded-lg bg-muted/40 px-4 text-center">
                <p className="text-xs text-muted-foreground">
                  {isRunning
                    ? 'Waiting for the first captioned frame…'
                    : 'Click Run to caption frames with the backend'}
                </p>
              </div>
            ) : (
              <div className="flex flex-col divide-y divide-border">
                {captions.map((event) => (
                  <button
                    key={event.id}
                    type="button"
                    onClick={() => seekTo(event.timestamp)}
                    title={`Jump to ${formatTimestamp(event.timestamp)}`}
                    className="w-full cursor-pointer rounded-md px-2 py-2.5 text-left transition-colors first:pt-1.5 last:pb-1.5 hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-medium tabular-nums text-foreground">
                        {formatTimestamp(event.timestamp)}
                      </span>
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-xs text-muted-foreground">{event.model}</span>
                        {event.confidence !== null && (
                          <span className="text-xs tabular-nums text-muted-foreground">
                            {Math.round(event.confidence * 100)}%
                          </span>
                        )}
                        {event.objects.map((obj) => (
                          <Badge key={obj} variant="outline">
                            {obj}
                          </Badge>
                        ))}
                      </div>
                    </div>
                    <p className="mt-1 text-sm text-muted-foreground">{event.caption}</p>
                  </button>
                ))}
              </div>
            )}
          </TabsContent>

          <TabsContent value="alerts" className="min-h-0 flex-1 overflow-y-auto">
            {videoAlerts.length === 0 ? (
              <div className="flex h-full min-h-[100px] items-center justify-center rounded-lg bg-muted/40 px-4 text-center">
                <p className="text-xs text-muted-foreground">No alerts fired yet</p>
              </div>
            ) : (
              <div className="flex flex-col gap-2">
                {videoAlerts.map((alert) => (
                  <button
                    key={alert.id}
                    type="button"
                    onClick={() => seekTo(alert.timestamp_sec)}
                    title={`Jump to ${formatTimestamp(alert.timestamp_sec)}`}
                    className="w-full cursor-pointer rounded-lg border border-border/60 bg-muted/20 p-3 text-left transition-colors hover:border-border hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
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
                      <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">
                        {formatTimestamp(alert.timestamp_sec)}
                      </span>
                    </div>
                    <p className="mt-2 text-sm text-foreground">{alert.message}</p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      {alert.video}
                      {alert.zone ? ` · ${alert.zone}` : ''} · {alert.object_label}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </TabsContent>

          <TabsContent value="events" className="min-h-0 flex-1 overflow-y-auto">
            {videoEvents.length === 0 ? (
              <div className="flex h-full min-h-[100px] items-center justify-center rounded-lg bg-muted/40 px-4 text-center">
                <p className="text-xs text-muted-foreground">No indexed events yet</p>
              </div>
            ) : (
              <div className="flex flex-col divide-y divide-border">
                {videoEvents.map((event) => (
                  <button
                    key={event.id}
                    type="button"
                    onClick={() => seekTo(event.timestamp_sec)}
                    title={`Jump to ${formatTimestamp(event.timestamp_sec)}`}
                    className="flex w-full cursor-pointer items-center justify-between gap-3 rounded-md px-2 py-2 text-left transition-colors first:pt-1.5 hover:bg-muted/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span className="text-xs tabular-nums text-muted-foreground">
                        {formatTimestamp(event.timestamp_sec)}
                      </span>
                      <Badge variant="outline">{event.object_label}</Badge>
                    </div>
                    <span className="shrink-0 text-xs text-muted-foreground">
                      {event.zone ?? 'unspecified'} · ×{event.count}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </TabsContent>
        </CollapsibleContent>
      </Tabs>
    </Collapsible>
  )
}
