import { useEffect, useRef } from 'react'
import {
  Activity,
  Captions,
  ChevronDown,
  ChevronUp,
  Loader2,
  MessageSquareText,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@/components/ui/collapsible'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { formatTimestamp } from '@/lib/format'
import { cn } from '@/lib/utils'
import { MarkdownText } from './MarkdownText'
import { useAppStore } from '@/store/useAppStore'
import type { ResponseTab } from '@/types/workspace'

const STEP_LABELS: Record<string, string> = {
  list_videos: 'Listing available videos…',
  search_frames: 'Searching indexed captions…',
  get_timeline: 'Reading the frame timeline…',
  find_object: 'Finding object events…',
  inspect_frame: 'Inspecting frame with the VLM…',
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
  const responseScrollRef = useRef<HTMLDivElement>(null)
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
                <span className="ml-1 font-mono text-[11px] tabular-nums text-muted-foreground">
                  {queries.length}
                </span>
              )}
            </TabsTrigger>
            <TabsTrigger value="stream">
              <Activity className="h-3.5 w-3.5" strokeWidth={1.5} />
              Live stream
              {isRunning && (
                <span className="ml-1 h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse" />
              )}
            </TabsTrigger>
            <TabsTrigger value="captions">
              <Captions className="h-3.5 w-3.5" strokeWidth={1.5} />
              Frame captions
              {captions.length > 0 && (
                <span className="ml-1 font-mono text-[11px] tabular-nums text-muted-foreground">
                  {captions.length}
                </span>
              )}
            </TabsTrigger>
          </TabsList>

          <div className="flex items-center gap-2">
            {streamProgress > 0 && (
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <span className="font-mono tabular-nums">{streamProgress}%</span>
                <div className="h-1 w-20 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full bg-foreground transition-[width] duration-150"
                    style={{ width: `${streamProgress}%` }}
                  />
                </div>
              </div>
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
                        <span className="shrink-0 font-mono text-[11px] tabular-nums text-muted-foreground">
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
                        <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                          <Badge variant="secondary" className="text-[10px]">
                            {item.vlmModel}
                          </Badge>
                          {steps.map((step, index) => (
                            <span
                              key={`${step}-${index}`}
                              className="rounded-full border border-border px-2 py-0.5 text-[11px] text-muted-foreground"
                            >
                              {STEP_LABELS[step] ?? `Used ${step}`}
                            </span>
                          ))}
                        </div>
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
                  Click Run to caption frames with the backend
                </p>
              </div>
            ) : (
              <div className="flex flex-col divide-y divide-border">
                {captions.map((event) => (
                  <div key={event.id} className="flex items-start gap-3 py-2.5 first:pt-1 last:pb-1">
                    <span className="mt-0.5 shrink-0 font-mono text-xs tabular-nums text-muted-foreground">
                      {formatTimestamp(event.timestamp)}
                    </span>
                    <div className="min-w-0 flex-1">
                      <p className="text-sm text-foreground">{event.caption}</p>
                      <div className="mt-1 flex items-center gap-2 text-xs text-muted-foreground">
                        <span>{event.model}</span>
                        {event.confidence !== null && (
                          <>
                            <span>·</span>
                            <span className="font-mono tabular-nums">
                              {Math.round(event.confidence * 100)}% confidence
                            </span>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </TabsContent>

          <TabsContent value="captions" className="min-h-0 flex-1 overflow-y-auto">
            {captions.length === 0 ? (
              <div className="flex h-full min-h-[100px] items-center justify-center rounded-lg bg-muted/40 px-4 text-center">
                <p className="text-xs text-muted-foreground">
                  No indexed frame captions yet
                </p>
              </div>
            ) : (
              <div className="flex flex-col divide-y divide-border">
                {captions.map((event) => (
                  <div key={event.id} className="py-2.5 first:pt-1 last:pb-1">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-xs font-medium tabular-nums text-foreground">
                        {formatTimestamp(event.timestamp)}
                      </span>
                      <div className="flex flex-wrap gap-1.5">
                        {event.objects.map((obj) => (
                          <Badge key={obj} variant="outline">
                            {obj}
                          </Badge>
                        ))}
                      </div>
                    </div>
                    <p className="mt-1 text-sm text-muted-foreground">{event.caption}</p>
                  </div>
                ))}
              </div>
            )}
          </TabsContent>
        </CollapsibleContent>
      </Tabs>
    </Collapsible>
  )
}
