import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { formatBytes, formatTimestamp } from '@/lib/format'
import { useAppStore } from '@/store/useAppStore'

export function DashboardView() {
  const models = useAppStore((s) => s.models)
  const videoMeta = useAppStore((s) => s.videoMeta)
  const captions = useAppStore((s) => s.captions)
  const queries = useAppStore((s) => s.queries)
  const clearHistory = useAppStore((s) => s.clearHistory)
  const setActiveView = useAppStore((s) => s.setActiveView)

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-medium tracking-tight text-foreground">
            Dashboard
          </h1>
          <p className="text-xs text-muted-foreground">
            Pipeline configuration, indexed captions, and query history
          </p>
        </div>

        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setActiveView('workspace')}>
            Back to preview
          </Button>
          {(captions.length > 0 || queries.length > 0) && (
            <Button variant="ghost" size="sm" onClick={clearHistory}>
              Clear history
            </Button>
          )}
        </div>
      </div>

      {/* Stat strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-border bg-card p-4">
          <p className="text-xs text-muted-foreground">Active video</p>
          <p className="mt-1.5 truncate text-sm font-medium text-foreground">
            {videoMeta ? videoMeta.name : 'None'}
          </p>
          <p className="mt-0.5 text-xs tabular-nums text-muted-foreground">
            {videoMeta ? formatBytes(videoMeta.size) : 'No file loaded'}
          </p>
        </div>

        <div className="rounded-xl border border-border bg-card p-4">
          <p className="text-xs text-muted-foreground">Vision models</p>
          <p className="mt-1.5 truncate text-sm font-medium text-foreground">
            {models.blip} · {models.vlm}
          </p>
          <p className="mt-0.5 truncate text-xs text-muted-foreground">
            {models.embedder} · {models.llm}
          </p>
        </div>

        <div className="rounded-xl border border-border bg-card p-4">
          <p className="text-xs text-muted-foreground">Indexed captions</p>
          <p className="mt-1.5 font-mono text-2xl font-medium tabular-nums text-foreground">
            {captions.length}
          </p>
        </div>

        <div className="rounded-xl border border-border bg-card p-4">
          <p className="text-xs text-muted-foreground">Frame queries</p>
          <p className="mt-1.5 font-mono text-2xl font-medium tabular-nums text-foreground">
            {queries.length}
          </p>
        </div>
      </div>

      {/* Logs */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-border bg-card p-4">
          <h2 className="text-sm font-medium text-foreground">Indexed captions</h2>
          {captions.length === 0 ? (
            <p className="mt-3 text-xs text-muted-foreground">
              No captions recorded yet
            </p>
          ) : (
            <div className="mt-3 flex max-h-[360px] flex-col divide-y divide-border overflow-y-auto">
              {captions.map((c) => (
                <div key={c.id} className="py-2.5 first:pt-0 last:pb-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs tabular-nums text-foreground">
                      {formatTimestamp(c.timestamp)}
                    </span>
                    <span className="font-mono text-xs tabular-nums text-muted-foreground">
                      {c.model}
                  {c.confidence !== null && ` · ${Math.round(c.confidence * 100)}%`}
                    </span>
                  </div>
                  <p className="mt-1 text-sm text-muted-foreground">{c.caption}</p>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {c.objects.map((obj) => (
                      <Badge key={obj} variant="outline">
                        {obj}
                      </Badge>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="rounded-xl border border-border bg-card p-4">
          <h2 className="text-sm font-medium text-foreground">Query log</h2>
          {queries.length === 0 ? (
            <p className="mt-3 text-xs text-muted-foreground">
              No queries recorded yet
            </p>
          ) : (
            <div className="mt-3 flex max-h-[360px] flex-col divide-y divide-border overflow-y-auto">
              {queries.map((q) => (
                <div key={q.id} className="py-2.5 first:pt-0 last:pb-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs tabular-nums text-foreground">
                      {formatTimestamp(q.timestamp)}
                    </span>
                    <span className="font-mono text-xs tabular-nums text-muted-foreground">
                      {q.createdAt}
                    </span>
                  </div>
                  <p className="mt-1 text-sm font-medium text-foreground">{q.question}</p>
                  <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                    {q.answer}
                  </p>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  )
}
