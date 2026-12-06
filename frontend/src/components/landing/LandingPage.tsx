import { ArrowRight, Compass, Database, Eye, LayoutDashboard, Moon, ShieldAlert, Sun } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useSmoothNavigate } from '@/lib/navigation'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/store/useAppStore'
import { WorkspaceGuide } from './WorkspaceGuide'

const CAPABILITIES = [
  {
    icon: Compass,
    title: 'Video & GPS Telemetry',
    body: 'Hybrid interval and motion sampling pairs every frame with its nearest latitude, longitude, and altitude.',
  },
  {
    icon: Eye,
    title: 'Florence-2 & YOLOv8',
    body: 'Generates frame captions and detects people and vehicles once during ingest—no repeated VLM passes.',
  },
  {
    icon: ShieldAlert,
    title: 'Six Alert Rules',
    body: 'Evaluates restricted_zone, sustained_presence, repeat_sighting, person_vehicle_proximity, motion_activity, and after_hours.',
  },
  {
    icon: Database,
    title: 'SQLite Hybrid Search',
    body: 'Combines FTS5 BM25, R*Tree coordinate queries, and cosine vectors inside a single index.db file.',
  },
]

const ALERT_RULES = [
  { name: 'restricted_zone', desc: 'Entries inside geo-fenced zone polygons' },
  { name: 'sustained_presence', desc: 'Dwell time exceeding frame threshold' },
  { name: 'repeat_sighting', desc: 'Recurring detections across patrol passes' },
  { name: 'person_vehicle_proximity', desc: 'Close contact between person and vehicle' },
  { name: 'motion_activity', desc: 'Movement spikes above baseline score' },
  { name: 'after_hours', desc: 'Activity outside permitted patrol hours' },
]

function SkyEyeMark() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      className="h-5 w-5 text-foreground"
      aria-hidden="true"
    >
      <circle cx="12" cy="12" r="8.5" stroke="currentColor" strokeWidth="1.5" />
      <circle cx="12" cy="12" r="2.75" stroke="currentColor" strokeWidth="1.5" />
      <path
        d="M12 2v3M12 19v3M2 12h3M19 12h3"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
    </svg>
  )
}

export function LandingPage() {
  const smoothNavigate = useSmoothNavigate()
  const theme = useAppStore((s) => s.theme)
  const toggleTheme = useAppStore((s) => s.toggleTheme)
  const backendStatus = useAppStore((s) => s.backendStatus)

  return (
    <div className="min-h-screen bg-background text-foreground">
      {/* Header */}
      <header className="border-b border-border bg-background">
        <div className="mx-auto flex h-14 max-w-5xl items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="flex items-center gap-2 text-sm font-semibold tracking-tight text-foreground">
              <SkyEyeMark />
              <span>SkyEye</span>
            </span>
            <span
              title={
                backendStatus === 'online'
                  ? 'Backend online'
                  : backendStatus === 'offline'
                    ? 'Backend offline'
                    : 'Checking backend'
              }
              className={cn(
                'h-1.5 w-1.5 rounded-full',
                backendStatus === 'online'
                  ? 'bg-emerald-500'
                  : backendStatus === 'offline'
                    ? 'bg-amber-500'
                    : 'bg-muted-foreground',
              )}
            />
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="icon"
              onClick={toggleTheme}
              aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
              title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            >
              {theme === 'dark' ? (
                <Sun className="h-4 w-4" strokeWidth={1.5} />
              ) : (
                <Moon className="h-4 w-4" strokeWidth={1.5} />
              )}
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => smoothNavigate('/dashboard')}
              className="hidden sm:inline-flex"
            >
              Dashboard
            </Button>
            <Button
              size="sm"
              onClick={() => smoothNavigate('/workspace')}
              className="gap-1.5"
            >
              Open Workspace
              <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-5xl px-4 sm:px-6">
        {/* Clean, Spacious Hero */}
        <section className="mx-auto max-w-2xl pt-16 pb-12 text-center sm:pt-20 sm:pb-14">
          <h1 className="text-3xl font-semibold tracking-tight text-foreground sm:text-5xl sm:leading-[1.08]">
            Turn drone patrol footage into a searchable security record.
          </h1>
          <p className="mt-4 text-base leading-relaxed text-muted-foreground">
            Upload aerial video and telemetry, run captioning and object detection once, and ask a
            tool-calling analyst questions that jump straight to the exact timestamp.
          </p>
          <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
            <Button
              size="lg"
              onClick={() => smoothNavigate('/workspace')}
              className="h-10 gap-2 px-5"
            >
              Open Workspace
              <ArrowRight className="h-4 w-4" />
            </Button>
            <Button
              variant="outline"
              size="lg"
              onClick={() => smoothNavigate('/dashboard')}
              className="h-10 gap-2 px-5"
            >
              <LayoutDashboard className="h-4 w-4" strokeWidth={1.5} />
              View Dashboard
            </Button>
          </div>
        </section>

        {/* Single Unified Interactive Guide */}
        <section className="pb-16 sm:pb-20">
          <WorkspaceGuide onEnterWorkspace={() => smoothNavigate('/workspace')} />
        </section>

        {/* Open 4-Column Capabilities */}
        <section className="border-t border-border py-14 sm:py-16">
          <div className="grid gap-8 sm:grid-cols-2 lg:grid-cols-4">
            {CAPABILITIES.map(({ icon: Icon, title, body }) => (
              <div key={title} className="flex flex-col gap-2">
                <Icon className="h-4 w-4 text-muted-foreground" strokeWidth={1.5} />
                <h2 className="mt-1 text-sm font-semibold text-foreground">{title}</h2>
                <p className="text-xs leading-relaxed text-muted-foreground">{body}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Two-Stage Video RAG Split */}
        <section className="border-t border-border py-14 sm:py-16">
          <div className="max-w-xl">
            <h2 className="text-2xl font-semibold tracking-tight text-foreground">
              Two-stage Video RAG
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-muted-foreground">
              Heavy vision inference runs once during ingestion. Every question afterwards queries
              your local index without re-scanning the video.
            </p>
          </div>

          <div className="mt-8 grid gap-8 sm:grid-cols-2">
            <div className="border-t border-border pt-5">
              <div className="font-mono text-xs text-muted-foreground">Stage 01</div>
              <h3 className="mt-1.5 text-base font-semibold text-foreground">Offline ingestion</h3>
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                Samples frames via interval or motion gate, runs Florence-2 captioning and aerial
                YOLOv8 detection, evaluates alert rules, and writes frames, FTS5 tokens, R*Tree
                coordinates, and embeddings into <code className="text-[11px]">index.db</code>.
              </p>
            </div>

            <div className="border-t border-border pt-5">
              <div className="font-mono text-xs text-muted-foreground">Stage 02</div>
              <h3 className="mt-1.5 text-base font-semibold text-foreground">Online querying</h3>
              <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                A 9-tool LangChain agent combines FTS5 BM25, cosine similarity, Reciprocal Rank
                Fusion, and spatial radius search—calling cached{' '}
                <code className="text-[11px]">inspect_frame</code> VLM checks only when captions are
                not enough.
              </p>
            </div>
          </div>
        </section>

        {/* Alert Rules & Dashboard Split */}
        <section className="border-t border-border py-14 sm:py-16">
          <div className="grid gap-10 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <h2 className="text-lg font-semibold tracking-tight text-foreground">
                Deterministic alert rules
              </h2>
              <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                Evaluated automatically with per-rule cooldowns as frames are indexed.
              </p>

              <div className="mt-5 grid gap-x-8 gap-y-4 sm:grid-cols-2">
                {ALERT_RULES.map((rule) => (
                  <div key={rule.name} className="border-t border-border pt-3">
                    <code className="font-mono text-xs font-medium text-foreground">
                      {rule.name}
                    </code>
                    <p className="mt-1 text-xs leading-relaxed text-muted-foreground">
                      {rule.desc}
                    </p>
                  </div>
                ))}
              </div>
            </div>

            <div className="flex flex-col justify-between rounded-2xl border border-border bg-card p-6 lg:col-span-5">
              <div>
                <h2 className="text-lg font-semibold tracking-tight text-foreground">
                  Review everything in Dashboard
                </h2>
                <p className="mt-2 text-xs leading-relaxed text-muted-foreground">
                  Switch to Dashboard from the left sidebar anytime to browse every ingested video
                  alongside its indexed captions, query logs, events, and alerts—with one-click
                  video preview.
                </p>
              </div>

              <div className="mt-6 flex flex-wrap gap-2.5">
                <Button
                  variant="outline"
                  onClick={() => smoothNavigate('/dashboard')}
                  className="gap-2"
                >
                  <LayoutDashboard className="h-4 w-4" strokeWidth={1.5} />
                  Open Dashboard
                </Button>
                <Button
                  onClick={() => smoothNavigate('/workspace')}
                  className="gap-1.5"
                >
                  Open Workspace
                  <ArrowRight className="h-4 w-4" />
                </Button>
              </div>
            </div>
          </div>
        </section>

        {/* Minimal Footer */}
        <footer className="flex flex-wrap items-center justify-between gap-4 border-t border-border py-8">
          <p className="text-xs text-muted-foreground">
            SkyEye · Local-first drone video RAG & security workspace
          </p>
          <div className="flex items-center gap-4 text-xs">
            <button
              type="button"
              onClick={() => smoothNavigate('/dashboard')}
              className="text-muted-foreground transition-colors hover:text-foreground cursor-pointer"
            >
              Dashboard
            </button>
            <button
              type="button"
              onClick={() => smoothNavigate('/workspace')}
              className="inline-flex items-center gap-1 font-medium text-foreground hover:underline cursor-pointer"
            >
              Open Workspace
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </footer>
      </main>
    </div>
  )
}
