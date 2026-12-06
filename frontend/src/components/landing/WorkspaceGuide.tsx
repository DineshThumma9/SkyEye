import { useState } from 'react'
import { ArrowRight, CheckCircle2, FileJson, MessageSquare, Play, ShieldAlert, UploadCloud } from 'lucide-react'
import { cn } from '@/lib/utils'

interface GuideStep {
  id: string
  tab: string
  location: string
  headline: string
  description: string
  highlights: string[]
}

const STEPS: GuideStep[] = [
  {
    id: 'upload',
    tab: '1. Load Footage',
    location: 'Center Dropzone & Telemetry Button',
    headline: 'Drop drone video and optional GPS telemetry',
    description:
      'Start in Preview by dropping any .mp4, .mov, .mkv, .avi, .webm, or .m4v file. If you have flight logs, attach a JSON or JSONL telemetry file using the upload button at the top-right edge of the response panel.',
    highlights: [
      'Frames are paired automatically with nearest lat, lon, and altitude.',
      'Video and telemetry length mismatches show an immediate warning.',
    ],
  },
  {
    id: 'models',
    tab: '2. Configure & Run',
    location: 'Top Bar (4 Model Selectors + Run)',
    headline: 'Pick your models and start indexing',
    description:
      'Choose your Captioner (Florence-2 by default), VLM, Embedder, and LLM from the four dropdowns in the top bar. Confirm the green backend indicator is online, then click Run.',
    highlights: [
      'Ingestion runs once per video and saves everything to SQLite index.db.',
      'Progress, frame count, and ETA stream live in the status banner.',
    ],
  },
  {
    id: 'inspect',
    tab: '3. Stream, Alerts & Events',
    location: 'Response Panel Tabs',
    headline: 'Click any result to jump straight to that moment',
    description:
      'Switch between Stream (live captions), Alerts (rule firings like restricted_zone or person_vehicle_proximity), and Events (object detections). Clicking any entry seeks the video player directly to its timestamp.',
    highlights: [
      'Six deterministic alert rules run automatically with per-rule cooldowns.',
      'No manual video scrubbing required.',
    ],
  },
  {
    id: 'ask',
    tab: '4. Ask & Review',
    location: 'Bottom QueryBar & Left Sidebar → Dashboard',
    headline: 'Ask questions in plain English or review past flights',
    description:
      'Type any question in the bottom QueryBar. The 9-tool LangChain analyst searches captions, coordinates, and vectors—and only calls a VLM when a frame needs closer inspection. Switch to Dashboard in the sidebar for per-video history.',
    highlights: [
      'Collapsible tool steps under each answer show how it was found.',
      'Dashboard groups indexed captions, query logs, events, and alerts by video.',
    ],
  },
]

export function WorkspaceGuide({ onEnterWorkspace }: { onEnterWorkspace: () => void }) {
  const [activeId, setActiveId] = useState<string>('upload')
  const step = STEPS.find((s) => s.id === activeId) ?? STEPS[0]

  return (
    <div className="overflow-hidden rounded-2xl border border-border bg-card">
      {/* Clean Step Tabs */}
      <div
        className="grid grid-cols-2 border-b border-border bg-muted/25 sm:grid-cols-4"
        role="tablist"
        aria-label="Workspace guide"
      >
        {STEPS.map((item) => {
          const isActive = item.id === activeId
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => setActiveId(item.id)}
              className={cn(
                'border-b-2 px-4 py-3.5 text-left text-xs font-medium transition-colors cursor-pointer',
                isActive
                  ? 'border-foreground bg-card text-foreground'
                  : 'border-transparent text-muted-foreground hover:bg-card/50 hover:text-foreground',
              )}
            >
              {item.tab}
            </button>
          )
        })}
      </div>

      {/* Spacious Two-Part Content */}
      <div className="grid gap-8 p-6 sm:p-10 lg:grid-cols-12 lg:items-center lg:gap-12">
        {/* Left: Clean Explanation */}
        <div className="lg:col-span-6">
          <div className="text-xs font-medium text-muted-foreground">{step.location}</div>
          <h3 className="mt-2 text-xl font-semibold tracking-tight text-foreground sm:text-2xl">
            {step.headline}
          </h3>
          <p className="mt-3 text-sm leading-relaxed text-muted-foreground">{step.description}</p>

          <ul className="mt-6 flex flex-col gap-2.5">
            {step.highlights.map((line) => (
              <li key={line} className="flex items-start gap-2.5 text-xs leading-relaxed text-foreground/85">
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" strokeWidth={1.75} />
                <span>{line}</span>
              </li>
            ))}
          </ul>

          <button
            type="button"
            onClick={onEnterWorkspace}
            className="mt-7 inline-flex items-center gap-1.5 text-xs font-medium text-foreground hover:underline cursor-pointer"
          >
            Try this in Workspace
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Right: Focused Visual for ONLY the Active Step */}
        <div className="lg:col-span-6">
          <div className="flex min-h-[240px] flex-col justify-center rounded-xl border border-border bg-background p-6">
            {step.id === 'upload' && (
              <div className="flex flex-col gap-4">
                <div className="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border py-8 text-center">
                  <UploadCloud className="h-6 w-6 text-muted-foreground" strokeWidth={1.5} />
                  <div className="text-sm font-medium text-foreground">Drop drone video here</div>
                  <div className="text-xs text-muted-foreground">
                    .mp4 · .mov · .mkv · .avi · .webm
                  </div>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border bg-card px-4 py-2.5 text-xs">
                  <span className="inline-flex items-center gap-2 text-muted-foreground">
                    <FileJson className="h-4 w-4 text-foreground" strokeWidth={1.5} />
                    telemetry_north_gate.jsonl
                  </span>
                  <span className="font-mono text-[11px] text-emerald-500">Synced</span>
                </div>
              </div>
            )}

            {step.id === 'models' && (
              <div className="flex flex-col gap-4">
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg border border-border bg-card px-3 py-2.5">
                    <div className="text-[11px] text-muted-foreground">Caption</div>
                    <div className="mt-0.5 font-medium text-foreground">Florence-2</div>
                  </div>
                  <div className="rounded-lg border border-border bg-card px-3 py-2.5">
                    <div className="text-[11px] text-muted-foreground">VLM</div>
                    <div className="mt-0.5 font-medium text-foreground">Qwen2.5-VL</div>
                  </div>
                  <div className="rounded-lg border border-border bg-card px-3 py-2.5">
                    <div className="text-[11px] text-muted-foreground">Embedder</div>
                    <div className="mt-0.5 font-medium text-foreground">embeddinggemma-2</div>
                  </div>
                  <div className="rounded-lg border border-border bg-card px-3 py-2.5">
                    <div className="text-[11px] text-muted-foreground">LLM</div>
                    <div className="mt-0.5 font-medium text-foreground">Groq / Ollama</div>
                  </div>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border bg-card px-4 py-2.5 text-xs">
                  <span className="inline-flex items-center gap-2 text-muted-foreground">
                    <span className="h-2 w-2 rounded-full bg-emerald-500" />
                    Backend online
                  </span>
                  <span className="inline-flex items-center gap-1.5 rounded-md bg-primary px-3 py-1 font-medium text-primary-foreground">
                    <Play className="h-3 w-3" />
                    Run
                  </span>
                </div>
              </div>
            )}

            {step.id === 'inspect' && (
              <div className="flex flex-col gap-3 text-xs">
                <div className="flex items-center gap-4 border-b border-border pb-2.5 text-muted-foreground">
                  <span>Response</span>
                  <span>Stream</span>
                  <span className="font-medium text-foreground">Alerts (2)</span>
                  <span>Events (6)</span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border bg-card px-3.5 py-3">
                  <div className="flex items-center gap-2.5">
                    <ShieldAlert className="h-4 w-4 shrink-0 text-amber-500" strokeWidth={1.5} />
                    <div>
                      <div className="font-medium text-foreground">person_vehicle_proximity</div>
                      <div className="text-[11px] text-muted-foreground">
                        Person approached silver sedan · North Gate
                      </div>
                    </div>
                  </div>
                  <span className="rounded bg-secondary px-2 py-1 font-mono text-[11px] tabular-nums text-foreground">
                    00:42
                  </span>
                </div>
                <div className="flex items-center justify-between rounded-lg border border-border bg-card px-3.5 py-3">
                  <div>
                    <div className="font-medium text-foreground">restricted_zone</div>
                    <div className="text-[11px] text-muted-foreground">
                      Perimeter entry detected · 48m AGL
                    </div>
                  </div>
                  <span className="rounded bg-secondary px-2 py-1 font-mono text-[11px] tabular-nums text-foreground">
                    00:51
                  </span>
                </div>
              </div>
            )}

            {step.id === 'ask' && (
              <div className="flex flex-col gap-3 text-xs">
                <div className="rounded-lg border border-border bg-card px-3.5 py-3">
                  <div className="text-[11px] text-muted-foreground">Question</div>
                  <div className="mt-1 font-medium text-foreground">
                    “Did anyone approach a parked vehicle near the north gate?”
                  </div>
                </div>
                <div className="rounded-lg border border-border bg-card px-3.5 py-3 leading-relaxed text-muted-foreground">
                  <span className="text-foreground">Yes.</span> At{' '}
                  <span className="rounded bg-secondary px-1.5 py-0.5 font-mono text-[11px] tabular-nums text-foreground">
                    00:42
                  </span>
                  , one person walked toward a silver sedan at the north gate.
                </div>
                <div className="flex items-center gap-2 px-1 text-[11px] text-muted-foreground">
                  <MessageSquare className="h-3.5 w-3.5" strokeWidth={1.5} />
                  <span>Tools used: search_frames → get_alerts</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
