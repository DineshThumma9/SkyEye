import { useState } from 'react'
import {
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  FileJson,
  MessageSquare,
  Play,
  Radar,
  ShieldAlert,
  UploadCloud,
} from 'lucide-react'
import { cn } from '@/lib/utils'

interface GuideStep {
  id: 'upload' | 'models' | 'inspect' | 'ask'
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

const SAMPLE_QUESTIONS = [
  {
    q: 'Did anyone approach a parked vehicle near the north gate?',
    time: '00:42',
    answer:
      'Yes. At 00:42, one person walked toward a silver sedan parked beside the north perimeter gate, triggering a person_vehicle_proximity alert.',
    tools: ['search_frames', 'get_alerts', 'seek'],
  },
  {
    q: 'Any restricted zone entries during this flight?',
    time: '00:51',
    answer:
      'One restricted_zone alert fired at 00:51 inside North Gate at 48m altitude (motion score 0.78).',
    tools: ['get_alerts', 'get_timeline'],
  },
]

export function WorkspaceGuide({ onEnterWorkspace }: { onEnterWorkspace: () => void }) {
  const [activeId, setActiveId] = useState<GuideStep['id']>('upload')
  const [withTelemetry, setWithTelemetry] = useState(true)
  const [inspectTab, setInspectTab] = useState<'stream' | 'alerts' | 'events'>('alerts')
  const [seekPreview, setSeekPreview] = useState('00:42')
  const [sampleIdx, setSampleIdx] = useState(0)
  const [showTools, setShowTools] = useState(true)

  const step = STEPS.find((s) => s.id === activeId) ?? STEPS[0]
  const sample = SAMPLE_QUESTIONS[sampleIdx]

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
              <li
                key={line}
                className="flex items-start gap-2.5 text-xs leading-relaxed text-foreground/85"
              >
                <CheckCircle2
                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500"
                  strokeWidth={1.75}
                />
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

        {/* Right: Focused Interactive Preview for the Active Step */}
        <div className="lg:col-span-6">
          <div className="flex min-h-[268px] flex-col justify-center rounded-xl border border-border bg-background p-6">
            {step.id === 'upload' && (
              <div className="flex flex-col gap-4">
                <div className="flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border py-7 text-center">
                  <UploadCloud className="h-6 w-6 text-muted-foreground" strokeWidth={1.5} />
                  <div className="text-sm font-medium text-foreground">Drop drone video here</div>
                  <div className="text-xs text-muted-foreground">
                    .mp4 · .mov · .mkv · .avi · .webm · .m4v
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => setWithTelemetry((v) => !v)}
                  className="flex items-center justify-between rounded-lg border border-border bg-card px-4 py-2.5 text-xs transition-colors hover:border-foreground/30 cursor-pointer"
                >
                  <span className="inline-flex items-center gap-2 text-foreground">
                    <FileJson className="h-4 w-4 text-muted-foreground" strokeWidth={1.5} />
                    {withTelemetry ? 'telemetry_north_gate.jsonl attached' : 'No telemetry attached (optional)'}
                  </span>
                  <span
                    className={cn(
                      'font-mono text-[11px]',
                      withTelemetry ? 'text-emerald-500' : 'text-muted-foreground',
                    )}
                  >
                    {withTelemetry ? '37.7749°N · 48m' : 'Click to preview'}
                  </span>
                </button>
              </div>
            )}

            {step.id === 'models' && (
              <div className="flex flex-col gap-3.5">
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg border border-border bg-card px-3 py-2.5">
                    <div className="text-[11px] text-muted-foreground">Caption</div>
                    <div className="mt-0.5 font-medium text-foreground">Florence-2 (default)</div>
                  </div>
                  <div className="rounded-lg border border-border bg-card px-3 py-2.5">
                    <div className="text-[11px] text-muted-foreground">VLM (on-demand)</div>
                    <div className="mt-0.5 font-medium text-foreground">Qwen2.5-VL / Gemini</div>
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
                <div className="rounded-lg border border-border bg-card px-4 py-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-2 text-muted-foreground">
                      <span className="h-2 w-2 rounded-full bg-emerald-500" />
                      Indexing 18 / 24 sampled frames
                    </span>
                    <span className="inline-flex items-center gap-1.5 rounded-md bg-primary px-2.5 py-1 text-[11px] font-medium text-primary-foreground">
                      <Play className="h-2.5 w-2.5" />
                      Run
                    </span>
                  </div>
                  <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                    <div className="h-full w-3/4 rounded-full bg-foreground/75" />
                  </div>
                </div>
              </div>
            )}

            {step.id === 'inspect' && (
              <div className="flex flex-col gap-3 text-xs">
                <div className="flex items-center justify-between border-b border-border pb-2.5">
                  <div className="flex items-center gap-3">
                    {(['stream', 'alerts', 'events'] as const).map((t) => (
                      <button
                        key={t}
                        type="button"
                        onClick={() => setInspectTab(t)}
                        className={cn(
                          'capitalize transition-colors cursor-pointer',
                          inspectTab === t
                            ? 'font-medium text-foreground'
                            : 'text-muted-foreground hover:text-foreground',
                        )}
                      >
                        {t}
                      </button>
                    ))}
                  </div>
                  <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
                    Player @ {seekPreview}
                  </span>
                </div>

                {inspectTab === 'alerts' && (
                  <>
                    <button
                      type="button"
                      onClick={() => setSeekPreview('00:42')}
                      className="flex items-center justify-between rounded-lg border border-border bg-card px-3.5 py-3 text-left transition-colors hover:border-foreground/30 cursor-pointer"
                    >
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
                    </button>
                    <button
                      type="button"
                      onClick={() => setSeekPreview('00:51')}
                      className="flex items-center justify-between rounded-lg border border-border bg-card px-3.5 py-3 text-left transition-colors hover:border-foreground/30 cursor-pointer"
                    >
                      <div>
                        <div className="font-medium text-foreground">restricted_zone</div>
                        <div className="text-[11px] text-muted-foreground">
                          Perimeter entry detected · 48m AGL
                        </div>
                      </div>
                      <span className="rounded bg-secondary px-2 py-1 font-mono text-[11px] tabular-nums text-foreground">
                        00:51
                      </span>
                    </button>
                  </>
                )}

                {inspectTab === 'stream' && (
                  <button
                    type="button"
                    onClick={() => setSeekPreview('00:18')}
                    className="flex items-center justify-between gap-3 rounded-lg border border-border bg-card px-3.5 py-3.5 text-left transition-colors hover:border-foreground/30 cursor-pointer"
                  >
                    <p className="leading-relaxed text-foreground">
                      “Aerial view of a silver sedan parked near the north chain-link gate.”
                    </p>
                    <span className="shrink-0 rounded bg-secondary px-2 py-1 font-mono text-[11px] tabular-nums text-foreground">
                      00:18
                    </span>
                  </button>
                )}

                {inspectTab === 'events' && (
                  <button
                    type="button"
                    onClick={() => setSeekPreview('00:24')}
                    className="flex items-center justify-between gap-3 rounded-lg border border-border bg-card px-3.5 py-3.5 text-left transition-colors hover:border-foreground/30 cursor-pointer"
                  >
                    <div className="flex items-center gap-2.5">
                      <Radar className="h-4 w-4 text-muted-foreground" strokeWidth={1.5} />
                      <div>
                        <div className="font-medium text-foreground">person ×1 · car ×1</div>
                        <div className="text-[11px] text-muted-foreground">
                          Motion score 0.74 · North Gate
                        </div>
                      </div>
                    </div>
                    <span className="shrink-0 rounded bg-secondary px-2 py-1 font-mono text-[11px] tabular-nums text-foreground">
                      00:24
                    </span>
                  </button>
                )}
              </div>
            )}

            {step.id === 'ask' && (
              <div className="flex flex-col gap-3 text-xs">
                <div className="flex flex-wrap gap-1.5">
                  {SAMPLE_QUESTIONS.map((item, idx) => (
                    <button
                      key={item.q}
                      type="button"
                      onClick={() => setSampleIdx(idx)}
                      className={cn(
                        'rounded-md border px-2.5 py-1 text-[11px] transition-colors cursor-pointer',
                        idx === sampleIdx
                          ? 'border-foreground bg-primary text-primary-foreground'
                          : 'border-border bg-card text-muted-foreground hover:text-foreground',
                      )}
                    >
                      Prompt {idx + 1}
                    </button>
                  ))}
                </div>

                <div className="rounded-lg border border-border bg-card px-3.5 py-2.5 font-medium text-foreground">
                  “{sample.q}”
                </div>

                <div className="rounded-lg border border-border bg-card px-3.5 py-3 leading-relaxed text-muted-foreground">
                  <span className="text-foreground">{sample.answer}</span>{' '}
                  <span className="ml-1 inline-block rounded bg-secondary px-1.5 py-0.5 font-mono text-[10px] tabular-nums text-foreground">
                    {sample.time}
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() => setShowTools((v) => !v)}
                  className="flex items-center justify-between px-1 text-[11px] text-muted-foreground hover:text-foreground cursor-pointer"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <MessageSquare className="h-3.5 w-3.5" strokeWidth={1.5} />
                    {showTools ? `Tools: ${sample.tools.join(' → ')}` : 'Show tool steps'}
                  </span>
                  <ChevronDown
                    className={cn('h-3.5 w-3.5 transition-transform', showTools && 'rotate-180')}
                  />
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
