import { Loader2, Moon, Play, Sun } from 'lucide-react'
import { useLocation } from 'react-router-dom'
import { Button } from '@/components/ui/button'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { MODEL_OPTIONS } from '@/data/mockPipeline'
import { useSmoothNavigate } from '@/lib/navigation'
import { cn } from '@/lib/utils'
import type { ModelOptions } from '@/lib/api'
import { useAppStore } from '@/store/useAppStore'
import type { ModelSlot } from '@/types/workspace'

const MODEL_SLOTS: ModelSlot[] = ['blip', 'vlm', 'embedder', 'llm']

export function TopBar() {
  const { pathname } = useLocation()
  const smoothNavigate = useSmoothNavigate()
  const models = useAppStore((s) => s.models)
  const setModel = useAppStore((s) => s.setModel)
  const theme = useAppStore((s) => s.theme)
  const toggleTheme = useAppStore((s) => s.toggleTheme)
  const isRunning = useAppStore((s) => s.isRunning)
  const startPipeline = useAppStore((s) => s.startPipeline)
  const serverVideo = useAppStore((s) => s.serverVideo)
  const isUploading = useAppStore((s) => s.isUploading)
  const isUploadingTelemetry = useAppStore((s) => s.isUploadingTelemetry)
  const backendStatus = useAppStore((s) => s.backendStatus)
  const modelOptions = useAppStore((s) => s.modelOptions)
  const viewLabel = pathname === '/dashboard' ? 'Dashboard' : 'Workspace'

  return (
    <header className="flex min-h-12 flex-wrap items-center justify-between gap-3 border-b border-border bg-card px-4 py-2">
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <button
          type="button"
          onClick={() => smoothNavigate('/')}
          title="Back to SkyEye Overview"
          className="font-medium text-foreground transition-opacity hover:opacity-75 cursor-pointer"
        >
          SkyEye
        </button>
        <span>/</span>
        <span>{viewLabel}</span>
      </div>

      {/* 4 model selectors grouped right next to Run, matching the Figma layout */}
      <div className="flex flex-wrap items-center gap-2">
        <span
          role="status"
          aria-label={`Backend ${backendStatus}`}
          title={
            backendStatus === 'online'
              ? 'Backend connected'
              : backendStatus === 'offline'
                ? 'Backend offline — showing fallback models'
                : 'Connecting to backend'
          }
          className={cn(
            'h-1.5 w-1.5 shrink-0 rounded-full',
            backendStatus === 'online'
              ? 'bg-emerald-500'
              : backendStatus === 'offline'
                ? 'bg-amber-500'
                : 'bg-muted-foreground',
          )}
        />
        {MODEL_SLOTS.map((slot) => {
          const config = MODEL_OPTIONS[slot]
          const options =
            (modelOptions as ModelOptions | null)?.[slot] ?? config.options
          return (
            <Select
              key={slot}
              value={models[slot]}
              onValueChange={(val) => setModel(slot, val)}
            >
              <SelectTrigger aria-label={config.label} className="h-8">
                <span className="text-muted-foreground">{config.label}</span>
                <span className="text-border">·</span>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {options.map((opt) => (
                  <SelectItem key={opt} value={opt}>
                    {opt}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )
        })}

        <Button
          size="sm"
          onClick={() => void startPipeline()}
          disabled={isRunning || isUploading || isUploadingTelemetry || !serverVideo}
          title={
            serverVideo
              ? 'Run caption and embedding stream on the backend'
              : isUploading
                ? 'Uploading video…'
                : isUploadingTelemetry
                  ? 'Uploading telemetry…'
                  : 'Load a video first'
          }
          className="h-8 px-4"
        >
          {isRunning ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
              Running
            </>
          ) : (
            <>
              <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
              Run
            </>
          )}
        </Button>

        <Button
          variant="ghost"
          size="icon"
          onClick={toggleTheme}
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
        >
          {theme === 'dark' ? (
            <Sun className="h-4 w-4" strokeWidth={1.5} />
          ) : (
            <Moon className="h-4 w-4" strokeWidth={1.5} />
          )}
        </Button>
      </div>
    </header>
  )
}
