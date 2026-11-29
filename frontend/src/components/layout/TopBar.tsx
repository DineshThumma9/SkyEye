import { Loader2, Moon, Play, Sun } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { MODEL_OPTIONS } from '@/data/mockPipeline'
import { useAppStore } from '@/store/useAppStore'
import type { ModelSlot } from '@/types/workspace'

const MODEL_SLOTS: ModelSlot[] = ['blip', 'vlm', 'embedder', 'llm']

export function TopBar() {
  const models = useAppStore((s) => s.models)
  const setModel = useAppStore((s) => s.setModel)
  const theme = useAppStore((s) => s.theme)
  const toggleTheme = useAppStore((s) => s.toggleTheme)
  const isRunning = useAppStore((s) => s.isRunning)
  const runMockStream = useAppStore((s) => s.runMockStream)
  const videoUrl = useAppStore((s) => s.videoUrl)

  return (
    <header className="flex min-h-12 flex-wrap items-center justify-between gap-3 border-b border-border bg-card px-4 py-2">
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <span className="font-medium text-foreground">SkyEye</span>
        <span>/</span>
        <span>Workspace</span>
      </div>

      {/* 4 model selectors grouped right next to Run, matching the Figma layout */}
      <div className="flex flex-wrap items-center gap-2">
        {MODEL_SLOTS.map((slot) => {
          const config = MODEL_OPTIONS[slot]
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
                {config.options.map((opt) => (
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
          onClick={runMockStream}
          disabled={isRunning || !videoUrl}
          title={videoUrl ? 'Run caption and embedding stream' : 'Load a video first'}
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
