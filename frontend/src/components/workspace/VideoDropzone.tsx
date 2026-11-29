import { useRef, useState } from 'react'
import { Upload } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/store/useAppStore'

export function VideoDropzone() {
  const loadVideoFile = useAppStore((s) => s.loadVideoFile)
  const inputRef = useRef<HTMLInputElement>(null)
  const [isDragging, setIsDragging] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleFile = (file: File | undefined) => {
    if (!file) return
    const isVideoMime = file.type.startsWith('video/')
    const isVideoExt = /\.(mp4|webm|mov|m4v|mkv|avi|mpg|mpeg)$/i.test(file.name)
    if (!isVideoMime && !isVideoExt) {
      setError('Unsupported file type. Choose an MP4, WebM, or MOV video.')
      return
    }
    setError(null)
    loadVideoFile(file)
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        setIsDragging(true)
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault()
        setIsDragging(false)
        handleFile(e.dataTransfer.files?.[0])
      }}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault()
          inputRef.current?.click()
        }
      }}
      aria-label="Upload or drop a video file"
      className={cn(
        'flex min-h-[320px] w-full flex-1 flex-col items-center justify-center rounded-xl border bg-card p-6 text-center transition-colors duration-150 cursor-pointer',
        isDragging ? 'border-foreground bg-accent/60' : 'border-border hover:bg-accent/30',
      )}
    >
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />

      <div className="flex flex-col items-center gap-3">
        <div className="flex h-11 w-11 items-center justify-center rounded-lg border border-border bg-background text-muted-foreground">
          <Upload className="h-5 w-5" strokeWidth={1.5} />
        </div>

        <div>
          <p className="text-sm font-medium text-foreground">Drop video file</p>
          <p className="mt-1 text-xs text-muted-foreground">MP4, WebM, or MOV</p>
        </div>

        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={(e) => {
            e.stopPropagation()
            inputRef.current?.click()
          }}
        >
          Select file
        </Button>

        {error && <p className="text-xs text-destructive">{error}</p>}
      </div>
    </div>
  )
}
