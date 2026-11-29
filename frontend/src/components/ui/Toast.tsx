import { Info, X } from 'lucide-react'
import { useAppStore } from '@/store/useAppStore'

export function Toast() {
  const toast = useAppStore((s) => s.toast)
  const dismissToast = useAppStore((s) => s.dismissToast)

  if (!toast) return null

  return (
    <div
      role="status"
      className="fixed bottom-5 left-1/2 z-50 flex -translate-x-1/2 items-center gap-3 rounded-lg border border-border bg-card px-3.5 py-2.5 shadow-lg"
    >
      <Info className="h-4 w-4 shrink-0 text-muted-foreground" strokeWidth={1.5} />
      <p className="text-xs text-foreground">{toast.message}</p>
      <button
        type="button"
        aria-label="Dismiss notification"
        className="ml-2 rounded text-muted-foreground hover:text-foreground"
        onClick={dismissToast}
      >
        <X className="h-3.5 w-3.5" strokeWidth={1.5} />
      </button>
    </div>
  )
}
