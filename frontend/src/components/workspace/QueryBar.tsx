import { useState } from 'react'
import { ArrowUp, Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { formatTimestamp } from '@/lib/format'
import { useAppStore } from '@/store/useAppStore'

export function QueryBar() {
  const [input, setInput] = useState('')
  const currentTime = useAppStore((s) => s.currentTime)
  const submitQuery = useAppStore((s) => s.submitQuery)
  const isQuerying = useAppStore((s) => s.isQuerying)

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault()
    if (!input.trim() || isQuerying) return
    void submitQuery(input)
    setInput('')
  }

  return (
    <form
      onSubmit={handleSubmit}
      className="flex h-12 items-center gap-2.5 rounded-xl border border-border bg-card px-3 focus-within:ring-2 focus-within:ring-ring"
    >
      <span className="shrink-0 rounded-md border border-border bg-muted px-2 py-0.5 font-mono text-xs tabular-nums text-muted-foreground">
        {formatTimestamp(currentTime)}
      </span>

      <input
        type="text"
        value={input}
        onChange={(e) => setInput(e.target.value)}
        placeholder={isQuerying ? 'Analyst is thinking…' : 'Enter your query? What is this frame about?'}
        disabled={isQuerying}
        className="flex-1 bg-transparent text-sm text-foreground placeholder:text-muted-foreground focus:outline-none disabled:opacity-60"
      />

      <Button type="submit" size="sm" disabled={!input.trim() || isQuerying}>
        {isQuerying ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" strokeWidth={1.5} />
        ) : (
          <ArrowUp className="h-3.5 w-3.5" strokeWidth={1.5} />
        )}
        Ask
      </Button>
    </form>
  )
}
