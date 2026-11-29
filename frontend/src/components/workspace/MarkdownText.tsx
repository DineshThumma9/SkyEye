import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { cn } from '@/lib/utils'

/** Render the analyst's markdown with the standard remark/rehype plugin stack. */
export function MarkdownText({
  text,
  className,
}: {
  text: string
  className?: string
}) {
  return (
    <div
      className={cn(
        'space-y-2 text-sm leading-relaxed text-muted-foreground',
        '[&>p+p]:mt-2 [&_ul]:ml-4 [&_ul]:list-disc [&_ul]:space-y-1 [&_li]:pl-0.5',
        '[&_strong]:font-medium [&_strong]:text-foreground',
        '[&_code]:rounded [&_code]:bg-muted [&_code]:px-1 [&_code]:py-0.5 [&_code]:font-mono [&_code]:text-[0.9em] [&_code]:text-foreground',
        '[&_a]:text-foreground [&_a]:underline [&_a]:underline-offset-2',
        className,
      )}
    >
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{text}</ReactMarkdown>
    </div>
  )
}
