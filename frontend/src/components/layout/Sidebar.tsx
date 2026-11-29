import { ArrowLeft, ArrowRight, LayoutDashboard, PlaySquare } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/store/useAppStore'
import type { SidebarView } from '@/types/workspace'

const NAV_ITEMS: { id: SidebarView; label: string; icon: typeof PlaySquare }[] = [
  { id: 'workspace', label: 'Preview', icon: PlaySquare },
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
]

export function Sidebar() {
  const activeView = useAppStore((s) => s.activeView)
  const setActiveView = useAppStore((s) => s.setActiveView)
  const collapsed = useAppStore((s) => s.sidebarCollapsed)
  const toggleSidebar = useAppStore((s) => s.toggleSidebar)

  return (
    <aside
      className={cn(
        'flex shrink-0 flex-col border-r border-border bg-card transition-[width] duration-150',
        collapsed ? 'w-14 items-center px-2 py-2.5' : 'w-48 px-3 py-2.5',
      )}
    >
      <div
        className={cn(
          'flex h-8 w-full items-center mb-3',
          collapsed ? 'justify-center' : 'justify-between',
        )}
      >
        {!collapsed && (
          <span className="px-2 text-sm font-semibold tracking-tight text-foreground">
            SkyEye
          </span>
        )}
        <Button
          variant="ghost"
          size="icon"
          onClick={toggleSidebar}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? (
            <ArrowRight className="h-4 w-4" strokeWidth={1.5} />
          ) : (
            <ArrowLeft className="h-4 w-4" strokeWidth={1.5} />
          )}
        </Button>
      </div>

      <nav className="flex w-full flex-col gap-1" aria-label="Primary">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const isActive = activeView === id
          return (
            <button
              key={id}
              type="button"
              onClick={() => setActiveView(id)}
              title={label}
              className={cn(
                'flex h-8 items-center gap-2.5 rounded-lg px-2.5 text-sm transition-colors duration-150 cursor-pointer',
                collapsed && 'justify-center px-0',
                isActive
                  ? 'bg-accent font-medium text-foreground'
                  : 'font-normal text-muted-foreground hover:bg-accent/60 hover:text-foreground',
              )}
            >
              <Icon className="h-4 w-4 shrink-0" strokeWidth={1.5} />
              {!collapsed && <span className="truncate">{label}</span>}
            </button>
          )
        })}
      </nav>
    </aside>
  )
}
