import { ArrowLeft, ArrowRight, Home, LayoutDashboard, PlaySquare } from 'lucide-react'
import { useLocation } from 'react-router-dom'
import { Button } from '@/components/ui/button'
import { useSmoothNavigate } from '@/lib/navigation'
import { cn } from '@/lib/utils'
import { useAppStore } from '@/store/useAppStore'
import type { SidebarView } from '@/types/workspace'

const NAV_ITEMS: { id: SidebarView; path: string; label: string; icon: typeof PlaySquare }[] = [
  { id: 'workspace', path: '/workspace', label: 'Preview', icon: PlaySquare },
  { id: 'dashboard', path: '/dashboard', label: 'Dashboard', icon: LayoutDashboard },
]

export function Sidebar() {
  const { pathname } = useLocation()
  const smoothNavigate = useSmoothNavigate()
  const setActiveView = useAppStore((s) => s.setActiveView)
  const collapsed = useAppStore((s) => s.sidebarCollapsed)
  const toggleSidebar = useAppStore((s) => s.toggleSidebar)

  const handleNav = (id: SidebarView, path: string) => {
    setActiveView(id)
    smoothNavigate(path)
  }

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
          <button
            type="button"
            onClick={() => smoothNavigate('/')}
            title="Back to SkyEye Overview"
            className="px-2 text-sm font-semibold tracking-tight text-foreground transition-opacity hover:opacity-75 cursor-pointer"
          >
            SkyEye
          </button>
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

      <nav className="flex w-full flex-1 flex-col justify-between" aria-label="Primary">
        <div className="flex w-full flex-col gap-1">
          {NAV_ITEMS.map(({ id, path, label, icon: Icon }) => {
            const isActive = pathname === path
            return (
              <button
                key={id}
                type="button"
                onClick={() => handleNav(id, path)}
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
        </div>

        <button
          type="button"
          onClick={() => smoothNavigate('/')}
          title="Overview"
          className={cn(
            'flex h-8 items-center gap-2.5 rounded-lg px-2.5 text-xs font-normal text-muted-foreground transition-colors duration-150 hover:bg-accent/60 hover:text-foreground cursor-pointer',
            collapsed && 'justify-center px-0',
          )}
        >
          <Home className="h-4 w-4 shrink-0" strokeWidth={1.5} />
          {!collapsed && <span className="truncate">Overview</span>}
        </button>
      </nav>
    </aside>
  )
}
