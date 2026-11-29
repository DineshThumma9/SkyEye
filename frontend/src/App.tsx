import { useEffect } from 'react'
import { DashboardView } from '@/components/dashboard/DashboardView'
import { Sidebar } from '@/components/layout/Sidebar'
import { TopBar } from '@/components/layout/TopBar'
import { WorkspaceView } from '@/components/workspace/WorkspaceView'
import { useAppStore } from '@/store/useAppStore'

export function App() {
  const theme = useAppStore((s) => s.theme)
  const activeView = useAppStore((s) => s.activeView)

  useEffect(() => {
    const root = document.documentElement
    root.classList.toggle('dark', theme === 'dark')
    root.style.colorScheme = theme
  }, [theme])

  return (
    <div className="flex h-screen overflow-hidden bg-background text-foreground">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="flex min-h-0 flex-1 flex-col">
          {activeView === 'workspace' ? <WorkspaceView /> : <DashboardView />}
        </main>
      </div>
    </div>
  )
}

export default App
