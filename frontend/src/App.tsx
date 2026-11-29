import { useEffect } from 'react'
import { Toast } from '@/components/ui/Toast'
import { DashboardView } from '@/components/dashboard/DashboardView'
import { Sidebar } from '@/components/layout/Sidebar'
import { TopBar } from '@/components/layout/TopBar'
import { WorkspaceView } from '@/components/workspace/WorkspaceView'
import { useAppStore } from '@/store/useAppStore'

export function App() {
  const theme = useAppStore((s) => s.theme)
  const activeView = useAppStore((s) => s.activeView)
  const loadBackendModels = useAppStore((s) => s.loadBackendModels)
  const loadSecurityData = useAppStore((s) => s.loadSecurityData)

  useEffect(() => {
    const root = document.documentElement
    root.classList.toggle('dark', theme === 'dark')
    root.style.colorScheme = theme
  }, [theme])

  useEffect(() => {
    void loadBackendModels()
    void loadSecurityData()
  }, [loadBackendModels, loadSecurityData])

  return (
    <div className="flex h-screen overflow-hidden bg-background text-foreground">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main className="flex min-h-0 flex-1 flex-col">
          {activeView === 'workspace' ? <WorkspaceView /> : <DashboardView />}
        </main>
      </div>
      <Toast />
    </div>
  )
}

export default App
