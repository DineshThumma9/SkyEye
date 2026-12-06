import { useEffect } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { Toast } from '@/components/ui/Toast'
import { DashboardView } from '@/components/dashboard/DashboardView'
import { LandingPage } from '@/components/landing/LandingPage'
import { Sidebar } from '@/components/layout/Sidebar'
import { TopBar } from '@/components/layout/TopBar'
import { WorkspaceView } from '@/components/workspace/WorkspaceView'
import { useAppStore } from '@/store/useAppStore'

function AppShell({ view }: { view: 'workspace' | 'dashboard' }) {
  return (
    <div className="skyeye-route-enter flex h-screen overflow-hidden bg-background text-foreground">
      <Sidebar />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar />
        <main key={view} className="skyeye-route-enter flex min-h-0 flex-1 flex-col">
          {view === 'workspace' ? <WorkspaceView /> : <DashboardView />}
        </main>
      </div>
    </div>
  )
}

export function App() {
  const { pathname } = useLocation()
  const theme = useAppStore((s) => s.theme)
  const setActiveView = useAppStore((s) => s.setActiveView)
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

  useEffect(() => {
    if (pathname === '/workspace') setActiveView('workspace')
    else if (pathname === '/dashboard') setActiveView('dashboard')
  }, [pathname, setActiveView])

  return (
    <>
      <Routes>
        <Route
          path="/"
          element={
            <div className="skyeye-route-enter">
              <LandingPage />
            </div>
          }
        />
        <Route path="/workspace" element={<AppShell view="workspace" />} />
        <Route path="/dashboard" element={<AppShell view="dashboard" />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      <Toast />
    </>
  )
}

export default App
