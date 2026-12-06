import { useCallback } from 'react'
import { flushSync } from 'react-dom'
import { useLocation, useNavigate } from 'react-router-dom'

type ViewTransitionDocument = Document & {
  startViewTransition?: (updateCallback: () => void) => {
    finished: Promise<void>
  }
}

/**
 * Navigates between routes using the View Transitions API when available,
 * falling back cleanly to standard React Router navigation.
 */
export function useSmoothNavigate() {
  const navigate = useNavigate()
  const { pathname } = useLocation()

  return useCallback(
    (to: string) => {
      if (pathname === to) return

      const prefersReducedMotion =
        typeof window !== 'undefined' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches

      const doc = document as ViewTransitionDocument
      if (!prefersReducedMotion && typeof doc.startViewTransition === 'function') {
        try {
          doc.startViewTransition(() => {
            flushSync(() => {
              navigate(to)
            })
          })
          return
        } catch {
          // Fall through to standard navigation if view transition fails.
        }
      }

      navigate(to)
    },
    [navigate, pathname],
  )
}
