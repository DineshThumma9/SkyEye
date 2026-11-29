import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { buildMockAnswer, MOCK_STREAM_FRAMES } from '@/data/mockPipeline'
import type {
  CaptionEvent,
  ModelConfig,
  ModelSlot,
  QueryItem,
  ResponseTab,
  SidebarView,
  ThemeMode,
  VideoMeta,
} from '@/types/workspace'

interface AppState {
  // Persisted UI & pipeline preferences
  theme: ThemeMode
  sidebarCollapsed: boolean
  activeView: SidebarView
  models: ModelConfig
  activeTab: ResponseTab
  videoCollapsed: boolean
  responseCollapsed: boolean
  captions: CaptionEvent[]
  queries: QueryItem[]

  // Ephemeral video/session state (not persisted across reload)
  videoUrl: string | null
  videoMeta: VideoMeta | null
  currentTime: number
  duration: number
  isRunning: boolean
  streamProgress: number

  // Actions
  toggleTheme: () => void
  setSidebarCollapsed: (collapsed: boolean) => void
  toggleSidebar: () => void
  setActiveView: (view: SidebarView) => void
  setModel: (slot: ModelSlot, value: string) => void
  setActiveTab: (tab: ResponseTab) => void
  setVideoCollapsed: (collapsed: boolean) => void
  toggleVideoCollapsed: () => void
  setResponseCollapsed: (collapsed: boolean) => void
  toggleResponseCollapsed: () => void
  loadVideoFile: (file: File) => void
  clearVideo: () => void
  setPlaybackTime: (time: number) => void
  setVideoDuration: (duration: number) => void
  submitQuery: (question: string) => void
  runMockStream: () => void
  clearHistory: () => void
}

let streamTimerId: number | null = null

export const useAppStore = create<AppState>()(
  persist(
    (set, get) => ({
      theme: 'dark',
      sidebarCollapsed: false,
      activeView: 'workspace',
      models: {
        blip: 'BLIP-2',
        vlm: 'Qwen2.5-VL-7B',
        embedder: 'nomic-embed-text',
        llm: 'Qwen2.5-7B',
      },
      activeTab: 'response',
      videoCollapsed: false,
      responseCollapsed: false,
      captions: [],
      queries: [],

      videoUrl: null,
      videoMeta: null,
      currentTime: 0,
      duration: 0,
      isRunning: false,
      streamProgress: 0,

      toggleTheme: () =>
        set((state) => ({ theme: state.theme === 'dark' ? 'light' : 'dark' })),

      setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),

      toggleSidebar: () =>
        set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),

      setActiveView: (view) => set({ activeView: view }),

      setModel: (slot, value) =>
        set((state) => ({
          models: { ...state.models, [slot]: value },
        })),

      setActiveTab: (tab) => set({ activeTab: tab }),

      setVideoCollapsed: (collapsed) => set({ videoCollapsed: collapsed }),

      toggleVideoCollapsed: () =>
        set((state) => ({ videoCollapsed: !state.videoCollapsed })),

      setResponseCollapsed: (collapsed) => set({ responseCollapsed: collapsed }),

      toggleResponseCollapsed: () =>
        set((state) => ({ responseCollapsed: !state.responseCollapsed })),

      loadVideoFile: (file) => {
        const prevUrl = get().videoUrl
        if (prevUrl) {
          URL.revokeObjectURL(prevUrl)
        }
        const url = URL.createObjectURL(file)
        set({
          videoUrl: url,
          videoMeta: {
            name: file.name,
            size: file.size,
            type: file.type || 'video/mp4',
            duration: 0,
          },
          currentTime: 0,
          duration: 0,
          videoCollapsed: false,
        })
      },

      clearVideo: () => {
        const prevUrl = get().videoUrl
        if (prevUrl) {
          URL.revokeObjectURL(prevUrl)
        }
        if (streamTimerId !== null) {
          window.clearInterval(streamTimerId)
          streamTimerId = null
        }
        set({
          videoUrl: null,
          videoMeta: null,
          currentTime: 0,
          duration: 0,
          isRunning: false,
          streamProgress: 0,
        })
      },

      setPlaybackTime: (time) => set({ currentTime: time }),

      setVideoDuration: (duration) =>
        set((state) => ({
          duration,
          videoMeta: state.videoMeta ? { ...state.videoMeta, duration } : null,
        })),

      submitQuery: (question) => {
        const trimmed = question.trim()
        if (!trimmed) return
        const { currentTime, models } = get()
        const newQuery: QueryItem = {
          id: crypto.randomUUID(),
          timestamp: currentTime,
          question: trimmed,
          answer: buildMockAnswer(trimmed, currentTime, models.vlm),
          vlmModel: models.vlm,
          llmModel: models.llm,
          createdAt: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
          }),
        }
        set((state) => ({
          queries: [newQuery, ...state.queries],
          activeTab: 'response',
        }))
      },

      runMockStream: () => {
        if (get().isRunning) return
        if (streamTimerId !== null) {
          window.clearInterval(streamTimerId)
        }
        const { models } = get()
        set({
          isRunning: true,
          streamProgress: 0,
          activeTab: 'stream',
          captions: [],
        })

        let step = 0
        streamTimerId = window.setInterval(() => {
          if (step >= MOCK_STREAM_FRAMES.length) {
            if (streamTimerId !== null) {
              window.clearInterval(streamTimerId)
              streamTimerId = null
            }
            set({ isRunning: false, streamProgress: 100 })
            return
          }
          const frame = MOCK_STREAM_FRAMES[step]
          const nextEvent: CaptionEvent = {
            ...frame,
            id: crypto.randomUUID(),
            model: models.blip,
          }
          step += 1
          set((state) => ({
            captions: [...state.captions, nextEvent],
            streamProgress: Math.round((step / MOCK_STREAM_FRAMES.length) * 100),
          }))
        }, 650)
      },

      clearHistory: () => set({ captions: [], queries: [], streamProgress: 0 }),
    }),
    {
      name: 'skyeye-ui-state',
      partialize: (state) => ({
        theme: state.theme,
        sidebarCollapsed: state.sidebarCollapsed,
        activeView: state.activeView,
        models: state.models,
        activeTab: state.activeTab,
        videoCollapsed: state.videoCollapsed,
        responseCollapsed: state.responseCollapsed,
        captions: state.captions,
        queries: state.queries,
      }),
    },
  ),
)
