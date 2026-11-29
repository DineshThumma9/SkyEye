import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { MODEL_OPTIONS } from '@/data/mockPipeline'
import {
  askAgent,
  cancelCaptionJob,
  fetchBackendModels,
  startCaptionJob,
  subscribeToJob,
  uploadVideo,
  type FrameEvent,
  type ModelOptions,
  type ProgressEvent,
  type StatusEvent,
} from '@/lib/api'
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

export interface ServerVideo {
  videoId: string
  videoPath: string
  filename: string | null
  size: number
}

export interface PipelineStatus {
  stage: string
  message: string
  detail: Record<string, unknown>
  percent: number
  sampled: number
  estimatedTotal: number
  elapsedSec: number
  etaSec: number | null
  lastLatencyMs: number | null
}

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

  // Ephemeral backend capability state (not persisted across reload)
  backendStatus: 'connecting' | 'online' | 'offline'
  modelOptions: ModelOptions | null
  backendDefaults: Record<string, unknown> | null

  // Ephemeral video/session state (not persisted across reload)
  videoUrl: string | null
  videoMeta: VideoMeta | null
  serverVideo: ServerVideo | null
  isUploading: boolean
  uploadProgress: number
  currentTime: number
  duration: number
  isRunning: boolean
  activeJobId: string | null
  processingStatus: PipelineStatus | null
  streamProgress: number
  pipelineError: string | null
  isQuerying: boolean
  pendingQueryId: string | null
  querySteps: string[]

  // Actions
  loadBackendModels: () => Promise<void>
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
  loadVideoFile: (file: File) => Promise<void>
  clearVideo: () => void
  setPlaybackTime: (time: number) => void
  setVideoDuration: (duration: number) => void
  submitQuery: (question: string) => Promise<void>
  startPipeline: () => Promise<void>
  cancelPipeline: () => Promise<void>
  clearHistory: () => void
}

type PersistedState = Pick<
  AppState,
  | 'theme'
  | 'sidebarCollapsed'
  | 'activeView'
  | 'models'
  | 'activeTab'
  | 'videoCollapsed'
  | 'responseCollapsed'
  | 'captions'
  | 'queries'
>

let unsubscribeJob: (() => void) | null = null

function closeJobStream() {
  unsubscribeJob?.()
  unsubscribeJob = null
}

function objectsFrom(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => {
      if (typeof item === 'string') return item
      if (item && typeof item === 'object' && 'label' in item) {
        const label = (item as { label?: unknown }).label
        return typeof label === 'string' ? label : ''
      }
      return ''
    })
    .filter(Boolean)
}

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
        llm: 'Groq · gpt-oss-120b',
      },
      activeTab: 'response',
      videoCollapsed: false,
      responseCollapsed: true,
      captions: [],
      queries: [],

      backendStatus: 'connecting',
      modelOptions: null,
      backendDefaults: null,

      videoUrl: null,
      videoMeta: null,
      serverVideo: null,
      isUploading: false,
      uploadProgress: 0,
      currentTime: 0,
      duration: 0,
      isRunning: false,
      activeJobId: null,
      processingStatus: null,
      streamProgress: 0,
      pipelineError: null,
      isQuerying: false,
      pendingQueryId: null,
      querySteps: [],

      loadBackendModels: async () => {
        set({ backendStatus: 'connecting' })
        try {
          const models = await fetchBackendModels()
          const options: ModelOptions = {
            blip: models.caption_backends,
            vlm: models.ask_backends,
            embedder: models.embedder_backends,
          }
          set((state) => {
            const pick = (value: string, list: string[], fallback: string) =>
              list.includes(value) ? value : fallback
            return {
              backendStatus: 'online',
              modelOptions: options,
              backendDefaults: models.defaults,
              models: {
                ...state.models,
                blip: pick(state.models.blip, options.blip, models.defaults.caption),
                vlm: pick(state.models.vlm, options.vlm, models.defaults.ask),
                embedder: pick(
                  state.models.embedder,
                  options.embedder,
                  models.defaults.embedder,
                ),
                llm: pick(
                  state.models.llm,
                  MODEL_OPTIONS.llm.options,
                  MODEL_OPTIONS.llm.options[0],
                ),
              },
            }
          })
        } catch {
          set({ backendStatus: 'offline' })
        }
      },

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

      loadVideoFile: async (file) => {
        const prevUrl = get().videoUrl
        if (prevUrl) URL.revokeObjectURL(prevUrl)
        closeJobStream()
        const url = URL.createObjectURL(file)
        set({
          videoUrl: url,
          videoMeta: {
            name: file.name,
            size: file.size,
            type: file.type || 'video/mp4',
            duration: 0,
          },
          serverVideo: null,
          currentTime: 0,
          duration: 0,
          videoCollapsed: false,
          isUploading: true,
          uploadProgress: 0,
          isRunning: false,
          activeJobId: null,
          processingStatus: null,
          streamProgress: 0,
          pipelineError: null,
        })
        try {
          const uploaded = await uploadVideo(file, (percent) =>
            set({ uploadProgress: percent }),
          )
          set({
            serverVideo: {
              videoId: uploaded.video_id,
              videoPath: uploaded.video_path,
              filename: uploaded.filename,
              size: uploaded.size,
            },
            isUploading: false,
            uploadProgress: 100,
          })
        } catch (error) {
          set({
            isUploading: false,
            pipelineError:
              error instanceof Error ? error.message : 'Video upload failed',
          })
        }
      },

      clearVideo: () => {
        const prevUrl = get().videoUrl
        if (prevUrl) URL.revokeObjectURL(prevUrl)
        closeJobStream()
        set({
          videoUrl: null,
          videoMeta: null,
          serverVideo: null,
          isUploading: false,
          uploadProgress: 0,
          currentTime: 0,
          duration: 0,
          isRunning: false,
          activeJobId: null,
          processingStatus: null,
          streamProgress: 0,
          pipelineError: null,
        })
      },

      setPlaybackTime: (time) => set({ currentTime: time }),

      setVideoDuration: (duration) =>
        set((state) => ({
          duration,
          videoMeta: state.videoMeta ? { ...state.videoMeta, duration } : null,
        })),

      submitQuery: async (question) => {
        const trimmed = question.trim()
        if (!trimmed || get().isQuerying) return
        const { currentTime, models, serverVideo } = get()
        const id = crypto.randomUUID()
        const query: QueryItem = {
          id,
          timestamp: currentTime,
          question: trimmed,
          answer: '',
          vlmModel: models.vlm,
          llmModel: models.llm,
          createdAt: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
          }),
        }
        set((state) => ({
          queries: [...state.queries, query],
          activeTab: 'response',
          responseCollapsed: false,
          isQuerying: true,
          pendingQueryId: id,
          querySteps: ['Preparing analyst context…'],
        }))

        const isOllama = models.llm.startsWith('Ollama')
        try {
          const result = await askAgent(
            trimmed,
            serverVideo?.videoId ?? 'default',
            isOllama ? 'ollama' : 'groq',
            isOllama ? 'gemma4:e4b' : 'openai/gpt-oss-120b',
          )
          const steps = result.tool_calls
            .map((call) => call.name)
            .filter((name): name is string => Boolean(name))
          set((state) => ({
            queries: state.queries.map((item) =>
              item.id === id
                ? {
                    ...item,
                    answer: result.answer,
                    steps,
                    llmModel: `${result.provider}:${result.model}`,
                  }
                : item,
            ),
            isQuerying: false,
            pendingQueryId: null,
            querySteps: steps,
          }))
        } catch (error) {
          const message = error instanceof Error ? error.message : 'Unknown error'
          set((state) => ({
            queries: state.queries.map((item) =>
              item.id === id
                ? { ...item, answer: `Analyst unavailable: ${message}` }
                : item,
            ),
            isQuerying: false,
            pendingQueryId: null,
            querySteps: [],
            pipelineError: `Analyst request failed: ${message}`,
          }))
        }
      },

      startPipeline: async () => {
        const { serverVideo, models, isRunning, isUploading, backendDefaults } = get()
        if (isRunning || isUploading || !serverVideo) return
        closeJobStream()
        set({
          isRunning: true,
          activeJobId: null,
          captions: [],
          streamProgress: 0,
          pipelineError: null,
          activeTab: 'stream',
          processingStatus: {
            stage: 'queued',
            message: 'Starting caption job…',
            detail: {},
            percent: 0,
            sampled: 0,
            estimatedTotal: 0,
            elapsedSec: 0,
            etaSec: null,
            lastLatencyMs: null,
          },
        })
        try {
          const job = await startCaptionJob({
            video_path: serverVideo.videoPath,
            backend: models.blip,
            interval: 1,
            max_frames: null,
            max_side: 640,
            motion_threshold: null,
            min_gap_sec: 0.5,
            motion_check_every: 2,
            index: true,
            embed: true,
            embed_image: true,
            index_backend:
              typeof backendDefaults?.index === 'string' ? backendDefaults.index : 'sqlite',
            embedder_backend: models.embedder,
            embed_model: null,
          })
          set({ activeJobId: job.job_id })

          const onStatus = (event: StatusEvent) => {
            const terminal = ['done', 'error', 'cancelled'].includes(event.stage)
            set((state) => ({
              isRunning: !terminal,
              pipelineError: event.stage === 'error' ? event.message : state.pipelineError,
              processingStatus: {
                stage: event.stage,
                message: event.message,
                detail: event.detail,
                percent: state.processingStatus?.percent ?? 0,
                sampled: state.processingStatus?.sampled ?? 0,
                estimatedTotal: state.processingStatus?.estimatedTotal ?? 0,
                elapsedSec: state.processingStatus?.elapsedSec ?? 0,
                etaSec: state.processingStatus?.etaSec ?? null,
                lastLatencyMs: state.processingStatus?.lastLatencyMs ?? null,
              },
            }))
            if (terminal) closeJobStream()
          }
          const onProgress = (event: ProgressEvent) => {
            set((state) => ({
              streamProgress: event.percent,
              processingStatus: {
                stage: state.processingStatus?.stage ?? 'captioning',
                message: state.processingStatus?.message ?? 'Captioning frames…',
                detail: state.processingStatus?.detail ?? {},
                percent: event.percent,
                sampled: event.sampled,
                estimatedTotal: event.estimated_total,
                elapsedSec: event.elapsed_sec,
                etaSec: event.eta_sec,
                lastLatencyMs: event.last_latency_ms,
              },
            }))
          }
          const onFrame = (event: FrameEvent) => {
            const caption: CaptionEvent = {
              id: crypto.randomUUID(),
              timestamp: event.timestamp_sec,
              model: event.model || event.backend,
              caption: event.caption,
              objects: objectsFrom(event.objects),
              confidence: null,
            }
            set((state) => ({
              captions: [...state.captions, caption],
              activeTab: 'stream',
            }))
          }
          unsubscribeJob = subscribeToJob(job.job_id, {
            onStatus,
            onProgress,
            onFrame,
            onError: (message) => set({ pipelineError: message }),
          })
        } catch (error) {
          set({
            isRunning: false,
            pipelineError: error instanceof Error ? error.message : 'Failed to start job',
          })
        }
      },

      cancelPipeline: async () => {
        const { activeJobId } = get()
        closeJobStream()
        if (activeJobId) {
          try {
            await cancelCaptionJob(activeJobId)
          } catch (error) {
            set({
              pipelineError:
                error instanceof Error ? error.message : 'Failed to cancel job',
            })
          }
        }
        set({
          isRunning: false,
          processingStatus: {
            stage: 'cancelled',
            message: 'Cancelled by user',
            detail: {},
            percent: 0,
            sampled: 0,
            estimatedTotal: 0,
            elapsedSec: 0,
            etaSec: null,
            lastLatencyMs: null,
          },
        })
      },

      clearHistory: () =>
        set({ captions: [], queries: [], streamProgress: 0, pipelineError: null }),
    }),
    {
      name: 'skyeye-ui-state',
      version: 4,
      migrate: (persistedState) => {
        const previous = persistedState as PersistedState
        return {
          ...previous,
          videoCollapsed: false,
          responseCollapsed: true,
          models: {
            ...previous.models,
            llm: 'Groq · gpt-oss-120b',
          },
          // Older sessions were stored newest-first; restore chronological order.
          queries: [...(previous.queries ?? [])].reverse(),
        }
      },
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
