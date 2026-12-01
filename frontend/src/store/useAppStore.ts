import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import {
  askAgent,
  cancelCaptionJob,
  fetchAlerts,
  fetchBackendModels,
  fetchEvents,
  fetchIndexedFrames,
  fetchVideoBlob,
  startCaptionJob,
  subscribeToJob,
  uploadTelemetry,
  uploadVideo,
  type FrameEvent,
  type ModelOptions,
  type ProgressEvent,
  type StatusEvent,
} from '@/lib/api'
import { matchesVideoName } from '@/lib/format'
import type {
  CaptionEvent,
  IndexedFrame,
  ModelConfig,
  ModelSlot,
  QueryItem,
  ResponseTab,
  SecurityAlert,
  SecurityEvent,
  ServerTelemetry,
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
  serverTelemetry: ServerTelemetry | null
  isUploadingTelemetry: boolean
  currentTime: number
  duration: number
  seekRequest: { time: number; seq: number } | null
  isRunning: boolean
  activeJobId: string | null
  processingStatus: PipelineStatus | null
  streamProgress: number
  pipelineError: string | null
  isQuerying: boolean
  pendingQueryId: string | null
  querySteps: string[]
  events: SecurityEvent[]
  alerts: SecurityAlert[]
  latestAlert: SecurityAlert | null
  indexedFrames: IndexedFrame[]
  securityLoading: boolean
  toast: { id: string; message: string } | null
  queryOrder: 'chronological'

  // Actions
  showToast: (message: string) => void
  dismissToast: () => void
  loadBackendModels: () => Promise<void>
  loadSecurityData: () => Promise<void>
  previewVideo: (name: string) => Promise<void>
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
  loadTelemetryFile: (file: File) => Promise<void>
  clearTelemetry: () => void
  setPlaybackTime: (time: number) => void
  seekTo: (time: number) => void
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
  | 'queryOrder'
>

let unsubscribeJob: (() => void) | null = null
let securityRefreshTimer: number | null = null
let toastTimerId: number | null = null

function closeJobStream() {
  unsubscribeJob?.()
  unsubscribeJob = null
  if (securityRefreshTimer !== null) {
    window.clearInterval(securityRefreshTimer)
    securityRefreshTimer = null
  }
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
        llm: 'groq',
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
      serverTelemetry: null,
      isUploadingTelemetry: false,
      currentTime: 0,
      duration: 0,
      seekRequest: null,
      isRunning: false,
      activeJobId: null,
      processingStatus: null,
      streamProgress: 0,
      pipelineError: null,
      isQuerying: false,
      pendingQueryId: null,
      querySteps: [],
      events: [],
      alerts: [],
      latestAlert: null,
      indexedFrames: [],
      securityLoading: false,
      toast: null,
      queryOrder: 'chronological',

      showToast: (message) => {
        if (toastTimerId !== null) window.clearTimeout(toastTimerId)
        const id = crypto.randomUUID()
        set({ toast: { id, message } })
        toastTimerId = window.setTimeout(() => {
          set((state) =>
            state.toast?.id === id ? { toast: null } : state,
          )
          toastTimerId = null
        }, 4000)
      },

      dismissToast: () => {
        if (toastTimerId !== null) window.clearTimeout(toastTimerId)
        toastTimerId = null
        set({ toast: null })
      },

      loadBackendModels: async () => {
        set({ backendStatus: 'connecting' })
        try {
          const models = await fetchBackendModels()
          const options: ModelOptions = {
            blip: models.caption_backends,
            vlm: models.ask_backends,
            embedder: models.embedder_backends,
            llm: models.llm_providers,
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
                llm: pick(state.models.llm, options.llm, models.defaults.llm),
              },
            }
          })
        } catch {
          set({ backendStatus: 'offline' })
        }
      },

      loadSecurityData: async () => {
        set({ securityLoading: true })
        try {
          const [eventData, alertData, frameData] = await Promise.all([
            fetchEvents({ limit: 500 }),
            fetchAlerts({ limit: 500 }),
            fetchIndexedFrames({ limit: 1000 }),
          ])
          set({
            events: eventData.events,
            alerts: alertData.alerts,
            indexedFrames: frameData.frames,
            securityLoading: false,
          })
        } catch {
          set({ securityLoading: false })
        }
      },

      previewVideo: async (name) => {
        closeJobStream()
        const toCaptions = (frames: IndexedFrame[]): CaptionEvent[] =>
          frames
            .filter((f) => matchesVideoName(f.video, name))
            .sort((a, b) => a.timestamp_sec - b.timestamp_sec)
            .map((f) => ({
              id: String(f.id),
              timestamp: f.timestamp_sec,
              model: f.model,
              caption: f.caption,
              objects: f.objects ?? [],
              confidence: null,
            }))

        try {
          const [blob, frameData] = await Promise.all([
            fetchVideoBlob(name),
            fetchIndexedFrames({ video: name, limit: 1000 }).catch(() => null),
          ])
          const prevUrl = get().videoUrl
          if (prevUrl) URL.revokeObjectURL(prevUrl)
          const url = URL.createObjectURL(blob)
          const captions = toCaptions(frameData?.frames ?? get().indexedFrames)
          set({
            videoUrl: url,
            videoMeta: {
              name,
              size: blob.size,
              type: blob.type || 'video/mp4',
              duration: 0,
            },
            serverVideo: {
              videoId: name,
              videoPath: name,
              filename: name,
              size: blob.size,
            },
            captions,
            currentTime: 0,
            duration: 0,
            seekRequest: null,
            isRunning: false,
            activeJobId: null,
            processingStatus: null,
            streamProgress: 0,
            videoCollapsed: false,
            activeView: 'workspace',
            pipelineError: null,
          })
          void get().loadSecurityData()
        } catch (error) {
          set({
            pipelineError:
              error instanceof Error ? error.message : 'Could not open video',
          })
        }
      },

      toggleTheme: () =>
        set((state) => ({ theme: state.theme === 'dark' ? 'light' : 'dark' })),

      setSidebarCollapsed: (collapsed) => set({ sidebarCollapsed: collapsed }),

      toggleSidebar: () =>
        set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),

      setActiveView: (view) => set({ activeView: view }),

      setModel: (slot, value) => {
        if (get().models[slot] === value) return
        const labels: Record<ModelSlot, string> = {
          blip: 'Blip Model',
          vlm: 'VLM',
          embedder: 'Embedder Model',
          llm: 'LLM',
        }
        set((state) => ({
          models: { ...state.models, [slot]: value },
        }))
        get().showToast(`${labels[slot]} switched to ${value}`)
      },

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

      loadTelemetryFile: async (file) => {
        if (!/\.(json|jsonl)$/i.test(file.name)) {
          get().showToast('Unsupported telemetry file — choose .json or .jsonl')
          return
        }
        set({ isUploadingTelemetry: true })
        try {
          const uploaded = await uploadTelemetry(file)
          set({
            serverTelemetry: {
              telemetryId: uploaded.telemetry_id,
              telemetryPath: uploaded.telemetry_path,
              filename: uploaded.filename,
              size: uploaded.size,
              pointCount: uploaded.point_count,
              minTs: uploaded.min_ts,
              maxTs: uploaded.max_ts,
              hasZones: uploaded.has_zones,
            },
            isUploadingTelemetry: false,
          })
          const { duration, serverVideo } = get()
          let note = ''
          if (!serverVideo) {
            note = ' — load a video to run'
          } else if (duration > 0 && uploaded.max_ts < duration - 2) {
            note = ` — shorter than ${duration.toFixed(0)}s video`
          } else if (uploaded.min_ts > 2) {
            note = ` — starts at ${uploaded.min_ts.toFixed(1)}s`
          }
          get().showToast(
            `Telemetry uploaded: ${uploaded.filename} (${uploaded.point_count} pts, ${uploaded.min_ts.toFixed(1)}s–${uploaded.max_ts.toFixed(1)}s)${note}`,
          )
        } catch (error) {
          const message =
            error instanceof Error ? error.message : 'Telemetry upload failed'
          set({ isUploadingTelemetry: false })
          get().showToast(message)
        }
      },

      clearTelemetry: () => {
        set({ serverTelemetry: null })
        get().showToast('Telemetry cleared — will use simulated patrol telemetry')
      },

      setPlaybackTime: (time) => set({ currentTime: time }),

      seekTo: (time) =>
        set((state) => ({
          currentTime: Math.max(0, time),
          videoCollapsed: false,
          seekRequest: { time: Math.max(0, time), seq: (state.seekRequest?.seq ?? 0) + 1 },
        })),

      setVideoDuration: (duration) =>
        set((state) => ({
          duration,
          videoMeta: state.videoMeta ? { ...state.videoMeta, duration } : null,
        })),

      submitQuery: async (question) => {
        const trimmed = question.trim()
        if (!trimmed || get().isQuerying) return
        const { currentTime, models, serverVideo, videoMeta } = get()
        const id = crypto.randomUUID()
        const query: QueryItem = {
          id,
          timestamp: currentTime,
          question: trimmed,
          answer: '',
          video: serverVideo?.filename ?? videoMeta?.name ?? undefined,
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

        try {
          const result = await askAgent(
            trimmed,
            serverVideo?.videoId ?? 'default',
            models.llm,
            null,
            models.vlm,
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
        const {
          serverVideo,
          serverTelemetry,
          models,
          isRunning,
          isUploading,
          isUploadingTelemetry,
          backendDefaults,
        } = get()
        if (isRunning || isUploading || isUploadingTelemetry || !serverVideo) return
        closeJobStream()
        set({
          isRunning: true,
          activeJobId: null,
          captions: [],
          streamProgress: 0,
          pipelineError: null,
          latestAlert: null,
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
            telemetry_path: serverTelemetry?.telemetryPath ?? null,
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
            if (terminal) {
              closeJobStream()
              if (event.stage === 'done') void get().loadSecurityData()
            }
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
            // Don't hijack the tab while the user is reading events/alerts.
            set((state) => ({ captions: [...state.captions, caption] }))
          }
          const onAlert = (event: SecurityAlert) => {
            set((state) => ({
              alerts: [event, ...state.alerts.filter((item) => item.id !== event.id)],
              latestAlert: event,
            }))
          }
          unsubscribeJob = subscribeToJob(job.job_id, {
            onStatus,
            onProgress,
            onFrame,
            onAlert,
            onError: (message) => set({ pipelineError: message }),
          })
          // Events are persisted but not streamed; refresh them while running.
          securityRefreshTimer = window.setInterval(() => {
            void get().loadSecurityData()
          }, 5000)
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
      version: 6,
      migrate: (persistedState, version) => {
        const previous = persistedState as PersistedState
        const storedQueries = previous.queries ?? []
        // v5's migration reversed the already-chronological history by mistake.
        // Only flip that specific version; never reverse unconditionally again.
        const queries =
          version === 5 && previous.queryOrder !== 'chronological'
            ? [...storedQueries].reverse()
            : storedQueries
        return {
          ...previous,
          videoCollapsed: false,
          responseCollapsed: true,
          activeTab:
            (previous.activeTab as string) === 'captions'
              ? 'stream'
              : previous.activeTab,
          models: {
            ...previous.models,
            llm: 'Groq · gpt-oss-120b',
          },
          queries,
          queryOrder: 'chronological',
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
        queryOrder: state.queryOrder,
      }),
    },
  ),
)
