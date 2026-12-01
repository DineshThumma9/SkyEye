export type ThemeMode = 'dark' | 'light'

export type SidebarView = 'workspace' | 'dashboard'

export type ResponseTab = 'response' | 'stream' | 'alerts' | 'events'

export type ModelSlot = 'blip' | 'vlm' | 'embedder' | 'llm'

export interface ModelConfig {
  blip: string
  vlm: string
  embedder: string
  llm: string
}

export interface VideoMeta {
  name: string
  size: number
  type: string
  duration: number
}

export interface CaptionEvent {
  id: string
  timestamp: number
  model: string
  caption: string
  objects: string[]
  /** Null when the backend does not report a confidence score. */
  confidence: number | null
}

export interface QueryItem {
  id: string
  timestamp: number
  question: string
  answer: string
  steps?: string[]
  vlmModel: string
  llmModel: string
  createdAt: string
  video?: string
}

export interface SecurityEvent {
  id: number
  video: string
  frame_index: number
  timestamp_sec: number
  timestamp: string
  zone: string | null
  object_label: string
  count: number
  detail: string
  motion_score: number
  lat: number | null
  lon: number | null
  altitude: number | null
}

export interface SecurityAlert {
  id: number
  video: string
  frame_index: number
  timestamp_sec: number
  timestamp: string
  zone: string | null
  rule: string
  severity: string
  object_label: string
  message: string
}

export interface ServerTelemetry {
  telemetryId: string
  telemetryPath: string
  filename: string
  size: number
  pointCount: number
  minTs: number
  maxTs: number
  hasZones: boolean
}

export interface IndexedFrame {
  id: number
  video: string
  frame_index: number
  timestamp_sec: number
  timestamp: string
  caption: string
  objects: string[]
  telemetry: Record<string, unknown> | null
  backend: string
  model: string
  trigger: string
  zone?: string | null
  score?: number
}
