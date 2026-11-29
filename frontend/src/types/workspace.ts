export type ThemeMode = 'dark' | 'light'

export type SidebarView = 'workspace' | 'dashboard'

export type ResponseTab = 'response' | 'stream' | 'captions'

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
}
