import { z } from 'zod'

/** Capabilities returned by GET /models. Validated with zod before use. */
export const backendModelsSchema = z.object({
  caption_backends: z.array(z.string()),
  ask_backends: z.array(z.string()),
  embedder_backends: z.array(z.string()),
  image_embedder_backends: z.array(z.string()),
  index_backends: z.array(z.string()),
  defaults: z.object({
    caption: z.string(),
    ask: z.string(),
    embedder: z.string(),
    embed_model: z.string().nullable(),
    image_embedder: z.string(),
    image_embed_model: z.string().nullable(),
    index: z.string(),
  }),
})

export type BackendModels = z.infer<typeof backendModelsSchema>
export type ModelOptions = Record<'blip' | 'vlm' | 'embedder', string[]>

const uploadResponseSchema = z.object({
  video_id: z.string(),
  video_path: z.string(),
  filename: z.string().nullable(),
  size: z.number(),
})
export type UploadResponse = z.infer<typeof uploadResponseSchema>

const jobResponseSchema = z.object({ job_id: z.string(), status: z.string() })

const chatResponseSchema = z.object({
  answer: z.string(),
  session_id: z.string(),
  provider: z.string(),
  model: z.string(),
  tool_calls: z.array(
    z.object({ name: z.string().nullable(), args: z.unknown() }),
  ),
  message_count: z.number(),
})
export type ChatResponse = z.infer<typeof chatResponseSchema>

const statusEventSchema = z.object({
  stage: z.string(),
  message: z.string(),
  detail: z.record(z.string(), z.unknown()).default({}),
})
const progressEventSchema = z.object({
  sampled: z.number(),
  estimated_total: z.number(),
  percent: z.number(),
  elapsed_sec: z.number(),
  eta_sec: z.number().nullable(),
  last_latency_ms: z.number().nullable(),
})
const frameEventSchema = z.object({
  video: z.string(),
  frame_index: z.number(),
  timestamp_sec: z.number(),
  timestamp: z.string(),
  caption: z.string(),
  objects: z.array(z.unknown()),
  telemetry: z.unknown(),
  trigger: z.string(),
  model: z.string(),
  backend: z.string(),
  latency_ms: z.number(),
})
const errorEventSchema = z.object({ message: z.string(), detail: z.unknown().optional() })

export type StatusEvent = z.infer<typeof statusEventSchema>
export type ProgressEvent = z.infer<typeof progressEventSchema>
export type FrameEvent = z.infer<typeof frameEventSchema>

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '/api'

export class ApiError extends Error {
  readonly status?: number

  constructor(message: string, status?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

async function getJson(path: string, signal?: AbortSignal): Promise<unknown> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, { signal })
  } catch (error) {
    if (signal?.aborted) throw error
    throw new ApiError('Cannot reach the backend. Is it running?')
  }
  if (!response.ok) {
    throw new ApiError(`Backend request failed (${response.status})`, response.status)
  }
  return response.json()
}

async function postJson<T>(
  path: string,
  body: unknown,
  schema: z.ZodType<T>,
  signal?: AbortSignal,
): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    })
  } catch (error) {
    if (signal?.aborted) throw error
    throw new ApiError('Cannot reach the backend. Is it running?')
  }
  if (!response.ok) {
    const raw = await response.text().catch(() => '')
    let detail = raw
    try {
      const parsed = JSON.parse(raw) as { detail?: unknown }
      if (typeof parsed.detail === 'string') detail = parsed.detail
    } catch {
      // Plain-text error body is fine.
    }
    throw new ApiError(detail || `Backend request failed (${response.status})`, response.status)
  }
  return schema.parse(await response.json())
}

export async function fetchBackendModels(signal?: AbortSignal): Promise<BackendModels> {
  return backendModelsSchema.parse(await getJson('/models', signal))
}

/** Upload with XHR so we can report real upload progress to the UI. */
export function uploadVideo(
  file: File,
  onProgress: (percent: number) => void,
  signal?: AbortSignal,
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_BASE}/videos/upload`)
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        onProgress(Math.round((event.loaded / event.total) * 100))
      }
    }
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(new ApiError(`Upload failed (${xhr.status})`, xhr.status))
        return
      }
      try {
        resolve(uploadResponseSchema.parse(JSON.parse(xhr.responseText)))
      } catch (error) {
        reject(error)
      }
    }
    xhr.onerror = () => reject(new ApiError('Upload failed — check the backend connection'))
    xhr.onabort = () => reject(new DOMException('Upload aborted', 'AbortError'))
    signal?.addEventListener('abort', () => xhr.abort(), { once: true })

    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

export interface CaptionJobPayload {
  video_path: string
  backend: string
  interval: number
  max_frames: number | null
  max_side: number
  motion_threshold: number | null
  min_gap_sec: number
  motion_check_every: number
  index: boolean
  embed: boolean
  embed_image: boolean
  index_backend: string
  embedder_backend: string
  embed_model: string | null
}

export function startCaptionJob(
  payload: CaptionJobPayload,
  signal?: AbortSignal,
): Promise<{ job_id: string; status: string }> {
  return postJson('/caption/jobs', payload, jobResponseSchema, signal)
}

/** Ask the LangChain analyst; the backend returns the answer plus tool steps. */
export function askAgent(
  message: string,
  sessionId: string,
  provider: string | null,
  model: string | null,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  return postJson(
    '/chat',
    { message, session_id: sessionId, provider, model },
    chatResponseSchema,
    signal,
  )
}

export async function cancelCaptionJob(jobId: string): Promise<void> {
  try {
    const response = await fetch(
      `${API_BASE}/caption/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: 'POST' },
    )
    if (!response.ok) {
      throw new ApiError(`Cancel failed (${response.status})`, response.status)
    }
  } catch (error) {
    if (error instanceof ApiError) throw error
    throw new ApiError('Cannot reach the backend to cancel the job')
  }
}

export interface JobStreamHandlers {
  onStatus?: (event: StatusEvent) => void
  onProgress?: (event: ProgressEvent) => void
  onFrame?: (event: FrameEvent) => void
  onError?: (message: string) => void
}

/** Subscribe to a job's SSE stream; returns a disposer. */
export function subscribeToJob(jobId: string, handlers: JobStreamHandlers): () => void {
  const source = new EventSource(
    `${API_BASE}/caption/jobs/${encodeURIComponent(jobId)}/stream`,
  )
  const listen = <T>(
    name: string,
    schema: z.ZodType<T>,
    handler: ((value: T) => void) | undefined,
  ) => {
    if (!handler) return
    source.addEventListener(name, (event) => {
      try {
        handler(schema.parse(JSON.parse((event as MessageEvent).data)))
      } catch {
        // Ignore a malformed event rather than killing the stream.
      }
    })
  }

  listen('status', statusEventSchema, handlers.onStatus)
  listen('progress', progressEventSchema, handlers.onProgress)
  listen('frame', frameEventSchema, handlers.onFrame)
  listen('error', errorEventSchema, (event) => handlers.onError?.(event.message))

  source.onerror = () => handlers.onError?.('Live stream disconnected — retrying')
  return () => source.close()
}
