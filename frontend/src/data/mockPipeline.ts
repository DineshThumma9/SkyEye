import type { CaptionEvent, ModelSlot } from '@/types/workspace'

export const MODEL_OPTIONS: Record<ModelSlot, { label: string; options: string[] }> = {
  blip: {
    label: 'Blip Model',
    options: ['BLIP-2', 'SmolVLM-500M', 'Florence-2-base'],
  },
  vlm: {
    label: 'VLM',
    options: ['Qwen2.5-VL-7B', 'SmolVLM-Instruct', 'Florence-2-large'],
  },
  embedder: {
    label: 'Embedder Model',
    options: ['nomic-embed-text', 'bge-small-en', 'clip-vit-b32'],
  },
  llm: {
    label: 'LLM',
    options: ['Qwen2.5-7B', 'Llama-3.2-3B', 'Mistral-7B'],
  },
}

export const MOCK_STREAM_FRAMES: Omit<CaptionEvent, 'id'>[] = [
  {
    timestamp: 4,
    model: 'BLIP-2',
    caption: 'Aerial perimeter view showing an access gate, asphalt road, and parked service vehicle.',
    objects: ['gate', 'road', 'vehicle'],
    confidence: 0.94,
  },
  {
    timestamp: 12,
    model: 'BLIP-2',
    caption: 'A person in high-visibility gear walking near the east fence line.',
    objects: ['person', 'fence', 'vest'],
    confidence: 0.91,
  },
  {
    timestamp: 24,
    model: 'BLIP-2',
    caption: 'Two utility trucks stationary beside the loading bay with rear doors closed.',
    objects: ['truck', 'loading_bay'],
    confidence: 0.89,
  },
  {
    timestamp: 37,
    model: 'BLIP-2',
    caption: 'Clear courtyard corridor with overhead floodlights active and no unauthorized motion.',
    objects: ['courtyard', 'floodlight'],
    confidence: 0.96,
  },
]

/** Build a deterministic mock Q&A answer for frontend UI previewing. */
export function buildMockAnswer(question: string, timestamp: number, vlmModel: string): string {
  const mins = Math.floor(timestamp / 60)
  const secs = Math.floor(timestamp % 60)
    .toString()
    .padStart(2, '0')

  return `[Mock ${vlmModel} @ ${mins}:${secs}] Based on the selected frame for "${question}", the scene shows the monitored perimeter zone with clear visibility, steady lighting, and no anomalous objects flagged beyond the indexed baseline.`
}
