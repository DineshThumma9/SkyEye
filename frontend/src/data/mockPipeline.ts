import type { ModelSlot } from '@/types/workspace'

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
    options: [
      'groq',
      'cerebras',
      'nvidia',
      'openrouter',
      'ollama',
      'gemini',
      'mistral',
      'huggingface',
      'cloudflare',
    ],
  },
}
