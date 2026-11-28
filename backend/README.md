# Drone Security Analyst — Backend

## Captioning layer

Captioners are swappable. `src/app/app.py` never imports a model class; it asks
the registry for a backend that implements:

```python
Captioner.caption(image, task=None, max_new_tokens=None) -> CaptionResult
```

`CaptionResult` normalizes the output to `caption`, `backend`, `model`, `task`,
`objects` (boxes when the backend provides them), and `raw`.

```
src/app/captioning/
  base.py        Captioner ABC, CaptionResult, dtype/device/loading helpers
  blip.py        Salesforce BLIP-base (baseline)
  florence2.py   Florence-2 (caption + OD + OCR + region tasks)
  smolvlm.py     SmolVLM-500M (v1) and SmolVLM2-500M (v2)
  moondream.py   Moondream2 (caption/query/detect/point)
  qwen2vl.py     Qwen2-VL-2B-Instruct
  registry.py    name -> class mapping
```

## Backends

| Name | Model | Default dtype | Output | Notes |
|---|---|---|---|---|
| `blip` | `Salesforce/blip-image-captioning-base` | float32 | short caption | baseline; hallucinates objects |
| `florence2` | `microsoft/Florence-2-base` | float32 | caption + boxes + OCR | needs `transformers<4.50` |
| `smolvlm` | `HuggingFaceTB/SmolVLM-500M-Instruct` | float32 | caption / instruction answer | Idefics3; works on 4.49 |
| `smolvlm2` | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | float32 | caption / video Q&A | needs `transformers>=4.50` |
| `moondream2` | `vikhyatk/moondream2@2025-06-21` | bfloat16 | caption / query / boxes | 1.86B; `trust_remote_code` |
| `qwen2vl` | `Qwen/Qwen2-VL-2B-Instruct` | bfloat16 | caption / OCR / VQA | 2B; strongest small VLM here |

## Run

```bash
cd backend
uv sync

# what is available
.venv/bin/python src/app/app.py --list-backends

# caption a whole clip at 1 fps
.venv/bin/python src/app/app.py dataset/kaylani.mp4 \
  --backend blip --interval 1.0

# Florence-2 object detection on a clip
.venv/bin/python src/app/app.py dataset/drisyam.mp4 \
  --backend florence2 --task '<OD>' --interval 1.0

# SmolVLM instruction caption
.venv/bin/python src/app/app.py dataset/drisyam.mp4 \
  --backend smolvlm --max-frames 3

# Moondream2 short caption
.venv/bin/python src/app/app.py dataset/drisyam.mp4 \
  --backend moondream2 --task short --max-frames 3
```

Output goes to `data/captions/<video>_<backend>_captions.jsonl`, one row per
sampled frame:

```json
{
  "video": "drisyam.mp4",
  "frame_index": 153,
  "timestamp_sec": 8.958,
  "timestamp": "00:00:08.96",
  "caption": "a man sitting at a desk with a laptop",
  "task": null,
  "objects": [],
  "latency_ms": 1413.7,
  "interval_sec": 1.0,
  "fps": 17.08,
  "width": 1920,
  "height": 1200,
  "backend": "blip",
  "model": "Salesforce/blip-image-captioning-base"
}
```

## Why transformers is pinned to 4.49

- Florence-2's Hub remote code reads `forced_bos_token_id`, which transformers
  removed in 4.50.
- SmolVLM2's `smolvlm` config type was added in 4.50.
- Moondream2 and Qwen2-VL work on 4.49.

So this environment supports BLIP, Florence-2, Moondream2, Qwen2-VL, and
SmolVLM v1. `smolvlm2` raises a clear error on 4.49 instead of failing inside
`AutoConfig`; run it in a separate transformers 5.x environment if needed.

## Add a backend

1. Create `src/app/captioning/<name>.py`.
2. Subclass `Captioner`, set `name`, `default_model`, `default_dtype`.
3. Implement `load()` and `caption()`.
4. Register the class in `registry.py`.

No changes to `app.py` or the JSONL schema are required.
