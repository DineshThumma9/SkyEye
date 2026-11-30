# Caption backend comparison — drisyam frame 153

One frame, identical pixels, one model loaded per process.

- Video: `backend/dataset/drisyam.mp4` (1920x1200, 17.08 fps)
- Frame: 153, timestamp 8.958 s
- Extraction: sequential `cap.read()` (not `cap.set()` seeking), saved losslessly to
  `/tmp/opencode/drisyam_8.96s_seq.png`
- Probe: `/tmp/opencode/compare_captioners.py <backend> /tmp/opencode/drisyam_8.96s_seq.png`
- The question under test: **does the frame show a laptop?**

## Results

| Backend | Model | Laptop? | Caption | Latency* |
|---|---|---|---|---|
| `blip` | `Salesforce/blip-image-captioning-base` | **yes (wrong)** | "a man sitting at a desk with a laptop" | 11.2 s |
| `florence2` | `microsoft/Florence-2-base` | no | "a man sitting at a table with his hands clasped... white shirt... dimly lit room with green walls and a clock" | 23.1 s |
| `smolvlm` | `HuggingFaceTB/SmolVLM-500M-Instruct` | no | "a man sitting on a chair and there is a book on the table... wall, photo frames, clock and other objects" | 98.3 s |
| `moondream2` | `vikhyatk/moondream2@2025-06-21` | no | "A man with dark hair, wearing a white shirt and a watch on his left wrist, is seated at a desk... hands clasped... a sign or document... dark green wall with framed pictures" | 467.9 s |
| `qwen2vl` | `Qwen/Qwen2-VL-2B-Instruct` | no | "In the image, a man wearing a white shirt and a watch is seated at a desk with his hands clasped together. The background includes framed pictures and a wooden cabinet." | 1486.5 s |

\* Latency includes model load; SmolVLM and Moondream also include first-time
weight downloads. Warm per-frame latency must be measured separately.

## Florence-2 structured tasks on the same frame

| Task | Output | Latency |
|---|---|---|
| `<MORE_DETAILED_CAPTION>` | long caption, no laptop | 23.1 s |
| `<OD>` | `human face`, `man`, `man` — no laptop box | 3.0 s |
| `<OCR>` | `R.A.R.V.P.D.` | 3.0 s |

## Notes

- BLIP's stored JSONL caption for this timestamp also says "laptop", so this is
  a reproducible model error, not a frame-extraction artifact.
- Qwen's 1486.5 s includes a 4:45 first-time download and checkpoint load;
  full-resolution (1920x1200) CPU generation was about 20 minutes. Downscale
  to ~768 px on the long side before using it in a benchmark or demo.
- Florence-2 is the only backend here that returns **boxes** and **OCR**, which
  makes it the useful evidence source for alert verification.
- SmolVLM2-500M (`smolvlm2`) cannot run in this environment: its `smolvlm`
  architecture needs transformers >= 4.50, while Florence-2 needs < 4.50.
  SmolVLM-500M v1 (Idefics3) is the working stand-in.
- CPU-only, 12 GB RAM. Models were loaded one at a time.
