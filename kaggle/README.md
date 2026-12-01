# Kaggle kernels

## `model_cache`

Pushed and complete: <https://www.kaggle.com/code/ductdynamic/secdrone-model-cache>

Downloads once on Kaggle (CPU, internet on, ~30 s) so later ingest kernels can run with
internet **off**:

- `microsoft/Florence-2-base` (safetensors only) — 463 MB
- `vikhyatk/moondream2` @ `2025-06-21` (safetensors only, GGUF skipped) — 3.86 GB
- `models/manifest.json`

Mount it in another kernel with:

```json
"kernel_sources": ["ductdynamic/secdrone-model-cache"]
```

Kaggle puts notebook outputs under `notebooks/<owner>/<slug>`, so the real paths are:

```
/kaggle/input/notebooks/ductdynamic/secdrone-model-cache/models/florence2-base
/kaggle/input/notebooks/ductdynamic/secdrone-model-cache/models/moondream2-2025-06-21
```

Confirmed by `probe` (kernel version 2).

## `probe`

Tiny CPU kernel that printed the mounted file tree. Not needed for ingest; kept as a reference.

## `ingest`

Input dataset `ductdynamic/secdrone-ingest-data` (private) contains `src.zip` (the `app`
package) and `videos.zip` (15 one-minute VIRAT slices). `kernel-metadata.json` mounts both
that dataset and the model cache notebook, and requests a T4 GPU:

```sh
./scripts/kaggle kernels push -p kaggle/ingest --accelerator NvidiaTeslaT4
```

`main.py` unpacks the archives, installs the pinned deps (`transformers==4.49.0`, lancedb,
etc.), then calls `caption_video` for each slice: interval 2 s, 30 frames/clip, motion
gating off, embeddings off, and `model_id` pointed at the mounted Florence-2 folder.
The JSONL output is then replayed into a LanceDB index so **both** stores are built from
one caption pass. Outputs: `virat.db` and `lance_index.zip`.

**DB format:** the default index backend is `sqlite`, so `data/index.db` is a SQLite file
(FTS5 + frame/embedding BLOBs). `lancedb` is a separate columnar directory, not `index.db`.

**Embeddings:** the only embedder in this repo is local Ollama (`embeddinggemma-2:740m`),
which is not reachable from a Kaggle kernel, so the Kaggle run stores no vectors. Backfill
them locally afterwards to restore semantic search in the same vector space:

```sh
cd backend && uv run python ../scripts/backfill_embeddings.py
```
