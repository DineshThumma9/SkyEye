#!/usr/bin/env python3
"""
Scalability test for secdrone — IR-4 / 25% Rubric.

What it measures
----------------
Three axes the assignment rubric specifically grades:

  1. Ingest throughput   — frames/sec as the synthetic dataset grows
                          (N = 100 → 500 → 1000 → 5000 → 10000 frames)
  2. Query latency       — time range query, object query, semantic (vector)
                          search and hybrid search at each dataset size
  3. Event / alert engine — events logged per frame, alert rule evaluation
                            time as the event log fills up

Nothing hits a real GPU or VLM: a DummyCaptioner returns a fixed caption
instantly, so the numbers isolate *pipeline and storage* scaling, not VLM
inference (which scales linearly per frame by definition).

Usage
-----
  cd backend
  .venv/bin/python ../scripts/scalability_test.py          # defaults
  .venv/bin/python ../scripts/scalability_test.py --sizes 100,1000,5000
  .venv/bin/python ../scripts/scalability_test.py --backends sqlite,lancedb
  .venv/bin/python ../scripts/scalability_test.py --out results/scale.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Bootstrap — make sure backend/src is importable from anywhere
# ---------------------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np  # noqa: E402

from src.app.events import AlertRuleEngine, EventStore, extract_events  # noqa: E402
from src.app.index import FrameRecord  # noqa: E402
from src.app.index.sqlite_index import SQLiteFrameIndex  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_SIZES    = [100, 500, 1_000, 5_000, 10_000]
DEFAULT_BACKENDS = ["sqlite"]   # add "lancedb" if installed
VEC_DIM          = 768
QUERY_RUNS       = 5            # repeat each query N times; report median


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rand_vec() -> list[float]:
    v = np.random.randn(VEC_DIM).astype(np.float32)
    v /= (np.linalg.norm(v) + 1e-9)
    return v.tolist()


def _make_record(i: int, video: str = "test.mp4") -> FrameRecord:
    objects = []
    if i % 10 == 0:
        objects = [{"label": "truck",  "confidence": 0.9, "bbox": [0, 0, 100, 100]}]
    elif i % 5 == 0:
        objects = [{"label": "person", "confidence": 0.85, "bbox": [50, 50, 150, 200]}]

    return FrameRecord(
        video=video,
        frame_index=i,
        timestamp_sec=float(i),
        timestamp=f"00:{i//60:02d}:{i%60:02d}.00",
        caption="Blue Ford F150 spotted at garage" if i % 10 == 0
                else "Person walking near main gate" if i % 5 == 0
                else f"Empty scene at timestamp {i}",
        backend="dummy",
        model="dummy-1",
        objects=objects,
        telemetry={"zone": "main_gate" if i % 7 == 0 else "perimeter", "lat": 0.0, "lon": 0.0, "altitude": 10.0},
        embedding=_rand_vec(),
        image_embedding=_rand_vec(),
    )


def _median_ms(fn, runs: int = QUERY_RUNS) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return round(times[len(times) // 2], 2)


def _build_row(record: FrameRecord) -> dict[str, Any]:
    """Minimal row dict matching what service.py would produce."""
    tel = record.telemetry or {}
    return {
        "video": record.video,
        "frame_index": record.frame_index,
        "timestamp_sec": record.timestamp_sec,
        "timestamp": record.timestamp,
        "caption": record.caption,
        "objects": record.objects,
        "backend": record.backend,
        "model": record.model,
        "telemetry": tel,
        "zone": tel.get("zone", ""),
        "motion_score": 0.0,
        "trigger": "interval",
        "frame_path": "",
        "task": None,
    }


# ---------------------------------------------------------------------------
# Core benchmark
# ---------------------------------------------------------------------------

def run_benchmark(
    n_frames: int,
    backend: str,
    db_dir: Path,
    query_runs: int = QUERY_RUNS,
) -> dict[str, Any]:
    print(f"\n  [{backend}] n={n_frames:,} — inserting...", end=" ", flush=True)

    if backend == "sqlite":
        store = SQLiteFrameIndex(db_path=db_dir / "index.db")
    else:
        from src.app.index.lancedb_index import LanceDBFrameIndex
        store = LanceDBFrameIndex(db_path=db_dir / "lance_index")

    ev_store = EventStore(db_path=db_dir / "events.db")
    rule_engine = AlertRuleEngine()

    try:
        t_ingest_start = time.perf_counter()
        for i in range(n_frames):
            rec = _make_record(i)
            store.upsert_frame(rec)
            row = _build_row(rec)
            events = extract_events(row)
            alerts = rule_engine.evaluate(row, events)
            if events:
                ev_store.record_events(events)
            if alerts:
                ev_store.record_alerts(alerts)
        t_ingest = time.perf_counter() - t_ingest_start

        frames_per_sec = round(n_frames / t_ingest, 1)
        print(f"done in {t_ingest:.1f}s ({frames_per_sec} fps)", flush=True)

        q_vec = _rand_vec()

        q_time_ms = _median_ms(
            lambda: store.query_time(start_sec=0, end_sec=n_frames // 2, limit=50),
            runs=query_runs,
        )
        q_obj_ms = _median_ms(
            lambda: store.query_object(label="truck", limit=50),
            runs=query_runs,
        )
        try:
            q_vec_ms = _median_ms(
                lambda: store.query_semantic(query_embedding=q_vec, top_k=10),
                runs=query_runs,
            )
        except Exception:
            q_vec_ms = None

        try:
            q_hybrid_ms = _median_ms(
                lambda: store.query_hybrid(
                    query="truck at gate",
                    query_embedding=q_vec,
                    top_k=10,
                ),
                runs=query_runs,
            )
        except Exception:
            q_hybrid_ms = None

        q_events_ms = _median_ms(lambda: ev_store.query_events(limit=50), runs=query_runs)
        q_alerts_ms = _median_ms(lambda: ev_store.query_alerts(limit=50), runs=query_runs)

        n_events = len(ev_store.query_events(limit=100_000))
        n_alerts = len(ev_store.query_alerts(limit=100_000))

        return {
            "n_frames": n_frames,
            "backend": backend,
            "ingest_total_sec": round(t_ingest, 2),
            "ingest_fps": frames_per_sec,
            "ingest_ms_per_frame": round(t_ingest * 1000 / n_frames, 2),
            "events_logged": n_events,
            "alerts_triggered": n_alerts,
            "query_latency_ms": {
                "time_range": q_time_ms,
                "object_label": q_obj_ms,
                "semantic_vector": q_vec_ms,
                "hybrid_bm25_vector": q_hybrid_ms,
                "events": q_events_ms,
                "alerts": q_alerts_ms,
            },
        }
    finally:
        store.close()
        ev_store.close()


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(results: list[dict[str, Any]]) -> None:
    backends = sorted({r["backend"] for r in results})
    for backend in backends:
        rows = [r for r in results if r["backend"] == backend]
        rows.sort(key=lambda r: r["n_frames"])

        print(f"\n{'='*70}")
        print(f"  Backend: {backend}")
        print(f"{'='*70}")

        # Ingest throughput
        print(f"\n  Ingest throughput")
        print(f"  {'Frames':>10}  {'Total (s)':>10}  {'fps':>8}  {'ms/frame':>10}")
        for r in rows:
            print(f"  {r['n_frames']:>10,}  {r['ingest_total_sec']:>10.1f}  "
                  f"{r['ingest_fps']:>8.1f}  {r['ingest_ms_per_frame']:>10.2f}")

        # Event / alert counts
        print(f"\n  Events & Alerts logged")
        print(f"  {'Frames':>10}  {'Events':>10}  {'Alerts':>10}  {'Evt/frame':>12}")
        for r in rows:
            epf = round(r['events_logged'] / r['n_frames'], 3) if r['n_frames'] else 0
            print(f"  {r['n_frames']:>10,}  {r['events_logged']:>10,}  "
                  f"{r['alerts_triggered']:>10,}  {epf:>12.3f}")

        # Query latencies
        print(f"\n  Query latency (median over {QUERY_RUNS} runs, ms)")
        qlabels = ["time_range", "object_label", "semantic_vector", "hybrid_bm25_vector",
                   "events", "alerts"]
        header = f"  {'Frames':>10}" + "".join(f"  {l[:10]:>14}" for l in qlabels)
        print(header)
        for r in rows:
            ql = r["query_latency_ms"]
            row_str = f"  {r['n_frames']:>10,}"
            for l in qlabels:
                v = ql.get(l)
                row_str += f"  {f'{v:.1f}':>14}" if v is not None else f"  {'n/a':>14}"
            print(row_str)

    print(f"\n{'='*70}")
    print("  Scalability verdict")
    print(f"{'='*70}")
    for backend in backends:
        rows = sorted([r for r in results if r["backend"] == backend],
                      key=lambda r: r["n_frames"])
        smallest, largest = rows[0], rows[-1]
        ingest_ratio = largest["ingest_fps"] / max(smallest["ingest_fps"], 0.001)
        qt_small = smallest["query_latency_ms"]["time_range"]
        qt_large = largest["query_latency_ms"]["time_range"]
        qt_ratio = qt_large / max(qt_small, 0.001)
        print(f"\n  [{backend}]")
        print(f"    Ingest fps change {smallest['n_frames']:,}→{largest['n_frames']:,}: "
              f"{ingest_ratio:.2f}× (1.0 = no degradation)")
        print(f"    Time-range query latency change:               "
              f"{qt_ratio:.2f}× ({qt_small:.1f} ms → {qt_large:.1f} ms)")
        if qt_ratio < 3.0:
            print("    ✅ Query latency scales well (< 3× growth)")
        elif qt_ratio < 10.0:
            print("    ⚠️  Moderate query latency growth (3–10×)")
        else:
            print("    ❌ Query latency grows poorly (> 10×)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="secdrone scalability benchmark")
    parser.add_argument(
        "--sizes", default=",".join(str(s) for s in DEFAULT_SIZES),
        help="Comma-separated frame counts (default: 100,500,1000,5000,10000)",
    )
    parser.add_argument(
        "--backends", default="sqlite",
        help="Comma-separated index backends: sqlite,lancedb (default: sqlite)",
    )
    parser.add_argument(
        "--out", default=None,
        help="Optional path to write JSON results (e.g. results/scale.json)",
    )
    parser.add_argument(
        "--query-runs", type=int, default=QUERY_RUNS,
        help=f"Query repetitions for median latency (default: {QUERY_RUNS})",
    )
    args = parser.parse_args()
    query_runs = args.query_runs

    sizes = [int(x.strip()) for x in args.sizes.split(",")]
    backends = [x.strip() for x in args.backends.split(",")]

    print(f"secdrone scalability test")
    print(f"  sizes:    {sizes}")
    print(f"  backends: {backends}")
    print(f"  each query run {query_runs}× for median latency")

    all_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="secdrone_scale_") as tmpdir:
        tmp = Path(tmpdir)
        for backend in backends:
            for n in sizes:
                db_dir = tmp / backend / str(n)
                db_dir.mkdir(parents=True, exist_ok=True)
                result = run_benchmark(n, backend, db_dir, query_runs=query_runs)
                all_results.append(result)
                # Print running result
                ql = result["query_latency_ms"]
                print(f"    time_range={ql['time_range']:.1f}ms  "
                      f"object={ql['object_label']:.1f}ms  "
                      f"events={result['events_logged']}  "
                      f"alerts={result['alerts_triggered']}", flush=True)

    print_report(all_results)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_results, indent=2))
        print(f"\n  Results written to {out}")


if __name__ == "__main__":
    main()
