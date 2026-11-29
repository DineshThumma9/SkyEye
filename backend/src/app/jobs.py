"""In-process caption jobs with SSE event fan-out.

One heavy job at a time: captioning pins OpenCV / PyTorch / the vector index in
this process, so running more would only thrash the same CPU/GPU. Jobs are held
in memory (uvicorn must run with --workers 1) and events are replayed by id so
an EventSource reconnect does not duplicate captions.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .service import caption_video

Event = dict[str, Any]

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="caption-job")


@dataclass
class Job:
    id: str
    params: dict[str, Any]
    status: str = "queued"
    stage: str = "queued"
    message: str = "Job queued"
    detail: dict[str, Any] = field(default_factory=dict)
    progress: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    events: deque[Event] = field(default_factory=lambda: deque(maxlen=5000))
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[Event]]] = field(
        default_factory=list
    )
    next_id: int = 0
    created_at: float = field(default_factory=time.time)
    error: str | None = None
    result: dict[str, Any] | None = None


class JobConflict(Exception):
    """Raised when a caption job is already running."""


def _queue_put(queue: asyncio.Queue[Event], event: Event) -> None:
    try:
        queue.put_nowait(event)
    except asyncio.QueueFull:
        pass


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, params: dict[str, Any]) -> Job:
        with self._lock:
            if any(j.status in {"queued", "running"} for j in self._jobs.values()):
                raise JobConflict("a caption job is already running")
            job = Job(id=uuid.uuid4().hex, params=params)
            self._jobs[job.id] = job
        self.emit(job, "status", {"stage": "queued", "message": "Job queued", "detail": {}})
        _EXECUTOR.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def snapshot(self, job: Job) -> dict[str, Any]:
        return {
            "job_id": job.id,
            "status": job.status,
            "stage": job.stage,
            "message": job.message,
            "detail": job.detail,
            "progress": job.progress,
            "error": job.error,
            "result": job.result,
        }

    def emit(self, job: Job, kind: str, data: dict[str, Any]) -> None:
        with self._lock:
            job.next_id += 1
            event: Event = {
                "id": job.next_id,
                "type": kind,
                "data": data,
                "ts": round(time.time(), 3),
            }
            job.events.append(event)
            if kind == "status":
                if data.get("stage"):
                    job.stage = data["stage"]
                job.message = data.get("message", job.message)
                job.detail = data.get("detail", job.detail)
                if job.stage in {"done", "error", "cancelled"}:
                    job.status = job.stage
            elif kind == "progress":
                job.progress = data
            subscribers = list(job.subscribers)
        for loop, queue in subscribers:
            if not loop.is_closed():
                loop.call_soon_threadsafe(_queue_put, queue, event)

    def subscribe(
        self, job: Job, loop: asyncio.AbstractEventLoop, last_event_id: int = 0
    ) -> asyncio.Queue[Event]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=1000)
        with self._lock:
            job.subscribers.append((loop, queue))
            backlog = [e for e in job.events if e["id"] > last_event_id]
        for event in backlog:
            _queue_put(queue, event)
        return queue

    def unsubscribe(self, job: Job, queue: asyncio.Queue[Event]) -> None:
        with self._lock:
            job.subscribers = [(lp, q) for lp, q in job.subscribers if q is not queue]

    def cancel(self, job: Job) -> None:
        with self._lock:
            already_started = job.status == "running"
            job.cancel_event.set()
        if not already_started:
            self.emit(
                job,
                "status",
                {"stage": "cancelled", "message": "Cancelled before start", "detail": {}},
            )

    def _run(self, job: Job) -> None:
        # Guard the status transition and bail early if cancel() already fired.
        with self._lock:
            if job.cancel_event.is_set():
                return  # cancel() already emitted "cancelled"; nothing to do
            job.status = "running"
        self.emit(
            job, "status", {"stage": "starting", "message": "Starting caption job", "detail": {}}
        )
        try:
            rows = caption_video(
                **job.params,
                emit=lambda kind, data: self.emit(job, kind, data),
                cancel=job.cancel_event,
            )
            job.result = {"count": len(rows)}
            if job.status == "running":
                self.emit(
                    job,
                    "status",
                    {
                        "stage": "done",
                        "message": f"Done — {len(rows)} frames captioned",
                        "detail": {"count": len(rows)},
                    },
                )
        except Exception as exc:
            job.error = str(exc)
            # Emit as "status" so emit() updates job.stage → "error" via its
            # existing handler (emitting "error" type left job.stage stuck).
            self.emit(
                job,
                "status",
                {
                    "stage": "error",
                    "message": f"Captioning failed: {exc}",
                    "detail": {"error": str(exc)},
                },
            )


manager = JobManager()
