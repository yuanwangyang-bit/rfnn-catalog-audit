"""In-memory job store for long-running architecture searches (M14.10).

Background:
~~~~~~~~~~~

``POST /api/optimize`` historically blocks the HTTP request for the entire
duration of the search (30 s - 3 min depending on mode), giving the user
no feedback about what the system is doing. This module backs an
asynchronous job-queue that the GUI can poll for progress while the
search runs in a worker thread.

Lifecycle:

    1. Caller invokes :func:`submit_job` with a zero-arg target callable
       and gets back a :class:`Job` (status ``"queued"`` immediately
       transitioning to ``"running"``).
    2. The target runs on a daemon thread.  It can call the
       ``on_progress`` callback (passed in via :func:`current_progress`)
       at any time; each event is appended to the job's ``events`` log.
    3. When the target returns, the job's ``status`` flips to ``"done"``
       and ``result`` holds the return value.  An exception flips it to
       ``"error"`` with ``error`` populated.
    4. Stale completed jobs are evicted after :data:`JOB_RETENTION_S`
       seconds so the in-memory store doesn't grow unbounded under
       repeated GUI clicks.

The store is process-local; FastAPI's default single-worker uvicorn is
fine for this -- the GUI is a single-user surface and we don't need a
multi-worker shared store (Redis / SQLite) at this scale.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

#: Completed jobs older than this (seconds) are evicted on the next
#: store access. Keeps the store from growing if the user clicks
#: "Run search" many times without ever reading results.
JOB_RETENTION_S: float = 600.0

#: Cap on the number of progress events kept per job (older events are
#: trimmed). Prevents pathological logging from blowing up memory.
MAX_EVENTS_PER_JOB: int = 2000


@dataclass
class Job:
    """One submitted job's lifecycle state.

    The store is the source of truth; readers should never mutate a
    :class:`Job` directly except via the ``record_event`` helper or
    via the worker callback mechanism below.
    """

    id: str
    status: str = "queued"          # queued | running | done | error
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    label: str = ""                  # human-readable, for the GUI log

    def record_event(self, ev: dict[str, Any]) -> None:
        """Append a progress event (ts is auto-stamped)."""
        ev = dict(ev)
        ev.setdefault("t_s", time.time() - self.started_at)
        self.events.append(ev)
        if len(self.events) > MAX_EVENTS_PER_JOB:
            # Keep the head (which usually has the "started" record)
            # plus the tail.  Drop a window from the middle.
            head = self.events[:50]
            tail = self.events[-(MAX_EVENTS_PER_JOB - 50):]
            self.events = head + [
                {"t_s": ev["t_s"], "phase": "log_truncated",
                 "msg": "older events dropped to keep memory bounded"}
            ] + tail

    def to_dict(self, *, include_result: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "job_id":      self.id,
            "status":      self.status,
            "label":       self.label,
            "started_at":  self.started_at,
            "elapsed_s":   ((self.completed_at or time.time()) - self.started_at),
            "events":      list(self.events),
        }
        if self.error is not None:
            out["error"] = self.error
        if include_result and self.result is not None:
            out["result"] = self.result
        return out


class JobStore:
    """Thread-safe :class:`Job` registry."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------- writes

    def submit(
        self,
        target: Callable[[Callable[[dict[str, Any]], None]], Any],
        *,
        label: str = "",
    ) -> Job:
        """Run ``target(on_progress)`` on a background thread.

        ``target`` receives one positional argument: a callable
        ``on_progress(event_dict)`` that records a progress event onto
        the job's log.  Whatever ``target`` returns is stored in
        ``job.result`` once it completes.
        """
        job = Job(id=uuid.uuid4().hex, label=label)
        with self._lock:
            self._evict_stale_locked()
            self._jobs[job.id] = job

        def _runner() -> None:
            job.status = "running"
            job.record_event({"phase": "started", "label": label})
            try:
                def _on_progress(ev: dict[str, Any]) -> None:
                    job.record_event(ev)
                result = target(_on_progress)
                job.result = result
                # IMPORTANT: record the terminal event BEFORE flipping
                # job.status, otherwise pollers / waiters that gate on
                # ``status == "done"`` may race past and miss the
                # final event in the log (test_store_marks_errors
                # caught this against the prior ordering).
                job.record_event({"phase": "done"})
                job.status = "done"
            except Exception as exc:  # noqa: BLE001
                job.error = f"{type(exc).__name__}: {exc}"
                job.record_event({
                    "phase":      "error",
                    "error_type": type(exc).__name__,
                    "error_msg":  str(exc),
                    "traceback":  traceback.format_exc(limit=8),
                })
                job.status = "error"
            finally:
                job.completed_at = time.time()

        t = threading.Thread(target=_runner, daemon=True, name=f"job-{job.id[:8]}")
        t.start()
        return job

    def cancel(self, job_id: str) -> bool:
        """Mark a job as cancelled (does NOT actually kill the worker
        thread -- Python doesn't support safe interrupt; this is just
        a flag the worker may consult).  Returns True if the job
        existed and was running.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status not in ("queued", "running"):
                return False
            job.status = "cancelled"
            job.completed_at = time.time()
            job.record_event({"phase": "cancel_requested"})
            return True

    # ------------------------------------------------------------- reads

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            self._evict_stale_locked()
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            self._evict_stale_locked()
            return [j.to_dict() for j in self._jobs.values()]

    # ------------------------------------------------------------- internal

    def _evict_stale_locked(self) -> None:
        now = time.time()
        stale = [
            jid for jid, j in self._jobs.items()
            if j.completed_at is not None and (now - j.completed_at) > JOB_RETENTION_S
        ]
        for jid in stale:
            self._jobs.pop(jid, None)


# ---------------------------------------------------------------- module-level singleton

_STORE = JobStore()


def get_store() -> JobStore:
    """Module-level singleton (one process == one store)."""
    return _STORE
