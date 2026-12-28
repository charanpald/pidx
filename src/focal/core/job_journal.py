"""Persistent state for local work; no downloads are ever resumed automatically."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any, TypeVar

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert

from focal.database.store import BackgroundJob, Folder, Store

ResultT = TypeVar("ResultT")

LOCAL_KINDS = {"scan", "faces", "semantic_index", "semantic_rebuild", "duplicates"}


class JobJournal:
    """Record resumable local operations and retain retryable failures."""

    def __init__(self, store: Store) -> None:
        """Bind durable local-work state to the injected catalog session factory."""
        self.store = store

    def enqueue(self, kind: str, key: str, payload: dict, *, register_folder: bool = False) -> str:
        """Create or reuse an active local job identified by kind and key.

        An explicit scan import can save its root in the same transaction. Scan requests
        deduplicate only when their import options match.
        Return its durable ID before expensive work starts. Reject download requests: model
        installations must never be automatically resumed by the local-work journal.
        """
        if kind not in LOCAL_KINDS:
            raise ValueError("Only local indexing jobs can be persisted")
        encoded_payload = json.dumps(payload, sort_keys=True)
        with self.store.session.begin() as session:
            if register_folder and kind == "scan":
                session.execute(insert(Folder).values(path=key).on_conflict_do_nothing())
            active_jobs = select(BackgroundJob).where(
                BackgroundJob.kind == kind,
                BackgroundJob.key == key,
                BackgroundJob.state.in_(["queued", "running"]),
            )
            if kind == "scan":
                active_jobs = active_jobs.where(BackgroundJob.payload == encoded_payload)
            existing = session.scalar(active_jobs)
            if existing is not None:
                return existing.id
            row = BackgroundJob(
                id=uuid.uuid4().hex, kind=kind, key=key, payload=encoded_payload, state="queued"
            )
            session.add(row)
            return row.id

    def update(self, job_id: str, **values: Any) -> None:
        """Persist the supplied state changes in a short catalog transaction."""
        with self.store.session.begin() as session:
            session.execute(
                update(BackgroundJob)
                .where(BackgroundJob.id == job_id)
                .values(updated=datetime.now(), **values)
            )

    def recover(self) -> list[BackgroundJob]:
        """Requeue interrupted local operations without automatically resuming model downloads."""
        with self.store.session.begin() as session:
            session.execute(
                update(BackgroundJob)
                .where(BackgroundJob.state == "running")
                .values(state="queued", message="Interrupted; resumable from cached work")
            )
            return list(
                session.scalars(
                    select(BackgroundJob)
                    .where(BackgroundJob.state == "queued", BackgroundJob.kind.in_(LOCAL_KINDS))
                    .order_by(BackgroundJob.updated)
                )
            )

    def queued_ai(self) -> list[BackgroundJob]:
        """Read deferred face and semantic work without altering any running jobs."""
        with self.store.session() as session:
            return list(
                session.scalars(
                    select(BackgroundJob)
                    .where(
                        BackgroundJob.state == "queued",
                        BackgroundJob.kind.in_(("faces", "semantic_index", "semantic_rebuild")),
                    )
                    .order_by(BackgroundJob.updated)
                )
            )

    def retry(self, job_id: str) -> BackgroundJob:
        """Make a failed or cancelled local operation eligible for an explicit retry."""
        with self.store.session.begin() as session:
            row = session.get(BackgroundJob, job_id)
            if row is None or row.state in {"queued", "running"}:
                raise ValueError("This job cannot be retried now")
            row.state, row.message, row.updated = "queued", "Retry requested", datetime.now()
            return row

    def cancel_queued(self, kind: str, keys: list[str]) -> None:
        """Mark matching queued local requests as explicitly cancelled."""
        with self.store.session.begin() as session:
            for start in range(0, len(keys), 500):
                session.execute(
                    update(BackgroundJob)
                    .where(
                        BackgroundJob.kind == kind,
                        BackgroundJob.key.in_(keys[start : start + 500]),
                        BackgroundJob.state == "queued",
                    )
                    .values(state="cancelled", message="Cancelled by user")
                )

    def history(self, limit: int = 100) -> list[BackgroundJob]:
        """Return the most recently updated local job records with a bounded result count."""
        with self.store.session() as session:
            return list(
                session.scalars(
                    select(BackgroundJob).order_by(BackgroundJob.updated.desc()).limit(limit)
                )
            )

    def run(
        self,
        job_id: str,
        cancel: threading.Event,
        operation: Callable[[Callable[[str], None]], ResultT],
        progress: Callable[[str], None],
    ) -> ResultT | None:
        """Run a durable local operation with throttled progress persistence.

        Return the operation result, or ``None`` when the request was cancelled before execution.
        Retain per-file failures as retryable, explicit cancellations as terminal, and shutdown
        interruptions as queued. Propagate raised errors after saving the durable outcome.
        """
        with self.store.session.begin() as session:
            row = session.get(BackgroundJob, job_id)
            if row is None:
                raise ValueError("Job no longer exists")
            if row.state == "cancelled":
                return None
            row.state, row.attempts, row.message = "running", row.attempts + 1, "Starting"
        last_update = 0.0

        def report(message: str) -> None:
            """Publish progress without changing the operation outcome."""
            nonlocal last_update
            progress(message)
            if time.monotonic() - last_update >= 0.25:
                self.update(job_id, message=message[:2000])
                last_update = time.monotonic()

        try:
            result = operation(report)
            state = (
                ("queued" if getattr(cancel, "resume_on_restart", False) else "cancelled")
                if cancel.is_set()
                else "complete"
            )
            if (
                state == "complete"
                and isinstance(result, tuple)
                and len(result) > 1
                and type(result[1]) is int
                and result[1] > 0
            ):
                state = "failed"
            self.update(
                job_id,
                state=state,
                message="Interrupted; will resume" if state == "queued" else state,
            )
            return result
        except Exception as error:
            from concurrent.futures import CancelledError

            if isinstance(error, CancelledError):
                state = "queued" if getattr(cancel, "resume_on_restart", False) else "cancelled"
                self.update(job_id, state=state, message=state)
            else:
                self.update(job_id, state="failed", message=str(error)[:2000])
            raise

    def execute(
        self,
        kind: str,
        key: str,
        payload: dict,
        cancel: threading.Event,
        operation: Callable[[Callable[[str], None]], ResultT],
        progress: Callable[[str], None],
    ) -> ResultT | None:
        """Perform the requested cancellable operation in a background worker."""
        return self.run(self.enqueue(kind, key, payload), cancel, operation, progress)
