"""Context managers for tracing calls in an external application."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
import time
from typing import Any
from uuid import uuid4


@dataclass
class TraceStep:
    """A timed stage. Add metrics and an optional output summary inside the block."""

    id: str = field(default_factory=lambda: f"stp_{uuid4().hex}", init=False)
    output_summary: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    status: str = "SUCCESS"


@dataclass
class _Run:
    id: str = field(default_factory=lambda: f"trc_{uuid4().hex}", init=False)
    output_summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "COMPLETED"


def _elapsed(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 2)


def _step_payload(
    step: TraceStep, stage: str, name: str, parent: TraceStep | None, input_summary: str | None,
) -> dict[str, Any]:
    return {
        "step_id": step.id,
        "parent_step_id": parent.id if parent else None,
        "stage": stage,
        "name": name,
        "input_summary": input_summary,
        "status": "RUNNING",
    }


@contextmanager
def _measure_step(step: TraceStep, payload: dict[str, Any]) -> Iterator[TraceStep]:
    started_at = time.perf_counter()
    error_message = None
    try:
        yield step
    except BaseException as exc:
        step.status = "ERROR"
        error_message = type(exc).__name__
        raise
    finally:
        payload.update(
            status=step.status,
            error_message=error_message,
            output_summary=step.output_summary,
            metrics=step.metrics,
            latency_ms=_elapsed(started_at),
        )


@contextmanager
def _measure_run(run: _Run, payload: dict[str, Any]) -> Iterator[None]:
    started_at = time.perf_counter()
    try:
        yield
    except BaseException:
        run.status = "ERROR"
        raise
    finally:
        payload.update(
            status=run.status,
            output_summary=run.output_summary,
            metadata=run.metadata,
            total_latency_ms=_elapsed(started_at),
        )


class TraceRun(_Run):
    def __init__(self, emit: Callable, metadata: dict[str, Any] | None):
        super().__init__(metadata=dict(metadata or {}))
        self._emit = emit

    @contextmanager
    def step(
        self, stage: str, name: str, *, parent: TraceStep | None = None, input_summary: str | None = None,
    ) -> Iterator[TraceStep]:
        step = TraceStep()
        payload = _step_payload(step, stage, name, parent, input_summary)
        path = f"/v1/traces/{self.id}/steps"
        self._emit(path, payload)
        try:
            with _measure_step(step, payload):
                yield step
        finally:
            self._emit(path, payload)


class AsyncTraceRun(_Run):
    def __init__(self, emit: Callable, metadata: dict[str, Any] | None):
        super().__init__(metadata=dict(metadata or {}))
        self._emit = emit

    @asynccontextmanager
    async def step(
        self, stage: str, name: str, *, parent: TraceStep | None = None, input_summary: str | None = None,
    ) -> AsyncIterator[TraceStep]:
        step = TraceStep()
        payload = _step_payload(step, stage, name, parent, input_summary)
        path = f"/v1/traces/{self.id}/steps"
        await self._emit(path, payload)
        try:
            with _measure_step(step, payload):
                yield step
        finally:
            await self._emit(path, payload)
