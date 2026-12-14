"""Thread-safe in-flight request, chat, tool-call, and evaluation activity tracker."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any, Iterator
import uuid


MAX_ACTIVE_ITEMS = 500
STALE_SECONDS = 1800.0


def extract_tool_names(reason_codes: list[str] | None) -> list[str]:
    """Return ordered unique tool names encoded as 'TOOL:<name>' in reason codes."""
    tools: list[str] = []
    for code in reason_codes or []:
        if isinstance(code, str) and code.startswith("TOOL:"):
            name = code.split("TOOL:", 1)[1].strip()
            if name and name not in tools:
                tools.append(name)
    return tools


@dataclass
class _ActiveOperation:
    op_id: str
    tenant_id: str
    application_id: str
    operation: str  # chat | tool_call | scan_input | scan_output | scan_documents | evaluation
    target: str
    stage: str
    request_id: str | None = None
    tools_called: list[str] = field(default_factory=list)
    started_monotonic: float = field(default_factory=time.monotonic)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self, now_monotonic: float) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "tenant_id": self.tenant_id,
            "application_id": self.application_id,
            "operation": self.operation,
            "target": self.target,
            "stage": self.stage,
            "request_id": self.request_id,
            "tools_called": list(self.tools_called),
            "elapsed_ms": round(max(0.0, (now_monotonic - self.started_monotonic) * 1000.0), 1),
            "started_at": self.started_at,
        }


class ActiveOperationTracker:
    """In-memory live registry of currently executing GuardAI operations per tenant/project."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ops: dict[str, _ActiveOperation] = {}

    def start(
        self,
        *,
        tenant_id: str,
        application_id: str,
        operation: str,
        target: str,
        stage: str = "started",
        request_id: str | None = None,
        op_id: str | None = None,
    ) -> str:
        resolved_id = op_id or f"op_{uuid.uuid4().hex[:12]}"
        now = time.monotonic()
        with self._lock:
            self._prune_stale_locked(now)
            existing = self._ops.get(resolved_id)
            if existing is not None:
                existing.stage = str(stage)[:64]
                existing.target = str(target)[:128]
                return resolved_id
            if len(self._ops) >= MAX_ACTIVE_ITEMS:
                oldest = next(iter(self._ops))
                self._ops.pop(oldest, None)
            self._ops[resolved_id] = _ActiveOperation(
                op_id=resolved_id,
                tenant_id=tenant_id,
                application_id=application_id,
                operation=operation,
                target=str(target)[:128],
                stage=str(stage)[:64],
                request_id=request_id,
                started_monotonic=now,
            )
        return resolved_id

    def update(
        self,
        op_id: str,
        *,
        stage: str | None = None,
        target: str | None = None,
        add_tool: str | None = None,
    ) -> None:
        with self._lock:
            item = self._ops.get(op_id)
            if item is None:
                return
            if stage is not None:
                item.stage = str(stage)[:64]
            if target is not None:
                item.target = str(target)[:128]
            if add_tool:
                clean = str(add_tool)[:64]
                if clean not in item.tools_called:
                    item.tools_called.append(clean)

    def finish(self, op_id: str) -> None:
        with self._lock:
            self._ops.pop(op_id, None)

    def list_active(
        self,
        tenant_id: str,
        *,
        application_id: str | None = None,
    ) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._lock:
            self._prune_stale_locked(now)
            rows = [
                op.to_dict(now)
                for op in self._ops.values()
                if op.tenant_id == tenant_id
                and (application_id is None or op.application_id == application_id)
            ]
        rows.sort(key=lambda r: r["started_at"], reverse=True)
        return rows

    def _prune_stale_locked(self, now: float) -> None:
        stale = [k for k, op in self._ops.items() if (now - op.started_monotonic) > STALE_SECONDS]
        for k in stale:
            self._ops.pop(k, None)


_TRACKER = ActiveOperationTracker()


def get_activity_tracker() -> ActiveOperationTracker:
    return _TRACKER


@contextmanager
def track_operation(
    *,
    tenant_id: str,
    application_id: str,
    operation: str,
    target: str,
    stage: str = "started",
    request_id: str | None = None,
) -> Iterator[str]:
    op_id = _TRACKER.start(
        tenant_id=tenant_id,
        application_id=application_id,
        operation=operation,
        target=target,
        stage=stage,
        request_id=request_id,
    )
    try:
        yield op_id
    finally:
        _TRACKER.finish(op_id)
