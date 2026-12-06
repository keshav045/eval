"""Prometheus metrics without high-cardinality user or content labels."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest


REQUEST_COUNTER = Counter(
    "guardai_requests_total",
    "Total GuardAI requests by endpoint, decision, and policy version",
    labelnames=("endpoint", "decision", "policy_version"),
)

DETECTION_COUNTER = Counter(
    "guardai_detections_total",
    "Total security detections by detector and category",
    labelnames=("detector", "category", "severity"),
)

ERROR_COUNTER = Counter(
    "guardai_errors_total",
    "Total errors by endpoint and error class",
    labelnames=("endpoint", "error_class"),
)

TOOL_RESULT_COUNTER = Counter(
    "guardai_tool_operations_total",
    "Tool authorization and execution outcomes",
    labelnames=("tool", "status"),
)

SCANNER_LATENCY_HIST = Histogram(
    "guardai_scanner_latency_ms",
    "Scanner pipeline duration in milliseconds",
    labelnames=("endpoint",),
    buckets=(5, 10, 25, 50, 100, 150, 250, 300, 500, 1000, 2500),
)

PROVIDER_LATENCY_HIST = Histogram(
    "guardai_provider_latency_ms",
    "Downstream provider generation duration in milliseconds",
    labelnames=("provider",),
    buckets=(10, 25, 50, 100, 250, 500, 1000, 2500, 5000),
)

E2E_LATENCY_HIST = Histogram(
    "guardai_e2e_latency_ms",
    "End-to-end request duration in milliseconds",
    labelnames=("endpoint",),
    buckets=(5, 10, 25, 50, 100, 150, 250, 300, 500, 1000, 2500, 5000),
)


def record_request_metrics(
    *,
    endpoint: str,
    decision: str,
    policy_version: str,
    scanner_ms: float,
    e2e_ms: float,
    provider: str | None = None,
    provider_ms: float = 0.0,
    error_class: str | None = None,
) -> None:
    REQUEST_COUNTER.labels(
        endpoint=endpoint, decision=decision, policy_version=policy_version
    ).inc()
    SCANNER_LATENCY_HIST.labels(endpoint=endpoint).observe(max(scanner_ms, 0.0))
    E2E_LATENCY_HIST.labels(endpoint=endpoint).observe(max(e2e_ms, 0.0))
    if provider and provider_ms > 0:
        PROVIDER_LATENCY_HIST.labels(provider=provider).observe(provider_ms)
    if error_class:
        ERROR_COUNTER.labels(endpoint=endpoint, error_class=error_class).inc()


def render_prometheus_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
