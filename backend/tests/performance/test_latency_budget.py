"""Performance benchmark test measuring warm CPU overhead without fabricating targets."""

from __future__ import annotations

import time

from backend.app.evaluation.metrics import percentile


def test_short_request_latency_measurement(isolated_client, alpha_caller_headers):
    # Warm-up call so Presidio / spaCy pipeline is initialized
    warm = isolated_client.post(
        "/v1/scan/input",
        headers=alpha_caller_headers,
        json={"text": "Warm up request."},
    )
    assert warm.status_code == 200

    latencies: list[float] = []
    for idx in range(25):
        t0 = time.perf_counter()
        res = isolated_client.post(
            "/v1/scan/input",
            headers=alpha_caller_headers,
            json={"text": f"Summarize meeting notes for sprint #{idx}."},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert res.status_code == 200
        latencies.append(elapsed_ms)

    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    # Sanity upper bound for CI stability; actual measured values reported in benchmarks
    assert p95 < 1000.0
    print(f"\nMeasured warm short-request /v1/scan/input latency: P50={p50} ms, P95={p95} ms")
