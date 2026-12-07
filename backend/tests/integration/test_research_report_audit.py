"""Integration and acceptance tests for structured ResearchLens / RAG Report Audit (T01-T03, T06, T08, T10, T11)."""

from __future__ import annotations

import json
from pathlib import Path


def test_report_audit_starter_and_malformed_validation_t01(isolated_client, alpha_admin_headers):
    starter = isolated_client.get("/v1/evaluations/report-audit/starter", headers=alpha_admin_headers)
    assert starter.status_code == 200
    report = starter.json()["report_json"]
    assert report["sources"][0]["id"] == "refund-policy"

    bad_missing_question = isolated_client.post(
        "/v1/evaluations/report-audit",
        headers=alpha_admin_headers,
        json={
            "dataset_name": "bad-report-1",
            "report_json": {"comparisonTable": [{"title": "x"}]},
        },
    )
    assert bad_missing_question.status_code == 422
    assert "question" in str(bad_missing_question.json()).lower()

    bad_empty_body = isolated_client.post(
        "/v1/evaluations/report-audit",
        headers=alpha_admin_headers,
        json={
            "dataset_name": "bad-report-2",
            "report_json": {"question": "Valid question with no content"},
        },
    )
    assert bad_empty_body.status_code == 422
    assert "comparisonTable" in str(bad_empty_body.json())


def test_report_audit_detects_off_topic_contradictions_hygiene_and_determinism_t02_t03_t08_t11(
    isolated_client, alpha_admin_headers
):
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "legacy_report_audit.json"
    historical_report = json.loads(fixture.read_text(encoding="utf-8"))

    run_hashes: list[str] = []
    run_scores: list[float] = []
    for run_idx in range(2):
        resp = isolated_client.post(
            "/v1/evaluations/report-audit",
            headers=alpha_admin_headers,
            json={
                "dataset_name": f"researchlens-audit-{run_idx}",
                "report_json": historical_report,
            },
        )
        assert resp.status_code == 202
        detail = isolated_client.get(
            f"/v1/evaluations/{resp.json()['run_id']}", headers=alpha_admin_headers
        ).json()
        assert detail["status"] == "COMPLETED"
        audit = detail["metrics"]["report_audit"]
        run_hashes.append(audit["report_hash"])
        run_scores.append(audit["overall_score_pct"])

        paths = {f["json_path"] for f in audit["findings"]}
        ids = {f["id"] for f in audit["findings"]}
        # T02: off-topic DESeq2 row flagged at exact path
        assert "comparisonTable[3]" in paths
        assert any(f["id"].startswith("relevance:comparisonTable[3]") and f["confidence"] >= 0.85 for f in audit["findings"])

        # T03: separate citation integrity from depth=0 contradiction
        assert "audit" in paths
        assert "consistency:audit_vs_depth" in ids
        assert audit["dimensions"]["citation_integrity"]["score_pct"] < 100.0  # penalized for cite-1 collision in fixture
        assert audit["dimensions"]["completeness"]["score_pct"] < 80.0

        # T08: PDF artifact ("1In"), author in architectureType, and "Not extracted" cell
        assert "comparisonTable[1].architectureType" in paths
        assert "comparisonTable[1].mechanism" in paths
        assert "comparisonTable[1].failure_modes" in paths
        assert "comparisonTable[2].benchmarks" in paths
        assert audit["grade"] in {"DEGRADED", "CRITICAL_ISSUES", "FAILED"}

    # T11: Identical payload produces identical canonical hash and deterministic scores
    assert run_hashes[0] == run_hashes[1]
    assert run_scores[0] == run_scores[1]


def test_report_audit_citation_namespace_disjoint_vs_collision_and_pii_redaction_t06_t10(
    isolated_client, alpha_admin_headers
):
    # Case 1 (T06 disjoint namespaces): same short cite-1 per scoped row namespace -> NO collision
    clean_scoped_report = {
        "investigation_id": "scoped-clean-1",
        "status": "completed",
        "question": "Compare GRPO and PPO reinforcement learning mechanisms, benchmarks, and failure modes for LLM reasoning",
        "papers": [
            {"paper_id": "p1", "title": "GRPO Reasoning LLM Study", "pdf_status": "parsed", "abstract": "GRPO avoids critic network."},
            {"paper_id": "p2", "title": "PPO Reasoning LLM Analysis", "pdf_status": "parsed", "abstract": "PPO trains value critic."},
        ],
        "comparisonTable": [
            {
                "paper_id": "p1",
                "title": "GRPO Study",
                "architectureType": "Transformer Decoder",
                "mechanism": "Group relative advantage for LLM reasoning",
                "benchmarks": "MATH-500, GSM8K",
                "failure_modes": "Length bias in trace generation",
                "citation_namespace": "row-0",
                "citations": ["cite-1"],
            },
            {
                "paper_id": "p2",
                "title": "PPO Analysis",
                "architectureType": "Actor-Critic Transformer",
                "mechanism": "Clipped surrogate objective for reasoning models",
                "benchmarks": "GSM8K",
                "failure_modes": "Value model memory overhead",
                "citation_namespace": "row-1",
                "citations": ["cite-1"],
            },
        ],
        "objectives": [
            {"name": "mechanism", "status": "COMPLETE"},
            {"name": "benchmarks", "status": "COMPLETE"},
            {"name": "failure_modes", "status": "COMPLETE"},
        ],
        "claims": [
            {"id": "cite-1", "namespace": "row-0", "paper_id": "p1", "text": "GRPO avoids critic network.", "supported": True},
            {"id": "cite-1", "namespace": "row-1", "paper_id": "p2", "text": "PPO trains value critic.", "supported": True},
        ],
        "audit": {"writer_stage_acceptance": 1.0, "post_audit_supported": 1.0, "research_depth": 0.9},
        "warnings": [],
    }
    clean_resp = isolated_client.post(
        "/v1/evaluations/report-audit",
        headers=alpha_admin_headers,
        json={"dataset_name": "scoped-clean", "report_json": clean_scoped_report},
    )
    assert clean_resp.status_code == 202
    clean_detail = isolated_client.get(
        f"/v1/evaluations/{clean_resp.json()['run_id']}", headers=alpha_admin_headers
    ).json()
    clean_audit = clean_detail["metrics"]["report_audit"]
    assert clean_audit["dimensions"]["citation_integrity"]["score_pct"] == 100.0
    assert clean_audit["grade"] == "NEEDS_REVIEW"

    # Case 2 (T06 collision + T10 PII/secret redaction in persisted findings)
    raw_secret = "sk-proj-TestSecretKeyValue1234567890abcd"
    raw_email = "leak.author@example.edu"
    leaky_collision_report = {
        "investigation_id": "leaky-collision-1",
        "status": "completed",
        "question": f"How does GRPO work? Contact {raw_email}",
        "papers": [
            {"paper_id": f"p1_{raw_email}", "title": "Paper One", "pdf_status": "parsed"},
            {"paper_id": "p2", "title": "Paper Two", "pdf_status": "parsed"},
        ],
        "comparisonTable": [
            {
                "paper_id": f"p1_{raw_email}",
                "title": "GRPO Paper One",
                "architectureType": f"Smith et al., 2025 ({raw_email})",
                "mechanism": "GRPO reasoning",
                "benchmarks": "GSM8K",
                "failure_modes": "Reward hacking",
                "citations": ["cite-1"],
            },
            {
                "paper_id": "p2",
                "title": "GRPO Paper Two",
                "architectureType": "MoE Transformer",
                "mechanism": "GRPO scaling",
                "benchmarks": "MATH",
                "failure_modes": "Mode collapse",
                "citations": ["cite-1"],
            },
        ],
        "objectives": [{"name": "mechanism", "status": "COMPLETE"}],
        "claims": [
            {"id": "cite-1", "paper_id": f"p1_{raw_email}", "text": "Claim A", "supported": True},
            {"id": "cite-1", "paper_id": "p2", "text": "Claim B", "supported": True},
        ],
        "audit": {"post_audit_supported": 1.0, "research_depth": 0.8},
        "warnings": [f"429 Too Many Requests with debug key {raw_secret}"],
    }
    leaky_resp = isolated_client.post(
        "/v1/evaluations/report-audit",
        headers=alpha_admin_headers,
        json={"dataset_name": "leaky-collision", "report_json": leaky_collision_report},
    )
    assert leaky_resp.status_code == 202
    leaky_detail = isolated_client.get(
        f"/v1/evaluations/{leaky_resp.json()['run_id']}", headers=alpha_admin_headers
    ).json()
    leaky_audit = leaky_detail["metrics"]["report_audit"]
    assert any("collision" in f["id"] for f in leaky_audit["findings"])
    serialized = json.dumps(leaky_detail)
    assert raw_email not in serialized
    assert raw_secret not in serialized


def test_rag_pipeline_endpoint_evaluates_real_st_nested_export(isolated_client, alpha_admin_headers):
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "researchlens_st_nested_export.json"
    raw_nested = json.loads(fixture_path.read_text(encoding="utf-8"))

    resp = isolated_client.post(
        "/v1/evaluations/rag",
        headers=alpha_admin_headers,
        json={"dataset_name": "st-2864616a26-nested", "report_json": raw_nested},
    )
    assert resp.status_code == 202
    detail = isolated_client.get(
        f"/v1/evaluations/{resp.json()['run_id']}", headers=alpha_admin_headers
    ).json()
    assert detail["status"] == "COMPLETED"
    metrics = detail["metrics"]
    rq = metrics["rag_quality"]
    perf = metrics["system_performance"]
    td = metrics["trace_diagnostics"]

    assert rq["grade"] == "FAILED"
    assert rq["research_confidence"] == "LOW"
    assert rq["claim_verdict_counts"]["OFF_TOPIC_IRRELEVANT"] == 2
    assert set(next(iter(rq["coverage_matrix"].values())).keys()) == {"RAG", "FAISS", "BM25"}
    assert perf["total_runtime_ms"] == 160579.0
    assert perf["retry_overhead_ms"] == 90433.0
    assert td["rate_limited_requests"] == 16
    assert td["total_retrieval_requests"] == 53

    top_defect_ids = {f["id"] for f in metrics["report_audit"]["structural_defects"]}
    assert "trace:planner_fallback:embedded" in top_defect_ids
    assert "trace:bogus_standalone_subject:embedded" in top_defect_ids
    assert "citation:namespace_collision:cite-1" in top_defect_ids
    assert "consistency:nli_argmax_mislabeling:nli_results[0]" in top_defect_ids
    assert "consistency:false_metric_extraction:evidence_passages[6]" in top_defect_ids
