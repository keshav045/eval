"""Regression checks for independent evidence, trace telemetry, and auditor reliability."""

import asyncio
import pytest

from backend.app.evaluation.ingestion import load_and_normalize_report, normalize_langsmith_trace
from backend.app.evaluation.judges.nli_judge import map_probs_to_nli_dict
from backend.app.evaluation.metrics.citation_integrity import evaluate_citation_integrity
from backend.app.evaluation.metrics.benchmark_validation import evaluate_benchmark_attribution
from backend.app.evaluation.metrics.faithfulness import evaluate_faithfulness_claims
from backend.app.evaluation.scoring.reliability_runner import run_golden_reliability_benchmark
from backend.app.evaluation.rag_pipeline_eval import parse_rag_inputs
from backend.app.config import Settings
from backend.app.evaluation.judges.llm_judge import LLMJudge
from backend.app.providers.base import ProviderResponse


@pytest.mark.parametrize("labels", [None, {0: "entailment", 2: "neutral"}, {3: "entailment", 1: "neutral", 0: "contradiction"}])
def test_nli_requires_explicit_bijective_labels(labels):
    with pytest.raises(ValueError, match="Ambiguous NLI"):
        map_probs_to_nli_dict([0.9, 0.05, 0.05], labels)


def test_uploaded_entailment_cannot_make_a_mismatched_passage_support_a_claim():
    report, _ = load_and_normalize_report({
        "question": "When does support open?",
        "papers": [{"id": "p1"}, {"id": "p2"}],
        "evidence": [{"id": "e1", "paper_id": "p2", "text": "Support opens at 9 AM."}],
        "claims": [{"id": "c1", "paper_id": "p1", "evidence_id": "e1", "text": "Support opens at 9 AM.",
                    "supported": True, "nli": {"entailment": 0.99, "neutral": 0.01, "contradiction": 0}}],
        "comparisonTable": [{"citation_namespace": "section", "citations": ["unknown-id"]}],
    })
    faithfulness = evaluate_faithfulness_claims(report)
    assert faithfulness["claim_judgments"][0]["final_verdict"] == "INSUFFICIENT_EVIDENCE"
    assert faithfulness["claim_judgments"][0]["entailment_prob"] is None
    citations = evaluate_citation_integrity(report, faithfulness=faithfulness)
    assert citations["claim_support_rate"] == 0
    assert citations["citation_resolution_numerator"] == 1
    assert citations["citation_resolution_denominator"] == 3


def test_trace_uses_parent_token_aggregate_once_and_rejects_invalid_span():
    trace = normalize_langsmith_trace({
        "id": "root", "name": "root", "usage_metadata": {"input_tokens": 10, "output_tokens": 2},
        "child_runs": [{"id": "child", "name": "generation", "usage_metadata": {"input_tokens": 10, "output_tokens": 2}}],
    })
    assert trace.token_usage == {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    with pytest.raises(ValueError, match="stage must be a string"):
        normalize_langsmith_trace({"spans": [{"name": "sample", "stage": 1}]})


def test_trace_with_different_declared_investigation_is_rejected():
    with pytest.raises(ValueError, match="does not match"):
        parse_rag_inputs(
            {"investigation_id": "report-a", "question": "Example", "claims": [{"text": "Example."}]},
            {"metadata": {"investigation_id": "report-b"}, "spans": [{"name": "generation"}]},
        )


def test_malformed_golden_negative_is_an_evaluator_error_not_a_true_negative():
    metrics, failures, records, _ = run_golden_reliability_benchmark(
        split="all", custom_cases=[{"report_json": {}, "expected_issue": False}]
    )
    assert metrics["evaluation_reliability"]["confusion_matrix"]["tn"] == 0
    assert metrics["evaluation_reliability"]["evaluator_error_count"] == 1
    assert failures == {"EVALUATOR_ERROR": 1}
    assert records[0]["actual_action"] == "ERROR"


def test_benchmark_checks_each_value_and_requires_exact_linked_evidence():
    report, _ = load_and_normalize_report({
        "question": "Compare benchmark results",
        "papers": [{"id": "p1", "method": "RAG", "abstract": "Natural Questions accuracy was 11.8%."}],
        "comparisonTable": [{"method": "RAG", "paper_id": "p1", "benchmarks": "Natural Questions accuracy: 11.8% and 1.8%."}],
    })
    result = evaluate_benchmark_attribution(report)
    assert [(b["reported_value"], b["verdict"]) for b in result["extracted_benchmarks"]] == [
        ("11.8%", "VALID"), ("1.8%", "UNSUPPORTED_NUMERICAL_CLAIM")
    ]
    assert result["score"] == 0.5


def test_advisory_judge_rejects_invalid_provider_output_without_caching_failure():
    class FakeProvider:
        async def generate(self, **kwargs):
            return ProviderResponse(content='{"relevance":"unsupported enum value"}', model="synthetic", provider_name="test")

    judge = LLMJudge(provider=FakeProvider(), settings=Settings(llm_provider="groq"), max_retries=0)
    result = asyncio.run(judge.judge_structured(
        task_name="relevance", instruction="Choose an allowed label.", untrusted_payload={"excerpt": "Example"},
        schema={"type": "object", "required": ["relevance"], "properties": {"relevance": {"enum": ["low", "high"]}}},
        fallback_result={},
    ))
    assert result == {}
    assert judge.stats()["error_count"] == 1
    assert judge.stats()["cache_hits"] == 0
