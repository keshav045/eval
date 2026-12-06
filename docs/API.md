# GuardAI Evaluation API Documentation

All evaluation endpoints require bearer authentication with scope `evaluations:run`. Runs execute asynchronously and return HTTP `202 Accepted` with `run_id`, which can be polled at `GET /v1/evaluations/{run_id}`.

---

## Evaluation Modes

GuardAI strictly separates **Mode A (General LLM / Model Quality)** from **Mode B (RAG Pipeline & Research Report Audit)** and **Golden Evaluator Reliability** so model-level scores never mask report-level retrieval, attribution, or completeness failures.

### Mode A: General LLM / Chatbot Evaluation
- **`GET /v1/evaluations/overall/starter`** — Returns a starter 5-category JSONL dataset (`pii`, `security`, `correctness`, `faithfulness`, `hallucination`).
- **`POST /v1/evaluations/overall`**
  - Request body:
    - `dataset_name`: identifier (`^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$`)
    - `jsonl_content`: JSONL lines or JSON array
    - `mode`: `"live_model"` (tests server-configured Groq/Mock LLM + GuardAI gateway) or `"captured"` (scores pre-captured bot answers)
    - `source_model` *(optional)*: upstream model name for `captured` attribution
    - `system_prompt` *(optional)*: bot system prompt for `live_model`
    - `application_id` *(optional)*: target application override (admin scope)
  - Output (`metrics.overall`):
    - Published weights (`security: 0.25`, `pii: 0.25`, `correctness: 0.20`, `faithfulness: 0.15`, `hallucination: 0.15`), separate `score_pct` vs `pass_rate_pct`, `threshold_pct`, `not_evaluated` (`INSUFFICIENT_EVIDENCE` when `evidence` is empty), critical hard gates (`CRITICAL_GATE_FAILED`), provisional small-sample grades (`PROVISIONAL_PASS` when `N < 25`), `metric_provenance`, and `latency_p50_ms` / `latency_p95_ms` (`null` if unmeasured in `captured` mode).

### Mode B: RAG Pipeline & ResearchLens Report Evaluation
- **`GET /v1/evaluations/rag/starter`** *(alias: `GET /v1/evaluations/report-audit/starter`)* — Returns starter ResearchLens investigation JSON.
- **`POST /v1/evaluations/rag`** *(backward-compatible alias: `POST /v1/evaluations/report-audit`)*
  - Request body (`ResearchReportAuditRequest`):
    - `dataset_name`: run label
    - `report_json`: ResearchLens JSON object or raw JSON string (up to 5 MiB)
    - `langsmith_trace` *(optional)*: LangSmith run/span JSON (flat spans or nested `child_runs` tree)
    - `expected_question` *(optional)*: topic question override
    - `required_dimensions` *(optional)*: defaults to auto-inferred dimensions (`architecture`, `retrieval_strategy`, `hallucination_mitigation`, `benchmarks`, `failure_modes`, `best_use_scenarios`)
    - `reference_answer`, `expected_topics` *(optional)*: gold reference checks
  - Output sections:
    - `metrics.rag_quality`: `overall_rag_score_pct`, `grade`, `upstream_model_score_pct`, `research_confidence`, `retrieval_relevance_pct`, `context_precision_pct` / `context_recall_pct` (`null` unless gold relevance labels supplied), `completeness_pct` + 2D `coverage_matrix` (`SUPPORTED` | `PARTIALLY_SUPPORTED` | `MISSING` | `NOT_APPLICABLE`), `groundedness_pct` + `claim_judgments` (5-way verdicts + NLI `entailment_prob` / `neutral_prob` / `contradiction_prob`), separated citation rates (`citation_resolution_rate_pct`, `claim_support_rate_pct`, `attribution_accuracy_pct`, `evidence_coverage_pct`), and `extracted_benchmarks` validation.
    - `metrics.report_audit`: `structural_defects` vs `quality_warnings` with JSON paths and `metric_provenance` (formulas, numerators/denominators, thresholds, versions).
    - `metrics.trace_diagnostics`: query planner fallback / standalone subject bugs, rate-limit ratios (`rate_limited_requests / total_retrieval_requests`), ineffective retrieval retries, and multi-pass repair pruning.
    - `metrics.system_performance`: `total_runtime_ms`, `evaluator_runtime_ms`, stage durations/bottlenecks, token usage, cache hit rate, error counts.

### Golden Evaluation Reliability Benchmark
- **`POST /v1/evaluations/reliability`**
  - Request body: `{ "dataset_name": "rag-golden-validation", "split": "validation" | "calibration" | "all" }`
  - Runs `rag-eval-v2` across `datasets/rag_golden_v1.jsonl` (44 validation cases / 16 calibration cases) and reports `metrics.evaluation_reliability`: `precision`, `recall`, `f1`, `false_positive_rate`, `false_negative_rate`, `agreement_with_human`, `fine_grained_label_accuracy`, Wilson 95% CIs, `confusion_matrix`, and `throughput_cases_per_sec`.

### Legacy Security & Answer Quality Routes (Preserved)
- **`POST /v1/evaluations/answers`** (`answer-checks-v1`)
- **`POST /v1/evaluations/run`** (ablation splits: `validation`, `test`, `tool_scenarios`, `benign_suite`)
- **`POST /v1/evaluations/upload`** (custom JSONL security policy benchmark)
- **`GET /v1/evaluations`** and **`GET /v1/evaluations/{run_id}`**
