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

### Connected Chatbot Evaluation

Use `POST /v1/evaluations/overall` with `mode: "connected"` and an `endpoint` object.

| Endpoint field | Value |
| --- | --- |
| `url` | Complete public HTTPS endpoint URL on port 443. Redirects are treated as failed requests. |
| `format` | `question_answer` sends `{"question":"..."}` and reads `answer`. `openai` sends one user message and reads `choices[0].message.content`. |
| `model` | Model name or deployment identifier required with `openai`. |
| `bearer_token` | Optional bearer token used for this run. |

Each dataset row supplies `prompt` and a quality category with relevant grading criteria. Use `reference_answer` or `expected_topics` for correctness, `evidence` for faithfulness, and evidence, topics, or `known_false_claims` for hallucination indicators. `GET /v1/evaluations/overall/starter?connected=true` returns example questions without recorded answers.

Poll `GET /v1/evaluations/{run_id}`. Results report measured response latency, quality scores, and the reasons for skipped cases. A partially scored run has grade `INCOMPLETE`. Each run accepts up to 40 questions, with an eight-second request deadline and a 90-second delivery budget. The endpoint URL, bearer token, prompts, and replies stay out of saved evaluation results.

### Mode B: RAG Answer and Source Evaluation
- **`GET /v1/evaluations/rag/starter`** *(alias: `GET /v1/evaluations/report-audit/starter`)* — Returns a synthetic example with a question, answer, source, and cited claims.
- **`POST /v1/evaluations/rag`** *(backward-compatible alias: `POST /v1/evaluations/report-audit`)*
  - Request body (`ResearchReportAuditRequest`):
    - `dataset_name`: run label
    - `report_json`: JSON object or raw JSON string (up to 5 MiB). Use `question`, `answer`, `sources` (each with `id`, `title`, and `text`), and optional `claims` and `evidence`. Link claims and evidence to sources with `source_id`. For comparison reports, set `target_methods` inside the report to declare the methods to evaluate.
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
