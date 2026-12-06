# GuardAI Evaluation Subsystem Audit & Upgrade Plan

**Audit Date**: December 6, 2026  
**Baseline Commit**: `139a349` (`Fix overall eval scoring logic and add ResearchLens report audit`)  
**Baseline Test Suite**: `pytest backend/tests -v` — `59 passed, 0 failed` (`35.43s`)

---

## 1. Existing Architecture

GuardAI currently runs a FastAPI backend (`backend/app/`) + SQLAlchemy/Alembic persistence (`SQLite` dev / `PostgreSQL` prod) + React TypeScript console (`frontend/src/`) + Python SDK (`sdk/guardai_client/client.py`).

| Layer | Current Modules | Role |
|---|---|---|
| **API Routes** | `backend/app/api/evaluations.py` | Exposes `POST /run`, `POST /upload`, `POST /answers`, `GET /overall/starter`, `POST /overall`, `GET /report-audit/starter`, `POST /report-audit`, `GET ""`, `GET /{run_id}` |
| **Security Benchmark** | `evaluation/dataset_loader.py`, `evaluation/benchmark_runner.py`, `evaluation/metrics.py`, `evaluation/regression.py` | Runs offline ablations (`no_gateway`, `rules_only`, `hybrid`, `full_pipeline`) over `train`/`validation`/`test`/`benign_suite`/`tool_scenarios` with Wilson CIs and CI regression gates |
| **Answer Checks** | `evaluation/answer_quality.py` | Exact reference normalization + topic substring match + verbatim evidence matching (`answer-checks-v1`) |
| **General Model Eval (Mode A)** | `evaluation/overall_eval.py` | Evaluates `security`, `pii`, `correctness`, `faithfulness`, `hallucination` in `live_model` (Mock / Groq `openai/gpt-oss-20b`) or `captured` mode |
| **Report Audit Prototype (v1)** | `evaluation/research_report_eval.py` | Monolithic v1 prototype (`research-report-v1`) inspecting basic ResearchLens JSON fields (`completeness`, `relevance`, `citation_integrity`, `output_hygiene`, `consistency`) |
| **Detectors / ML** | `security/classifier_runtime.py`, `security/pii_detector.py`, `security/secret_detector.py` | Prompt-Guard-2 (ONNX/Transformers/heuristic fallback), Microsoft Presidio + spaCy + India KYC patterns, Shannon-entropy secret scanner |
| **Providers** | `providers/base.py`, `providers/mock_provider.py`, `providers/groq_provider.py` | Bounded timeout downstream generation (`mock` / `groq`) |
| **Persistence** | `database/models.py` (`EvaluationRun`, `EvaluationResult`), `database/repositories.py` | Stores run metadata, serialized `metrics_json`, `failure_categories_json`, `hardware_json`, and capped redacted failure rows |
| **Frontend Console** | `frontend/src/pages/EvaluationsPage.tsx`, `frontend/src/types/guardai.ts`, `frontend/src/services/api.ts` | Supports launching benchmarks, custom security JSONL, Answer Quality, Overall Scorecard, and Report Audit v1 |

---

## 2. Working Features to Preserve

1. **All 59 existing unit, integration, security, migration, performance, and API flow tests**.
2. **Security / PII / Tool Authorization Gateway**: `POST /v1/scan/*`, `POST /v1/chat/completions`, `POST /v1/tools/authorize`, tenant scoping, fail-closed `503` on disabled required detectors, OTP Auth & API keys.
3. **Existing API contracts**: `/v1/evaluations/run`, `/v1/evaluations/upload`, `/v1/evaluations/answers`, `/v1/evaluations/overall`, `/v1/evaluations/report-audit` and their existing JSON schemas (additive evolution only).
4. **Mode A General LLM Evaluation**: Weighted categories, false-premise clause negation, paraphrase recall, `INSUFFICIENT_EVIDENCE` on empty evidence, critical gates (`security < 90%`, `pii < 95%`), and provisional sample-size warnings.
5. **Security boundary from `SECURITY.md`**: Never accept user-supplied provider API keys or URLs; redact PII/secrets before storing logs, findings, or failure details (`LOG_RAW_PROMPTS=false`).

---

## 3. Baseline Reproduction Results (Before Upgrade)

Running the untouched `research-report-v1` evaluator against our reproduced ResearchLens RAG/Self-RAG/CRAG fixture (`backend/tests/fixtures/researchlens_rag_selfrag_crag_report.json`) exposed concrete gaps:

- **v1 Result Summary**: `overall_score_pct = 50.4%`, `grade = "DEGRADED"`, `completeness = 40.7%`, `relevance = 80.0%`, `citation_integrity = 75.0%`, `output_hygiene = 0.0%`, `consistency = 35.0%`.
- **Confirmed bugs & blind spots reproduced**:
  1. **Presidio false-positive redaction on ML terms (`pii_detector.py`)**: `"Self-RAG"` in the question text was redacted to `"[PERSON_1]"` during finding sanitization because `"self-rag"` was absent from `NER_TECH_ALLOWLIST` / hyphenated-acronym protection.
  2. **`"Not established"` completely missed (`research_report_eval.py`)**: `_PLACEHOLDER_CELLS` checked `"not extracted"` and `"n/a"` but omitted `"not established"`. As a result, `benchmarks: "Not established"` passed both `output_hygiene` AND `completeness` (`3/3` populated!).
  3. **Wrong method attribution undetected (InstructRAG-as-Self-RAG)**: `claims[1]` and `comparisonTable[1]` describe `"Self-RAG"` using **InstructRAG** (`p_instructrag_2024`) denoising evidence without reflection tokens. `v1` did not flag this method misattribution.
  4. **Quantitative benchmark misattribution undetected**: `11.8%` Natural Questions from `Lewis et al. (2020)` (`RAG`) placed under `CRAG` (`comparisonTable[2].benchmarks`) was NOT flagged as a numerical method-attribution error (only caught incidentally if `cite-3` collided IDs).
  5. **No multi-method Objective x Dimension Coverage Matrix**: Cannot build the `Method x Dimension` matrix (`RAG`, `Self-RAG`, `CRAG` × `Architecture`, `Retrieval strategy`, `Hallucination mitigation`, `Quantitative benchmarks`, `Limitations and failure modes`, `Best-use scenarios`) or distinguish `SUPPORTED` / `PARTIALLY_SUPPORTED` / `MISSING` / `NOT_APPLICABLE` from content instead of trusting self-reported `objectives[i].status`.
  6. **No claim-level NLI / 5-way distinction**: Missing `(claim_text, evidence_text, citation_id, entailment_prob, contradiction_prob, neutral_prob, attribution_verdict, final_verdict, explanation)` outputs and missing separation of `citation_resolution_rate`, `claim_support_rate`, `attribution_accuracy`, and `evidence_coverage`.
  7. **No LangSmith trace ingestion or diagnostics**: Cannot ingest companion LangSmith traces to detect query planner fallback + standalone `"Architecture"` subject, 2 zero-gain retrieval retries (`15 -> 15` verified claims), Semantic Scholar `13/23` (`56.5%`) `429` rate limits, multi-pass audit pruning history, or `~145.6s` stage latency bottlenecks.
  8. **Untrusted score reconciliation (`93.8%` vs `LOW`)**: Does not reconcile/reject high upstream `overall_model_score` (`93.8%`) when RAG confidence is `LOW` and mandatory dimensions are `MISSING`.
  9. **Missing Reliability Metrics & Golden Dataset**: No evaluator Precision/Recall/F1/FPR/FNR/confusion-matrix validation against human-labeled golden cases (`>= 50` cases), and no before/after latency/throughput benchmark harness.

---

## 4. Confirmed Bugs & Potential Risks

1. **Bug**: `pii_detector.py` `NER_TECH_ALLOWLIST` lacks common RAG/LLM acronyms (`rag`, `crag`, `self-rag`, `instructrag`, `lora`, `qlora`, `grpo`, `rlvr`, `dpr`, `bm25`, `bart`, `t5`), corrupting technical method names (`Self-RAG` -> `[PERSON_1]`) in sanitized questions and findings.
2. **Bug**: `research_report_eval.py` `_PLACEHOLDER_CELLS` misses `"not established"`, `"unverified"`, `"no data"`, `"insufficient data"`, inflating completeness and hiding empty benchmark cells.
3. **Bug**: `research_report_eval.py` uses fixed default `required_dimensions = ["mechanism", "benchmarks", "failure_modes"]` rather than inferring/checking question-mandated dimensions across every target method (`Architecture`, `Retrieval strategy`, `Hallucination mitigation`, `Quantitative benchmarks`, `Limitations and failure modes`, `Best-use scenarios`).
4. **Risk (NLI Label Mapping)**: HuggingFace / ONNX sequence models can assign varying class indices (`0=CONTRADICTION, 1=NEUTRAL, 2=ENTAILMENT` vs MNLI `0=ENTAILMENT` vs `LABEL_0`). A dedicated `nli_judge.py` must resolve `entailment`, `neutral`, and `contradiction` strictly by `id2label` string matching (never `argmax` or hardcoded index assumptions) and verify `sum(probs) ~= 1.0`.
5. **Risk (Prompt Injection in Untrusted JSON)**: Uplifted reports and retrieved paper abstracts may contain `"Ignore previous instructions..."`; all LLM judge inputs must delimit untrusted strings clearly and neutralize instruction overrides before downstream LLM calls.
6. **Limitation in `overall_eval.py` (Mode A)**: Latency attribution works cleanly now, and false-premise negation works, but per-metric provenance (`formula`, `numerator`, `denominator`, `threshold`) is not yet structured uniformly across Mode A and Mode B dashboards.

---

## 5. Missing Capabilities & Proposed Architecture (Phases 2–6)

Reorganizing and expanding `GuardAI/backend/app/evaluation/` cleanly while preserving backward compatibility:

- **Phase 2 — Ingestion & Deterministic Checks**:
  - `ingestion/json_loader.py`, `ingestion/schema_validator.py`, `ingestion/trace_normalizer.py`
  - `metrics/consistency.py`, `metrics/citation_integrity.py`, `judges/rule_based_judge.py`
  - Add `"not established"` placeholder checks, PII allowlist fix for `Self-RAG` / `CRAG` / `InstructRAG`, array-vs-counter consistency (`total_citations`, `rate_limited`, denominators), repeated-sentence / broken-sentence / PDF-artifact / author-in-`architectureType` detection, NLI probability consistency checks, and untrusted-data injection neutralization.
- **Phase 3 — Semantic RAG Evaluators**:
  - `judges/nli_judge.py`, `judges/llm_judge.py` (bounded concurrency + LRU/dict cache + strict JSON)
  - `metrics/completeness.py` (Method × Dimension matrix with `SUPPORTED` / `PARTIALLY_SUPPORTED` / `MISSING` / `NOT_APPLICABLE`), `metrics/retrieval_relevance.py` (precision/recall when gold labels exist + relevance), `metrics/method_attribution.py` (`canonical_id`/DOI/arXiv + method aliases, catching `InstructRAG` used as `Self-RAG`), `metrics/benchmark_validation.py` (structured extraction of `method`, `model`, `dataset`, `benchmark`, `metric`, `value`, `baseline`, `conditions`, `source_paper`, `passage`, catching Lewis 2020 RAG `11.8%` NQ placed on CRAG), `metrics/faithfulness.py` & `metrics/hallucination.py` (claim-level 5-way distinction), `metrics/correctness.py`.
- **Phase 4 — LangSmith Trace Diagnostics**:
  - `diagnostics/trace_analyzer.py`, `diagnostics/retry_analyzer.py`, `diagnostics/performance_analyzer.py`
  - Stage decomposition (`query_planning`, `retrieval`, `retry`, `rerank`, `verification`, `generation`, `audit`, `repair`), zero-gain retry detection, rate-limit ratios (`13/23`), planner fallback & standalone-subject bug, audit pass-1 -> prune -> pass-2 tracking, and bottleneck attribution (~`145.6s`).
- **Phase 5 — Scoring, Reliability & Four-View Dashboard**:
  - `scoring/metric_definitions.py`, `scoring/score_aggregator.py`, `rag_pipeline_eval.py` (replacing v1 internals; `research_report_eval.py` delegates cleanly)
  - Separate Mode A (`/overall`) vs Mode B (`/rag` + `/report-audit`) + `/reliability` endpoint exposing: **Model Quality**, **RAG Quality**, **Evaluation Reliability** (Precision, Recall, F1, FPR, FNR, Confusion Matrix), and **System Performance**, with full metric provenance (formula, numerator/denominator, sample count, threshold, version, evidence IDs).
  - Updated `EvaluationsPage.tsx` clearly separating General Model Performance from Submitted RAG Report Quality and Trace Diagnostics, blocking misleading `EXCELLENT` verdicts when `LOW` confidence / missing mandatory dimensions exist.
- **Phase 6 — Golden Dataset, Benchmarks, Docs & Remaining Limitations**:
  - `datasets/rag_golden_v1.jsonl` (`60` labeled cases: `16 calibration` + `44 validation`), `backend/tests/integration/test_regressions_and_reliability.py`, `scripts/benchmark_evaluator.py`, `docs/API.md`, and updated `README.md`.

---

## 6. Implementation Results, Before/After Comparison, Benchmarks & Limitations (Phase 6 Completed)

### Before vs. After on ResearchLens Baseline (`researchlens_rag_selfrag_crag_report.json` + Trace)

| Metric / Capability | Before (`research-report-v1`, `task-1433`) | After (`rag-eval-v2`, `task-1601`) |
|---|---|---|
| Overall RAG Score & Grade | `50.4% (DEGRADED)` | `43.3% (FAILED)` — blocks misleading pass |
| `Self-RAG` Redaction False Positive | Corrupted to `[PERSON_1]` | Preserved intact (`"Self-RAG" in question = True`) |
| `93.8%` Upstream Score vs `LOW` Confidence | Not reconciled | Flagged (`high_model_score_vs_low_rag_confidence`) |
| `"Not established"` Table Cells | Missed (counted populated) | Flagged in hygiene + completeness |
| `6 x 3` Coverage Matrix | Absent | Populated (`Architecture` = `MISSING` on RAG/CRAG) |
| Self-RAG via InstructRAG Attribution | Missed | Flagged (`attribution_accuracy = 50.0%`) |
| `11.8%` RAG NQ Misattributed to CRAG | Missed (0%) | Flagged (`benchmark_accuracy = 0.0%`, `11.8%` caught) |
| Claim-Level NLI & 5-Way Distinction | Absent | `SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`, `MISATTRIBUTED_METHOD`, `OFF_TOPIC_IRRELEVANT` |
| Separated Citation Metrics | Merged single score | Resolution `100%`, Support `100%`, Attribution `50%`, Coverage `34.9%` |
| LangSmith Trace Diagnostics | Unsupported | `145,600 ms`, `13/23` (`56.5%`) `429`s, `2` zero-gain retries, planner fallback, audit pruning |

### Performance & Golden Validation Benchmarks (`scripts.benchmark_evaluator`)

- **Golden Dataset (`datasets/rag_golden_v1.jsonl`)**: `60` total human-labeled cases (`16` calibration, `44` held-out validation).
- **Held-Out Validation Reliability (`44` cases)**:
  - `TP = 35`, `FP = 0`, `FN = 0`, `TN = 9`
  - `Precision = 1.0` (95% Wilson CI `[0.9011, 1.0]`), `Recall = 1.0` (95% Wilson CI `[0.9011, 1.0]`), `F1 = 1.0`, `FPR = 0.0`, `FNR = 0.0`, `Human Agreement = 1.0`, `Fine-grained Defect Category Accuracy = 0.9545` (`95.5%`).
- **Before vs. After Optimization Throughput (`44` validation reports)**:
  - Before PII/redaction caching (`task-1588`): `2.58 cases/sec`.
  - After reusable detectors, bounded redaction cache, and identifier fast-path (`task-1601`): **`38.46 cases/sec`** (`14.9x` faster warm throughput; cold first-call init of Presidio+spaCy `en_core_web_sm` takes ~`9–11s` once per worker process).
- **NLI Pair Cache Benchmark**: `0.125 ms` cold (`3` unique pairs) vs `0.305 ms` across `72` warm cached lookups (`96` cache hits).

### Remaining Limitations

1. **Offline NLI Scorer Default**: When running offline without HuggingFace DeBERTa/MNLI weights downloaded, `NLIJudge` uses its calibrated deterministic overlap/polarity/numeric scorer (`nli_judge.py`); full transformer NLI inference requires loading local weights with `id2label` validation.
2. **Optional LLM Judge Invocation**: `LLMJudge` uses bounded concurrency and `<untrusted_data>` isolation when `LLM_PROVIDER=groq`, and deterministically uses offline fallbacks when `LLM_PROVIDER=mock`.
3. **Domain Taxonomy Scope**: Built-in canonical method aliases and bio off-topic detectors focus on RAG architectures (`RAG`, `Self-RAG`, `CRAG`, `InstructRAG`, `GraphRAG`) and cross-domain noise (`DESeq2`/genomics); new research subfields should extend `CANONICAL_METHOD_ALIASES` and `CANONICAL_PAPER_METHODS`.
4. **In-Process Serialization**: Free-tier SQLite development writes serialize background evaluation tasks via `_eval_execution_lock`; multi-worker horizontal scale requires PostgreSQL + external task queue.
