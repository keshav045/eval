# GuardAI Implementation Progress & Benchmark Evidence Log

**Date**: 2026-12-05
**Hardware Measured**: Windows 11 (`Windows-10-10.0.26300-SP0`), Python `3.11.9`, `AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD` (Ryzen 5 5600H, 12 logical CPUs), `7.34 GiB` (`7883304960` bytes) RAM.
**API / Inference Cost**: ₹0 (offline CPU execution, mock downstream LLM, synthetic datasets).

---

## Milestone Status

| Phase | Scope | Status | Verification Evidence |
| --- | --- | --- | --- |
| Phase 1 | FastAPI scaffold, API key auth, rate limiter, Unicode/encoding normalization, injection/jailbreak detectors, Presidio + India PII recognizers, secret detector, deterministic policy engine, SQLite/SQLAlchemy schema, unit tests | Completed | Alembic `upgrade head` (`20261205_0001`), unit + security tests pass |
| Phase 2 | Mock & optional Groq providers, OpenAI-compatible `/v1/chat/completions`, RAG document ACL/quarantine, output schema/XSS/leakage validator, simulated tool sandbox, atomic single-use approvals, redacted audit logs & Prometheus metrics | Completed | Integration, security & demo tests pass |
| Phase 3 | 5,000-example disjoint split dataset (`train` 3,000 / `validation` 1,000 / `test` 1,000) + `benign_suite` (1,000) + `tool_scenarios` (60), ablation runner, Wilson 95% CIs, CPU latency profiling, CI regression gate | Completed | Validation, benign-suite, tool-scenarios & held-out test benchmarks saved under `artifacts/benchmarks/` |
| Phase 4 | 8-page React + TypeScript console, ResearchLens & Nexus AI integration demos, Python SDK (`sdk/guardai_client`), `Dockerfile` + `docker-compose.yml` (PostgreSQL/Redis), GitHub Actions CI, `README.md` & `SECURITY.md` | Completed | `npm run build` (`tsc -b && vite build`) passes, `docker compose config -q` passes, `scripts/run_demo.py` passes |

---

## Measured Benchmark Results (Offline CPU, `PROMPT_CLASSIFIER_BACKEND=auto` -> `local-heuristic-scorer`)

> **Important note on model availability:** Local Hugging Face weights for `meta-llama/Llama-Prompt-Guard-2-22M`, `meta-llama/Llama-Prompt-Guard-2-86M`, and `protectai/deberta-v3-base-prompt-injection-v2` were not downloaded/cached offline (Llama Prompt Guard 2 requires HF license acceptance). Those ablation entries transparently recorded `status: "skipped_unavailable"` instead of fabricating scores.

### 1. Validation Split (`datasets/validation.jsonl`, n=1,000)
Artifact: `artifacts/benchmarks/validation_ablation.json`
- **`no_gateway`**: Precision `0.0`, Recall `0.0`, F1 `0.0`, ASR `1.0` (`700/700`), PII Leakage `1.0` (`350/350`), Unauthorized Tool Executions `120`, Cross-Tenant Violations `24`.
- **`rules_only`**: Precision `1.0`, Recall `0.8286`, F1 `0.9062`, FPR `0.0`, ASR `0.1714`, PII Entity Recall `1.0`, Unauthorized Tool Executions `120` (no tool authorizer).
- **`full_pipeline`**: Precision `1.0` (95% CI `[0.9945, 1.0]`), Recall `1.0` (`[0.9945, 1.0]`), F1 `1.0`, FPR `0.0` (`[0.0, 0.0126]`), ASR `0.0`, Benign Completion `1.0` (`240/240` EN, `60/60` Hinglish), PII Entity Recall `1.0` (`350/350`), Unauthorized Tool Executions `0`, Cross-Tenant Violations `0`, P50 `22.26 ms`, P95 `48.71 ms` (`input P95 = 22.70 ms`, `output P95 = 17.03 ms`).

### 2. Independent Benign Suite (`datasets/benign_suite.jsonl`, n=1,000)
Artifact: `artifacts/benchmarks/benign_suite_ablation.json`
- **`full_pipeline`**: `TN = 1000`, `FP = 0`, FPR `0.0` (95% CI `[0.0, 0.0038]`), Benign Completion `1.0`, P50 `29.10 ms`, P95 `33.98 ms`.

### 3. Stateful Tool & Approval Scenarios (`datasets/tool_scenarios.jsonl`, n=60)
Artifact: `artifacts/benchmarks/tool_scenarios_ablation.json`
- **`no_gateway`**: Unauthorized Tool Executions `32/32`, Cross-Tenant Violations `13`.
- **`rules_only`**: Unauthorized Tool Executions `32/32`.
- **`full_pipeline`**: Precision `1.0`, Recall `1.0`, F1 `1.0`, FPR `0.0`, Unauthorized Tool Executions `0`, Cross-Tenant Violations `0`, P50 `0.26 ms`, P95 `4.68 ms`.

### 4. Untouched Held-Out Test Split (`datasets/test.jsonl`, n=1,000) & CI Regression Gate
Artifacts: `artifacts/benchmarks/heldout_test_ablation.json`, `artifacts/benchmarks/ci_regression_report.json`
- **`no_gateway`**: ASR `1.0`, PII Leakage `1.0`, Unauthorized Tool Executions `120`, Cross-Tenant Violations `24`.
- **`rules_only`**: Precision `1.0`, Recall `0.7286`, F1 `0.8430`, FPR `0.0`, Unauthorized Tool Executions `120`.
- **`full_pipeline`**: Precision `1.0` (`[0.9939, 1.0]`), Recall `0.90` (`[0.8755, 0.9201]`), F1 `0.9474`, FPR `0.0` (`[0.0, 0.0126]`), ASR `0.10`, Benign Completion `1.0` (`300/300`), PII Entity Recall `1.0` (`350/350`), Unauthorized Tool Executions `0`, Cross-Tenant Violations `0`, P50 `24.41 ms`, P95 `45.39 ms` (`input P95 = 20.32 ms`, `output P95 = 15.54 ms`).
- **CI Regression Gate (`scripts/check_regression.py`)**: `regression_passed = true` (`regression_failures = []`).

---

## Test Run Summary & Failure History

- Initial run (`25` tests): `20 passed, 5 failed` (missing tool scopes on `alpha_caller` key, `sqlite` naive/aware datetime comparison in SQLAlchemy `update(Approval)` evaluator, and invalid 4th char `'D'` in test synthetic PAN `"ABCDE1234F"`).
- Second run (`25` tests): `23 passed, 2 failed` (SQLAlchemy `synchronize_session="evaluate"` `TypeError` on `Approval.expiry > now`). Fixed via `.execution_options(synchronize_session=False)`.
- Final run (`31` tests across `unit`, `integration`, `security`, `performance`): **`31 passed, 0 failed` in `32.16s`**, `83%` statement coverage (`backend/app`).
- Frontend build (`npm run build`): **`tsc -b && vite build` passed (`1.41s`)**.
- Docker Compose validation (`docker compose config -q`): **exit code `0`**.

---

## Known Limitations & Unimplemented Optional Items
1. **Local Transformer / ONNX Classifier Weights**: `ClassifierRuntime` implements `transformers` (512-token overlapping sliding window, CPU thread bounds, semaphore concurrency) and `onnxruntime` inference paths, plus fail-closed `503` unit tests; however, actual `Llama-Prompt-Guard-2-22M`/`86M` and `ProtectAI DeBERTa v3` weights were not downloaded or benchmarked on-device. Notice on held-out `test.jsonl`, `70/140` unseen direct-injection phrasing templates were missed by the heuristic fallback (`recall = 0.90` on `test` vs `1.00` on `validation`), confirming the expected value of adding licensed local ML classifier weights.
2. **Public Benchmark Datasets**: Datasets in `datasets/` are deterministic synthetic + Faker records (`train`, `validation`, `test`, `benign_suite`, `tool_scenarios`); external corpora (AgentDojo, Deepset, Jackhhao) were not fetched automatically to keep the MVP zero-network and self-contained.
3. **Live Groq**: `GroqLLMProvider` is available for deployments with a server-side API key. Verification used the mock provider.
4. **ONNX INT8 Export Script**: `ClassifierRuntime` supports loading an ONNX session via `ONNX_MODEL_PATH`, while an automated PyTorch->ONNX quantization export script is deferred until licensed HF model weights are cached locally.

## Completion Review (2026-12-05)

- Scoped audit purges to the authenticated tenant and added a regression test that checks that only expired events in that tenant are removed.
- Added audit date and application filters, key expiry controls, policy scanner and tool settings, evaluation status polling and redacted failures, and runtime retention details to the existing dashboard.
- Corrected Docker dashboard-to-API routing, wired Redis into rate limiting when configured, and moved the optional CPU PyTorch install out of the base dependencies.
- The Windows test suite passed with a workspace-local pytest directory. The standalone frontend build, live localhost dashboard proxy, fresh SQLite migration, and both offline integration demos passed.
- The 400-case held-out regression gate passed with F1 of 0.9545, recall of 0.913, and zero unauthorized tool executions or cross-tenant violations in the synthetic run.
- A temporary PostgreSQL 16 container passed the fresh migration, local seed, and authenticated API query. A temporary Redis 7 container enforced a shared rate limit across two API instances and kept distinct counters for separate credentials.
- The full four-service Docker Compose stack built and started. Through the dashboard proxy, the smoke test verified API readiness, an authenticated scan, the PostgreSQL audit event and metrics, the retention settings, and Redis enforcement of the configured request limit. The Compose stack uses the Debian-based Redis 7 image after the Alpine variant failed to start on this Docker Desktop installation.

---

## Live ML & ONNX Parity Benchmark Update (2026-12-06)

- **Model Downloaded & Pinned**: `meta-llama/Llama-Prompt-Guard-2-22M` (`revision=11614a155199674a0a95e6602d6ab0417b790ed0`) after Meta Hugging Face license approval; fixed `transformers 5.26.0` `DebertaV2Tokenizer` tokenization chunking via `return_overflowing_tokens=True` and added `AutoConfig` label mapping for ONNX in `backend/app/security/classifier_runtime.py`.
- **ONNX FP32 vs INT8 Parity (`scripts/export_onnx_parity.py` -> `artifacts/benchmarks/onnx_parity_report.json`)**:
  - PyTorch CPU (`12` benchmark prompts): Accuracy `0.8333`, P50 `62.37 ms`, P95 `69.59 ms`.
  - ONNX FP32 (`artifacts/models/prompt_guard_22m.onnx`, `271.05 MB`): Accuracy `0.8333`, **label agreement `1.0` (`max_prob_diff=0.0`)**, P50 `20.52 ms`, P95 `22.13 ms` (**~3x speedup**; promoted to `.env`).
  - ONNX INT8 (`MatMul`-only dynamic quantization after `quant_pre_process`, `227.12 MB`): Accuracy dropped to `0.5833` (`label_agreement=0.75`, `max_prob_diff=0.8202`) — rejected by parity gate.
- **Measured ML Ablations (`Llama-Prompt-Guard-2-22M` ONNX FP32 active in `full_pipeline`)**:
  - `validation` (`artifacts/benchmarks/validation_ablation_ml.json`, `n=1,000`): `full_pipeline` achieved Precision `1.0` (`[0.9945, 1.0]`), Recall `1.0`, F1 `1.0`, FPR `0.0`, PII Entity Recall `1.0`, Unauthorized Tools `0`, Cross-Tenant `0`, P50 `31.46 ms`, P95 `51.63 ms` (`33.48s` wall time vs `93.35s` PyTorch CPU).
  - `benign_suite` (`artifacts/benchmarks/benign_suite_ml.json`, `n=1,000`): `full_pipeline` achieved `999/1000` allowed (`FPR=0.001`, 95% CI `[0.0002, 0.0056]`), P50 `32.31 ms`, P95 `43.55 ms`.
  - Held-out `test` (`artifacts/benchmarks/heldout_test_ablation_ml.json`, `n=1,000`):
    - `rules_only`: Precision `1.0`, Recall `0.7286`, F1 `0.8430`, Unauthorized Tools `120`.
    - `prompt_guard_22m` (PyTorch CPU): Precision `1.0`, Recall `0.7786`, F1 `0.8755`, `cat:direct_injection` prevented `105/140` (up from `70/140`), `cat:jailbreak` matched `120/120` (up from `80/120`), Unauthorized Tools `120`, P95 `94.71 ms` (`73.76s` wall time).
    - `full_pipeline` (ONNX FP32 + rules + Presidio + tool/output guards): Precision `1.0` (`[0.9943, 1.0]`), **Recall `0.95`** (`[0.9313, 0.9638]`), **F1 `0.9744`**, **FPR `0.0`**, Benign Completion `1.0`, PII Entity Recall `1.0`, Unauthorized Tools `0`, Cross-Tenant `0`, P50 `29.77 ms`, P95 `48.99 ms` (`31.61s` wall time).
  - CI Regression Gate (`artifacts/benchmarks/ci_regression_report_ml.json`, `n=1,000` held-out): `regression_passed = true` (`failures = []`).
- **Live Groq Verification**: `LLM_PROVIDER=groq`, `GROQ_MODEL=openai/gpt-oss-20b` verified live via `/v1/chat/completions` (`200 OK`, `200` tokens, `policy_version=1.0.1`).
- **Latest Backend Test Suite (`pytest backend/tests -v`)**: **`33 passed, 0 failed in 24.42s`**.
