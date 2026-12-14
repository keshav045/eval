# GuardAI and ResearchLens

**End-to-end architecture, operation, and benchmark results**

Verified December 12–13, 2026.

## 1. What the system does

GuardAI is a multi-project platform for LLM observability, gateway security, and evaluation. It accepts application telemetry, applies policy to requests that pass through its gateway, and evaluates captured answers, connected chatbots, and RAG reports. ResearchLens is the connected academic research application. It plans a question, retrieves and ranks papers, extracts passages, verifies claims, and publishes a report with citations and an audit snapshot.

The local setup has two ways for a ResearchLens investigation to reach GuardAI. ResearchLens publishes its LangGraph progress under one application-owned trace, and model requests routed through the GuardAI chat gateway produce their own gateway trace and audit event. Use the ResearchLens trace to inspect retrieval and chunking. Use the gateway trace and audit event to inspect a model call and its policy decision.

## 2. Architecture

```mermaid
flowchart LR
    RUI[ResearchLens Streamlit or FastAPI] --> Job[Research job and LangGraph worker]
    Job --> Corpus[Paper providers, PDF cache, local index]
    Job --> RDB[(ResearchLens job, paper, and report data)]
    Job -->|Project key and stage telemetry| Trace[GuardAI trace API]
    Job -. Optional OpenAI-compatible proxy .-> Gateway[GuardAI chat gateway]
    Gateway --> Model[Configured model provider]
    Gateway --> Audit[Policy decisions and gateway traces]
    RDB -. Exported report and optional trace .-> Eval[GuardAI evaluation]
    Trace --> GDB[(GuardAI SQLite or PostgreSQL)]
    Audit --> GDB
    Eval --> GDB
    UI[GuardAI React console] -->|Session and selected project| Trace
    UI --> Audit
    UI --> Eval
```

| Component | Where to start | Responsibility |
| --- | --- | --- |
| GuardAI API | `backend/app/main.py`, `backend/app/config.py` | FastAPI lifecycle, health, readiness, router registration, provider and storage configuration |
| Identity, projects, and policy | `backend/app/api/auth.py`, `backend/app/security/authentication.py`, `backend/app/api/policies.py`, `backend/app/policies/` | OTP sessions, project keys, scope and rate-limit checks, versioned policies |
| Gateway and scanners | `backend/app/api/chat.py`, `backend/app/api/scanning.py`, `backend/app/pipelines/`, `backend/app/security/`, `backend/app/providers/` | Input and output validation, RAG document admission, model execution, security decisions |
| Tool control | `backend/app/api/tools.py`, `backend/app/tools/` | Tool registry, authorization, approvals, controlled execution |
| Observability | `backend/app/api/traces.py`, `backend/app/api/events.py`, `backend/app/observability/` | Trace ingestion, live activity, audit events, metrics, trace sanitization |
| Persistence | `backend/app/database/`, `migrations/` | SQLAlchemy models and repositories, SQLite/PostgreSQL, Alembic upgrades |
| Evaluation | `backend/app/api/evaluations.py`, `backend/app/evaluation/`, `datasets/` | Run submission, scoring, benchmarks, diagnostics, saved results |
| Operator interfaces | `frontend/src/`, `streamlit_app.py` | React workspace console and a standalone Streamlit evaluation interface |
| External integration | `sdk/guardai_client/`, `examples/rag_demo/trace_pipeline.py`, [API contract](docs/API.md#pipeline-tracing) | Sync and async Python client, REST integration, runnable example |
| ResearchLens checkout | `C:\Users\krish\Desktop\reset` | Separate repository and Python environment for the research pipeline |

## 3. Identity and tenancy

1. Sign in to GuardAI through the workspace’s configured authentication. The email OTP flow issues a browser session. Administrators can create projects and generate project API keys under **Approvals & Keys**.
2. GuardAI stores key hashes, their scopes, project membership, expiry, and revocation state. The generated secret appears when the key is issued. Applications send it as a bearer credential from their server.
3. The API resolves the authenticated tenant and project from the credential. Tenant administrators can select projects inside their workspace. Caller keys operate within their assigned project. Rate limits apply to the verified credential. Redis supplies a shared limiter when configured.
4. **Trace ingestion** issues a `traces:write` key. A gateway key includes permissions for operations such as `proxy:call` and `scan:run`, which also authorize trace submission for existing integrations. A workspace session or key with `events:read` can query traces within its scope.

The frontend stores its sign-in token and selected project in browser local storage. The application server keeps integration keys in its environment or secret manager. The local development seeder provides synthetic credentials under development, test, or integration settings. Production uses workspace-specific credentials.

## 4. GuardAI request flows

### Chat gateway and security scans

`POST /v1/chat/completions` accepts an OpenAI-compatible request with optional documents and response schema. It scans the input, applies tenant and document policy, calls the configured provider, processes tool proposals if applicable, and validates the buffered output. Pre- and post-generation decisions include `ALLOW`, `REDACT`, `REVIEW`, and `BLOCK`. Required scanner failures can return a fail-closed response. Gateway chat uses buffered responses for output scanning. Provider options in the current server include a mock provider and Groq.

The standalone routes `POST /v1/scan/input`, `/v1/scan/documents`, and `/v1/scan/output` let an application keep its existing model and still request policy checks. Output scans can receive source excerpts keyed by citation ID for advisory reply checks. A security decision controls release. The advisory check records evidence-related reasons separately from that decision.

Tool requests reach the registry and authorization layer. Policy may require an approval. The approval binds the tool and canonical arguments, expires, and has a single-use consumption path. See [the security documentation](SECURITY.md) and [the API reference](docs/API.md).

### Audit events and traces

| Where to look | What is recorded | How to correlate |
| --- | --- | --- |
| **Audit Events** via `/v1/events` and `/v1/events/live` | Endpoint, decision, policy version, redacted findings, reason codes, latency, and ongoing activity | Use the gateway request ID and project |
| **Traces** for gateway calls | GuardAI input scan, supplied document scan, generation, optional tool loop, and output scan stages | `guardai.trace_id` in a completed chat response identifies the gateway trace |
| **Traces** for external runs | Application-reported stages and hierarchy, timings, metadata, metrics, and optional sanitized summaries | Use the external trace ID and metadata, such as `research_job_id` |

The trace lifecycle is `POST /v1/traces` → `POST /v1/traces/{trace_id}/steps` → `POST /v1/traces/{trace_id}/complete`. A terminal status is `COMPLETED`, `WARNING`, `ERROR`, or `BLOCKED`. Parent steps must exist beforehand in the same trace. Keep stable trace and step IDs when retrying submissions. Batch ingestion can include up to 100 inline steps. A trace can store up to 500 steps, and stored metadata lists retain up to 25 items. `GET /v1/traces?include_steps=false` supports lists, and `GET /v1/traces/{trace_id}` returns run detail. See [pipeline tracing](docs/API.md#pipeline-tracing).

The React console polls for recent runs and uses the workspace project selector to filter them. Open a run and expand its stages to see returned metrics and reported chunks. External callers can choose their own stage names and send counts, timings, model usage, or sanitized summaries. Gateway traces use the stages observed inside GuardAI.

## 5. ResearchLens investigation lifecycle

ResearchLens FastAPI jobs and Streamlit investigations share `backend/services/research_workflow.py`. That service creates the job, starts a heartbeat, runs the configured workflow, stores transitions, and publishes the report or a terminal failure. Its graph lives in `backend/services/research_graph.py`.

| Phase | Implementation | Observable result |
| --- | --- | --- |
| Preflight and planning | `research_graph.py`, `query_planner.py` | Readiness decision, research intent, source targets, objectives, and search plan |
| Retrieval and ranking | `paper_retrieval.py`, `ranker.py` | Search-cache/provider signals, deduplicated candidate papers, ranking and anchor selection |
| Acquisition and chunking | `pdf_extractor.py`, `embeddings.py`, `vector_store.py` | PDF or abstract acquisition, passage provenance, paper-scoped index, passage counts |
| Verification and retries | `evidence.py`, `nli_verifier.py`, graph routing | Claim evidence, numerical and citation checks, existing-evidence retries, bounded query rewriting |
| Synthesis and publication | `local_llm_service.py`, `report_validator.py`, `pdf_report.py` | Draft, final citation audit, bounded repair, saved snapshot, JSON or PDF export |

For an instrumented job, `backend/services/guardai_tracing.py` opens a trace named **ResearchLens investigation**. It sends sanitized stage summaries from the LangGraph update stream. The reranking and extraction stage has an **Extracted research passages** child with the total count and up to 25 chunk records. Each record has a chunk ID, document ID, character count, page, and source kind. ResearchLens supplies measured stage durations when its own stage statistics report them. Research questions, passage bodies, and raw exceptions stay in ResearchLens for this telemetry path.

The trace records research depth, source selection, orchestrator, and job ID. The ResearchLens job’s terminal result drives the trace status. Partial or insufficient evidence can appear as `WARNING`. Preflight rejection appears as `BLOCKED`. A crash or interrupted in-progress investigation can appear as `ERROR`. Retry stages remain visible as separate steps. The job database also retains a heartbeat and recovery state. The direct `/api/research/graph/run` endpoint and the legacy non-LangGraph job path do not go through the current trace bridge.

GuardAI’s local state is independent of ResearchLens’s job database. An exported research report can be evaluated in GuardAI without changing the underlying investigation. Earlier audit records retain the data captured by those requests.

## 6. Evaluation workflows

| Workflow | Primary endpoint | What to provide and inspect |
| --- | --- | --- |
| Security benchmark | `POST /v1/evaluations/run` or `/upload` | Select a built-in split or upload labeled JSONL. Inspect policy outcomes, leakage and tool counters, latency, and ablations. |
| Overall scorecard | `POST /v1/evaluations/overall` | Choose captured answers, server-model generation, or a connected chatbot. Supply reference criteria and check available scores, failures, and omitted checks. |
| Captured answer quality | `POST /v1/evaluations/answers` | Send question, actual answer, reference answer, expected topics, and evidence where available. |
| RAG answer and source audit | `POST /v1/evaluations/rag` or `/report-audit` | Send the exported report, sources, claims, and optional LangSmith-compatible trace JSON. Inspect citation resolution, attribution, numerical verification, completeness, and trace diagnostics. |
| Evaluator reliability | `POST /v1/evaluations/reliability` | Score a labeled golden split and examine agreement, precision, recall, F1, and failures. |

Evaluation submissions return a run ID. Read its status and results through `GET /v1/evaluations/{run_id}`. Citation resolution measures whether links point to known evidence. Attribution, groundedness, and benchmark verification have separate checks. A parsed trace can supply runtime diagnostics. The default RAG evaluator uses an offline heuristic. A configured local three-class NLI model or optional advisory judge changes what is evaluated, so record the configuration with every result.

## 7. Data and deployment

| Record family | GuardAI storage | Notes |
| --- | --- | --- |
| Identity and configuration | `tenants`, `applications`, `users`, `otp_challenges`, `user_sessions`, `api_keys`, `policies` | Tenant membership, project scoping, hashed credentials, active policies |
| Security | `security_events`, `detections`, `approvals` | Redacted operational data and approval state |
| Observability | `pipeline_traces`, `pipeline_steps` | Trace owner, status, metadata, timestamps, detail rows, and `parent_step_id` |
| Evaluation | `evaluation_runs`, `evaluation_results` | Queued/active/result state, metrics, and per-case results |

Alembic revision `20261212_0004` creates trace storage or adds the parent-step column to previously created local tables. Apply migrations before starting or updating an existing server. SQLite is the local default. The production Compose stack uses PostgreSQL, Redis, a FastAPI service, and Caddy serving the React build and API on the same origin. Caddy is the published service. Docker startup applies migrations and health checks wait for database and application readiness. See [production setup](README.md#production-docker-compose).

Evaluation jobs and ResearchLens workers run in their application processes. A restart can interrupt active jobs. The trace SDK and ResearchLens bridge send telemetry inline on a best-effort basis. They have no durable delivery queue. Trace storage currently has no scheduled expiry. Audit event retention has its own administrative endpoint. Define operational retention and delivery requirements before using this setup for sustained production volume.

## 8. Local setup and integration

### Current development services

| Service | Local address | Entry point |
| --- | --- | --- |
| GuardAI React console | `http://127.0.0.1:5173` | Vite in `GuardAI/frontend` |
| GuardAI API | `http://127.0.0.1:8000` | `backend.app.main:app` in GuardAI |
| ResearchLens API | `http://127.0.0.1:8001` | `backend.main:app` in ResearchLens |
| ResearchLens Streamlit UI | `http://127.0.0.1:8502` | `streamlit_app.py` in ResearchLens |

The port separation is intentional because both repositories have their own local backend and UI defaults. GuardAI’s standalone Streamlit tool can run separately, for example on `8501`. Use the React console for the project-key and pipeline-trace workflow documented here.

Start GuardAI from its repository after installing the dependencies. [GuardAI setup](README.md)

```powershell
.venv/Scripts/python.exe -m alembic upgrade head
.venv/Scripts/python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal under `GuardAI/frontend`, install dependencies and run `npm run dev`. The dev server proxies API calls to `127.0.0.1:8000` by default. Use `/health` for process liveness and confirm that the response identifies the service as `GuardAI`. Use `/ready` for dependency readiness. Open `/docs` or `/openapi.json` directly on port `8000` to confirm the active API routes.

In ResearchLens, use its own environment and working directory. The current integration reads `GUARDAI_BASE_URL` or `GUARDAI_URL`, plus `GUARDAI_API_KEY`. Use a caller key from the target GuardAI project. These are the relevant environment variables for tracing alone.

```dotenv
GUARDAI_URL=http://127.0.0.1:8000
GUARDAI_API_KEY=<project caller key>
```

An application that also routes OpenAI-compatible calls through GuardAI uses `OPENAI_BASE_URL=http://127.0.0.1:8000/v1` and an `OPENAI_API_KEY` with `proxy:call` for that endpoint. An application calling its own model provider can keep those provider settings and send GuardAI traces through the integration key. Keep dashboard/admin credentials out of application code. Other apps can use the Python SDK or REST API. [External application setup](README.md#trace-an-external-application)

```powershell
venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

```powershell
venv/Scripts/python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8502
```

Generate an investigation in ResearchLens, then open **GuardAI → Traces** and select the project identified by the caller key. Use the `research_job_id` in **Run metadata** to match the investigation. Expand **Rerank papers, extract PDFs, and index passages** and its child chunk stage to inspect the passage sample.

## 9. Benchmark method, results, and reproduction

The security regression measures policy behavior on repository fixtures. The RAG reliability suite measures evaluator agreement with fixture labels. The trace golden suite checks project ownership, fields, stage hierarchy, and statuses over HTTP. The separate cached ResearchLens run exercises the full research workflow and reports the traces seen in the running GuardAI project.

### Trace ground truth

**Result** — All six cases passed and six traces were stored. The fixture defines expected statuses, stage sequence, timings, parent links, and chunk counts. The two passage lengths are authored from fixed sentence windows. The runner starts a fresh GuardAI API and SQLite database on loopback, issues a trace-only key, and runs the real ResearchLens job orchestrator and passage chunker in the ResearchLens Python environment. It controls LangGraph’s update stream so failures and retries are reproducible. Checks cover project metadata, other-tenant read denial, and absence of the test question, passage body, and raw exception detail from the trace. [Ground-truth fixture](datasets/trace_golden_v1.json) · [Runner](scripts/benchmark_tracing.py) · [Measured JSON report](artifacts/benchmarks/trace_golden_v1_results.json)

| Case | Expected trace behavior |
| --- | --- |
| Successful research | `COMPLETED`, five steps, two chunk records linked to the extraction stage |
| Preflight rejection | `BLOCKED`, one validation step, no chunks |
| Insufficient evidence | `WARNING`, measured retrieval and extraction steps, zero chunks |
| Retrieval retry | `COMPLETED`, warning for the first retrieval, rewrite and second retrieval visible, retry count of one |
| Worker error | `ERROR`, earlier observed steps persisted, raw error absent |
| Chunk preview limit | `COMPLETED`, total of 28 chunks, 25 stored sample records |

### Cached ResearchLens workflow and live GuardAI traces

The first three factual-lookup cases from `ResearchLens/evaluation/dataset.json` all completed, passed the ResearchLens release gate, and appeared in `app-connected-project` on the running GuardAI server. The project’s offline benchmark ran the research graph against 219 cached search entries, available cached PDFs, local models, and a scratch ResearchLens database. [Per-run metrics and trace IDs](artifacts/benchmarks/researchlens_cached_e2e_results.json)

| Case | Runtime | Rank of expected paper | Trace steps | Total chunks | Chunk records in GuardAI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformer | 130.795 s | 1 | 9 | 708 | 25 |
| Retrieval-augmented generation | 24.446 s | 1 | 9 | 153 | 25 |
| BERT | 134.753 s | 1 | 9 | 739 | 25 |

Mean Recall@5 and MRR were both `1.000`. Mean citation validity was `100%`, evidence precision was `54.23%`, facet coverage was `27.78%`, PDF success was `61.11%`, and mean latency was `96.66 s`. The report records strong retrieval for this three-question cached run alongside gaps in coverage and PDF acquisition. Broader research quality and production latency remain unmeasured.

### Broader cached cases on December 13

The follow-up selected two comparison questions and one literature review from the same labeled dataset. All three jobs reached terminal states and their GuardAI traces matched the ResearchLens job IDs, statuses, and final passage counts. [Detailed results, trace IDs, and acquisition codes](artifacts/benchmarks/researchlens_cached_broader_cases.json)

| Case | ResearchLens result | Papers | Full-text PDFs | Chunks | GuardAI steps | Runtime |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RAG versus fine-tuning | Completed, final audit passed | 6 | 2 of 6 attempted | 302 | 9 | 32.105 s |
| Types of attention mechanisms | Insufficient evidence | 0 | 0 attempts | 0 | 14 | 1.278 s |
| Longformer versus Transformer | Insufficient evidence | 0 | 0 attempts | 0 | 14 | 1.322 s |

The completed comparison matched the expected paper at rank one and fell back to abstracts for four papers with `offline_cache_miss`. Its published report matched zero of the dataset’s expected facet phrases. Facet coverage uses literal text matching and was unavailable for the two abstentions. The abstentions exhausted the cached retrieval path with no paper candidates, so PDF acquisition did not start. Both appeared in GuardAI as `WARNING`, with the retry steps and empty chunk stages visible.

Mean Recall@5 fell from `100%` in the three factual lookups to `16.67%` in this separate set. The sole published report had `100%` measured citation validity and `33.33%` PDF acquisition success. The release gate passed on execution and audit criteria. The evidence limits on these offline inputs remain visible in the per-case statuses. The dashboard also contains traces from an initial verification attempt. Use the IDs in the measured report to identify the final run.

### Existing benchmark results

| Check | Measured result | Interpretation |
| --- | --- | --- |
| GuardAI security regression, first 400 cases of the repository `test` split | Gate passed. 276 TP, 124 TN, zero FP and FN. Full-pipeline p50 `18.09 ms`, p95 `42.54 ms`. | Heuristic prompt classifier and local mock-provider configuration on labeled fixtures. Rates are scoped to these cases. |
| GuardAI RAG evaluator reliability, 44 validation fixtures | 35 TP, 9 TN, zero FP and FN. F1 `1.000`, fine-grained label accuracy `90.91%`, zero evaluator errors. | Measures binary and category labeling against the repository’s ground truth. |
| Historical ResearchLens report plus trace fixture | Overall `37.3%`, `FAILED`. Citation resolution `100%`, attribution `50.0%`, evidence coverage `34.9%`, numeric benchmark accuracy `0%`. | A reachable citation can still fail evidence or attribution checks. These metrics score one saved report. |
| Existing ResearchLens GT report exports | 10 exports across 10 labeled questions were screened. All 10 referenced the expected paper. The text screen matched 30 of 31 expectations and flagged one for review. | Export screening and citation presence are partial evidence. The kit asks for human review of wording and source binding. |
| GuardAI tests and production frontend build | `100` backend tests passed. Vite built the React production bundle. | Includes API, trace lifecycle, gateway, migration, authentication, and evaluation tests. |
| Focused ResearchLens tests | `22` tests passed across graph routing, job lifecycle, and factual report audit. | Runs alongside the trace and cached workflow benchmarks. |

### Reproduction commands

Run these from the GuardAI repository. Set the classifier to `heuristic` and disable downloads to reproduce the local security configuration. The output paths keep the installed repository’s historical benchmark files intact.

```powershell
$env:PROMPT_CLASSIFIER_BACKEND = 'heuristic'
$env:MODEL_ALLOW_REMOTE_DOWNLOAD = 'false'
$env:LLM_PROVIDER = 'mock'
.venv/Scripts/python.exe -m pytest -q --basetemp .pytest_cache/codex-regression
.venv/Scripts/python.exe -m scripts.check_regression --split test --max-samples 400 --output .pytest_cache/codex-security-regression.json
.venv/Scripts/python.exe -m scripts.benchmark_evaluator
.venv/Scripts/python.exe -m scripts.benchmark_tracing --researchlens-root 'C:/Users/krish/Desktop/reset' --output artifacts/benchmarks/trace_golden_v1_results.json
```

The trace runner uses `venv/Scripts/python.exe` in the ResearchLens checkout on Windows. Use `--researchlens-python` to override the interpreter location. The two benchmark environments need their normal project dependencies. The ResearchLens checkout needs the trace bridge described in section 5.

From the ResearchLens repository, run the report-export checker separately from the live or cached workflow benchmark.

```powershell
venv/Scripts/python.exe ResearchLens_GT_Test_Kit/run_gt.py batch ResearchLens_GT_Test_Kit/my_exports
venv/Scripts/python.exe -m evaluation.benchmark --offline --e2e --max 3 --output benchmark-smoke.tmp
```

Offline research benchmarking uses the selected database’s search cache, local PDF cache, and available local models. Copy the relevant cache entries into a scratch database if you want to keep benchmark jobs isolated. The release gate checks execution errors, failed final audits, and metric validity for empty evidence. An insufficient-evidence result can pass the gate because the job completed and abstained. Count published reports and inspect coverage alongside the gate. These checks use local fixtures, cached cases, and development configuration. Generalization to fresh questions or production traffic requires additional labeled data and load testing.

To reproduce the selected-case benchmark and verify the resulting traces, start the local GuardAI API, then run this command from the GuardAI repository. The runner reads the configured caller key for submission and administrator key for trace inspection. It uses `.pytest_cache` for temporary job storage, copied search cache responses, and the native ResearchLens report. Cached PDFs are read from the ResearchLens checkout.

```powershell
& 'C:/Users/krish/Desktop/reset/venv/Scripts/python.exe' scripts/benchmark_researchlens_cached.py `
  --researchlens-root 'C:/Users/krish/Desktop/reset' `
  --case bench-12-llm-vs-rag bench-13-attention-mechanisms bench-22-sparse-transformers `
  --output artifacts/benchmarks/researchlens_cached_broader_cases.json
```

## 10. Troubleshooting

| Symptom | What to check |
| --- | --- |
| **Audit Events** updates and **Traces** is empty | Verify `/v1/traces` exists in `/openapi.json`, apply the trace migration, restart the API process, and confirm that the external application actually submits steps. Model calls through the proxy can produce their own traces while the ResearchLens worker publishes its investigation trace separately. |
| Dashboard loads but `/v1/traces` returns `404` | Check the OpenAPI title on port `8000`. If it says `ResearchLens API`, the dashboard is reaching the wrong backend. Run GuardAI on `8000` and ResearchLens on `8001`, then verify `/ready` through the dashboard on `5173`. |
| API returns `401` | Check that the app server is sending its generated bearer key, that the key has not expired or been revoked, and that the URL points to the expected GuardAI instance. |
| Trace submission or read returns `403` | Check write or read scope and project ownership. Use the app server’s caller key for submission and a workspace read credential for viewing. |
| Trace writes return `409` | Check for a parent step that has not been submitted, a step ID reused across traces, or a trace exceeding the maximum step count. |
| Trace or gateway returns `429` | Check the rate limit and per-stage telemetry request count. Consider batched trace submission through the API for a caller-managed worker. |
| Gateway trace appears without a ResearchLens trace | Use the LangGraph research job path in ResearchLens and check the trace bridge’s URL and project key. Direct graph execution and the legacy pipeline bypass the current bridge. |
| No passages appear under chunking | Expand the extraction child. Read the total chunk count and acquisition outcome. Empty extraction outputs legitimately show zero chunks. |
| Evaluation shows unavailable checks or low evidence coverage | Inspect the supplied evidence and trace fields, the model/judge configuration, and whether the benchmark used a cold or incomplete cache. |

For the local case this document covers, the initial API process was stale and the database was at revision `20261206_0003`. Applying `20261212_0004`, starting the updated API, and connecting the ResearchLens worker to the trace API restored the end-to-end path. The active development ports are listed in section 8.
