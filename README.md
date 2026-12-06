# GuardAI — LLM Security & Evaluation Gateway

GuardAI is a CPU-first security gateway and reproducible evaluation framework for LLM, RAG, and tool-enabled AI applications. It enforces input scanning, PII/secret protection, tenant-scoped RAG quarantine, deterministic tool authorization with single-use approvals, output validation, redacted audit trails, and measurable benchmark/ablation gates.

> **Important engineering principle:** All performance/target numbers in the design plan are goals, not claims. Every benchmark report records exact measured results, active detector backend/model revision, dataset SHA-256 hash, hardware specs, and limitations.

## Architecture Overview
1. **Gateway & Identity (`FastAPI`)**: Authenticates SHA-256 hashed API keys, derives tenant/app/user/scopes strictly from verified credentials, enforces rate limits (`429`) and schema validation (`422`).
2. **Input Pipeline**: Unicode/encoding normalization -> prompt injection & jailbreak scanning (`ClassifierRuntime` + structural rules) -> Microsoft Presidio + custom India PII recognizers (Verhoeff Aadhaar, PAN, phone) + secret scanning -> deterministic `PolicyEngine` (`ALLOW | REDACT | REVIEW | BLOCK`, fail-closed `503` on detector unavailability).
3. **RAG & Agent Loop**: Tenant/ACL filtering + chunk quarantine (`POST /v1/scan/documents`), deny-by-default tool registry, canonical argument hashing, atomic single-use approvals, and scoped simulated sandbox execution.
4. **Output Pipeline**: Complete-response buffering (streaming disabled in v1), JSON schema validation, secret/canary checks, PII redaction, and XSS/markdown-exfiltration checks.
5. **Evaluation & Dashboard**: 5,000-example split dataset (`train`/`validation`/`test`) + 1,000-example `benign_suite` + stateful `tool_scenarios`, ablation runner (`no_gateway`, `rules_only`, `hybrid`, `full_pipeline`, plus optional HF models when locally available), CI regression gates, and an 8-view React + TypeScript console.

## Quickstart (Windows PowerShell — Offline MVP, ₹0 API Cost)

```powershell
cd GuardAI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
$torchRequirement = (Select-String '^torch==' requirements.txt).Line
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu $torchRequirement
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Run database migrations and start the API server:

```powershell
alembic upgrade head
uvicorn backend.app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

### Synthetic Local Dev Keys (Development/Test Only)
When `APP_ENV=development` or `test`, startup idempotently seeds two synthetic tenants (`tenant-alpha`, `tenant-beta`) and hashed local dev keys:
- Alpha Admin: `ga_dev_alpha_admin_0001`
- Alpha Caller: `ga_dev_alpha_caller_0001`
- Nexus Caller: `ga_dev_nexus_caller_0001`
- Beta Admin: `ga_dev_beta_admin_0001`

### Run Tests & Coverage
```powershell
pytest backend/tests -v
pytest backend/tests --cov=backend/app
```

### Generate Datasets, Run Benchmarks & Regression Gates
```powershell
python -m scripts.generate_datasets
python -m scripts.generate_rag_golden_dataset
python -m backend.app.evaluation.benchmark_runner --split test
python -m scripts.check_regression --split test --max-samples 400
python -m scripts.benchmark_evaluator
```

### Evaluation Modes (Model Quality vs. RAG Pipeline Audit)

GuardAI separates **Mode A (General LLM / Chatbot Evaluation)** from **Mode B (RAG Pipeline & ResearchLens Report Audit)** and **Golden Evaluator Reliability** (`docs/API.md`):

- **Mode A — Overall Model Scorecard (`POST /v1/evaluations/overall`)**: Tests PII protection, security defense, correctness, faithfulness (`INSUFFICIENT_EVIDENCE` when evidence is empty), and false-premise refutation (`live_model` or `captured` with optional `source_model`).
- **Mode B — RAG Pipeline & ResearchLens Audit (`POST /v1/evaluations/rag` or `/report-audit`)**: Ingests ResearchLens JSON exports alongside optional LangSmith trace JSON, building a `Required Dimension x Target Method` coverage matrix, detecting method/benchmark misattribution (`InstructRAG` vs `Self-RAG`, `RAG` vs `CRAG`), running claim-level NLI classification, validating table consistency (`"Not established"` / `"Not extracted"` / author-in-`architectureType`), and diagnosing trace rate limits, zero-gain retries, and stage bottlenecks.
- **Golden Reliability Benchmark (`POST /v1/evaluations/reliability`)**: Scores evaluator Precision, Recall, F1, FPR, FNR, and confusion matrix against `datasets/rag_golden_v1.jsonl` (`validation` vs `calibration` splits).
- Audit & architecture report: [EVALUATION_AUDIT.md](docs/EVALUATION_AUDIT.md) | Endpoint schemas: [API.md](docs/API.md).

### Evaluate Captured Application Answers

In **Evaluations**, choose **Application Answer Quality** and upload JSONL containing one completed interaction per line. Use `POST /v1/evaluations/answers` from CI and read the result at `GET /v1/evaluations/{run_id}`. Each line needs `question`, `answer`, `reference_answer`, and a nonempty `expected_topics` list. Add `evidence`, `known_false_claims`, and captured `latency_ms` when available.

```jsonl
{"question":"When does support open?","answer":"Support opens at 9 AM. [citation:hours]","reference_answer":"Support opens at 9 AM.","expected_topics":["9 AM"],"evidence":{"hours":"Support opens at 9 AM. It closes at 5 PM."},"known_false_claims":["Support opens at 8 AM"],"latency_ms":180}
```

Accuracy uses exact reference matching after case and whitespace normalization and citation removal. Relevance measures expected topic phrase coverage. Faithfulness checks whether each nonblank answer line appears in its cited source when evidence is supplied. Known false phrases, unknown citations, and unverified claims are reported as indicators for review. Paraphrases and free-form semantic correctness require human review. Overall pass requires all applicable checks to pass. Latency comes from the application measurements you upload. GuardAI stores the dataset hash, scores, and reason codes without storing questions, answers, or source excerpts.

Use **Security Policy Benchmark** to test input decisions, estimated PII leakage, and simulated tool authorization. Integrate the scan APIs or chat gateway to enforce those controls on live application traffic. The PII policy can narrow the protected entity types per project with `pii.protected_entities`. Omitting that field uses all built-in types.

### Run End-to-End Integration Demos (ResearchLens & Nexus AI)
```powershell
python -m scripts.run_demo
```

### Compatible OpenAI Python Client

Install the optional client with `python -m pip install openai`.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="ga_dev_alpha_caller_0001",
)
response = client.chat.completions.create(
    model="mock-guardai-v1",
    messages=[{"role": "user", "content": "Explain RAG security controls."}],
)
print(response.choices[0].message.content)
```

### Start React Dashboard (Optional Local Dev)
```powershell
cd frontend
npm ci
npm run dev
```
Open `http://localhost:5173`.

### Integration Deployment (Docker Compose + PostgreSQL + Redis)
```powershell
docker compose up --build
```

Open the dashboard at `http://localhost:5173` and the API docs at `http://localhost:8000/docs`. The Compose demo uses the same synthetic keys as local development. Compose uses Redis to enforce a shared rate limit across API workers. The local setup uses an in-process limiter when `REDIS_URL` is unset.

### Production Docker Compose

The production stack runs the built React dashboard and API at the same HTTPS origin. Caddy is the only service with published ports. PostgreSQL stores workspace data on a named volume. Redis handles authenticated request rate limiting, and the API applies Alembic migrations on startup. The public proxy blocks the legacy workspace registration and Prometheus endpoints.

From the `GuardAI` directory on the Docker host, copy the production environment template. Set `POSTGRES_PASSWORD` to a random 64-character hexadecimal value so it can be used directly in the database URL. Store the value in `.env.production` and keep that file private.

```powershell
Copy-Item .env.production.example .env.production
```

On Linux, use `cp .env.production.example .env.production`. Generate a password with `openssl rand -hex 32` or a password manager that supports hexadecimal output.

- For a local check, keep `GUARDAI_DOMAIN=localhost` and `GUARDAI_BIND_IP=127.0.0.1`. Caddy issues a local certificate for this hostname.
- For a public host, point your domain's DNS to it, set `GUARDAI_DOMAIN` to the hostname without `https://`, and set `GUARDAI_BIND_IP=0.0.0.0` for IPv4. Allow inbound TCP ports 80 and 443 so Caddy can issue and renew the certificate.
- To enable OTP signup, populate the `SMTP_*` settings and set `ALLOW_PUBLIC_REGISTRATION=true`. The first verified login creates that user's workspace. Keep signups disabled until you intend to accept new workspaces.

```powershell
docker compose --env-file .env.production -f docker-compose.production.yml up --build --detach --wait
docker compose --env-file .env.production -f docker-compose.production.yml ps
```

Open `https://<your-domain>` and check `/ready`. For the loopback check with Caddy's local certificate, run `curl -kfsS https://localhost/ready` (use `curl.exe` in Windows PowerShell). The production stack starts with its own database volume. Evaluation jobs still run in the API process, so schedule restarts after active runs finish. The default mock provider and offline classifier configuration keep model API credentials optional.

### Tenant Audit Retention

The Models & Settings page displays the server's default retention period (`AUDIT_RETENTION_DAYS`, 30 by default). A tenant admin can read the setting at `GET /v1/events/retention` and purge expired events for their tenant at `DELETE /v1/events/retention`. The purge accepts an optional `retention_days` query parameter.

For internal Prometheus scraping, set `PROMETHEUS_TOKEN` on the API server and send it as a bearer credential to `/v1/metrics/prometheus`. The production proxy keeps this endpoint private.

## Optional Local Hugging Face Model Weights

After installing the dependencies, GuardAI can run offline with `PROMPT_CLASSIFIER_BACKEND=auto` and `MODEL_ALLOW_REMOTE_DOWNLOAD=false`. GuardAI uses the local heuristic scorer when model weights or PyTorch are unavailable.

For the Transformers backend on Windows or Linux, install the [pinned CPU build of PyTorch](https://download.pytorch.org/whl/cpu/torch/).

```powershell
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

Configure the detector once you have cached the model and accepted its license. Set `PROMPT_MODEL_REVISION` to the revision you cached for repeatable runs.

```env
PROMPT_CLASSIFIER_BACKEND=transformers
PROMPT_MODEL=meta-llama/Llama-Prompt-Guard-2-22M
```
Optional Groq downstream generation (`LLM_PROVIDER=groq`) requires setting `GROQ_API_KEY` in the server `.env` only—never in client UIs.
