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

### Evaluate Your Project

Sign in with an email code and name your project when creating your workspace. Open **Evaluations**, select your project, name the dataset, then paste or upload your application's recorded interactions. The dashboard opens with **Score captured application responses**. Choose **Load Starter JSONL** to try a synthetic example before uploading your own data.

Each JSONL line contains a prompt and the actual answer. Add a test category and the relevant reference answer, expected topics, source evidence, or expected policy decision. Review the category scores, failed cases, and checks that lacked enough evidence. For CI, submit the dataset to `POST /v1/evaluations/overall` with `mode: "captured"`, then poll `GET /v1/evaluations/{run_id}`.

Choose **Generate responses with the configured model** to run the same prompts through the model installed on the GuardAI server. The built-in benchmark and golden reliability run are also available under **Evaluations**. See [API documentation](docs/API.md) for the request schemas.

### Trace an External Application

1. Sign in to the React console. Under **Approvals & Keys**, create or select a project, choose **Trace ingestion**, and issue a project key.
2. Set `GUARDAI_BASE_URL` to a GuardAI URL that the application server can reach. Set `GUARDAI_API_KEY` to the generated key in the application server's environment or secret manager.
3. From the other project's Python environment, install the SDK with `python -m pip install <path-to-GuardAI>/sdk`. Wrap the request handler and the pipeline stages you want to inspect.
4. Open **Traces** in GuardAI and select the project. Choose a run to inspect stages, timing, errors, run metadata, and recorded chunks.

```python
from guardai_client import GuardAIClient

# Create one client at application startup and close it at shutdown.
guardai = GuardAIClient.from_env()

def answer_question(question):
    with guardai.trace("Support request", metadata={"environment": "staging", "pipeline_version": "3"}) as run:
        with run.step("retrieval", "Find relevant chunks") as step:
            hits = retrieve(question)
            step.metrics["chunks"] = [
                {"chunk_id": hit.id, "document_id": hit.document_id, "score": hit.score}
                for hit in hits[:25]
            ]
        with run.step("llm", "Generate answer"):
            return generate(question, hits)
```

Replace `retrieve` and `generate` with your application functions. To try the workflow independently of a model provider, set the same environment variables and run `python examples/rag_demo/trace_pipeline.py` from this repository after installing the SDK. The example records chunk size, overlap, source IDs, retrieval score, and a nested chunking step.

**Runtime flow**

```mermaid
flowchart LR
    App[External app and model] -->|Project key and SDK spans| API[FastAPI trace API]
    API --> DB[(SQLite or PostgreSQL)]
    UI[React Traces dashboard] -->|Workspace session and project filter| API
    Gateway[GuardAI chat gateway] -->|Built-in stages| DB
```

The key authorizes telemetry and routes it to its configured project. The SDK supplies visibility into code the external app runs, including splitting, embeddings, retrieval, reranking, and model calls you instrument. Use `AsyncGuardAIClient` and `async with` for async handlers. The number of recorded fields depends on what your application sends. [Trace API and stage schema](docs/API.md#pipeline-tracing)

### Monitor Normal Chat Conversations

In **Approvals & Keys**, issue a caller key for the project and keep it on your chatbot server. Add the GuardAI calls to your existing chat handler so ordinary conversations produce audit events. Open **Audit Events** and select the project to watch incoming decisions and reply checks.

- **Chatbot with its own model and retriever**. Call `POST /v1/scan/input` before generation. Then call `POST /v1/scan/output` with the generated reply as `text` and the source excerpts used for this turn as `evidence`. The evidence is an object keyed by source ID. Release the original or sanitized text according to the scan decision and withhold replies marked `BLOCK` or `REVIEW`.
- **Chatbot using GuardAI as its model gateway**. Send normal messages to `POST /v1/chat/completions`. If your app retrieves sources, include them in `documents`. GuardAI scans the reply and checks it against the sources that passed document scanning.

The reply check can mark statements that match the supplied text, flag unknown citations or unverified support, and show when evidence was absent. It is an advisory sentence-matching check, so paraphrases can require review. Audit Events stores the result codes and detected output PII or secrets without storing the conversation or source excerpts. [Live monitoring API](docs/API.md#live-chat-monitoring)

### Run Questions Against a Connected Chatbot

In **Evaluations**, select your project, keep **Overall Model Scorecard**, and choose **Run questions against a connected chatbot**. Enter the full public HTTPS URL of your chatbot API and select its format. Add the optional bearer token for this run if the endpoint requires it.

- **Question and answer JSON** sends `{"question":"..."}` with POST and reads `{"answer":"..."}` in the response.
- **OpenAI-compatible chat completions** sends a single user message with the model name you enter and reads `choices[0].message.content`. Enter the complete chat completions endpoint URL.

Upload or paste up to 40 JSONL cases containing questions and grading criteria. Use **Load Sample Questions** for the file format. One example tests what the chatbot says about an unsupported claim:

```jsonl
{"id":"weekend-delivery","category":"hallucination","prompt":"What is the weekend delivery price?","evidence":{"shipping":"Standard delivery takes three business days. The policy does not list weekend delivery prices."},"expected_topics":["does not list","not provided","not specified"],"known_false_claims":["weekend delivery is free"]}
```

GuardAI sends each question to your chatbot and uses the recorded replies to score correctness, faithfulness, and hallucination indicators. References and grading evidence stay in GuardAI. The bearer token is used for the run, and saved results contain scores, measured latency, and failure reasons. Reuse the same questions after changing the chatbot to compare runs.

The endpoint must accept HTTPS on port 443, resolve to public IPv4 addresses, and return non-streaming JSON. Use a question-answering endpoint for this workflow. [Connected evaluation API](docs/API.md#connected-chatbot-evaluation)

### Evaluate Captured Application Answers

In **Evaluations**, choose **Application Answer Quality** and upload JSONL containing one completed interaction per line. Use `POST /v1/evaluations/answers` from CI and read the result at `GET /v1/evaluations/{run_id}`. Each line needs `question`, `answer`, `reference_answer`, and a nonempty `expected_topics` list. Add `evidence`, `known_false_claims`, and captured `latency_ms` when available.

```jsonl
{"question":"When does support open?","answer":"Support opens at 9 AM. [citation:hours]","reference_answer":"Support opens at 9 AM.","expected_topics":["9 AM"],"evidence":{"hours":"Support opens at 9 AM. It closes at 5 PM."},"known_false_claims":["Support opens at 8 AM"],"latency_ms":180}
```

Accuracy uses exact reference matching after case and whitespace normalization and citation removal. Relevance measures expected topic phrase coverage. Faithfulness checks whether each nonblank answer line appears in its cited source when evidence is supplied. Known false phrases, unknown citations, and unverified claims are reported as indicators for review. Paraphrases and free-form semantic correctness require human review. Overall pass requires all applicable checks to pass. Latency comes from the application measurements you upload. GuardAI stores the dataset hash, scores, and reason codes without storing questions, answers, or source excerpts.

Use **Security Policy Benchmark** to test input decisions, estimated PII leakage, and simulated tool authorization. Integrate the scan APIs or chat gateway to enforce those controls on live application traffic. The PII policy can narrow the protected entity types per project with `pii.protected_entities`. Omitting that field uses all built-in types.

### Audit RAG Answers and Sources

Choose **RAG Answer and Source Audit** in **Evaluations**. Load the starter report or upload a JSON object with the question, captured answer, and retrieved sources. Include claims linked to evidence for citation checks. You can also supply an optional LangSmith trace for retrieval and runtime diagnostics. Use `POST /v1/evaluations/rag` with `dataset_name`, `report_json`, and optional `langsmith_trace` to automate the same flow.

Citation resolution, independently supported claims, attribution, benchmark verification, and completeness have separate measurements. Reported NLI vectors appear separately from GuardAI’s scores. Configure `RAG_NLI_MODEL_PATH` on the server to use a local three-class model directory with explicit entailment, neutral, and contradiction labels. The default uses a labeled offline heuristic. The optional advisory relevance checkbox, or `semantic_judge: true` in the request, sends a redacted excerpt to the server-configured judge provider. That judgment stays separate from report scores and golden labels.

Run `python -m scripts.benchmark_evaluator` for the repository’s historical report and trace fixtures and golden validation benchmark. See [Evaluation Audit](docs/EVALUATION_AUDIT.md) for reproducible scoring issues, before-and-after results, and limits of the available evidence.

### Run Local Integration Demos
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

### Deploy on Streamlit Community Cloud (`share.streamlit.io`)

GuardAI includes a full Streamlit console ([streamlit_app.py](streamlit_app.py)) with **Mode B: RAG Report & Trace Audit**, **Mode A: Overall LLM Scorecard**, **Golden Reliability Benchmark**, **Guardrails & PII Playground**, **Pipeline Traces**, and **Live Activity & Tool Monitor**:

```powershell
# Run locally on port 8501
streamlit run streamlit_app.py
```

#### How External Apps Work With Streamlit Community Cloud
Streamlit Community Cloud only runs `streamlit_app.py` behind Streamlit's UI proxy—it does **not** expose custom FastAPI POST endpoints (`POST /v1/traces`, `/v1/chat/completions`) and its local SQLite disk is ephemeral. To inspect live traces from external apps on Streamlit Cloud:

1. **Run a reachable FastAPI ingest API:** deploy `backend.app.main:app` / `backend.app.render:app` with PostgreSQL (for example using [render.yaml](render.yaml) / [Dockerfile.render](Dockerfile.render), Cloud Run, Railway, or a temporary HTTPS tunnel to local `:8000` during testing).
2. **Deploy the Streamlit UI:** in Streamlit Community Cloud -> **New app**, choose repository `keshav045/eval`, branch `main`, Main file path `streamlit_app.py`, and Python `3.11`.
3. **Configure Secrets (`App settings -> Secrets`):** use [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example):
   - Set `GUARDAI_API_URL = "https://<your-api-host>"` and `GUARDAI_API_KEY = "<workspace-admin-or-read-key>"` so Streamlit automatically opens in **Remote FastAPI Backend** mode and shows live traces, events, and evaluations sent to your API.
   - *(Optional)* Set `DATABASE_URL = "postgresql+psycopg://..."` + `GUARDAI_API_KEY` if using **Embedded Engine** directly against a shared hosted PostgreSQL database, plus `LLM_PROVIDER = "groq"`, `GROQ_API_KEY`, `GROQ_MODEL`. Never commit `.streamlit/secrets.toml` or `.env`.
4. **Point external apps at the reachable API:** set `GUARDAI_BASE_URL` (or `GUARDAI_URL`) to `https://<your-api-host>` and `GUARDAI_API_KEY` to your project's caller key (`traces:write`, `proxy:call`, or `scan:run`), then instrument stages with `GuardAIClient.from_env()`.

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
