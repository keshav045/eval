"""Check authored ResearchLens trace expectations against a fresh GuardAI API over HTTP."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "datasets" / "trace_golden_v1.json"
SOURCES = ["arXiv"]
QUESTION = "How do retrieval methods compare in this controlled benchmark?"
PRIVATE_ERROR = "Private error detail for trace verification only."


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def _guardai_server(workdir: Path):
    env = {
        "APP_ENV": "test", "DATABASE_URL": f"sqlite:///{(workdir / 'guardai.db').as_posix()}",
        "REDIS_URL": "", "PROMPT_CLASSIFIER_BACKEND": "heuristic", "LLM_PROVIDER": "mock",
        "MODEL_ALLOW_REMOTE_DOWNLOAD": "false",
    }
    with patch.dict(os.environ, env):
        from alembic import command
        from alembic.config import Config
        import uvicorn

        from backend.app.database.session import get_engine
        from backend.app.main import create_app

        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("script_location", str(ROOT / "migrations"))
        command.upgrade(config, "head")

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(create_app(), access_log=False, log_level="warning"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 20
                while not server.started and thread.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not server.started:
                    raise RuntimeError("GuardAI did not start for the trace benchmark.")
                yield base_url
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                get_engine().dispose()


async def _researchlens_worker():
    """Use the real worker, cut provider dependencies at the LangGraph update stream."""
    sys.path.insert(0, str(Path.cwd()))
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from backend.models.database import Base
    from backend.models.schemas import Paper, PaperPassage
    from backend.services import research_graph
    from backend.services.pdf_extractor import _chunk_paragraph
    from backend.services.research_workflow import create_research_job, run_research_pipeline

    data = json.loads(FIXTURE.read_text(encoding="utf-8"))

    async def updates(case):
        stats = []
        for row in case["updates"]:
            node = row["node"]
            delta = {key: row[key] for key in ("allowed", "retries", "status") if key in row}
            if "duration_ms" in row:
                stat = {key: row[key] for key in ("duration_ms", "in_count", "out_count")}
                if row.get("stage_warning"):
                    stat["error"] = PRIVATE_ERROR
                stats = [*stats, stat]
                delta["stage_stats"] = stats
            if "paragraphs" in row:
                passages = [
                    PaperPassage(id=f"chunk-{index:02d}", page=2, text=body, paper_id="fixture-paper")
                    for index, body in enumerate(
                        piece for _ in range(row["paragraphs"]) for piece in _chunk_paragraph(data["paragraph"])
                    )
                ]
                paper = Paper(
                    id="fixture-paper", title="Controlled retrieval fixture", authors=[], publicationYear=2026,
                    journalConference="", doi="", source="arXiv", abstract="", passages=passages,
                )
                delta.update(
                    ranked_papers=[paper] if passages else [],
                    passages=[item.model_dump() for item in passages], passages_total=len(passages),
                )
            yield {node: delta}
        if case.get("raise_after_updates"):
            raise RuntimeError(PRIVATE_ERROR)

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    observed = {}
    with Session(engine) as db:
        for case in data["cases"]:
            job = create_research_job(db, QUESTION, "Quick", SOURCES, prefix="trace-gt")
            graph = SimpleNamespace(astream=lambda *_args, **_kwargs: updates(case))
            with patch.object(research_graph, "research_graph", graph):
                await run_research_pipeline(job.id, db)
            observed[case["id"]] = {"job_id": job.id, "job_status": job.status}
    engine.dispose()
    print(json.dumps(observed))


def _check_case(case, job, trace, fixture):
    expected = case["expected"]
    steps = trace["steps"]
    step_positions = {step["id"]: index for index, step in enumerate(steps)}
    chunk_steps = [step for step in steps if step["stage"] == "chunking"]
    samples = [step["metrics"]["chunks"] for step in chunk_steps]
    observed = {
        "job_status": job["job_status"],
        "trace_status": trace["status"],
        "steps": [[step["stage"], step["status"], step["latency_ms"]] for step in steps],
        "chunks": [
            [step_positions.get(step["parent_step_id"]), step["metrics"]["chunk_count"], len(chunks)]
            for step, chunks in zip(chunk_steps, samples)
        ],
    }
    if "retrieval_retries" in expected:
        observed["retrieval_retries"] = next(
            (step["metrics"]["retrieval_retries"] for step in steps if "retrieval_retries" in step["metrics"]), None,
        )
    lengths = fixture["chunk_char_counts"]
    sampled_chunks_match = all(
        chunk == {
            "chunk_id": f"chunk-{index:02d}", "document_id": "fixture-paper",
            "char_count": lengths[index % len(lengths)], "metadata": {"page": 2, "source_kind": "pdf"},
        }
        for rows in samples for index, chunk in enumerate(rows)
    )
    trace_text = json.dumps(trace)
    return {
        "expected": expected,
        "observed": observed,
        "trace_matches_ground_truth": observed == expected,
        "sampled_chunk_fields_match": sampled_chunks_match,
        "project_and_metadata_match": trace["application_id"] == "trace-gt" and trace["source"] == "external"
        and trace["metadata"] == {
            "research_job_id": job["job_id"], "depth": "Quick", "sources": SOURCES,
            "orchestrator": "LangGraph", "research_status": expected["job_status"],
        },
        "fixture_content_absent": all(value not in trace_text for value in (QUESTION, fixture["paragraph"], PRIVATE_ERROR)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--researchlens-root", type=Path, required=True)
    parser.add_argument("--researchlens-python", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    researchlens = args.researchlens_root.resolve()
    default_python = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    python = (args.researchlens_python or researchlens / "venv" / default_python).resolve()
    if not python.is_file() or not (researchlens / "backend/services/guardai_tracing.py").is_file():
        parser.error("Supply the ResearchLens checkout containing the GuardAI integration and its Python environment.")

    from backend.app.database.seed import DEV_SYNTHETIC_KEYS

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cache = ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix="trace-golden-") as directory:
        workdir = Path(directory)
        with _guardai_server(workdir) as base_url, httpx.Client(base_url=base_url, trust_env=False, timeout=15) as api:
            api.headers["Authorization"] = f"Bearer {DEV_SYNTHETIC_KEYS['alpha_admin']['raw']}"
            api.post("/v1/applications", json={"id": "trace-gt", "name": "Trace ground truth"}).raise_for_status()
            key = api.post("/v1/keys", json={
                "application_id": "trace-gt", "user_id": "benchmark-worker", "role": "caller", "scopes": ["traces:write"],
            }).raise_for_status().json()["raw_key"]
            env = dict(os.environ, GUARDAI_BASE_URL=base_url, GUARDAI_API_KEY=key, PYTHONDONTWRITEBYTECODE="1",
                       LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false", USE_LANGGRAPH="true",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SKIP_MODEL_WARMUP="true",
                       PDF_CACHE_DIR=str(workdir / "pdfs"), DATABASE_URL="sqlite:///:memory:")
            worker = subprocess.run(
                [str(python), str(Path(__file__).resolve()), "--researchlens-worker"],
                cwd=researchlens, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180,
            )
            if worker.returncode != 0:
                raise RuntimeError(f"ResearchLens worker exited with code {worker.returncode}.\n{worker.stderr}")
            jobs = json.loads(worker.stdout.splitlines()[-1])
            listing = api.get("/v1/traces", params={"application_id": "trace-gt", "include_steps": "false"})
            rows = listing.raise_for_status().json()
            lookup = {row["metadata"].get("research_job_id"): row["id"] for row in rows["items"]}
            results = []
            beta = {"Authorization": f"Bearer {DEV_SYNTHETIC_KEYS['beta_admin']['raw']}"}
            for case in fixture["cases"]:
                job = jobs[case["id"]]
                if job["job_id"] not in lookup:
                    results.append({"id": case["id"], "passed": False, "error": "Trace missing from project list"})
                    continue
                route = f"/v1/traces/{lookup[job['job_id']]}"
                trace = api.get(route).raise_for_status().json()
                result = _check_case(case, job, trace, fixture)
                result["other_tenant_cannot_read"] = api.get(route, headers=beta).status_code == 404
                passed = all(value for value in result.values() if isinstance(value, bool))
                results.append({"id": case["id"], "passed": passed, **result})

    total_passed = sum(result["passed"] for result in results)
    report = {
        "dataset": fixture["version"], "dataset_sha256": _hash(FIXTURE),
        "researchlens_tracing_sha256": _hash(researchlens / "backend/services/guardai_tracing.py"),
        "researchlens_workflow_sha256": _hash(researchlens / "backend/services/research_workflow.py"),
        "cases_passed": total_passed, "cases_total": len(results), "traces_observed": rows["total"],
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Trace ground truth: {total_passed}/{len(results)} passed, {rows['total']} traces observed.")
    for result in results:
        print(f"  {'PASS' if result['passed'] else 'FAIL'} {result['id']}")
    return int(total_passed != len(results) or rows["total"] != len(results))


if __name__ == "__main__":
    if sys.argv[1:] == ["--researchlens-worker"]:
        logging.disable(logging.CRITICAL)
        asyncio.run(_researchlens_worker())
    else:
        sys.exit(main())
