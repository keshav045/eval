"""Run selected ResearchLens cases offline and correlate their traces in local GuardAI."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
from urllib.parse import urlsplit
from unittest.mock import patch
from uuid import uuid4

from dotenv import dotenv_values
import httpx


ROOT = Path(__file__).resolve().parents[1]


def _copy_search_cache(researchlens: Path, target: Path) -> int:
    # Copy cached search responses without importing investigations from the live databases.
    with sqlite3.connect(target) as dest:
        dest.execute("""CREATE TABLE search_cache (
            source TEXT, query_key TEXT, response_json TEXT, created_at TIMESTAMP,
            PRIMARY KEY (source, query_key))""")
        for filename in ("researchlens.db", "researchlens_st.db"):
            path = researchlens / filename
            if not path.is_file():
                continue
            with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as source:
                if source.execute("SELECT 1 FROM sqlite_master WHERE name='search_cache'").fetchone():
                    rows = source.execute("SELECT source, query_key, response_json, created_at FROM search_cache")
                    dest.executemany("INSERT OR IGNORE INTO search_cache VALUES (?,?,?,?)", rows)
        return dest.execute("SELECT COUNT(*) FROM search_cache").fetchone()[0]


async def _run_research(researchlens: Path, work: Path, selected: list[dict]):
    from backend.models.database import ResearchJob, engine
    from backend.services import pdf_extractor, research_workflow
    from evaluation.benchmark import run_benchmark, verify_release_gate

    observed = {}
    original_run = research_workflow.run_research_pipeline
    scratch_pdf_path = pdf_extractor._cache_path
    path = work / "selected_questions.json"
    path.write_text(json.dumps(selected), encoding="utf-8")

    async def record_job(job_id, db):
        await original_run(job_id, db)
        job = db.get(ResearchJob, job_id)
        acquisition = job.get_debug().get("acquisition_records") or []
        observed[job.question] = {
            "job_id": job_id, "job_status": job.status, "passages_in_final_snapshot": job.passages_total,
            "pdf_attempts": sum(bool(item.get("attempted_urls")) for item in acquisition),
            "acquisition_statuses": dict(Counter(item.get("status", "unknown") for item in acquisition)),
            "acquisition_error_codes": dict(Counter(item["error_code"] for item in acquisition if item.get("error_code"))),
        }

    def read_url_cache(url):
        target = scratch_pdf_path(url)
        existing = researchlens / "pdf_cache" / target.name
        return existing if existing.is_file() else target

    try:
        with patch.object(research_workflow, "run_research_pipeline", record_job), patch.object(pdf_extractor, "_cache_path", read_url_cache):
            report = await run_benchmark(
                dataset_path=str(path), max_items=len(selected), e2e=True, offline=True,
                output_path=work / "researchlens_report.json",
            )
        return report, verify_release_gate(report), observed
    finally:
        engine.dispose()


def _correlate(api: httpx.Client, application_id: str, job: dict) -> dict:
    rows = api.get("/v1/traces", params={
        "application_id": application_id, "include_steps": "false", "limit": 100,
    }).raise_for_status().json()["items"]
    trace_ids = [row["id"] for row in rows if row.get("metadata", {}).get("research_job_id") == job["job_id"]]
    if len(trace_ids) != 1:
        return {"matched_traces": len(trace_ids), "trace_verified": False}

    trace = api.get(f"/v1/traces/{trace_ids[0]}").raise_for_status().json()
    steps = trace["steps"]
    parents = {step["id"] for step in steps if step["stage"] == "retrieval"}
    chunks = [step for step in steps if step["stage"] == "chunking"]
    status = job["job_status"]
    if status == "failed" and any(step["status"] == "BLOCKED" for step in steps):
        expected_status = "BLOCKED"
    else:
        expected_status = {"completed": "COMPLETED", "failed": "ERROR", "generation_error": "ERROR"}.get(status, "WARNING")
    final_chunk_count = chunks[-1]["metrics"]["chunk_count"] if chunks else 0
    trace_verified = (
        trace["application_id"] == application_id and trace["source"] == "external"
        and trace["metadata"].get("research_status") == status and trace["status"] == expected_status
        and trace["finished_at"] is not None and bool(steps)
        and final_chunk_count == job["passages_in_final_snapshot"]
        and all(step["parent_step_id"] in parents and len(step["metrics"]["chunks"]) == min(25, step["metrics"]["chunk_count"])
                for step in chunks)
    )
    return {
        "trace_id": trace["id"], "trace_status": trace["status"], "trace_verified": trace_verified,
        "stages": [step["stage"] for step in steps], "steps_observed": len(steps),
        "chunk_count": sum(step["metrics"]["chunk_count"] for step in chunks),
        "chunk_records_observed": sum(len(step["metrics"]["chunks"]) for step in chunks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--researchlens-root", type=Path, required=True)
    parser.add_argument("--case", nargs="+", required=True, metavar="ID")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.researchlens_root.resolve()
    output = args.output.resolve()
    source_path = root / "evaluation" / "dataset.json"
    dataset_bytes = source_path.read_bytes()
    dataset = json.loads(dataset_bytes)
    items = dataset["items"] if isinstance(dataset, dict) else dataset
    lookup = {item["id"]: item for item in items}
    if len(set(args.case)) != len(args.case) or any(case not in lookup for case in args.case):
        parser.error("Supply distinct case IDs from ResearchLens evaluation/dataset.json.")
    selected = [lookup[case] for case in args.case]
    if len({item["question"] for item in selected}) != len(selected):
        parser.error("The selected cases must have distinct questions to correlate jobs with results.")

    config = {**dotenv_values(root / ".env"), **os.environ}
    url = config.get("GUARDAI_BASE_URL") or config.get("GUARDAI_URL") or ""
    address = urlsplit(url)
    if address.hostname not in {"127.0.0.1", "localhost", "::1"} or address.scheme not in {"http", "https"}:
        parser.error("Set GUARDAI_BASE_URL or GUARDAI_URL to the loopback GuardAI API.")
    base_url = url.rstrip("/").removesuffix("/v1")
    caller, admin = config.get("GUARDAI_API_KEY"), config.get("GUARDAI_ADMIN_KEY")
    if not caller or not admin:
        parser.error("Configure the project caller and administrator keys in the environment.")

    cache = ROOT / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    headers = {"Authorization": f"Bearer {admin}"}
    with httpx.Client(base_url=base_url, headers=headers, timeout=15, trust_env=False) as api:
        try:
            identity = api.get("/v1/auth/me", headers={"Authorization": f"Bearer {caller}"}).raise_for_status().json()
        except httpx.ConnectError:
            parser.error("Start the local GuardAI API and wait for /health before benchmarking.")
        application_id = identity["application_id"]
        api.get("/v1/traces", params={"application_id": application_id, "limit": 1}).raise_for_status()
        work = cache / f"cached-researchlens-{uuid4().hex[:12]}"
        work.mkdir()
        db_path = work / "researchlens.db"
        cache_entries = _copy_search_cache(root, db_path)
        os.environ.update(
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}", PDF_CACHE_DIR=str(work / "pdf_cache"),
            GUARDAI_BASE_URL=base_url, GUARDAI_API_KEY=caller, USE_LANGGRAPH="true", DISABLE_CACHE="false",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", LANGSMITH_TRACING="false",
            LANGCHAIN_TRACING_V2="false", SKIP_MODEL_WARMUP="true", TORCH_NUM_THREADS="2",
        )
        os.chdir(root)
        sys.path.insert(0, str(root))
        report, release_failures, jobs = asyncio.run(_run_research(root, work, selected))

        rows = []
        for result in report["query_results"]:
            job = jobs.get(result["question"])
            rows.append({
                "id": result["id"], "latency_seconds": result["latency_seconds"], "hit_rank": result["hit_rank"],
                "candidates_found": result["candidates_found"],
                "audit_passed": result["audit_passed"], "pdf_success_rate": result["pdf_success_rate"],
                "facet_coverage": result["facet_coverage"], "citation_validity": result["v2_metrics"].get("citation_validity"),
                **({**job, **_correlate(api, application_id, job)} if job else {"trace_verified": False}),
            })

    trace_passes = sum(row["trace_verified"] for row in rows)
    result = {
        "benchmark": "researchlens-cached-e2e", "offline": True,
        "run_completed_at": report["manifest"]["benchmark_timestamp"],
        "dataset": "ResearchLens/evaluation/dataset.json", "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "case_selection": args.case, "cache_search_entries": cache_entries,
        "guardai_project": application_id, "cases_total": report["queries_evaluated"], "cases_failed": report["queries_failed"],
        "release_gate_passed": not release_failures, "release_gate_failures": release_failures,
        "traces_verified": trace_passes,
        "metrics": {key: report[key] for key in (
            "mean_latency_seconds", "mean_recall_at_5", "mean_mrr", "mean_evidence_precision",
            "mean_facet_coverage", "mean_citation_validity", "mean_pdf_success_rate",
        )},
        "cases": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {trace_passes}/{len(args.case)} traces in GuardAI. Report saved to {output}.")
    return int(bool(release_failures) or trace_passes != len(args.case))


if __name__ == "__main__":
    sys.exit(main())
