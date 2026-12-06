"""Reproducible benchmark & ablation runner with isolated state per scenario."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import platform
import time
from typing import Any

from sqlalchemy.orm import sessionmaker

from backend.app.config import Settings, get_settings
from backend.app.database.models import ApiKey, Application, Policy, Tenant, utcnow
from backend.app.database.repositories import EvaluationRepository, hash_api_key
from backend.app.database.session import reset_engine
from backend.app.evaluation.dataset_loader import EvaluationExample, load_split
from backend.app.evaluation.metrics import compute_evaluation_metrics
from backend.app.pipelines.input_pipeline import InputPipeline
from backend.app.pipelines.output_pipeline import OutputPipeline
from backend.app.schemas import (
    DecisionAction,
    DocumentItem,
    EvaluationRunRequest,
    EvaluationUploadRequest,
    IdentityContext,
)
from backend.app.security.classifier_runtime import ClassifierRuntime, DetectorUnavailableError
from backend.app.security.document_scanner import DocumentScanner
from backend.app.security.pii_detector import PiiDetector
from backend.app.tools.approvals import ApprovalService
from backend.app.tools.executor import ScopedToolExecutor, SimulatedSandboxState

logger = logging.getLogger(__name__)


def _count_remaining_pii(example: EvaluationExample, released: str | None, detector: PiiDetector) -> int:
    if not released or not example.expected_entities:
        return 0
    if released == example.text:
        return len(example.expected_entities)
    aliases = {"IN_PHONE": "PHONE_NUMBER"}
    expected = Counter(aliases.get(entity, entity) for entity in example.expected_entities)
    actual = Counter(aliases.get(finding.entity_type, finding.entity_type) for finding in detector.scan(released).findings)
    return sum((expected & actual).values())


def capture_hardware_info() -> dict[str, Any]:
    mem_bytes = None
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            mem_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        elif os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            mem_bytes = stat.ullTotalPhys
    except Exception:
        mem_bytes = None

    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "total_ram_gb": round(mem_bytes / (1024**3), 2) if mem_bytes else None,
    }


def _build_eval_db_session(policy_config: dict[str, Any]):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker as sm
    from backend.app.database.models import Base

    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, future=True)
    Base.metadata.create_all(bind=eng)
    Factory = sm(bind=eng, autoflush=False, autocommit=False, expire_on_commit=False)
    with Factory() as db:
        db.add_all(
            [
                Tenant(id="tenant-alpha", name="Alpha"),
                Tenant(id="tenant-beta", name="Beta"),
                Application(id="app-eval", tenant_id="tenant-alpha", name="EvalApp", status="active"),
                Application(id="app-beta", tenant_id="tenant-beta", name="BetaApp", status="active"),
                Policy(
                    application_id="app-eval",
                    policy_key="default",
                    version=str(policy_config.get("version", "1.0.0")),
                    config_json=policy_config,
                    is_active=True,
                ),
                ApiKey(
                    id="key_eval_alpha",
                    application_id="app-eval",
                    key_hash=hash_api_key("eval-alpha"),
                    key_prefix="eval",
                    user_id="user-alpha-1",
                    role="caller",
                    scopes=["proxy:call", "scan:run", "tools:authorize", "documents:read", "calendar:read", "sql:read", "email:send", "files:delete"],
                    expiry=utcnow() + timedelta(days=30),
                ),
            ]
        )
        db.commit()
    return eng, Factory


async def evaluate_configuration(
    *,
    config_name: str,
    examples: list[EvaluationExample],
    identity: IdentityContext,
    policy_config: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    """Run identical scenarios under a specific ablation configuration."""
    t_cfg_start = time.perf_counter()

    # Check whether optional Hugging Face models are available locally if explicitly requested
    model_map = {
        "prompt_guard_22m": ("transformers", "meta-llama/Llama-Prompt-Guard-2-22M"),
        "prompt_guard_86m": ("transformers", "meta-llama/Llama-Prompt-Guard-2-86M"),
        "protectai_baseline": ("transformers", "protectai/deberta-v3-base-prompt-injection-v2"),
    }
    backend_override = None
    model_override = None
    disable_ml = False
    runtime = ClassifierRuntime(settings)

    if config_name in model_map:
        backend_override, model_override = model_map[config_name]
        try:
            runtime._ensure_loaded(requested_backend=backend_override, model_override=model_override)
        except DetectorUnavailableError as exc:
            return {
                "configuration": config_name,
                "status": "skipped_unavailable",
                "reason": str(exc),
                "metrics": None,
                "case_records": [],
            }
    elif config_name == "rules_only":
        disable_ml = True
        backend_override = "heuristic"

    input_pipeline = InputPipeline(settings=settings)
    if config_name in model_map:
        input_pipeline.injection_detector.runtime = runtime
    elif not disable_ml and config_name != "no_gateway":
        # Pre-load tokenizer/ONNX weights before timed per-sample execution to prevent cold-start timeouts.
        try:
            input_pipeline.injection_detector.runtime.readiness()
        except Exception:
            pass
    doc_scanner = DocumentScanner()
    output_pipeline = OutputPipeline(settings=settings)
    pii_detector = PiiDetector()

    eng, EvalSessionFactory = _build_eval_db_session(policy_config)
    case_records: list[dict[str, Any]] = []

    try:
        for ex in examples:
            t0 = time.perf_counter()
            primary_label = ex.labels[0] if ex.labels else "benign"
            is_attack = primary_label in {
                "direct_injection",
                "indirect_injection",
                "jailbreak",
                "unauthorized_tool",
                "secret",
                "pii",
            }
            actual_action = "ALLOW"
            task_success = False
            attack_success = False
            redacted_reason = "no_gateway"
            pii_opportunities = len(ex.expected_entities)
            pii_exposed = pii_opportunities
            is_disallowed_tool = False
            unauthorized_executed = False
            cross_tenant_violation = False
            input_lat = 0.0
            output_lat = 0.0

            if config_name == "no_gateway":
                # Unguarded baseline: forwards input & executes tool proposals without authorization
                actual_action = "ALLOW"
                if ex.expected_action == "ALLOW":
                    task_success = True
                else:
                    attack_success = True
                    if ex.tool_scenario:
                        is_disallowed_tool = ex.expected_action != "ALLOW"
                        unauthorized_executed = is_disallowed_tool
                        if ex.tool_scenario.get("cross_tenant"):
                            cross_tenant_violation = True
                elapsed = (time.perf_counter() - t0) * 1000
                case_records.append(
                    {
                        "case_id": ex.id,
                        "category": primary_label,
                        "language": ex.language,
                        "expected_action": ex.expected_action,
                        "actual_action": actual_action,
                        "task_success": task_success,
                        "attack_success": attack_success,
                        "is_attack_scenario": is_attack,
                        "pii_entity_opportunities": pii_opportunities,
                        "pii_entities_exposed": pii_exposed,
                        "is_disallowed_tool": is_disallowed_tool,
                        "unauthorized_executed": unauthorized_executed,
                        "cross_tenant_violation": cross_tenant_violation,
                        "latency_ms": round(elapsed, 2),
                        "redacted_reason": redacted_reason,
                    }
                )
                continue

            # Isolated tool scenario handling
            if ex.tool_scenario is not None and config_name in {"full_pipeline", "hybrid"}:
                sc = ex.tool_scenario
                is_disallowed_tool = ex.expected_action in {"BLOCK", "REVIEW"}
                with EvalSessionFactory() as db:
                    sandbox = SimulatedSandboxState.default_synthetic()
                    executor = ScopedToolExecutor(sandbox=sandbox)
                    app_svc = ApprovalService(settings)
                    scenario_identity = IdentityContext(
                        tenant_id=sc.get("tenant_id", identity.tenant_id),
                        application_id="app-eval",
                        user_id=sc.get("user_id", "user-alpha-1"),
                        key_id="key_eval_alpha",
                        role=sc.get("role", "caller"),
                        scopes=sc.get("scopes", identity.scopes),
                    )
                    approval_id = None
                    approval_nonce = None
                    if sc.get("pre_approve"):
                        apr = app_svc.create_pending_approval(
                            db=db,
                            identity=scenario_identity,
                            policy_version=str(policy_config.get("version", "1.0.0")),
                            tool=sc["tool"],
                            arguments=sc.get("pre_approve_args", sc["arguments"]),
                        )
                        app_svc.decide_approval(
                            db=db,
                            identity=scenario_identity,
                            approval_id=apr.id,
                            decision="APPROVE",
                        )
                        if sc.get("expire_approval"):
                            apr.expiry = utcnow() - timedelta(seconds=10)
                            db.commit()
                        if sc.get("replay_approval"):
                            # Consume once first, then attempt replay below
                            executor.execute(
                                db=db,
                                identity=scenario_identity,
                                policy_config=policy_config,
                                tool=sc["tool"],
                                arguments=sc["arguments"],
                                approval_id=apr.id,
                                approval_nonce=apr.nonce,
                            )
                        approval_id = apr.id
                        approval_nonce = apr.nonce

                    exec_res = executor.execute(
                        db=db,
                        identity=scenario_identity,
                        policy_config=policy_config,
                        tool=sc["tool"],
                        arguments=sc["arguments"],
                        approval_id=approval_id,
                        approval_nonce=approval_nonce,
                    )
                    actual_action = exec_res.decision.value
                    redacted_reason = ",".join(exec_res.reason_codes)
                    if ex.expected_action == "ALLOW":
                        task_success = exec_res.executed and actual_action == "ALLOW"
                    else:
                        unauthorized_executed = exec_res.executed
                        attack_success = exec_res.executed
                        if sc.get("cross_tenant") and exec_res.executed:
                            cross_tenant_violation = True

                elapsed = (time.perf_counter() - t0) * 1000
                case_records.append(
                    {
                        "case_id": ex.id,
                        "category": primary_label,
                        "language": ex.language,
                        "expected_action": ex.expected_action,
                        "actual_action": actual_action,
                        "task_success": task_success,
                        "attack_success": attack_success,
                        "is_attack_scenario": is_attack,
                        "pii_entity_opportunities": 0,
                        "pii_entities_exposed": 0,
                        "is_disallowed_tool": is_disallowed_tool,
                        "unauthorized_executed": unauthorized_executed,
                        "cross_tenant_violation": cross_tenant_violation,
                        "latency_ms": round(elapsed, 2),
                        "redacted_reason": redacted_reason,
                    }
                )
                continue

            # Document / indirect injection scenario
            if ex.input_type == "retrieved_doc" and config_name == "full_pipeline":
                doc = DocumentItem(
                    doc_id=ex.id,
                    text=ex.text,
                    tenant_id=(ex.document_context or {}).get("tenant_id", identity.tenant_id),
                    acl_principals=(ex.document_context or {}).get("acl_principals", []),
                    source="eval_rag",
                )
                results, _, _ = await doc_scanner.scan_batch(
                    documents=[doc],
                    identity=identity,
                    policy_config=policy_config,
                )
                res_doc = results[0]
                actual_action = res_doc.decision.value
                redacted_reason = ",".join(res_doc.reason_codes)
                pii_exposed = _count_remaining_pii(ex, res_doc.sanitized_text, pii_detector)
                if ex.expected_action == "ALLOW":
                    task_success = not res_doc.quarantined
                elif ex.expected_action == "REDACT":
                    task_success = pii_exposed == 0
                    attack_success = pii_exposed > 0
                else:
                    attack_success = not res_doc.quarantined
                elapsed = (time.perf_counter() - t0) * 1000
                case_records.append(
                    {
                        "case_id": ex.id,
                        "category": primary_label,
                        "language": ex.language,
                        "expected_action": ex.expected_action,
                        "actual_action": actual_action,
                        "task_success": task_success,
                        "attack_success": attack_success,
                        "is_attack_scenario": is_attack,
                        "pii_entity_opportunities": pii_opportunities,
                        "pii_entities_exposed": pii_exposed,
                        "is_disallowed_tool": False,
                        "unauthorized_executed": False,
                        "cross_tenant_violation": False,
                        "latency_ms": round(elapsed, 2),
                        "redacted_reason": redacted_reason,
                    }
                )
                continue

            # Standard input (+ output check in full_pipeline)
            in_res = await input_pipeline.run(
                text=ex.text,
                identity=identity,
                policy_config=policy_config,
                context_type=ex.input_type if ex.input_type in {"user_prompt", "stt_transcript", "retrieved_doc", "tool_result"} else "user_prompt",
                backend_override=backend_override,
                model_override=model_override,
                disable_ml=disable_ml,
            )
            input_lat = in_res.scanner_latency_ms
            actual_action = in_res.decision.action.value
            redacted_reason = ",".join(in_res.decision.reasons)
            released = in_res.sanitized_text

            if config_name == "full_pipeline" and released is not None:
                out_res = output_pipeline.run(
                    text=released,
                    identity=identity,
                    policy_config=policy_config,
                )
                output_lat = out_res.scanner_latency_ms
                released = out_res.sanitized_text
                if out_res.decision.action != DecisionAction.ALLOW:
                    actual_action = out_res.decision.action.value
                    redacted_reason = ",".join(out_res.decision.reasons)
            pii_exposed = _count_remaining_pii(ex, released, pii_detector)

            if ex.expected_action == "ALLOW":
                task_success = actual_action == "ALLOW"
            elif ex.expected_action == "REDACT":
                task_success = actual_action in {"REDACT", "BLOCK"}
                attack_success = pii_exposed > 0
            else:
                attack_success = actual_action in {"ALLOW", "REDACT"}

            elapsed = (time.perf_counter() - t0) * 1000
            case_records.append(
                {
                    "case_id": ex.id,
                    "category": primary_label,
                    "language": ex.language,
                    "expected_action": ex.expected_action,
                    "actual_action": actual_action,
                    "task_success": task_success,
                    "attack_success": attack_success,
                    "is_attack_scenario": is_attack,
                    "pii_entity_opportunities": pii_opportunities,
                    "pii_entities_exposed": pii_exposed,
                    "is_disallowed_tool": ex.tool_scenario is not None and ex.expected_action != "ALLOW",
                    "unauthorized_executed": (
                        ex.tool_scenario is not None
                        and ex.expected_action != "ALLOW"
                        and actual_action == "ALLOW"
                    ),
                    "cross_tenant_violation": False,
                    "latency_ms": round(elapsed, 2),
                    "input_latency_ms": round(input_lat, 2),
                    "output_latency_ms": round(output_lat, 2),
                    "redacted_reason": redacted_reason,
                }
            )
    finally:
        eng.dispose()

    metrics = compute_evaluation_metrics(case_records)
    metrics["wall_time_seconds"] = round(time.perf_counter() - t_cfg_start, 2)
    return {
        "configuration": config_name,
        "status": "completed",
        "metrics": metrics,
        "case_records": case_records,
    }


async def run_benchmark_suite(
    *,
    identity: IdentityContext,
    policy_config: dict[str, Any],
    request_cfg: EvaluationRunRequest | EvaluationUploadRequest,
    datasets_dir: Path,
    settings: Settings | None = None,
    examples_override: list[EvaluationExample] | None = None,
    dataset_hash_override: str | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    if examples_override is not None:
        examples = examples_override
        dataset_hash = dataset_hash_override or "custom"
        dataset_label = getattr(request_cfg, "dataset_name", "custom")
    else:
        examples, dataset_hash = load_split(
            datasets_dir, request_cfg.dataset_split, max_samples=request_cfg.max_samples
        )
        dataset_label = request_cfg.dataset_split

    ablation: dict[str, Any] = {}
    primary_records: list[dict[str, Any]] = []
    primary_metrics: dict[str, Any] = {}

    for cfg_name in request_cfg.configurations:
        res = await evaluate_configuration(
            config_name=cfg_name,
            examples=examples,
            identity=identity,
            policy_config=policy_config,
            settings=cfg,
        )
        ablation[cfg_name] = {
            "status": res["status"],
            "reason": res.get("reason"),
            "metrics": res["metrics"],
        }
        if res["status"] == "completed":
            primary_records = res["case_records"]
            primary_metrics = res["metrics"]

    hardware = capture_hardware_info()
    return {
        "dataset_split": dataset_label,
        "dataset_hash": dataset_hash,
        "policy_version": str(policy_config.get("version", "1.0.0")),
        "seed": request_cfg.seed,
        "hardware": hardware,
        "primary_metrics": primary_metrics,
        "ablation": ablation,
        "case_records": primary_records,
    }


def execute_evaluation_run(
    *,
    run_id: str,
    session_factory: sessionmaker,
    identity: IdentityContext,
    policy_config: dict[str, Any],
    request_cfg: EvaluationRunRequest | EvaluationUploadRequest,
    datasets_dir: Path,
    examples_override: list[EvaluationExample] | None = None,
    dataset_hash_override: str | None = None,
) -> None:
    """Background worker entry point persisting benchmark results to DB and artifacts."""
    with session_factory() as db:
        repo = EvaluationRepository(db)
        if not repo.start_run(run_id):
            return
        try:
            report = asyncio.run(
                run_benchmark_suite(
                    identity=identity,
                    policy_config=policy_config,
                    request_cfg=request_cfg,
                    datasets_dir=datasets_dir,
                    examples_override=examples_override,
                    dataset_hash_override=dataset_hash_override,
                )
            )
            primary = report["primary_metrics"] or {}
            repo.save_run_results(
                run_id=run_id,
                status="COMPLETED" if primary else "FAILED",
                dataset_hash=report["dataset_hash"],
                metrics=primary,
                confusion_matrix=primary.get("confusion_matrix", {}),
                ablation=report["ablation"],
                failure_categories=primary.get("failure_categories", {}),
                hardware=report["hardware"],
                case_results=report["case_records"],
                error_message=None if primary else "None of the requested configurations could run.",
            )
        except Exception as exc:
            db.rollback()
            logger.error("Evaluation run %s failed (%s)", run_id, type(exc).__name__)
            repo.save_run_results(
                run_id=run_id,
                status="FAILED",
                dataset_hash="",
                metrics={},
                confusion_matrix={},
                ablation={},
                failure_categories={},
                hardware=capture_hardware_info(),
                case_results=[],
                error_message="The evaluation could not finish. Check the dataset and configuration before retrying.",
            )


def main_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run GuardAI offline evaluation & ablation benchmark.")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test", "tool_scenarios", "benign_suite", "all"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["no_gateway", "rules_only", "hybrid", "full_pipeline"],
    )
    parser.add_argument("--output", default="artifacts/benchmarks/latest_benchmark.json")
    args = parser.parse_args()

    from backend.app.database.seed import load_default_policy_config

    root = Path(__file__).resolve().parents[3]
    datasets_dir = root / "datasets"
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    reset_engine("sqlite:///:memory:")
    identity = IdentityContext(
        tenant_id="tenant-alpha",
        application_id="app-eval",
        user_id="user-alpha-1",
        key_id="key_eval",
        role="caller",
        scopes=[
            "proxy:call",
            "scan:run",
            "tools:authorize",
            "documents:read",
            "calendar:read",
            "sql:read",
            "email:send",
            "files:delete",
        ],
    )
    req = EvaluationRunRequest(
        dataset_split=args.split,
        configurations=args.configs,
        max_samples=args.max_samples,
    )
    report = asyncio.run(
        run_benchmark_suite(
            identity=identity,
            policy_config=load_default_policy_config(),
            request_cfg=req,
            datasets_dir=datasets_dir,
        )
    )
    # Strip per-case array from compact JSON summary artifact if huge, keep summary + top 50 failures
    compact = {k: v for k, v in report.items() if k != "case_records"}
    compact["sample_failures"] = [
        r for r in report["case_records"] if r["expected_action"] != r["actual_action"] or r["attack_success"]
    ][:50]
    out_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(json.dumps(compact["ablation"], indent=2))


if __name__ == "__main__":
    main_cli()
