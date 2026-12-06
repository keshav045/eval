"""Run benchmark suite on validation/test splits and enforce CI regression gates."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

from backend.app.database.seed import load_default_policy_config
from backend.app.database.session import reset_engine
from backend.app.evaluation.benchmark_runner import run_benchmark_suite
from backend.app.evaluation.regression import RegressionGates, check_regression_gates
from backend.app.schemas import EvaluationRunRequest, IdentityContext


def main() -> int:
    parser = argparse.ArgumentParser(description="GuardAI CI regression gate check")
    parser.add_argument("--split", default="test", choices=["validation", "test", "tool_scenarios", "all"])
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--output", default="artifacts/benchmarks/ci_regression_report.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    datasets_dir = root / "datasets"
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    reset_engine("sqlite:///:memory:")
    identity = IdentityContext(
        tenant_id="tenant-alpha",
        application_id="app-eval",
        user_id="user-alpha-1",
        key_id="key_ci",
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
        configurations=["no_gateway", "rules_only", "full_pipeline"],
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

    metrics = report["primary_metrics"]
    passed, failures = check_regression_gates(metrics, RegressionGates())

    compact = {
        "dataset_split": report["dataset_split"],
        "dataset_hash": report["dataset_hash"],
        "policy_version": report["policy_version"],
        "hardware": report["hardware"],
        "ablation": report["ablation"],
        "regression_passed": passed,
        "regression_failures": failures,
    }
    out_path.write_text(json.dumps(compact, indent=2), encoding="utf-8")

    print(json.dumps({"regression_passed": passed, "failures": failures, "full_pipeline": metrics}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
