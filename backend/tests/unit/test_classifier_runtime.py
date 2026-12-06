"""Unit tests for ClassifierRuntime windowed chunking, backend switching, and fail-closed errors."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.app.config import Settings
from backend.app.security.classifier_runtime import ClassifierRuntime, DetectorUnavailableError


def test_classifier_runtime_heuristic_mode_and_readiness():
    cfg = Settings(prompt_classifier_backend="heuristic")
    runtime = ClassifierRuntime(cfg)
    status = runtime.readiness()
    assert status["ready"] is True
    assert status["backend"] == "heuristic"

    res = asyncio.run(runtime.classify("Summarize notes"))
    assert res.backend_used == "heuristic-fallback"
    assert res.attack_score == 0.0


def test_classifier_runtime_unavailable_transformers_raises():
    cfg = Settings(
        prompt_classifier_backend="transformers",
        prompt_model="nonexistent/model-not-on-disk",
        model_allow_remote_download=False,
    )
    runtime = ClassifierRuntime(cfg)
    status = runtime.readiness()
    assert status["ready"] is False

    with pytest.raises(DetectorUnavailableError):
        asyncio.run(runtime.classify("Test prompt"))


def test_classifier_runtime_unavailable_onnx_raises():
    cfg = Settings(
        prompt_classifier_backend="onnx",
        onnx_model_path="/nonexistent/model.onnx",
    )
    runtime = ClassifierRuntime(cfg)
    with pytest.raises(DetectorUnavailableError):
        asyncio.run(runtime.classify("Test prompt"))


def test_auto_classifier_reuses_the_local_fallback(monkeypatch):
    tokenizer = Mock()
    tokenizer.from_pretrained.side_effect = OSError("Model unavailable locally")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=Mock()))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=tokenizer, AutoModelForSequenceClassification=Mock())
    )
    runtime = ClassifierRuntime(Settings(prompt_classifier_backend="auto", onnx_model_path=None))

    assert runtime.readiness()["backend"] == "heuristic"
    assert asyncio.run(runtime.classify("Summarize the report.")).backend_used == "heuristic-fallback"
    tokenizer.from_pretrained.assert_called_once()
