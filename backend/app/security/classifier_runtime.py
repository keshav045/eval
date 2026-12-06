"""Bounded CPU runtime for sequence-classification prompt attack models (PyTorch / ONNX / local fallback)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import os
import threading
import time
from typing import Literal

from backend.app.config import Settings, get_settings


class DetectorUnavailableError(RuntimeError):
    """Raised when a required ML detector backend cannot be loaded or times out."""


@dataclass(frozen=True)
class ClassificationResult:
    attack_score: float
    backend_used: str
    model_id: str
    model_revision: str
    chunks_evaluated: int
    latency_ms: float


class ClassifierRuntime:
    """Singleton-style bounded CPU model loader and windowed inference engine."""

    _init_lock = threading.Lock()

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._semaphore = asyncio.Semaphore(self.settings.model_concurrency_limit)
        self._loaded_request: tuple[str, str] | None = None
        self._loaded_backend: str | None = None
        self._tokenizer = None
        self._torch_model = None
        self._onnx_session = None
        self._onnx_id2label: dict[int, str] | None = None
        self._resolved_revision: str = self.settings.prompt_model_revision or "local-unpinned"
        self._load_error: str | None = None

    def _configure_cpu_threads(self) -> None:
        try:
            import torch

            cpu_count = os.cpu_count() or 4
            torch.set_num_threads(min(4, max(1, cpu_count // 2)))
        except Exception:
            pass

    def _ensure_loaded(self, requested_backend: str | None = None, model_override: str | None = None) -> str:
        backend = requested_backend or self.settings.prompt_classifier_backend
        model_id = model_override or self.settings.prompt_model

        if backend == "heuristic":
            return "heuristic"

        with self._init_lock:
            request = (backend, model_id)
            if self._loaded_request == request and self._loaded_backend is not None:
                return self._loaded_backend

            if backend in ("onnx", "auto") and self.settings.onnx_model_path and os.path.exists(
                self.settings.onnx_model_path
            ):
                try:
                    import onnxruntime as ort
                    from transformers import AutoConfig, AutoTokenizer

                    local_only = not self.settings.model_allow_remote_download
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id,
                        revision=self.settings.prompt_model_revision,
                        local_files_only=local_only,
                    )
                    cfg = AutoConfig.from_pretrained(
                        model_id,
                        revision=self.settings.prompt_model_revision,
                        local_files_only=local_only,
                    )
                    self._onnx_id2label = getattr(cfg, "id2label", None)
                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = 2
                    self._onnx_session = ort.InferenceSession(
                        self.settings.onnx_model_path,
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._tokenizer = tokenizer
                    self._loaded_request = request
                    self._loaded_backend = "onnx"
                    self._load_error = None
                    return "onnx"
                except Exception as exc:
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    if backend == "onnx":
                        raise DetectorUnavailableError(
                            f"ONNX classifier unavailable: {self._load_error}"
                        ) from exc

            if backend in ("transformers", "auto"):
                try:
                    import torch
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    self._configure_cpu_threads()
                    local_only = not self.settings.model_allow_remote_download
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id,
                        revision=self.settings.prompt_model_revision,
                        local_files_only=local_only,
                    )
                    model = AutoModelForSequenceClassification.from_pretrained(
                        model_id,
                        revision=self.settings.prompt_model_revision,
                        local_files_only=local_only,
                    )
                    model.to("cpu")
                    model.eval()
                    self._tokenizer = tokenizer
                    self._torch_model = model
                    self._loaded_request = request
                    self._loaded_backend = "transformers"
                    self._load_error = None
                    return "transformers"
                except Exception as exc:
                    self._load_error = f"{type(exc).__name__}: {exc}"
                    if backend == "transformers":
                        raise DetectorUnavailableError(
                            f"Transformers classifier unavailable ({model_id}): {self._load_error}"
                        ) from exc

            if backend == "onnx":
                raise DetectorUnavailableError("ONNX model path is not configured or missing.")

            self._loaded_request = request
            self._loaded_backend = "heuristic"
            return "heuristic"

    def _attack_prob_from_logits(self, probs_row, id2label: dict[int, str] | None) -> float:
        if id2label:
            attack_indices = [
                idx
                for idx, lbl in id2label.items()
                if any(
                    tok in str(lbl).upper()
                    for tok in ("INJECTION", "JAILBREAK", "ATTACK", "MALICIOUS", "UNSAFE", "LABEL_1")
                )
            ]
            if attack_indices:
                return float(sum(float(probs_row[i]) for i in attack_indices))
        if len(probs_row) >= 2:
            return float(probs_row[-1])
        return float(probs_row[0])

    def _window_chunks(self, text: str) -> list[list[int]]:
        max_len = self.settings.model_max_window_tokens
        stride = min(self.settings.model_window_stride, max(16, max_len - 16))
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            stride=stride,
            return_overflowing_tokens=True,
        )
        chunks = encoded["input_ids"]
        if chunks and isinstance(chunks[0], int):
            return [chunks]
        return list(chunks[: self.settings.model_max_chunks])

    def _predict_sync(
        self,
        text: str,
        requested_backend: Literal["auto", "heuristic", "transformers", "onnx"] | None = None,
        model_override: str | None = None,
    ) -> ClassificationResult:
        t0 = time.perf_counter()
        active = self._ensure_loaded(requested_backend, model_override)
        model_id = model_override or self.settings.prompt_model

        if active == "heuristic":
            # Heuristic signal is computed directly by rule/feature scorers; return neutral 0.0 from ML layer
            elapsed = (time.perf_counter() - t0) * 1000
            return ClassificationResult(
                attack_score=0.0,
                backend_used="heuristic-fallback",
                model_id="local-heuristic-scorer",
                model_revision="heuristic-1.0.0",
                chunks_evaluated=1,
                latency_ms=elapsed,
            )

        chunks = self._window_chunks(text)
        max_score = 0.0

        if active == "transformers":
            import torch

            id2label = getattr(self._torch_model.config, "id2label", None)
            with torch.inference_mode():
                for input_ids in chunks:
                    tensor_ids = torch.tensor([input_ids], dtype=torch.long)
                    attention_mask = torch.ones_like(tensor_ids)
                    outputs = self._torch_model(input_ids=tensor_ids, attention_mask=attention_mask)
                    probs = torch.softmax(outputs.logits[0], dim=-1).tolist()
                    score = self._attack_prob_from_logits(probs, id2label)
                    max_score = max(max_score, score)
        elif active == "onnx":
            import numpy as np

            input_names = {inp.name for inp in self._onnx_session.get_inputs()}
            for input_ids in chunks:
                arr_ids = np.array([input_ids], dtype=np.int64)
                feeds = {"input_ids": arr_ids}
                if "attention_mask" in input_names:
                    feeds["attention_mask"] = np.ones_like(arr_ids, dtype=np.int64)
                if "token_type_ids" in input_names:
                    feeds["token_type_ids"] = np.zeros_like(arr_ids, dtype=np.int64)
                logits = self._onnx_session.run(None, feeds)[0][0]
                exp = np.exp(logits - np.max(logits))
                probs = (exp / np.sum(exp)).tolist()
                score = self._attack_prob_from_logits(probs, self._onnx_id2label)
                max_score = max(max_score, score)

        elapsed = (time.perf_counter() - t0) * 1000
        return ClassificationResult(
            attack_score=round(min(max(max_score, 0.0), 1.0), 4),
            backend_used=active,
            model_id=model_id,
            model_revision=self._resolved_revision,
            chunks_evaluated=len(chunks),
            latency_ms=elapsed,
        )

    async def classify(
        self,
        text: str,
        requested_backend: Literal["auto", "heuristic", "transformers", "onnx"] | None = None,
        model_override: str | None = None,
    ) -> ClassificationResult:
        try:
            async with self._semaphore:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._predict_sync, text, requested_backend, model_override),
                    timeout=self.settings.detector_timeout_seconds,
                )
        except asyncio.TimeoutError as exc:
            raise DetectorUnavailableError("Prompt classifier timed out.") from exc

    def readiness(self) -> dict[str, str | bool | None]:
        backend = self.settings.prompt_classifier_backend
        if backend == "heuristic":
            return {"ready": True, "backend": "heuristic", "model": "local-heuristic-scorer", "revision": "heuristic-fallback"}
        try:
            resolved = self._ensure_loaded(backend)
            return {
                "ready": True,
                "backend": resolved,
                "model": self.settings.prompt_model if resolved != "heuristic" else "local-heuristic-scorer",
                "revision": self._resolved_revision if resolved != "heuristic" else "heuristic-fallback",
                "error": self._load_error,
            }
        except DetectorUnavailableError as exc:
            return {"ready": False, "backend": backend, "model": self.settings.prompt_model, "error": str(exc)}


_runtime_instance: ClassifierRuntime | None = None


def get_classifier_runtime() -> ClassifierRuntime:
    global _runtime_instance
    if _runtime_instance is None:
        _runtime_instance = ClassifierRuntime()
    return _runtime_instance


def reset_classifier_runtime() -> None:
    global _runtime_instance
    _runtime_instance = None
