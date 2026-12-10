"""Versioned candidate router: linear classification head on frozen all-MiniLM-L6-v2 embeddings.

Experimental module for Step 4. Does NOT modify router/semantic_router.py.
Uses only existing NumPy / PyTorch / sentence-transformers dependencies.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from router.semantic_router import RoutingResult

CLASSES: tuple[str, ...] = ("DIRECT", "CONDITIONAL", "DECOMPOSE")
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "linear_head_weights_v1.npz"


class LinearHeadRouterV1:
    """Frozen MiniLM encoder + trained linear softmax head (no hidden layers)."""

    def __init__(
        self,
        weights_path: Path | str = DEFAULT_WEIGHTS_PATH,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        verbose: bool = False,
    ) -> None:
        self.weights_path = Path(weights_path)
        data = np.load(self.weights_path, allow_pickle=False)
        self.weight = data["weight"].astype(np.float32)  # (3, 384)
        self.bias = data["bias"].astype(np.float32)      # (3,)
        self.prob_threshold = float(data["prob_threshold"][0])
        self.classes = CLASSES

        if device == "auto":
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device
        self.threshold = self.prob_threshold
        self.verbose = verbose
        self.model = SentenceTransformer(model_name, device=self._device)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def route(self, user_request: str) -> RoutingResult:
        if not isinstance(user_request, str) or not user_request.strip():
            raise ValueError(f"user_request must be a non-empty string. Got: {user_request!r}")

        t0 = time.perf_counter()
        emb = self.model.encode([user_request], normalize_embeddings=True)[0].astype(np.float32)
        logits = self.weight @ emb + self.bias
        probs = self._softmax(logits)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        best_idx = int(np.argmax(probs))
        best_score = float(probs[best_idx])
        all_scores = {c: float(probs[i]) for i, c in enumerate(self.classes)}

        if self.prob_threshold > 0.0 and best_score < self.prob_threshold:
            cat = "CONDITIONAL"
            reason = f"LinearHead max_prob={best_score:.4f} < tau={self.prob_threshold:.2f} -> CONDITIONAL fallback"
        else:
            cat = self.classes[best_idx]
            reason = f"LinearHead argmax={cat} (prob={best_score:.4f} >= tau={self.prob_threshold:.2f})"

        return RoutingResult(
            category=cat,  # type: ignore[arg-type]
            score=best_score,
            method="linear_head_v1",
            latency_ms=latency_ms,
            reason=reason,
            device=self._device,
            all_scores=all_scores,
        )
