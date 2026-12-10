"""Experimental SemanticRouter variants for controlled centroid-dilution study.

Preserves router/semantic_router.py completely unmodified. All variants share
the same all-MiniLM-L6-v2 encoder, whole-word DECOMPOSE_MARKERS pre-check, and
output schema (RoutingResult), varying only prototype aggregation / CONDITIONAL
anchor phrasing.
"""

from __future__ import annotations

import re
import time
from typing import Literal

import numpy as np
from sentence_transformers import SentenceTransformer

from router.semantic_router import (
    CONDITIONAL_ANCHORS,
    CONFIDENCE_THRESHOLD,
    DECOMPOSE_ANCHORS,
    DECOMPOSE_MARKERS,
    DIRECT_ANCHORS,
    MODEL_NAME,
    RoutingCategory,
    RoutingResult,
)

VariantName = Literal[
    "v1_baseline",
    "v2_domain_subcentroids",
    "v3_max_anchor",
    "v4_neutral_conditional",
    "v5_subcentroids_neutral_cond",
]

# Explicit partition of the 39 existing DIRECT_ANCHORS by DORA domain
# (zero anchor text additions or removals relative to router/semantic_router.py).
DIRECT_DOMAIN_ANCHOR_SLICES: dict[str, list[str]] = {
    "calendar": DIRECT_ANCHORS[0:10],    # 10 anchors
    "reminders": DIRECT_ANCHORS[10:16],  # 6 anchors
    "tasks": DIRECT_ANCHORS[16:22],      # 6 anchors
    "notes": DIRECT_ANCHORS[22:26],      # 4 anchors
    "files": DIRECT_ANCHORS[26:39],      # 13 anchors
}

# 10 domain-neutral CONDITIONAL anchors authored strictly from
# training/datasets/DORA_ANNOTATION_POLICY.md without DORA domain nouns
# (calendar, event, meeting, schedule, reminder, task, note, file).
DOMAIN_NEUTRAL_CONDITIONAL_ANCHORS: list[str] = [
    # missing_info (underspecified action)
    "Do something later when you know the details",
    "I am not sure which one or when yet",
    "Handle that request for me please",
    # ambiguous (underspecified target)
    "Update the thing I mentioned earlier",
    "Change that item to something else",
    # unsupported_capability (out-of-scope domains)
    "Send an email or check the weather forecast",
    "Book a flight and transfer money from my bank",
    "Play music, set a timer, or translate this text",
    # non_action_or_query (informational / conversational)
    "Can you explain how machine learning works",
    "What is the capital city and who won the game",
]


class ExperimentalSemanticRouter:
    """Configurable discriminative router variant sharing a single MiniLM backbone."""

    def __init__(
        self,
        variant: VariantName = "v1_baseline",
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        model: SentenceTransformer | None = None,
        model_name: str = MODEL_NAME,
        device: str = "cpu",
    ) -> None:
        self.variant = variant
        self.threshold = confidence_threshold
        self._device = device
        self._decompose_re = re.compile("|".join(DECOMPOSE_MARKERS), re.IGNORECASE)
        self.model = model if model is not None else SentenceTransformer(model_name, device=device)

        if sum(len(v) for v in DIRECT_DOMAIN_ANCHOR_SLICES.values()) != len(DIRECT_ANCHORS):
            raise AssertionError("DIRECT_DOMAIN_ANCHOR_SLICES must partition DIRECT_ANCHORS.")

        cond_anchors = (
            DOMAIN_NEUTRAL_CONDITIONAL_ANCHORS
            if variant in ("v4_neutral_conditional", "v5_subcentroids_neutral_cond")
            else CONDITIONAL_ANCHORS
        )

        # Normalized individual anchor matrices
        self._direct_mat = self._encode_norm(DIRECT_ANCHORS)
        self._cond_mat = self._encode_norm(cond_anchors)
        self._decomp_mat = self._encode_norm(DECOMPOSE_ANCHORS)

        # Normalized domain sub-centroids for DIRECT (for v2 / v5)
        self._direct_subcentroids: dict[str, np.ndarray] = {
            dom: self._centroid_norm(self._encode_norm(anchors))
            for dom, anchors in DIRECT_DOMAIN_ANCHOR_SLICES.items()
        }

        # Single L2-normalized class centroids
        self._prototypes: dict[str, np.ndarray] = {
            "DIRECT": self._centroid_norm(self._direct_mat),
            "CONDITIONAL": self._centroid_norm(self._cond_mat),
            "DECOMPOSE": self._centroid_norm(self._decomp_mat),
        }

    def _encode_norm(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)

    @staticmethod
    def _centroid_norm(mat: np.ndarray) -> np.ndarray:
        mean_vec = mat.mean(axis=0)
        norm = float(np.linalg.norm(mean_vec))
        return mean_vec / norm if norm > 0.0 else mean_vec

    def _embed_single(self, text: str) -> np.ndarray:
        vec = self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def _score_classes(self, query_vec: np.ndarray) -> dict[str, float]:
        if self.variant in ("v1_baseline", "v4_neutral_conditional"):
            return {
                cat: float(np.dot(query_vec, proto))
                for cat, proto in self._prototypes.items()
            }
        if self.variant in ("v2_domain_subcentroids", "v5_subcentroids_neutral_cond"):
            direct_score = max(
                float(np.dot(query_vec, sub_proto))
                for sub_proto in self._direct_subcentroids.values()
            )
            return {
                "DIRECT": direct_score,
                "CONDITIONAL": float(np.dot(query_vec, self._prototypes["CONDITIONAL"])),
                "DECOMPOSE": float(np.dot(query_vec, self._prototypes["DECOMPOSE"])),
            }
        if self.variant == "v3_max_anchor":
            return {
                "DIRECT": float(np.max(self._direct_mat @ query_vec)),
                "CONDITIONAL": float(np.max(self._cond_mat @ query_vec)),
                "DECOMPOSE": float(np.max(self._decomp_mat @ query_vec)),
            }
        raise ValueError(f"Unknown variant: {self.variant}")

    def route(self, user_request: str) -> RoutingResult:
        if not isinstance(user_request, str) or not user_request.strip():
            raise ValueError(f"user_request must be non-empty string, got {user_request!r}")

        t0 = time.perf_counter()
        matched_marker = self._decompose_re.search(user_request)
        if matched_marker:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return RoutingResult(
                category="DECOMPOSE",
                score=0.0,
                method="keyword",
                latency_ms=latency_ms,
                reason=f"Conjunctive marker '{matched_marker.group()}'",
                device=self._device,
                all_scores={},
            )

        qvec = self._embed_single(user_request)
        all_scores = self._score_classes(qvec)
        best_cat = max(all_scores, key=all_scores.__getitem__)
        best_score = all_scores[best_cat]

        if best_score >= self.threshold:
            category: RoutingCategory = best_cat  # type: ignore[assignment]
            reason = f"[{self.variant}] argmax={best_cat} score={best_score:.4f} >= {self.threshold}"
        else:
            category = "CONDITIONAL"
            reason = f"[{self.variant}] low_conf={best_score:.4f} < {self.threshold} -> CONDITIONAL"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return RoutingResult(
            category=category,
            score=best_score,
            method="embedding",
            latency_ms=latency_ms,
            reason=reason,
            device=self._device,
            all_scores=all_scores,
        )
