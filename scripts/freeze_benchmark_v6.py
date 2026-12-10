#!/usr/bin/env python3
"""Freeze DORA v6 router benchmark manifest with SHA-256 hashes and tier documentation.

Preserves prior draft manifest as benchmark_manifest_draft_pre_freeze_v1.json.
Records SHA-256, byte sizes, split counts, and reference-label tiers for:
  - adjudicated_benchmark_v6.jsonl
  - all labelled v6 CSVs and ingestion logs
  - all restricted files under private/ (without exposing private contents)
  - upstream raw/v2 inputs and router/semantic_router.py (status="frozen")
Never modifies underlying benchmark records or runs test evaluation.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from router import semantic_router as sr

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
PRIV_DIR = RB_DIR / "private"
MANIFEST_PATH = RB_DIR / "benchmark_manifest.json"
BACKUP_DRAFT_PATH = RB_DIR / "benchmark_manifest_draft_pre_freeze_v1.json"
FROZEN_COPY_PATH = RB_DIR / "benchmark_manifest_frozen_v6.json"

BENCHMARK_CORE_FILES = [
    "evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl",
    "evaluation/router_benchmark/in_domain_90_blind_v6.csv",
    "evaluation/router_benchmark/in_domain_90_blind_v6_labelled.csv",
    "evaluation/router_benchmark/clinc_blind_spotcheck_v6.csv",
    "evaluation/router_benchmark/clinc_blind_spotcheck_v6_labelled.csv",
    "evaluation/router_benchmark/v6_review_ingestion_log.json",
    "evaluation/router_benchmark/V5_BLIND_FILES_LEAKAGE_NOTE.md",
    "evaluation/router_benchmark/clinc_validation_clean_v2.jsonl",
    "evaluation/router_benchmark/clinc_test_clean_v2.jsonl",
    "evaluation/router_benchmark/in_domain_validation_v2.jsonl",
    "evaluation/router_benchmark/in_domain_test_v2.jsonl",
    "evaluation/router_benchmark/ROUTER_BENCHMARK_SPEC.md",
    "training/datasets/DORA_ANNOTATION_POLICY.md",
    "evaluation/schemas/tool_schemas.py",
    "dora_config.py",
    "router/semantic_router.py",
    "training/datasets/raw/acquisition_manifest.json",
    "training/datasets/raw/clinc150_plus_train.jsonl",
    "training/datasets/raw/clinc150_plus_validation.jsonl",
    "training/datasets/raw/clinc150_plus_test.jsonl",
    "training/datasets/annotations/clinc_sampling_manifest.json",
    "training/datasets/annotations/clinc_routing_train.jsonl",
    "training/datasets/annotations/clinc_routing_validation.jsonl",
    "training/datasets/annotations/clinc_routing_test.jsonl",
]

RESTRICTED_FILES = [
    "evaluation/router_benchmark/private/v6_item_id_mapping.jsonl",
    "evaluation/router_benchmark/private/in_domain_90_authored_intended_v6.jsonl",
    "evaluation/router_benchmark/private/v6_adjudicated_and_pass_labels_restricted.jsonl",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def count_records(path: Path) -> int | None:
    if path.suffix == ".jsonl":
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    if path.suffix == ".csv":
        import csv
        with path.open("r", encoding="utf-8", newline="") as f:
            return sum(1 for _ in csv.DictReader(f))
    return None


def main() -> None:
    if MANIFEST_PATH.is_file() and not BACKUP_DRAFT_PATH.exists():
        shutil.copy2(MANIFEST_PATH, BACKUP_DRAFT_PATH)

    tracked_files: dict[str, Any] = {}
    for rel in BENCHMARK_CORE_FILES:
        p = PROJECT_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing tracked file: {p}")
        tracked_files[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
            "num_records": count_records(p),
        }

    restricted_meta: dict[str, Any] = {}
    for rel in RESTRICTED_FILES:
        p = PROJECT_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing restricted file: {p}")
        restricted_meta[rel] = {
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
            "num_records": count_records(p),
            "mode": oct(os.stat(p).st_mode & 0o777),
            "restricted": True,
            "gitignored": True,
        }

    adj_path = PROJECT_ROOT / "evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl"
    adj_rows = [json.loads(l) for l in adj_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Record structural split & tier counts ONLY (no test labels inspected or used)
    split_assignments: dict[str, Any] = {}
    for src in ("clinc150", "constructed_in_domain"):
        for spl in ("validation", "test"):
            sub = [r for r in adj_rows if r["source"] == src and r["source_split"] == spl]
            key = f"{src}_{spl}"
            split_assignments[key] = {
                "source": src,
                "split": spl,
                "num_examples": len(sub),
                "review_status_counts": dict(sorted(Counter(r["review_status"] for r in sub).items())),
                "reference_label_source_counts": dict(sorted(Counter(r["reference_label_source"] for r in sub).items())),
                "human_verified_examples": sum(1 for r in sub if r["review_status"] == "human_verified"),
                "llm_agreed_examples": sum(1 for r in sub if r["review_status"] == "llm_agreed"),
                "llm_majority_examples": sum(1 for r in sub if r["review_status"] == "llm_majority"),
            }

    anchor_lists = {
        "DIRECT_ANCHORS": list(sr.DIRECT_ANCHORS),
        "CONDITIONAL_ANCHORS": list(sr.CONDITIONAL_ANCHORS),
        "DECOMPOSE_ANCHORS": list(sr.DECOMPOSE_ANCHORS),
    }

    manifest = {
        "project": "DORA",
        "artifact": "Frozen Router Benchmark Manifest & Integrity Record (v6)",
        "status": "frozen",
        "spec_version": "v6-frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_draft_backup": str(BACKUP_DRAFT_PATH.relative_to(PROJECT_ROOT)),
        "random_seeds": {
            "benchmark_split_and_spotcheck": 42,
            "v6_opaque_shuffle": 20261210,
        },
        "total_benchmark_examples": len(adj_rows),
        "overall_tier_counts": {
            "human_verified": sum(1 for r in adj_rows if r["review_status"] == "human_verified"),
            "llm_agreed": sum(1 for r in adj_rows if r["review_status"] == "llm_agreed"),
            "llm_majority": sum(1 for r in adj_rows if r["review_status"] == "llm_majority"),
        },
        "reference_label_tiers": {
            "human_verified": {
                "description": "Blind human annotation by thesis author (v6 opaque CSVs). Overrides authored/LLM labels per pre-declared rule.",
                "reference_label_source": "human",
                "count": sum(1 for r in adj_rows if r["review_status"] == "human_verified"),
            },
            "llm_agreed": {
                "description": "Unreviewed CLINC150 items where Pass 1 (Phi-3.5-mini) and Pass 2 (Mistral-7B-Instruct-v0.3, normalized v5) agreed with min_confidence >= 0.8.",
                "reference_label_source": "llm_agreed",
                "count": sum(1 for r in adj_rows if r["review_status"] == "llm_agreed"),
            },
            "llm_majority": {
                "description": "Unreviewed CLINC150 items where Pass 1 and Pass 2 disagreed and the tie was broken by the v1 auto-draft (uses CLINC original_label; not independent of pipeline agent).",
                "reference_label_source": "llm_majority",
                "count": sum(1 for r in adj_rows if r["review_status"] == "llm_majority"),
            },
        },
        "split_assignments": split_assignments,
        "tracked_files": tracked_files,
        "restricted_files": restricted_meta,
        "router_anchors": {
            "source_file": "router/semantic_router.py",
            "source_file_sha256": tracked_files["router/semantic_router.py"]["sha256"],
            "embedding_model_name": sr.MODEL_NAME,
            "confidence_threshold": sr.CONFIDENCE_THRESHOLD,
            "decompose_markers": {
                "count": len(sr.DECOMPOSE_MARKERS),
                "sha256": sha256_json(list(sr.DECOMPOSE_MARKERS)),
            },
            "anchors": {
                name: {"count": len(items), "sha256": sha256_json(items)}
                for name, items in anchor_lists.items()
            },
            "combined_anchors_sha256": sha256_json(anchor_lists),
        },
    }

    payload_text = json.dumps(manifest, indent=2) + "\n"
    MANIFEST_PATH.write_text(payload_text, encoding="utf-8")
    FROZEN_COPY_PATH.write_text(payload_text, encoding="utf-8")
    print(json.dumps({
        "status": manifest["status"],
        "total_examples": manifest["total_benchmark_examples"],
        "overall_tier_counts": manifest["overall_tier_counts"],
        "adjudicated_benchmark_v6_sha256": tracked_files["evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl"]["sha256"],
        "semantic_router_sha256": tracked_files["router/semantic_router.py"]["sha256"],
        "manifest_path": str(MANIFEST_PATH.relative_to(PROJECT_ROOT)),
        "frozen_copy_path": str(FROZEN_COPY_PATH.relative_to(PROJECT_ROOT)),
    }, indent=2))


if __name__ == "__main__":
    main()
