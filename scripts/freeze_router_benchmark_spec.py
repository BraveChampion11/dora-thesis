#!/usr/bin/env python3
"""Generate SHA-256 manifest for DORA router benchmark inputs, spec (draft), and router anchors."""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from router import semantic_router as sr

SPEC_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
MANIFEST_PATH = SPEC_DIR / "benchmark_manifest.json"

TRACKED_FILES = [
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj) -> str:
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def count_lines(path: Path) -> int | None:
    if path.suffix != ".jsonl":
        return None
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> None:
    entries = {}
    for rel in TRACKED_FILES:
        path = PROJECT_ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(f"Missing tracked benchmark artifact: {path}")
        entries[rel] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "num_records": count_lines(path),
        }

    anchor_lists = {
        "DIRECT_ANCHORS": list(sr.DIRECT_ANCHORS),
        "CONDITIONAL_ANCHORS": list(sr.CONDITIONAL_ANCHORS),
        "DECOMPOSE_ANCHORS": list(sr.DECOMPOSE_ANCHORS),
    }

    router_anchors = {
        "source_file": "router/semantic_router.py",
        "source_file_sha256": entries["router/semantic_router.py"]["sha256"],
        "embedding_model_name": sr.MODEL_NAME,
        "confidence_threshold": sr.CONFIDENCE_THRESHOLD,
        "decompose_markers": {
            "count": len(sr.DECOMPOSE_MARKERS),
            "sha256": sha256_json(list(sr.DECOMPOSE_MARKERS)),
        },
        "anchors": {
            name: {
                "count": len(items),
                "sha256": sha256_json(items),
            }
            for name, items in anchor_lists.items()
        },
        "combined_anchors_sha256": sha256_json(anchor_lists),
        "serialization_note": "SHA-256 of compact UTF-8 JSON array/object representation.",
    }

    manifest = {
        "project": "DORA",
        "artifact": "Router Benchmark Draft Manifest & Anchor Integrity Record",
        "status": "draft",
        "spec_version": "1.0-draft",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": 42,
        "tracked_files": entries,
        "router_anchors": router_anchors,
    }
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} ({len(entries)} tracked files)")


if __name__ == "__main__":
    main()
