#!/usr/bin/env python3
"""Verify integrity, zero cross-split leakage, and draft status of router benchmark files."""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from router import semantic_router as sr

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    clinc_train = load_jsonl(PROJECT_ROOT / "training/datasets/annotations/clinc_routing_train.jsonl")
    clinc_val = load_jsonl(RB_DIR / "clinc_validation_auto_draft_v1.jsonl")
    clinc_test = load_jsonl(RB_DIR / "clinc_test_auto_draft_v1.jsonl")
    ind_val = load_jsonl(RB_DIR / "in_domain_validation_v1.jsonl")
    ind_test = load_jsonl(RB_DIR / "in_domain_test_v1.jsonl")
    blind = load_jsonl(RB_DIR / "clinc_blind_review_sample_10pct_seed42.jsonl")

    # 1. Check cross-split text leakage across CLINC train/val/test
    split_texts = {
        "clinc_train": {r["text"].strip().casefold() for r in clinc_train},
        "clinc_val": {r["text"].strip().casefold() for r in clinc_val},
        "clinc_test": {r["text"].strip().casefold() for r in clinc_test},
        "in_domain_val": {r["text"].strip().casefold() for r in ind_val},
        "in_domain_test": {r["text"].strip().casefold() for r in ind_test},
    }
    names = list(split_texts.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_texts[names[i]] & split_texts[names[j]]
            assert not overlap, f"Text overlap between {names[i]} and {names[j]}: {overlap}"

    # 2. Check no overlap between in-domain and existing DORA datasets
    dora_texts = set()
    for split in ("dora_train.jsonl", "dora_validation.jsonl", "dora_test.jsonl"):
        for r in load_jsonl(PROJECT_ROOT / "training/datasets" / split):
            for m in r["messages"]:
                if m["role"] == "user":
                    dora_texts.add(m["content"].strip().casefold())
    assert not (split_texts["in_domain_val"] & dora_texts), "in_domain_val overlaps DORA synthetic"
    assert not (split_texts["in_domain_test"] & dora_texts), "in_domain_test overlaps DORA synthetic"

    # 3. Check all draft records have review_status == 'auto_draft'
    for name, rows in (("clinc_val", clinc_val), ("clinc_test", clinc_test), ("ind_val", ind_val), ("ind_test", ind_test)):
        for r in rows:
            assert r["review_status"] == "auto_draft", f"{name} {r['example_id']} not auto_draft"

    # 4. Check blind review sample exposes only example_id and text
    for r in blind:
        assert set(r.keys()) == {"example_id", "text"}, f"Unexpected keys in blind sample: {r.keys()}"

    # 5. Check router anchor hashes in benchmark_manifest.json match live semantic_router.py
    manifest = json.loads((RB_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
    anchor_lists = {
        "DIRECT_ANCHORS": list(sr.DIRECT_ANCHORS),
        "CONDITIONAL_ANCHORS": list(sr.CONDITIONAL_ANCHORS),
        "DECOMPOSE_ANCHORS": list(sr.DECOMPOSE_ANCHORS),
    }
    combined_sha = hashlib.sha256(
        json.dumps(anchor_lists, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert combined_sha == manifest["router_anchors"]["combined_anchors_sha256"], "Router anchors modified!"

    print("Benchmark integrity checks PASSED (0 cross-split leaks, all auto_draft, blind fields clean, anchor hashes intact).")


if __name__ == "__main__":
    main()
