#!/usr/bin/env python3
"""Check exact and embedding near-duplicate leakage against router anchors, dora_train, and other splits.

Uses sentence-transformers/all-MiniLM-L6-v2 cosine similarity with threshold = 0.85.
Writes results to evaluation/router_benchmark/leakage_check_v2.json without overwriting v1 files.
"""

import json
import sys
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from router import semantic_router as sr

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
SIM_THRESHOLD = 0.85


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_user_texts(path: Path) -> list[str]:
    texts = []
    for r in load_jsonl(path):
        for m in r.get("messages", []):
            if m.get("role") == "user":
                texts.append(m["content"].strip())
    return texts


def main() -> None:
    model = SentenceTransformer(sr.MODEL_NAME, device="cuda")

    # Reference pools
    anchors = list(sr.DIRECT_ANCHORS) + list(sr.CONDITIONAL_ANCHORS) + list(sr.DECOMPOSE_ANCHORS)
    dora_train_texts = sorted(set(load_user_texts(PROJECT_ROOT / "training/datasets/dora_train.jsonl")))
    clinc_train_texts = [r["text"].strip() for r in load_jsonl(PROJECT_ROOT / "training/datasets/annotations/clinc_routing_train.jsonl")]

    ref_pools = {
        "router_anchors": anchors,
        "dora_train": dora_train_texts,
        "clinc_train": clinc_train_texts,
    }
    ref_embs = {
        name: model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        for name, texts in ref_pools.items()
    }

    # Candidate benchmark splits
    candidates = {
        "clinc_validation": load_jsonl(PROJECT_ROOT / "training/datasets/annotations/clinc_routing_validation.jsonl"),
        "clinc_test": load_jsonl(PROJECT_ROOT / "training/datasets/annotations/clinc_routing_test.jsonl"),
        "in_domain_validation": load_jsonl(RB_DIR / "in_domain_validation_v1.jsonl"),
        "in_domain_test": load_jsonl(RB_DIR / "in_domain_test_v1.jsonl"),
    }
    cand_embs = {
        name: model.encode([r["text"].strip() for r in rows], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        for name, rows in candidates.items()
    }

    report = {
        "embedding_model": sr.MODEL_NAME,
        "similarity_threshold": SIM_THRESHOLD,
        "reference_counts": {k: len(v) for k, v in ref_pools.items()},
        "candidate_counts": {k: len(v) for k, v in candidates.items()},
        "collisions_vs_references": [],
        "collisions_cross_split": [],
        "max_similarity_by_split_vs_ref": {},
    }

    # Check candidate splits vs reference pools
    for split_name, rows in candidates.items():
        emb = cand_embs[split_name]
        report["max_similarity_by_split_vs_ref"][split_name] = {}
        for ref_name, r_emb in ref_embs.items():
            sim_mat = np.matmul(emb, r_emb.T)
            max_idx = np.argmax(sim_mat, axis=1)
            max_vals = sim_mat[np.arange(len(rows)), max_idx]
            report["max_similarity_by_split_vs_ref"][split_name][ref_name] = round(float(np.max(max_vals)), 4)

            for i, score in enumerate(max_vals):
                exact = rows[i]["text"].strip().casefold() == ref_pools[ref_name][int(max_idx[i])].strip().casefold()
                if exact or float(score) >= SIM_THRESHOLD:
                    report["collisions_vs_references"].append({
                        "split": split_name,
                        "example_id": rows[i]["example_id"],
                        "text": rows[i]["text"],
                        "matched_pool": ref_name,
                        "matched_text": ref_pools[ref_name][int(max_idx[i])],
                        "cosine_similarity": round(float(score), 4),
                        "exact_match": exact,
                    })

    # Check candidate splits vs each other
    split_names = list(candidates.keys())
    for a in range(len(split_names)):
        for b in range(a + 1, len(split_names)):
            s1, s2 = split_names[a], split_names[b]
            sim_mat = np.matmul(cand_embs[s1], cand_embs[s2].T)
            max_idx = np.argmax(sim_mat, axis=1)
            max_vals = sim_mat[np.arange(len(candidates[s1])), max_idx]
            for i, score in enumerate(max_vals):
                j = int(max_idx[i])
                exact = candidates[s1][i]["text"].strip().casefold() == candidates[s2][j]["text"].strip().casefold()
                if exact or float(score) >= SIM_THRESHOLD:
                    report["collisions_cross_split"].append({
                        "split_a": s1,
                        "id_a": candidates[s1][i]["example_id"],
                        "text_a": candidates[s1][i]["text"],
                        "split_b": s2,
                        "id_b": candidates[s2][j]["example_id"],
                        "text_b": candidates[s2][j]["text"],
                        "cosine_similarity": round(float(score), 4),
                        "exact_match": exact,
                    })

    out_path = RB_DIR / "leakage_check_v2.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Collisions vs references (>= {SIM_THRESHOLD}): {len(report['collisions_vs_references'])}")
    print(f"Collisions cross-split   (>= {SIM_THRESHOLD}): {len(report['collisions_cross_split'])}")
    print("Max similarities:", json.dumps(report["max_similarity_by_split_vs_ref"], indent=2))
    for item in report["collisions_vs_references"]:
        print("  REF COLLISION:", item["example_id"], item["cosine_similarity"], repr(item["text"]), "vs", repr(item["matched_text"]))
    for item in report["collisions_cross_split"]:
        print("  CROSS COLLISION:", item["id_a"], "vs", item["id_b"], item["cosine_similarity"], repr(item["text_a"]), "vs", repr(item["text_b"]))


if __name__ == "__main__":
    main()
