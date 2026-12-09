#!/usr/bin/env python3
"""Adjudicate Pass 1 and Pass 2 LLM annotations, compute Cohen's kappa & confusion matrix,
and export needs_review + blind 10% spot-check sample (seed 42).

Adjudication rule:
  both passes agree on primary label (valid in {DIRECT, CONDITIONAL, DECOMPOSE})
  AND pass1.confidence >= 0.8 AND pass2.confidence >= 0.8 -> review_status = "llm_agreed"
  otherwise -> review_status = "needs_review"

Never writes "human_verified". Never overwrites v1 files.
"""

import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"

PASS1_PATH = RB_DIR / "llm_pass1_phi35_v2.jsonl"
PASS2_PATH = RB_DIR / "llm_pass2_mistral7b_v2.jsonl"

SEED = 42
CONF_THRESHOLD = 0.8
NEEDS_REVIEW_CAP = 60
LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def main() -> None:
    p1_rows = load_jsonl(PASS1_PATH)
    p2_rows = load_jsonl(PASS2_PATH)

    p1_map = {r["example_id"]: r for r in p1_rows}
    p2_map = {r["example_id"]: r for r in p2_rows}
    if set(p1_map.keys()) != set(p2_map.keys()):
        raise ValueError("Pass 1 and Pass 2 example_id sets do not match!")

    all_ids = sorted(p1_map.keys())
    adjudicated = []
    y1, y2 = [], []
    disagreements = []

    for eid in all_ids:
        r1 = p1_map[eid]
        r2 = p2_map[eid]
        assert r1["query"] == r2["query"], f"Query mismatch on {eid}"

        l1, l2 = r1["label"], r2["label"]
        c1, c2 = float(r1["confidence"]), float(r2["confidence"])
        y1.append(l1)
        y2.append(l2)

        agreed_label = (l1 == l2) and (l1 in LABELS)
        high_conf = (c1 >= CONF_THRESHOLD) and (c2 >= CONF_THRESHOLD)

        if agreed_label and high_conf:
            review_status = "llm_agreed"
            adj_label = l1
            adj_reason = r1["conditional_reason"] if r1["conditional_reason"] == r2["conditional_reason"] else (r1["conditional_reason"] or r2["conditional_reason"])
            adj_tool = r1["tool_name"] if r1["tool_name"] == r2["tool_name"] else (r1["tool_name"] or r2["tool_name"])
        else:
            review_status = "needs_review"
            adj_label = l1 if agreed_label else None
            adj_reason = None
            adj_tool = None

        if not agreed_label:
            disagreements.append({
                "example_id": eid,
                "source": r1["source"],
                "source_split": r1["source_split"],
                "query": r1["query"],
                "is_trap": r1.get("is_trap", False),
                "pass1_label": l1,
                "pass1_reason": r1["conditional_reason"],
                "pass1_conf": c1,
                "pass1_rationale": r1["rationale"],
                "pass2_label": l2,
                "pass2_reason": r2["conditional_reason"],
                "pass2_conf": c2,
                "pass2_rationale": r2["rationale"],
            })

        adjudicated.append({
            "example_id": eid,
            "query": r1["query"],
            "source": r1["source"],
            "source_split": r1["source_split"],
            "original_label": r1.get("original_label"),
            "is_trap": r1.get("is_trap", False),
            "adjudicated_label": adj_label,
            "adjudicated_conditional_reason": adj_reason,
            "adjudicated_tool_name": adj_tool,
            "review_status": review_status,
            "passes_agree": agreed_label,
            "min_confidence": round(min(c1, c2), 4),
            "pass_1": {
                "label": l1,
                "conditional_reason": r1["conditional_reason"],
                "tool_name": r1["tool_name"],
                "component_actions": r1["component_actions"],
                "confidence": c1,
                "rationale": r1["rationale"],
                "model_name": r1["model_name"],
                "model_version": r1["model_version"],
                "prompt_version": r1["prompt_version"],
                "temperature": r1["temperature"],
                "annotated_at_utc": r1["annotated_at_utc"],
                "parse_status": r1["parse_status"],
            },
            "pass_2": {
                "label": l2,
                "conditional_reason": r2["conditional_reason"],
                "tool_name": r2["tool_name"],
                "component_actions": r2["component_actions"],
                "confidence": c2,
                "rationale": r2["rationale"],
                "model_name": r2["model_name"],
                "model_version": r2["model_version"],
                "prompt_version": r2["prompt_version"],
                "temperature": r2["temperature"],
                "annotated_at_utc": r2["annotated_at_utc"],
                "parse_status": r2["parse_status"],
            },
        })

    # Agreement & Cohen's kappa
    raw_agreement = sum(a == b for a, b in zip(y1, y2)) / len(y1)
    all_seen_labels = sorted(set(y1) | set(y2))
    kappa = float(cohen_kappa_score(y1, y2, labels=all_seen_labels))
    cm_labels = LABELS + ([l for l in all_seen_labels if l not in LABELS])
    cm = confusion_matrix(y1, y2, labels=cm_labels).tolist()

    # Needs review export (capped at NEEDS_REVIEW_CAP, prioritizing disagreements first, then lowest confidence)
    needs_review_all = [r for r in adjudicated if r["review_status"] == "needs_review"]
    needs_review_sorted = sorted(
        needs_review_all,
        key=lambda r: (
            0 if not r["passes_agree"] else 1,
            r["min_confidence"],
            r["example_id"],
        ),
    )
    needs_review_export = needs_review_sorted[:NEEDS_REVIEW_CAP]
    excess_over_cap = max(0, len(needs_review_sorted) - NEEDS_REVIEW_CAP)

    # Flatten needs_review for CSV
    needs_review_flat = [
        {
            "example_id": r["example_id"],
            "source": r["source"],
            "source_split": r["source_split"],
            "query": r["query"],
            "passes_agree": r["passes_agree"],
            "min_confidence": r["min_confidence"],
            "pass1_label": r["pass_1"]["label"],
            "pass1_reason": r["pass_1"]["conditional_reason"],
            "pass1_conf": r["pass_1"]["confidence"],
            "pass1_rationale": r["pass_1"]["rationale"],
            "pass2_label": r["pass_2"]["label"],
            "pass2_reason": r["pass_2"]["conditional_reason"],
            "pass2_conf": r["pass_2"]["confidence"],
            "pass2_rationale": r["pass_2"]["rationale"],
            "review_status": r["review_status"],
        }
        for r in needs_review_export
    ]

    # Blind 10% spot-check sample (seed 42, labels hidden)
    rng = random.Random(SEED)
    blind_n = round(len(adjudicated) * 0.10)
    blind_selected = sorted(rng.sample(adjudicated, blind_n), key=lambda r: r["example_id"])
    blind_rows = [
        {
            "example_id": r["example_id"],
            "source": r["source"],
            "source_split": r["source_split"],
            "query": r["query"],
        }
        for r in blind_selected
    ]

    # Per-split class distributions
    split_stats = {}
    for src, spl in (
        ("clinc150", "validation"),
        ("clinc150", "test"),
        ("constructed_in_domain", "validation"),
        ("constructed_in_domain", "test"),
    ):
        sub = [r for r in adjudicated if r["source"] == src and r["source_split"] == spl]
        split_stats[f"{src}_{spl}"] = {
            "total": len(sub),
            "review_status_counts": dict(sorted(Counter(r["review_status"] for r in sub).items())),
            "adjudicated_label_counts": dict(sorted(Counter(str(r["adjudicated_label"]) for r in sub).items())),
            "pass1_label_counts": dict(sorted(Counter(r["pass_1"]["label"] for r in sub).items())),
            "pass2_label_counts": dict(sorted(Counter(r["pass_2"]["label"] for r in sub).items())),
            "pass_agreement_rate": round(sum(r["passes_agree"] for r in sub) / len(sub), 4) if sub else None,
        }

    write_jsonl(RB_DIR / "adjudicated_benchmark_v2.jsonl", adjudicated)
    write_jsonl(RB_DIR / "needs_review_v2.jsonl", needs_review_export)
    write_csv(RB_DIR / "needs_review_v2.csv", needs_review_flat, list(needs_review_flat[0].keys()) if needs_review_flat else ["example_id"])
    write_jsonl(RB_DIR / "blind_spotcheck_10pct_seed42_v2.jsonl", blind_rows)
    write_csv(RB_DIR / "blind_spotcheck_10pct_seed42_v2.csv", blind_rows, ["example_id", "source", "source_split", "query"])
    write_jsonl(RB_DIR / "pass_disagreements_v2.jsonl", disagreements)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_items": len(adjudicated),
        "pass_1_model": f"{p1_rows[0]['model_name']}@{p1_rows[0]['model_version']}",
        "pass_2_model": f"{p2_rows[0]['model_name']}@{p2_rows[0]['model_version']}",
        "confidence_threshold": CONF_THRESHOLD,
        "raw_agreement": round(raw_agreement, 4),
        "cohens_kappa": round(kappa, 4),
        "confusion_matrix_labels": cm_labels,
        "confusion_matrix_pass1_rows_pass2_cols": cm,
        "review_status_totals": dict(sorted(Counter(r["review_status"] for r in adjudicated).items())),
        "disagreement_count": len(disagreements),
        "needs_review_total": len(needs_review_sorted),
        "needs_review_cap": NEEDS_REVIEW_CAP,
        "needs_review_exported": len(needs_review_export),
        "needs_review_excess_over_cap": excess_over_cap,
        "blind_spotcheck_count": len(blind_rows),
        "split_distributions": split_stats,
        "disagreements": disagreements,
        "note": "Inter-model agreement is consistency between two automated annotators, NOT human ground truth.",
    }
    (RB_DIR / "annotation_agreement_report_v2.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps({k: v for k, v in report.items() if k != "disagreements"}, indent=2))


if __name__ == "__main__":
    main()
