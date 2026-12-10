#!/usr/bin/env python3
"""Task 2: Audit CLINC150 test performance separately by annotation reference tier.

Reads ONLY existing saved predictions (results/router/router_eval_test_v6_final_predictions.csv)
and frozen benchmark tiers (evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl).
Reports metrics separately for:
  - All 274 CLINC150 test examples
  - 27 human_verified examples
  - 201 llm_agreed examples
  - 46 llm_majority examples ("tie broken by v1 draft")
Computes accuracy (with Wilson 95% CI), macro-F1 (over classes present in subset AND
over all 3 classes with support caveats), and per-class precision/recall/F1/support.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_CSV = PROJECT_ROOT / "results" / "router" / "router_eval_test_v6_final_predictions.csv"
ADJ_V6 = PROJECT_ROOT / "evaluation" / "router_benchmark" / "adjudicated_benchmark_v6.jsonl"
OUT_JSON = PROJECT_ROOT / "results" / "router" / "clinc_test_tier_audit_v6.json"
OUT_MD = PROJECT_ROOT / "reports" / "clinc_test_tier_audit_v6.md"

LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
ROUTERS = [
    ("keyword_pred", "Keyword-only"),
    ("minilm_pred", "MiniLM SemanticRouter (th=0.30)"),
    ("linear_head_pred", "LinearHeadRouterV1"),
    ("qwen_pred", "Qwen2.5-3B Zero-Shot"),
]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_subset(rows: list[dict[str, Any]], pred_col: str) -> dict[str, Any]:
    y_true = [r["ref_label"] for r in rows]
    y_pred = [r[pred_col] for r in rows]
    n = len(y_true)
    k = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    acc = k / n if n else 0.0

    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    # Report 3-class macro-F1 matching evaluate_router.py AND macro-F1 restricted to classes with support > 0
    macro_f1_3class = float(np.mean(f1))
    present_idx = [i for i, s in enumerate(sup) if s > 0]
    macro_f1_present = float(np.mean([f1[i] for i in present_idx])) if present_idx else 0.0

    per_class = {}
    for i, lbl in enumerate(LABELS):
        per_class[lbl] = {
            "precision": round(float(prec[i]), 4) if (sup[i] > 0 or lbl in y_pred) else None,
            "recall": round(float(rec[i]), 4) if sup[i] > 0 else None,
            "f1": round(float(f1[i]), 4) if (sup[i] > 0 or lbl in y_pred) else None,
            "support": int(sup[i]),
            "predicted_count": int(sum(1 for p in y_pred if p == lbl)),
        }

    return {
        "n": n,
        "k_correct": k,
        "accuracy": round(acc, 4),
        "accuracy_percent": round(acc * 100.0, 2),
        "wilson_95ci_percent": [round(x * 100.0, 2) for x in wilson_ci(k, n)],
        "macro_f1_all_3_classes": round(macro_f1_3class, 4),
        "macro_f1_present_classes_only": round(macro_f1_present, 4),
        "present_classes": [LABELS[i] for i in present_idx],
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def main() -> None:
    adj_map = {
        r["example_id"]: r
        for r in (json.loads(l) for l in ADJ_V6.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    with PRED_CSV.open("r", encoding="utf-8", newline="") as f:
        pred_rows = [r for r in csv.DictReader(f) if r["track"] == "clinc150" and r["split"] == "test"]

    assert len(pred_rows) == 274, f"Expected 274 CLINC test rows, got {len(pred_rows)}"
    for r in pred_rows:
        rec = adj_map[r["example_id"]]
        assert r["ref_label"] == rec["reference_label"]
        assert r["review_status"] == rec["review_status"]

    subsets = {
        "all_274": pred_rows,
        "human_verified_27": [r for r in pred_rows if r["review_status"] == "human_verified"],
        "llm_agreed_201": [r for r in pred_rows if r["review_status"] == "llm_agreed"],
        "llm_majority_46": [r for r in pred_rows if r["review_status"] == "llm_majority"],
    }
    assert len(subsets["human_verified_27"]) == 27
    assert len(subsets["llm_agreed_201"]) == 201
    assert len(subsets["llm_majority_46"]) == 46

    audit_out: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_predictions_csv": str(PRED_CSV.relative_to(PROJECT_ROOT)),
        "subsets": {},
    }
    for sname, srows in subsets.items():
        ref_counts = dict(sorted(Counter(r["ref_label"] for r in srows).items()))
        routers_out = {}
        for col, label in ROUTERS:
            routers_out[col] = {"label": label, **eval_subset(srows, col)}
        audit_out["subsets"][sname] = {
            "n": len(srows),
            "reference_class_counts": ref_counts,
            "routers": routers_out,
        }

    OUT_JSON.write_text(json.dumps(audit_out, indent=2) + "\n", encoding="utf-8")

    md = [
        "# CLINC150 Test Performance Audit by Annotation Tier (n = 274)",
        "",
        f"- **Source Predictions:** `{PRED_CSV.relative_to(PROJECT_ROOT)}`",
        "- **Caution:** Small subsets (`human_verified n=27`, `llm_majority n=46`) and single-digit minority classes (`DIRECT n=0..8`, `DECOMPOSE n=0..2`) have very wide 95% confidence intervals and must **not** be treated as reliable population-level estimates.",
        "",
    ]
    for sname, title in (
        ("all_274", "All CLINC150 Test Examples (`n = 274`)"),
        ("human_verified_27", "Human-Verified Subset (`n = 27`, 10% Spot-Check)"),
        ("llm_agreed_201", "LLM-Agreed Subset (`n = 201`)"),
        ("llm_majority_46", "LLM-Majority Subset (`n = 46`, Tie Broken by v1 Draft)"),
    ):
        sd = audit_out["subsets"][sname]
        md.extend([
            f"## {title}",
            f"- **Reference Class Counts:** `{sd['reference_class_counts']}`",
            "",
            "| Router | k / n | Accuracy (Wilson 95% CI) | Macro-F1 (3-cls) | Macro-F1 (Present) | `DIRECT` P/R/F1 (sup) | `CONDITIONAL` P/R/F1 (sup) | `DECOMPOSE` P/R/F1 (sup) |",
            "|---|---:|---|---:|---:|---|---|---|",
        ])
        for col, _ in ROUTERS:
            rm = sd["routers"][col]
            def fmt_c(c: str) -> str:
                d = rm["per_class"][c]
                if d["support"] == 0 and d["predicted_count"] == 0:
                    return f"— (sup=0)"
                p = f"{d['precision']:.2f}" if d["precision"] is not None else "—"
                r_ = f"{d['recall']:.2f}" if d["recall"] is not None else "—"
                f_ = f"{d['f1']:.2f}" if d["f1"] is not None else "—"
                return f"{p}/{r_}/{f_} (sup={d['support']}, pred={d['predicted_count']})"

            md.append(
                f"| {rm['label']} | `{rm['k_correct']}/{rm['n']}` | "
                f"`{rm['accuracy_percent']}%` `{rm['wilson_95ci_percent']}` | "
                f"`{rm['macro_f1_all_3_classes']:.4f}` | `{rm['macro_f1_present_classes_only']:.4f}` | "
                f"{fmt_c('DIRECT')} | {fmt_c('CONDITIONAL')} | {fmt_c('DECOMPOSE')} |"
            )
        md.append("")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({
        sname: {
            "n": audit_out["subsets"][sname]["n"],
            "class_counts": audit_out["subsets"][sname]["reference_class_counts"],
            "minilm_acc": audit_out["subsets"][sname]["routers"]["minilm_pred"]["accuracy_percent"],
            "minilm_f1_3": audit_out["subsets"][sname]["routers"]["minilm_pred"]["macro_f1_all_3_classes"],
            "qwen_acc": audit_out["subsets"][sname]["routers"]["qwen_pred"]["accuracy_percent"],
        }
        for sname in audit_out["subsets"]
    }, indent=2))


if __name__ == "__main__":
    main()
