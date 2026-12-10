#!/usr/bin/env python3
"""Step 2: Paired bootstrap threshold comparison (validation split ONLY) and sensitivity table.

Retains threshold 0.30 unless an alternative demonstrates a macro-F1 improvement whose
paired bootstrap 95% CI excludes zero. Never accesses test data or edits semantic_router.py.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from router.semantic_router import SemanticRouter

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
ADJ_V6_PATH = RB_DIR / "adjudicated_benchmark_v6.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results" / "router"
REPORTS_DIR = PROJECT_ROOT / "reports"

LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
N_BOOT = 2000
SEED = 42


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _, _, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    return float(np.mean(f1))


def paired_bootstrap_diff(
    y_true: list[str],
    pred_alt: list[str],
    pred_ref: list[str],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    yt = np.array(y_true)
    pa = np.array(pred_alt)
    pr = np.array(pred_ref)
    obs_alt = macro_f1(yt, pa)
    obs_ref = macro_f1(yt, pr)
    obs_diff = obs_alt - obs_ref

    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs.append(macro_f1(yt[idx], pa[idx]) - macro_f1(yt[idx], pr[idx]))
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    distinguishable = not (ci_lo <= 0.0 <= ci_hi)
    return {
        "n": n,
        "alt_macro_f1": round(obs_alt, 4),
        "ref_macro_f1": round(obs_ref, 4),
        "observed_diff_alt_minus_ref": round(obs_diff, 4),
        "bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "distinguishable_from_zero": distinguishable,
        "significant_improvement_over_ref": bool(ci_lo > 0.0),
    }


def main() -> None:
    rows = [
        json.loads(line)
        for line in ADJ_V6_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Strictly validation ONLY (never inspect or load test split)
    val_tracks = {
        "constructed_in_domain": [
            r for r in rows
            if r["source"] == "constructed_in_domain" and r["source_split"] == "validation"
        ],
        "clinc150": [
            r for r in rows
            if r["source"] == "clinc150" and r["source_split"] == "validation"
        ],
    }

    router = SemanticRouter(device="cpu", verbose=False)
    orig_th = router.threshold
    router.route("Warmup threshold sensitivity query")

    preds_by_track: dict[str, dict[str, list[str]]] = {}
    sensitivity_rows: list[dict[str, Any]] = []

    for track_name, trows in val_tracks.items():
        y_true = [r["reference_label"] for r in trows]
        yt_arr = np.array(y_true)
        preds_by_track[track_name] = {}
        for th in THRESHOLDS:
            router.threshold = th
            yp = [router.route(r["query"]).category for r in trows]
            preds_by_track[track_name][f"{th:.2f}"] = yp
            yp_arr = np.array(yp)
            prec, rec, f1, sup = precision_recall_fscore_support(
                yt_arr, yp_arr, labels=LABELS, zero_division=0
            )
            acc = float(np.mean(yt_arr == yp_arr))
            mf1 = float(np.mean(f1))
            sensitivity_rows.append({
                "track": track_name,
                "n": len(y_true),
                "threshold": f"{th:.2f}",
                "accuracy": round(acc, 4),
                "macro_f1": round(mf1, 4),
                "direct_f1": round(float(f1[0]), 4),
                "conditional_f1": round(float(f1[1]), 4),
                "decompose_f1": round(float(f1[2]), 4),
            })
    router.threshold = orig_th

    # Primary comparison: 0.25 vs 0.30 (plus 0.20 vs 0.30 for completeness)
    paired_comparisons = {}
    for track_name, trows in val_tracks.items():
        y_true = [r["reference_label"] for r in trows]
        paired_comparisons[track_name] = {
            "0.25_vs_0.30": paired_bootstrap_diff(
                y_true,
                preds_by_track[track_name]["0.25"],
                preds_by_track[track_name]["0.30"],
            ),
            "0.20_vs_0.30": paired_bootstrap_diff(
                y_true,
                preds_by_track[track_name]["0.20"],
                preds_by_track[track_name]["0.30"],
            ),
        }

    any_sig_improvement = any(
        paired_comparisons[t]["0.25_vs_0.30"]["significant_improvement_over_ref"]
        or paired_comparisons[t]["0.20_vs_0.30"]["significant_improvement_over_ref"]
        for t in val_tracks
    )
    final_decision = "RETAIN_0.30" if not any_sig_improvement else "CONSIDER_CHANGE"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    sens_csv = RESULTS_DIR / "threshold_sensitivity_v6_validation.csv"
    with sens_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sensitivity_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(sensitivity_rows)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "validation_only",
        "n_bootstrap": N_BOOT,
        "bootstrap_seed": SEED,
        "decision_rule": "Retain pre-declared default 0.30 unless an alternative demonstrates a macro-F1 improvement exceeding the paired bootstrap 95% CI (ci_low > 0).",
        "final_decision": final_decision,
        "retained_threshold": 0.30,
        "paired_comparisons": paired_comparisons,
        "sensitivity_table": sensitivity_rows,
        "limitation_disclosure": "The macro-F1 selection criterion was not pre-declared before the initial threshold sweep. It was adopted after inspecting the results.",
    }
    json_out = RESULTS_DIR / "threshold_decision_step2_v6.json"
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Step 2: Threshold Decision & Validation Sensitivity Analysis (v6)",
        "",
        f"- **Decision:** **`{final_decision}`** (`threshold = 0.30` retained).",
        "- **Decision Rule:** Retain `0.30` unless an alternative threshold demonstrates a macro-F1 improvement whose paired bootstrap 95% CI excludes zero (`ci_low > 0`).",
        f"- **Methodological Limitation:** {payload['limitation_disclosure']}",
        "",
        "## Paired Bootstrap Comparisons (Validation Only, `n_boot=2000`, `seed=42`)",
        "| Track | Comparison | n | Alt Macro-F1 | Ref (0.30) Macro-F1 | Diff (Alt - 0.30) | Paired Bootstrap 95% CI | Distinguishable from Zero? |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for tname in ("constructed_in_domain", "clinc150"):
        for cname, cobj in paired_comparisons[tname].items():
            md_lines.append(
                f"| `{tname}` | `{cname}` | {cobj['n']} | `{cobj['alt_macro_f1']:.4f}` | `{cobj['ref_macro_f1']:.4f}` | "
                f"`{cobj['observed_diff_alt_minus_ref']:+.4f}` | `{cobj['bootstrap_95ci']}` | `{cobj['distinguishable_from_zero']}` |"
            )

    md_lines.extend([
        "",
        "## Complete Validation Sensitivity Table",
        "| Track | n | Threshold | Accuracy | Macro-F1 | DIRECT F1 | CONDITIONAL F1 | DECOMPOSE F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in sensitivity_rows:
        md_lines.append(
            f"| `{r['track']}` | {r['n']} | `{r['threshold']}` | `{r['accuracy']:.4f}` | `{r['macro_f1']:.4f}` | "
            f"`{r['direct_f1']:.4f}` | `{r['conditional_f1']:.4f}` | `{r['decompose_f1']:.4f}` |"
        )
    md_out = REPORTS_DIR / "threshold_decision_step2_v6.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "sensitivity_table"}, indent=2))


if __name__ == "__main__":
    main()
