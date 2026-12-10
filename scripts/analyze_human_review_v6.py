#!/usr/bin/env python3
"""Analyze ingested human-verified v6 review labels and run validation-only threshold sweep.

Reads adjudicated_benchmark_v6.jsonl + private/in_domain_90_authored_intended_v6.jsonl +
v1 drafts. Never modifies router/semantic_router.py, anchors, threshold, or test split.
Writes versioned outputs under results/router/ and reports/.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from router.semantic_router import SemanticRouter

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
PRIV_DIR = RB_DIR / "private"
RESULTS_DIR = PROJECT_ROOT / "results" / "router"
REPORTS_DIR = PROJECT_ROOT / "reports"

ADJ_V6_PATH = RB_DIR / "adjudicated_benchmark_v6.jsonl"
ADJ_V5_PATH = RB_DIR / "adjudicated_benchmark_v5.jsonl"
AUTHORED_PATH = PRIV_DIR / "in_domain_90_authored_intended_v6.jsonl"
V1_CLINC_PATH = RB_DIR / "clinc_val_test_auto_draft_v1.jsonl"
V1_IND_PATH = RB_DIR / "in_domain_all_v1.jsonl"

LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def rate_with_ci(matches: list[bool]) -> dict[str, Any]:
    n = len(matches)
    k = sum(1 for m in matches if m)
    rate = (k / n) if n else 0.0
    return {
        "k": k,
        "n": n,
        "rate": round(rate, 4),
        "percent": round(rate * 100.0, 2),
        "wilson_95ci": wilson_ci(k, n),
        "wilson_95ci_percent": [round(x * 100.0, 2) for x in wilson_ci(k, n)],
    }


def pair_metrics(y_ref: list[str], y_pred: list[str | None], include_unassigned_in_kappa: bool = False) -> dict[str, Any]:
    """Compare human reference labels against another annotator/source."""
    n = len(y_ref)
    exact_matches = [(a == b) for a, b in zip(y_ref, y_pred)]
    overall = rate_with_ci(exact_matches)

    valid_pairs = [(a, b) for a, b in zip(y_ref, y_pred) if b in LABELS]
    n_assigned = len(valid_pairs)

    if include_unassigned_in_kappa:
        y2_k = [b if b in LABELS else "UNASSIGNED" for b in y_pred]
        cm_labels = LABELS + (["UNASSIGNED"] if "UNASSIGNED" in y2_k else [])
        kappa_val = float(cohen_kappa_score(y_ref, y2_k, labels=cm_labels)) if len(set(y_ref) | set(y2_k)) > 1 else 1.0
        cm = confusion_matrix(y_ref, y2_k, labels=cm_labels).tolist()
    else:
        y1_sub = [a for a, _ in valid_pairs]
        y2_sub = [b for _, b in valid_pairs]
        cm_labels = LABELS
        kappa_val = float(cohen_kappa_score(y1_sub, y2_sub, labels=LABELS)) if len(set(y1_sub) | set(y2_sub)) > 1 else 1.0
        cm = confusion_matrix(y1_sub, y2_sub, labels=LABELS).tolist()

    per_class = {}
    for c in LABELS:
        b_ref = [1 if a == c else 0 for a in y_ref]
        b_pred = [1 if b == c else 0 for b in y_pred]
        both = sum(1 for x, y in zip(b_ref, b_pred) if x == 1 and y == 1)
        union = sum(1 for x, y in zip(b_ref, b_pred) if x == 1 or y == 1)
        ref_n = sum(b_ref)
        pred_n = sum(b_pred)
        ovr_agree = rate_with_ci([x == y for x, y in zip(b_ref, b_pred)])
        if len(set(b_ref) | set(b_pred)) > 1:
            c_kappa = float(cohen_kappa_score(b_ref, b_pred))
        else:
            c_kappa = 1.0 if b_ref == b_pred else 0.0
        per_class[c] = {
            "human_count": ref_n,
            "other_count": pred_n,
            "both_count": both,
            "union_count": union,
            "jaccard_agreement": round(both / union, 4) if union > 0 else None,
            "recall_wrt_human": rate_with_ci([b == c for a, b in zip(y_ref, y_pred) if a == c]),
            "precision_wrt_human": rate_with_ci([a == c for a, b in zip(y_ref, y_pred) if b == c]),
            "one_vs_rest_agreement": ovr_agree,
            "one_vs_rest_kappa": round(c_kappa, 4),
        }

    return {
        "n_total": n,
        "n_assigned": n_assigned,
        "accuracy_or_agreement": overall,
        "assigned_only_agreement": rate_with_ci([a == b for a, b in valid_pairs]) if n_assigned else rate_with_ci([]),
        "cohens_kappa": round(kappa_val, 4),
        "confusion_matrix_labels": cm_labels,
        "confusion_matrix_human_rows_other_cols": cm,
        "per_class": per_class,
    }


def analyze_subset(
    subset_name: str,
    adj_v6: list[dict[str, Any]],
    v5_status_map: dict[str, dict[str, Any]],
    authored_map: dict[str, dict[str, Any]],
    v1_text_map: dict[str, dict[str, Any]],
    v1_ind_id_map: dict[str, dict[str, Any]],
    exclude_unsure: bool,
) -> dict[str, Any]:
    human_ind = [
        r for r in adj_v6
        if r["source"] == "constructed_in_domain" and r["review_status"] == "human_verified"
        and (not exclude_unsure or not r.get("is_unsure"))
    ]
    human_cln = [
        r for r in adj_v6
        if r["source"] == "clinc150" and r["review_status"] == "human_verified"
        and (not exclude_unsure or not r.get("is_unsure"))
    ]

    # 1. In-domain human vs authored intended
    h_ind_lbls = [r["human_label"] for r in human_ind]
    auth_lbls = [authored_map[r["example_id"]]["authored_intended_label"] for r in human_ind]
    human_vs_authored = pair_metrics(h_ind_lbls, auth_lbls)

    # 2 & 3. Human vs Pass 1, Pass 2 (normalized), v1 draft, Adjudicated (v5) per track
    ind_vs_pass1 = pair_metrics(h_ind_lbls, [r["pass_1"]["normalized_label"] for r in human_ind], include_unassigned_in_kappa=True)
    ind_vs_pass2 = pair_metrics(h_ind_lbls, [r["pass_2"]["normalized_label"] for r in human_ind], include_unassigned_in_kappa=True)
    ind_vs_adj_v5 = pair_metrics(h_ind_lbls, [r.get("adjudicated_label") for r in human_ind], include_unassigned_in_kappa=True)
    ind_v1_by_text = [
        (r["human_label"], v1_text_map[r["query"].strip().casefold()]["dora_label"])
        for r in human_ind if r["query"].strip().casefold() in v1_text_map
    ]
    ind_vs_v1_text = pair_metrics([a for a, _ in ind_v1_by_text], [b for _, b in ind_v1_by_text])
    ind_vs_v1_eid = pair_metrics(
        h_ind_lbls,
        [v1_ind_id_map.get(r["example_id"], {}).get("dora_label") for r in human_ind],
        include_unassigned_in_kappa=True,
    )

    h_cln_lbls = [r["human_label"] for r in human_cln]
    cln_vs_pass1 = pair_metrics(h_cln_lbls, [r["pass_1"]["normalized_label"] for r in human_cln], include_unassigned_in_kappa=True)
    cln_vs_pass2 = pair_metrics(h_cln_lbls, [r["pass_2"]["normalized_label"] for r in human_cln], include_unassigned_in_kappa=True)
    cln_vs_adj_v5 = pair_metrics(h_cln_lbls, [r.get("adjudicated_label") for r in human_cln], include_unassigned_in_kappa=True)
    cln_vs_v1_text = pair_metrics(
        h_cln_lbls,
        [v1_text_map.get(r["query"].strip().casefold(), {}).get("dora_label") for r in human_cln],
    )

    # 4. CLINC spot-check split by v5 status tier (llm_agreed vs llm_majority)
    tier_out = {}
    for tier in ("llm_agreed", "llm_majority"):
        sub = [r for r in human_cln if v5_status_map[r["example_id"]]["review_status"] == tier]
        matches = [r["human_label"] == r.get("adjudicated_label") for r in sub]
        mismatches = dict(Counter(
            f"human:{r['human_label']} vs adj:{r.get('adjudicated_label')}"
            for r in sub if r["human_label"] != r.get("adjudicated_label")
        ))
        tier_out[tier] = {
            **rate_with_ci(matches),
            "tier_description": "tie broken by v1 draft" if tier == "llm_majority" else "Pass 1 & Pass 2 agreed >= 0.8",
            "mismatch_breakdown": mismatches,
        }
    tier_out["overall"] = rate_with_ci([r["human_label"] == r.get("adjudicated_label") for r in human_cln])

    return {
        "subset": subset_name,
        "in_domain_n": len(human_ind),
        "clinc_spotcheck_n": len(human_cln),
        "human_in_domain_class_distribution": dict(sorted(Counter(h_ind_lbls).items())),
        "human_clinc_class_distribution": dict(sorted(Counter(h_cln_lbls).items())),
        "1_in_domain_human_vs_authored": human_vs_authored,
        "2_and_3_per_track_vs_annotators": {
            "constructed_in_domain": {
                "pass_1_normalized": ind_vs_pass1,
                "pass_2_normalized": ind_vs_pass2,
                "v1_draft_matched_by_text": ind_vs_v1_text,
                "v1_draft_matched_by_example_id_incl_pre_rewrite": ind_vs_v1_eid,
                "adjudicated_v5": ind_vs_adj_v5,
            },
            "clinc150": {
                "pass_1_normalized": cln_vs_pass1,
                "pass_2_normalized": cln_vs_pass2,
                "v1_draft": cln_vs_v1_text,
                "adjudicated_v5": cln_vs_adj_v5,
            },
        },
        "4_clinc_spotcheck_by_tier": tier_out,
    }


def run_validation_threshold_sweep(adj_v6: list[dict[str, Any]], exclude_unsure: bool = False) -> dict[str, Any]:
    # Strictly source_split == "validation" only (NEVER test!)
    ind_val = [
        r for r in adj_v6
        if r["source"] == "constructed_in_domain"
        and r["source_split"] == "validation"
        and r["review_status"] == "human_verified"
        and (not exclude_unsure or not r.get("is_unsure"))
    ]
    cln_val = [
        r for r in adj_v6
        if r["source"] == "clinc150"
        and r["source_split"] == "validation"
        and r.get("reference_label") in LABELS
        and (not exclude_unsure or not r.get("is_unsure"))
    ]
    cln_val_human_only = [r for r in cln_val if r["review_status"] == "human_verified"]

    router = SemanticRouter(device="cpu", verbose=False)
    orig_th = router.threshold
    router.route("Warmup validation query")

    def eval_track(rows: list[dict[str, Any]], th: float) -> dict[str, Any]:
        router.threshold = th
        y_true = [r["reference_label"] for r in rows]
        y_pred = [router.route(r["query"]).category for r in rows]
        n = len(y_true)
        k = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
        macro_f1 = float(sum(f1) / len(LABELS))
        return {
            "n": n,
            "k_correct": k,
            "accuracy": round(k / n, 4) if n else 0.0,
            "wilson_95ci_accuracy": wilson_ci(k, n),
            "macro_f1": round(macro_f1, 4),
            "per_class_f1": {lbl: round(float(f1[i]), 4) for i, lbl in enumerate(LABELS)},
            "per_class_support": {lbl: int(sup[i]) for i, lbl in enumerate(LABELS)},
        }

    sweep = {}
    for th in THRESHOLDS:
        m_ind = eval_track(ind_val, th)
        m_cln = eval_track(cln_val, th)
        m_cln_h = eval_track(cln_val_human_only, th)
        mean_macro_f1 = round((m_ind["macro_f1"] + m_cln["macro_f1"]) / 2.0, 4)
        sweep[f"{th:.2f}"] = {
            "constructed_in_domain_validation_human_verified": m_ind,
            "clinc150_validation_all": m_cln,
            "clinc150_validation_human_verified_only": m_cln_h,
            "mean_track_macro_f1": mean_macro_f1,
        }
    router.threshold = orig_th

    best_ind_th = max(THRESHOLDS, key=lambda th: (sweep[f"{th:.2f}"]["constructed_in_domain_validation_human_verified"]["macro_f1"], -abs(th - 0.30)))
    best_bal_th = max(THRESHOLDS, key=lambda th: (sweep[f"{th:.2f}"]["mean_track_macro_f1"], -abs(th - 0.30)))

    return {
        "split_evaluated": "validation_only_test_untouched",
        "router_threshold_modified": False,
        "current_semantic_router_py_threshold": orig_th,
        "validation_counts": {
            "constructed_in_domain_human_verified_n": len(ind_val),
            "constructed_in_domain_class_counts": dict(sorted(Counter(r["reference_label"] for r in ind_val).items())),
            "clinc150_validation_total_n": len(cln_val),
            "clinc150_validation_human_verified_n": len(cln_val_human_only),
            "clinc150_validation_class_counts": dict(sorted(Counter(r["reference_label"] for r in cln_val).items())),
        },
        "thresholds": sweep,
        "best_by_in_domain_macro_f1": best_ind_th,
        "best_by_mean_track_macro_f1": best_bal_th,
        "proposed_threshold": best_ind_th,
    }


def main() -> None:
    adj_v6 = load_jsonl(ADJ_V6_PATH)
    adj_v5 = load_jsonl(ADJ_V5_PATH)
    v5_status_map = {r["example_id"]: r for r in adj_v5}
    authored_rows = load_jsonl(AUTHORED_PATH)
    authored_map = {r["example_id"]: r for r in authored_rows}

    v1_rows = load_jsonl(V1_CLINC_PATH) + load_jsonl(V1_IND_PATH)
    v1_text_map = {r["text"].strip().casefold(): r for r in v1_rows}
    v1_ind_id_map = {r["example_id"]: r for r in load_jsonl(V1_IND_PATH)}

    unsure_ids = [r["blind_item_id"] for r in adj_v6 if r.get("is_unsure")]

    res_with_unsure = analyze_subset(
        "with_unsure", adj_v6, v5_status_map, authored_map, v1_text_map, v1_ind_id_map, exclude_unsure=False
    )
    res_excl_unsure = analyze_subset(
        "excluding_unsure", adj_v6, v5_status_map, authored_map, v1_text_map, v1_ind_id_map, exclude_unsure=True
    )

    # Disagreement export (with authored labels)
    disagreements = []
    for r in adj_v6:
        if r["source"] == "constructed_in_domain" and r["review_status"] == "human_verified":
            arec = authored_map[r["example_id"]]
            if r["human_label"] != arec["authored_intended_label"]:
                disagreements.append({
                    "item_id": r["blind_item_id"],
                    "my_label": r["human_label"],
                    "authored_label": arec["authored_intended_label"],
                    "my_reason": r["human_conditional_reason"] or "",
                    "authored_reason": arec.get("authored_conditional_reason") or "",
                    "source_split": r["source_split"],
                    "is_trap": arec.get("is_trap", False),
                    "query": r["query"],
                })
    disagreements.sort(key=lambda d: d["item_id"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    dis_csv = RESULTS_DIR / "human_authored_disagreements_v6.csv"
    with dis_csv.open("w", encoding="utf-8", newline="") as f:
        cols = ["item_id", "my_label", "authored_label", "my_reason", "authored_reason", "source_split", "is_trap", "query"]
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(disagreements)

    sweep_with = run_validation_threshold_sweep(adj_v6, exclude_unsure=False)
    sweep_excl = run_validation_threshold_sweep(adj_v6, exclude_unsure=True) if unsure_ids else sweep_with

    sweep_path = RESULTS_DIR / "router_threshold_sweep_v6_validation.json"
    sweep_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "unsure_count": len(unsure_ids),
        "with_unsure": sweep_with,
        "excluding_unsure": sweep_excl,
    }
    sweep_path.write_text(json.dumps(sweep_payload, indent=2) + "\n", encoding="utf-8")

    analysis_payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "unsure_count": len(unsure_ids),
        "unsure_item_ids": unsure_ids,
        "pre_declared_rule": "Where human label differs from authored intended label, human label is final (reference_label).",
        "with_unsure": res_with_unsure,
        "excluding_unsure": res_excl_unsure,
        "human_vs_authored_disagreement_count": len(disagreements),
        "disagreements_csv": str(dis_csv.relative_to(PROJECT_ROOT)),
        "threshold_sweep_file": str(sweep_path.relative_to(PROJECT_ROOT)),
    }
    analysis_json = RESULTS_DIR / "human_review_analysis_v6.json"
    analysis_json.write_text(json.dumps(analysis_payload, indent=2) + "\n", encoding="utf-8")

    # Write detailed human_review_report_v6.md
    w = res_with_unsure
    ha = w["1_in_domain_human_vs_authored"]
    pt_ind = w["2_and_3_per_track_vs_annotators"]["constructed_in_domain"]
    pt_cln = w["2_and_3_per_track_vs_annotators"]["clinc150"]
    ct = w["4_clinc_spotcheck_by_tier"]

    def fmt_acc(acc_obj: dict[str, Any]) -> str:
        ci = acc_obj["wilson_95ci_percent"]
        return f"`{acc_obj['k']}/{acc_obj['n']}` (`{acc_obj['percent']}%`, 95% Wilson CI `[{ci[0]}%, {ci[1]}%]`)"

    lines = [
        "# DORA Human Review & Benchmark Calibration Report (v6)",
        "",
        f"- **Generated UTC:** `{analysis_payload['created_at_utc']}`",
        f"- **Pre-declared Rule Applied:** On all items where human label differed from authored intended label (`{len(disagreements)}/{w['in_domain_n']}`), **human label is final** (`review_status=\"human_verified\"`, `reference_label_source=\"human\"`). Unlabelled items (`367` remaining `clinc150`) keep their LLM status (`llm_agreed` / `llm_majority`).",
        f"- **`unsure` Notes Count:** `{len(unsure_ids)}` (`0` rows had `unsure` in `notes`). Because `unsure_count=0`, the `with_unsure` (`n=90`, `n=40`) and `excluding_unsure` (`n=90`, `n=40`) cohorts are identical; both are recorded explicitly in `{analysis_json.relative_to(PROJECT_ROOT)}`.",
        "- **Test Split & Router Integrity:** Test split untouched; `benchmark_manifest.json` NOT frozen; `router/semantic_router.py` NOT edited (`threshold` stays `0.30` until author decision).",
        "",
        f"## 1. In-Domain (`n={w['in_domain_n']}`): Human Labels vs. Authored Intended Labels",
        f"- **Raw Agreement:** {fmt_acc(ha['accuracy_or_agreement'])}",
        f"- **Cohen's Kappa:** `{ha['cohens_kappa']}`",
        f"- **3x3 Confusion (`{ha['confusion_matrix_labels']}`, rows=Human, cols=Authored):** `{ha['confusion_matrix_human_rows_other_cols']}`",
        f"- **Human Class Distribution:** `{w['human_in_domain_class_distribution']}`",
        f"- **Disagreement Export (`{len(disagreements)}` items):** `{dis_csv.relative_to(PROJECT_ROOT)}`",
        "",
        "| Class | Human n | Authored n | Both | Union | Jaccard | Recall wrt Authored | Precision wrt Authored | One-vs-Rest Agree (Wilson 95% CI) | One-vs-Rest Kappa |",
        "|---|---:|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for c in LABELS:
        pc = ha["per_class"][c]
        jacc = f"{pc['jaccard_agreement']:.4f}" if pc["jaccard_agreement"] is not None else "N/A"
        # Note: in pair_metrics(human, authored), recall_wrt_human = P(authored==c | human==c) -> precision wrt authored; precision_wrt_human = P(human==c | authored==c) -> recall wrt authored
        lines.append(
            f"| `{c}` | {pc['human_count']} | {pc['other_count']} | {pc['both_count']} | {pc['union_count']} | {jacc} | "
            f"{fmt_acc(pc['precision_wrt_human'])} | {fmt_acc(pc['recall_wrt_human'])} | {fmt_acc(pc['one_vs_rest_agreement'])} | {pc['one_vs_rest_kappa']:.4f} |"
        )

    lines.extend([
        "",
        "## 2 & 3. Per-Annotator Agreement & Accuracy Against Human Labels (Per Track, Wilson 95% CIs)",
        "",
        f"### A. Constructed In-Domain Track (`n={w['in_domain_n']}`, Human Class Dist: `{w['human_in_domain_class_distribution']}`)",
        "| Source / Annotator | Accuracy (k/n, %, Wilson 95% CI) | Assigned n | Assigned-Only Acc | Cohen's Kappa | Confusion (`human rows x pred cols`) |",
        "|---|---|---:|---|---:|---|",
    ])
    for label_name, m in (
        ("Pass 1 (Phi-3.5 normalized)", pt_ind["pass_1_normalized"]),
        ("Pass 2 (Mistral-7B normalized)", pt_ind["pass_2_normalized"]),
        ("v1 Draft (text-matched subset)", pt_ind["v1_draft_matched_by_text"]),
        ("v1 Draft (by example_id, incl. 21 pre-rewrite texts)", pt_ind["v1_draft_matched_by_example_id_incl_pre_rewrite"]),
        ("Adjudicated v5 (all 90; needs_review=None)", pt_ind["adjudicated_v5"]),
    ):
        ao = m["assigned_only_agreement"]
        lines.append(
            f"| {label_name} | {fmt_acc(m['accuracy_or_agreement'])} | {m['n_assigned']} | "
            f"{ao['percent']}% (`{ao['k']}/{ao['n']}`, {ao['wilson_95ci_percent']}) | {m['cohens_kappa']:.4f} | `{m['confusion_matrix_human_rows_other_cols']}` |"
        )

    lines.extend([
        "",
        f"### B. CLINC150 Spot-Check Track (`n={w['clinc_spotcheck_n']}`, Human Class Dist: `{w['human_clinc_class_distribution']}`)",
        "| Source / Annotator | Accuracy (k/n, %, Wilson 95% CI) | Assigned n | Cohen's Kappa | Confusion (`human rows x pred cols`) |",
        "|---|---|---:|---:|---|",
    ])
    for label_name, m in (
        ("Pass 1 (Phi-3.5 normalized)", pt_cln["pass_1_normalized"]),
        ("Pass 2 (Mistral-7B normalized)", pt_cln["pass_2_normalized"]),
        ("v1 Draft", pt_cln["v1_draft"]),
        ("Adjudicated v5", pt_cln["adjudicated_v5"]),
    ):
        lines.append(
            f"| {label_name} | {fmt_acc(m['accuracy_or_agreement'])} | {m['n_assigned']} | {m['cohens_kappa']:.4f} | `{m['confusion_matrix_human_rows_other_cols']}` |"
        )

    lines.extend([
        "",
        "## 4. CLINC Spot-Check (`n=40`): Human Labels vs. Adjudicated v5 by Status Tier",
        f"- **`llm_agreed`:** {fmt_acc(ct['llm_agreed'])} | Mismatches: `{ct['llm_agreed']['mismatch_breakdown']}`",
        f"- **`llm_majority` (tie broken by v1 draft):** {fmt_acc(ct['llm_majority'])} | Mismatches: `{ct['llm_majority']['mismatch_breakdown']}`",
        f"- **Overall CLINC Spot-Check:** {fmt_acc(ct['overall'])}",
        "",
        "## 7. Validation-Only Threshold Sweep (`{0.20..0.50}`, Test Split Untouched, `semantic_router.py` Unedited)",
        f"- **In-Domain Validation Cohort:** `n={sweep_with['validation_counts']['constructed_in_domain_human_verified_n']}` (`100% human_verified`, class counts `{sweep_with['validation_counts']['constructed_in_domain_class_counts']}`).",
        f"- **CLINC Validation Cohort:** `n={sweep_with['validation_counts']['clinc150_validation_total_n']}` (`{sweep_with['validation_counts']['clinc150_validation_human_verified_n']}` `human_verified` + `120` `llm_agreed`/`llm_majority`, class counts `{sweep_with['validation_counts']['clinc150_validation_class_counts']}`).",
        "",
        "| Threshold | In-Domain Val Macro-F1 (n=30) | In-Domain Val Acc (Wilson 95% CI) | CLINC Val Macro-F1 (n=133) | CLINC Val Acc (Wilson 95% CI) | CLINC Human-Only Sub Macro-F1 (n=13) | Mean Track Macro-F1 |",
        "|---:|---:|---|---:|---|---:|---:|",
    ])
    for th in THRESHOLDS:
        row = sweep_with["thresholds"][f"{th:.2f}"]
        ind_m = row["constructed_in_domain_validation_human_verified"]
        cln_m = row["clinc150_validation_all"]
        clh_m = row["clinc150_validation_human_verified_only"]
        lines.append(
            f"| `{th:.2f}` | `{ind_m['macro_f1']:.4f}` | {ind_m['accuracy']*100:.2f}% ({[round(x*100,2) for x in ind_m['wilson_95ci_accuracy']]}) | "
            f"`{cln_m['macro_f1']:.4f}` | {cln_m['accuracy']*100:.2f}% ({[round(x*100,2) for x in cln_m['wilson_95ci_accuracy']]}) | "
            f"`{clh_m['macro_f1']:.4f}` | `{row['mean_track_macro_f1']:.4f}` |"
        )
    lines.extend([
        "",
        f"- **Best by In-Domain Validation Macro-F1:** `{sweep_with['best_by_in_domain_macro_f1']:.2f}`",
        f"- **Best by Mean Track Macro-F1:** `{sweep_with['best_by_mean_track_macro_f1']:.2f}`",
        f"- **PROPOSED Threshold (NOT Applied Yet):** `{sweep_with['proposed_threshold']:.2f}` (awaiting author decision before any change to `router/semantic_router.py` or benchmark freeze).",
        "",
    ])

    report_path = REPORTS_DIR / "human_review_report_v6.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # Print ONLY aggregate numeric summary to stdout (zero item texts or per-item labels)
    print(json.dumps({
        "unsure_count": len(unsure_ids),
        "in_domain_human_vs_authored": {
            "agree": ha["accuracy_or_agreement"],
            "kappa": ha["cohens_kappa"],
            "disagreements": len(disagreements),
        },
        "in_domain_annotators_acc_pct": {
            "pass_1": pt_ind["pass_1_normalized"]["accuracy_or_agreement"]["percent"],
            "pass_2": pt_ind["pass_2_normalized"]["accuracy_or_agreement"]["percent"],
            "v1_text_n69": pt_ind["v1_draft_matched_by_text"]["accuracy_or_agreement"]["percent"],
            "adj_v5_all90": pt_ind["adjudicated_v5"]["accuracy_or_agreement"]["percent"],
            "adj_v5_assigned64": pt_ind["adjudicated_v5"]["assigned_only_agreement"]["percent"],
        },
        "clinc_annotators_acc_pct": {
            "pass_1": pt_cln["pass_1_normalized"]["accuracy_or_agreement"]["percent"],
            "pass_2": pt_cln["pass_2_normalized"]["accuracy_or_agreement"]["percent"],
            "v1": pt_cln["v1_draft"]["accuracy_or_agreement"]["percent"],
            "adj_v5": pt_cln["adjudicated_v5"]["accuracy_or_agreement"]["percent"],
        },
        "clinc_tiers": {k: {"k": v["k"], "n": v["n"], "pct": v["percent"], "ci": v["wilson_95ci_percent"]} for k, v in ct.items()},
        "threshold_sweep_ind_macro_f1": {f"{th:.2f}": sweep_with["thresholds"][f"{th:.2f}"]["constructed_in_domain_validation_human_verified"]["macro_f1"] for th in THRESHOLDS},
        "threshold_sweep_clinc_macro_f1": {f"{th:.2f}": sweep_with["thresholds"][f"{th:.2f}"]["clinc150_validation_all"]["macro_f1"] for th in THRESHOLDS},
        "proposed_threshold": sweep_with["proposed_threshold"],
        "best_by_mean_track_macro_f1": sweep_with["best_by_mean_track_macro_f1"],
        "outputs": [
            str(dis_csv.relative_to(PROJECT_ROOT)),
            str(sweep_path.relative_to(PROJECT_ROOT)),
            str(analysis_json.relative_to(PROJECT_ROOT)),
            str(report_path.relative_to(PROJECT_ROOT)),
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
