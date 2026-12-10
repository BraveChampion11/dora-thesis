#!/usr/bin/env python3
"""Controlled centroid-dilution & anchor experiment on validation data ONLY.

Evaluates 5 configurations without modifying router/semantic_router.py or touching test data:
  1. v1_baseline                : Current SemanticRouter prototype baseline
  2. v2_domain_subcentroids     : Per-domain DIRECT sub-centroids (5 domain means, max over domains)
  3. v3_max_anchor              : Maximum-anchor (1-NN) similarity across all anchors per class
  4. v4_neutral_conditional     : Domain-neutral CONDITIONAL anchors (zero DORA domain nouns)
  5. v5_subcentroids_neutral_cond: Exploratory combination of v2 + v4

Outputs to results/router/router_architecture_experiment_v1/ (refuses overwrite).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from router.semantic_router import MODEL_NAME, SemanticRouter
from router.semantic_router_variants_v1 import (
    DOMAIN_NEUTRAL_CONDITIONAL_ANCHORS,
    DIRECT_DOMAIN_ANCHOR_SLICES,
    ExperimentalSemanticRouter,
)

ADJ_V6_PATH = PROJECT_ROOT / "evaluation" / "router_benchmark" / "adjudicated_benchmark_v6.jsonl"
DORA_VAL_PATH = PROJECT_ROOT / "training" / "datasets" / "dora_validation.jsonl"
OUT_DIR = PROJECT_ROOT / "results" / "router" / "router_architecture_experiment_v1"

LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
VARIANTS = [
    "v1_baseline",
    "v2_domain_subcentroids",
    "v3_max_anchor",
    "v4_neutral_conditional",
    "v5_subcentroids_neutral_cond",
]
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55]
SEED = 42
N_BOOT = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dora_val_route(rec: dict[str, Any]) -> str:
    cat = rec["category"]
    if cat == "tool_call":
        return "DIRECT"
    if cat == "multi_tool":
        return "DECOMPOSE"
    return "CONDITIONAL"


def extract_user_text(rec: dict[str, Any]) -> str:
    for msg in rec["messages"]:
        if msg["role"] == "user":
            return msg["content"]
    raise ValueError("Missing user message")


def compute_metrics(y_true: list[str], y_pred: list[str], latencies_ms: list[float] | None = None) -> dict[str, Any]:
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(LABELS)
    }
    macro_f1 = float(np.mean(f1))
    present_idx = [i for i in range(len(LABELS)) if sup[i] > 0]
    present_macro_f1 = float(np.mean([f1[i] for i in present_idx])) if present_idx else 0.0
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()

    # False abstention on executable (DIRECT + DECOMPOSE -> CONDITIONAL)
    exec_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t in ("DIRECT", "DECOMPOSE")]
    false_abst_n = sum(1 for t, p in exec_pairs if p == "CONDITIONAL")
    false_abst_rate = (false_abst_n / len(exec_pairs)) if exec_pairs else None

    dir_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t == "DIRECT"]
    dir_false_abst_n = sum(1 for t, p in dir_pairs if p == "CONDITIONAL")
    dir_false_abst_rate = (dir_false_abst_n / len(dir_pairs)) if dir_pairs else None

    # Inappropriate execution pass-through (CONDITIONAL -> DIRECT or DECOMPOSE)
    cond_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t == "CONDITIONAL"]
    inapp_n = sum(1 for t, p in cond_pairs if p in ("DIRECT", "DECOMPOSE"))
    inapp_rate = (inapp_n / len(cond_pairs)) if cond_pairs else None

    res: dict[str, Any] = {
        "n": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "present_class_macro_f1": round(present_macro_f1, 4),
        "present_classes": int(len(present_idx)),
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm,
        "executable_n": len(exec_pairs),
        "false_abstentions_n": false_abst_n,
        "false_abstention_rate": round(false_abst_rate, 4) if false_abst_rate is not None else None,
        "direct_n": len(dir_pairs),
        "direct_false_abstentions_n": dir_false_abst_n,
        "direct_false_abstention_rate": round(dir_false_abst_rate, 4) if dir_false_abst_rate is not None else None,
        "conditional_n": len(cond_pairs),
        "inappropriate_exec_n": inapp_n,
        "inappropriate_exec_rate": round(inapp_rate, 4) if inapp_rate is not None else None,
    }
    if latencies_ms:
        arr = np.array(latencies_ms, dtype=float)
        res["latency_ms"] = {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
        }
    return res


def paired_bootstrap_macro_f1(
    y_true: list[str],
    pred_alt: list[str],
    pred_ref: list[str],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    l2i = {lbl: idx for idx, lbl in enumerate(LABELS)}
    yt = np.array([l2i[x] for x in y_true], dtype=np.int64)
    pa = np.array([l2i[x] for x in pred_alt], dtype=np.int64)
    pr = np.array([l2i[x] for x in pred_ref], dtype=np.int64)

    def _mf1(t: np.ndarray, p: np.ndarray) -> float:
        total = 0.0
        for c in (0, 1, 2):
            tp = float(np.sum((t == c) & (p == c)))
            fp = float(np.sum((t != c) & (p == c)))
            fn = float(np.sum((t == c) & (p != c)))
            denom = 2.0 * tp + fp + fn
            total += (2.0 * tp / denom) if denom > 0.0 else 0.0
        return total / 3.0

    obs_alt = _mf1(yt, pa)
    obs_ref = _mf1(yt, pr)
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = _mf1(yt[idx], pa[idx]) - _mf1(yt[idx], pr[idx])
    ci_lo = float(np.percentile(diffs, 2.5))
    ci_hi = float(np.percentile(diffs, 97.5))
    return {
        "n": n,
        "alt_macro_f1": round(obs_alt, 4),
        "ref_macro_f1": round(obs_ref, 4),
        "diff_alt_minus_ref": round(obs_alt - obs_ref, 4),
        "bootstrap_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "significant_diff_from_baseline": not (ci_lo <= 0.0 <= ci_hi),
        "significant_improvement": bool(ci_lo > 0.0),
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_files = {
        "json": OUT_DIR / "experiment_results.json",
        "th030_csv": OUT_DIR / "variant_comparison_th030.csv",
        "sweep_csv": OUT_DIR / "threshold_sweep_validation.csv",
        "preds_csv": OUT_DIR / "predictions_validation.csv",
        "meta_json": OUT_DIR / "run_metadata.json",
    }
    for p in out_files.values():
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {p}")

    # Load strictly validation splits (never load or inspect test split)
    adj_rows = [json.loads(l) for l in ADJ_V6_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    val_cohorts: dict[str, list[dict[str, str]]] = {
        "constructed_in_domain_val": [
            {
                "id": r["example_id"],
                "query": r["query"],
                "label": r["reference_label"],
                "tier": r["review_status"],
            }
            for r in adj_rows
            if r["source"] == "constructed_in_domain" and r["source_split"] == "validation"
        ],
        "clinc150_val": [
            {
                "id": r["example_id"],
                "query": r["query"],
                "label": r["reference_label"],
                "tier": r["review_status"],
            }
            for r in adj_rows
            if r["source"] == "clinc150" and r["source_split"] == "validation"
        ],
        "dora_synthetic_val": [
            {
                "id": f"DVAL_{i:03d}_{r.get('group_id', '')}",
                "query": extract_user_text(r),
                "label": dora_val_route(r),
                "tier": "synthetic_structural",
            }
            for i, r in enumerate(
                (json.loads(l) for l in DORA_VAL_PATH.read_text(encoding="utf-8").splitlines() if l.strip()),
                1,
            )
        ],
    }

    assert len(val_cohorts["constructed_in_domain_val"]) == 30
    assert len(val_cohorts["clinc150_val"]) == 133
    assert len(val_cohorts["dora_synthetic_val"]) == 80

    # Verify v1_baseline exactly reproduces canonical SemanticRouter at th=0.30
    canonical_router = SemanticRouter(confidence_threshold=0.30, device="cpu", verbose=False)
    shared_cpu_model = canonical_router.model
    exp_v1 = ExperimentalSemanticRouter(variant="v1_baseline", confidence_threshold=0.30, model=shared_cpu_model, device="cpu")
    for cname, items in val_cohorts.items():
        for item in items:
            r_can = canonical_router.route(item["query"])
            r_v1 = exp_v1.route(item["query"])
            if r_can.category != r_v1.category or abs(r_can.score - r_v1.score) > 1e-4:
                raise AssertionError(f"v1_baseline mismatch on {cname}/{item['id']}: {r_can} vs {r_v1}")
    print("Verified: v1_baseline matches router/semantic_router.py 100% across all 243 validation queries.", flush=True)

    # Instantiate CPU and (if available) GPU routers
    cpu_routers = {
        v: ExperimentalSemanticRouter(variant=v, confidence_threshold=0.30, model=shared_cpu_model, device="cpu")
        for v in VARIANTS
    }
    has_gpu = torch.cuda.is_available()
    gpu_routers: dict[str, ExperimentalSemanticRouter] = {}
    if has_gpu:
        shared_gpu_model = SentenceTransformer(MODEL_NAME, device="cuda")
        gpu_routers = {
            v: ExperimentalSemanticRouter(variant=v, confidence_threshold=0.30, model=shared_gpu_model, device="cuda")
            for v in VARIANTS
        }

    # Warm-up CPU & GPU
    for v in VARIANTS:
        cpu_routers[v].route("Warmup schedule a meeting tomorrow at 3pm")
        if has_gpu:
            gpu_routers[v].route("Warmup schedule a meeting tomorrow at 3pm")
            torch.cuda.synchronize()

    # Primary comparison at fixed threshold = 0.30 + latency profiling
    th030_results: dict[str, dict[str, Any]] = {}
    th030_csv_rows: list[dict[str, Any]] = []
    pred_csv_rows: list[dict[str, Any]] = []
    baseline_preds_th030: dict[str, list[str]] = {}

    for cname, items in val_cohorts.items():
        th030_results[cname] = {}
        y_true = [it["label"] for it in items]
        for v in VARIANTS:
            r_cpu = cpu_routers[v]
            r_cpu.threshold = 0.30
            yp, lats_cpu, results_obj = [], [], []
            for it in items:
                res = r_cpu.route(it["query"])
                yp.append(res.category)
                lats_cpu.append(res.latency_ms)
                results_obj.append(res)
                pred_csv_rows.append({
                    "cohort": cname,
                    "variant": v,
                    "threshold": 0.30,
                    "id": it["id"],
                    "tier": it["tier"],
                    "expected_label": it["label"],
                    "predicted_label": res.category,
                    "correct": res.category == it["label"],
                    "method": res.method,
                    "score": round(res.score, 4),
                    "score_DIRECT": round(res.all_scores.get("DIRECT", 0.0), 4) if res.all_scores else "",
                    "score_CONDITIONAL": round(res.all_scores.get("CONDITIONAL", 0.0), 4) if res.all_scores else "",
                    "score_DECOMPOSE": round(res.all_scores.get("DECOMPOSE", 0.0), 4) if res.all_scores else "",
                    "query": it["query"],
                })

            metrics = compute_metrics(y_true, yp, lats_cpu)
            if has_gpu:
                r_gpu = gpu_routers[v]
                r_gpu.threshold = 0.30
                lats_gpu = []
                for it in items:
                    torch.cuda.synchronize()
                    res_g = r_gpu.route(it["query"])
                    torch.cuda.synchronize()
                    lats_gpu.append(res_g.latency_ms)
                arr_g = np.array(lats_gpu, dtype=float)
                metrics["gpu_latency_ms"] = {
                    "mean": round(float(np.mean(arr_g)), 3),
                    "median": round(float(np.median(arr_g)), 3),
                    "p95": round(float(np.percentile(arr_g, 95)), 3),
                }

            if v == "v1_baseline":
                baseline_preds_th030[cname] = yp
                metrics["vs_baseline_bootstrap"] = None
            else:
                metrics["vs_baseline_bootstrap"] = paired_bootstrap_macro_f1(y_true, yp, baseline_preds_th030[cname])

            th030_results[cname][v] = metrics
            th030_csv_rows.append({
                "cohort": cname,
                "n": len(items),
                "variant": v,
                "threshold": 0.30,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "present_macro_f1": metrics["present_class_macro_f1"],
                "direct_precision": metrics["per_class"]["DIRECT"]["precision"],
                "direct_recall": metrics["per_class"]["DIRECT"]["recall"],
                "direct_f1": metrics["per_class"]["DIRECT"]["f1"],
                "conditional_precision": metrics["per_class"]["CONDITIONAL"]["precision"],
                "conditional_recall": metrics["per_class"]["CONDITIONAL"]["recall"],
                "conditional_f1": metrics["per_class"]["CONDITIONAL"]["f1"],
                "decompose_precision": metrics["per_class"]["DECOMPOSE"]["precision"],
                "decompose_recall": metrics["per_class"]["DECOMPOSE"]["recall"],
                "decompose_f1": metrics["per_class"]["DECOMPOSE"]["f1"],
                "false_abstention_rate": metrics["false_abstention_rate"],
                "direct_false_abstention_rate": metrics["direct_false_abstention_rate"],
                "inappropriate_exec_rate": metrics["inappropriate_exec_rate"],
                "cpu_lat_mean_ms": metrics["latency_ms"]["mean"],
                "cpu_lat_p95_ms": metrics["latency_ms"]["p95"],
                "gpu_lat_mean_ms": metrics.get("gpu_latency_ms", {}).get("mean"),
                "boot_diff_vs_v1": (metrics["vs_baseline_bootstrap"] or {}).get("diff_alt_minus_ref"),
                "boot_ci_low": ((metrics["vs_baseline_bootstrap"] or {}).get("bootstrap_95ci") or [None, None])[0],
                "boot_ci_high": ((metrics["vs_baseline_bootstrap"] or {}).get("bootstrap_95ci") or [None, None])[1],
            })

    # Validation-only threshold sweep across all variants & thresholds
    sweep_rows: list[dict[str, Any]] = []
    sweep_nested: dict[str, dict[str, dict[str, Any]]] = {c: {v: {} for v in VARIANTS} for c in val_cohorts}

    # Pre-encode once to reuse route logic cleanly (actually calling route() with varying threshold is <0.5s!)
    for cname, items in val_cohorts.items():
        y_true = [it["label"] for it in items]
        for v in VARIANTS:
            r_cpu = cpu_routers[v]
            for th in THRESHOLDS:
                r_cpu.threshold = th
                yp = [r_cpu.route(it["query"]).category for it in items]
                m = compute_metrics(y_true, yp)
                boot = paired_bootstrap_macro_f1(y_true, yp, baseline_preds_th030[cname])
                m["vs_v1_th030_bootstrap"] = boot
                sweep_nested[cname][v][f"{th:.2f}"] = m
                sweep_rows.append({
                    "cohort": cname,
                    "n": len(items),
                    "variant": v,
                    "threshold": f"{th:.2f}",
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "direct_recall": m["per_class"]["DIRECT"]["recall"],
                    "conditional_recall": m["per_class"]["CONDITIONAL"]["recall"],
                    "decompose_recall": m["per_class"]["DECOMPOSE"]["recall"],
                    "false_abstention_rate": m["false_abstention_rate"],
                    "inappropriate_exec_rate": m["inappropriate_exec_rate"],
                    "diff_vs_v1_th030": boot["diff_alt_minus_ref"],
                    "boot_ci_low": boot["bootstrap_95ci"][0],
                    "boot_ci_high": boot["bootstrap_95ci"][1],
                    "sig_improve_over_v1_th030": boot["significant_improvement"],
                })

    # Save files
    payload = {
        "experiment": "router_architecture_experiment_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "validation_only": True,
        "variants": VARIANTS,
        "thresholds_swept": THRESHOLDS,
        "cohorts": {k: {"n": len(v)} for k, v in val_cohorts.items()},
        "th030_comparison": th030_results,
        "validation_threshold_sweep": sweep_nested,
    }
    out_files["json"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for path, rows_list in (
        (out_files["th030_csv"], th030_csv_rows),
        (out_files["sweep_csv"], sweep_rows),
        (out_files["preds_csv"], pred_csv_rows),
    ):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_list[0].keys()))
            writer.writeheader()
            writer.writerows(rows_list)

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "n_boot": N_BOOT,
        "semantic_router_file": "router/semantic_router.py",
        "semantic_router_sha256": sha256_file(PROJECT_ROOT / "router" / "semantic_router.py"),
        "variants_module_file": "router/semantic_router_variants_v1.py",
        "variants_module_sha256": sha256_file(PROJECT_ROOT / "router" / "semantic_router_variants_v1.py"),
        "adjudicated_v6_sha256": sha256_file(ADJ_V6_PATH),
        "dora_validation_sha256": sha256_file(DORA_VAL_PATH),
        "direct_domain_anchor_counts": {k: len(v) for k, v in DIRECT_DOMAIN_ANCHOR_SLICES.items()},
        "domain_neutral_conditional_anchors": DOMAIN_NEUTRAL_CONDITIONAL_ANCHORS,
        "torch_version": torch.__version__,
        "cuda_available": has_gpu,
        "cuda_device": torch.cuda.get_device_name(0) if has_gpu else None,
    }
    out_files["meta_json"].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Saved all experiment outputs to {OUT_DIR}")
    for cname in val_cohorts:
        print(f"\n=== {cname} (th=0.30) ===")
        for v in VARIANTS:
            m = th030_results[cname][v]
            print(
                f"  {v:28s} | Acc={m['accuracy']:.4f} F1={m['macro_f1']:.4f} "
                f"DirP/R/F1={m['per_class']['DIRECT']['precision']:.3f}/{m['per_class']['DIRECT']['recall']:.3f}/{m['per_class']['DIRECT']['f1']:.3f} "
                f"CondR={m['per_class']['CONDITIONAL']['recall']:.3f} DecR={m['per_class']['DECOMPOSE']['recall']:.3f} "
                f"FA={m['false_abstention_rate']} InappExec={m['inappropriate_exec_rate']} CPU={m['latency_ms']['mean']:.2f}ms"
            )


if __name__ == "__main__":
    main()
