#!/usr/bin/env python3
"""Final frozen test evaluation: Candidate (v2_domain_subcentroids @ 0.40) vs Baseline (v1 @ 0.30).

Strict integrity guarantees:
  - Enforces benchmark_manifest.json status == 'frozen' and SHA-256 verification before any evaluation.
  - Never modifies source routers, anchors, thresholds, datasets, manifests, or existing results.
  - Saves all new artifacts exclusively into results/final_test_evaluation_v7_candidate/ (refuses overwrite).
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
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from dora.pipeline import Pipeline
from dora_config import ADAPTER_DIR, BENCHMARK_PATH, DO_SAMPLE, MAX_NEW_TOKENS, MODEL_NAME
from evaluate_pipeline_baselines import GEN_EVAL_PATH, evaluate_condition
from evaluate_router import LABELS, bootstrap_ci
from router.semantic_router import MODEL_NAME as ROUTER_MODEL_NAME, SemanticRouter
from router.semantic_router_variants_v1 import ExperimentalSemanticRouter

OUT_DIR = PROJECT_ROOT / "results" / "final_test_evaluation_v7_candidate"
RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
MANIFEST_PATH = RB_DIR / "benchmark_manifest.json"
PUBLIC_ADJ_V6_SHA256 = "a0fe732dc198ce825505217621fd892a32dcb47f69349f7d5c5b9f1e31d8fbf3"
ADJ_V6_PATH = (
    RB_DIR / "adjudicated_benchmark_v6.jsonl"
    if (RB_DIR / "adjudicated_benchmark_v6.jsonl").exists()
    else RB_DIR / "adjudicated_benchmark_v6_public.jsonl"
)
BASELINE_V6_TEST_JSON = PROJECT_ROOT / "results" / "router" / "router_eval_test_v6_final.json"
BASELINE_V6_TEST_CSV = PROJECT_ROOT / "results" / "router" / "router_eval_test_v6_final_predictions.csv"

SEED = 42
BOOT_PAIR = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_integrity_gates() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("status") != "frozen":
        raise PermissionError(f"Manifest status must be 'frozen', got {manifest.get('status')!r}")

    tracked_to_check = [
        "router/semantic_router.py",
        "dora_config.py",
        "evaluation/schemas/tool_schemas.py",
    ]
    hashes: dict[str, str] = {}
    raw_adj_rel = "evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl"
    raw_adj_path = PROJECT_ROOT / raw_adj_rel
    if raw_adj_path.exists():
        actual = sha256_file(raw_adj_path)
        expected = manifest["tracked_files"][raw_adj_rel]["sha256"]
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {raw_adj_rel}: actual={actual} != manifest={expected}")
        hashes[raw_adj_rel] = actual
    else:
        pub_adj_rel = "evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl"
        pub_adj_path = PROJECT_ROOT / pub_adj_rel
        if not pub_adj_path.exists():
            raise FileNotFoundError(f"Missing both {raw_adj_path} and {pub_adj_path}")
        actual = sha256_file(pub_adj_path)
        if actual != PUBLIC_ADJ_V6_SHA256:
            raise RuntimeError(f"SHA-256 mismatch for {pub_adj_rel}: actual={actual} != expected={PUBLIC_ADJ_V6_SHA256}")
        hashes[pub_adj_rel] = actual
    for rel in tracked_to_check:
        actual = sha256_file(PROJECT_ROOT / rel)
        expected = manifest["tracked_files"][rel]["sha256"]
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: actual={actual} != manifest={expected}")
        hashes[rel] = actual

    for extra_rel in (
        "router/semantic_router_variants_v1.py",
        "dora/pipeline.py",
        "evaluation/evaluate_router.py",
        "evaluation/evaluate_pipeline_baselines.py",
        "evaluation/datasets/base_eval_50.json",
        "evaluation/datasets/generalization_eval_45.json",
        "evaluation/router_benchmark/benchmark_manifest.json",
    ):
        hashes[extra_rel] = sha256_file(PROJECT_ROOT / extra_rel)
    return {"manifest_spec_version": manifest.get("spec_version"), "hashes": hashes}


def paired_bootstrap_macro_f1(
    y_true: list[str], pred_alt: list[str], pred_ref: list[str], n_boot: int = BOOT_PAIR, seed: int = SEED
) -> dict[str, Any]:
    l2i = {lbl: i for i, lbl in enumerate(LABELS)}
    yt = np.array([l2i[x] for x in y_true], dtype=np.int64)
    pa = np.array([l2i[x] for x in pred_alt], dtype=np.int64)
    pr = np.array([l2i[x] for x in pred_ref], dtype=np.int64)

    def _mf1(t: np.ndarray, p: np.ndarray) -> float:
        tot = 0.0
        for c in (0, 1, 2):
            tp = float(np.sum((t == c) & (p == c)))
            fp = float(np.sum((t != c) & (p == c)))
            fn = float(np.sum((t == c) & (p != c)))
            den = 2.0 * tp + fp + fn
            tot += (2.0 * tp / den) if den > 0.0 else 0.0
        return tot / 3.0

    obs_alt, obs_ref = _mf1(yt, pa), _mf1(yt, pr)
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = _mf1(yt[idx], pa[idx]) - _mf1(yt[idx], pr[idx])
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "n": n,
        "alt_macro_f1": round(obs_alt, 4),
        "ref_macro_f1": round(obs_ref, 4),
        "diff_alt_minus_ref": round(obs_alt - obs_ref, 4),
        "bootstrap_95ci": [round(lo, 4), round(hi, 4)],
        "significant_diff": not (lo <= 0.0 <= hi),
        "significant_improvement": bool(lo > 0.0),
    }


def compute_full_router_metrics(
    y_true: list[str], y_pred: list[str], lats_ms: list[float] | None = None
) -> dict[str, Any]:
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
    pres_idx = [i for i in range(len(LABELS)) if sup[i] > 0]
    pres_macro = float(np.mean([f1[i] for i in pres_idx])) if pres_idx else 0.0
    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    cis = bootstrap_ci(y_true, y_pred, n_boot=1000, seed=SEED)

    exec_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t in ("DIRECT", "DECOMPOSE")]
    fa_n = sum(1 for _, p in exec_pairs if p == "CONDITIONAL")
    dir_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t == "DIRECT"]
    dir_fa_n = sum(1 for _, p in dir_pairs if p == "CONDITIONAL")
    cond_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t == "CONDITIONAL"]
    inapp_n = sum(1 for _, p in cond_pairs if p in ("DIRECT", "DECOMPOSE"))

    out: dict[str, Any] = {
        "n": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "present_class_macro_f1": round(pres_macro, 4),
        "bootstrap_95ci": cis,
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm,
        "executable_n": len(exec_pairs),
        "false_abstentions_n": fa_n,
        "false_abstention_rate": round(fa_n / len(exec_pairs), 4) if exec_pairs else None,
        "direct_n": len(dir_pairs),
        "direct_false_abstentions_n": dir_fa_n,
        "direct_false_abstention_rate": round(dir_fa_n / len(dir_pairs), 4) if dir_pairs else None,
        "conditional_n": len(cond_pairs),
        "inappropriate_exec_n": inapp_n,
        "inappropriate_exec_rate": round(inapp_n / len(cond_pairs), 4) if cond_pairs else None,
    }
    if lats_ms:
        arr = np.array(lats_ms, dtype=float)
        out["latency_ms"] = {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
        }
    return out


def router_metrics_from_pipeline_rows(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows or rows[0]["predicted_route"] == "NONE":
        return None
    yt = [r["expected_route"] for r in rows]
    yp = [r["predicted_route"] for r in rows]
    rlats = [float(r["router_ms"]) for r in rows]
    return compute_full_router_metrics(yt, yp, rlats)


def run_router_test_comparison() -> dict[str, Any]:
    adj_rows = [json.loads(l) for l in ADJ_V6_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    test_tracks = {
        "clinc150": [r for r in adj_rows if r["source"] == "clinc150" and r["source_split"] == "test"],
        "constructed_in_domain": [
            r for r in adj_rows if r["source"] == "constructed_in_domain" and r["source_split"] == "test"
        ],
    }
    assert len(test_tracks["clinc150"]) == 274
    assert len(test_tracks["constructed_in_domain"]) == 60

    can_cpu = SemanticRouter(confidence_threshold=0.30, device="cpu", verbose=False)
    shared_cpu_model = can_cpu.model
    base_cpu = ExperimentalSemanticRouter("v1_baseline", confidence_threshold=0.30, model=shared_cpu_model, device="cpu")
    cand_cpu = ExperimentalSemanticRouter("v2_domain_subcentroids", confidence_threshold=0.40, model=shared_cpu_model, device="cpu")

    has_gpu = torch.cuda.is_available()
    base_gpu = cand_gpu = None
    if has_gpu:
        shared_gpu_model = SentenceTransformer(ROUTER_MODEL_NAME, device="cuda")
        base_gpu = ExperimentalSemanticRouter("v1_baseline", confidence_threshold=0.30, model=shared_gpu_model, device="cuda")
        cand_gpu = ExperimentalSemanticRouter("v2_domain_subcentroids", confidence_threshold=0.40, model=shared_gpu_model, device="cuda")

    # Warmup
    for r in (can_cpu, base_cpu, cand_cpu):
        r.route("Warmup schedule meeting tomorrow at 3pm")
    if has_gpu:
        for r in (base_gpu, cand_gpu):
            r.route("Warmup schedule meeting tomorrow at 3pm")
            torch.cuda.synchronize()

    # Cross-check v1_baseline vs saved v6_final test predictions (strict reproducibility verification)
    saved_v6_preds = {
        (r["track"], r["example_id"]): r["minilm_pred"]
        for r in csv.DictReader(BASELINE_V6_TEST_CSV.open("r", encoding="utf-8"))
    }
    saved_v6_summary = json.loads(BASELINE_V6_TEST_JSON.read_text(encoding="utf-8"))

    pred_rows: list[dict[str, Any]] = []
    diff_rows: list[dict[str, Any]] = []
    misrouted_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"tracks": {}}

    for track_name, rows in test_tracks.items():
        y_true = [r["reference_label"] for r in rows]
        base_preds, base_cpu_lats, base_res = [], [], []
        cand_preds, cand_cpu_lats, cand_res = [], [], []

        for r in rows:
            rb = base_cpu.route(r["query"])
            rc = cand_cpu.route(r["query"])
            # Assert exact match against canonical SemanticRouter and saved Step 5 predictions
            rcan = can_cpu.route(r["query"])
            if rb.category != rcan.category or abs(rb.score - rcan.score) > 1e-4:
                raise AssertionError(f"Baseline drift on {track_name}/{r['example_id']}")
            if saved_v6_preds[(track_name, r["example_id"])] != rb.category:
                raise AssertionError(f"Saved v6_final mismatch on {track_name}/{r['example_id']}")

            base_preds.append(rb.category)
            base_cpu_lats.append(rb.latency_ms)
            base_res.append(rb)
            cand_preds.append(rc.category)
            cand_cpu_lats.append(rc.latency_ms)
            cand_res.append(rc)

        base_gpu_lats, cand_gpu_lats = [], []
        if has_gpu:
            for r in rows:
                torch.cuda.synchronize()
                base_gpu_lats.append(base_gpu.route(r["query"]).latency_ms)
                torch.cuda.synchronize()
                cand_gpu_lats.append(cand_gpu.route(r["query"]).latency_ms)
                torch.cuda.synchronize()

        base_m = compute_full_router_metrics(y_true, base_preds, base_cpu_lats)
        cand_m = compute_full_router_metrics(y_true, cand_preds, cand_cpu_lats)
        if has_gpu:
            base_m["gpu_latency_ms"] = {
                "mean": round(float(np.mean(base_gpu_lats)), 3),
                "median": round(float(np.median(base_gpu_lats)), 3),
                "p95": round(float(np.percentile(base_gpu_lats, 95)), 3),
            }
            cand_m["gpu_latency_ms"] = {
                "mean": round(float(np.mean(cand_gpu_lats)), 3),
                "median": round(float(np.median(cand_gpu_lats)), 3),
                "p95": round(float(np.percentile(cand_gpu_lats, 95)), 3),
            }

        paired_boot = paired_bootstrap_macro_f1(y_true, cand_preds, base_preds)

        # Tier breakdown on CLINC150 test
        tier_metrics = {}
        if track_name == "clinc150":
            for tier in ("human_verified", "llm_agreed", "llm_majority"):
                idx = [i for i, rr in enumerate(rows) if rr.get("review_status") == tier]
                yt_t = [y_true[i] for i in idx]
                bp_t = [base_preds[i] for i in idx]
                cp_t = [cand_preds[i] for i in idx]
                tier_metrics[tier] = {
                    "n": len(idx),
                    "baseline_v1_th030": compute_full_router_metrics(yt_t, bp_t),
                    "candidate_v2_th040": compute_full_router_metrics(yt_t, cp_t),
                    "paired_bootstrap": paired_bootstrap_macro_f1(yt_t, cp_t, bp_t),
                }

        # Reference non-MiniLM baselines from frozen v6_final test JSON
        v6_t = saved_v6_summary["tracks"][track_name]
        summary["tracks"][track_name] = {
            "n": len(rows),
            "baseline_v1_th030": base_m,
            "candidate_v2_th040": cand_m,
            "paired_bootstrap_candidate_vs_baseline": paired_boot,
            "reference_v6_baselines": {
                k: v6_t[k] for k in ("keyword_only", "qwen_zero_shot_gpu", "linear_head_v1_cpu") if k in v6_t
            },
            **({"tier_breakdown": tier_metrics} if tier_metrics else {}),
        }

        for i, r in enumerate(rows):
            rb, rc = base_res[i], cand_res[i]
            changed = rb.category != rc.category
            row_d = {
                "track": track_name,
                "example_id": r["example_id"],
                "review_status": r.get("review_status"),
                "reference_label": y_true[i],
                "baseline_pred": rb.category,
                "baseline_correct": rb.category == y_true[i],
                "baseline_score": round(rb.score, 4),
                "baseline_all_scores": json.dumps({k: round(v, 4) for k, v in rb.all_scores.items()}),
                "candidate_pred": rc.category,
                "candidate_correct": rc.category == y_true[i],
                "candidate_score": round(rc.score, 4),
                "candidate_all_scores": json.dumps({k: round(v, 4) for k, v in rc.all_scores.items()}),
                "changed": changed,
                "baseline_cpu_ms": round(base_cpu_lats[i], 3),
                "candidate_cpu_ms": round(cand_cpu_lats[i], 3),
                "query": r["query"],
            }
            pred_rows.append(row_d)
            if changed:
                outcome = (
                    "fixed_by_candidate"
                    if (not row_d["baseline_correct"] and row_d["candidate_correct"])
                    else "broken_by_candidate"
                    if (row_d["baseline_correct"] and not row_d["candidate_correct"])
                    else "both_wrong_changed"
                )
                diff_rows.append({**row_d, "diff_outcome": outcome})
            if not row_d["candidate_correct"]:
                misrouted_rows.append({"model": "candidate_v2_th040", **row_d})
            if not row_d["baseline_correct"]:
                misrouted_rows.append({"model": "baseline_v1_th030", **row_d})

    return {
        "summary": summary,
        "pred_rows": pred_rows,
        "diff_rows": diff_rows,
        "misrouted_rows": misrouted_rows,
    }


def run_pipeline_comparison() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for complete pipeline evaluation.")

    lora_tok = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    if lora_tok.pad_token_id is None:
        lora_tok.pad_token = lora_tok.eos_token
    base_for_lora = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
    lora_model = PeftModel.from_pretrained(base_for_lora, ADAPTER_DIR)
    lora_model.eval()

    can_router = SemanticRouter(confidence_threshold=0.30, device="cpu", verbose=False)
    cand_router = ExperimentalSemanticRouter(
        variant="v2_domain_subcentroids", confidence_threshold=0.40, model=can_router.model, device="cpu"
    )

    cases_50 = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))["cases"]
    rows_50, sum_50, router_sum_50 = [], {}, {}
    for cond, mode, rtr in (
        ("full_dora_candidate_v2_th040", "full_dora", cand_router),
        ("full_dora_baseline_v1_th030", "full_dora", can_router),
        ("baseline_a_generative_router", "generative_router", None),
        ("baseline_b_single_agent", "single_agent", None),
    ):
        pipe = Pipeline(
            mode=mode,
            router=rtr,
            router_device="cpu",
            router_threshold=(0.40 if rtr is cand_router else 0.30),
            short_circuit_conditional=True,
            model=lora_model,
            tokenizer=lora_tok,
        )
        rows, summ = evaluate_condition(pipe, cases_50, cond)
        rows_50.extend(rows)
        sum_50[cond] = summ
        router_sum_50[cond] = router_metrics_from_pipeline_rows(rows)

    cases_gen = json.loads(GEN_EVAL_PATH.read_text(encoding="utf-8"))["cases"]
    rows_gen, sum_gen, router_sum_gen = [], {}, {}
    for cond, mode, rtr in (
        ("full_dora_candidate_v2_th040", "full_dora", cand_router),
        ("full_dora_baseline_v1_th030", "full_dora", can_router),
        ("lora_single_agent", "single_agent", None),
    ):
        pipe = Pipeline(
            mode=mode,
            router=rtr,
            router_device="cpu",
            router_threshold=(0.40 if rtr is cand_router else 0.30),
            short_circuit_conditional=True,
            model=lora_model,
            tokenizer=lora_tok,
        )
        rows, summ = evaluate_condition(pipe, cases_gen, cond)
        rows_gen.extend(rows)
        sum_gen[cond] = summ
        router_sum_gen[cond] = router_metrics_from_pipeline_rows(rows)

    del lora_model, base_for_lora
    torch.cuda.empty_cache()

    base_tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    if base_tok.pad_token_id is None:
        base_tok.pad_token = base_tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
    base_model.eval()
    pipe_base = Pipeline(
        mode="single_agent", use_lora=False, short_circuit_conditional=True, model=base_model, tokenizer=base_tok
    )
    rows_b, sum_b = evaluate_condition(pipe_base, cases_gen, "base_qwen_single_agent")
    rows_gen.extend(rows_b)
    sum_gen["base_qwen_single_agent"] = sum_b
    router_sum_gen["base_qwen_single_agent"] = None

    return {
        "base_eval_50": {"metrics": sum_50, "router_classification": router_sum_50, "rows": rows_50},
        "generalization_45": {"metrics": sum_gen, "router_classification": router_sum_gen, "rows": rows_gen},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    expected_files = [
        OUT_DIR / "router_test_comparison.json",
        OUT_DIR / "router_test_predictions.csv",
        OUT_DIR / "router_test_differences.csv",
        OUT_DIR / "router_test_misrouted.csv",
        OUT_DIR / "pipeline_base50_comparison.json",
        OUT_DIR / "pipeline_base50_predictions.csv",
        OUT_DIR / "generalization_45_comparison.json",
        OUT_DIR / "generalization_45_predictions.csv",
        OUT_DIR / "reproducibility_metadata.json",
    ]
    for p in expected_files:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {p}")

    integrity = verify_integrity_gates()
    print("Integrity gates passed (manifest frozen & all SHA-256 verified).", flush=True)

    rtr_res = run_router_test_comparison()
    print("Router benchmark test evaluation complete.", flush=True)

    pipe_res = run_pipeline_comparison()
    print("Complete pipeline comparison (base_eval_50 & generalization_45) complete.", flush=True)

    (OUT_DIR / "router_test_comparison.json").write_text(
        json.dumps(rtr_res["summary"], indent=2) + "\n", encoding="utf-8"
    )
    write_csv(OUT_DIR / "router_test_predictions.csv", rtr_res["pred_rows"])
    write_csv(OUT_DIR / "router_test_differences.csv", rtr_res["diff_rows"])
    write_csv(OUT_DIR / "router_test_misrouted.csv", rtr_res["misrouted_rows"])

    (OUT_DIR / "pipeline_base50_comparison.json").write_text(
        json.dumps(
            {
                "metrics": pipe_res["base_eval_50"]["metrics"],
                "router_classification": pipe_res["base_eval_50"]["router_classification"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(OUT_DIR / "pipeline_base50_predictions.csv", pipe_res["base_eval_50"]["rows"])

    (OUT_DIR / "generalization_45_comparison.json").write_text(
        json.dumps(
            {
                "metrics": pipe_res["generalization_45"]["metrics"],
                "router_classification": pipe_res["generalization_45"]["router_classification"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(OUT_DIR / "generalization_45_predictions.csv", pipe_res["generalization_45"]["rows"])

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "candidate_config": {"variant": "v2_domain_subcentroids", "threshold": 0.40},
        "baseline_config": {"variant": "v1_baseline", "threshold": 0.30},
        "short_circuit_conditional": True,
        "executor_model": MODEL_NAME,
        "adapter_dir": str(ADAPTER_DIR.relative_to(PROJECT_ROOT)),
        "do_sample": DO_SAMPLE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "integrity": integrity,
    }
    (OUT_DIR / "reproducibility_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"All final test evaluation outputs written cleanly to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
