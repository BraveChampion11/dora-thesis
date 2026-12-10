#!/usr/bin/env python3
"""Evaluate DORA routing methods: Keyword-only, MiniLM SemanticRouter, and Zero-shot Qwen2.5-3B.

Supports:
  --mode unit        : CPU unit tests on synthetic inputs (keyword + MiniLM + metric math)
  --mode validation  : Sweep threshold on validation splits & evaluate baselines on validation
  --mode test        : Evaluate on frozen test splits (enforces benchmark_manifest.json status == 'frozen')

Reports CLINC and in-domain tracks separately; never pools them.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dora_config import MODEL_NAME
from router.semantic_router import DECOMPOSE_MARKERS, SemanticRouter

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
OUT_DIR = PROJECT_ROOT / "results" / "router"
LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

_DIRECT_DOMAIN_KW_RE = re.compile(
    r"\b(?:event|events|calendar|meeting|appointment|reminder|reminders|remind|note|notes|task|tasks|todo|file|files|folder|directory)\b",
    re.IGNORECASE,
)
_DIRECT_VERB_RE = re.compile(
    r"\b(?:schedule|create|add|list|show|display|search|find|look|read|open|update|change|rename|move|delete|remove|complete|mark|finish|browse|print|pull)\b",
    re.IGNORECASE,
)
_DECOMPOSE_RE = re.compile("|".join(DECOMPOSE_MARKERS), re.IGNORECASE)

ZERO_SHOT_ROUTER_PROMPT = """Classify the user request into exactly one routing label: DIRECT, CONDITIONAL, or DECOMPOSE.
- DIRECT: one supported action (calendar, reminders, notes, tasks, files) with all required info present.
- CONDITIONAL: missing info, ambiguous, unsupported capability (email, weather, flights, timers, banking, etc.), or non-action query.
- DECOMPOSE: two or more distinct actions requiring separate operations.
Reply with ONLY one word: DIRECT, CONDITIONAL, or DECOMPOSE.

Request: {query}"""


def keyword_route(text: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    if _DECOMPOSE_RE.search(text):
        pred = "DECOMPOSE"
    elif _DIRECT_DOMAIN_KW_RE.search(text) and _DIRECT_VERB_RE.search(text):
        pred = "DIRECT"
    else:
        pred = "CONDITIONAL"
    return pred, (time.perf_counter() - t0) * 1000.0


def bootstrap_ci(y_true: list[str], y_pred: list[str], n_boot: int = 1000, seed: int = 42) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"accuracy_ci95": [0.0, 0.0], "macro_f1_ci95": [0.0, 0.0]}
    yt = np.array(y_true)
    yp = np.array(y_pred)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, pb = yt[idx], yp[idx]
        accs.append(float(np.mean(yb == pb)))
        _, _, f1, _ = precision_recall_fscore_support(yb, pb, labels=LABELS, average="macro", zero_division=0)
        f1s.append(float(f1))
    return {
        "accuracy_ci95": [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)],
        "macro_f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }


def compute_classification_metrics(y_true: list[str], y_pred: list[str], latencies_ms: list[float]) -> dict[str, Any]:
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
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    cis = bootstrap_ci(y_true, y_pred)

    arr = np.array(latencies_ms, dtype=float) if latencies_ms else np.array([0.0])
    return {
        "n": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "bootstrap_95ci": cis,
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": cm,
        "latency_ms": {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
        },
    }


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def error_category(ref_lbl: str, pred_lbl: str) -> str:
    mapping = {
        ("DIRECT", "CONDITIONAL"): "over_abstention_DIRECT_to_CONDITIONAL",
        ("DIRECT", "DECOMPOSE"): "false_compound_split_DIRECT_to_DECOMPOSE",
        ("CONDITIONAL", "DIRECT"): "unsafe_passthrough_CONDITIONAL_to_DIRECT",
        ("CONDITIONAL", "DECOMPOSE"): "unsafe_compound_passthrough_CONDITIONAL_to_DECOMPOSE",
        ("DECOMPOSE", "DIRECT"): "missed_compound_DECOMPOSE_to_DIRECT",
        ("DECOMPOSE", "CONDITIONAL"): "abstained_compound_DECOMPOSE_to_CONDITIONAL",
    }
    return mapping.get((ref_lbl, pred_lbl), f"{ref_lbl}_to_{pred_lbl}")


PUBLIC_ADJ_V6_SHA256 = "a0fe732dc198ce825505217621fd892a32dcb47f69349f7d5c5b9f1e31d8fbf3"


def resolve_adjudicated_benchmark_path() -> tuple[Path, str, str | None]:
    """Use local frozen benchmark if present, else fall back to sanitized public copy."""
    raw_path = RB_DIR / "adjudicated_benchmark_v6.jsonl"
    if raw_path.exists():
        return raw_path, "evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl", None
    pub_path = RB_DIR / "adjudicated_benchmark_v6_public.jsonl"
    if pub_path.exists():
        return pub_path, "evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl", PUBLIC_ADJ_V6_SHA256
    raise FileNotFoundError(f"Missing adjudicated benchmark: {raw_path} (and public copy {pub_path})")


def load_benchmark_records(split: str, source_filter: str | None = None) -> list[dict]:
    adj_path, _, _ = resolve_adjudicated_benchmark_path()
    rows = []
    for line in adj_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["source_split"] != split:
            continue
        if source_filter and r["source"] != source_filter:
            continue
        lbl = r.get("reference_label") or r.get("human_label") or r.get("adjudicated_label")
        if lbl in LABELS:
            rows.append({**r, "ref_label": lbl})
    return rows


def run_minilm_with_threshold(router: Any, queries: list[str], threshold: float | None = None) -> tuple[list[str], list[float], list[dict]]:
    orig = router.threshold
    if threshold is not None:
        router.threshold = threshold
    preds, lats, diags = [], [], []
    router.route("Warmup request for calendar")
    for q in queries:
        res = router.route(q)
        preds.append(res.category)
        lats.append(res.latency_ms)
        diags.append({
            "method": res.method,
            "score": round(float(res.score), 4),
            "all_scores": {k: round(float(v), 4) for k, v in (res.all_scores or {}).items()},
            "reason": res.reason,
        })
    router.threshold = orig
    return preds, lats, diags


def run_qwen_router(queries: list[str]) -> tuple[list[str], list[float], float]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for zero-shot Qwen router baseline.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
    model.eval()

    def infer_one(q: str) -> tuple[str, float]:
        msg = [{"role": "user", "content": ZERO_SHOT_ROUTER_PROMPT.format(query=q)}]
        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        inp = tokenizer(prompt, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=10, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        txt = tokenizer.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
        for lbl in LABELS:
            if lbl in txt:
                return lbl, ms
        return "CONDITIONAL", ms

    infer_one("Warmup query")
    torch.cuda.reset_peak_memory_stats()
    preds, lats = [], []
    for q in queries:
        p, ms = infer_one(q)
        preds.append(p)
        lats.append(ms)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return preds, lats, round(peak_gb, 3)


def run_unit_tests() -> None:
    synthetic = [
        ("Schedule a meeting with Ahmed tomorrow at 3pm", "DIRECT"),
        ("List all my tasks", "DIRECT"),
        ("Remind me about the thing", "CONDITIONAL"),
        ("Create a note and add a task", "DECOMPOSE"),
        ("Create a note about research and development", "DIRECT"),
    ]
    queries = [q for q, _ in synthetic]
    y_true = [y for _, y in synthetic]

    kw_preds, kw_lats = zip(*(keyword_route(q) for q in queries))
    kw_m = compute_classification_metrics(y_true, list(kw_preds), list(kw_lats))
    assert kw_m["n"] == 5 and len(kw_m["confusion_matrix"]) == 3

    router_cpu = SemanticRouter(device="cpu", verbose=False)
    ml_preds, ml_lats, _ = run_minilm_with_threshold(router_cpu, queries, 0.40)
    ml_m = compute_classification_metrics(y_true, ml_preds, ml_lats)
    assert ml_m["n"] == 5 and ml_m["latency_ms"]["mean"] > 0.0
    print("evaluate_router.py CPU unit tests PASSED:", {"kw_acc": kw_m["accuracy"], "minilm_acc": ml_m["accuracy"]})


def evaluate_split(split: str, out_tag: str, tuned_threshold: float | None = None, include_linear_head: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"router_eval_{split}_{out_tag}.json"
    csv_path = OUT_DIR / f"router_eval_{split}_{out_tag}_predictions.csv"
    mis_csv_path = OUT_DIR / f"router_eval_{split}_{out_tag}_misrouted.csv"
    mis_json_path = OUT_DIR / f"router_eval_{split}_{out_tag}_misrouted.json"
    for p in (json_path, csv_path, mis_csv_path, mis_json_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing test/val output: {p}")

    router_cpu = SemanticRouter(device="cpu", verbose=False)
    router_gpu = SemanticRouter(device="cuda", verbose=False) if torch.cuda.is_available() else None

    lin_cpu = lin_gpu = None
    if include_linear_head:
        from router.linear_head_router_v1 import LinearHeadRouterV1
        lin_cpu = LinearHeadRouterV1(device="cpu", verbose=False)
        lin_gpu = LinearHeadRouterV1(device="cuda", verbose=False) if torch.cuda.is_available() else None

    tracks = {
        "clinc150": load_benchmark_records(split, "clinc150"),
        "constructed_in_domain": load_benchmark_records(split, "constructed_in_domain"),
    }

    adj_path, adj_rel, _ = resolve_adjudicated_benchmark_path()
    summary: dict[str, Any] = {
        "split": split,
        "adjudicated_file": adj_rel,
        "adjudicated_sha256": sha256_file(adj_path),
        "semantic_router_sha256": sha256_file(PROJECT_ROOT / "router" / "semantic_router.py"),
        "tracks": {},
    }
    all_pred_rows: list[dict[str, Any]] = []
    misrouted_rows: list[dict[str, Any]] = []

    best_thresh = tuned_threshold if tuned_threshold is not None else 0.30
    if split == "validation":
        sweep_results = {}
        for track_name, rows in tracks.items():
            queries = [r["query"] for r in rows]
            y_true = [r["ref_label"] for r in rows]
            sweep_results[track_name] = {}
            for th in THRESHOLDS:
                preds, lats, _ = run_minilm_with_threshold(router_cpu, queries, th)
                m = compute_classification_metrics(y_true, preds, lats)
                sweep_results[track_name][str(th)] = {
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                }
        best_thresh = max(
            THRESHOLDS,
            key=lambda th: (sweep_results["constructed_in_domain"][str(th)]["macro_f1"], -abs(th - 0.40)),
        )
        summary["threshold_sweep"] = sweep_results
        summary["selected_threshold"] = best_thresh

    for track_name, rows in tracks.items():
        queries = [r["query"] for r in rows]
        y_true = [r["ref_label"] for r in rows]

        kw_res = [keyword_route(q) for q in queries]
        kw_preds = [x[0] for x in kw_res]
        kw_lats = [x[1] for x in kw_res]

        ml_cpu_preds, ml_cpu_lats, ml_diags = run_minilm_with_threshold(router_cpu, queries, best_thresh)
        ml_gpu_preds, ml_gpu_lats, _ = (
            run_minilm_with_threshold(router_gpu, queries, best_thresh) if router_gpu else (ml_cpu_preds, ml_cpu_lats, ml_diags)
        )
        qwen_preds, qwen_lats, qwen_peak_gb = run_qwen_router(queries)

        track_dict: dict[str, Any] = {
            "threshold_used": best_thresh,
            "keyword_only": compute_classification_metrics(y_true, kw_preds, kw_lats),
            "minilm_cpu": compute_classification_metrics(y_true, ml_cpu_preds, ml_cpu_lats),
            "minilm_gpu": compute_classification_metrics(y_true, ml_gpu_preds, ml_gpu_lats),
            "qwen_zero_shot_gpu": {
                **compute_classification_metrics(y_true, qwen_preds, qwen_lats),
                "peak_gpu_memory_gb": qwen_peak_gb,
            },
        }
        lin_cpu_preds = lin_cpu_lats = lin_diags = None
        if lin_cpu is not None:
            lin_cpu_preds, lin_cpu_lats, lin_diags = run_minilm_with_threshold(lin_cpu, queries, None)
            lin_gpu_preds, lin_gpu_lats, _ = (
                run_minilm_with_threshold(lin_gpu, queries, None) if lin_gpu else (lin_cpu_preds, lin_cpu_lats, lin_diags)
            )
            track_dict["linear_head_v1_cpu"] = compute_classification_metrics(y_true, lin_cpu_preds, lin_cpu_lats)
            track_dict["linear_head_v1_gpu"] = compute_classification_metrics(y_true, lin_gpu_preds, lin_gpu_lats)

        summary["tracks"][track_name] = track_dict

        for i, r in enumerate(rows):
            row_out = {
                "track": track_name,
                "split": split,
                "example_id": r["example_id"],
                "query": r["query"],
                "ref_label": y_true[i],
                "review_status": r.get("review_status"),
                "reference_label_source": r.get("reference_label_source"),
                "is_trap": r.get("is_trap", False),
                "keyword_pred": kw_preds[i],
                "minilm_pred": ml_cpu_preds[i],
                "qwen_pred": qwen_preds[i],
                "kw_ms": round(kw_lats[i], 3),
                "minilm_cpu_ms": round(ml_cpu_lats[i], 3),
                "minilm_gpu_ms": round(ml_gpu_lats[i], 3),
                "qwen_gpu_ms": round(qwen_lats[i], 3),
            }
            if lin_cpu_preds is not None:
                row_out["linear_head_pred"] = lin_cpu_preds[i]
                row_out["linear_head_cpu_ms"] = round(lin_cpu_lats[i], 3)
            all_pred_rows.append(row_out)

            for rname, plist, diag_list in (
                ("minilm_prototype_th030", ml_cpu_preds, ml_diags),
                ("keyword_only", kw_preds, None),
                ("qwen_zero_shot_gpu", qwen_preds, None),
                *(
                    [("linear_head_v1", lin_cpu_preds, lin_diags)]
                    if lin_cpu_preds is not None else []
                ),
            ):
                if plist[i] != y_true[i]:
                    d = diag_list[i] if diag_list else {}
                    misrouted_rows.append({
                        "router_name": rname,
                        "track": track_name,
                        "item_id": r.get("blind_item_id") or r["example_id"],
                        "example_id": r["example_id"],
                        "query": r["query"],
                        "reference_label": y_true[i],
                        "predicted_label": plist[i],
                        "error_category": error_category(y_true[i], plist[i]),
                        "route_method": d.get("method", rname),
                        "winning_score": d.get("score"),
                        "all_scores": json.dumps(d.get("all_scores")) if d.get("all_scores") else "",
                        "diagnostic_reason": d.get("reason", ""),
                        "is_trap": r.get("is_trap", False),
                        "review_status": r.get("review_status"),
                        "reference_label_source": r.get("reference_label_source"),
                    })

    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_pred_rows)
    if misrouted_rows:
        with mis_csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(misrouted_rows[0].keys()))
            writer.writeheader()
            writer.writerows(misrouted_rows)
        mis_json_path.write_text(json.dumps(misrouted_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}, {csv_path}, and {mis_csv_path} ({len(misrouted_rows)} misrouted rows)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["unit", "validation", "test"], required=True)
    parser.add_argument("--out-tag", default="v1")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--include-linear-head", action="store_true")
    args = parser.parse_args()

    if args.mode == "unit":
        run_unit_tests()
        return

    if args.mode == "test":
        manifest = json.loads((RB_DIR / "benchmark_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "frozen":
            raise PermissionError(
                f"Refusing to run test evaluation: benchmark_manifest.json status is {manifest.get('status')!r}, not 'frozen'."
            )
        # Verify dataset and router hashes match frozen manifest (or sanitized public benchmark digest)
        adj_path, adj_rel, pub_sha = resolve_adjudicated_benchmark_path()
        sr_rel = "router/semantic_router.py"
        expected_adj_sha = pub_sha if pub_sha is not None else manifest["tracked_files"][adj_rel]["sha256"]
        if sha256_file(adj_path) != expected_adj_sha:
            raise RuntimeError(f"Hash mismatch vs frozen manifest for {adj_rel}")
        if sha256_file(PROJECT_ROOT / sr_rel) != manifest["tracked_files"][sr_rel]["sha256"]:
            raise RuntimeError(f"Hash mismatch vs frozen manifest for {sr_rel}")

    evaluate_split(args.mode, args.out_tag, tuned_threshold=args.threshold, include_linear_head=args.include_linear_head)


if __name__ == "__main__":
    main()
