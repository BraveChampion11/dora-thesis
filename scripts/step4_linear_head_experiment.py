#!/usr/bin/env python3
"""Step 4: Two-hour time-boxed linear-head router experiment on frozen MiniLM embeddings.

Label derivation (exclusively from dora_train.jsonl structure):
  - len(tool_calls) == 1 (category == 'tool_call') -> DIRECT (360)
  - len(tool_calls) >= 2 (category == 'multi_tool') -> DECOMPOSE (80)
  - len(tool_calls) == 0 (category in {'clarification', 'unsupported'}) -> CONDITIONAL (200)

Grouped CV pool:
  - dora_train.jsonl (n=640) + validation split ONLY of adjudicated_benchmark_v6.jsonl:
      * constructed_in_domain validation (n=30, 100% human_verified)
      * clinc150 validation (n=133)
  - Test data is NEVER loaded or accessed.
  - Union-Find clusters scenario group_ids / CLINC original intents AND any pairs with
    exact normalized text or MiniLM cosine similarity >= 0.80 so related items cannot cross folds.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from router.semantic_router import SemanticRouter

TRAIN_PATH = PROJECT_ROOT / "training" / "datasets" / "dora_train.jsonl"
ADJ_V6_PATH = PROJECT_ROOT / "evaluation" / "router_benchmark" / "adjudicated_benchmark_v6.jsonl"
WEIGHTS_OUT = PROJECT_ROOT / "router" / "linear_head_weights_v1.npz"
MODULE_PATH = PROJECT_ROOT / "router" / "linear_head_router_v1.py"
OUT_DIR = PROJECT_ROOT / "results" / "router" / "linear_head_experiment_v1"
REPORT_PATH = PROJECT_ROOT / "reports" / "step4_linear_head_experiment_v1.md"

CLASSES = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
IDX = {c: i for i, c in enumerate(CLASSES)}
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_train_label(row: dict[str, Any]) -> str:
    asst = [m for m in row["messages"] if m["role"] == "assistant"]
    if len(asst) != 1:
        raise ValueError(f"Expected 1 assistant message, got {len(asst)}")
    tc_n = len(asst[0].get("tool_calls") or [])
    cat = row["category"]
    if cat == "tool_call" and tc_n == 1:
        return "DIRECT"
    if cat == "multi_tool" and tc_n >= 2:
        return "DECOMPOSE"
    if cat in ("clarification", "unsupported") and tc_n == 0:
        return "CONDITIONAL"
    raise ValueError(f"Unexpected dora_train structure: category={cat!r}, tool_calls={tc_n}")


def build_merged_groups(
    items: list[dict[str, Any]], embs: np.ndarray, sim_thresh: float = 0.80
) -> tuple[list[int], dict[str, Any]]:
    n = len(items)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
            return True
        return False

    # 1. Union items sharing base_group (dora_train scenario group_id or CLINC original_label)
    by_base: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by_base.setdefault(it["base_group"], []).append(i)
    base_merges = 0
    for idxs in by_base.values():
        for j in idxs[1:]:
            if union(idxs[0], j):
                base_merges += 1

    # 2. Union exact normalized texts
    by_text: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by_text.setdefault(it["query"].strip().casefold(), []).append(i)
    text_merges = 0
    for idxs in by_text.values():
        for j in idxs[1:]:
            if union(idxs[0], j):
                text_merges += 1

    # 3. Union cosine similarity >= sim_thresh across all pairs
    sims = embs @ embs.T
    cos_merges = 0
    cross_source_merges = 0
    for i in range(n):
        hi = np.where(sims[i, i + 1 :] >= sim_thresh)[0]
        for off in hi:
            j = i + 1 + int(off)
            if union(i, j):
                cos_merges += 1
                if items[i]["source_track"] != items[j]["source_track"]:
                    cross_source_merges += 1

    roots = [find(i) for i in range(n)]
    uniq = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    group_ids = [uniq[r] for r in roots]
    stats = {
        "n_items": n,
        "base_groups": len(by_base),
        "merged_connected_components": len(uniq),
        "text_duplicate_merges": text_merges,
        "cosine_ge_0.80_merges": cos_merges,
        "cross_source_merges": cross_source_merges,
    }
    return group_ids, stats


def train_linear_head_torch(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    weight_decay: float,
    balanced: bool,
    epochs: int = 250,
    lr: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(SEED)
    X_t = torch.from_numpy(X_tr).float()
    y_t = torch.from_numpy(y_tr).long()

    if balanced:
        counts = np.bincount(y_tr, minlength=3).astype(np.float32)
        weights = len(y_tr) / (3.0 * np.maximum(counts, 1.0))
        criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    else:
        criterion = nn.CrossEntropyLoss()

    layer = nn.Linear(X_tr.shape[1], 3)
    opt = torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=weight_decay)

    layer.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = criterion(layer(X_t), y_t)
        loss.backward()
        opt.step()

    with torch.no_grad():
        W = layer.weight.detach().cpu().numpy().astype(np.float32)
        b = layer.bias.detach().cpu().numpy().astype(np.float32)
    return W, b


def predict_probs(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    logits = X @ W.T + b[None, :]
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def apply_threshold(probs: np.ndarray, tau: float) -> list[str]:
    preds = []
    for row in probs:
        best_i = int(np.argmax(row))
        if tau > 0.0 and float(row[best_i]) < tau:
            preds.append("CONDITIONAL")
        else:
            preds.append(CLASSES[best_i])
    return preds


def eval_predictions(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    acc = float(np.mean(np.array(y_true) == np.array(y_pred))) if y_true else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    return {
        "n": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "per_class": {
            c: {
                "precision": round(float(prec[i]), 4),
                "recall": round(float(rec[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(sup[i]),
            }
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": cm,
    }


def main() -> None:
    t_start = time.perf_counter()

    # 1. Load dora_train.jsonl (structural derivation)
    train_rows = [json.loads(l) for l in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    pool: list[dict[str, Any]] = []
    for i, r in enumerate(train_rows):
        pool.append({
            "uid": f"dora_train_{i:04d}",
            "query": r["messages"][0]["content"],
            "label": derive_train_label(r),
            "source_track": "dora_train",
            "base_group": f"train_{r['group_id']}",
        })

    # 2. Load validation split ONLY from adjudicated_benchmark_v6.jsonl (NEVER test!)
    adj_rows = [json.loads(l) for l in ADJ_V6_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in adj_rows:
        if r["source_split"] != "validation":
            continue
        if r["source"] == "constructed_in_domain":
            assert r["review_status"] == "human_verified"
            grp = f"ind_val_{r['example_id']}"
        else:
            grp = f"clinc_val_{r.get('original_label') or r['example_id']}"
        pool.append({
            "uid": r["example_id"],
            "query": r["query"],
            "label": r["reference_label"],
            "source_track": f"{r['source']}_validation",
            "base_group": grp,
        })

    # 3. Encode once using frozen all-MiniLM-L6-v2 on CPU
    encoder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    queries = [x["query"] for x in pool]
    embs = encoder.encode(queries, normalize_embeddings=True, batch_size=64, show_progress_bar=False).astype(np.float32)
    y_all = np.array([IDX[x["label"]] for x in pool], dtype=np.int64)

    groups, group_stats = build_merged_groups(pool, embs, sim_thresh=0.80)

    # 4. 5-fold StratifiedGroupKFold CV across hyperparameters
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(embs, y_all, groups))

    # Verify zero group leakage across every fold
    for tr_idx, va_idx in folds:
        g_tr = {groups[i] for i in tr_idx}
        g_va = {groups[i] for i in va_idx}
        assert len(g_tr & g_va) == 0

    ind_idx = [i for i, x in enumerate(pool) if x["source_track"] == "constructed_in_domain_validation"]
    cln_idx = [i for i, x in enumerate(pool) if x["source_track"] == "clinc150_validation"]
    trn_idx = [i for i, x in enumerate(pool) if x["source_track"] == "dora_train"]
    assert len(ind_idx) == 30 and len(cln_idx) == 133 and len(trn_idx) == 640

    grid_results = []
    best_cfg = None
    best_oof_probs = None
    best_score = -1.0

    for wd in (0.0, 1e-4, 1e-3, 1e-2, 1e-1):
        for balanced in (False, True):
            oof_probs = np.zeros((len(pool), 3), dtype=np.float32)
            for tr_idx, va_idx in folds:
                W, b = train_linear_head_torch(embs[tr_idx], y_all[tr_idx], weight_decay=wd, balanced=balanced)
                oof_probs[va_idx] = predict_probs(embs[va_idx], W, b)

            for tau in (0.0, 0.50, 0.60, 0.70, 0.80):
                oof_preds = apply_threshold(oof_probs, tau)
                m_ind = eval_predictions([pool[i]["label"] for i in ind_idx], [oof_preds[i] for i in ind_idx])
                m_cln = eval_predictions([pool[i]["label"] for i in cln_idx], [oof_preds[i] for i in cln_idx])
                m_trn = eval_predictions([pool[i]["label"] for i in trn_idx], [oof_preds[i] for i in trn_idx])
                mean_val_macro_f1 = round((m_ind["macro_f1"] + m_cln["macro_f1"]) / 2.0, 4)

                entry = {
                    "weight_decay": wd,
                    "class_weight": "balanced" if balanced else "uniform",
                    "prob_threshold": tau,
                    "mean_val_track_macro_f1": mean_val_macro_f1,
                    "constructed_in_domain_validation": m_ind,
                    "clinc150_validation": m_cln,
                    "dora_train_oof": m_trn,
                }
                grid_results.append(entry)

                # Rank exclusively on validation tracks (mean of in-domain val macro-F1 and CLINC val macro-F1)
                if mean_val_macro_f1 > best_score:
                    best_score = mean_val_macro_f1
                    best_cfg = entry
                    best_oof_probs = oof_probs.copy()

    # 5. Prototype baseline on exact same validation splits (threshold=0.30, unmodified)
    proto = SemanticRouter(device="cpu", verbose=False)
    assert proto.threshold == 0.30
    proto_ind = eval_predictions(
        [pool[i]["label"] for i in ind_idx],
        [proto.route(pool[i]["query"]).category for i in ind_idx],
    )
    proto_cln = eval_predictions(
        [pool[i]["label"] for i in cln_idx],
        [proto.route(pool[i]["query"]).category for i in cln_idx],
    )
    proto_mean = round((proto_ind["macro_f1"] + proto_cln["macro_f1"]) / 2.0, 4)

    # 6. Fit candidate final linear head on train+val CV pool (zero test data) with CV-selected config & preserve artifacts
    assert best_cfg is not None
    W_final, b_final = train_linear_head_torch(
        embs,
        y_all,
        weight_decay=best_cfg["weight_decay"],
        balanced=(best_cfg["class_weight"] == "balanced"),
    )
    np.savez(
        WEIGHTS_OUT,
        weight=W_final,
        bias=b_final,
        prob_threshold=np.array([best_cfg["prob_threshold"]], dtype=np.float32),
    )

    # Decision: must outperform prototype on validation macro-F1 (mean track AND no regression >0.01 on CLINC, or strict beat on both)
    ind_f1_best = best_cfg["constructed_in_domain_validation"]["macro_f1"]
    cln_f1_best = best_cfg["clinc150_validation"]["macro_f1"]
    beats_both = (ind_f1_best > proto_ind["macro_f1"]) and (cln_f1_best >= proto_cln["macro_f1"])
    beats_mean = best_cfg["mean_val_track_macro_f1"] > proto_mean
    # Strict policy: require beating prototype on BOTH tracks OR clearly improving mean without degrading either track
    adopt_decision = "ADOPT_AS_ALTERNATIVE_FOR_TEST" if (beats_both or (beats_mean and cln_f1_best >= proto_cln["macro_f1"] - 0.005 and ind_f1_best > proto_ind["macro_f1"])) else "REJECT_NEGATIVE_RESULT"

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed_sec,
        "architecture": "Frozen all-MiniLM-L6-v2 (384-dim L2-normalized) + PyTorch nn.Linear(384, 3)",
        "module_file": str(MODULE_PATH.relative_to(PROJECT_ROOT)),
        "module_sha256": sha256_file(MODULE_PATH),
        "weights_file": str(WEIGHTS_OUT.relative_to(PROJECT_ROOT)),
        "weights_sha256": sha256_file(WEIGHTS_OUT),
        "label_derivation": {
            "source": "training/datasets/dora_train.jsonl",
            "rules": {
                "DIRECT": "category == 'tool_call' and len(tool_calls) == 1 (n=360)",
                "DECOMPOSE": "category == 'multi_tool' and len(tool_calls) >= 2 (n=80)",
                "CONDITIONAL": "category in {'clarification', 'unsupported'} and len(tool_calls) == 0 (n=200)",
            },
            "pool_counts": dict(Counter(x["source_track"] for x in pool)),
        },
        "cv_methodology": {
            "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
            "group_dedup_stats": group_stats,
            "hyperparameters_searched": {
                "weight_decay": [0.0, 1e-4, 1e-3, 1e-2, 1e-1],
                "class_weight": ["uniform", "balanced"],
                "prob_threshold": [0.0, 0.50, 0.60, 0.70, 0.80],
                "epochs": 250,
                "lr": 0.05,
                "optimizer": "AdamW",
            },
        },
        "best_cv_config": best_cfg,
        "prototype_baseline_validation_th030": {
            "constructed_in_domain_validation": proto_ind,
            "clinc150_validation": proto_cln,
            "mean_val_track_macro_f1": proto_mean,
        },
        "decision": adopt_decision,
        "grid_results": grid_results,
    }
    (OUT_DIR / "linear_head_cv_results_v1.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        "# Step 4: Frozen-MiniLM Linear Head Router Experiment (v1)",
        "",
        f"- **Decision:** **`{adopt_decision}`** (Runtime: `{elapsed_sec}s`, strictly within 2h cap).",
        f"- **Architecture:** {summary['architecture']}",
        f"- **Module:** `{summary['module_file']}` (`SHA-256: {summary['module_sha256']}`)",
        f"- **Weights:** `{summary['weights_file']}` (`SHA-256: {summary['weights_sha256']}`)",
        "",
        "## Label Derivation & Limitations",
        "- `dora_train.jsonl` (`n=640`): derived exclusively from assistant `tool_calls` length and `category` field (`360` `DIRECT`, `80` `DECOMPOSE`, `200` `CONDITIONAL`). Zero router, Qwen, or LLM pseudo-labels used.",
        "- **Limitation:** `dora_train.jsonl` consists of synthetic template variations (`104` scenario groups) without `non_action_or_query` conversational chatter; therefore out-of-domain generalization still relies heavily on validation CLINC items in grouped CV.",
        f"- **Grouped CV Deduplication (`cos >= 0.80` + base groups):** `{group_stats}`.",
        "",
        "## Validation Comparison (OOF Linear Head vs. Prototype SemanticRouter @ 0.30)",
        f"- **Selected Linear Head Config:** `weight_decay={best_cfg['weight_decay']}`, `class_weight={best_cfg['class_weight']}`, `prob_threshold={best_cfg['prob_threshold']}`",
        "",
        "| Router | In-Domain Val Macro-F1 (n=30) | In-Domain Val Acc | CLINC Val Macro-F1 (n=133) | CLINC Val Acc | Mean Track Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Prototype `SemanticRouter` (`0.30`) | `{proto_ind['macro_f1']:.4f}` | `{proto_ind['accuracy']*100:.2f}%` | `{proto_cln['macro_f1']:.4f}` | `{proto_cln['accuracy']*100:.2f}%` | `{proto_mean:.4f}` |",
        f"| Candidate `LinearHeadRouterV1` (5-fold OOF) | `{ind_f1_best:.4f}` | `{best_cfg['constructed_in_domain_validation']['accuracy']*100:.2f}%` | `{cln_f1_best:.4f}` | `{best_cfg['clinc150_validation']['accuracy']*100:.2f}%` | `{best_cfg['mean_val_track_macro_f1']:.4f}` |",
    ]
    REPORT_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "decision": adopt_decision,
        "elapsed_seconds": elapsed_sec,
        "module_sha256": summary["module_sha256"],
        "weights_sha256": summary["weights_sha256"],
        "group_stats": group_stats,
        "proto_ind_f1": proto_ind["macro_f1"],
        "proto_cln_f1": proto_cln["macro_f1"],
        "proto_mean_f1": proto_mean,
        "linear_ind_f1": ind_f1_best,
        "linear_cln_f1": cln_f1_best,
        "linear_mean_f1": best_cfg["mean_val_track_macro_f1"],
        "best_cfg": {k: best_cfg[k] for k in ("weight_decay", "class_weight", "prob_threshold")},
    }, indent=2))


if __name__ == "__main__":
    main()
