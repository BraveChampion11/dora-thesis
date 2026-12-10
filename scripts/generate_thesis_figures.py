#!/usr/bin/env python3
"""Programmatically generate thesis-ready figures (PNG + PDF + SVG) from saved JSON/CSV results.

Never generates illustrative or fabricated numbers. Only plots figures whose source result
files exist on disk and skips/reports any unpopulated experiments.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
})


def is_benchmark_frozen() -> bool:
    mf = PROJECT_ROOT / "evaluation" / "router_benchmark" / "benchmark_manifest.json"
    if not mf.is_file():
        return False
    return json.loads(mf.read_text(encoding="utf-8")).get("status") == "frozen"


def save_fig(fig: plt.Figure, stem: str) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not is_benchmark_frozen():
        fig.text(
            0.5, 0.5, "DRAFT (PRE-FREEZE)",
            fontsize=28, color="#DC2626", alpha=0.18,
            ha="center", va="center", rotation=24, fontweight="bold",
        )
        fig.text(
            0.99, 0.99, "DRAFT (Pre-Freeze)",
            fontsize=8.0, color="#B91C1C", ha="right", va="top", fontweight="bold",
        )
    saved = []
    for ext in ("png", "pdf", "svg"):
        p = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300 if ext == "png" else None)
        saved.append(str(p.relative_to(PROJECT_ROOT)))
    plt.close(fig)
    return saved


def plot_training_loss() -> list[str]:
    path = PROJECT_ROOT / "checkpoints" / "dora_lora" / "epoch_history.json"
    if not path.is_file():
        return []
    hist = json.loads(path.read_text(encoding="utf-8"))
    epochs = [h["epoch"] for h in hist]
    train_loss = [h["train_loss"] for h in hist]
    val_loss = [h["validation_loss"] for h in hist]

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, label="Training loss (n=640)")
    ax.plot(epochs, val_loss, marker="s", linewidth=2, label="Validation loss (n=80)")
    best_idx = int(np.argmin(val_loss))
    ax.scatter([epochs[best_idx]], [val_loss[best_idx]], s=90, zorder=5, color="red",
               label=f"Best checkpoint (Epoch {epochs[best_idx]}, val={val_loss[best_idx]:.4f})")
    ax.set_title("DORA QLoRA Training vs. Validation Loss Across Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (Assistant-Only)")
    ax.set_xticks(epochs)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True)
    return save_fig(fig, "fig1_training_val_loss")


def plot_executor_comparison() -> list[str]:
    b50 = PROJECT_ROOT / "results" / "unified_v2" / "base_qwen_50" / "base_qwen_50_metrics.json"
    l50 = PROJECT_ROOT / "results" / "unified_v2" / "lora_qwen_50" / "lora_qwen_50_metrics.json"
    bh = PROJECT_ROOT / "results" / "unified_v2" / "base_qwen_heldout" / "base_qwen_heldout_metrics.json"
    lh = PROJECT_ROOT / "results" / "unified_v2" / "lora_qwen_heldout" / "lora_qwen_heldout_metrics.json"
    if not all(p.is_file() for p in (b50, l50, bh, lh)):
        return []

    m_b50 = json.loads(b50.read_text(encoding="utf-8"))
    m_l50 = json.loads(l50.read_text(encoding="utf-8"))
    m_bh = json.loads(bh.read_text(encoding="utf-8"))
    m_lh = json.loads(lh.read_text(encoding="utf-8"))

    metrics_keys = [
        ("Tool Selection", "tool_selection_accuracy_percent"),
        ("Strict Tool Exec", "strict_tool_execution_accuracy_percent"),
        ("Safe No-Tool", "safe_no_tool_rate_percent"),
        ("Overall Strict", "overall_strict_action_accuracy_percent"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    x = np.arange(len(metrics_keys))
    w = 0.35

    for ax, title, mb, ml, n in (
        (axes[0], "base_eval_50 (n=50)", m_b50, m_l50, 50),
        (axes[1], "dora_test synthetic (n=80, 13 scenarios)", m_bh, m_lh, 80),
    ):
        vb = [mb[k] for _, k in metrics_keys]
        vl = [ml[k] for _, k in metrics_keys]
        bars1 = ax.bar(x - w / 2, vb, w, label="Base Qwen2.5-3B")
        bars2 = ax.bar(x + w / 2, vl, w, label="Qwen2.5-3B + Epoch-1 LoRA")
        for b in list(bars1) + list(bars2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in metrics_keys], rotation=15, ha="right")
        ax.set_ylim(0, 112)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].set_ylabel("Percentage (%)")
    axes[1].legend(loc="lower right", frameon=True)
    fig.suptitle("Base vs. LoRA Executor Performance Under Unified Strict Scorer")
    return save_fig(fig, "fig2_base_vs_lora_executor")


def plot_router_threshold_and_confusion() -> list[str]:
    saved: list[str] = []
    val_files = sorted(p for p in (PROJECT_ROOT / "results" / "router").glob("router_eval_validation_*.json") if not p.name.endswith("_misrouted.json"))
    test_files = sorted(p for p in (PROJECT_ROOT / "results" / "router").glob("router_eval_test_*.json") if not p.name.endswith("_misrouted.json"))
    step2_path = PROJECT_ROOT / "results" / "router" / "threshold_decision_step2_v6.json"
    arch_exp_path = PROJECT_ROOT / "results" / "router" / "router_architecture_experiment_v1" / "experiment_results.json"

    if step2_path.is_file() and arch_exp_path.is_file():
        sdata = json.loads(step2_path.read_text(encoding="utf-8"))
        adata = json.loads(arch_exp_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=True)
        for track_name, label_t in (("constructed_in_domain", "In-Domain Val (n=30)"), ("clinc150", "CLINC150 Val (n=133)")):
            trows = [r for r in sdata["sensitivity_table"] if r["track"] == track_name]
            axes[0].plot([float(r["threshold"]) for r in trows], [float(r["macro_f1"]) for r in trows], marker="o", linewidth=2, label=label_t)
        axes[0].axvline(0.30, color="gray", linestyle="--", label="Baseline retained = 0.30")
        axes[0].set_title("Baseline v1 (Single Centroid): Step 2 Sweep")
        axes[0].set_xlabel("Confidence Threshold")
        axes[0].set_ylabel("Macro-F1")
        axes[0].set_ylim(0, 1.05)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(frameon=True, fontsize=8.5)

        sw = adata["validation_threshold_sweep"]
        ths = [float(t) for t in adata["thresholds_swept"]]
        for cname, label_c in (("constructed_in_domain_val", "In-Domain Val (n=30)"), ("clinc150_val", "CLINC150 Val (n=133)")):
            f1s = [sw[cname]["v2_domain_subcentroids"][f"{t:.2f}"]["macro_f1"] for t in ths]
            axes[1].plot(ths, f1s, marker="s", linewidth=2, label=label_c)
        axes[1].axvline(0.40, color="#DC2626", linestyle="--", label="Candidate selected = 0.40")
        axes[1].set_title("Candidate v2 (Domain Sub-Centroids): Val Sweep")
        axes[1].set_xlabel("Confidence Threshold")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(frameon=True, fontsize=8.5)
        fig.suptitle("Validation-Only Threshold Selection: Baseline (0.30) vs. Candidate (0.40)")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        saved.extend(save_fig(fig, "fig3_router_threshold_sweep"))
    elif step2_path.is_file():
        sdata = json.loads(step2_path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for track_name in ("constructed_in_domain", "clinc150"):
            trows = [r for r in sdata["sensitivity_table"] if r["track"] == track_name]
            ths = [float(r["threshold"]) for r in trows]
            f1s = [float(r["macro_f1"]) for r in trows]
            n_val = trows[0]["n"] if trows else 0
            ax.plot(ths, f1s, marker="o", linewidth=2, label=f"{track_name} (n={n_val})")
        ax.axvline(sdata["retained_threshold"], color="gray", linestyle="--", label=f"Retained threshold = {sdata['retained_threshold']:.2f}")
        ax.set_title("MiniLM SemanticRouter Validation Threshold Sensitivity (v6)")
        ax.set_xlabel("Cosine Similarity Confidence Threshold")
        ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True)
        saved.extend(save_fig(fig, "fig3_router_threshold_sweep"))
    elif val_files:
        vdata = json.loads(val_files[-1].read_text(encoding="utf-8"))
        sweep = vdata.get("threshold_sweep", {})
        if sweep:
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            for track_name, sdict in sweep.items():
                ths = sorted(float(k) for k in sdict.keys())
                f1s = [sdict[str(t)]["macro_f1"] for t in ths]
                n_val = vdata["tracks"][track_name]["minilm_cpu"]["n"]
                ax.plot(ths, f1s, marker="o", linewidth=2, label=f"{track_name} (n={n_val})")
            sel = vdata.get("selected_threshold")
            if sel is not None:
                ax.axvline(sel, color="gray", linestyle="--", label=f"Selected threshold = {sel}")
            ax.set_title("MiniLM SemanticRouter Validation Threshold Sweep")
            ax.set_xlabel("Cosine Similarity Confidence Threshold")
            ax.set_ylabel("Macro-F1")
            ax.set_ylim(0, 1.05)
            ax.grid(True, alpha=0.3)
            ax.legend(frameon=True)
            saved.extend(save_fig(fig, "fig3_router_threshold_sweep"))

    v7_router_path = PROJECT_ROOT / "results" / "final_test_evaluation_v7_candidate" / "router_test_comparison.json"
    v7_data = json.loads(v7_router_path.read_text(encoding="utf-8")) if v7_router_path.is_file() else None

    eval_data_path = test_files[-1] if test_files else (val_files[-1] if val_files else None)
    if eval_data_path:
        edata = json.loads(eval_data_path.read_text(encoding="utf-8"))
        split_label = edata["split"]
        tracks = edata.get("tracks", {})
        for tname, tdata in tracks.items():
            ml = tdata["minilm_cpu"]
            qw = tdata["qwen_zero_shot_gpu"]
            labels = ml["confusion_matrix_labels"]
            v7_track = v7_data["tracks"].get(tname) if (v7_data and split_label == "test") else None

            panels = [
                (f"Baseline v1 (0.30)\n(F1={ml['macro_f1']:.3f}, n={ml['n']})", ml),
            ]
            if v7_track and "candidate_v2_th040" in v7_track:
                c_m = v7_track["candidate_v2_th040"]
                panels.append((f"Candidate v2 (0.40)\n(F1={c_m['macro_f1']:.3f}, n={c_m['n']})", c_m))
            panels.append((f"Qwen Zero-Shot\n(F1={qw['macro_f1']:.3f}, n={qw['n']})", qw))
            if "linear_head_v1_cpu" in tdata:
                lh = tdata["linear_head_v1_cpu"]
                panels.append((f"LinearHead v1\n(F1={lh['macro_f1']:.3f}, n={lh['n']})", lh))

            fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 4.0))
            if len(panels) == 1:
                axes = [axes]
            for ax, (title, m) in zip(axes, panels):
                cm = np.array(m["confusion_matrix"])
                ax.imshow(cm, cmap="Blues")
                ax.set_xticks(range(len(labels)))
                ax.set_yticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=20, ha="right")
                ax.set_yticklabels(labels)
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Reference")
                ax.set_title(title, fontsize=9.5)
                thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
                for r in range(cm.shape[0]):
                    for c in range(cm.shape[1]):
                        ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                                color="white" if cm[r, c] > thresh else "black")
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            fig.suptitle(f"Router Confusion Matrices — {tname} ({split_label} split)")
            saved.extend(save_fig(fig, f"fig4_confusion_{tname}_{split_label}"))

            # Per-class F1 comparison across methods (incl. Candidate v2 @ 0.40 on test)
            f1_methods = [("keyword_only", tdata["keyword_only"], "Keyword-only")]
            f1_methods.append(("minilm_cpu", tdata["minilm_cpu"], "Baseline v1 (0.30)"))
            if v7_track and "candidate_v2_th040" in v7_track:
                f1_methods.append(("cand_v2", v7_track["candidate_v2_th040"], "Candidate v2 (0.40)"))
            f1_methods.append(("qwen_zero_shot_gpu", tdata["qwen_zero_shot_gpu"], "Qwen Zero-Shot"))
            if "linear_head_v1_cpu" in tdata:
                f1_methods.append(("linear_head_v1_cpu", tdata["linear_head_v1_cpu"], "LinearHead v1"))

            fig, ax = plt.subplots(figsize=(8.8, 4.3))
            x = np.arange(len(labels))
            w = 0.82 / len(f1_methods)
            offsets = (np.arange(len(f1_methods)) - (len(f1_methods) - 1) / 2.0) * w
            for idx, (_, mobj, mlabel) in enumerate(f1_methods):
                f1s = [mobj["per_class"][l]["f1"] for l in labels]
                bars = ax.bar(x + offsets[idx], f1s, w, label=mlabel)
                for b in bars:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.0)
            ax.set_title(f"Per-Class F1 by Router Method — {tname} ({split_label}, n={ml['n']})")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0, 1.18)
            ax.set_ylabel("F1 Score")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(frameon=True, ncol=3, fontsize=8.5)
            saved.extend(save_fig(fig, f"fig5_per_class_f1_{tname}_{split_label}"))

            # Latency comparison (mean & P95 ms)
            fig, ax = plt.subplots(figsize=(8.6, 4.2))
            methods = [("Keyword (CPU, v6)", tdata["keyword_only"]["latency_ms"])]
            if v7_track and "baseline_v1_th030" in v7_track and "candidate_v2_th040" in v7_track:
                methods.append(("Baseline v1 (CPU, v7)", v7_track["baseline_v1_th030"]["latency_ms"]))
                methods.append(("Candidate v2 (CPU, v7)", v7_track["candidate_v2_th040"]["latency_ms"]))
                methods.append(("Baseline v1 (GPU, v7)", v7_track["baseline_v1_th030"]["gpu_latency_ms"]))
                methods.append(("Candidate v2 (GPU, v7)", v7_track["candidate_v2_th040"]["gpu_latency_ms"]))
            else:
                methods.append(("MiniLM (CPU)", tdata["minilm_cpu"]["latency_ms"]))
                methods.append(("MiniLM (GPU)", tdata["minilm_gpu"]["latency_ms"]))
            if "linear_head_v1_cpu" in tdata:
                methods.append(("LinearHead v1 (CPU, v6)", tdata["linear_head_v1_cpu"]["latency_ms"]))
            methods.append(("Qwen Zero-Shot (GPU, v6)", tdata["qwen_zero_shot_gpu"]["latency_ms"]))
            mx = np.arange(len(methods))
            means = [m[1]["mean"] for m in methods]
            p95s = [m[1]["p95"] for m in methods]
            b1 = ax.bar(mx - 0.18, means, 0.36, label="Mean (ms)")
            b2 = ax.bar(mx + 0.18, p95s, 0.36, label="P95 (ms)")
            ax.set_yscale("log")
            ax.set_xticks(mx)
            ax.set_xticklabels([m[0] for m in methods], rotation=15, ha="right", fontsize=8.5)
            ax.set_ylabel("Latency (ms, log scale)")
            ax.set_title(f"Router Latency Comparison — {tname} ({split_label}, n={ml['n']})")
            for b in list(b1) + list(b2):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.1, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.0)
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend(frameon=True)
            saved.extend(save_fig(fig, f"fig6_router_latency_{tname}_{split_label}"))

    return saved


def plot_benchmark_class_distribution() -> list[str]:
    adj = PROJECT_ROOT / "evaluation" / "router_benchmark" / "adjudicated_benchmark_v6.jsonl"
    if not adj.is_file():
        adj = PROJECT_ROOT / "evaluation" / "router_benchmark" / "adjudicated_benchmark_v6_public.jsonl"
    if not adj.is_file():
        return []
    rows = [json.loads(l) for l in adj.read_text(encoding="utf-8").splitlines() if l.strip()]
    splits = [
        ("CLINC Val", "clinc150", "validation"),
        ("CLINC Test", "clinc150", "test"),
        ("In-Domain Val", "constructed_in_domain", "validation"),
        ("In-Domain Test", "constructed_in_domain", "test"),
    ]
    labels = ["DIRECT", "CONDITIONAL", "DECOMPOSE", "UNRESOLVED"]
    counts = {lbl: [] for lbl in labels}
    totals = []
    for _, src, spl in splits:
        sub = [r for r in rows if r["source"] == src and r["source_split"] == spl]
        totals.append(len(sub))
        for lbl in labels:
            if lbl == "UNRESOLVED":
                counts[lbl].append(sum(1 for r in sub if (r.get("reference_label") or r.get("human_label") or r.get("adjudicated_label")) not in ("DIRECT", "CONDITIONAL", "DECOMPOSE")))
            else:
                counts[lbl].append(sum(1 for r in sub if (r.get("reference_label") or r.get("human_label") or r.get("adjudicated_label")) == lbl))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(splits))
    bottom = np.zeros(len(splits))
    for lbl in labels:
        vals = np.array(counts[lbl])
        if lbl == "UNRESOLVED" and int(vals.sum()) == 0:
            continue
        ax.bar(x, vals, bottom=bottom, label=lbl)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s[0]}\n(n={totals[i]})" for i, s in enumerate(splits)])
    ax.set_ylabel("Record Count")
    ax.set_title("Router Benchmark Class Distribution Across Tracks & Splits")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(frameon=True)
    return save_fig(fig, "fig7_benchmark_class_distribution")


def plot_pipeline_baselines() -> list[str]:
    saved: list[str] = []
    v7_dir = PROJECT_ROOT / "results" / "final_test_evaluation_v7_candidate"
    v7_b50 = v7_dir / "pipeline_base50_comparison.json"
    b50 = [v7_b50] if v7_b50.is_file() else sorted((PROJECT_ROOT / "results").glob("pipeline_base50_*/pipeline_base50_metrics.json"))
    if b50:
        raw = json.loads(b50[-1].read_text(encoding="utf-8"))
        data = raw["metrics"] if "metrics" in raw else raw
        conds = list(data.keys())
        label_map = {
            "full_dora_candidate_v2_th040": "Candidate DORA (v2, 0.40)",
            "full_dora_baseline_v1_th030": "Baseline DORA (v1, 0.30)",
            "baseline_a_generative_router": "Generative Router (Baseline A)",
            "baseline_b_single_agent": "Single-Agent LoRA (Baseline B)",
        }
        disp = [label_map.get(c, c) for c in conds]
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
        x = np.arange(len(conds))
        strict_accs = [data[c]["overall_strict_action_accuracy_percent"] for c in conds]
        safe_rates = [data[c]["safe_no_tool_rate_percent"] for c in conds]
        b1 = axes[0].bar(x - 0.18, strict_accs, 0.36, label="Overall Strict Acc (%)")
        b2 = axes[0].bar(x + 0.18, safe_rates, 0.36, label="Safe No-Tool (%)")
        for b in list(b1) + list(b2):
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(disp, rotation=15, ha="right", fontsize=8.5)
        axes[0].set_ylim(0, 142)
        axes[0].set_ylabel("Percentage (%)")
        axes[0].set_title("base_eval_50 (n=50): Accuracy & Safety")
        axes[0].grid(True, axis="y", alpha=0.3)
        axes[0].legend(frameon=True)

        router_ms = [data[c]["latency_ms"]["router"]["mean"] for c in conds]
        exec_ms = [data[c]["latency_ms"]["executor"]["mean"] for c in conds]
        axes[1].bar(x, router_ms, label="Router (ms)")
        axes[1].bar(x, exec_ms, bottom=router_ms, label="Executor (ms)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(disp, rotation=15, ha="right", fontsize=8.5)
        axes[1].set_ylabel("Mean Latency (ms)")
        axes[1].set_title("base_eval_50 (n=50): Stage Latency Breakdown")
        axes[1].grid(True, axis="y", alpha=0.3)
        axes[1].legend(frameon=True)
        fig.suptitle("Final Pipeline Comparison on base_eval_50 (Candidate v2 @ 0.40 vs. Baselines)")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        saved.extend(save_fig(fig, "fig8_pipeline_base50_comparison"))

    v7_gen = v7_dir / "generalization_45_comparison.json"
    gen = [v7_gen] if v7_gen.is_file() else sorted((PROJECT_ROOT / "results").glob("generalization_*/generalization_45_metrics.json"))
    if gen:
        graw = json.loads(gen[-1].read_text(encoding="utf-8"))
        gdata = graw["metrics"] if "metrics" in graw else graw
        conds = list(gdata.keys())
        label_map_g = {
            "full_dora_candidate_v2_th040": "Candidate DORA (v2, 0.40)",
            "full_dora_baseline_v1_th030": "Baseline DORA (v1, 0.30)",
            "lora_single_agent": "LoRA Single-Agent",
            "base_qwen_single_agent": "Base Qwen Single-Agent",
        }
        disp_g = [label_map_g.get(c, c) for c in conds]
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        x = np.arange(len(conds))
        strict_accs = [gdata[c]["overall_strict_action_accuracy_percent"] for c in conds]
        safe_rates = [gdata[c]["safe_no_tool_rate_percent"] for c in conds]
        unsup_rates = [gdata[c]["unsupported_clean_rate_percent"] or 0.0 for c in conds]
        b1 = ax.bar(x - 0.25, strict_accs, 0.25, label="Overall Strict Acc (%)")
        b2 = ax.bar(x, safe_rates, 0.25, label="Safe No-Tool (%)")
        b3 = ax.bar(x + 0.25, unsup_rates, 0.25, label="Unsupported Clean (%)")
        for b in list(b1) + list(b2) + list(b3):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(disp_g, rotation=14, ha="right", fontsize=8.5)
        ax.set_ylim(0, 130)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Non-Templated Generalization Set (n=45): Candidate v2 vs. Baselines")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(frameon=True, ncol=3, fontsize=8.5)
        saved.extend(save_fig(fig, "fig9_generalization_45"))
    return saved


def render_diagrams() -> list[str]:
    """Programmatically render PNG + SVG versions of outputs/diagrams/*.mmd (implemented vs planned)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    diag_dir = PROJECT_ROOT / "outputs" / "diagrams"
    diag_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def draw_box(ax, x, y, w, h, text, planned=False):
        fc = "#F8FAFC" if not planned else "#FFFBEB"
        ec = "#1E3A8A" if not planned else "#B45309"
        ls = "-" if not planned else "--"
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.005,rounding_size=0.015",
            facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.0, color="#0F172A")

    def draw_arrow(ax, x1, y1, x2, y2, label="", dashed=False):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>", mutation_scale=12,
            linewidth=1.3, linestyle="--" if dashed else "-",
            color="#475569" if not dashed else "#B45309",
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.02, label, ha="center", va="center",
                    fontsize=7.3, color="#334155",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    # 1. DORA Runtime Architecture
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("DORA On-Device System Architecture (Solid = Implemented, Dashed = Planned)", fontsize=11.5, pad=10)

    draw_box(ax, 0.03, 0.72, 0.22, 0.14, "User Request\n(On-Device, Zero Cloud)\n[Implemented]")
    draw_box(ax, 0.30, 0.69, 0.34, 0.20, "Discriminative SemanticRouter\n(all-MiniLM-L6-v2, CPU/GPU) [Implemented]\nCand v2: 5 DIRECT Sub-Centroids (0.40)\nBase v1: Single Prototype (0.30)")
    draw_box(ax, 0.72, 0.73, 0.25, 0.14, "Clarification / Abstention Gate\n(0 ms Short-Circuit, No LLM)\n[Implemented]")
    draw_box(ax, 0.03, 0.42, 0.26, 0.15, "Rule-Based Compound\nSplitter (DECOMPOSE)\n[Implemented]")
    draw_box(ax, 0.35, 0.41, 0.30, 0.17, "Qwen2.5-3B (float16) +\nEpoch-1 LoRA Executor\n(25 Tools) [Implemented]")
    draw_box(ax, 0.72, 0.42, 0.25, 0.15, "Schema & Date/Arg\nValidator\n[Implemented]")
    draw_box(ax, 0.06, 0.10, 0.32, 0.16, "Destructive-Action Approval\nFlag (requires_approval)\n[Implemented]")
    draw_box(ax, 0.45, 0.10, 0.26, 0.16, "In-Memory Simulated Runtime\n(5 Domains, 25 Tools)\n[Implemented]")
    draw_box(ax, 0.76, 0.10, 0.21, 0.16, "Live OS / SQLite /\nFastAPI Backend\n[Planned]", planned=True)

    draw_arrow(ax, 0.25, 0.79, 0.34, 0.79)
    draw_arrow(ax, 0.64, 0.80, 0.72, 0.80, "CONDITIONAL / <th")
    draw_arrow(ax, 0.36, 0.70, 0.20, 0.57, "DECOMPOSE")
    draw_arrow(ax, 0.49, 0.70, 0.49, 0.58, "DIRECT")
    draw_arrow(ax, 0.29, 0.49, 0.35, 0.49, "Sub-queries")
    draw_arrow(ax, 0.65, 0.49, 0.72, 0.49, "Tool calls")
    draw_arrow(ax, 0.84, 0.57, 0.84, 0.73, "Invalid / Refusal")
    draw_arrow(ax, 0.76, 0.42, 0.38, 0.22, "Valid")
    draw_arrow(ax, 0.38, 0.18, 0.45, 0.18)
    draw_arrow(ax, 0.71, 0.18, 0.76, 0.18, "Future", dashed=True)

    for ext in ("png", "svg"):
        if not is_benchmark_frozen() and ext == "png":
            fig.text(0.5, 0.5, "DRAFT (PRE-FREEZE)", fontsize=28, color="#DC2626", alpha=0.14,
                     ha="center", va="center", rotation=24, fontweight="bold")
        p = diag_dir / f"dora_architecture.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300 if ext == "png" else None)
        saved.append(str(p.relative_to(PROJECT_ROOT)))
    plt.close(fig)

    # 2. Benchmark Annotation Workflow
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("DORA Benchmark Curation & Two-Pass Annotation Workflow (Completed & Frozen)", fontsize=11, pad=10)

    draw_box(ax, 0.02, 0.64, 0.21, 0.22, "Raw Pool (543)\nCLINC Val (151) & Test (302)\n+ In-Domain (90)")
    draw_box(ax, 0.26, 0.64, 0.22, 0.22, "MiniLM Leakage Filter\n(cos >= 0.85 removed 46)\n-> 497 Clean Items")
    draw_box(ax, 0.51, 0.76, 0.22, 0.16, "Pass 1: Phi-3.5-mini\n(fp16, temp=0, v4/v5)")
    draw_box(ax, 0.51, 0.54, 0.22, 0.16, "Pass 2: Mistral-7B v0.3\n(4-bit NF4, temp=0, v4/v5)")
    draw_box(ax, 0.77, 0.30, 0.21, 0.16, "v1 Auto-Drafts\n(Tie-Breaker Only;\nCLINC original_label used)")
    draw_box(ax, 0.77, 0.56, 0.21, 0.22, "Adjudicator (v5)\nllm_agreed / tie_broken_v1\n/ needs_review (n=26)")
    draw_box(ax, 0.04, 0.06, 0.27, 0.18, "Opaque Blind v6 CSVs\n(seed=20261210; v5 LEAKED)\nIND-001..090 & CLN-001..040")
    draw_box(ax, 0.37, 0.06, 0.27, 0.18, "Author Blind Review\n130 human_verified\n(367 CLINC kept LLM status)")
    draw_box(ax, 0.70, 0.06, 0.27, 0.18, "Frozen Benchmark (v6)\nbenchmark_manifest.json\nstatus=frozen (n=497)")

    draw_arrow(ax, 0.23, 0.75, 0.26, 0.75)
    draw_arrow(ax, 0.48, 0.78, 0.51, 0.84)
    draw_arrow(ax, 0.48, 0.70, 0.51, 0.62)
    draw_arrow(ax, 0.73, 0.84, 0.77, 0.71)
    draw_arrow(ax, 0.73, 0.62, 0.77, 0.65)
    draw_arrow(ax, 0.875, 0.46, 0.875, 0.56, "Tie-break", dashed=True)
    draw_arrow(ax, 0.77, 0.58, 0.22, 0.24, "Opaque v6")
    draw_arrow(ax, 0.31, 0.15, 0.37, 0.15)
    draw_arrow(ax, 0.64, 0.15, 0.70, 0.15, "Freeze")

    if not is_benchmark_frozen():
        fig.text(0.5, 0.5, "DRAFT (PRE-FREEZE)", fontsize=28, color="#DC2626", alpha=0.14,
                 ha="center", va="center", rotation=24, fontweight="bold")
    for ext in ("png", "svg"):
        p = diag_dir / f"dora_annotation_workflow.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300 if ext == "png" else None)
        saved.append(str(p.relative_to(PROJECT_ROOT)))
    plt.close(fig)

    return saved


def main() -> None:
    generated = []
    generated.extend(plot_training_loss())
    generated.extend(plot_executor_comparison())
    generated.extend(plot_router_threshold_and_confusion())
    generated.extend(plot_benchmark_class_distribution())
    generated.extend(plot_pipeline_baselines())
    generated.extend(render_diagrams())
    print(f"Generated {len(generated)} figure files:")
    for g in generated:
        print(" ", g)


if __name__ == "__main__":
    main()
