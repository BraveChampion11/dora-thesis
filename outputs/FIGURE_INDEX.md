# DORA Figures & Diagrams Inventory (`outputs/`)

**Audit Date:** 2026-12-10  
**Policy:** Historical/pre-freeze figures are preserved on disk (`no deletion`); **public thesis and GitHub documentation must reference only Final Test / Final System figures**.

---

## 1. Final Diagrams (`outputs/diagrams/` & `thesis/figures/` — Public & Thesis Ready)

| Diagram | Files | Generated From | Status |
|---|---|---|---|
| **01. DORA System Architecture** | `outputs/diagrams/01_system_architecture.png`, `thesis/figures/01_system_architecture.pdf` | `dora/pipeline.py`, `router/semantic_router.py` (`v1 @ 0.30`), `semantic_router_variants_v1.py` (`v2 @ 0.40`), `short_circuit_conditional=True` | **Final** |
| **02. Discriminative Semantic Router** | `outputs/diagrams/02_router_architecture.png`, `thesis/figures/02_router_architecture.pdf` | `router/semantic_router.py`, `router/semantic_router_variants_v1.py` (59 anchors, separate `v1`/`v2` configs) | **Final** |
| **03. End-to-End Request Sequence** | `outputs/diagrams/03_sequence_diagram.png`, `thesis/figures/03_sequence_diagram.pdf` | `dora/pipeline.py` (`Pipeline.handle()` control flow, `SimulatedToolRuntime`) | **Final** |
| **04. Runtime Decision Tree & Policy Taxonomy** | `outputs/diagrams/04_decision_tree.png`, `thesis/figures/04_decision_tree.pdf` | `router/semantic_router.py`, `dora/pipeline.py`, `training/datasets/DORA_ANNOTATION_POLICY.md` | **Final** |
| **05. Physical Deployment & Resource Profile** | `outputs/diagrams/05_deployment_diagram.png`, `thesis/figures/05_deployment_diagram.pdf` | `results/env.json`, HuggingFace cache, `checkpoints/dora_lora/best_adapter/`, `SimulatedToolRuntime` | **Final** |
| **06. Benchmark Construction & Leakage Pipeline** | `outputs/diagrams/06_benchmark_pipeline.png`, `thesis/figures/06_benchmark_pipeline.pdf` | `acquisition_manifest.json`, `leakage_removal_report_v2.json`, `benchmark_manifest.json` (`v6-frozen`) | **Final** |

---

## 2. Final Test & Core Evaluation Figures (`outputs/figures/` — Public & Thesis Ready)

Generated cleanly post-freeze (no `DRAFT` watermark) by `scripts/generate_thesis_figures.py`:

| Figure ID | Files (`png`, `pdf`, `svg`) | Source JSON / Data | Contents | Status |
|---|---|---|---|---|
| **Fig 1** | `fig1_training_val_loss.{png,pdf,svg}` | `checkpoints/dora_lora/epoch_history.json` | Epoch 1–3 training vs validation loss (`n=640`/`80`), best Epoch 1 | **Final** |
| **Fig 2** | `fig2_base_vs_lora_executor.{png,pdf,svg}` | `results/unified_v2/{base,lora}_qwen_{50,heldout}/*_metrics.json` | Base vs Epoch-1 LoRA strict executor bars (`base_eval_50`, `dora_test`) | **Final** |
| **Fig 3** | `fig3_router_threshold_sweep.{png,pdf,svg}` | `results/router/threshold_decision_step2_v6.json`, `results/router/router_architecture_experiment_v1/experiment_results.json` | Validation-only threshold selection: `v1` (`0.30` retained) & `v2` (`0.40` selected) across `n=30` & `n=133` | **Final** |
| **Fig 4a** | `fig4_confusion_clinc150_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json`, `results/final_test_evaluation_v7_candidate/router_test_comparison.json` | Confusion matrices on `clinc150` test (`n=274`): `Baseline v1 (0.30)`, `Candidate v2 (0.40)`, Qwen ZS, LinearHead | **Final** |
| **Fig 4b** | `fig4_confusion_constructed_in_domain_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json`, `results/final_test_evaluation_v7_candidate/router_test_comparison.json` | Confusion matrices on `constructed_in_domain` test (`n=60`): `Baseline v1 (0.30)`, `Candidate v2 (0.40)`, Qwen ZS, LinearHead | **Final** |
| **Fig 5a** | `fig5_per_class_f1_clinc150_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json`, `results/final_test_evaluation_v7_candidate/router_test_comparison.json` | Per-class F1 on `clinc150` test (`n=274`) incl. `Candidate v2 (0.40)` | **Final** |
| **Fig 5b** | `fig5_per_class_f1_constructed_in_domain_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json`, `results/final_test_evaluation_v7_candidate/router_test_comparison.json` | Per-class F1 on `constructed_in_domain` test (`n=60`) incl. `Candidate v2 (0.40)` | **Final** |
| **Fig 6a** | `fig6_router_latency_clinc150_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json`, `results/final_test_evaluation_v7_candidate/router_test_comparison.json` | Mean & P95 latency (ms, log scale) on `clinc150` test (`n=274`, `[v6]` & `[v7]` tagged) | **Final** |
| **Fig 6b** | `fig6_router_latency_constructed_in_domain_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json`, `results/final_test_evaluation_v7_candidate/router_test_comparison.json` | Mean & P95 latency (ms, log scale) on `constructed_in_domain` test (`n=60`, `[v6]` & `[v7]` tagged) | **Final** |
| **Fig 7** | `fig7_benchmark_class_distribution.{png,pdf,svg}` | `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` *(local frozen `adjudicated_benchmark_v6.jsonl`)* | Frozen `v6` class counts across `CLINC` & `In-Domain` val/test splits | **Final** |
| **Fig 8** | `fig8_pipeline_base50_comparison.{png,pdf,svg}` | `results/final_test_evaluation_v7_candidate/pipeline_base50_comparison.json` | `base_eval_50` comparison: `Candidate v2 (0.40)`, `Baseline v1 (0.30)`, Generative Router, Single-Agent | **Final** |
| **Fig 9** | `fig9_generalization_45.{png,pdf,svg}` | `results/final_test_evaluation_v7_candidate/generalization_45_comparison.json` | Non-templated `generalization_45` accuracy, safety & clean refusal (`Candidate v2 (0.40)` vs Baselines) | **Final** |

---

## 3. Historical / Pre-Freeze / Obsolete Validation Figures (Preserved on Disk — DO NOT CITE)

All `18` files matching `*_validation.{png,pdf,svg}` (`Dec 10 13:06`) were generated prior to benchmark freeze from `results/router/router_eval_validation_v1_draft.json` (`v4` draft labels, `9` unresolved `needs_review` excluded) and carry the red **`DRAFT (PRE-FREEZE)`** stamp:
- `fig4_confusion_clinc150_validation.{png,pdf,svg}` — **Historical / Superseded**
- `fig4_confusion_constructed_in_domain_validation.{png,pdf,svg}` — **Historical / Superseded**
- `fig5_per_class_f1_clinc150_validation.{png,pdf,svg}` — **Historical / Superseded**
- `fig5_per_class_f1_constructed_in_domain_validation.{png,pdf,svg}` — **Historical / Superseded**
- `fig6_router_latency_clinc150_validation.{png,pdf,svg}` — **Historical / Superseded**
- `fig6_router_latency_constructed_in_domain_validation.{png,pdf,svg}` — **Historical / Superseded**

*Duplicate / obsolete check:* Zero duplicate final figures exist. `outputs/diagrams/` stores polished `.png` renders alongside vector `.pdf` diagrams in `thesis/figures/` (the earlier Mermaid `dora_architecture.*` and `dora_annotation_workflow.*` drafts were removed), and `outputs/figures/*` store `.png`, `.pdf`, and `.svg` formats cleanly for LaTeX/Markdown compatibility. `01_system_architecture`–`06_benchmark_pipeline`, `fig3`–`fig6`, `fig8`, and `fig9` reflect the final `v7` candidate (`v2_domain_subcentroids @ 0.40`) vs. baseline (`v1_baseline @ 0.30`) evaluation with `short_circuit_conditional=True`.
