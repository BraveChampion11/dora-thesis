# DORA — Discriminative On-Device Routing Agent

**MS AI Thesis Project** — FAST-NUCES Islamabad  
**Author:** Tehami Azmat (24i-7616) · **Supervisor:** Dr. Mehreen Alam

> **Fully local, zero-cloud personal productivity assistant** combining a lightweight `all-MiniLM-L6-v2` discriminative router (`DIRECT` / `CONDITIONAL` / `DECOMPOSE`) with a QLoRA-tuned `Qwen2.5-3B-Instruct` 25-tool executor and schema/safety validation gate.

---

## Research Question

Can a lightweight discriminative embedding router (`all-MiniLM-L6-v2`, CPU/GPU, `< 4 ms`) classify incoming user requests into `DIRECT`, `CONDITIONAL` (abstain/clarify), or `DECOMPOSE` (multi-step compound split) with a better accuracy–latency–safety profile than generative LLM routing or single-agent tool calling for a fully on-device assistant?

---

## System Architecture

![DORA Architecture](outputs/diagrams/01_system_architecture.png)

1. **Discriminative Semantic Router (`router/semantic_router.py` baseline `v1 @ 0.30`; `router/semantic_router_variants_v1.py` final candidate `v2_domain_subcentroids @ 0.40`):** Word-boundary conjunctive pre-check for `DECOMPOSE` followed by L2-normalized `all-MiniLM-L6-v2` prototype cosine similarity. Splitting `DIRECT` into 5 domain sub-centroids (`Calendar`, `Reminders`, `Tasks`, `Notes`, `Files`) at threshold `0.40` mitigates multi-domain centroid dilution identified in validation (`results/router/router_architecture_experiment_v1/`).
2. **Compound Splitter & Safety Gate (`dora/pipeline.py`):** Splits `DECOMPOSE` requests into sequential sub-queries; short-circuits `CONDITIONAL` routes before calling the 3B executor (`short_circuit_conditional=True`, `needs_clarification=True`) and flags destructive operations (`requires_approval=True`).
3. **On-Device Tool Executor (`Qwen/Qwen2.5-3B-Instruct` `float16` + Epoch-1 QLoRA):** Maps supported queries to 25 typed JSON schemas across 5 domains (`Calendar`, `Reminders`, `Notes`, `Tasks`, `Files`), verified against strict date/time/priority/update rules (`evaluation/schemas/tool_schemas.py`) before in-memory `SimulatedToolRuntime` execution.

*Polished Architecture & Workflow Diagrams:* [01 System Architecture](outputs/diagrams/01_system_architecture.png) · [02 Router Architecture](outputs/diagrams/02_router_architecture.png) · [03 Request Sequence](outputs/diagrams/03_sequence_diagram.png) · [04 Decision Tree](outputs/diagrams/04_decision_tree.png) · [05 Deployment Profile](outputs/diagrams/05_deployment_diagram.png) · [06 Benchmark Pipeline](outputs/diagrams/06_benchmark_pipeline.png)

---

## Key Verified Results

All results below are generated directly from saved JSON artifacts (`v6-frozen` benchmark & `v7` final test evaluation; tracks reported separately and never pooled). See **[RESULTS.md](RESULTS.md)** and **[FINAL_TEST_EVALUATION_REPORT.md](reports/FINAL_TEST_EVALUATION_REPORT.md)** for full tables, 95% CIs, and error analyses.

### Router Classification (Frozen Test Split: Candidate `v2 @ 0.40` vs. Baseline `v1 @ 0.30`)

| Track | Router | Accuracy (95% CI) | Macro-F1 (95% CI) | Mean Latency | VRAM |
|---|---|---:|---:|---:|---:|
| **`clinc150` Test** (`n=274`) | **Candidate `v2` (`0.40`, `v7`)** | **`90.51%`** `[86.9, 93.8]` | **`0.5385`** `[0.403, 0.656]` | **`2.33 ms`** (CPU) | `0 GB` |
| **`clinc150` Test** (`n=274`) | Baseline `v1` (`0.30`, `v6`/`v7`) | `90.15%` `[86.5, 93.4]` | `0.4664` `[0.344, 0.582]` | `2.37–3.85 ms` (CPU) | `0 GB` |
| **`clinc150` Test** (`n=274`) | Qwen2.5-3B Zero-Shot (`v6`) | `73.36%` `[67.9, 78.5]` | `0.3875` `[0.313, 0.465]` | `70.74 ms` (GPU) | `5.94 GB` |
| **`clinc150` Test** (`n=274`) | LinearHead v1 *(Step 4, `v6`)* | `91.61%` `[88.3, 94.5]` | `0.3187` `[0.313, 0.324]` | `4.12 ms` (CPU) | `0 GB` |
| **`constructed_in_domain` Test** (`n=60`, human) | **Candidate `v2` (`0.40`, `v7`)** | `56.67%` `[45.0, 68.3]` | `0.5391` `[0.406, 0.652]` | **`1.42 ms`** (CPU) | `0 GB` |
| **`constructed_in_domain` Test** (`n=60`, human) | Baseline `v1` (`0.30`, `v6`/`v7`) | `56.67%` `[45.0, 68.3]` | `0.5481` `[0.423, 0.657]` | `1.44–1.99 ms` (CPU) | `0 GB` |
| **`constructed_in_domain` Test** (`n=60`, human) | Qwen2.5-3B Zero-Shot (`v6`) | `61.67%` `[50.0, 73.3]` | `0.5544` `[0.431, 0.668]` | `71.09 ms` (GPU) | `5.94 GB` |
| **`constructed_in_domain` Test** (`n=60`, human) | LinearHead v1 *(Step 4, `v6`)* | `58.33%` `[46.7, 71.7]` | `0.5562` `[0.427, 0.677]` | `4.21 ms` (CPU) | `0 GB` |

*(Paired bootstrap macro-F1 differences between Candidate `v2` and Baseline `v1` on frozen test splits—`+0.0721` CLINC, `-0.0090` in-domain—are **not statistically significant** as 95% CIs cross zero; `v7` CPU latencies come from the matched interleaved comparison while `v6` came from the standalone `evaluate_router.py` pass.)*

### End-to-End Pipeline & Executor (`unified_v2` Strict Scorer, `short_circuit_conditional=True`)
- **Standalone Executor (`base_eval_50`, `n=50`):** Base Qwen `68.0%` -> Epoch-1 LoRA **`80.0%`** overall strict accuracy (`100.0%` tool selection, `100.0%` safe no-tool).
- **End-to-End `base_eval_50` (`n=50`, `v7`):** Candidate DORA (`v2 @ 0.40`) **`74.00%`** strict (`68.0%` routing acc, `100.0%` safe no-tool, **`1100.1 ms`** mean total) vs Baseline DORA (`v1 @ 0.30`) `60.00%` (`889.3 ms`), Generative Router **`80.00%`** (`1292.1 ms`), and Single-Agent **`80.00%`** (`1217.4 ms`).
- **Non-Templated `generalization_45` (`n=45`, `v7`):** Candidate DORA (`v2 @ 0.40`) **`80.00%`** strict (**`100.0%`** unsupported clean refusal, **`95.0%`** safe no-tool, **`1081.6 ms`** mean total) ties LoRA Single-Agent **`80.00%`** (`70.0%` clean refusal, `90.0%` safe no-tool, `1552.2 ms` mean total) while outperforming Baseline DORA (`71.11%`, `1039.5 ms`) and Base Single-Agent (`53.33%`, `0.0%` unsupported clean refusal).

---

## Documentation Index

| Document | Contents |
|---|---|
| **[RESULTS.md](RESULTS.md)** | Consolidated router, threshold, pipeline, executor, CLINC tier, and human-review tables |
| **[docs/RESEARCH_OVERVIEW.md](docs/RESEARCH_OVERVIEW.md)** | Thesis research questions (RQ1–RQ3), scope, and key findings |
| **[docs/SYSTEM_ARCHITECTURE.md](docs/SYSTEM_ARCHITECTURE.md)** | Pipeline stages, 25-tool runtime, `CONDITIONAL` short-circuit, and `DECOMPOSE` splitter |
| **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** | Training, unified strict scoring, and end-to-end evaluation protocol |
| **[docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md)** | Benchmark curation, v4–v6 annotation, leakage heuristics, freeze & tier design |
| **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)** | Hardware, dependencies, training hyperparams, exact CLI commands, SHA-256 hashes |
| **[docs/EXPERIMENT_HISTORY.md](docs/EXPERIMENT_HISTORY.md)** | Chronological log distinguishing final vs. superseded experiments |
| **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)** | Methodological, annotation, error-mode, and offline/hardware limitations |
| **[outputs/FIGURE_INDEX.md](outputs/FIGURE_INDEX.md)** | Index of final thesis figures/diagrams vs. archived pre-freeze drafts |
| **[reports/REPOSITORY_AUDIT.md](reports/REPOSITORY_AUDIT.md)** | Full file inventory, verified metric formulas, consistency & figure audit |

---

## Repository Structure

```
dora/
├── dora/                     # Integrated Pipeline, SimulatedToolRuntime, compound splitter
├── router/                   # MiniLM SemanticRouter (0.30) & Step 4 LinearHeadRouterV1
├── evaluation/
│   ├── datasets/             # base_eval_50.json, generalization_eval_45.json, overlap report
│   ├── router_benchmark/     # Frozen v6 benchmark, manifest, opaque v6 CSVs (private/ gitignored)
│   ├── schemas/              # Canonical 25 tool schemas (5 domains)
│   └── evaluate_*.py         # Unified executor, router, and pipeline baseline evaluators
├── training/                 # QLoRA fine-tuning script, DORA_ANNOTATION_POLICY.md, train/val/test JSONLs
├── scripts/                  # Benchmark curation, annotation passes, bootstrap, figure generation
├── results/                  # Versioned experimental JSONs & prediction/misrouted CSVs
├── outputs/
│   ├── diagrams/             # Polished system, router, sequence, decision-tree, deployment & benchmark diagrams (.png)
│   └── figures/              # Programmatic thesis charts (fig1–fig9 in .png, .pdf, .svg)
├── docs/                     # Methodology, reproducibility, experiment history, limitations
├── reports/                  # Repository audit, human review report, limitations
├── dora_config.py            # Shared model/generation/dataset configuration
└── requirements.txt          # Pinned Python 3.11 dependencies
```

*(Note: local virtual environments `dora_env/`, model weights `checkpoints/`, logs `logs/`, raw `adjudicated_benchmark_v6.jsonl` containing `blind_item_id`, intermediate `v4`/`v5` artifacts, and restricted mapping directories `evaluation/router_benchmark/{private,internal}/` are excluded via `.gitignore`. A sanitized public copy `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` with `blind_item_id` stripped is included for public inspection; `data/BFCL/` is preserved as read-only historical/reference data.)*

---

## Quick Reproduction

> **Prerequisites & Reproducibility Caveats:**
> - `requirements.txt` is a Linux / CUDA 13 environment freeze used for the reference experiments (`Python 3.11.18`, `RTX 4000 Ada 20 GB`).
> - LoRA adapter weights (`checkpoints/`) are excluded from the public repository via `.gitignore`. Reproducing LoRA-dependent evaluations or training loss curves (`fig1_training_val_loss`) requires first retraining locally via `python training/train_dora_lora_fixed.py` (`seed=42`); bit-exact weight reproduction against the excluded checkpoint is not claimed unless re-verified locally.
> - CPU-only router and pipeline unit checks run without LoRA weights.
> - Evaluation scripts enforce overwrite protection (`FileExistsError` if a target output already exists); pass a new versioned `--output-dir` / filename when re-running.
> - For public benchmark inspection, use `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` (`blind_item_id` removed; raw `adjudicated_benchmark_v6.jsonl` is gitignored locally).

```bash
pip install -r requirements.txt

# 1. CPU router & pipeline sanity checks
python scripts/test_pipeline_unit.py
python router/semantic_router.py
python evaluation/evaluate_router.py --mode unit

# 2. Validation threshold comparison & linear-head CV
python scripts/step2_threshold_decision.py
python scripts/step4_linear_head_experiment.py

# 3. Frozen test evaluation & pipeline comparisons (requires CUDA GPU)
python evaluation/evaluate_router.py --mode test --out-tag v6_final --threshold 0.30 --include-linear-head
python scripts/run_router_architecture_experiment.py
python scripts/run_final_test_evaluation_v7.py

# 4. Programmatic thesis figures
python scripts/generate_thesis_figures.py
```

Full setup, training config, SHA-256 verification, and legacy archive commands are documented in **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)**.

---

## Key Limitations (Summary)

- **Benchmark Scope:** Small `human_verified` in-domain splits (`n=30` val, `n=60` test) yield wide 95% CIs; `90` in-domain and `45` generalization items were authored by the pipeline engineering agent.
- **Partial CLINC Verification & `v5` Exposure:** `40/407` CLINC items received human verification (`367` retain `llm_agreed`/`llm_majority`); pre-repair `v5` blind ID exposure preceded `v6` opaque re-shuffling.
- **Router Error Modes & Accuracy-Latency Tradeoff:** `\band\b` causes noun-phrase false positives on `DIRECT`; MiniLM prototype baseline (`0.30`) over-abstains on `DIRECT` queries (`60.0%` `base50`). Candidate `v2_domain_subcentroids @ 0.40` lifts strict execution to `74.00%` (`base50`) and `80.00%` (`gen45`), yet still shows `4` unseen/file-path false abstentions per suite, non-significant standalone router macro-F1 differences on frozen test, and reduced in-domain `CONDITIONAL` recall (`0.35 -> 0.25`, leaving missing-arg clarifications to Epoch-1 LoRA).
- **Simulated Backend & Desktop GPU:** Execution uses an in-memory simulator on `RTX 4000 Ada` (`20 GB`) rather than live OS backends or mobile SoCs.

See **[docs/LIMITATIONS.md](docs/LIMITATIONS.md)** for full details.
