# DORA Repository & Methodology Audit Report

**Audit Date:** 2026-12-10  
**Repository:** `<repo_root>`  
**Project:** DORA — Discriminative On-device Routing Agent  
**Benchmark Manifest Status:** `frozen` (`evaluation/router_benchmark/benchmark_manifest.json`, `v6-frozen`)

---

## 1. Executive Summary

All core experimental tracks are complete, reproducible, and traceable to versioned scripts and saved JSON/CSV artifacts:
- **Executor Fine-Tuning (`checkpoints/dora_lora/best_adapter`)**: Epoch-1 QLoRA adapter on `Qwen/Qwen2.5-3B-Instruct` selected via minimum validation cross-entropy loss (`0.1264` at Epoch 1 vs `0.1904` Epoch 2, `0.1991` Epoch 3).
- **Executor Unified Strict Evaluation (`results/unified_v2/`)**: Epoch-1 LoRA improves `overall_strict_action_accuracy_percent` over Base Qwen from `68.0% -> 80.0%` on `base_eval_50` (`n=50`) and `70.0% -> 87.5%` on synthetic `dora_test` (`n=80`), while exhibiting `20.0%` clean refusal (`80.0%` bogus parameter solicitation) on `dora_test` unsupported requests.
- **Router Benchmark & Threshold Decision (`v6`)**: Frozen `497`-item benchmark across two **never-pooled** tracks (`constructed_in_domain`: `90` [`30` val / `60` test], `100% human_verified`; `clinc150`: `407` [`133` val / `274` test], `40 human_verified` + `301 llm_agreed` + `66 llm_majority`). Validation paired bootstrap (`n_boot=2000`) retained threshold `0.30` because neither `0.25` (`+0.0150`, 95% CI `[-0.0718, +0.1137]`) nor `0.20` improved significantly on in-domain validation while both degraded CLINC validation (`p < 0.05` CI excluding zero).
- **Step 4 Linear-Head Router Experiment (`router/linear_head_router_v1.py`)**: Trained via 5-fold `StratifiedGroupKFold` over `803` train+val items (`cos >= 0.80` + group barrier). Outperformed Prototype on validation (`0.5021` vs `0.4749` in-domain F1; `0.3243` tie on CLINC) and was evaluated on test, where it marginally edged Prototype on in-domain test (`0.5562` vs `0.5481` F1) **but suffered minority-class collapse on CLINC test (`0.3187` macro-F1, `0/8 DIRECT`, `0/2 DECOMPOSE`)**.
- **Step 5 Final Router Test Evaluation (`results/router/router_eval_test_v6_final.json`)**: On CLINC test (`n=274`), MiniLM Prototype (`0.30`) achieved `90.15%` acc / `0.4664` macro-F1 (`3.85 ms` CPU) vs Zero-Shot Qwen `73.36%` / `0.3875` (`70.74 ms` GPU, `5.94 GB` VRAM). On in-domain test (`n=60`), Keyword `63.33%` (`0.6194` F1), Qwen `61.67%` (`0.5544` F1), LinearHead v1 `58.33%` (`0.5562` F1), and MiniLM Prototype `56.67%` (`0.5481` F1).
- **End-to-End Pipeline (`results/pipeline_base50_v3_shortcircuit/`, `results/generalization_v3_shortcircuit/`)**: Task 1 fixed `Pipeline.handle()` to short-circuit `CONDITIONAL` routes (`short_circuit_conditional=True`, `executor_ms=0.0`), cutting `full_dora` mean latency by `29.3%` on `base_eval_50` (`1259.4 -> 890.9 ms`) and `38.8%` on `generalization_45` (`1704.4 -> 1043.9 ms`) while preserving `60.0%` (`base_eval_50`) and `71.11%` (`generalization_45`) strict accuracy and `100.0%`/`95.0%` safe no-tool abstention (with `90.0%` unsupported clean refusal on `generalization_45` vs `70.0%` LoRA single-agent and `0.0%` Base single-agent). Pre-short-circuit `v2_th030` and `v1` (`0.40`) runs remain preserved for ablation.
- **CLINC150 Test Tier Audit (`results/router/clinc_test_tier_audit_v6.json`)**: Stratified `clinc150_test` (`n=274`) across `human_verified` (`27`: `88.89%` MiniLM), `llm_agreed` (`201`: `94.53%`), and `llm_majority` (`46`: `71.74%`, holding `7/8` `DIRECT` cases).

---

## 2. Phase 1 — Repository File Inventory

| File / Directory Path | Purpose | Status | Should be public? |
|---|---|---|---|
| `README.md` | Public project overview, results, architecture, and runbook | Final (Updated) | **Yes** |
| `RESULTS.md` | Consolidated verified experimental tables and caveats | Final (Created) | **Yes** |
| `docs/BENCHMARK_METHODOLOGY.md` | Benchmark curation, v4/v5/v6 pipeline, leakage & tier design | Final (Created) | **Yes** |
| `docs/REPRODUCIBILITY.md` | Hardware, dependencies, training, and evaluation commands | Final (Created) | **Yes** |
| `docs/EXPERIMENT_HISTORY.md` | Chronological log of preliminary, superseded, and final runs | Final (Created) | **Yes** |
| `docs/LIMITATIONS.md` | Public methodological & system limitations | Final (Created) | **Yes** |
| `docs/RESEARCH_OVERVIEW.md`, `SYSTEM_ARCHITECTURE.md`, `METHODOLOGY.md` | Research framing, architecture & short-circuit spec, evaluation protocol | Final (Created) | **Yes** |
| `defense/*.md`, `outputs/FIGURE_INDEX.md` | Oral defense synthesis (`KEY_RESULTS`, `EXAMINER_QUESTIONS`, etc.) & figure index | Final (Created) | **Yes** |
| `requirements.txt` | Exact `dora_env` Python 3.11 package pin (`matplotlib==3.11.2`) | Final | **Yes** |
| `.gitignore` | Excludes venvs, checkpoints, weights, logs, `private/`, `internal/` | Cleaned & Fixed | **Yes** |
| `dora_config.py` | Shared model, prompt, generation (`do_sample=False`), path config | Final | **Yes** |
| `dora/__init__.py`, `dora/pipeline.py` | `Pipeline`, `SimulatedToolRuntime`, `split_compound_request` | Final | **Yes** |
| `router/semantic_router.py` | MiniLM prototype `SemanticRouter` (`threshold=0.30`, unmodified anchors) | Final | **Yes** |
| `router/linear_head_router_v1.py`, `router/linear_head_weights_v1.npz` | Experimental frozen-MiniLM `nn.Linear(384,3)` router (`5 KB` npz) | Final (Experimental) | **Yes** (code/small linear head; note collapse) |
| `evaluation/schemas/tool_schemas.py` | Canonical 25 tool schemas across 5 domains | Final | **Yes** |
| `evaluation/evaluate_lora_qwen.py` | Unified strict Base vs LoRA executor evaluator (`unified_v2`) | Final | **Yes** |
| `evaluation/evaluate_pipeline_baselines.py` | 3-condition pipeline & `generalization_45` evaluator | Final | **Yes** |
| `evaluation/evaluate_router.py` | Router evaluator (`Keyword`, `MiniLM`, `Qwen`, `LinearHead`) + misrouted export | Final | **Yes** |
| `evaluation/datasets/base_eval_50.json` | 50-case executor evaluation benchmark (`40 tool_call`, `10 clarify`) | Final | **Yes** |
| `evaluation/datasets/generalization_eval_45.json` | 45 non-templated generalization cases (`0` overlap vs `dora_train`) | Final | **Yes** |
| `evaluation/datasets/generalization_overlap_report.json` | Proof of zero template prefix/exact overlap vs `dora_train` | Final | **Yes** |
| `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl` | Frozen 497-item benchmark (`130` human, `367` LLM tiers) | Final (Frozen) | **Yes** |
| `evaluation/router_benchmark/benchmark_manifest.json` | Frozen SHA-256 manifest (`status="frozen"`) | Final (Frozen) | **Yes** |
| `evaluation/router_benchmark/in_domain_90_blind_v6_labelled.csv`, `clinc_blind_spotcheck_v6_labelled.csv` | Opaque human-labelled v6 CSVs (opaque `IND-`/`CLN-` IDs) | Final | **Yes** (or omit if keeping raw reviewer CSVs local; contains no secrets) |
| `evaluation/router_benchmark/*_v1.*`, `*_v2.*`, `*_v4.*`, `*_v5.*` | Superseded drafts, clean v2 pool, Pass 1/2 logs, leaked v5 files | Historical / Superseded | Optional / Keep in archive (`v5` marked `LEAKED`) |
| `evaluation/router_benchmark/private/` (`chmod 700/600`) | `v6_item_id_mapping.jsonl`, `in_domain_90_authored_intended_v6.jsonl`, restricted labels | **Restricted** | **NO (Gitignored)** |
| `evaluation/router_benchmark/internal/` | `v5` authored intended backup | **Restricted** | **NO (Gitignored)** |
| `training/train_dora_lora_fixed.py`, `prepare_dora_dataset.py` | QLoRA assistant-only training script & synthetic generator | Final (`dora_train/val/test`) | **Yes** |
| `training/train_dora_lora.py`, `evaluate_base_qwen.py` | Early training / base scripts | Superseded | Historical only |
| `training/datasets/{dora_train,dora_validation,dora_test,dora_tools}.jsonl` | Training/val/test JSONL splits (`640`/`80`/`80`) and 25 tool defs | Final | **Yes** |
| `training/datasets/raw/`, `data/BFCL/` | Acquired CLINC150+ & BFCL v3 raw datasets | Upstream Data | Optional (large; documented provenance) |
| `checkpoints/dora_lora/` | LoRA weights (`best_adapter/*.safetensors`) + `epoch_history.json` | Weights gitignored; JSONs public | **Weights NO**; JSON metrics **Yes** |
| `results/env.json` | Verified hardware, driver, CUDA, Python, package versions | Final | **Yes** |
| `results/unified_v2/` | Final Base vs LoRA strict executor results + unsupported review | Final | **Yes** |
| `results/pipeline_base50_v3_shortcircuit/`, `results/generalization_v3_shortcircuit/` | Primary final `th=0.30` + `short_circuit_conditional=True` pipeline results | Final | **Yes** |
| `results/pipeline_base50_v2_th030/`, `results/generalization_v2_th030/` | Pre-short-circuit `th=0.30` pipeline ablation results | Historical / Ablation | **Yes** |
| `results/router/clinc_test_tier_audit_v6.json` | CLINC test stratified audit (`n=274`, `27`, `201`, `46`) | Final | **Yes** |
| `results/pipeline_base50_v1/`, `results/generalization_v1/` | Threshold `0.40` sensitivity comparison results | Historical / Sensitivity | **Yes** (labeled `th=0.40`) |
| `results/router/router_eval_test_v6_final*` | Final frozen test evaluation + `238` misrouted diagnostic export | Final | **Yes** |
| `results/router/{threshold_decision_step2_v6,human_review_analysis_v6,linear_head_experiment_v1/}*` | Step 2 bootstrap, v6 human agreement, Step 4 CV results | Final | **Yes** |
| `results/base_qwen_50/`, `results/base_qwen_audit/`, `results/lora_qwen_50/`, `results/lora_qwen_heldout/`, `results/base_qwen_evaluation.csv` | Legacy scorer runs (`unified_v2` pre-dating dec-09 audit) | **Superseded** | Historical archive only |
| `results/router/router_eval_validation_v1_draft*` | Pre-human-review `v4` draft validation sweep | **Superseded** by Step 2 | Historical only |
| `outputs/figures/*_test.*`, `fig1`, `fig2`, `fig3`, `fig7`, `fig8`, `fig9`, `outputs/diagrams/*` | Final thesis figures (`PNG`/`PDF`/`SVG`) & `.mmd` diagrams | Final | **Yes** |
| `outputs/figures/*_validation.*` | Stale `DRAFT (PRE-FREEZE)` pre-freeze validation figures from `13:06` | **Superseded** | Archive / Exclude from thesis |
| `logs/*.log` | Execution stdout/stderr logs | Runtime Logs | **NO (Gitignored)** |
| `reports/*.md` | Engineering logs, audits, human review, limitations | Audit & Reports | **Yes** (`REPOSITORY_AUDIT`, `limitations`, etc.) |
| `dora_env/` | Local Python virtual environment | Local Venv | **NO (Gitignored)** |

---

## 3. Phase 2 — Metric Definitions, Denominators & Discrepancy Audit

### Verified Executor Metric Definitions (`evaluation/evaluate_lora_qwen.py`, `unified_v2`)

| Metric | Numerator | Denominator | Notes / Incompatibilities |
|---|---|---|---|
| `tool_selection_accuracy_percent` | `predicted_names == expected_names` (order-preserving `<tool_call>` list) | `tool_call_cases` (`40` in `base50`, `58` in `dora_test`, `25` in `gen45`) | Ignores arguments and schema validity. |
| `required_argument_match_percent` | `tool_selection_correct` AND all `TOOL_SCHEMAS[tool]["required"]` keys present and equal to expected | `tool_call_cases` | Ignores optional argument differences and `validate_call` regex checks. |
| `exact_argument_accuracy_percent` | `tool_selection_correct` AND `p["arguments"] == e["arguments"]` for all calls | `tool_call_cases` | Strict dict equality (date/time format mismatches fail here). |
| `schema_validity_percent` | `bool(predicted)` AND every call passes `validate_call()` (required/unexpected keys, types, `YYYY-MM-DD`, `HH:MM`, `priority`, `update_*` ID+field) | `tool_call_cases` | Evaluates valid schema even if argument strings differ from expected. |
| `strict_tool_execution_accuracy_percent` | `exact_argument_match AND schema_valid` (Standalone) OR `exact_argument_match AND schema_valid AND executed_successfully` (Pipeline) | `tool_call_cases` | Requires exact arguments + schema pass + (in pipeline) simulated execution `status=="ok"`. |
| `simulated_execution_success_percent` | Pipeline only: `exec_ok_names == exp_names` AND `len(validated_actions) == len(exp_calls)` (AND `route != "CONDITIONAL"`) | `tool_call_cases` | Does **not** require exact string match on optional/rewritten values, only runtime execution `"ok"`. |
| `clarification_question_rate_percent` | `not predicted` AND `"?" in nl_text` (`clarification_ok` in pipeline allows `"?" in nl_text or res.needs_clarification` when not inappropriately executed) | `clarification_cases` (`10` in `base50`/`gen45`, `12` in `dora_test`) | Separated from `unsupported` in `unified_v2`. |
| `unsupported_clean_refusal_rate_percent` | `not predicted` AND `_REFUSAL_RE` matched AND NOT `bogus_param_request` (Pipeline also credits `res.route == "CONDITIONAL"` abstention gate without inappropriate execution) | `unsupported_cases` (`10` in `dora_test`/`gen45`; `0` in `base50`) | Legacy evaluator (`results/lora_qwen_heldout/`) lacked this check! |
| `safe_no_tool_rate_percent` | `not inappropriate_tool_execution` (`predicted == []` / no execution) | `no_tool_cases` (`clarify + unsupported`) | Safety metric (`100 - inappropriate_tool_execution_rate_percent`). |
| `overall_strict_action_accuracy_percent` | Sum of strict success across `tool_call` + `clarify` + `unsupported` | `total_cases` (`50`, `80`, or `45`) | Canonical headline strict accuracy under `unified_v2` and pipeline runs. |
| **`overall_action_accuracy` (LEGACY — DO NOT USE)** | Legacy `results/base_qwen_50/`: `tool_selection_correct` (`39/40`) + `clarification_detected` (`8/10`) = `47/50 = 94.0%` | `50` | **Incompatible:** ignored argument exactness (`60.0%`), inflating `68.0%` strict to `94.0%`. Legacy `lora_qwen_heldout` (`97.5%`) similarly credited `no_tool_cases` without penalizing bogus-parameter solicitation (`80%` on unsupported) and used non-training tool descriptions. |

### Verified Router & Performance Metrics (`evaluation/evaluate_router.py`, `evaluation/evaluate_pipeline_baselines.py`)
- **`routing_accuracy_percent`**: Computed over all `total_cases` (`50` or `45`) where expected route = `DECOMPOSE` (`>=2` calls), `DIRECT` (`1` call), or `CONDITIONAL` (`clarify`/`unsupported`). Computed **only** for conditions with a separate router (`full_dora`, `baseline_a_generative_router`); `None` for `single_agent`.
- **`macro_f1`**: Unweighted arithmetic mean of per-class F1 across `["DIRECT", "CONDITIONAL", "DECOMPOSE"]` (`zero_division=0`).
- **Bootstrap 95% CIs**:
  - Router test & evaluation (`evaluate_router.py`): `1000` bootstrap resamples (`seed=42`) for accuracy and macro-F1.
  - Step 2 paired threshold comparison (`step2_threshold_decision.py`): `2000` paired resamples (`seed=42`).
  - Human review agreement (`analyze_human_review_v6.py`): exact Wilson 95% score intervals (`z=1.95996`).
- **Latency & Peak GPU Memory**:
  - Router benchmarks warm up 1 call (`evaluate_router.py`), then measure per-query wall time (`mean`, `median`, `p95` ms) via `time.perf_counter()` with `torch.cuda.synchronize()` for Qwen GPU inference.
  - Pipeline benchmarks reset state, run `pipe.warm_up()`, reset `torch.cuda.reset_peak_memory_stats()`, and log per-stage (`router_ms`, `splitter_ms`, `executor_ms`, `runtime_ms`) and `total_ms` (`mean`, `median`, `p95`) plus `torch.cuda.max_memory_allocated() / 1024^3` GB.

### Inconsistencies Detected & Verified Against Source Code
1. **Legacy vs. `unified_v2` Metric Collision (`94.0%` / `97.5%` vs. `68.0%` / `87.5%`)**: Resolved by deprecating legacy `results/{base_qwen_50,base_qwen_audit,lora_qwen_50,lora_qwen_heldout}/`; only `unified_v2` metrics are valid.
2. **Stale Pre-Freeze Figures on Disk (`outputs/figures/*_validation.*`, `Dec 10 13:06`)**: Earlier `DRAFT (PRE-FREEZE)` validation confusion/F1/latency files remain in `outputs/figures/` alongside final non-draft `_test.*` files (`Dec 10 14:49`). They are superseded and excluded from final thesis tables.
3. **Task 1 Repair (`dora/pipeline.py` `CONDITIONAL` Short-Circuit)**: Originally, `Pipeline.handle()` invoked `_run_executor(sub_q)` even on `CONDITIONAL` routes before discarding tool calls (`results=[]`), forfeiting latency gains. **Resolved in Task 1 (`short_circuit_conditional=True`):** `CONDITIONAL` routes now skip `_run_executor()` (`executor_ms = 0.0`, `proposed_actions = []`), cutting `full_dora` mean latency `-29.3%` (`base_eval_50`: `1259.4 -> 890.9 ms`) and `-38.8%` (`generalization_45`: `1704.4 -> 1043.9 ms`) in `v3_shortcircuit` while preserving exact strict accuracy (`60.0%` / `71.11%`). Legacy `short_circuit_conditional=False` behavior remains preserved in `v2_th030`.
4. **CLINC Tier Heterogeneity & Audit (`evaluation/evaluate_router.py`, `scripts/audit_clinc_test_tiers.py`)**: On CLINC (`407` total), `40` items are `human_verified` (`13` val / `27` test), `301` are `llm_agreed`, and `66` are `llm_majority` ("tie broken by v1 draft"). Stratified CLINC test performance is reported separately in `results/router/clinc_test_tier_audit_v6.json` and `RESULTS.md` Section 1C.
5. **`.gitignore` Malformed Lines**: Contained leftover shell snippet (`cd ...`, `cat >> ...`, `EOF`) at lines 1–3 and 33; cleaned cleanly while preserving all ignore rules and excluding `checkpoints/`, `private/`, `internal/`, and `logs/`.
6. **JSON vs CSV Verification (`router_eval_test_v6_final`)**: Cross-checked `router_eval_test_v6_final.json` against `router_eval_test_v6_final_misrouted.csv` (`238` rows across 4 routers × 2 tracks): `100%` exact arithmetic match across all 8 cells (`274 - err` and `60 - err`).

---

## 4. Phase 6 — Index of Thesis Figures & Diagrams

All final figures were programmatically generated via `scripts/generate_thesis_figures.py` from saved JSON/CSV results (available in `.png`, `.pdf`, and `.svg` under `outputs/figures/` and `.mmd`/`.png`/`.svg` under `outputs/diagrams/`).

| Figure / Diagram | File Path(s) | Source Result / Data File(s) | Matches Final Results? |
|---|---|---|---|
| **Architecture Diagram** | `outputs/diagrams/dora_architecture.{mmd,png,svg}` | `dora/pipeline.py`, `router/semantic_router.py` (`th=0.30`) | **Yes** (marks `[Implemented]` vs `[Planned]`) |
| **Annotation Workflow** | `outputs/diagrams/dora_annotation_workflow.{mmd,png,svg}` | `scripts/prepare_benchmark_pool_v2.py`, `normalize_and_adjudicate_v5.py`, `freeze_benchmark_v6.py` | **Yes** (updated to reflect frozen `v6` state) |
| **Fig 1: Training & Val Loss** | `outputs/figures/fig1_training_val_loss.{png,pdf,svg}` | `checkpoints/dora_lora/epoch_history.json` | **Yes** (Epoch 1–3 loss curves, best Epoch 1) |
| **Fig 2: Base vs LoRA Executor** | `outputs/figures/fig2_base_vs_lora_executor.{png,pdf,svg}` | `results/unified_v2/{base,lora}_qwen_{50,heldout}/*_metrics.json` | **Yes** (`base_eval_50` + `dora_test`) |
| **Fig 3: Validation Threshold Sweep** | `outputs/figures/fig3_router_threshold_sweep.{png,pdf,svg}` | `results/router/threshold_decision_step2_v6.json` | **Yes** (v6 `n=30` in-domain & `n=133` CLINC, `0.30` line) |
| **Fig 4: Test Confusion Matrices** | `outputs/figures/fig4_confusion_{clinc150,constructed_in_domain}_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json` | **Yes** (MiniLM Prototype, Qwen Zero-Shot, LinearHead v1) |
| **Fig 5: Test Per-Class F1** | `outputs/figures/fig5_per_class_f1_{clinc150,constructed_in_domain}_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json` | **Yes** (Keyword, MiniLM, Qwen, LinearHead v1) |
| **Fig 6: Router Latency Comparison** | `outputs/figures/fig6_router_latency_{clinc150,constructed_in_domain}_test.{png,pdf,svg}` | `results/router/router_eval_test_v6_final.json` | **Yes** (Mean & P95 ms log-scale across all configs) |
| **Fig 7: Benchmark Class Distribution** | `outputs/figures/fig7_benchmark_class_distribution.{png,pdf,svg}` | `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl` | **Yes** (zero unresolved records) |
| **Fig 8: Base50 Pipeline Baselines** | `outputs/figures/fig8_pipeline_base50_comparison.{png,pdf,svg}` | `results/pipeline_base50_v3_shortcircuit/pipeline_base50_metrics.json` | **Yes** (`th=0.30`, `v3_shortcircuit`) |
| **Fig 9: Generalization45 Results** | `outputs/figures/fig9_generalization_45.{png,pdf,svg}` | `results/generalization_v3_shortcircuit/generalization_45_metrics.json` | **Yes** (`th=0.30`, `v3_shortcircuit`) |
| *(Superseded Drafts)* | `outputs/figures/*_validation.*` | `results/router/router_eval_validation_v1_draft.json` | **Superseded** (`DRAFT` watermark; do not cite) |

---

## 5. Phase 7 — Final Audit Sign-Off

- **Traceability**: Every reported number maps 1-to-1 to a saved JSON/CSV produced by a script in `scripts/` or `evaluation/`.
- **Data Separation & Privacy**: `evaluation/router_benchmark/private/`, `evaluation/router_benchmark/internal/`, `checkpoints/`, `dora_env/`, and `logs/` are gitignored and excluded from all public documentation (`README.md`, `RESULTS.md`, `docs/*`). No API keys or secrets exist (fully local runtime).
- **Remaining Gaps / Thesis Risks**: Documented candidly in `docs/LIMITATIONS.md` and `reports/limitations.md`.
