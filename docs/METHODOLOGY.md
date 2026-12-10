# DORA — Experimental Methodology

Detailed protocols across model training, benchmark engineering, statistical evaluation, and fairness controls. Refer to [docs/BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) for benchmark v4–v6 curation details.

---

## 1. Executor Fine-Tuning & Validation Protocol

- **Dataset Construction (`training/prepare_dora_dataset.py`):** Synthetic dialogues partitioned by scenario `group_id` into `dora_train.jsonl` (`640`), `dora_validation.jsonl` (`80`), and `dora_test.jsonl` (`80`, `13` underlying scenarios) with `25` unified tool definitions (`dora_tools.jsonl`). Categories: single `tool_call`, `multi_tool`, `clarification`, and `unsupported`.
- **Assistant-Only Supervision (`training/train_dora_lora_fixed.py`):** QLoRA (`r=16`, `alpha=32`, dropout `0.05`) trained with `seed=42`, `lr=1e-4`, `batch_size=1`, `grad_accum=8`, `max_length=4096` for `3` epochs. Model selection occurred strictly via `dora_validation.jsonl` loss (`Epoch 1 = 0.1264`, `Epoch 2 = 0.1904`, `Epoch 3 = 0.1991`), freezing `best_adapter` at Epoch 1 without consulting `dora_test.jsonl` or `base_eval_50.json`.

---

## 2. Unified Strict Executor Scoring (`unified_v2`)

Implemented identically in `evaluation/evaluate_lora_qwen.py` across `Base` and `Epoch-1 LoRA`:
- Both models receive identical `SYSTEM_MESSAGE`, `dora_tools.jsonl` schemas (`DORA tool: <name>`), greedy decoding (`do_sample=False`), and `validate_call()` constraints (`YYYY-MM-DD`, `HH:MM`, `priority`, `update_*` payload checks).
- **`tool_call`**: Correct **only if** predicted tool sequence matches expected, arguments match expected dict strictly, AND all calls pass `validate_call()`.
- **`clarify`**: Correct **only if** zero tool calls emitted AND natural-language output asks a question (`"?"`).
- **`unsupported`**: Correct **only if** zero tool calls emitted AND refusal regex matches AND no bogus parameter solicitation (`"?"` or `_BOGUS_PARAM_RE`) occurs.
- *(Supersedes incompatible legacy `results/base_qwen_50` and `results/lora_qwen_heldout` scorers.)*

---

## 3. Router Evaluation, Statistical Thresholding & Linear-Head CV

- **Strict Track Separation:** `constructed_in_domain` (`30` val / `60` test, `100%` human-verified) and `clinc150` (`133` val / `274` test, `40` human + `367` LLM-adjudicated) are never pooled into one metric.
- **Validation Threshold Decision (`scripts/step2_threshold_decision.py`):** Pre-declared rule retained `0.30` unless an alternative threshold yielded a positive macro-F1 improvement whose `n_boot=2000` paired bootstrap 95% CI excluded `0.0`. Both `0.25` and `0.20` failed on in-domain (`n=30`) and significantly degraded `clinc150` (`n=133`).
- **Step 4 Grouped-CV Linear Head (`scripts/step4_linear_head_experiment.py`):** Labels derived exclusively from `dora_train.jsonl` assistant `tool_calls` structure (`360 DIRECT`, `80 DECOMPOSE`, `200 CONDITIONAL`) combined with validation splits (`803` total items). `StratifiedGroupKFold(n_splits=5)` with Union-Find clustering (`base_group` + `cos >= 0.80`) prevented scenario/paraphrase fold leakage. Test data was never accessed before freezing `benchmark_manifest.json` (`status="frozen"`).
- **Single-Pass Frozen Test Evaluation (`--mode test`, `v6_final`):** Enforced SHA-256 verification of `adjudicated_benchmark_v6.jsonl` and `semantic_router.py` against `benchmark_manifest.json`, computing 1,000-resample bootstrap 95% CIs, CPU/GPU latency (`mean`, `median`, `P95`), and exporting all `238` misrouted diagnostic cases.
- **Validation Centroid-Dilution Study & Candidate `v7` Selection (`scripts/run_router_architecture_experiment.py`, `scripts/run_final_test_evaluation_v7.py`):** Evaluated 5 variants strictly on validation splits (`constructed_in_domain_val` `n=30`, `clinc150_val` `n=133`, `dora_validation.jsonl` `n=80`), selecting `v2_domain_subcentroids @ 0.40` without touching test data, then evaluated the frozen candidate vs. `v1_baseline @ 0.30` in a single un-altered test pass (`results/final_test_evaluation_v7_candidate/`).

---

## 4. Latency & Memory Measurement Protocol

- Every latency benchmark executes warm-up inference prior to measurement, synchronizes CUDA (`torch.cuda.synchronize()`) around GPU generation, resets `torch.cuda.reset_peak_memory_stats()`, and measures router CPU/GPU time, splitter time, executor GPU time, runtime time, and end-to-end wall time separately.
- **Non-Templated Generalization Construction (`scripts/build_generalization_eval.py`):** Verified `0` shared template prefixes, `0` exact duplicates, max 4-gram Jaccard `0.1429`, and max MiniLM cosine `0.8331 < 0.85` against `dora_train.jsonl` (`evaluation/datasets/generalization_overlap_report.json`).
