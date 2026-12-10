# DORA Benchmark Methodology

## 1. Benchmark Tracks & Policy Authority

The DORA routing benchmark (`497` examples, frozen in `evaluation/router_benchmark/benchmark_manifest.json` under `spec_version: v6-frozen`) evaluates three-way request classification under `training/datasets/DORA_ANNOTATION_POLICY.md` (`v1.0`):
- **`DIRECT`**: Single supported action with all required arguments available for one of DORA's 25 registered tools (`Calendar`, `Reminders`, `Notes`, `Tasks`, `Files`).
- **`CONDITIONAL`**: Request requires clarification, disambiguation, or abstention, tagged with one reason (`missing_info`, `ambiguous`, `unsupported_capability`, or `non_action_or_query`).
- **`DECOMPOSE`**: Two or more distinct tool actions requiring separate operations (explicit conjunction traps in noun phrases such as `"research and development"` remain `DIRECT`).

Two strictly separate evaluation tracks are maintained and **never pooled**:
1. **`constructed_in_domain` (`n = 90`: `30` validation, `60` test)**: Distinct scenarios authored across all 5 domains plus compound and ambiguous/unsupported cases, intentionally including `"and"` noun-phrase traps (`is_trap = true`). All `90` items are `human_verified`.
2. **`clinc150` (`n = 407`: `133` validation, `274` test)**: Subsampled from `clinc/clinc_oos` (`plus` configuration) to measure out-of-domain abstention and cross-domain robustness.

---

## 2. Leakage Controls & Limitations

Raw `v1` queues contained `151` CLINC validation and `302` CLINC test records alongside `90` in-domain scenarios (`scripts/prepare_benchmark_pool_v2.py`):
- Using `all-MiniLM-L6-v2` cosine similarity with threshold `0.85`, **`18 / 151` CLINC validation** and **`28 / 302` CLINC test** records (`46` total) collided with router anchor phrases (`semantic_router.py`), `dora_train.jsonl`, or cross-split items and were removed, yielding **`133` validation + `274` test = `407` clean CLINC items**.
- `21` in-domain scenarios that exceeded `0.85` against anchors/training templates were rewritten cleanly (`in_domain_{validation,test}_v2.jsonl`) while maintaining `0` collisions `>= 0.85` across anchors, training, or splits.
- For the `45`-case `generalization_eval_45.json` end-to-end suite (`scripts/build_generalization_eval.py`), automated overlap verification (`evaluation/datasets/generalization_overlap_report.json`) confirmed **`0` shared template prefixes**, **`0` exact duplicates**, max 4-gram Jaccard **`0.1429`**, and max MiniLM cosine **`0.8331 < 0.85`** against `dora_train.jsonl`.

**Limitation Disclosure:** Because `prepare_benchmark_pool_v2.py` uses `all-MiniLM-L6-v2` (the same embedding model used by `SemanticRouter`), cosine `>= 0.85` filtering is an **empirical heuristic, not a formal proof of distributional independence**.

---

## 3. Two-Pass LLM Annotation History (`v4` -> `v5`)

To minimize uncalibrated single-model bias on the `497` clean items, two distinct local open-weight models from different model families were run at `temperature = 0.0` with shuffled item order and byte-identical 5-domain / 25-tool-name capability lists (`v4` prompts, `scripts/run_llm_annotation_passes.py`):
- **Pass 1**: `microsoft/Phi-3.5-mini-instruct@2fe192450127` (`fp16`, `batch_size=8`, `shuffle_seed=101`) -> `496/497` valid JSON, `1` `json_parse_failed`. Exhibited strong `CONDITIONAL` over-prediction (`406/407` on CLINC, `57/90` on in-domain).
- **Pass 2**: `mistralai/Mistral-7B-Instruct-v0.3@c170c708c41d` (`4-bit NF4`, `batch_size=8`, `shuffle_seed=202`) -> `362/497` strict valid labels; `135/497` emitted valid JSON placing `CONDITIONAL` sub-reason slugs (`non_action_or_query`: `97`, `unsupported_capability`: `38`) inside `"label"` instead of `"CONDITIONAL"`.
- **`v5` Symmetric Normalization (`scripts/normalize_and_adjudicate_v5.py`)**: Preserving all `v4` files untouched, an identical deterministic rule mapped those four `CONDITIONAL` reason strings in `"label"` to `CONDITIONAL` across both passes (`0` mapped in Pass 1, `135` mapped in Pass 2), raising raw inter-model agreement from `49.63% -> 80.10%` (`kappa: 0.0071 -> 0.0214`) on CLINC and `20.00% -> 31.11%` (`0.0731 -> 0.1232`) on in-domain.
- **Adjudication Tiers**:
  - `llm_agreed`: Pass 1 and Pass 2 agreed on normalized label with both confidences `>= 0.8`.
  - `llm_majority`: Disagreements resolved by **"tie broken by v1 draft"** (verified in `scripts/generate_clinc_draft_annotations.py` to depend on CLINC `original_label` intent tables and `dora_eng_assistant` heuristics — **not an independent third annotator**).
  - `needs_review`: Remaining `26/90` in-domain items (`0` CLINC items) lacking agreement/majority.

---

## 4. Blind Review Repair (`v5` -> `v6`) & Final Label Assignment

1. **`v5` Blind Exposure Defect & Repair**: The initial `v5` review exports (`in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.csv`) leaked class tags (`_(dir|con|dec)_` in in-domain `example_id`) and split/index order (`source_split` + `example_id`). Both were marked `LEAKED` (`evaluation/router_benchmark/V5_BLIND_FILES_LEAKAGE_NOTE.md`) and excluded from ingestion.
2. **Opaque `v6` Export (`scripts/repair_blind_files_v6.py`)**: All `90` in-domain items (containing `26/26` `needs_review` items with zero duplication) and the `40`-item stratified 10% CLINC spot-check sample (`seed=42`: `13` validation, `27` test; exact reproducibility verified) were deterministically shuffled (`random.Random(20261210).shuffle`) and assigned opaque IDs (`IND-001`–`IND-090`, `CLN-001`–`CLN-040`) with empty `label`, `reason`, and `notes`. Private mappings and authored keys were isolated under `evaluation/router_benchmark/private/` (`chmod 700` / `600`, gitignored).
3. **Human Verification & Disagreement Resolution (`scripts/ingest_blind_reviews_v6.py`)**:
   - The author labelled all `90` in-domain and `40` CLINC spot-check rows (`130` items -> `review_status="human_verified"`, `reference_label_source="human"`). `0` rows carried `"unsure"` notes.
   - On `4 / 90` in-domain items where the human label differed from the authored intended label (`86/90 = 95.56%`, `kappa=0.9333`), **the human label was adopted as final** per the pre-declared rule.
   - The remaining `367` CLINC items retain their `v5` automated status (`301` `llm_agreed`, `66` `llm_majority`).
   - All benchmark files were frozen in `evaluation/router_benchmark/benchmark_manifest.json` (`status="frozen"`) before running `--mode test`.
   - **Public Benchmark Sanitization:** To prevent `blind_item_id` (`IND-xxx`/`CLN-xxx` <-> `example_id`) linkage in the public repository without modifying the frozen source (`adjudicated_benchmark_v6.jsonl`), `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` strips `blind_item_id` while preserving all `497` records, splits, and reference labels identically (`adjudicated_benchmark_v6.jsonl` is excluded via `.gitignore`).

**Exposure Caveat:** Because the author briefly saw the `v5` files before `v6` was generated, the `130` human-verified ratings cannot be claimed as strictly naive double-blind ratings.

---

## 5. Validation / Test Separation & Threshold Selection

- **Development & Tuning**: Only `validation` splits (`n=30` `human_verified` in-domain; `n=133` CLINC) and `dora_train.jsonl` (`n=640`) were accessed during Steps 2 and 4. Test predictions/labels were locked behind `status == "frozen"` in `evaluation/evaluate_router.py`.
- **Threshold Retention (`0.30`)**: Validation sweep over `{0.20..0.50}` (`scripts/step2_threshold_decision.py`, `2000` paired bootstrap resamples) confirmed `0.30` must be retained: `0.25` (`+0.0150` F1, CI `[-0.0718, +0.1137]`) and `0.20` (`+0.0187`, `[-0.1101, +0.1508]`) showed no statistically distinguishable gain on in-domain validation (`n=30`) while significantly degrading CLINC validation (`-0.0067` and `-0.0152`, 95% CIs strictly below `0`).
- **Linear Head Experiment (`scripts/step4_linear_head_experiment.py`)**: 5-fold `StratifiedGroupKFold` over `803` train+val items (`cos >= 0.80` + group barrier, `0` cross-fold leakage) evaluated frozen MiniLM + `nn.Linear(384, 3)` before test freeze.
- **Final Test Evaluation (`--mode test`)**: Executed **once** per finalized router configuration after verifying manifest SHA-256 checksums (`adjudicated_benchmark_v6.jsonl`: `7082d3cc...`, `semantic_router.py`: `d15f7490...`).
