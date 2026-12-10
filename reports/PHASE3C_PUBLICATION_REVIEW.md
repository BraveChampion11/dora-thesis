# Phase 3C: Final GitHub Publication Review

**Date:** 2026-12-10  
**Repository:** `<repo_root>` (`branch: main`, `HEAD: d636f2b`)  
**Remote:** `origin -> https://github.com/BraveChampion11/dora-thesis.git` (`fetch` & `push`)  
**Mode:** Inspection-only (`0` edits to existing files, `0` staging/committing/pushing, `0` experiments)  
**Sources Reviewed:** [`PHASE3A_REPOSITORY_AUDIT.md`](PHASE3A_REPOSITORY_AUDIT.md), [`PHASE3B_CLEANUP_REPORT.md`](PHASE3B_CLEANUP_REPORT.md), [`FINAL_TEST_EVALUATION_REPORT.md`](FINAL_TEST_EVALUATION_REPORT.md), [`PHASE2_CLAIMS_VERIFICATION.md`](PHASE2_CLAIMS_VERIFICATION.md), [`RESULTS.md`](../RESULTS.md), [`README.md`](../README.md), [`outputs/FIGURE_INDEX.md`](../outputs/FIGURE_INDEX.md), Git state (`status`, `diff`, `diff --cached`, `ls-files`).

---

## Final Verdict: **NOT READY TO COMMIT**

**Why `NOT READY TO COMMIT`:** Security, `.gitignore` rules, local path sanitization, and `adjudicated_benchmark_v6_public.jsonl` (`497` records, `0` `blind_item_id`) are cleanly in place, **but two explicit review blockers remain unresolved under the Phase 3C checklist:**
1. **Check 5 Literal Conflict (`frozen test results` not excluded):** Check 5 requires confirming that *"frozen test results, private annotations, checkpoints, model weights, credentials, scratch files, and DRAFT validation figures are excluded."* While private annotations, checkpoints, model weights, credentials, scratch logs, and all `18` `DRAFT` validation figures **are** excluded, the frozen test evaluation outputs (`results/final_test_evaluation_v7_candidate/`, `results/router/router_eval_test_v6_final*`, and tracked `results/unified_v2/`) are **not excluded** in `.gitignore` (and were previously listed for public release in `PHASE3A_REPOSITORY_AUDIT.md` §9 to substantiate `RESULTS.md` and `fig2`–`fig9`). User decision is required on whether to commit those test JSON/CSV results publicly (Option A) or exclude frozen test result files (Option B).
2. **Clean-Clone Script & Index Drift (`adjudicated_benchmark_v6.jsonl` / `FIGURE_INDEX.md`):**
   - `scripts/generate_thesis_figures.py` (`L308`), `evaluation/evaluate_router.py` (`L144`, `L268`, `L417`), and `scripts/run_final_test_evaluation_v7.py` (`L45`, `L67`) still reference `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl` (now gitignored in favor of `adjudicated_benchmark_v6_public.jsonl`). On a fresh clone, `fig7_benchmark_class_distribution` and router test scripts cannot find that filename directly unless pointed to `adjudicated_benchmark_v6_public.jsonl` (note: copying `v6_public` will also change SHA-256 `7082d3cc...` vs `benchmark_manifest.json`).
   - `outputs/FIGURE_INDEX.md` (`L48`) still contains a stale sentence stating `"dora_architecture, fig8, and fig9 were regenerated after Task 1's v3_shortcircuit rerun (Dec 10)"` even though its own table (`L25`–`34`) correctly references `v7_candidate` (`Candidate v2 @ 0.40`).
   - Additionally, `evaluation/router_benchmark/v6_review_ingestion_log.json` (unignored) still contains `4` explicit `IND-xxx` <-> `example_id` pairs (`dora_rt_*`), partially bypassing `blind_item_id` removal unless excluded from staging.

---

## 1. Git Status, Branch, Remote & Diff Summary

- **Branch & Remote:** `* main d636f2b [origin/main] Update DORA project and research artifacts` -> `https://github.com/BraveChampion11/dora-thesis.git` (`fetch` and `push`).
- **Staged Changes (`git diff --cached`):** `1` entry only:
  - `D  .vscode/settings.json` (`7` lines deleted from index via `git rm --cached`; `git ls-files .vscode/settings.json` is empty). Confirmed intentional (file contained malformed concatenated `{...}{...}` JSON) and verified local `.vscode/settings.json` remains intact on disk and ignored via `.gitignore`.
- **Unstaged Modifications to Existing Tracked Files (`7` files):**
  1. `.gitignore` (`+52` line diff summary): excludes raw `adjudicated_benchmark_v6.jsonl`, `v4`/`v5`/`smoke`/`LEAKED` `v5` blind files, `private/`, `internal/`, `checkpoints/`, `dora_env/`, `logs/`, `*_validation.*`.
  2. `README.md` (`157` lines +/-): final `v7` results, prerequisites (`checkpoints/` retraining caveat, Linux/CUDA-13 `requirements.txt`, `FileExistsError` guard, `adjudicated_benchmark_v6_public.jsonl`), fixed CPU quickstart (`scripts/test_pipeline_unit.py`).
  3. `results/env.json` (`4` lines +/-): sanitized `<venv>` paths; valid JSON (`12` keys).
  4. `router/semantic_router.py` (`6` lines +/-): fixed final threshold `0.40 -> 0.30` and docstring comment.
  5. `evaluation/router_benchmark/benchmark_manifest.json` (`195` lines +/-): updated to `status="frozen"`, `spec_version="v6-frozen"`, split counts, and SHA-256 hashes. *(Note: `tracked_files` inside still cites local `adjudicated_benchmark_v6.jsonl` hash `7082d3cc...` as the immutable integrity record.)*
  6. `scripts/adjudicate_llm_annotations.py` (`276` lines +/-): updated v4/v5 adjudication logic & provenance checks.
  7. `scripts/run_llm_annotation_passes.py` (`201` lines +/-): updated persistence, prompt/seed provenance, and Mistral-7B/Phi-3.5 batch runner.
- **Repository File Counts Observed:**
  - `148` currently tracked files in `HEAD` (after `.vscode/settings.json` cached removal; `52` of them in `data/BFCL/`).
  - `155` untracked non-ignored files on disk (original `154` + newly created `reports/PHASE3C_PUBLICATION_REVIEW.md`).
  - `194` ignored entries listed by `git ls-files -o -i --exclude-standard` (`180` outside `dora_env/` and `__pycache__/`).

---

## 2. Check Verification Summary (Checks 3–8)

| Check | Status | Verified Findings |
|---|---|---|
| **3. `.vscode/settings.json` removal** | **PASS** | `git diff --cached --name-only` -> `.vscode/settings.json` (`D`); `git ls-files .vscode/settings.json` -> empty; `Path('.vscode/settings.json').is_file()` -> `True`. |
| **4. Sanitized `497`-record public benchmark** | **PASS (with note)** | `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` contains `497` records (`llm_agreed: 301`, `human_verified: 130`, `llm_majority: 66`), `0` `blind_item_id` fields, SHA-256 `a0fe732dc198ce825505217621fd892a32dcb47f69349f7d5c5b9f1e31d8fbf3`. Note: `v6_review_ingestion_log.json` still lists `4` `item_id`<->`example_id` disagreement pairs unless excluded from commit. |
| **5. Exclusion check** | **PARTIAL FAIL** | **Excluded via `.gitignore`:** `private/` (`0o700`/`0o600`), `internal/` (`0o700`/`0o600`), raw `adjudicated_benchmark_v6.jsonl`, `checkpoints/` (`114.25 MB` weights, `epoch_history.json`), `dora_env/`, `logs/`, `data/BFCL/.cache/`, `_smoke_*`/`smoke_*`, `v4`/`v5` & `LEAKED v5` files, `18` `*_validation.*` `DRAFT` figures. **Credentials:** `0` `.env`/key files (`5` benign BFCL mock strings only). **NOT Excluded:** Frozen test results (`results/final_test_evaluation_v7_candidate/`, `results/router/router_eval_test_v6_final*`, and tracked `results/unified_v2/`) remain unignored. |
| **6. Docs & figures vs `v7` results** | **PASS (1 minor stale note)** | `README.md`, `RESULTS.md`, `docs/*`, `defense/*`, `FINAL_TEST_EVALUATION_REPORT.md`, `dora_architecture.mmd`, `fig3`–`fig9` entries in `FIGURE_INDEX.md` match `v7` Candidate (`v2 @ 0.40`: CLINC `90.51%`/`0.5385`, In-Domain `56.67%`/`0.5391`, Base50 `74.00%`, Gen45 `80.00%`), `float16` inference / `4-bit NF4` training, and non-significance caveats. Minor stale text in `outputs/FIGURE_INDEX.md` (`L48`) still mentions `v3_shortcircuit` for `fig8`/`fig9`; `generate_thesis_figures.py` (`L308`) still targets gitignored `adjudicated_benchmark_v6.jsonl`. |
| **7. Unnecessary non-sensitive files** | **IDENTIFIED** | Superseded pre-v7/v3 runs (`pipeline_base50_v{1,2}*`, `generalization_v{1,2}*`, `router_eval_validation_v1_draft.*`), duplicate/draft manifests (`benchmark_manifest_frozen_v6.json` == `benchmark_manifest.json`, `benchmark_manifest_draft_pre_freeze_v1.json`), labelled blind CSVs (`*_v6_labelled.csv`), `v6_review_ingestion_log.json`, `llm_pass*_config_v4.json`, dated logs/status snapshots (`reports/log_2026-12-10.md`, `PROJECT_STATUS_DEC10.md`, `blind_files_audit_2026-12-10.md`), plus legacy tracked `data/BFCL/` (`52` files), `*_bfcl.py`, `base_eval_50.json.bak`, and `results/base_qwen_*`/`lora_qwen_*`. |
| **8. Remote & branch** | **PASS** | `main` tracking `origin/main` (`d636f2b`) at `https://github.com/BraveChampion11/dora-thesis.git`. |

---

## 3. Expected Staged Changes (When Ready to Commit — Never Run `git add .`)

1. **Already staged (retain):** `D  .vscode/settings.json`
2. **Tracked modifications to stage (`7` files):** `.gitignore`, `README.md`, `results/env.json`, `router/semantic_router.py`, `evaluation/router_benchmark/benchmark_manifest.json`, `scripts/adjudicate_llm_annotations.py`, `scripts/run_llm_annotation_passes.py`.
3. **Untracked additions to stage:** Only the exact allow-listed paths in Section 4 below.

---

## 4. Exact Proposed Publication File List

### A. Unconditional Core Release Files (`8` Tracked/Staged Entries + `113` Safe Untracked Files)

**1. Tracked modifications & cached removal (`8` index entries):**
- `.vscode/settings.json` *(staged deletion from index via `git rm --cached`)*
- `.gitignore`
- `README.md`
- `results/env.json`
- `router/semantic_router.py`
- `evaluation/router_benchmark/benchmark_manifest.json`
- `scripts/adjudicate_llm_annotations.py`
- `scripts/run_llm_annotation_passes.py`

**2. New source code, router variants & evaluation scripts (`9` files):**
- `dora/__init__.py`
- `dora/pipeline.py`
- `router/linear_head_router_v1.py`
- `router/linear_head_weights_v1.npz`
- `router/semantic_router_variants_v1.py`
- `evaluation/evaluate_pipeline_baselines.py`
- `evaluation/evaluate_router.py`
- `evaluation/datasets/generalization_eval_45.json`
- `evaluation/datasets/generalization_overlap_report.json`

**3. Sanitized public benchmark, blank v6 templates & v4 prompts (`6` files):**
- `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl`
- `evaluation/router_benchmark/V5_BLIND_FILES_LEAKAGE_NOTE.md`
- `evaluation/router_benchmark/clinc_blind_spotcheck_v6.csv` *(blank opaque template)*
- `evaluation/router_benchmark/in_domain_90_blind_v6.csv` *(blank opaque template)*
- `evaluation/router_benchmark/prompts/pass1_phi35_v4.txt`
- `evaluation/router_benchmark/prompts/pass2_mistral7b_v4.txt`

**4. Experiment, annotation, curation & figure scripts (`14` files):**
- `scripts/analyze_human_review_v6.py`
- `scripts/audit_clinc_test_tiers.py`
- `scripts/build_generalization_eval.py`
- `scripts/freeze_benchmark_v6.py`
- `scripts/generate_thesis_figures.py`
- `scripts/ingest_blind_reviews_v6.py`
- `scripts/label_cli.py`
- `scripts/normalize_and_adjudicate_v5.py`
- `scripts/repair_blind_files_v6.py`
- `scripts/run_final_test_evaluation_v7.py`
- `scripts/run_router_architecture_experiment.py`
- `scripts/step2_threshold_decision.py`
- `scripts/step4_linear_head_experiment.py`
- `scripts/test_pipeline_unit.py`

**5. Public thesis documentation & defense materials (`13` files):**
- `RESULTS.md`
- `docs/BENCHMARK_METHODOLOGY.md`
- `docs/EXPERIMENT_HISTORY.md`
- `docs/LIMITATIONS.md`
- `docs/METHODOLOGY.md`
- `docs/REPRODUCIBILITY.md`
- `docs/RESEARCH_OVERVIEW.md`
- `docs/SYSTEM_ARCHITECTURE.md`
- `defense/CONTRIBUTIONS.md`
- `defense/DEFENSE_CHEAT_SHEET.md`
- `defense/EXAMINER_QUESTIONS.md`
- `defense/KEY_RESULTS.md`
- `defense/PROJECT_SUMMARY.md`

**6. Final diagrams & figures (`43` files — zero `DRAFT` validation figures):**
- `outputs/FIGURE_INDEX.md`
- `outputs/diagrams/dora_annotation_workflow.{mmd,png,svg}` (`3`)
- `outputs/diagrams/dora_architecture.{mmd,png,svg}` (`3`)
- `outputs/figures/fig1_training_val_loss.{pdf,png,svg}` (`3`)
- `outputs/figures/fig2_base_vs_lora_executor.{pdf,png,svg}` (`3`)
- `outputs/figures/fig3_router_threshold_sweep.{pdf,png,svg}` (`3`)
- `outputs/figures/fig4_confusion_clinc150_test.{pdf,png,svg}` (`3`)
- `outputs/figures/fig4_confusion_constructed_in_domain_test.{pdf,png,svg}` (`3`)
- `outputs/figures/fig5_per_class_f1_clinc150_test.{pdf,png,svg}` (`3`)
- `outputs/figures/fig5_per_class_f1_constructed_in_domain_test.{pdf,png,svg}` (`3`)
- `outputs/figures/fig6_router_latency_clinc150_test.{pdf,png,svg}` (`3`)
- `outputs/figures/fig6_router_latency_constructed_in_domain_test.{pdf,png,svg}` (`3`)
- `outputs/figures/fig7_benchmark_class_distribution.{pdf,png,svg}` (`3`)
- `outputs/figures/fig8_pipeline_base50_comparison.{pdf,png,svg}` (`3`)
- `outputs/figures/fig9_generalization_45.{pdf,png,svg}` (`3`)

**7. Validation-only results & public verification reports (`28` files):**
- Validation / human-review / CV results (`11` files):
  - `results/router/human_authored_disagreements_v6.csv`
  - `results/router/human_review_analysis_v6.json`
  - `results/router/linear_head_experiment_v1/linear_head_cv_results_v1.json`
  - `results/router/router_architecture_experiment_v1/experiment_results.json`
  - `results/router/router_architecture_experiment_v1/predictions_validation.csv`
  - `results/router/router_architecture_experiment_v1/run_metadata.json`
  - `results/router/router_architecture_experiment_v1/threshold_sweep_validation.csv`
  - `results/router/router_architecture_experiment_v1/variant_comparison_th030.csv`
  - `results/router/router_threshold_sweep_v6_validation.json`
  - `results/router/threshold_decision_step2_v6.json`
  - `results/router/threshold_sensitivity_v6_validation.csv`
- Verification & thesis audit reports (`17` files — excludes internal dated working log/triage snapshots):
  - `reports/FALSE_ABSTENTION_ANALYSIS.md`
  - `reports/FINAL_TEST_EVALUATION_REPORT.md`
  - `reports/FINAL_VERIFICATION_DEC10.md`
  - `reports/PHASE2_CLAIMS_VERIFICATION.md`
  - `reports/PHASE2_COMPLETION_STATUS.md`
  - `reports/PHASE2_CRITICAL_FIXES_REPORT.md`
  - `reports/PHASE2_THESIS_AUDIT.md`
  - `reports/PHASE3A_REPOSITORY_AUDIT.md`
  - `reports/PHASE3B_CLEANUP_REPORT.md`
  - `reports/PHASE3C_PUBLICATION_REVIEW.md`
  - `reports/REPOSITORY_AUDIT.md`
  - `reports/ROUTER_ARCHITECTURE_EXPERIMENT.md`
  - `reports/clinc_test_tier_audit_v6.md`
  - `reports/human_review_report_v6.md`
  - `reports/limitations.md`
  - `reports/step4_linear_head_experiment_v1.md`
  - `reports/threshold_decision_step2_v6.md`

### B. Conditional Frozen-Test Result Files (`20` files — Require Explicit User Choice per Check 5)

Include **only if** you intend to publish frozen test metrics & comparison outputs as in `PHASE3A_REPOSITORY_AUDIT.md` §9 (required for `RESULTS.md` verification and `generate_thesis_figures.py`); **exclude via `.gitignore`** if Check 5 literally requires withholding frozen test results:
- `results/final_test_evaluation_v7_candidate/generalization_45_comparison.json`
- `results/final_test_evaluation_v7_candidate/generalization_45_predictions.csv` *(optional to omit if keeping aggregate JSONs only)*
- `results/final_test_evaluation_v7_candidate/pipeline_base50_comparison.json`
- `results/final_test_evaluation_v7_candidate/pipeline_base50_predictions.csv` *(optional to omit)*
- `results/final_test_evaluation_v7_candidate/reproducibility_metadata.json`
- `results/final_test_evaluation_v7_candidate/router_test_comparison.json`
- `results/final_test_evaluation_v7_candidate/router_test_differences.csv` *(optional to omit)*
- `results/final_test_evaluation_v7_candidate/router_test_misrouted.csv` *(optional to omit)*
- `results/final_test_evaluation_v7_candidate/router_test_predictions.csv` *(optional to omit)*
- `results/router/clinc_test_tier_audit_v6.json`
- `results/router/router_eval_test_v6_final.json`
- `results/router/router_eval_test_v6_final_misrouted.csv` *(optional to omit)*
- `results/router/router_eval_test_v6_final_misrouted.json` *(optional to omit)*
- `results/router/router_eval_test_v6_final_predictions.csv` *(optional to omit)*
- `results/generalization_v3_shortcircuit/generalization_45_metrics.json`
- `results/generalization_v3_shortcircuit/generalization_45_predictions.csv` *(optional to omit)*
- `results/generalization_v3_shortcircuit/run_metadata.json`
- `results/pipeline_base50_v3_shortcircuit/pipeline_base50_metrics.json`
- `results/pipeline_base50_v3_shortcircuit/pipeline_base50_predictions.csv` *(optional to omit)*
- `results/pipeline_base50_v3_shortcircuit/run_metadata.json`

*(Note: `results/unified_v2/` is already tracked in `HEAD` across `10` files.)*

---

## 5. Files to Exclude, With Reasons

### A. Untracked Unignored Files That MUST Be Excluded From Commit (`22` files)
1. **Review-Linkage / Raw Labelled Files (`3` files):**
   - `evaluation/router_benchmark/v6_review_ingestion_log.json` — leaks `4` `item_id` (`IND-xxx`) <-> `example_id` (`dora_rt_*`) mappings stripped from `adjudicated_benchmark_v6_public.jsonl`.
   - `evaluation/router_benchmark/in_domain_90_blind_v6_labelled.csv` & `evaluation/router_benchmark/clinc_blind_spotcheck_v6_labelled.csv` — personal annotation sheets linking opaque `IND-`/`CLN-` IDs directly to raw query strings (redundant given `adjudicated_benchmark_v6_public.jsonl`).
2. **Redundant / Duplicate / Pre-Freeze Manifests & Pass Configs (`4` files):**
   - `evaluation/router_benchmark/benchmark_manifest_frozen_v6.json` — byte-identical duplicate of `benchmark_manifest.json`.
   - `evaluation/router_benchmark/benchmark_manifest_draft_pre_freeze_v1.json` — superseded pre-freeze draft.
   - `evaluation/router_benchmark/llm_pass1_config_v4.json`, `llm_pass2_config_v4.json` — verbose `13 KB` per-item shuffle/config dumps (`pass1_phi35_v4.txt` and `pass2_mistral7b_v4.txt` already capture prompts cleanly).
3. **Superseded Historical Experimental Runs (`12` files):**
   - `results/router/router_eval_validation_v1_draft.{json,csv}` — pre-freeze validation draft, superseded by `step2` and `router_architecture_experiment_v1`.
   - `results/pipeline_base50_v1/{pipeline_base50_metrics.json,pipeline_base50_predictions.csv}` — superseded `v1 @ 0.40` pre-shortcircuit run.
   - `results/pipeline_base50_v2_th030/{pipeline_base50_metrics.json,pipeline_base50_predictions.csv,run_metadata.json}` — superseded pre-shortcircuit `v1 @ 0.30` run.
   - `results/generalization_v1/{generalization_45_metrics.json,generalization_45_predictions.csv}` — superseded `v1 @ 0.40` pre-shortcircuit run.
   - `results/generalization_v2_th030/{generalization_45_metrics.json,generalization_45_predictions.csv,run_metadata.json}` — superseded pre-shortcircuit `v1 @ 0.30` run.
4. **Internal Dated Working Logs & Triage Snapshots (`3` files):**
   - `reports/log_2026-12-10.md`, `reports/PROJECT_STATUS_DEC10.md`, `reports/blind_files_audit_2026-12-10.md` — ephemeral engineering/status snapshots superseded by `REPOSITORY_AUDIT.md`, `BENCHMARK_METHODOLOGY.md`, and `PHASE2_*`/`PHASE3*` reports.

### B. Files Already Excluded via `.gitignore` (`180` non-`dora_env`/non-`__pycache__` files)
- **IDE Local Config:** `.vscode/settings.json` (`1`, preserved locally).
- **Model Checkpoints & Weights:** `checkpoints/dora_lora/**` (`8` files, incl. `114.25 MB` `adapter_model.safetensors`, `10.89 MB` `tokenizer.json`, `epoch_history.json`).
- **Private & Internal Benchmark Mappings:** `evaluation/router_benchmark/private/` (`3` files, `0o700`/`0o600`) and `evaluation/router_benchmark/internal/` (`1` file, `0o700`/`0o600`).
- **Raw Benchmark With `blind_item_id`:** `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl` (`1`).
- **Deprecated `LEAKED` `v5` Blind Exports, `v4`/`v5` Intermediates, `v3` Prompts & Smoke Files:** `36` files under `evaluation/router_benchmark/`.
- **DRAFT Pre-Freeze Validation Figures:** `18` files (`outputs/figures/*_validation.{png,pdf,svg}`).
- **Execution Logs & HF Download Caches:** `logs/*.log` (`10`) and `data/BFCL/.cache/**` (`107`).
- **Environments & Bytecode:** `dora_env/`, `__pycache__/`.

### C. Legacy Already-Tracked Files in `HEAD` (Not Expanded; Optional Future Archival Cleanup)
- `data/BFCL/` (`52` JSONs), `download_bfcl.py`, `inspect_bfcl.py`, `load_bfcl.py` (unused early BFCL scope-cut files).
- `evaluation/datasets/base_eval_50.json.bak` (byte-identical backup of `base_eval_50.json`).
- `results/base_qwen_50/`, `results/base_qwen_audit/`, `results/lora_qwen_50/`, `results/lora_qwen_heldout/`, `results/base_qwen_evaluation.csv`, `training/{evaluate_base_qwen,test_tool_calling,train_dora_lora}.py` (superseded pre-`unified_v2` legacy runs/scripts).

---

## 6. Security, Privacy, Documentation & Reproducibility Findings

1. **Security & Privacy:** `0` `.env`/key files, `0` real API secrets (`5` benign BFCL mock strings documented in `PHASE3A`), `0` local `/home/...` username paths remaining across `301` non-ignored files, `0` `blind_item_id` fields in `adjudicated_benchmark_v6_public.jsonl` (`497` records), and restricted `private/` & `internal/` directories hardened to `0o700`/`0o600`. Only `evaluation/router_benchmark/v6_review_ingestion_log.json` and `*_v6_labelled.csv` still associate `IND-`/`CLN-` IDs with `example_id`/`query`; both are listed for exclusion in Section 5A.
2. **Documentation & Consistency:** `README.md`, `RESULTS.md`, `docs/*`, `defense/*`, `FINAL_TEST_EVALUATION_REPORT.md`, and `dora_architecture.mmd` accurately reflect final `v7` results (`v2_domain_subcentroids @ 0.40` vs `v1_baseline @ 0.30`), non-significant bootstrap intervals on frozen router tests, and `float16` inference vs `4-bit NF4` training, with `0` broken relative Markdown links.
3. **Reproducibility Blockers in Clean Clones:**
   - Because `checkpoints/` is excluded, running LoRA evaluations or regenerating `fig1_training_val_loss` requires retraining via `training/train_dora_lora_fixed.py` (already documented in `README.md` & `docs/REPRODUCIBILITY.md`).
   - **Actionable Script/Doc Gap:** `scripts/generate_thesis_figures.py` (`L308`), `evaluation/evaluate_router.py`, and `scripts/run_final_test_evaluation_v7.py` read `adjudicated_benchmark_v6.jsonl` (now gitignored) without falling back to `adjudicated_benchmark_v6_public.jsonl`, and `outputs/FIGURE_INDEX.md` (`L48`) still mentions `v3_shortcircuit` instead of `v7_candidate`.

---

## 7. Unresolved Blockers Before Commit

1. **[Check 5 Clarification] Frozen Test Results Inclusion vs. Exclusion:** Confirm whether `results/final_test_evaluation_v7_candidate/`, `results/router/router_eval_test_v6_final*`, and `results/{pipeline_base50,generalization}_v3_shortcircuit/` should be **committed as public research evidence** (recommended, optionally omitting raw `*_predictions.csv` / `*_misrouted.*`) or **excluded** per the literal wording of Check 5.
2. **[Clean-Clone Breakage] `adjudicated_benchmark_v6.jsonl` Path Reference:** Decide whether to add an `adjudicated_benchmark_v6_public.jsonl` fallback in `scripts/generate_thesis_figures.py` (`L308`) and `evaluation/evaluate_router.py` (or document creating a local copy/symlink before running `fig7`) prior to final push.
3. **[Editorial Hygiene] Minor Cleanup Items Before Final Commit:** Optionally update `outputs/FIGURE_INDEX.md` (`L48`) from `v3_shortcircuit` to `v7_candidate` and add the `22` unneeded unignored files (Section 5A) to `.gitignore` so future `git add` operations cannot accidentally include `v6_review_ingestion_log.json`, `*_v6_labelled.csv`, `benchmark_manifest_frozen_v6.json`, or `pipeline_base50_v1/v2`.
4. **Commit Discipline Reminder:** Stage files strictly using the explicit allow-list from Section 4 — **never run `git add .`**.
