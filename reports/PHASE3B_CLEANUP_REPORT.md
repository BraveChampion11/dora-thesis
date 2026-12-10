# Phase 3B: Controlled Pre-Publication Cleanup Report

**Date:** 2026-12-10  
**Repository:** `<repo_root>` (`branch: main`, `HEAD: d636f2b`)  
**Target Remote:** `https://github.com/BraveChampion11/dora-thesis.git`  
**Audit Checklist Source:** [`reports/PHASE3A_REPOSITORY_AUDIT.md`](PHASE3A_REPOSITORY_AUDIT.md)  

---

## Verdict: **READY FOR PUBLICATION REVIEW**

All seven permitted cleanup items from `reports/PHASE3A_REPOSITORY_AUDIT.md` were applied cleanly without modifying any source code (`dora/`, `router/`, `evaluation/`), frozen benchmark labels, manifest checksums, LoRA checkpoints, or saved final test results. Zero experiments, training runs, or evaluations were executed, and no commits or pushes were performed.

---

## 1. Summary of Changes & Modified / Created Files

| Cleanup Item | Action Taken | File(s) Modified / Created |
|---|---|---|
| **1. `.gitignore` Hardening** | Added rules ignoring raw `adjudicated_benchmark_v6.jsonl`, deprecated `LEAKED` `v5` blind CSV/JSONLs (`in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.*`, `blind_spotcheck_10pct_seed42_v{4,5}.*`), intermediate `v4`/`v5` annotation/review files, `_smoke_*`/`smoke_*`, `prompts/*_v3.txt`, and the `18` `DRAFT` validation figures (`outputs/figures/*_validation.*`). Preserved `private/`, `internal/`, `checkpoints/`, `dora_env/`, `logs/`. | [`.gitignore`](../.gitignore) |
| **2. Untrack `.vscode/settings.json`** | Executed `git rm --cached .vscode/settings.json`; verified the file remains intact on disk while no longer tracked in `git ls-files`. | Git index (`D  .vscode/settings.json`; `.vscode/settings.json` preserved locally) |
| **3. Entrypoint Fix (`dora/pipeline.py`)** | Removed non-executable `python dora/pipeline.py` quickstart command from README and REPRODUCIBILITY, leaving the verified `python scripts/test_pipeline_unit.py` command plus `router/semantic_router.py` and `evaluation/evaluate_router.py --mode unit`. | [`README.md`](../README.md), [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) |
| **4. LoRA Retraining & Caveats Documentation** | Documented that `checkpoints/` (`adapter_model.safetensors`, `epoch_history.json`) is excluded via `.gitignore`, requiring local retraining via `training/train_dora_lora_fixed.py` (`seed=42`) to reproduce LoRA evaluations or `fig1_training_val_loss`, without claiming bit-exact weight reproduction; also documented Linux/CUDA-13 `requirements.txt` scope and `FileExistsError` overwrite guard. | [`README.md`](../README.md), [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) |
| **5. `internal/` Permission Hardening** | Hardened `evaluation/router_benchmark/internal/` to owner-only permissions (`chmod 700` directory, `chmod 600` file). | `evaluation/router_benchmark/internal/` & `in_domain_90_authored_intended_v5.jsonl` |
| **6. Public Benchmark Sanitization (`blind_item_id`)** | Preserved frozen `adjudicated_benchmark_v6.jsonl` untouched locally (now gitignored) and generated sanitized public copy `adjudicated_benchmark_v6_public.jsonl` with `blind_item_id` stripped across all `497` records; documented sanitization in methodology & reproducibility guides. | [`evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl`](../evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl) *(new)*, [`docs/BENCHMARK_METHODOLOGY.md`](../docs/BENCHMARK_METHODOLOGY.md), [`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md), [`README.md`](../README.md) |
| **7. Local Path Sanitization** | Replaced machine-specific home/venv paths (`<repo_root>`, `<venv>`, `<user_home>`) across environment metadata and dated internal reports; verified `results/env.json` parses cleanly. | [`results/env.json`](../results/env.json), [`reports/REPOSITORY_AUDIT.md`](REPOSITORY_AUDIT.md), [`reports/PROJECT_STATUS_DEC10.md`](PROJECT_STATUS_DEC10.md), [`reports/blind_files_audit_2026-12-10.md`](blind_files_audit_2026-12-10.md), [`reports/PHASE2_THESIS_AUDIT.md`](PHASE2_THESIS_AUDIT.md), [`reports/PHASE2_COMPLETION_STATUS.md`](PHASE2_COMPLETION_STATUS.md), [`reports/PHASE3A_REPOSITORY_AUDIT.md`](PHASE3A_REPOSITORY_AUDIT.md) |
| **Phase 3B Report** | Created this cleanup verification report. | [`reports/PHASE3B_CLEANUP_REPORT.md`](PHASE3B_CLEANUP_REPORT.md) *(new)* |

---

## 2. Detailed Verification Evidence

All checks below were executed after all cleanup edits:

1. **`.vscode/settings.json` Untracked & Preserved:**
   - `git ls-files .vscode/settings.json` returned empty (`''`), while local existence check (`Path(".vscode/settings.json").is_file()`) returned `True`.
   - Note: `git rm --cached` inherently records `D  .vscode/settings.json` in the staging index (`git diff --cached --name-only` -> `.vscode/settings.json`). No other files were staged.

2. **`.gitignore` Coverage Verified (`git check-ignore`):**
   - `14 / 14` representative sensitive/draft targets returned `exit 0`: `checkpoints/`, `dora_env/`, `logs/`, `evaluation/router_benchmark/private/`, `evaluation/router_benchmark/internal/`, `adjudicated_benchmark_v6.jsonl`, `in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.csv`, `adjudicated_benchmark_v4.jsonl`, `adjudicated_benchmark_v5.jsonl`, `_smoke_llm_pass1_config_v3.json`, `smoke_pass1_phi35_v4.jsonl`, `outputs/figures/fig4_confusion_clinc150_validation.png`, `.vscode/settings.json`.
   - `18 / 18` draft validation figures (`outputs/figures/*_validation.*`) confirmed gitignored.
   - Inside `evaluation/router_benchmark/`: `36` restricted/intermediate/raw files confirmed gitignored; `36` clean public/spec/prompt/v6 files remain eligible.

3. **Permissions on Restricted Benchmark Directories:**
   - `evaluation/router_benchmark/internal`: `0o700`, containing `in_domain_90_authored_intended_v5.jsonl` at `0o600`.
   - `evaluation/router_benchmark/private`: `0o700`, containing `in_domain_90_authored_intended_v6.jsonl`, `v6_adjudicated_and_pass_labels_restricted.jsonl`, and `v6_item_id_mapping.jsonl` all at `0o600`.

4. **Frozen Benchmark & Final Result Hash Integrity (`0` Mismatches):**
   - Verified all `11 / 11` SHA-256 entries in [`results/final_test_evaluation_v7_candidate/reproducibility_metadata.json`](../results/final_test_evaluation_v7_candidate/reproducibility_metadata.json):
     - `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl`: `7082d3ccc11e7b777c27d6485aa1ba8a323e2f91cf31a063f20a699dcc855a08` (`MATCH`)
     - `evaluation/router_benchmark/benchmark_manifest.json`: `b1785ed889a569d5da00a368a7ca0eb316be01d8ded1f069a0f6b59eeafd786a` (`MATCH`)
     - Plus exact matches on `router/semantic_router.py`, `dora_config.py`, `evaluation/schemas/tool_schemas.py`, `router/semantic_router_variants_v1.py`, `dora/pipeline.py`, `evaluation/evaluate_router.py`, `evaluation/evaluate_pipeline_baselines.py`, `evaluation/datasets/base_eval_50.json`, and `evaluation/datasets/generalization_eval_45.json`.
   - Verified `27 / 27` tracked & restricted file hashes in [`evaluation/router_benchmark/benchmark_manifest.json`](../evaluation/router_benchmark/benchmark_manifest.json) (`0` mismatches; the remaining `4` SHA-256 entries are in-memory anchor lists inside `router/semantic_router.py`, whose file hash also matches).

5. **Sanitized Public Benchmark Verification (`adjudicated_benchmark_v6_public.jsonl`):**
   - Record count: `497` (`raw=497`).
   - Tier counts preserved identically (`llm_agreed: 301`, `human_verified: 130`, `llm_majority: 66`), and `blind_item_id` count: `0` (verified across all unignored files: zero data/result JSON/CSV/JSONL files contain `blind_item_id`).
   - SHA-256 of `adjudicated_benchmark_v6_public.jsonl`: `a0fe732dc198ce825505217621fd892a32dcb47f69349f7d5c5b9f1e31d8fbf3` (while frozen raw source `adjudicated_benchmark_v6.jsonl` remains untouched at `7082d3cc...`).

6. **Secrets, Private Paths, JSON Validity & Markdown Links:**
   - Valid JSON confirmed for `results/env.json` (`12` top-level keys).
   - Scan over all `301` non-ignored tracked/untracked files found `0` `.env`/`.pem`/`.key` files and `0` remaining occurrences of local `/home/...` user home paths.
   - Relative Markdown link check across `README.md`, `RESULTS.md`, `docs/*.md`, and `defense/*.md` found `0` broken links.

7. **Git Working Tree State:**
   - `git diff --cached --name-only`: only `.vscode/settings.json` (from `git rm --cached`).
   - `git diff --stat`: shows pre-existing uncommitted tracked changes (`benchmark_manifest.json`, `semantic_router.py`, `adjudicate_llm_annotations.py`, `run_llm_annotation_passes.py`) alongside our Phase 3B edits (`.gitignore`, `README.md`, `results/env.json`). Zero commits or pushes were run.

---

## 3. Unresolved Issues & Documented Limitations (Intentional / Out-of-Scope to Alter)

1. **LoRA Checkpoints Excluded (`checkpoints/`):** Weights (`114.25 MB`) and `checkpoints/dora_lora/epoch_history.json` stay local/gitignored. Public users cloning the repo must retrain locally (`python training/train_dora_lora_fixed.py`) to run LoRA evaluations or regenerate `fig1_training_val_loss`; bit-exact reproduction of weights is explicitly not claimed unless verified.
2. **OS/CUDA-Specific `requirements.txt`:** `requirements.txt` remains a Linux/CUDA-13 freeze (`torch==2.15.0` with CUDA 13.2 wheels), documented explicitly in `README.md` and `docs/REPRODUCIBILITY.md` rather than creating unverified dependency sets.
3. **`v6_review_ingestion_log.json` vs. `adjudicated_benchmark_v6_public.jsonl`:** `adjudicated_benchmark_v6_public.jsonl` strips `blind_item_id` so raw benchmark items do not directly carry `IND-`/`CLN-` review IDs; note that `in_domain_all_v2.jsonl` / `evaluation/router_benchmark/in_domain_90_blind_v6_labelled.csv` remain separate public benchmark/audit artifacts as listed in Phase 3A.
4. **Git Index State for `.vscode/settings.json`:** `D  .vscode/settings.json` sits in the Git index solely due to `git rm --cached`; no other changes have been staged or committed, awaiting user commit review.
5. **Legacy Historical Files Preserved:** `data/BFCL/`, `results/base_qwen_*`, `results/lora_qwen_*`, and early `v1` drafts are preserved untouched and clearly marked historical/superseded in documentation.
