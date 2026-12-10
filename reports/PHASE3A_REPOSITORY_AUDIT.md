# Phase 3A: Pre-Publication Repository, Security & Reproducibility Audit

**Audit Date:** 2026-12-10  
**Repository:** `<repo_root>`  
**Target Remote:** `https://github.com/BraveChampion11/dora-thesis.git` (`branch: main`, `HEAD: d636f2b`)  
**Mode:** Inspection-only (`0` files modified/deleted/staged/pushed)

---

## Verdict: **READY AFTER CORRECTIONS**

Existing Git history (`149` tracked files, max blob `4.48 MB`) contains **zero API keys, zero `.env` files, zero model weights, and zero `private/` or `internal/` mappings**. However, pushing untracked working-tree files unselectively (`git add .`) would publish deprecated `LEAKED` `v5` blind files, `18` `DRAFT` validation figures, and temporary smoke/v4 artifacts, while tracked `.vscode/settings.json` contains malformed JSON, `dora/pipeline.py` lacks a `__main__` entrypoint cited in `README.md`, and `requirements.txt` pins Linux/CUDA-13 driver wheels. Apply the targeted pre-commit corrections below before staging and pushing.

---

## 1. Repository Structure Assessment

- **Current Git Layout:** `7` commits on `main` (`HEAD d636f2b` synced with `origin/main`), `149` tracked files, and **`201` untracked non-ignored files** across newly added architecture/evaluation modules (`dora/`, `router/`, `evaluation/`, `scripts/`, `results/`, `docs/`, `defense/`, `reports/`, `outputs/`). Working-tree status shows `85` top-level `git status --short` entries (`M` + `??` dirs/files).
- **Clean Modular Codebase:** Production/experimental source code (`dora/pipeline.py`, `dora_config.py`, `router/semantic_router.py`, `router/semantic_router_variants_v1.py`, `router/linear_head_router_v1.py`, `evaluation/evaluate_{lora_qwen,router,pipeline_baselines}.py`, `evaluation/schemas/tool_schemas.py`, `training/train_dora_lora_fixed.py`) is cleanly organized with no large binaries tracked.
- **Clutter / Legacy Accumulation:**
  - Root contains early utility scripts unused in the final pipeline (`download_bfcl.py`, `inspect_bfcl.py`, `load_bfcl.py`) plus `52` tracked `data/BFCL/` JSONs (scope-cut early in thesis).
  - `training/` retains legacy `train_dora_lora.py`, `evaluate_base_qwen.py`, and `test_tool_calling.py` alongside canonical `train_dora_lora_fixed.py`.
  - `results/` retains legacy pre-audit outputs (`base_qwen_50/`, `base_qwen_audit/`, `lora_qwen_50/`, `lora_qwen_heldout/`, `base_qwen_evaluation.csv` — clearly labeled superseded in `docs/EXPERIMENT_HISTORY.md` & `RESULTS.md`).
  - `evaluation/router_benchmark/` retains numerous intermediate artifacts (`_smoke_llm_*`, `smoke_pass*`, `*_v4.*`, `*_v5.*`, `needs_review_v5.*`, plus deprecated **`in_domain_90_blind_v5.csv`** and **`clinc_blind_spotcheck_10pct_seed42_v5.*`** marked `LEAKED`).
  - `outputs/figures/` retains `18` pre-freeze `*_validation.{png,pdf,svg}` files carrying `DRAFT` watermarks alongside the `36` final figures (`fig1`–`fig9`).

---

## 2. Security & Sensitive-Data Audit

*(No actual secret values exist or are printed below.)*

- **Credentials / Tokens / `.env` Files:**
  - `.env*` file search across working tree: **`0` files (`ENV_FILES_FOUND: []`)**.
  - Secret/token regex scan across all non-ignored tracked and untracked files: **zero real credentials**. Five pattern matches (`BEARER_OR_PASS`) occurred inside public `data/BFCL/possible_answer/BFCL_v3_multi_turn_*.json` synthetic fixture strings (e.g., `"password='securePass123'"`) and synthetic placeholder emails (`johndoe@email.com`, `andy@gorilla.ai` in `data/BFCL/`) — verified **benign public benchmark fixtures**.
- **Model Weights & Caches (`>= 1 MB`):**
  - `checkpoints/dora_lora/best_adapter/adapter_model.safetensors` (`114.25 MB`, >100 MB GitHub hard limit) and `tokenizer.json` (`10.89 MB`) are **untracked** and **ignored** (`checkpoints/`).
  - Local virtualenv `dora_env/` and execution `logs/` are **untracked** and **ignored**.
- **Private & Restricted Research Data:**
  - `evaluation/router_benchmark/private/` (`0o700`, files `0o600`: `v6_item_id_mapping.jsonl`, `in_domain_90_authored_intended_v6.jsonl`, `v6_adjudicated_and_pass_labels_restricted.jsonl`) is **untracked** and **ignored**.
  - `evaluation/router_benchmark/internal/` (`in_domain_90_authored_intended_v5.jsonl`) is **untracked** and **ignored**, though directory/file permissions remain default `0o775`/`0o664` rather than hardened `0o700`/`0o600`.
  - **Sensitive Benchmark Hygiene Concern (`blind_item_id` & `LEAKED v5`):**
    1. `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl` (untracked, **not** ignored) embeds `"blind_item_id"` (`IND-xxx`/`CLN-xxx`) on the `130` human-reviewed rows. Publishing it alongside `*_blind_v6_labelled.csv` links opaque review IDs back to `example_id` (`dora_rt_*_dir/con/dec` already encodes authored class).
    2. Deprecated **`LEAKED` `v5` blind CSV/JSONLs** (`in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.*`) are currently untracked and **not gitignored**.
- **Machine-Specific Local Paths / Personal Information:**
  - Local Linux username path `<user_home>/...` appears in **`6`** non-ignored files: `results/env.json`, `reports/REPOSITORY_AUDIT.md`, `reports/PROJECT_STATUS_DEC10.md`, `reports/blind_files_audit_2026-12-10.md`, `reports/PHASE2_THESIS_AUDIT.md`, `reports/PHASE2_COMPLETION_STATUS.md`.
  - Author academic identity (`Tehami Azmat`, `24i-7616`, supervisor `Dr. Mehreen Alam`, FAST-NUCES Islamabad) appears intentionally in `README.md` / `defense/PROJECT_SUMMARY.md` for thesis attribution.

---

## 3. Git Tracking, `.gitignore` & GitHub Publication Risks

- **`.gitignore` Rule Coverage:**
  - Properly ignores `dora_env/`, `checkpoints/`, `*.safetensors`, `.env`, `__pycache__/`, `logs/`, `evaluation/router_benchmark/private/`, `evaluation/router_benchmark/internal/` (`git check-ignore -v` confirmed `rc=0` for each).
- **`.vscode/settings.json` Anomaly (Ignored Yet Tracked):**
  - `.vscode/` is listed in `.gitignore` (line 14), **but `.vscode/settings.json` is ALREADY tracked in Git (`HEAD`)** (`git ls-files .vscode -> ['.vscode/settings.json']`), AND contains **invalid concatenated JSON** (`{...}{...}`).
- **Git History Blob Sizes (`git rev-list --objects --all`):**
  - Largest blobs in Git history are `4.69 MB` (`training/datasets/raw/clinc150_plus_train.jsonl`), `3.89 MB` (`data/BFCL/BFCL_v3_live_multiple.json`), and `2.20 MB` (`BFCL_v3_live_irrelevance.json`) — well below GitHub's `50 MB` warning and `100 MB` rejection thresholds. No credentials or weights exist in any past commit (`IGNORED_BUT_TRACKED: []`).
- **Documentation Links:** `0` broken relative Markdown links across `README.md`, `RESULTS.md`, `docs/*.md`, `defense/*.md`, and `outputs/FIGURE_INDEX.md` (`BROKEN_MD_LINKS: []`).

---

## 4. `.gitignore` Verification Summary

| Path / Pattern | `.gitignore` Line | Status on Disk (`git check-ignore`) | Risk if `git add .` Run Now |
|---|---|---|---|
| `dora_env/` | L4 (`dora_env/`) | Ignored (`rc=0`), untracked | Safe |
| `checkpoints/` + `*.safetensors` | L20–21 | Ignored (`rc=0`), untracked (`125+ MB`) | Safe |
| `evaluation/router_benchmark/private/` | L28 | Ignored (`rc=0`), `0o700`/`0o600` | Safe |
| `evaluation/router_benchmark/internal/` | L29 | Ignored (`rc=0`), `0o775`/`0o664` | Safe (`chmod` minor) |
| `logs/` | L30 | Ignored (`rc=0`), untracked | Safe |
| `.vscode/` | L14 | **Tracked anyway** (`rc=1` — already in `HEAD`) | Malformed JSON remains tracked unless untracked |
| `*_blind_*v5.*`, `*_v4.*`, `_smoke_*`, `*_validation.*` | *(None)* | Untracked, **NOT ignored** | **HIGH hygiene clutter / leaked `v5` CSVs would stage** |

---

## 5. Reproducibility Assessment

**Rating: Partially Reproducible Out-of-the-Box; Full End-to-End GPU Reproducibility Requires Re-Training LoRA (or Separate Adapter Hosting)**

1. **Architecture, Methodology & Results Distinction (Full Marks):** A new researcher can read `README.md`, `RESULTS.md`, `docs/`, `reports/FINAL_TEST_EVALUATION_REPORT.md`, and `outputs/FIGURE_INDEX.md` to understand the architecture, validation-vs-test split separation, why `v2_domain_subcentroids @ 0.40` was chosen over `v1_baseline @ 0.30`, and which metrics are final vs. historical.
2. **Blocker 1 — Excluded LoRA Weights & Metrics (`checkpoints/`):** Because `checkpoints/` is completely gitignored, a fresh clone lacks `checkpoints/dora_lora/best_adapter/` (`114 MB` safetensors) and `checkpoints/dora_lora/epoch_history.json`. Running `evaluate_lora_qwen.py`, `evaluate_pipeline_baselines.py`, or `run_final_test_evaluation_v7.py` will fail unless the user first downloads HuggingFace base models (`Qwen/Qwen2.5-3B-Instruct`, `all-MiniLM-L6-v2`) AND runs `training/train_dora_lora_fixed.py` (`~15–20 min` on 20 GB GPU); `scripts/generate_thesis_figures.py` will also skip `fig1_training_val_loss` without `epoch_history.json`.
3. **Blocker 2 — Non-Portable `requirements.txt`:** `requirements.txt` (`118` packages) is a raw `pip freeze` pinning Linux CUDA-12/CUDA-13 binary wheels (`nvidia-*-cu12`, `nvidia-*-cu13`, `cuda-toolkit==13.2.2`) plus unused `fastapi==0.165.0` / `starlette==1.10.0`. `pip install -r requirements.txt` will fail on macOS, Windows, CPU-only hosts, or non-CUDA-13 Linux environments.
4. **Blocker 3 — Broken Reproduction Command in `README.md` & `docs/REPRODUCIBILITY.md`:** Both files instruct `python dora/pipeline.py` as a CPU sanity check, **but `dora/pipeline.py` has no `if __name__ == "__main__":` block** (`0` output, silent no-op), whereas `python scripts/test_pipeline_unit.py` is the actual 5-test CPU suite. Also, re-running `evaluate_router.py --out-tag v6_final` or `run_final_test_evaluation_v7.py` without changing `--out-tag` raises `FileExistsError` when prior result directories are already committed.

---

## 6. Missing or Unnecessary Files

- **Missing / Unavailable:**
  - Core Python/reproducibility pieces absent from public Git if `checkpoints/` is excluded: a standalone `requirements-core.txt` (portable unpinned CUDA wheels) and a copy/mirror of `epoch_history.json` / `training_metrics.json` outside `checkpoints/` (plus a GitHub Release / HF link for LoRA adapter weights if public execution without retraining is desired).
  - Written thesis manuscript (`.tex`/`.docx`/`.pdf` — confirmed absent by user design).
- **Unnecessary / Temporary Files to Exclude From Public Commits:**
  - `evaluation/router_benchmark/*_v1.*` (if redundant drafts), `*_v4.*`, `*_v5.*`, `_smoke_llm_*`, `smoke_pass*`, `needs_review_v4/v5.*`, `in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.*`, `blind_spotcheck_10pct_seed42_v4/v5.*`.
  - `outputs/figures/*_validation.*` (`18` `DRAFT` watermark files).
  - Root/training legacy scratch scripts (`download_bfcl.py`, `inspect_bfcl.py`, `load_bfcl.py`, `training/test_tool_calling.py`) — optional archive note rather than deletion.

---

## 7. Classified Audit Findings

### CRITICAL *(Must Fix Before GitHub Push)*
1. **Unignored Deprecated `LEAKED` `v5` Blind Files & Smoke Artifacts in `evaluation/router_benchmark/`:**
   Running `git add .` would push `in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.*`, and intermediate `v4`/`v5`/`_smoke_*` files alongside `18` `DRAFT` validation figures. **Fix:** Exclude via `.gitignore` or selective `git add` before committing, keeping `private/` & `internal/` excluded.

### IMPORTANT
2. **Tracked Malformed `.vscode/settings.json` Despite `.gitignore`:**
   Already tracked in `HEAD` with invalid JSON. **Fix:** Run `git rm --cached .vscode/settings.json` during Phase 3B commit prep.
3. **Dead Quickstart Command (`python dora/pipeline.py`) & Overwrite Guards in `README.md` / `docs/REPRODUCIBILITY.md`:**
   `dora/pipeline.py` has no `__main__`; running `run_final_test_evaluation_v7.py` or `--out-tag v6_final` on a repo containing saved `results/` fails with `FileExistsError` unless noted (`delete target dir or use fresh --out-tag`). **Fix:** Remove/replace `python dora/pipeline.py` with `python scripts/test_pipeline_unit.py` in `README.md` / `REPRODUCIBILITY.md` and note `FileExistsError` behavior + LoRA retraining prerequisite (`training/train_dora_lora_fixed.py`) when `checkpoints/` is absent.
4. **Linux/CUDA-13 Locked `requirements.txt` & Missing `epoch_history.json` Outside `checkpoints/`:**
   `requirements.txt` includes `nvidia-*-cu13`/`fastapi` and omits non-Linux portability; `fig1_training_val_loss` cannot regenerate from a clean clone without `checkpoints/dora_lora/epoch_history.json`. **Fix:** Document OS/CUDA portability note cleanly (or export minimal core dependencies alongside `requirements.txt`) and clarify how to reproduce `fig1` (`train_dora_lora_fixed.py`).
5. **Machine Username `<user_home>` in `results/env.json` & `reports/`:**
   Present in 6 non-ignored files (`env.json`, 5 dated reports). **Fix:** Optionally strip/anonymize local user paths or note as local workstation metadata.
6. **`internal/` Directory Permissions (`0o775`/`0o664`):**
   Unlike `private/` (`0o700`/`0o600`), `internal/` uses group-readable permissions locally. **Fix:** `chmod 700` / `chmod 600` on `internal/`.

### OPTIONAL
7. Retain `data/BFCL/` and legacy `results/{base_qwen_50,lora_qwen_*}/` cleanly as archived historical context (disclosing BFCL's early cut in `README.md`), or exclude `v6` raw labelled CSVs (`*_blind_v6_labelled.csv`) if preferred so `blind_item_id` is not cross-referenced publicly.

---

## 8. Recommended Minimum Corrections Before Push

1. Harden `evaluation/router_benchmark/internal/` (`chmod 700` / `chmod 600`) and expand `.gitignore` (or use explicit allow-listed `git add`) to keep out `LEAKED` `v5` CSV/JSONLs, `v4`/`smoke` files, and `18` `DRAFT` validation figures.
2. Untrack `.vscode/settings.json` (`git rm --cached .vscode/settings.json`).
3. Replace `python dora/pipeline.py` in `README.md` & `docs/REPRODUCIBILITY.md` with `python scripts/test_pipeline_unit.py`, and add a 2-line note in `README.md` explaining that `checkpoints/` weights are gitignored (reproduce via `training/train_dora_lora_fixed.py`), `data/BFCL/` is an unused scope-cut dataset, and `requirements.txt` captures the Linux/CUDA-13 reference freeze.
4. *(Recommended hygiene)* Strip `<user_home>` from `results/env.json` (`<repo_env>/bin/python`).

---

## 9. Proposed Public Release File List

- **Core Code & Configs:** `.gitignore`, `requirements.txt`, `dora_config.py`, `dora/`, `router/` (`semantic_router.py`, `semantic_router_variants_v1.py`, `linear_head_router_v1.py`, `linear_head_weights_v1.npz`), `evaluation/` (scripts, `schemas/`, `datasets/{base_eval_50.json, generalization_eval_45.json, generalization_overlap_report.json}`), `scripts/`, `training/` (`*.py`, `DORA_ANNOTATION_POLICY.md`, `datasets/{dora_*.jsonl, raw/, annotations/}`).
- **Benchmark Manifest & Clean v6 Specs:** `evaluation/router_benchmark/ROUTER_BENCHMARK_SPEC.md`, `benchmark_manifest.json`, `benchmark_manifest_frozen_v6.json`, `prompts/`, `clinc_{validation,test}_clean_v2.jsonl`, `in_domain_{validation,test}_v2.jsonl`, `in_domain_90_blind_v6.csv`, `clinc_blind_spotcheck_v6.csv`, `v6_review_ingestion_log.json`, `V5_BLIND_FILES_LEAKAGE_NOTE.md`, `adjudicated_benchmark_v6.jsonl` *(if keeping `blind_item_id` linkage public; otherwise redact/exclude labelled v6 CSVs)*.
- **Final Results & Visuals:** `results/env.json`, `results/unified_v2/`, `results/router/` (`router_eval_test_v6_final*`, `threshold_decision_step2_v6*`, `human_review_analysis_v6*`, `human_authored_disagreements_v6.csv`, `linear_head_experiment_v1/`, `clinc_test_tier_audit_v6.json`, `router_architecture_experiment_v1/`), `results/final_test_evaluation_v7_candidate/`, `results/pipeline_base50_{v1,v2_th030,v3_shortcircuit}/`, `results/generalization_{v1,v2_th030,v3_shortcircuit}/`, `outputs/diagrams/*`, `outputs/FIGURE_INDEX.md`, and the `36` non-draft final files in `outputs/figures/` (`fig1`–`fig9`).
- **Public Documentation & Defense Reference:** `README.md`, `RESULTS.md`, `docs/*`, `defense/*`, and key verification reports (`reports/FINAL_TEST_EVALUATION_REPORT.md`, `ROUTER_ARCHITECTURE_EXPERIMENT.md`, `FALSE_ABSTENTION_ANALYSIS.md`, `clinc_test_tier_audit_v6.md`, `human_review_report_v6.md`, `limitations.md`, `PHASE2_*.md`, `PHASE3A_REPOSITORY_AUDIT.md`).

---

## 10. Files That Must Remain Private / Excluded From GitHub

1. **`checkpoints/`** (`114.25 MB` `adapter_model.safetensors`, `10.89 MB` `tokenizer.json`, etc.) — exceeds GitHub `100 MB` limit; already ignored.
2. **`dora_env/`** — local Python 3.11 virtual environment; already ignored.
3. **`evaluation/router_benchmark/private/`** (`v6_item_id_mapping.jsonl`, `in_domain_90_authored_intended_v6.jsonl`, `v6_adjudicated_and_pass_labels_restricted.jsonl`) — restricted mapping & authored ground-truth backups; already ignored (`chmod 700/600`).
4. **`evaluation/router_benchmark/internal/`** (`in_domain_90_authored_intended_v5.jsonl`) — restricted v5 backup; already ignored (`harden to chmod 700/600`).
5. **`logs/`** — raw runtime execution logs; already ignored.
6. **Deprecated `LEAKED` `v5` Blind Exports & Scratch Artifacts** (`in_domain_90_blind_v5.csv`, `clinc_blind_spotcheck_10pct_seed42_v5.*`, `blind_spotcheck_10pct_seed42_v4/v5.*`, `needs_review_v4/v5.*`, `_smoke_llm_*`, `smoke_pass*`, `adjudicated_benchmark_v4/v5.jsonl`, `llm_pass{1,2}_*_v4/v5.jsonl`) — **must be added to `.gitignore` or omitted from staging**.
7. **`outputs/figures/*_validation.*`** (`18` `DRAFT` watermark files) — **must be omitted from public staging** to avoid confusion with final figures.
8. **`.vscode/settings.json`** — **must be removed from Git tracking (`git rm --cached`)**.
