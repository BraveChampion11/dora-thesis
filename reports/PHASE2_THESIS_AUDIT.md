# Phase 2: Final MS AI Thesis Audit Report

**Audit Date:** 2026-12-10  
**Repository:** `<repo_root>`  
**Reviewer Scope:** Thesis Examiner, Research Auditor, and ML Reproducibility Verification  
**Written Thesis Manuscript Status:** **UNAVAILABLE IN REPOSITORY.** Recursive search (`*.tex`, `*.docx`, non-figure `*.pdf`) confirmed no thesis manuscript draft exists in `<repo_root>`. Per Phase 2 instructions, this audit inspects all supporting documentation (`README.md`, `RESULTS.md`, `docs/*`, `defense/*`, `reports/*`, `outputs/*`), frozen results (`results/`), and source implementations (`dora/`, `router/`, `evaluation/`, `scripts/`, `training/`).

---

## Verdict: **READY AFTER MINOR CORRECTIONS**

The implementation, frozen benchmark (`v6`), validation architecture study (`router_architecture_experiment_v1/`), and final candidate-vs-baseline evaluation (`results/final_test_evaluation_v7_candidate/`) are **mathematically consistent, reproducible, hash-verified, and free of test leakage**. **No new experiments or training runs are required.** However, **two CRITICAL documentation defects** (a stale documentation/figure cutoff predating `v7` across public/defense files, plus a runtime dtype misstatement in `defense/DEFENSE_CHEAT_SHEET.md`) and **six IMPORTANT methodological clarifications** must be corrected in the documentation before final submission.

---

## 1. Audited Results Verification Summary (Artifact Cross-Check)

Every number in `reports/FINAL_TEST_EVALUATION_REPORT.md` and `reports/ROUTER_ARCHITECTURE_EXPERIMENT.md` was verified directly against the saved JSON/CSV artifacts (zero discrepancies found):

### A. Frozen Router Benchmark Comparison (`results/final_test_evaluation_v7_candidate/router_test_comparison.json`)
- **Cohorts Kept Separate (Verified):** `clinc150` (`n=274`: `8 DIRECT`, `264 CONDITIONAL`, `2 DECOMPOSE`) and `constructed_in_domain` (`n=60`: `22 DIRECT`, `20 CONDITIONAL`, `18 DECOMPOSE`) are never pooled.
- **`clinc150` Test (`n=274`):**
  - `baseline_v1_th030`: Acc `0.9015` `[0.8650, 0.9343]`, Macro-F1 `0.4664` `[0.3435, 0.5816]`, `DIRECT` `0.250/0.250/0.250`, `CONDITIONAL` `0.980/0.921/0.949`, `DECOMPOSE` `0.111/1.000/0.200`, False Abstention `50.0%` (`5/10`), Inapp. Exec `7.95%` (`21/264`), CPU `2.365 ms` (interleaved `v7`) / GPU `1.715 ms`.
  - `candidate_v2_th040`: Acc `0.9051` `[0.8686, 0.9380]`, Macro-F1 `0.5385` `[0.4029, 0.6557]`, `DIRECT` `0.313/0.625/0.417`, `CONDITIONAL` `0.988/0.913/0.949`, `DECOMPOSE` `0.143/1.000/0.250`, False Abstention `30.0%` (`3/10`), Inapp. Exec `8.71%` (`23/264`), CPU `2.332 ms` / GPU `1.717 ms`.
  - Paired Bootstrap (`n_boot=2000`): `+0.0721` Macro-F1 (`95% CI [-0.0253, +0.1684]`, NS).
- **`constructed_in_domain` Test (`n=60`, `100% human_verified`):**
  - `baseline_v1_th030`: Acc `0.5667` `[0.4500, 0.6833]`, Macro-F1 `0.5481` `[0.4227, 0.6573]`, `DIRECT` `0.588/0.455/0.513`, `CONDITIONAL` `0.636/0.350/0.452`, `DECOMPOSE` `0.531/0.944/0.680`, False Abstention `10.0%` (`4/40`), Inapp. Exec `65.0%` (`13/20`), CPU `1.439 ms` / GPU `0.978 ms`.
  - `candidate_v2_th040`: Acc `0.5667` `[0.4496, 0.6833]`, Macro-F1 `0.5391` `[0.4063, 0.6516]`, `DIRECT` `0.522/0.546/0.533`, `CONDITIONAL` `0.556/0.250/0.345`, `DECOMPOSE` `0.607/0.944/0.739`, False Abstention `10.0%` (`4/40`), Inapp. Exec `75.0%` (`15/20`), CPU `1.419 ms` / GPU `0.971 ms`.
  - Paired Bootstrap (`n_boot=2000`): `-0.0090` Macro-F1 (`95% CI [-0.1272, +0.1045]`, NS).

### B. Complete End-to-End Pipeline Comparison (`pipeline_base50_comparison.json`, `generalization_45_comparison.json`)
All four metric layers remain properly separated with invariant denominators (`short_circuit_conditional=True`):
- **`base_eval_50` (`n=50`: `40 tool_call`, `10 clarify`):** Candidate `full_dora_candidate_v2_th040` achieves **`74.0%`** strict (`68.0%` routing acc, `87.5%` tool sel, `82.5%` sim exec, `100.0%` clarify OK & safe no-tool, `1100.1 ms` mean / `1744.3 ms` P95, `6.325 GB`), vs Baseline `full_dora_baseline_v1_th030` **`60.0%`** strict (`48.0%` route acc, `67.5%` tool sel, `889.3 ms`), vs `baseline_a_generative_router` **`80.0%`** (`1292.1 ms`) and `baseline_b_single_agent` **`80.0%`** (`1217.4 ms`).
- **`generalization_45` (`n=45`: `25 tool_call`, `10 clarify`, `10 unsupported`):** Candidate achieves **`80.0%`** strict (`64.44%` route acc, `76.0%` tool sel, `80.0%` sim exec, `90.0%` clarify OK, **`100.0%`** unsup clean, `95.0%` safe no-tool, `1081.6 ms` mean / `2461.2 ms` P95, `6.325 GB`), matching `lora_single_agent` **`80.0%`** (`70.0%` unsup clean, `90.0%` safe no-tool, `1552.2 ms` mean) and beating Baseline `full_dora_baseline_v1_th030` (`71.11%` strict, `90.0%` unsup clean, `1039.5 ms`) and `base_qwen_single_agent` (`53.33%` strict, `0.0%` unsup clean).

---

## 2. Classified Audit Findings

### CRITICAL Issues

#### C1 — Core Public Docs, Defense Pack & Figures Do Not Reflect Final `v7` Candidate Results
- **Files & Sections:** `README.md` (`Key Verified Results`, `Quick Reproduction`, `System Architecture`), `RESULTS.md` (Sections 1, 3, 4), `docs/RESEARCH_OVERVIEW.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/EXPERIMENT_HISTORY.md`, `docs/REPRODUCIBILITY.md`, `defense/{PROJECT_SUMMARY,CONTRIBUTIONS,KEY_RESULTS,DEFENSE_CHEAT_SHEET,EXAMINER_QUESTIONS}.md`, `outputs/FIGURE_INDEX.md`, `outputs/diagrams/dora_architecture.mmd`, `outputs/figures/fig3..fig9`.
- **Exact Problem:** Those files were finalized at the `v6_final` + `v3_shortcircuit` stage (`v1_baseline @ 0.30`: `60.0%` on `base50`, `71.11%` on `gen45`) and omit both `router_architecture_experiment_v1/` (`v2_domain_subcentroids @ 0.40` selection) and `results/final_test_evaluation_v7_candidate/` (`74.0%` on `base50`, `80.0%` on `gen45`, `100.0%` clean refusal, `0.5385` CLINC Macro-F1). Similarly, `outputs/diagrams/dora_architecture.mmd` hardcodes `0.30` and single prototype scoring, and `outputs/figures/fig4..fig9` omit `candidate_v2_th040`.
- **Evidence:** Direct file timestamps (`15:26–15:44` vs `15:58–16:15`) and token audit confirming `v2_domain_subcentroids` and `74.0%` are absent from `README.md`, `docs/`, `defense/PROJECT_SUMMARY.md`, and `defense/KEY_RESULTS.md`.
- **Why It Matters:** Presents an inconsistent "final" system configuration and materially understates/contradicts `FINAL_TEST_EVALUATION_REPORT.md` if an examiner reads `README.md`/`RESULTS.md` or inspects Figures 4–9.
- **Minimum Necessary Correction:** Update `README.md`, `RESULTS.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/EXPERIMENT_HISTORY.md`, `docs/REPRODUCIBILITY.md`, and `defense/` to report **both** `v1_baseline @ 0.30` (`v6/v3`) and the selected `v2_domain_subcentroids @ 0.40` (`v7`) side-by-side cleanly, update `dora_architecture.mmd`, and regenerate final `v7` comparison bars/matrices (`fig4,5,6,8,9`) when entering Phase 3.

#### C2 — Runtime Precision Misstated as `"4-bit NF4"` in `defense/DEFENSE_CHEAT_SHEET.md`
- **File & Section:** `defense/DEFENSE_CHEAT_SHEET.md`, line 4 (`**System Runtime:** 100% On-Device (Qwen2.5-3B-Instruct 4-bit NF4 + Epoch-1 LoRA...)`).
- **Exact Problem:** Claims DORA's runtime executor runs in 4-bit NF4 quantization.
- **Evidence:** `dora/pipeline.py` (line 448), `evaluation/evaluate_pipeline_baselines.py` (line 254), and `scripts/run_final_test_evaluation_v7.py` (line 299) all load `AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16)`, consuming `~6.03–6.325 GB` VRAM. 4-bit NF4 was used only during QLoRA training (`training/train_dora_lora_fixed.py`) and Pass 2 `Mistral-7B` annotation.
- **Why It Matters:** Misstating `float16` (~6.3 GB) as `4-bit NF4` (~2.2 GB) misrepresents the system's runtime memory footprint during an MS defense.
- **Minimum Necessary Correction:** Replace `"Qwen2.5-3B-Instruct 4-bit NF4 + Epoch-1 LoRA"` on line 4 of `defense/DEFENSE_CHEAT_SHEET.md` with `"Qwen2.5-3B-Instruct float16 + Epoch-1 QLoRA adapter"`.

*(Note on Missing Manuscript: Because no `.tex`/`.docx` thesis manuscript exists in the repository yet, the written thesis chapters themselves could not be audited for text-to-result consistency.)*

---

### IMPORTANT Issues

#### I1 — `base_qwen_single_agent` VRAM Spike (`11.896 GB`) Is a Memory-Retention Artifact
- **Files & Sections:** `evaluation/evaluate_pipeline_baselines.py` (lines 313–335), `scripts/run_final_test_evaluation_v7.py` (lines 329–344), `RESULTS.md` (line 85), `defense/KEY_RESULTS.md` (line 100), `reports/FINAL_TEST_EVALUATION_REPORT.md` (Section 3B).
- **Exact Problem:** `base_qwen_single_agent` reports `peak_gpu_memory_gb = 11.895–11.896 GB`, nearly `2x` standalone Base Qwen (`6.034–6.035 GB` in `results/unified_v2/base_qwen_{50,heldout}/`).
- **Evidence:** In both evaluation scripts, the preceding loop assigns `pipe = Pipeline(..., model=lora_model, ...)`, and `del lora_model, base_for_lora; torch.cuda.empty_cache()` leaves `pipe.model` alive in scope on CUDA (`~5.86 GB`) when `base_model` (`~6.03 GB`) loads. `defense/EXAMINER_QUESTIONS.md` (`Q8`) documents this properly, whereas `RESULTS.md`, `defense/KEY_RESULTS.md`, and `FINAL_TEST_EVALUATION_REPORT.md` print `11.895`/`11.896` without footnoting the artifact.
- **Why It Matters:** Without a clear footnote, an examiner may falsely infer that Base Qwen consumes double the VRAM of LoRA Qwen.
- **Minimum Necessary Correction:** Add an explicit footnote to `generalization_45` tables stating Base Qwen standalone VRAM is `6.034–6.035 GB` (`results/unified_v2/`) and `11.896 GB` reflects residual LoRA tensor retention across sequential model loading.

#### I2 — CPU Router Latency Differs Across Sequential (`v6_final`: `3.85 ms`) vs. Interleaved (`v7`: `2.37 ms`) Runs
- **Files & Sections:** `results/router/router_eval_test_v6_final.json` (`minilm_cpu` CLINC mean `3.846 ms`, In-domain `1.989 ms`) vs. `results/final_test_evaluation_v7_candidate/router_test_comparison.json` (`baseline_v1_th030` CLINC mean `2.365 ms`, In-domain `1.439 ms`).
- **Exact Problem:** Identical `v1_baseline @ 0.30` queries produce `~1.5 ms` lower mean CPU latency in `v7` than in `v6_final`.
- **Evidence:** Label outputs match `334/334` identically across both JSON/CSV files; latency variance stems from interleaved warmup/OS thread state in `run_final_test_evaluation_v7.py` vs. standalone loop in `evaluate_router.py`.
- **Why It Matters:** Mixing CPU millisecond timings across two separate scripts creates apparent drift (`3.85 ms` vs `2.37 ms`).
- **Minimum Necessary Correction:** Always cite CPU/GPU router latencies strictly from within a single matched harness (`2.37 vs 2.33 ms` in `v7`, and `3.85 vs 70.74 ms` GPU Qwen in `v6_final`) and disclose run-level variance.

#### I3 — `docs/METHODOLOGY.md` Omits the Post-Hoc Threshold Criterion Disclosure & `semantic_router.py` Has a Stale Draft Comment
- **Files & Sections:** `docs/METHODOLOGY.md` line 28 (`"Pre-declared rule retained 0.30..."`); `router/semantic_router.py` line 74 (`selected on validation sweep (router_eval_validation_v1_draft.json)`).
- **Exact Problem:** `docs/METHODOLOGY.md` omits that macro-F1 threshold selection was adopted post-hoc after inspecting initial draft sweep results (honestly disclosed in `docs/LIMITATIONS.md` line 11, `RESULTS.md` line 54, and `reports/limitations.md` line 22). Separately, `semantic_router.py` line 74 cites a pre-freeze draft file rather than Step 2 (`threshold_decision_step2_v6.json`).
- **Why It Matters:** Could invite examiner scrutiny regarding post-hoc selection bias if `METHODOLOGY.md` appears to present the macro-F1 criterion itself as pre-registered.
- **Minimum Necessary Correction:** Copy the one-sentence post-hoc disclosure from `docs/LIMITATIONS.md` into `docs/METHODOLOGY.md` Section 3 (leave `router/semantic_router.py` untouched to preserve SHA-256 `d15f7490...`).

#### I4 — Clarify FastAPI / SQLite Scope Strict Status (`[Planned]`, Not Implemented)
- **Files & Sections:** Section 3/4 alignment check across `dora/pipeline.py`, `training/test_tool_calling.py`, `docs/SYSTEM_ARCHITECTURE.md` (line 26), and `outputs/diagrams/dora_architecture.mmd` (line 11).
- **Exact Problem:** No FastAPI service or SQLite database exists in the active DORA codebase (`SimulatedToolRuntime` runs deterministically in memory). `docs/SYSTEM_ARCHITECTURE.md` and `dora_architecture.mmd` mark FastAPI/SQLite cleanly as `[Planned]`/`Future Work`.
- **Why It Matters:** Ensures the written thesis chapters never refer to FastAPI tool servers or SQLite persistence as executed evaluation backends.
- **Minimum Necessary Correction:** Keep all thesis prose strictly stating `SimulatedToolRuntime` (in-memory) was evaluated, with FastAPI/SQLite documented strictly under Future Work.

#### I5 — Missing Explanatory Context in Public `RESULTS.md` for `baseline_a` (`0%` `CONDITIONAL`), Candidate Trade-Offs, `short_circuit` Drops, and `BFCL` Scope Cut
- **Files & Sections:** `RESULTS.md`, `README.md`, `docs/EXPERIMENT_HISTORY.md`.
- **Exact Problem:** Public root docs lack concise explanations for: (a) why `baseline_a_generative_router` scored `0/10` `CONDITIONAL` routing recall yet hit `80.0%` strict accuracy on `base50` (saved by Epoch-1 LoRA downstream clarification); (b) why `v2_domain_subcentroids @ 0.40` showed non-significant standalone router macro-F1 deltas on `n=274`/`n=60` (`[-0.025, +0.168]` and `[-0.127, +0.105]`) and lower in-domain `CONDITIONAL` recall (`0.35 -> 0.25`); (c) why `tool_selection_accuracy` dropped under `short_circuit_conditional=True` (`proposed_actions=[]`, unchanged denominators); and (d) why unused `data/BFCL/` files remain in the repository (`defense/EXAMINER_QUESTIONS.md` Topic 6 documents the scope cut, whereas `README.md` does not).
- **Minimum Necessary Correction:** Add brief explanatory notes covering (a)–(d) in `RESULTS.md` and `docs/EXPERIMENT_HISTORY.md`.

#### I6 — Annotation Tier Mixing (`v5` ID Exposure & Non-Independent `v1` Tie-Breaker) Must Stay Explicit in Thesis Text
- **Files & Sections:** `docs/BENCHMARK_METHODOLOGY.md`, `docs/LIMITATIONS.md`, `reports/limitations.md`, `reports/clinc_test_tier_audit_v6.md`.
- **Verification:** Confirmed already thoroughly disclosed in supporting docs; only `40/407` CLINC items (`27/274` test) are `human_verified`, `66` CLINC items (`46` test) rely on `llm_majority` broken by non-independent `v1` drafts, and `v5` blind ID exposure preceded `v6`. No hidden defect remains; preserve these exact disclosures verbatim in the written thesis.

---

### OPTIONAL Items (Do Not Pursue Before Submission Unless Desired)
- **O1 — Archive Notice Verification for `18` `*_validation.*` `DRAFT` Figures:** Currently safely isolated by naming and documented in `outputs/FIGURE_INDEX.md`; zero public docs link to them (`0` hits verified). No deletion needed.
