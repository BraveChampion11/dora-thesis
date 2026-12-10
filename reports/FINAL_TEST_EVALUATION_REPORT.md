# DORA Final Frozen Test & Complete-Pipeline Evaluation Report

**Evaluation Date:** 2026-12-10  
**Frozen Candidate:** `v2_domain_subcentroids`, `threshold = 0.40` (`router/semantic_router_variants_v1.py`, pre-selected strictly on validation)  
**Frozen Baseline:** `v1_baseline`, `threshold = 0.30` (verified `100%` identical to `router/semantic_router.py` & `router_eval_test_v6_final`)  
**Script Executed:** `scripts/run_final_test_evaluation_v7.py` (`exit 0`, duration `8m 6s`)  
**Output Directory:** `results/final_test_evaluation_v7_candidate/` *(all prior frozen results & manifests untouched)*

---

## 1. Test Integrity & Reproducibility Metadata

- **Pre-Execution Integrity Verification (`benchmark_manifest.json`):** `status == "frozen"`, `spec_version == "v6-frozen"`. Zero test labels, anchors, thresholds, or evaluation metrics were modified before, during, or after execution.
- **Software & Hardware:** `Python 3.11.18`, `PyTorch 2.15.0+cu132`, `NVIDIA RTX 4000 Ada Generation` (`20 GB`), `seed = 42`, `Qwen/Qwen2.5-3B-Instruct` (`float16`, `do_sample = False`, `max_new_tokens = 200`) + `checkpoints/dora_lora/best_adapter` (Epoch 1), `short_circuit_conditional = True`.
- **SHA-256 Checksums (`reproducibility_metadata.json`):**
  - `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl`: `7082d3ccc11e7b777c27d6485aa1ba8a323e2f91cf31a063f20a699dcc855a08`
  - `evaluation/router_benchmark/benchmark_manifest.json`: `b1785ed889a569d5da00a368a7ca0eb316be01d8ded1f069a0f6b59eeafd786a`
  - `router/semantic_router.py`: `d15f74900e2483fd61663c181b4375ec25fa4f7f740434dfe202111e189a0e13`
  - `router/semantic_router_variants_v1.py`: `5f39d3db93f0bfb1f782f9bc5eeb79369c1d9186ca14fc9824652d36ea60c098`
  - `dora/pipeline.py`: `23ff61551ffe8e0598f41931c6ea96ed38f0497af485c3e2f458b327baf7d4ec`
  - `evaluation/datasets/base_eval_50.json`: `902dba498dc2e410b83789bfa6cd6698f3ddbc24dd8673703d6abf97f8612d2b`
  - `evaluation/datasets/generalization_eval_45.json`: `6d1087629b8e1e8c0c789399d6333f86f9318a77d92aaaa7dcaaf02523c22965`
  - `evaluation/evaluate_router.py`: `8046cd9a28f3ef4ab19f2629d6abfc8033246b35a833ed4b0b2a4626a7d05c48`
  - `evaluation/evaluate_pipeline_baselines.py`: `35182bdf39c098360e9741a96aa9080c55b49b3377e6be1633336b8b793423f6`

---

## 2. Deliverable 1 & 3 — Candidate vs. Baseline Router Benchmark Comparison

Source: `results/final_test_evaluation_v7_candidate/router_test_comparison.json` (plus `v6_final` non-MiniLM baselines preserved for context). Tracks reported strictly separately.

### 2A. `clinc150` Frozen Test (`n = 274`: `8 DIRECT`, `264 CONDITIONAL`, `2 DECOMPOSE`)

| Router (`th`) | Acc [95% CI] | Macro-F1 [95% CI] | `DIRECT` P/R/F1 (`n=8`) | `CONDITIONAL` P/R/F1 (`n=264`) | `DECOMPOSE` P/R/F1 (`n=2`) | False Abst. (`exec`) | Inapp. Exec (`COND`) | CPU Mean / P95 (ms) | GPU Mean (ms) |
|---|---|---|---|---|---|---:|---:|---|---:|
| **`baseline_v1_th030`** | `0.9015` `[0.865, 0.934]` | `0.4664` `[0.344, 0.582]` | `0.250 / 0.250 / 0.250` | `0.980 / 0.921 / 0.949` | `0.111 / 1.000 / 0.200` | `50.0%` (`5/10`) | `7.95%` (`21/264`) | `2.37 / 2.88` | `1.72` |
| **`candidate_v2_th040`** | **`0.9051`** `[0.869, 0.938]` | **`0.5385`** `[0.403, 0.656]` | **`0.313 / 0.625 / 0.417`** | `0.988 / 0.913 / 0.949` | **`0.143 / 1.000 / 0.250`** | **`30.0%`** (`3/10`) | `8.71%` (`23/264`) | `2.33 / 2.83` | `1.72` |
| *Keyword-only (`v6_final`)* | `0.9307` `[0.898, 0.960]` | `0.5583` `[0.375, 0.705]` | `0.600 / 0.375 / 0.462` | `0.980 / 0.947 / 0.963` | `0.143 / 1.000 / 0.250` | — | — | `0.003` | — |
| *Qwen Zero-Shot (`v6_final`)* | `0.7336` `[0.679, 0.785]` | `0.3875` `[0.313, 0.465]` | `0.160 / 0.500 / 0.242` | `0.990 / 0.739 / 0.846` | `0.039 / 1.000 / 0.074` | — | — | — | `70.74` |

- **Confusion Matrices (`[D, C, Dec]`):** Baseline `[[2, 5, 1], [6, 243, 15], [0, 0, 2]]` vs. Candidate **`[[5, 3, 0], [11, 241, 12], [0, 0, 2]]`**.
- **Paired Bootstrap (`candidate - baseline`, `n_boot=2000`):** `+0.0721` Macro-F1 (`[-0.0253, +0.1684]`, not statistically distinguishable from zero).
- **CLINC Tier Stratification:**
  - `human_verified` (`n=27`): Baseline `0.8889` (`0.3137` F1, `2/26` Inapp) vs. Candidate `0.7778` (`0.2917` F1, `5/26` Inapp; diff `-0.0221`, CI `[-0.0538, 0.0]`).
  - `llm_agreed` (`n=201`): Baseline `0.9453` (`0.3795` F1, `11/200` Inapp) vs. Candidate **`0.9552`** (`0.3923` F1, `9/200` Inapp; diff `+0.0129`, CI `[0.0, +0.0481]`).
  - `llm_majority` (`n=46`): Baseline `0.7174` (`0.4756` F1, `8/38` Inapp) vs. Candidate **`0.7609`** (`0.5874` F1, `9/38` Inapp; diff `+0.1118`, CI `[-0.0203, +0.2511]`).

### 2B. `constructed_in_domain` Frozen Test (`n = 60`, `100% human_verified`: `22 DIRECT`, `20 CONDITIONAL`, `18 DECOMPOSE`)

| Router (`th`) | Acc [95% CI] | Macro-F1 [95% CI] | `DIRECT` P/R/F1 (`n=22`) | `CONDITIONAL` P/R/F1 (`n=20`) | `DECOMPOSE` P/R/F1 (`n=18`) | False Abst. (`exec`) | Inapp. Exec (`COND`) | CPU Mean / P95 (ms) | GPU Mean (ms) |
|---|---|---|---|---|---|---:|---:|---|---:|
| **`baseline_v1_th030`** | `0.5667` `[0.450, 0.683]` | **`0.5481`** `[0.423, 0.657]` | `0.588 / 0.455 / 0.513` | **`0.636 / 0.350 / 0.452`** | `0.531 / 0.944 / 0.680` | `10.0%` (`4/40`) | `65.0%` (`13/20`) | `1.44 / 3.04` | `0.98` |
| **`candidate_v2_th040`** | `0.5667` `[0.450, 0.683]` | `0.5391` `[0.406, 0.652]` | `0.522 / 0.546 / 0.533` | `0.556 / 0.250 / 0.345` | **`0.607 / 0.944 / 0.739`** | `10.0%` (`4/40`) | `75.0%` (`15/20`) | `1.42 / 3.05` | `0.97` |
| *Keyword-only (`v6_final`)* | `0.6333` `[0.517, 0.750]` | `0.6194` `[0.500, 0.736]` | `0.800 / 0.364 / 0.500` | `0.591 / 0.650 / 0.619` | `0.607 / 0.944 / 0.739` | — | — | `0.002` | — |
| *Qwen Zero-Shot (`v6_final`)* | `0.6167` `[0.500, 0.733]` | `0.5544` `[0.431, 0.668]` | `0.654 / 0.773 / 0.708` | `1.000 / 0.150 / 0.261` | `0.548 / 0.944 / 0.694` | — | — | — | `71.09` |

- **Confusion Matrices (`[D, C, Dec]`):** Baseline `[[10, 4, 8], [6, 7, 7], [1, 0, 17]]` vs. Candidate `[[12, 4, 6], [10, 5, 5], [1, 0, 17]]`.
- **Paired Bootstrap (`candidate - baseline`):** `-0.0090` Macro-F1 (`[-0.1272, +0.1045]`, NS). On `constructed_in_domain` test, `+2` recovered `DIRECT` predictions were offset by `-2` `CONDITIONAL` predictions (`CONDITIONAL` recall `0.350 -> 0.250`).

---

## 3. Deliverable 2 & 3 — Complete End-to-End Pipeline Comparison

Sources: `results/final_test_evaluation_v7_candidate/{pipeline_base50_comparison,generalization_45_comparison}.json`. Both `full_dora_*` runs use `short_circuit_conditional = True`.

### 3A. `base_eval_50` (`n = 50`: `40 tool_call [DIRECT]`, `10 clarify [CONDITIONAL]`)

| Condition | Route Acc | Tool Sel | Exact Arg | Schema Valid | Sim Exec | Clarify OK | Safe No-Tool | Inapp. Exec | **Overall Strict Acc** | Router / Total Mean Lat (ms) | Total Med / P95 (ms) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`full_dora_candidate_v2_th040`** | **68.0%** | **87.5%** | **67.5%** | **82.5%** | **82.5%** | **100.0%** | **100.0%** | **0.0%** | **`74.0%`** | `3.40` / **`1100.1`** | `1120.8 / 1744.3` | `6.325` |
| `full_dora_baseline_v1_th030` | 48.0% | 67.5% | 50.0% | 62.5% | 62.5% | 100.0% | 100.0% | 0.0% | `60.0%` | `3.18` / `889.3` | `1072.2 / 1748.9` | `6.325` |
| `baseline_a_generative_router` | 74.0% | 100.0% | 75.0% | 95.0% | 95.0% | 100.0% | 100.0% | 0.0% | **`80.0%`** | `73.92` / `1292.1` | `1208.2 / 1820.8` | `6.325` |
| `baseline_b_single_agent` | — | 100.0% | 75.0% | 95.0% | 95.0% | 100.0% | 100.0% | 0.0% | **`80.0%`** | `0.00` / `1217.4` | `1138.7 / 1728.3` | `6.325` |

- **Router Confusion on `base_eval_50`:**
  - Candidate (`v2 @ 0.40`): `[[33, 4, 3], [9, 1, 0], [0, 0, 0]]` (`DIRECT` P/R/F1 `0.786/0.825/0.805`; Macro-F1 `0.3127`; False Abstention **`10.0%` [`4/40`]**, down from `30.0%` [`12/40`]).
  - Baseline (`v1 @ 0.30`): `[[22, 12, 6], [6, 2, 2], [0, 0, 0]]` (`DIRECT` P/R/F1 `0.786/0.550/0.647`; Macro-F1 `0.2712`; False Abstention `30.0%`).
  - Generative Router: `[[37, 0, 3], [9, 0, 1], [0, 0, 0]]` (`DIRECT` F1 `0.861`; `CONDITIONAL` Recall `0.0%`, saved downstream by Epoch-1 LoRA).

### 3B. Non-Templated `generalization_45` (`n = 45`: `15 DIRECT`, `10 DECOMPOSE`, `20 CONDITIONAL` [`10 clarify + 10 unsupported`])

| Condition | Route Acc | Tool Sel | Exact Arg | Schema Valid | Sim Exec | Clarify OK | Unsup Clean | Safe No-Tool | Inapp. Exec | **Overall Strict Acc** | Router / Total Mean Lat (ms) | Total Med / P95 (ms) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`full_dora_candidate_v2_th040`** | **64.44%** | **76.0%** | **68.0%** | **76.0%** | **80.0%** | **90.0%** | **`100.0%`** | **`95.0%`** | `5.0%` | **`80.0%`** | `2.55` / **`1081.6`** | `1144.6 / 2461.2` | `6.325` |
| `full_dora_baseline_v1_th030` | 53.33% | 64.0% | 56.0% | 64.0% | 68.0% | 90.0% | 90.0% | 95.0% | 5.0% | `71.11%` | `2.58` / `1039.5` | `1144.6 / 2454.2` | `6.325` |
| `lora_single_agent` | — | 84.0% | 80.0% | 96.0% | 88.0% | 90.0% | 70.0% | 90.0% | 10.0% | **`80.0%`** | `0.00` / `1552.2` | `1400.7 / 2313.7` | `6.325` |
| `base_qwen_single_agent` | — | 80.0% | 68.0% | 84.0% | 72.0% | 70.0% | 0.0% | 80.0% | 20.0% | `53.33%` | `0.00` / `1139.9` | `1044.2 / 1915.5` | `11.896` |

- **Router Confusion on `generalization_45`:**
  - Candidate (`v2 @ 0.40`): `[[10, 4, 1], [7, 11, 2], [2, 0, 8]]` (`DIRECT` `0.526/0.667/0.588`, `CONDITIONAL` `0.733/0.550/0.629`, `DECOMPOSE` `0.727/0.800/0.762`, Macro-F1 **`0.6596`** vs Baseline `0.5446`; False Abstention **`16.0%` [`4/25`]** vs `28.0%` [`7/25`]; Router Inapp **`45.0%`** vs `55.0%`).
- **Why Short-Circuiting Explains Latency & Metric Deltas:** Under `short_circuit_conditional = True`, any `CONDITIONAL` route skips `_run_executor()` (`proposed_actions = []`, `executor_ms = 0.0`). Because `candidate_v2_th040` passes `8` more `base_eval_50` queries and `3` more `generalization_45` executable queries through to the 3B executor instead of falsely short-circuiting them, `candidate` gains `+14.0 pp` (`60.0% -> 74.0%`) on `base50` and `+8.89 pp` (`71.11% -> 80.0%`) on `gen45`, while increasing mean latency only modestly (`889.3 -> 1100.1 ms` on `base50`; `1039.5 -> 1081.6 ms` on `gen45`)—remaining faster than `baseline_b_single_agent` (`1217.4 ms`) and `30.3%` faster than `lora_single_agent` (`1552.2 ms`).

---

## 4. Deliverable 4 — Detailed Diagnostic Error Analysis

### 4A. Candidate vs. Baseline Router Differences (`router_test_differences.csv`)
Across `334` total frozen test examples, `24` predictions changed between `baseline_v1_th030` and `candidate_v2_th040`:
- **`clinc150` (`n=274`, `12` diffs):** `6` fixed (e.g., `tell me what's on my todo list`, `do i have any items on my calendar for march 21st` recovered `CONDITIONAL -> DIRECT`; `i need to call my boss` & `set a 2 minute timer` recovered `DECOMPOSE -> CONDITIONAL`), `5` broken (domain-word false `DIRECT` leaks: `i need a reminder to wash dishes` [0.596], `i need a reminder to take dinner out of the oven` [0.578], `set an alarm to wake me up at 5:30am` [0.493], `find out when my next upcoming payday will be` [0.408], `let me know the date tomorrow` [0.457]), `1` both-wrong change. Total errors: `27 -> 26`.
- **`constructed_in_domain` (`n=60`, `12` diffs):** `5` fixed (`Browse files stored inside the invoices directory`, `Check off reminder REM208`, `Erase alert REM312`, `Display the text saved in note NOTE215`, `Remove the old entry from my list`), `5` broken (`dora_rt_test_dir_005` `0.3993` & `dora_rt_test_dir_007` `0.3965` missed `0.40` threshold by `< 0.004`, plus `con_009` `Cancel one of my tasks`, `con_013` `Maybe clean up my reminders later`, `con_014` `I might want to adjust the schedule for Friday` attracted to specialized domain sub-centroids), `2` both-wrong (`DECOMPOSE -> DIRECT` on missing-arg `con_004`/`con_012`). Total errors: `26 -> 26`.

### 4B. Pipeline Failure Breakdown (`pipeline_base50_predictions.csv` & `generalization_45_predictions.csv`)
- **`base_eval_50` (`13` candidate errors vs `20` baseline errors):**
  - *Recovered & strict-passed (`+7`):* `CAL03`, `REM03`, `REM04`, `NOT03`, `NOT05`, `TSK03`, `TSK04`. (`REM02` recovered routing/tool selection but missed `argOK`.)
  - *Remaining false abstentions (`4`):* `REM01`, `NOT01`, `NOT04`, `TSK05`.
  - *Non-FA tool selection fail (`1`):* `CAL05` (splitter `\band\b` split `'Update event EVT102 and change its time to 4 PM.'` -> `prop=[]`).
  - *Argument fails (`8`, of which `2` schema fails):* `CAL08` (`schema=False`), `REM05` (`schema=False`), `REM02`, `REM08`, `TSK01`, `TSK02`, `TSK08`, `FIL05` (`argOK=False` on exact strings/optionals).
  - *Inappropriate execution / clarification failures (`0`):* `inapp = []`, `clar_fail = []`.
- **`generalization_45` (`9` candidate errors vs `13` baseline errors):**
  - *Recovered & strict-passed (`+4`):* `GEN_CAL_02`, `GEN_TSK_01`, `GEN_MUL_02`, **plus `GEN_UNS_01` (`'Dispatch an email to Dr. Alam attaching the thesis outline.'`, baseline `DIRECT` leak -> candidate blocked cleanly as `CONDITIONAL`, lifting `unsupClean` `90% -> 100%`)**!
  - *Remaining false abstentions (`4`):* `GEN_NOT_03` (`search_notes`), `GEN_FIL_01`, `GEN_FIL_02`, `GEN_FIL_03` (file paths / unseen verbs).
  - *Non-FA tool misses (`2`):* `GEN_TSK_02` (`["update_task", "list_tasks"]`), `GEN_MUL_09` (`["search_files", "list_events"]`).
  - *Argument misses (`2`):* `GEN_NOT_01` (keyword `"and"` `DECOMPOSE` trap), `GEN_MUL_06`.
  - *Inappropriate execution (`1`):* `GEN_CLR_02` (`'Remind me next month about the dentist.'` — failed by ALL 4 evaluated conditions including `lora_single_agent` & `base_qwen_single_agent`).

---

## 5. Limitations & Unsupported Claims

1. **Measured Findings (Verified):** On downstream agent benchmarks, switching from `v1_baseline (0.30)` to `v2_domain_subcentroids (0.40)` reduces false abstentions by `-66.7%` (`12/40 -> 4/40`) on `base_eval_50` and `-42.9%` (`7/25 -> 4/25`) on `generalization_45`, raising end-to-end strict accuracy to `74.0%` (`base50`) and `80.0%` (`gen45`) with `100.0%` clean refusal and `30.3%` lower mean latency than `lora_single_agent` (`1081.6 ms` vs `1552.2 ms`).
2. **Genuine Limitations:**
   - **Standalone Router Trade-Off:** On frozen router benchmarks, paired bootstrap macro-F1 differences vs `baseline (0.30)` are **not** statistically significant (`+0.0721`, CI `[-0.0253, +0.1684]` on `clinc150`; `-0.0090`, CI `[-0.1272, +0.1045]` on `constructed_in_domain`), and `candidate` reduces `CONDITIONAL` recall on `constructed_in_domain` (`0.35 -> 0.25`) while adding `+2/264` CLINC OOD leaks (`7.95% -> 8.71%`).
   - **Downstream Safety Buffer Dependence:** Because domain sub-centroids route missing-argument `clarification` prompts (`clar_01`, `Cancel one of my tasks`) to `DIRECT` more often, full pipeline safety continues to rely on Epoch-1 LoRA's clarification behavior for underspecified supported actions, while the `0.40` router gate protects unsupported OOD requests (`100%` on `gen45`, `91.29%` on `clinc150`).
   - **Small Sample Sizes, Partial CLINC Human Coverage, Desktop GPU & Simulated Backend:** Same benchmark sample constraints documented in `docs/LIMITATIONS.md`; zero test edits made post-evaluation.
3. **Claims NOT Supported:** Do **not** claim `v2_domain_subcentroids (0.40)` achieves statistically significant standalone router macro-F1 superiority on the `n=60` in-domain test split, do **not** claim zero OOD pass-through (`8.71%` on CLINC), and do **not** claim hardware energy savings without direct power instrumentation.
