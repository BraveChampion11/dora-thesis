# DORA Key Verified Results (Defense Reference)

**Last Verified:** 2026-12-10  
**Policy:** Every metric below is reported separately by dataset track, evaluation condition, and reference-label tier (no pooled headline accuracy across heterogeneous tracks). Exact source files are cited for every table.

---

## 1. Standalone Tool-Calling Executor (`Qwen2.5-3B-Instruct`, `unified_v2` Strict Scorer)

Source: `results/unified_v2/{base,lora}_qwen_{50,heldout}/*_metrics.json`, `checkpoints/dora_lora/epoch_history.json`

| Dataset Split | Model | Tool Sel (%) | Exact Arg (%) | Schema Valid (%) | Strict Tool Exec (%) | Safe No-Tool (%) | Unsupported Clean Refusal (%) | Overall Strict Action Acc (%) | Avg Lat (s) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_eval_50` (`n=50`) | Base Qwen2.5-3B | 97.5 | 65.0 | 80.0 | 65.0 | 80.0 | — (`n=0`) | **68.0** | 0.8553 | 6.034 |
| `base_eval_50` (`n=50`) | **+ Epoch-1 LoRA** | 100.0 | 75.0 | 95.0 | 75.0 | 100.0 | — (`n=0`) | **80.0** | 1.2187 | 6.324 |
| `dora_test` (`n=80`) | Base Qwen2.5-3B | 100.0 | 75.86 | 91.38 | 75.86 | 95.45 | 0.0 (`n=10`) | **70.0** | 1.0324 | 6.035 |
| `dora_test` (`n=80`) | **+ Epoch-1 LoRA** | 100.0 | 96.55 | 96.55 | 96.55 | 100.0 | 20.0 (`n=10`) | **87.5** | 1.3711 | 6.324 |

- **Training Selection:** Epoch 1 selected by minimum validation loss (`train_loss=0.2059`, `validation_loss=0.1264`; vs. Epoch 2 val `0.1904`, Epoch 3 val `0.1991`).
- **Caveats:** `dora_test` (`n=80`) contains paraphrases of 13 underlying scenarios (`results/unified_v2` diagnostic); LoRA achieves `100.0%` safe no-tool on unsupported requests (`0` bogus calls executed) but emits parameter-asking responses (`80.0%`) rather than clean refusal (`20.0%`).

---

## 2. Threshold Decision & Validation Router Screening (`v6` Validation Splits)

Source: `results/router/threshold_decision_step2_v6.json`, `results/router/linear_head_experiment_v1/linear_head_cv_results_v1.json`

### A. Threshold Sensitivity & Paired Bootstrap Decision (Pre-Declared Default `0.30` Retained)
Decision rule: retain `0.30` unless an alternative threshold improves macro-F1 beyond the paired bootstrap 95% CI (`ci_low > 0`).

| Track | Validation Cohort | `th=0.20` Macro-F1 | `th=0.25` Macro-F1 | `th=0.30` Macro-F1 | Paired Diff `0.25 - 0.30` [95% CI] | Verdict |
|---|---|---:|---:|---:|---|---|
| `constructed_in_domain` | Val (`n=30`, 100% `human_verified`) | 0.4936 | 0.4899 | **0.4749** | `+0.0150` `[-0.0718, +0.1137]` | Not significant -> **Retain 0.30** |
| `clinc150` | Val (`n=133`, `13` human + `120` LLM) | 0.3091 | 0.3176 | **0.3243** | `-0.0067` `[-0.0135, -0.0013]` | Significant **drop** at `0.25` -> **Retain 0.30** |

- Limitation: The macro-F1 selection criterion was adopted after inspecting the initial threshold sweep (`threshold_decision_step2_v6.json`).

### B. Alternative Discriminative Router (Step 4: Frozen MiniLM + Linear Head `nn.Linear(384, 3)`)
Trained on `dora_train.jsonl` (`n=640`: `360` `DIRECT`, `200` `CONDITIONAL`, `80` `DECOMPOSE`) via `StratifiedGroupKFold(k=5)` (`248` cosine `>= 0.80` merged components across `n=803` items). Best validation config: `weight_decay=0.1`, `class_weight='uniform'`, `prob_threshold=0.0`.
- Validation Mean Track Macro-F1: `0.4132` (`constructed_in_domain`: `0.5021`; `clinc150`: `0.3243`) vs. MiniLM Prototype (`0.3996`). Adopted as **test-time alternative**.

---

## 3. Frozen Benchmark Test Evaluation (`v6_final` & `v7` Candidate Comparison)

Sources: `results/final_test_evaluation_v7_candidate/router_test_comparison.json` (`v7` candidate `v2 @ 0.40` vs baseline `v1 @ 0.30`) and `results/router/router_eval_test_v6_final.json` (`v6_final` reference baselines; `adjudicated_benchmark_v6.jsonl`, SHA-256 `7082d3ccc11e...`).

### Track A — `clinc150` Test (`n=274`: `264` `CONDITIONAL`, `8` `DIRECT`, `2` `DECOMPOSE`)
Reference-label tiers: `27` `human_verified`, `201` `llm_agreed`, `46` `llm_majority` (tie broken by `v1` draft).

| Router / Device | Accuracy [95% Boot CI] | Macro-F1 [95% Boot CI] | `DIRECT` F1 (`n=8`) | `CONDITIONAL` F1 (`n=264`) | `DECOMPOSE` F1 (`n=2`) | Mean Lat (ms) | P95 Lat (ms) |
|---|---|---|---|---|---|---:|---:|
| **Candidate `v2` (`th=0.40`, `v7`, CPU)** | **`0.9051`** `[0.8686, 0.9380]` | **`0.5385`** `[0.4029, 0.6557]` | **`0.4167`** | `0.9488` | **`0.2500`** | `2.332` | `2.832` |
| **Baseline `v1` (`th=0.30`, `v6`/`v7`, CPU)** | `0.9015` `[0.8650, 0.9343]` | `0.4664` `[0.3435, 0.5816]` | `0.2500` | `0.9492` | `0.2000` | `2.365` *(`v7`)* / `3.846` *(`v6`)* | `2.876` / `4.517` |
| Keyword-Only *(`v6_final`, CPU)* | `0.9307` `[0.8978, 0.9599]` | `0.5583` `[0.3749, 0.7046]` | `0.4615` | `0.9634` | `0.2500` | `0.003` | `0.005` |
| Linear Head v1 *(`v6_final`, CPU)* | `0.9161` `[0.8832, 0.9453]` | `0.3187` `[0.3127, 0.3240]` | `0.0000` | `0.9562` | `0.0000` | `4.124` | `4.516` |
| Qwen2.5-3B Zero-Shot *(`v6_final`, GPU, `5.94 GB`)* | `0.7336` `[0.6787, 0.7848]` | `0.3875` `[0.3132, 0.4651]` | `0.2424` | `0.8460` | `0.0741` | `70.744` | `89.713` |

### CLINC150 Test Stratified by Reference-Label Tier (`results/router/clinc_test_tier_audit_v6.json`)
| Subset | `n` | Composition | Keyword Acc / Macro-F1 | MiniLM Acc / Macro-F1 | LinearHead Acc / Macro-F1 | Qwen Zero-Shot Acc / Macro-F1 |
|---|---:|---|---|---|---|---|
| **All CLINC Test** | 274 | `264 C, 2 Dec, 8 Dir` | 93.07% / 0.5583 | 90.15% / 0.4664 | 91.61% / 0.3187 | 73.36% / 0.3875 |
| **`human_verified`** | 27 | `26 C, 1 Dir` | 96.30% / — (`0.4906` present-2) | 88.89% / 0.3137 (`0.4706` present-2) | 96.30% / 0.3270 (`0.4906` present-2) | 66.67% / 0.2667 |
| **`llm_agreed`** | 201 | `200 C, 1 Dec` | 96.02% / — (`0.6194` present-2) | 94.53% / 0.3795 (`0.5692` present-2) | 94.03% / — | 79.10% / — |
| **`llm_majority`** | 46 | `38 C, 1 Dec, 7 Dir` | 78.26% / — | 71.74% / 0.4756 | 78.26% / 0.2927 | 52.17% / 0.4073 |

### Track B — `constructed_in_domain` Test (`n=60`, 100% `human_verified`: `22` `DIRECT`, `20` `CONDITIONAL`, `18` `DECOMPOSE`)
| Router / Device | Accuracy [95% Boot CI] | Macro-F1 [95% Boot CI] | `DIRECT` F1 (`n=22`) | `CONDITIONAL` F1 (`n=20`) | `DECOMPOSE` F1 (`n=18`) | Mean Lat (ms) | P95 Lat (ms) |
|---|---|---|---|---|---|---:|---:|
| **Candidate `v2` (`th=0.40`, `v7`, CPU)** | `0.5667` `[0.4496, 0.6833]` | `0.5391` `[0.4063, 0.6516]` | `0.5333` | `0.3448` | **`0.7391`** | `1.419` | `3.052` |
| **Baseline `v1` (`th=0.30`, `v6`/`v7`, CPU)** | `0.5667` `[0.4500, 0.6833]` | `0.5481` `[0.4227, 0.6573]` | `0.5128` | `0.4516` | `0.6800` | `1.439` / `1.989` | `3.039` / `4.456` |
| Keyword-Only *(`v6_final`, CPU)* | `0.6333` `[0.5167, 0.7500]` | `0.6194` `[0.4997, 0.7357]` | `0.5000` | `0.6190` | `0.7391` | `0.002` | `0.004` |
| Linear Head v1 *(`v6_final`, CPU)* | `0.5833` `[0.4667, 0.7167]` | `0.5562` `[0.4274, 0.6774]` | `0.6316` | `0.6667` | `0.3704` | `4.211` | `5.124` |
| Qwen2.5-3B Zero-Shot *(`v6_final`, GPU, `5.94 GB`)* | `0.6167` `[0.5000, 0.7333]` | `0.5544` `[0.4314, 0.6682]` | `0.7083` | `0.2609` | `0.6939` | `71.094` | `92.267` |

- **Paired Bootstrap (`candidate - baseline`, `n_boot=2000`):** `+0.0721` Macro-F1 `[-0.0253, +0.1684]` on `clinc150` (NS); `-0.0090` `[-0.1272, +0.1045]` on `constructed_in_domain` (NS; `CONDITIONAL` recall `0.35 -> 0.25`). MiniLM CPU routing (`1.42–3.85 ms`) remains `18x–36x` faster than Qwen zero-shot GPU (`~71 ms`).

---

## 4. End-to-End Pipeline & Generalization Results (`v7` Candidate vs. Baseline, `short_circuit_conditional=True`)

Sources: `results/final_test_evaluation_v7_candidate/{pipeline_base50_comparison,generalization_45_comparison}.json` (plus historical `v3_shortcircuit` & `v2_th030` baseline runs preserved separately).

### A. Three-Condition Comparison on `base_eval_50` (`n=50`: 40 tool, 10 clarification)

| Condition | Router Acc (%) | Tool Sel (%) | Schema Valid (%) | Strict Tool Exec (%) | Safe No-Tool (%) | **Overall Strict Action Acc (%)** | Router Lat Mean (ms) | Exec Lat Mean (ms) | Total Lat Mean / Median / P95 (ms) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`full_dora_candidate_v2_th040` (`v7` Final)** | **68.0** | **87.5** | **82.5** | **67.5** | **100.0** | **`74.00`** | `3.402` | `1093.985` | **`1100.082` / `1120.803` / `1744.329`** | `6.325` |
| `full_dora_baseline_v1_th030` (`v7` / `v3`) | 48.0 | 67.5 | 62.5 | 50.0 | 100.0 | `60.00` | `3.183` | `883.993` | `889.314 / 1072.158 / 1748.937` | `6.325` |
| `baseline_a_generative_router` (`v7`) | 74.0 | 100.0 | 95.0 | 75.0 | 100.0 | **`80.00`** | `73.921` | `1215.289` | `1292.097 / 1208.204 / 1820.835` | `6.325` |
| `baseline_b_single_agent` (`v7`) | — | 100.0 | 95.0 | 75.0 | 100.0 | **`80.00`** | `0.000` | `1214.527` | `1217.350 / 1138.664 / 1728.283` | `6.325` |
| *Historical pre-short-circuit `full_dora` (`v2_th030`)* | *48.0* | *97.5* | *62.5* | *50.0* | *100.0* | *60.00* | *3.527* | *1252.886* | *1259.433 / 1164.090 / 1796.121* | *6.324* |

### B. Non-Templated `generalization_45` (`n=45`: 0% template overlap with `dora_train.jsonl`)

| Condition | Router Acc (%) | Tool Sel (%) | Exact Arg (%) | Schema Valid (%) | Strict Tool Exec (%) | Unsupported Clean Refusal (%) | Safe No-Tool (%) | **Overall Strict Action Acc (%)** | Total Lat Mean / Median / P95 (ms) | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`full_dora_candidate_v2_th040` (`v7` Final)** | **64.44** | `76.0` | `68.0` | `76.0` | `68.0` | **`100.0`** | **`95.0`** | **`80.00`** | **`1081.609` / `1144.563` / `2461.215`** | `6.325` |
| `full_dora_baseline_v1_th030` (`v7` / `v3`) | 53.33 | 64.0 | 56.0 | 64.0 | 56.0 | 90.0 | 95.0 | `71.11` | `1039.477 / 1144.644 / 2454.249` | `6.325` |
| `lora_single_agent` (`v7`) | — | **84.0** | **80.0** | **96.0** | **80.0** | 70.0 | 90.0 | **`80.00`** | `1552.169 / 1400.737 / 2313.673` | `6.325` |
| `base_qwen_single_agent` (`v7`) | — | 80.0 | 68.0 | 84.0 | 68.0 | 0.0 | 80.0 | `53.33` | `1139.943 / 1044.235 / 1915.500` | `11.896` |
| *Historical pre-short-circuit `full_dora` (`v2_th030`)* | *53.33* | *92.0* | *56.0* | *64.0* | *56.0* | *90.0* | *95.0* | *71.11* | *1704.374 / 1443.196 / 2933.492* | *6.324* |

- **Candidate `v2 @ 0.40` + Short-Circuit Summary:** Cutting executable false abstentions (`12/40 -> 4/40` on `base50`; `7/25 -> 4/25` on `gen45`) lifts strict accuracy to **`74.00%`** (`base50`) and **`80.00%`** (`gen45`, tying `lora_single_agent` with **`100.0%` unsupported clean refusal** vs `70.0%` and **`-30.3%` lower mean latency** `1081.6 vs 1552.2 ms`). *(Historical `v2_th030` vs `v3_shortcircuit` also remains preserved above.)*

---

## 5. Human Annotation Calibration Summary (`v6`)

Source: `reports/human_review_report_v6.md`, `results/router/human_review_analysis_v6.json` (`unsure` count = `0`)
- **In-Domain Human vs. Authored (`n=90`):** `86/90` (`95.56%`, 95% Wilson CI `[89.12%, 98.26%]`, Kappa `0.9333`). `4` disagreements logged; author's human label retained as final per pre-declared rule -> `32 DIRECT, 30 CONDITIONAL, 28 DECOMPOSE`.
- **CLINC150 Spot-Check (`n=40`):** Human vs. Adjudicated `v5` = `39/40` (`97.5%`, 95% Wilson CI `[87.12%, 99.56%]`, Kappa `0.6552`):
  - `llm_agreed` tier (`n=25`): `25/25` (`100.0%`, CI `[86.68%, 100.0%]`).
  - `llm_majority` tier (`n=15`, tie broken by non-independent `v1` draft): `14/15` (`93.33%`, CI `[70.18%, 98.81%]`).
- **Frozen Split Tiers (`adjudicated_benchmark_v6.jsonl`, `n=497`):**
  - `clinc150_validation` (`n=133`): `13` human, `97` agreed, `23` majority.
  - `clinc150_test` (`n=274`): `27` human, `201` agreed, `46` majority.
  - `constructed_in_domain_validation` (`n=30`) & `constructed_in_domain_test` (`n=60`): `100%` human-verified.
