# DORA — Consolidated Experimental Results

**Final Candidate Configuration (`v7`):** `ExperimentalSemanticRouter` (`v2_domain_subcentroids`, `5` domain sub-centroids over the exact `39` `DIRECT` anchors, `threshold = 0.40`)  
**Frozen Baseline Configuration (`v6`/`v3`):** `SemanticRouter` (`v1_baseline`, single `DIRECT` centroid, `threshold = 0.30`)  
**Benchmark Version:** `v6-frozen` (`497` total items; tracks and annotation tiers **never pooled** into one headline accuracy)

---

## 1. Router Benchmark (Frozen Test Split: Candidate `v2 @ 0.40` vs. Baseline `v1 @ 0.30`)

Sources: `results/final_test_evaluation_v7_candidate/router_test_comparison.json` (`v7` candidate vs baseline comparison) and `results/router/router_eval_test_v6_final.json` (`v6_final` non-MiniLM reference baselines).

### 1A. CLINC150 Track — Test Split (`n = 274`: `8 DIRECT`, `264 CONDITIONAL`, `2 DECOMPOSE`)
*Reference tiers inside `clinc150_test`: `27` `human_verified`, `201` `llm_agreed`, `46` `llm_majority` (tie broken by `v1` draft).*

| Router Configuration | Device | Accuracy (95% CI) | Macro-F1 (95% CI) | `DIRECT` F1 | `CONDITIONAL` F1 | `DECOMPOSE` F1 | Mean Latency (ms) | P95 Latency (ms) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Candidate `v2` (`th=0.40`, `v7`)** | CPU | **`90.51%`** `[86.86, 93.80]` | **`0.5385`** `[0.4029, 0.6557]` | **`0.4167`** | `0.9488` | **`0.2500`** | `2.332` | `2.832` | — |
| **Candidate `v2` (`th=0.40`, `v7`)** | GPU | `90.51%` `[86.86, 93.80]` | `0.5385` `[0.4029, 0.6557]` | `0.4167` | `0.9488` | `0.2500` | `1.717` | `2.118` | — |
| **Baseline `v1` (`th=0.30`, `v6`/`v7`)** | CPU | `90.15%` `[86.50, 93.43]` | `0.4664` `[0.3435, 0.5816]` | `0.2500` | `0.9492` | `0.2000` | `2.365` *(`v7`)* / `3.846` *(`v6`)* | `2.876` / `4.517` | — |
| Keyword-only *(historical `v6_final`)* | CPU | `93.07%` `[89.78, 95.99]` | `0.5583` `[0.3749, 0.7046]` | `0.4615` | `0.9634` | `0.2500` | `0.003` | `0.005` | — |
| LinearHead v1 *(`v6_final`)* | CPU | `91.61%` `[88.32, 94.53]` | `0.3187` `[0.3127, 0.3240]` | `0.0000` | `0.9562` | `0.0000` | `4.124` | `4.516` | — |
| Qwen2.5-3B Zero-Shot *(`v6_final`)* | GPU | `73.36%` `[67.87, 78.48]` | `0.3875` `[0.3132, 0.4651]` | `0.2424` | `0.8460` | `0.0741` | `70.744` | `89.713` | `5.940` |

### 1B. Constructed In-Domain Track — Test Split (`n = 60`: `22 DIRECT`, `20 CONDITIONAL`, `18 DECOMPOSE`)
*Reference tier: `60/60` (`100%`) `human_verified`.*

| Router Configuration | Device | Accuracy (95% CI) | Macro-F1 (95% CI) | `DIRECT` F1 | `CONDITIONAL` F1 | `DECOMPOSE` F1 | Mean Latency (ms) | P95 Latency (ms) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Candidate `v2` (`th=0.40`, `v7`)** | CPU | `56.67%` `[44.96, 68.33]` | `0.5391` `[0.4063, 0.6516]` | **`0.5333`** | `0.3448` | **`0.7391`** | `1.419` | `3.052` | — |
| **Candidate `v2` (`th=0.40`, `v7`)** | GPU | `56.67%` `[44.96, 68.33]` | `0.5391` `[0.4063, 0.6516]` | `0.5333` | `0.3448` | `0.7391` | `0.971` | `1.906` | — |
| **Baseline `v1` (`th=0.30`, `v6`/`v7`)** | CPU | `56.67%` `[45.00, 68.33]` | `0.5481` `[0.4227, 0.6573]` | `0.5128` | **`0.4516`** | `0.6800` | `1.439` *(`v7`)* / `1.989` *(`v6`)* | `3.039` / `4.456` | — |
| Keyword-only *(historical `v6_final`)* | CPU | `63.33%` `[51.67, 75.00]` | `0.6194` `[0.4997, 0.7357]` | `0.5000` | `0.6190` | `0.7391` | `0.002` | `0.004` | — |
| LinearHead v1 *(`v6_final`)* | CPU | `58.33%` `[46.67, 71.67]` | `0.5562` `[0.4274, 0.6774]` | `0.6316` | `0.6667` | `0.3704` | `4.211` | `5.124` | — |
| Qwen2.5-3B Zero-Shot *(`v6_final`)* | GPU | `61.67%` `[50.00, 73.33]` | `0.5544` `[0.4314, 0.6682]` | `0.7083` | `0.2609` | `0.6939` | `71.094` | `92.267` | `5.943` |

**Interpretation:** Candidate `v2_domain_subcentroids @ 0.40` increases `clinc150` `DIRECT` recall from `0.2500` to `0.6250` (`0.4664 -> 0.5385` Macro-F1) with minor `+2/264` OOD leak increase (`7.95% -> 8.71%`). On `constructed_in_domain` test (`n=60`), accuracy stays identical (`56.67%`, `+2` `DIRECT` offset by `-2` `CONDITIONAL` recall `0.35 -> 0.25`, `0.5481 -> 0.5391` Macro-F1). **Neither paired bootstrap Macro-F1 difference vs. `v1_baseline` (`+0.0721`, CI `[-0.0253, +0.1684]` CLINC; `-0.0090`, CI `[-0.1272, +0.1045]` in-domain) is statistically significant.** Meanwhile MiniLM CPU routing (`~1.4–3.85 ms`) remains `18x–36x` faster than Qwen Zero-Shot GPU (`~71 ms`, `5.94 GB`).

### 1C. CLINC150 Test Track Stratified by Reference-Label Tier
Source: `results/router/clinc_test_tier_audit_v6.json`, `reports/clinc_test_tier_audit_v6.md` (`scripts/audit_clinc_test_tiers.py`)

| Tier Subset | `n` | Class Counts | Keyword Acc / Macro-F1 | MiniLM (`0.30`) Acc / Macro-F1 | LinearHead v1 Acc / Macro-F1 | Qwen Zero-Shot Acc / Macro-F1 |
|---|---:|---|---|---|---|---|
| **All CLINC Test** | `274` | `264 C, 2 Dec, 8 Dir` | `93.07%` / `0.5583` | `90.15%` / `0.4664` | `91.61%` / `0.3187` | `73.36%` / `0.3875` |
| **`human_verified`** *(spot-check)* | `27` | `26 C, 1 Dir` | `96.30%` / `0.4906` *(2-cls)* | `88.89%` `[71.94, 96.15]` / `0.3137` (`0.4706` 2-cls) | `96.30%` / `0.3270` (`0.4906` 2-cls) | `66.67%` `[47.82, 81.36]` / `0.2667` |
| **`llm_agreed`** *(2-pass agree, `c>=0.8`)* | `201` | `200 C, 1 Dec` | `96.02%` / `0.6194` *(2-cls)* | `94.53%` `[90.47, 96.92]` / `0.3795` (`0.5692` 2-cls) | `94.03%` / `0.3231` *(2-cls)* | `79.10%` / `0.3156` *(2-cls)* |
| **`llm_majority`** *(tie broken by `v1`)* | `46` | `38 C, 1 Dec, 7 Dir` | `78.26%` / `0.5761` | `71.74%` `[57.45, 82.68]` / `0.4756` | `78.26%` / `0.2927` | `52.17%` / `0.4073` |

*(Small `human_verified` (`n=27`) and `llm_majority` (`n=46`) tiers contain only `1` and `8` non-`CONDITIONAL` examples respectively and carry wide intervals; `llm_majority` contains `7/8` of CLINC test `DIRECT` items and shows much higher cross-router disagreement.)*

---

## 2. Router Threshold Selection (Validation Split Only)

Sources: `results/router/threshold_decision_step2_v6.json`, `results/router/threshold_sensitivity_v6_validation.csv`

| Threshold | `constructed_in_domain` Val (`n=30`, `human_verified`) Acc / Macro-F1 | `clinc150` Val (`n=133`: `13` human, `120` LLM) Acc / Macro-F1 | Decision Check vs `0.30` (Paired Bootstrap `n_boot=2000`) |
|---:|---|---|---|
| `0.20` | `50.00%` / `0.4936` | `86.47%` / `0.3091` | In-domain `+0.0187` `[-0.1101, +0.1508]` (NS); CLINC **`-0.0152` `[-0.0250, -0.0068]`** (sig. worse) |
| `0.25` | `50.00%` / `0.4899` | `90.98%` / `0.3176` | In-domain `+0.0150` `[-0.0718, +0.1137]` (NS); CLINC **`-0.0067` `[-0.0135, -0.0013]`** (sig. worse) |
| **`0.30` (Retained)** | `50.00%` / `0.4749` | `94.74%` / `0.3243` | **Baseline reference** (`CLINC` human-only `n=13` sub: `100%` acc) |
| `0.35` | `46.67%` / `0.4298` | `94.74%` / `0.3243` | Lower in-domain F1 |
| `0.40` | `46.67%` / `0.3889` | `94.74%` / `0.3243` | Previous default (`-0.0860` F1 on in-domain vs `0.30`) |
| `0.45` | `46.67%` / `0.3889` | `94.74%` / `0.3243` | Plateau |
| `0.50` | `50.00%` / `0.4061` | `95.49%` / `0.3256` | Lower in-domain F1 |

**Selection Rationale & Caveats:** Step 2 (`threshold_decision_step2_v6.json`) retained `0.30` for the baseline `v1` single-centroid router. Subsequently, the controlled centroid-dilution study (`results/router/router_architecture_experiment_v1/`, validation ONLY) selected **`v2_domain_subcentroids` at `threshold = 0.40`**, which raised in-domain validation Macro-F1 `0.4749 -> 0.6327` (`DIRECT` recall `0.200 -> 0.600`) and CLINC validation Macro-F1 `0.3243 -> 0.4327` (`InappExec` kept at `6.82%` vs `13.64%` at `v2 @ 0.30`). **Disclosure:** The macro-F1 selection criterion was adopted after inspecting the initial draft sweep results.

---

## 3. End-to-End `base_eval_50` Pipeline Comparison (`n = 50`: `40 tool_call`, `10 clarify`)

Final `v7` Comparison (`short_circuit_conditional=True`): `results/final_test_evaluation_v7_candidate/pipeline_base50_comparison.json`  
Historical `v1` Baseline Runs *(preserved)*: `results/pipeline_base50_v3_shortcircuit/` (`th=0.30`, short-circuit), `results/pipeline_base50_v2_th030/` (`th=0.30`, pre-short-circuit), `results/pipeline_base50_v1/` (`th=0.40`, pre-short-circuit).

| Condition | Router / Threshold | Routing Acc | Tool Selection | Exact Args | Schema Valid | Sim Exec Success | Safe No-Tool | Overall Strict Acc | Mean Router / Total (ms) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full_dora_candidate_v2_th040` (`v7` Final)** | `v2` sub-centroids (`0.40`) | **`68.0%`** | **`87.5%`** | **`67.5%`** | **`82.5%`** | **`82.5%`** | `100.0%` | **`74.00%`** | `3.40` / **`1100.1`** | `6.325` |
| `full_dora_baseline_v1_th030` (`v7` / `v3`) | `v1` prototype (`0.30`) | `48.0%` | `67.5%` | `50.0%` | `62.5%` | `62.5%` | `100.0%` | `60.00%` | `3.18` / `889.3` | `6.325` |
| `full_dora` *(historical `v2_th030`, pre-short-circuit)* | `v1` (`0.30`) | `48.0%` | `97.5%` | `72.5%` | `92.5%` | `62.5%` | `100.0%` | `60.00%` | `3.53` / `1259.4` | `6.324` |
| `full_dora` *(historical `v1`, `th=0.40`, pre-short-circuit)* | `v1` (`0.40`) | `32.0%` | `97.5%` | `70.0%` | `90.0%` | `40.0%` | `100.0%` | `44.00%` | `5.03` / `1256.8` | `6.324` |
| `baseline_a_generative_router` (`v7`) | Qwen ZS | `74.0%` | `100.0%` | `75.0%` | `95.0%` | `95.0%` | `100.0%` | **`80.00%`** | `73.92` / `1292.1` | `6.325` |
| `baseline_b_single_agent` (`v7`) | — | — | `100.0%` | `75.0%` | `95.0%` | `95.0%` | `100.0%` | **`80.00%`** | `0.00` / `1217.4` | `6.325` |

**Short-Circuit & Candidate Impact:** Partitioning `DIRECT` into 5 domain sub-centroids (`v2 @ 0.40`) reduces false abstentions on `base_eval_50` from **`30.0%` (`12/40`) to `10.0%` (`4/40`)**, boosting overall strict accuracy **`+14.00 pp`** (`60.00% -> 74.00%`) while preserving `100.0%` safe no-tool handling and staying faster than both `baseline_b_single_agent` (`1100.1 vs 1217.4 ms`) and `baseline_a_generative_router` (`1292.1 ms`). Under `short_circuit_conditional=True`, `CONDITIONAL` predictions bypass `_run_executor()` (`proposed_actions=[]`, unchanged denominator `40`).

---

## 4. Non-Templated `generalization_45` Comparison (`n = 45`: `15 single`, `10 multi`, `10 clarify`, `10 unsupported`)

Final `v7` Comparison (`short_circuit_conditional=True`): `results/final_test_evaluation_v7_candidate/generalization_45_comparison.json`  
Historical `v1` Baseline Runs *(preserved)*: `results/generalization_v3_shortcircuit/`, `results/generalization_v2_th030/`, `results/generalization_v1/`.  
Zero template overlap vs `dora_train.jsonl`: verified in `evaluation/datasets/generalization_overlap_report.json` (`0` template prefixes, `0` exact overlaps, `max_4gram_jaccard=0.1429`, `max_minilm_cosine=0.8331`).

| Condition | Router / Threshold | Routing Acc | Tool Sel | Exact Args | Sim Exec | Clarify OK | Unsupported Clean | Safe No-Tool | Inapp. Exec | Overall Strict Acc | Mean Router / Total (ms) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full_dora_candidate_v2_th040` (`v7` Final)** | `v2` (`0.40`) | **`64.44%`** | `76.0%` | `68.0%` | `80.0%` | `90.0%` | **`100.0%`** | **`95.0%`** | `5.0%` | **`80.00%`** | `2.55` / **`1081.6`** | `6.325` |
| `full_dora_baseline_v1_th030` (`v7` / `v3`) | `v1` (`0.30`) | `53.33%` | `64.0%` | `56.0%` | `68.0%` | `90.0%` | `90.0%` | `95.0%` | `5.0%` | `71.11%` | `2.58` / `1039.5` | `6.325` |
| `full_dora` *(historical `v2_th030`, pre-short-circuit)* | `v1` (`0.30`) | `53.33%` | `92.0%` | `84.0%` | `68.0%` | `90.0%` | `90.0%` | `95.0%` | `5.0%` | `71.11%` | `3.02` / `1704.4` | `6.324` |
| `full_dora` *(historical `v1`, `th=0.40`, pre-short-circuit)* | `v1` (`0.40`) | `51.11%` | `92.0%` | `84.0%` | `44.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `64.44%` | `3.67` / `1674.9` | `6.324` |
| `lora_single_agent` (`v7`) | — | — | **`84.0%`** | **`80.0%`** | **`88.0%`** | `90.0%` | `70.0%` | `90.0%` | `10.0%` | **`80.00%`** | `0.00` / `1552.2` | `6.325` |
| `base_qwen_single_agent` (`v7`) | — | — | `80.0%` | `68.0%` | `72.0%` | `70.0%` | `0.0%` | `80.0%` | `20.0%` | `53.33%` | `0.00` / `1139.9` | `11.896` |

**Interpretation:** On non-templated queries, `full_dora_candidate_v2_th040` matches `lora_single_agent` in overall strict accuracy (**`80.00%` vs `80.00%`**) while reducing false abstentions (`28.0% -> 16.0%`), eliminating the sole baseline unsupported leak (`GEN_UNS_01` -> **`100.0%`** clean refusal vs `70.0%` LoRA single-agent and `0.0%` Base Qwen), maintaining `95.0%` safe no-tool handling, and running **`30.3%` faster end-to-end (`1081.6 ms` vs `1552.2 ms`)**.

---

## 5. Standalone Executor Evaluation (`unified_v2` Strict Scorer)

Source: `results/unified_v2/{base,lora}_qwen_{50,heldout}/*_metrics.json`

| Dataset | Model | Tool Sel | Req Args | Exact Args | Schema Valid | Clarify `?` | Unsupported Clean Refusal | Safe No-Tool | Overall Strict Acc | Avg Latency (s) | Peak VRAM (GB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_eval_50` (`n=50`) | Base Qwen2.5-3B | `97.5%` | `70.0%` | `65.0%` | `80.0%` | `80.0%` | — | `80.0%` | `68.0%` | `0.8553` | `6.034` |
| `base_eval_50` (`n=50`) | Epoch-1 LoRA | `100.0%` | `80.0%` | `75.0%` | `95.0%` | `100.0%` | — | `100.0%` | **`80.0%`** | `1.2187` | `6.324` |
| `dora_test` (`n=80`, 13 scenarios) | Base Qwen2.5-3B | `100.0%` | `84.48%` | `75.86%` | `91.38%` | `100.0%` | `0.0%` | `95.45%` | `70.0%` | `1.0324` | `6.035` |
| `dora_test` (`n=80`, 13 scenarios) | Epoch-1 LoRA | `100.0%` | `100.0%` | `96.55%` | `96.55%` | `100.0%` | **`20.0%`** *(80% bogus param)* | `100.0%` | **`87.5%`** | `1.3711` | `6.324` |

*(Superseded legacy numbers `94.0%` on `base_eval_50` and `97.5%` on `dora_test` used incompatible non-strict scoring and custom descriptions and must not be cited alongside `unified_v2`.)*

---

## 6. Human Annotation Reliability & Inter-Annotator Agreement (`v6`)

Sources: `results/router/human_review_analysis_v6.json`, `reports/human_review_report_v6.md`  
*Note: `0 / 130` human-reviewed rows carried `"unsure"` notes; `with_unsure` and `excluding_unsure` cohorts are identical.*

### 6A. In-Domain Human Review (`n = 90`: `32 DIRECT`, `30 CONDITIONAL`, `28 DECOMPOSE`)
- **Human vs. Authored Intended Labels:** `86/90` (`95.56%`, Wilson 95% CI `[89.12%, 98.26%]`), Cohen's kappa **`0.9333`**. `4` disagreements logged (`results/router/human_authored_disagreements_v6.csv`); human label retained as final.
- **Per-Class Human vs. Authored Agreement:**
  - `DIRECT` (`n=32` human, `30` authored): Recall wrt Authored `29/30` (`96.67%` `[83.33, 99.41]`), Precision wrt Authored `29/32` (`90.62%` `[75.78, 96.76]`), Jaccard `0.8788`, One-vs-Rest Kappa `0.9016`.
  - `CONDITIONAL` (`n=30` human, `30` authored): Recall `29/30` (`96.67%`), Precision `29/30` (`96.67%`), Jaccard `0.9355`, One-vs-Rest Kappa `0.9500`.
  - `DECOMPOSE` (`n=28` human, `30` authored): Recall `28/30` (`93.33%` `[78.68, 98.15]`), Precision `28/28` (`100.0%` `[87.94, 100.0]`), Jaccard `0.9333`, One-vs-Rest Kappa `0.9492`.

### 6B. Annotator Accuracy Against Human Labels (Per Track, Wilson 95% CIs)

| Track | Source / Annotator | `k / n` | Accuracy (Wilson 95% CI) | Cohen's Kappa | Notes |
|---|---|---:|---|---:|---|
| In-Domain (`n=90`) | Pass 1 (`Phi-3.5-mini` norm.) | `46/90` | `51.11%` `[40.95%, 61.18%]` | `0.2761` | Systematic `CONDITIONAL` over-prediction |
| In-Domain (`n=90`) | Pass 2 (`Mistral-7B` norm.) | `61/90` | `67.78%` `[57.57%, 76.53%]` | `0.5101` | Over-predicted `DIRECT` (`55/90`) |
| In-Domain (`n=90`) | `v1` Draft *(text-matched)* | `66/69` | `95.65%` `[87.98%, 98.51%]` | `0.9297` | Pipeline-authored (`21` rewritten in `v2`) |
| In-Domain (`n=90`) | Adjudicated `v5` *(all 90)* | `60/90` | `66.67%` `[56.42%, 75.55%]` | `0.5652` | `26` unresolved (`60/64 = 93.75%` assigned) |
| CLINC (`n=40`) | Pass 1 (`Phi-3.5-mini` norm.) | `39/40` | `97.50%` `[87.12%, 99.56%]` | `0.0000` | Constant `CONDITIONAL` on 40/40 |
| CLINC (`n=40`) | Pass 2 (`Mistral-7B` norm.) | `26/40` | `65.00%` `[49.51%, 77.87%]` | `0.0850` | `14` `CONDITIONAL` false positives |
| CLINC (`n=40`) | `v1` Draft | `39/40` | `97.50%` `[87.12%, 99.56%]` | `0.6552` | Used CLINC `original_label` intents |
| CLINC (`n=40`) | Adjudicated `v5` *(Overall)* | `39/40` | `97.50%` `[87.12%, 99.56%]` | `0.6552` | `1` mismatch (`human:CONDITIONAL` vs `adj:DIRECT`) |
| CLINC Tier (`n=25`) | Adjudicated `v5` — `llm_agreed` | `25/25` | **`100.0%`** `[86.68%, 100.0%]` | — | `0` mismatches |
| CLINC Tier (`n=15`) | Adjudicated `v5` — `llm_majority` | `14/15` | **`93.33%`** `[70.18%, 98.81%]` | — | Tie broken by `v1` draft (`1` mismatch) |

---

## 7. Step 4 Linear-Head CV Experiment Summary (`LinearHeadRouterV1`)

Source: `results/router/linear_head_experiment_v1/linear_head_cv_results_v1.json`

- **5-Fold Grouped CV (`803` items = `640` `dora_train` + `30` human in-domain val + `133` CLINC val):** `248` connected components (`19` cosine `>= 0.80` merges prevented fold leakage). Best config (`weight_decay=0.1`, `class_weight="uniform"`, `prob_threshold=0.0`):
  - `constructed_in_domain` val (`n=30`): OOF macro-F1 **`0.5021`** vs Prototype `0.4749` (`50.00%` acc each).
  - `clinc150` val (`n=133`): OOF macro-F1 **`0.3243`** vs Prototype `0.3243` (`94.74%` acc each).
  - **Frozen Test Outcome (Step 5):** Improved `constructed_in_domain` test (`0.5562` vs `0.5481` F1) while collapsing minority classes on `clinc150` test (`0.3187` macro-F1; `0/8 DIRECT`, `0/2 DECOMPOSE`). Retained strictly as a documented comparative baseline.
