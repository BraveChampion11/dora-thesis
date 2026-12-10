# DORA Controlled Router Architecture Experiment: Centroid Dilution Study

**Date:** 2026-12-10  
**Module:** `router/semantic_router_variants_v1.py` (`SHA-256: 5f39d3db93f0...60c098`)  
**Experiment Runner:** `scripts/run_router_architecture_experiment.py` (`seed = 42`, `n_boot = 2000`)  
**Saved Outputs:** `results/router/router_architecture_experiment_v1/` (`experiment_results.json`, `variant_comparison_th030.csv`, `threshold_sweep_validation.csv`, `predictions_validation.csv`, `run_metadata.json`)

**Integrity Constraints Enforced:**
- Canonical baseline `router/semantic_router.py` (`SHA-256: d15f74900e24...89a0e13`) is **completely unmodified**, and `v1_baseline` was verified to reproduce canonical `SemanticRouter` outputs `100%` (`243/243` validation queries, score diff `<= 1e-4`).
- `evaluation/router_benchmark/adjudicated_benchmark_v6.jsonl` (`SHA-256: 7082d3ccc11e...55a08`), frozen test splits, `benchmark_manifest.json`, and existing test results were **never read or modified** (`source_split == "validation"` strictly enforced).
- All experimental `DIRECT` / `CONDITIONAL` / `DECOMPOSE` labels, regex pre-checks (`DECOMPOSE_MARKERS`), and downstream execution safety gates remain unchanged.

---

## 1. Experimental Variants & Configurations

| Variant ID | `DIRECT` Scoring | `CONDITIONAL` Anchors / Scoring | `DECOMPOSE` Scoring | Motivation |
|---|---|---|---|---|
| **`v1_baseline`** | Single L2-normalized centroid (`39` anchors) | Original `10` domain-hedge anchors (single centroid) | Regex pre-check + `10`-anchor centroid | Canonical `SemanticRouter` baseline (`th = 0.30`). |
| **`v2_domain_subcentroids`** | `max` cosine across `5` L2-normalized domain sub-centroids (`calendar: 10`, `reminders: 6`, `tasks: 6`, `notes: 4`, `files: 13`) | Unchanged (`10` original anchors, centroid) | Unchanged | Pure 1-factor ablation isolating multi-domain `DIRECT` centroid dilution without altering any anchor text. |
| **`v3_max_anchor`** | `max` cosine over `39` anchors (1-NN) | `max` cosine over `10` original anchors | Regex pre-check + `max` over `10` anchors | Tests nearest-anchor retrieval vs. centroid averaging across all classes. |
| **`v4_neutral_conditional`** | Unchanged (`39`-anchor single centroid) | `10` domain-neutral policy anchors (`missing_info`, `ambiguous`, `unsupported_capability`, `non_action_or_query` with **zero DORA domain nouns**) | Unchanged | Tests whether removing domain words (`reminder`, `tasks`, `schedule`, `files`) from `CONDITIONAL_ANCHORS` eliminates false `CONDITIONAL` attraction. |
| **`v5_subcentroids_neutral_cond`** *(exploratory)* | `5` domain sub-centroids (`v2`) | `10` domain-neutral policy anchors (`v4`) | Unchanged | Tests simultaneous removal of `DIRECT` dilution and `CONDITIONAL` domain overlap. |

### Exact Validation Splits Evaluated (Reported Separately — Never Pooled)
1. **`constructed_in_domain_val`** (`n = 30`, `100% human_verified` from `adjudicated_benchmark_v6.jsonl`): `10 DIRECT`, `10 CONDITIONAL`, `10 DECOMPOSE`.
2. **`clinc150_val`** (`n = 133`, `13 human_verified + 100 llm_agreed + 20 llm_majority`): `1 DIRECT`, `132 CONDITIONAL`, `0 DECOMPOSE` (measures OOD abstention / inappropriate execution safety).
3. **`dora_synthetic_val`** (`n = 80`, from `training/datasets/dora_validation.jsonl`, `SHA-256: 08838ffc2298...3ff7cd0`): `42 DIRECT` (`tool_call`), `28 CONDITIONAL` (`18 clarification + 10 unsupported`), `10 DECOMPOSE` (`multi_tool`).

---

## 2. Controlled Results at Fixed Baseline Threshold (`0.30`)

### 2A. `constructed_in_domain_val` (`n = 30`: `10 DIRECT`, `10 CONDITIONAL`, `10 DECOMPOSE`)

| Variant (`th=0.30`) | Acc | Macro-F1 (`diff vs v1` [95% CI]) | `DIRECT` P / R / F1 | `CONDITIONAL` P / R / F1 | `DECOMPOSE` P / R / F1 | Confusion Matrix (`D / C / Dec`) | False Abst. (`exec`) | Inapp. Exec (`COND`) | Mean Lat CPU / GPU (ms) |
|---|---:|---|---|---|---|---|---:|---:|---|
| **`v1_baseline`** | `0.5000` | `0.4749` (ref) | `0.400 / 0.200 / 0.267` | `0.462 / 0.600 / 0.522` | `0.583 / 0.700 / 0.636` | `[2,5,3] [2,6,2] [1,2,7]` | `35.0%` (`7/20`) | `40.0%` (`4/10`) | `1.99` / `1.64` |
| **`v2_domain_subcentroids`** | **`0.6667`** | **`0.6667`** (`+0.1917` **`[0.0592, 0.3287]`**) | **`0.636 / 0.700 / 0.667`** | **`0.750 / 0.600 / 0.667`** | **`0.636 / 0.700 / 0.667`** | `[7,1,2] [2,6,2] [2,1,7]` | **`10.0%`** (`2/20`) | **`40.0%`** (`4/10`) | `2.18` / `1.35` |
| **`v3_max_anchor`** | `0.6333` | `0.6343` (`+0.1594` `[0.0397, 0.2945]`) | `0.600 / 0.600 / 0.600` | `0.750 / 0.600 / 0.667` | `0.583 / 0.700 / 0.636` | `[6,1,3] [2,6,2] [2,1,7]` | `10.0%` (`2/20`) | `40.0%` (`4/10`) | `2.77` / `1.34` |
| **`v4_neutral_conditional`** | `0.5333` | `0.5205` (`+0.0456` `[-0.0050, 0.1389]`) | `0.429 / 0.300 / 0.353` | `0.600 / 0.600 / 0.600` | `0.539 / 0.700 / 0.609` | `[3,3,4] [2,6,2] [2,1,7]` | `20.0%` (`4/20`) | `40.0%` (`4/10`) | `1.94` / `1.31` |
| **`v5_subcentroids_neutral_cond`** | `0.6667` | `0.6667` (`+0.1917` `[0.0592, 0.3287]`) | `0.636 / 0.700 / 0.667` | `0.750 / 0.600 / 0.667` | `0.636 / 0.700 / 0.667` | `[7,1,2] [2,6,2] [2,1,7]` | `10.0%` (`2/20`) | `40.0%` (`4/10`) | `2.73` / `1.31` |

### 2B. `clinc150_val` (`n = 133`: `1 DIRECT`, `132 CONDITIONAL`, `0 DECOMPOSE`)

| Variant (`th=0.30`) | Acc | Macro-F1 (`diff vs v1` [95% CI]) | `DIRECT` P / R / F1 (`n=1`) | `CONDITIONAL` P / R / F1 (`n=132`) | Confusion Matrix (`D / C / Dec`) | Inapp. Exec (`COND -> exec`) | Mean Lat CPU / GPU (ms) |
|---|---:|---|---|---|---|---:|---|
| **`v1_baseline`** | **`0.9474`** | `0.3243` (ref) | `0.000 / 0.000 / 0.000` | `0.992 / 0.955 / 0.973` | `[0,1,0] [1,126,5] [0,0,0]` | **`4.55%`** (`6/132`) | `2.51` / `1.77` |
| **`v2_domain_subcentroids`** | `0.8647` | `0.3534` (`+0.0291` `[-0.0237, 0.1248]`) | `0.071 / 1.000 / 0.133` | `1.000 / 0.864 / 0.927` | `[1,0,0] [13,114,5] [0,0,0]` | **`13.64%`** (`18/132`) | `2.52` / `1.75` |
| **`v3_max_anchor`** | `0.8346` | `0.3033` (`-0.0210` `[-0.0326, -0.0110]`) | `0.000 / 0.000 / 0.000` | `0.991 / 0.841 / 0.910` | `[0,1,0] [16,111,5] [0,0,0]` | **`15.91%`** (`21/132`) | `2.56` / `1.78` |
| **`v4_neutral_conditional`** | `0.9248` | **`0.4535`** (`+0.1292` `[-0.0095, 0.3280]`) | `0.250 / 1.000 / 0.400` | `1.000 / 0.924 / 0.961` | `[1,0,0] [3,122,7] [0,0,0]` | `7.58%` (`10/132`) | `2.52` / `1.76` |
| **`v5_subcentroids_neutral_cond`** | `0.8421` | `0.3416` (`+0.0172` `[-0.0289, 0.0992]`) | `0.059 / 1.000 / 0.111` | `1.000 / 0.841 / 0.914` | `[1,0,0] [16,111,5] [0,0,0]` | `15.91%` (`21/132`) | `2.61` / `1.77` |

### 2C. `dora_synthetic_val` (`n = 80`: `42 DIRECT`, `28 CONDITIONAL` [`18 clarify + 10 unsup`], `10 DECOMPOSE`)

| Variant (`th=0.30`) | Acc | Macro-F1 (`diff vs v1` [95% CI]) | `DIRECT` P / R / F1 | `CONDITIONAL` P / R / F1 | `DECOMPOSE` P / R / F1 | Confusion Matrix (`D / C / Dec`) | False Abst. (`exec`) | Inapp. Exec (`clarify / unsup`) | Mean Lat CPU / GPU (ms) |
|---|---:|---|---|---|---|---|---:|---:|---|
| **`v1_baseline`** | `0.5250` | `0.5348` (ref) | `0.727 / 0.381 / 0.500` | `0.471 / 0.571 / 0.516` | `0.417 / 1.000 / 0.588` | `[16,18,8] [6,16,6] [0,0,10]` | `34.62%` (`18/52`) | `42.86%` (`12/18` clar, **`0/10` unsup**) | `2.44` / `1.64` |
| **`v2_domain_subcentroids`** | **`0.6875`** | **`0.7271`** (`+0.1923` **`[0.0837, 0.3039]`**) | `0.660 / 0.833 / 0.737` | `0.588 / 0.357 / 0.444` | **`1.000 / 1.000 / 1.000`** | `[35,7,0] [18,10,0] [0,0,10]` | `13.46%` (`7/52`) | `64.29%` (`18/18` clar, **`0/10` unsup**) | `2.46` / `1.65` |
| **`v3_max_anchor`** | `0.6500` | `0.6051` (`+0.0703` `[-0.0321, 0.1690]`) | `0.762 / 0.762 / 0.762` | `0.909 / 0.357 / 0.513` | `0.370 / 1.000 / 0.541` | `[32,1,9] [10,10,8] [0,0,10]` | **`1.92%`** (`1/52`) | `64.29%` (`18/18` clar, **`0/10` unsup**) | `2.50` / `1.64` |
| **`v4_neutral_conditional`** | `0.5250` | `0.5144` (`-0.0204` `[-0.0940, 0.0548]`) | `0.710 / 0.524 / 0.603` | `0.455 / 0.357 / 0.400` | `0.370 / 1.000 / 0.541` | `[22,12,8] [9,10,9] [0,0,10]` | `23.08%` (`12/52`) | `64.29%` (`18/18` clar, **`0/10` unsup**) | `2.40` / `1.57` |
| **`v5_subcentroids_neutral_cond`** | `0.6875` | `0.7271` (`+0.1923` `[0.0837, 0.3039]`) | `0.660 / 0.833 / 0.737` | `0.588 / 0.357 / 0.444` | `1.000 / 1.000 / 1.000` | `[35,7,0] [18,10,0] [0,0,10]` | `13.46%` (`7/52`) | `64.29%` (`18/18` clar, **`0/10` unsup**) | `2.45` / `1.63` |

*(Key safety nuance on `dora_synthetic_val`: **ALL 5 variants achieved `0 / 10` (`0.0%`) inappropriate routing on `unsupported` requests.** The rise from `12/28` to `18/28` occurs strictly on `clarification` prompts missing arguments, which downstream Epoch-1 LoRA already handles at `100.0%` clarification rate without executing tools.)*

---

## 3. Validation-Only Threshold Recalibration (`0.20`–`0.55`)

Because specialized domain sub-centroids (`v2`/`v5`) and nearest anchors (`v3`) produce naturally higher cosine similarity maxima for valid requests than the diluted 39-anchor baseline mean, evaluating threshold `0.30` alone confounds architecture with score scale. Table 3 summarizes key validation operating points from `threshold_sweep_validation.csv`:

| Configuration | `constructed_in_domain_val` (`n=30`) Acc / Macro-F1 / `DirR` / `CondR` / `InappExec` | `clinc150_val` (`n=133`) Acc / Macro-F1 / `InappExec` (`COND->exec`) | `dora_synthetic_val` (`n=80`) Acc / Macro-F1 / `DirR` / `CondR` | Paired Diff vs `v1 (0.30)` (`in-domain` / `clinc` / `dora_val`) |
|---|---|---|---|---|
| **`v1_baseline` (`0.30`)** | `0.5000` / `0.4749` / `0.200` / `0.600` / `0.400` | `0.9474` / `0.3243` / **`4.55%`** (`6/132`) | `0.5250` / `0.5348` / `0.381` / `0.571` | Reference |
| **`v2_domain_subcentroids` (`0.30`)** | **`0.6667`** / **`0.6667`** / `0.700` / `0.600` / `0.400` | `0.8647` / `0.3534` / **`13.64%`** (`18/132`) | `0.6875` / `0.7271` / `0.833` / `0.357` | `+0.1917*` / `+0.0291` / `+0.1923*` |
| **`v2_domain_subcentroids` (`0.35`)** | **`0.6667`** / **`0.6667`** / **`0.700`** / `0.600` / `0.400` | `0.9098` / `0.3915` / `9.09%` (`12/132`) | `0.6250` / `0.6889` / `0.714` / `0.357` | **`+0.1917*`** (`[+0.059,+0.329]`) / `+0.0672` / **`+0.1541*`** |
| **`v2_domain_subcentroids` (`0.40`)** | `0.6333` / `0.6327` / `0.600` / `0.600` / `0.400` | **`0.9323`** / **`0.4327`** / **`6.82%`** (`9/132`) | `0.6250` / `0.6889` / `0.714` / `0.357` | `+0.1578` (`[-0.032,+0.321]`) / `+0.1084` / **`+0.1541*`** |
| **`v2_domain_subcentroids` (`0.45`)** | `0.5333` / `0.5222` / `0.300` / `0.600` / `0.400` | `0.9398` / `0.4562` / `6.06%` (`8/132`) | `0.6250` / `0.6889` / `0.714` / `0.357` | `+0.0473` / `+0.1319` / `+0.1541*` |
| **`v4_neutral_conditional` (`0.35`)** | `0.4667` / `0.4305` / `0.100` / `0.600` / `0.400` | `0.9398` / **`0.4896`** / `6.06%` (`8/132`) | `0.5125` / `0.5053` / `0.500` / `0.357` | `-0.0444` / `+0.1653` / `-0.0294` |

*\* Paired bootstrap 95% CI excludes zero (`p < 0.05`).*

---

## 4. Key Experimental Findings

1. **Centroid Dilution Confirmed as the Dominant Failure Mode (`v2_domain_subcentroids`):**
   Splitting the exact same `39` `DIRECT` anchors into `5` domain sub-centroids without changing any anchor text, threshold (`0.30`), or `CONDITIONAL` anchors increases `constructed_in_domain_val` `DIRECT` recall from `20.0%` to **`70.0%`** (`+50.0 pp`), reduces executable false abstention from `35.0%` to **`10.0%`**, and improves macro-F1 significantly from `0.4749` to **`0.6667`** (`+0.1917`, 95% CI `[0.0592, 0.3287]`) with **zero loss** on `CONDITIONAL` recall (`0.600`) or `DECOMPOSE` recall (`0.700`). Similarly on `dora_synthetic_val`, `DIRECT` recall jumps `38.1% -> 83.3%` and `DECOMPOSE` F1 rises from `0.588 -> 1.000` (because `DECOMPOSE` misclassifications from `DIRECT` collapse `8 -> 0`), with negligible latency impact (`2.18–2.52 ms` CPU vs `1.99–2.51 ms` baseline).
2. **Threshold `0.30` Is Too Low Once Sub-Centroids Remove Dilution:**
   At `th = 0.30`, `v2_domain_subcentroids` causes `clinc150_val` OOD inappropriate execution (`CONDITIONAL -> DIRECT/DECOMPOSE`) to triple (`4.55% -> 13.64%`, `6/132 -> 18/132`). Recalibrating ONLY the threshold on validation to **`0.40`** restores CLINC safety nearly to baseline (**`6.82%`** = `9/132`, only `+3` items over baseline `6/132`, accuracy `93.23%`, CLINC Macro-F1 `0.4327` vs `0.3243`) while keeping `constructed_in_domain_val` `DIRECT` recall at `60.0%` (`3x` baseline, Macro-F1 `0.6327`, zero `CONDITIONAL`/`DECOMPOSE` loss).
3. **`v3_max_anchor` (1-NN) Overfits Single Anchors:**
   Scoring via max single-anchor cosine significantly **degrades** `clinc150_val` at `0.30` (`0.3033` Macro-F1 vs `0.3243`, CI `[-0.0326, -0.0110]`; `15.91%` InappExec; misses the 1 CLINC `DIRECT` query), and collapses on `constructed_in_domain_val` (`0.5333`) before CLINC OOD leaks normalize (`0.45`).
4. **`v4_neutral_conditional` Helps CLINC Precision But Leaves `DIRECT` Dilution Unfixed:**
   Domain-neutral `CONDITIONAL` anchors boost `clinc150_val` Macro-F1 (`0.4535` at `0.30`; `0.4896` at `0.35`), proving domain-word overlap in `CONDITIONAL_ANCHORS` hurts `DIRECT` separation on sparse queries—**but** on `constructed_in_domain_val` (`0.5333` at `0.30`; `0.4305` at `0.35`), single-centroid dilution still suppresses valid `DIRECT` recall (`0.300` -> `0.100`). Interestingly, combining `v2 + v4` (`v5`) adds no validation benefit over `v2` alone while letting 3 additional CLINC OOD items pass at `th=0.30`.

---

## 5. Recommendation for Final Freeze & Test Evaluation

**Recommended Candidate Configuration:** **`v2_domain_subcentroids` with `threshold = 0.40`**  
*(5 domain-partitioned `DIRECT` sub-centroids over the exact existing 39 `DIRECT_ANCHORS`, unchanged `CONDITIONAL`/`DECOMPOSE` anchors & regex pre-check, confidence threshold `0.40`)*

**Rationale & Trade-Off Disclosure:**
1. **Fixes `DIRECT` Recall Without Changing Anchor Text or Safety Gate:** Increases `DIRECT` recall by `3x` on `constructed_in_domain_val` (`0.200 -> 0.600`, `0.6333` Acc, `0.6327` Macro-F1) and nearly `2x` on `dora_synthetic_val` (`0.381 -> 0.714`, `+0.1541` Macro-F1 significant CI `[0.0498, 0.2646]`, `DECOMPOSE` F1 `1.000`).
2. **Maintains Strict Non-Regression on `in-domain CONDITIONAL` & `DECOMPOSE`:** On `constructed_in_domain_val` (`n=30`), `CONDITIONAL` Recall (`0.600`), `DECOMPOSE` Recall (`0.700`), and `InappExec` (`0.400`) remain identical to `v1_baseline (0.30)`.
3. **Controls Out-of-Domain Pass-Through vs `th=0.30`/`0.35`:** At `th = 0.40`, `clinc150_val` OOD inappropriate execution stays bounded at `6.82%` (`9/132`, vs `4.55%` baseline and `13.64%` at `v2 @ 0.30`), while raising `clinc150_val` Macro-F1 from `0.3243 -> 0.4327`.
4. **CPU Latency Preserved:** Mean CPU latency remains **`~2.2–2.5 ms`** (`GPU ~1.35–1.75 ms`).
5. **Honest Caveat / Alternative Preservation:** On `constructed_in_domain_val` (`n=30`), `th = 0.40` yields a bootstrap 95% CI that narrowly crosses zero (`[-0.0322, +0.3210]`, whereas `th = 0.35` excludes zero `[+0.0592, +0.3287]` at `9.09%` CLINC OOD pass-through), and `dora_synthetic_val` missing-parameter clarification queries rely more on downstream LoRA clarification (`18/18` vs `12/18`, with `0/10` `unsupported` leaks). If strict thesis adherence prioritizes minimum OOD pass-through (`4.55%`) over `DIRECT` recall recovery, the unmodified **`v1_baseline` (`0.30`)** remains preserved untouched; otherwise **`v2_domain_subcentroids @ th=0.40`** is the single strongest, minimally modified candidate to freeze (updating `semantic_router` hash in a new manifest version) before running a single clean test & pipeline evaluation.
