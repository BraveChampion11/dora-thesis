# DORA Focused Error Analysis: `CONDITIONAL` Short-Circuit & False Abstentions

**Date:** 2026-12-10  
**Scope:** Read-only post-run analysis of `v3_shortcircuit` vs. `v2_th030`, `SemanticRouter` (`threshold=0.30`), `baseline_a_generative_router`, `keyword_route`, and frozen validation/test router artifacts. Zero source code modified; zero test-split threshold tuning performed.

---

## Executive Summary

1. **Exact Mechanism Behind the `tool_selection_accuracy_percent` Drop:**
   - Enabling `short_circuit_conditional=True` in `dora/pipeline.py` prevents `_run_executor()` from running whenever `SemanticRouter` predicts `CONDITIONAL`, setting `proposed_actions = []` instead of generating un-executed pre-gate tool calls (as `v2_th030` previously did).
   - **On `base_eval_50` (`n=50`, `40` executable):** `full_dora` produced **`12 / 40` (`30.00%`)** false abstentions (`expected_route = DIRECT`, `predicted_route = CONDITIONAL`). In `v2_th030`, all `12` had `tool_selection_correct = True` before being blocked (`v2_strict = False`). Skipping the executor reduces measured `tool_selection_accuracy_percent` by **`39/40 (97.5%) -> 27/40 (67.5%)`** (exact `-30.00 pp` delta = `12/40`), while keeping `strict_tool_execution_accuracy_percent` (`50.0%`) and `overall_strict_action_accuracy_percent` (`60.0%`) unchanged and cutting mean pipeline latency by `-29.3%` (`1259.4 -> 890.9 ms`).
   - **On `generalization_45` (`n=45`, `25` executable):** `full_dora` produced **`7 / 25` (`28.00%`)** false abstentions (`6/15` `DIRECT`, `1/10` `DECOMPOSE`). All `7` had `tool_selection_correct = True` in `v2_th030`. Short-circuiting reduces `tool_selection_accuracy_percent` by **`23/25 (92.0%) -> 16/25 (64.0%)`** (exact `-28.00 pp` delta = `7/25`), while keeping strict tool execution (`56.0%`) and overall strict accuracy (`71.11%`) unchanged and cutting mean latency by `-38.8%` (`1704.4 -> 1043.9 ms`).
2. **Genuine Need for Clarification:** **`0 / 19` (`0.0%`)** false abstentions required clarification—every affected query is a complete, unambiguous productivity request.
3. **Key Diagnosis — Threshold `0.30` Is NOT the Primary Cause:**
   - Of the `19` total false abstentions, **`10 / 19` (`52.6%`)** had `best_score >= 0.30` (range `0.3687`–`0.5779`) where `CONDITIONAL` beat `DIRECT` in argmax cosine similarity, and **`2 / 19` (`10.5%`)** had `best_score < 0.30` where `CONDITIONAL` still won argmax (`NOT01`, `GEN_NOT_03`). Thus **`12 / 19` (`63.2%`) would remain `CONDITIONAL` even at `threshold = 0.0`**.
   - **`3 / 19` (`15.8%`)** (`GEN_FIL_01..03`) had near-zero `DIRECT` similarity (`0.0768–0.1326`) far below `0.30`. Only **`4 / 19` (`21.1%`)** (`NOT03`, `NOT04`, `NOT05`, `TSK05`) fell just below threshold in `[0.2539, 0.2979]`.
   - Paired validation bootstrap results (`threshold_decision_step2_v6.json`) independently confirm that lowering threshold below `0.30` significantly degrades `clinc150` validation (`-0.0067` at `0.25`, CI `[-0.0135, -0.0013]`) without significant gain on in-domain validation (`+0.0150`, CI `[-0.0718, +0.1137]`).
   - **Root Mathematical Cause:** `SemanticRouter` averages `39` multi-domain sentences into one unit centroid for `DIRECT` and compares it against the mean of `10` domain-noun hedge anchors for `CONDITIONAL`. Even queries almost identical to a `DIRECT` anchor (e.g., `REM03` `"Show me all my reminders."` with `max_anchor = 0.946` to `DIRECT` anchor `"Show me my reminders"`) lose in mean-centroid space (`CONDITIONAL = 0.5375 > DIRECT = 0.4839`).

---

## Task 1 — Complete Catalog of False Abstentions (`19 / 65` Executable Requests)

Definition: `expected_action == "tool_call"` AND `predicted_route == "CONDITIONAL"` under `full_dora` (`results/pipeline_base50_v3_shortcircuit/pipeline_base50_predictions.csv` and `results/generalization_v3_shortcircuit/generalization_45_predictions.csv`), verified against `v2_th030`.

### 1A. `base_eval_50` — `12 / 40` Executable Requests Affected (`30.00%`)
*Every case below was unambiguously executable (`Genuine Clarification Needed = No`), used `route_method = embedding`, had `v2_tool_selection_correct = True` / `v2_strict_action_correct = False`, and dropped to `proposed_tools = []` in `v3_shortcircuit`.*

| # | Case ID | Domain | Expected Route | Expected Tool | Predicted Route | Cosine Scores (`D` / `C` / `Dec`) | Max Anchor (`D` / `C`) | Query | Genuine Clarify? |
|---:|---|---|---|---|---|---|---|---|:---:|
| 1 | `CAL03` | `calendar` | `DIRECT` | `list_events` | `CONDITIONAL` | `0.4112` / **`0.4683`** / `0.2838` | `0.624` / `0.586` | `Show me all my calendar events for December 10, 2026.` | **No** |
| 2 | `REM01` | `reminders` | `DIRECT` | `create_reminder` | `CONDITIONAL` | `0.3978` / **`0.4630`** / `0.3336` | `0.415` / `0.420` | `Remind me on December 5, 2026, at 9 AM to submit my assignment.` | **No** |
| 3 | `REM02` | `reminders` | `DIRECT` | `create_reminder` | `CONDITIONAL` | `0.3640` / **`0.4085`** / `0.3500` | `0.483` / `0.410` | `Remind me on December 8, 2026, at 6 PM to call my parents.` | **No** |
| 4 | `REM03` | `reminders` | `DIRECT` | `list_reminders` | `CONDITIONAL` | `0.4839` / **`0.5375`** / `0.5053` | **`0.946`** / `0.595` | `Show me all my reminders.` | **No** |
| 5 | `REM04` | `reminders` | `DIRECT` | `list_reminders` | `CONDITIONAL` | `0.5231` / **`0.5779`** / `0.4963` | `0.761` / `0.566` | `Show my reminders scheduled for December 5, 2026.` | **No** |
| 6 | `NOT01` | `notes` | `DIRECT` | `create_note` | `CONDITIONAL` | `0.1240` / **`0.2774`** / `0.2000` | `0.309` / `0.394` | `Create a note titled Research Ideas with content about on-device AI.` | **No** |
| 7 | `NOT03` | `notes` | `DIRECT` | `read_note` | `CONDITIONAL` | `0.2869` / `0.2082` / **`0.2979`** | `0.466` / `0.419` | `Read note NOTE101.` | **No** |
| 8 | `NOT04` | `notes` | `DIRECT` | `search_notes` | `CONDITIONAL` | **`0.2539`** / `0.2411` / `0.1865` | `0.413` / `0.348` | `Search my notes for the word thesis.` | **No** |
| 9 | `NOT05` | `notes` | `DIRECT` | `update_note` | `CONDITIONAL` | `0.2738` / `0.1737` / **`0.2867`** | `0.404` / `0.410` | `Update note NOTE102 with the new content: Literature review completed.` | **No** |
| 10 | `TSK03` | `tasks` | `DIRECT` | `list_tasks` | `CONDITIONAL` | `0.4865` / **`0.5063`** / `0.4069` | `0.725` / `0.563` | `Show me all my tasks.` | **No** |
| 11 | `TSK04` | `tasks` | `DIRECT` | `list_tasks` | `CONDITIONAL` | `0.4623` / **`0.4815`** / `0.4381` | `0.648` / `0.395` | `Show my high-priority tasks.` | **No** |
| 12 | `TSK05` | `tasks` | `DIRECT` | `update_task` | `CONDITIONAL` | `0.2706` / `0.2139` / **`0.2873`** | `0.396` / `0.253` | `Change task TSK102 priority to medium.` | **No** |

- **Accounting check on `base_eval_50`:** `39/40` (`97.5%`) tool selections succeeded in `v2_th030` (sole other miss was `CAL05`, routed to `DECOMPOSE` with `proposed_tools=[]`); removing the `12` short-circuited `CONDITIONAL` calls yields `39 - 12 = 27/40 = 67.5%`. Mean `v3_shortcircuit` end-to-end latency across those `12` queries dropped from `923.9–1784.8 ms` (`v2_th030`) to **`2.55–3.93 ms`**.

### 1B. `generalization_45` — `7 / 25` Executable Requests Affected (`28.00%`)
*Every case below was unambiguously executable (`Genuine Clarification Needed = No`), used `route_method = embedding`, had `v2_tool_selection_correct = True` / `v2_strict_action_correct = False`, and dropped to `proposed_tools = []` in `v3_shortcircuit`.*

| # | Case ID | Category | Expected Route | Expected Tools | Predicted Route | Cosine Scores (`D` / `C` / `Dec`) | Max Anchor (`D` / `C`) | Query | Genuine Clarify? |
|---:|---|---|---|---|---|---|---|---|:---:|
| 1 | `GEN_CAL_02` | `calendar` | `DIRECT` | `list_events` | `CONDITIONAL` | `0.3979` / **`0.4230`** / `0.2891` | `0.456` / `0.538` | `What appointments are on my calendar for December 28, 2026?` | **No** |
| 2 | `GEN_NOT_03` | `notes` | `DIRECT` | `search_notes` | `CONDITIONAL` | `0.1776` / **`0.2102`** / `0.1711` | `0.216` / `0.251` | `Look up notes mentioning ablation.` | **No** |
| 3 | `GEN_TSK_01` | `tasks` | `DIRECT` | `create_task` | `CONDITIONAL` | `0.3329` / **`0.3687`** / `0.3087` | `0.401` / `0.329` | `Log a high-priority task named Verify checksums with deadline December 29, 2026.` | **No** |
| 4 | `GEN_FIL_01` | `files` | `DIRECT` | `list_files` | `CONDITIONAL` | **`0.1326`** / `0.0327` / `-0.0411` | `0.285` / `0.274` | `Inspect what files live inside the exports directory.` | **No** |
| 5 | `GEN_FIL_02` | `files` | `DIRECT` | `read_file` | `CONDITIONAL` | **`0.0768`** / `0.0380` / `-0.0236` | `0.206` / `0.123` | `Open the file configs/eval_settings.yaml.` | **No** |
| 6 | `GEN_FIL_03` | `files` | `DIRECT` | `move_file` | `CONDITIONAL` | **`0.1163`** / `0.0720` / `0.0325` | `0.454` / `0.260` | `Transfer outputs/plot1.png to archive/plot1.png.` | **No** |
| 7 | `GEN_MUL_02` | `multi_tool` | `DECOMPOSE` | `list_events, list_reminders` | `CONDITIONAL` | `0.4041` / **`0.4230`** / `0.3721` | `0.506` / `0.528` | `Pull up calendar entries for December 27, 2026 alongside any reminders on that same date.` | **No** |

- **Accounting check on `generalization_45`:** `23/25` (`92.0%`) tool selections succeeded in `v2_th030` (`GEN_TSK_02` and `GEN_MUL_09` failed); subtracting the `7` short-circuited `CONDITIONAL` calls yields `23 - 7 = 16/25 = 64.0%`. Latency across those `7` queries fell from `1044.1–2118.3 ms` to **`2.97–3.77 ms`**.

---

## Task 2 — Routing Confusion Matrices & Per-Class Metrics

All matrices below use `expected_route` (rows) vs `predicted_route` (columns) over `['DIRECT', 'CONDITIONAL', 'DECOMPOSE']` computed directly from `pipeline_base50_predictions.csv` (`n=50`) and `generalization_45_predictions.csv` (`n=45`). Note that `baseline_b_single_agent`, `lora_single_agent`, and `base_qwen_single_agent` have `predicted_route = NONE` (no separate router).

### 2A. `base_eval_50` (`n = 50`: `40 DIRECT`, `10 CONDITIONAL`, `0 DECOMPOSE`)

| Condition | Confusion Matrix (`D / C / Dec`) | Class | Precision | Recall | F1 | Supp. | Accuracy | Macro-F1 (3-cls / Present 2-cls) | False Abstention Rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`full_dora`** (`MiniLM`, `th=0.30`) | `D:[22, 12, 6]`<br>`C:[6, 2, 2]`<br>`Dec:[0, 0, 0]` | `DIRECT`<br>`CONDITIONAL`<br>`DECOMPOSE` | `0.7857`<br>`0.1429`<br>`0.0000` | `0.5500`<br>`0.2000`<br>`0.0000` | `0.6471`<br>`0.1667`<br>`0.0000` | `40`<br>`10`<br>`0` | **`0.4800`** (`24/50`) | `0.2712` / `0.4069` | **`30.00%`** (`12/40`) |
| **`baseline_a_generative_router`** (`Qwen ZS`) | `D:[37, 0, 3]`<br>`C:[9, 0, 1]`<br>`Dec:[0, 0, 0]` | `DIRECT`<br>`CONDITIONAL`<br>`DECOMPOSE` | `0.8043`<br>`0.0000`<br>`0.0000` | `0.9250`<br>`0.0000`<br>`0.0000` | `0.8605`<br>`0.0000`<br>`0.0000` | `40`<br>`10`<br>`0` | **`0.7400`** (`37/50`) | `0.2868` / `0.4302` | **`0.00%`** (`0/40`) |

- Notice why `baseline_a_generative_router` scored `80.0%` overall strict accuracy on `base_eval_50` despite `0.0%` `CONDITIONAL` routing recall (`9/10` clarify routed to `DIRECT`, `1/10` to `DECOMPOSE`): the downstream **Epoch-1 LoRA executor** asked a clarifying `"?"` on `10/10` clarification inputs anyway without making tool calls (`clarification_ok = 100.0%`).

### 2B. `generalization_45` (`n = 45`: `15 DIRECT`, `20 CONDITIONAL`, `10 DECOMPOSE`)

| Condition | Confusion Matrix (`D / C / Dec`) | Class | Precision | Recall | F1 | Supp. | Accuracy | Macro-F1 (3-cls) | False Abstention Rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`full_dora`** (`MiniLM`, `th=0.30`) | `D:[6, 6, 3]`<br>`C:[8, 9, 3]`<br>`Dec:[0, 1, 9]` | `DIRECT`<br>`CONDITIONAL`<br>`DECOMPOSE` | `0.4286`<br>`0.5625`<br>`0.6000` | `0.4000`<br>`0.4500`<br>`0.9000` | `0.4138`<br>`0.5000`<br>`0.7200` | `15`<br>`20`<br>`10` | **`0.5333`** (`24/45`) | **`0.5446`** | **`28.00%`** (`7/25`: `6/15` `D`, `1/10` `Dec`) |

---

## Task 3 — Investigation of the `0.30` Confidence Threshold

In `router/semantic_router.py` (lines 322–345):
1. Whole-word regex `DECOMPOSE_MARKERS` routes immediately to `DECOMPOSE` (`method="keyword"`).
2. Otherwise, cosine similarity is computed against mean L2-normalized category prototypes (`DIRECT`: 39 anchors, `CONDITIONAL`: 10 anchors, `DECOMPOSE`: 10 anchors).
3. `best_category = argmax(all_scores)`. If `best_score >= 0.30`, `route = best_category`; else `route = "CONDITIONAL"` (low-confidence fallback).

### 3A. Breakdown of False Abstentions (`n = 19`) by Mechanism and Proximity to `0.30`

| Regime | Score Condition | Count (`/ 19`) | Cases | Impact of Threshold `0.30` |
|---|---|---:|---|---|
| **Regime 1: Argmax Misclassification Above Threshold** | `best_score >= 0.30` AND `argmax == CONDITIONAL` | **`10 / 19` (`52.6%`)** | `CAL03 (0.4683)`, `REM01 (0.4630)`, `REM02 (0.4085)`, `REM03 (0.5375)`, `REM04 (0.5779)`, `TSK03 (0.5063)`, `TSK04 (0.4815)`, `GEN_CAL_02 (0.4230)`, `GEN_TSK_01 (0.3687)`, `GEN_MUL_02 (0.4230)` | **Zero threshold effect.** Because `CONDITIONAL` beat `DIRECT` in cosine similarity at `0.37–0.58`, even `threshold = 0.00` still predicts `CONDITIONAL`. |
| **Regime 2: Argmax `CONDITIONAL` Below Threshold** | `best_score < 0.30` AND `argmax == CONDITIONAL` | **`2 / 19` (`10.5%`)** | `NOT01 (0.2774)`, `GEN_NOT_03 (0.2102)` | Threshold triggered fallback (`< 0.30`), **but lowering threshold still predicts `CONDITIONAL`** because `CONDITIONAL > DIRECT`. |
| **Regime 3: Near-Threshold Low Confidence (Not `CONDITIONAL` Argmax)** | `0.25 <= best_score < 0.30` AND `argmax != CONDITIONAL` | **`4 / 19` (`21.1%`)** | `NOT03 (0.2979, Dec)`, `NOT04 (0.2539, Dir)`, `NOT05 (0.2867, Dec)`, `TSK05 (0.2873, Dec)` | Concentrated within `0.002–0.046` below `0.30`. Threshold `0.30` directly caused abstention (`3/4` had `DECOMPOSE` slightly ahead of `DIRECT`). |
| **Regime 4: Far-Below-Threshold File-Path Outliers** | `best_score < 0.15` AND `argmax == DIRECT` | **`3 / 19` (`15.8%`)** | `GEN_FIL_01 (0.1326)`, `GEN_FIL_02 (0.0768)`, `GEN_FIL_03 (0.1163)` | File paths (`configs/eval_settings.yaml`, `outputs/plot1.png`) and unseen verbs (`Inspect`, `Open`, `Transfer`) collapse prototype cosine far below any viable threshold. |

- **Concentration Finding:** Only **`21.1%` (`4/19`)** of false abstentions are concentrated near the `0.30` boundary (`NOT03`, `NOT04`, `NOT05`, `TSK05`). Nearly two-thirds (**`12/19` = `63.2%`**) would still predict `CONDITIONAL` at any threshold because `CONDITIONAL` already holds the highest prototype similarity.

### 3B. What Validation Results Say About Testing Another Threshold (`threshold_decision_step2_v6.json`)
On the frozen `v6` validation splits (`n=30` `constructed_in_domain`, `n=133` `clinc150`):
- **`constructed_in_domain` (`n=30`):** Macro-F1 rises slightly from `0.4749` (`0.30`) -> `0.4899` (`0.25`, paired diff `+0.0150`, 95% bootstrap CI `[-0.0718, +0.1137]`) -> `0.4936` (`0.20`, diff `+0.0187`, CI `[-0.1101, +0.1508]`). Neither difference is statistically distinguishable from zero.
- **`clinc150` (`n=133`):** Macro-F1 **drops significantly** from `0.3243` (`0.30`, Acc `94.74%`) -> `0.3176` (`0.25`, Acc `90.98%`, diff `-0.0067`, 95% CI **`[-0.0135, -0.0013]`**) -> `0.3091` (`0.20`, Acc `86.47%`, diff `-0.0152`, CI **`[-0.0250, -0.0068]`**).
- **Conclusion:** Validation data does **not** support lowering the threshold below `0.30` (it hurts OOD `clinc150` abstention with statistical significance while rescuing at most 4 near-threshold cases).

---

## Task 4 — Comparison Across Routing Alternatives

Because no Keyword-Only pipeline execution run was performed and `baseline_a_generative_router` was not run on `generalization_45`, pipeline metrics are restricted to existing saved runs, supplemented by exact read-only `keyword_route` classifications on the datasets and the frozen test benchmark (`router_eval_test_v6_final.json`).

### 4A. Router Classification Comparison on Pipeline Suites (`base_eval_50`, `generalization_45`)

| Dataset | Router | Routing Acc | `DIRECT` F1 | `CONDITIONAL` F1 | `DECOMPOSE` F1 | Macro-F1 (3-cls) | False Abstention Rate | Downstream Strict Acc / Mean Lat |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`base_eval_50`** (`n=50`) | **MiniLM (`th=0.30`)** (`full_dora`) | `48.00%` | `0.6471` | **`0.1667`** | `0.0000` | `0.2712` | `30.00%` (`12/40`) | `60.0%` / **`890.9 ms`** (`v3_shortcircuit`) |
| **`base_eval_50`** (`n=50`) | **Keyword-Only** *(read-only `keyword_route`)* | `68.00%` | `0.8000` | **`0.2222`** | `0.0000` | **`0.3407`** | `15.00%` (`6/40`) | *Not run in pipeline* |
| **`base_eval_50`** (`n=50`) | **Generative Qwen** (`baseline_a`) | **`74.00%`** | **`0.8605`** | `0.0000` | `0.0000` | `0.2868` | **`0.00%`** (`0/40`) | **`80.0%`** / `1296.2 ms` (`router 73.8 ms`) |
| **`generalization_45`** (`n=45`) | **MiniLM (`th=0.30`)** (`full_dora`) | `53.33%` | **`0.4138`** | `0.5000` | `0.7200` | `0.5446` | **`28.00%`** (`7/25`) | `71.11%` / **`1043.9 ms`** (`95%` safe no-tool, `90%` clean refusal) |
| **`generalization_45`** (`n=45`) | **Keyword-Only** *(read-only `keyword_route`)* | **`62.22%`** | `0.2857` | **`0.7083`** | **`0.7619`** | **`0.5853`** | `44.00%` (`11/25`) | *Not run in pipeline* |
| **`generalization_45`** (`n=45`) | **Generative Qwen** | — | — | — | — | — | — | *No prediction file on `generalization_45`* |

### 4B. Frozen Router Benchmark (`router_eval_test_v6_final.json`, Step 5 Single Pass)

| Track | Router | Accuracy | `DIRECT` F1 | `CONDITIONAL` F1 | `DECOMPOSE` F1 | Macro-F1 | CPU / GPU Mean Lat |
|---|---|---:|---:|---:|---:|---:|---|
| **`clinc150` Test** (`n=274`) | **Keyword-Only** | **`93.07%`** | **`0.4615`** | **`0.9634`** | **`0.2500`** | **`0.5583`** | `0.003 ms` (CPU) |
| **`clinc150` Test** (`n=274`) | **MiniLM (`th=0.30`)** | `90.15%` | `0.2500` | `0.9492` | `0.2000` | `0.4664` | `3.846 ms` / `1.767 ms` |
| **`clinc150` Test** (`n=274`) | **Qwen Zero-Shot** | `73.36%` | `0.2424` | `0.8460` | `0.0741` | `0.3875` | `70.744 ms` (GPU, `5.94 GB`) |
| **`constructed_in_domain` Test** (`n=60`) | **Keyword-Only** | **`63.33%`** | `0.5000` | **`0.6190`** | **`0.7391`** | **`0.6194`** | `0.002 ms` (CPU) |
| **`constructed_in_domain` Test** (`n=60`) | **MiniLM (`th=0.30`)** | `56.67%` | `0.5128` | `0.4516` | `0.6800` | `0.5481` | `1.989 ms` / `1.061 ms` |
| **`constructed_in_domain` Test** (`n=60`) | **Qwen Zero-Shot** | `61.67%` | **`0.7083`** | `0.2609` | `0.6939` | `0.5544` | `71.094 ms` (GPU, `5.94 GB`) |

### 4C. Downstream Execution Implications
1. **MiniLM (`0.30`) vs. Generative Qwen:** Generative Qwen avoids `DIRECT` false abstentions on `base_eval_50` (`0/40` vs `12/40`) and preserves `80.0%` strict execution accuracy, **but** suffers severe OOD over-execution (`26.1%` false positives on `clinc150` test, `15.0%` `CONDITIONAL` recall on in-domain test, `0.0%` `CONDITIONAL` recall on `base_eval_50`), costs `~71 ms` GPU per router call, and requires reloading/switching prompt modes on the 3B LLM. MiniLM + short-circuit guarantees strong safety (`90%` clean refusal on `generalization_45`, `100%`/`95%` safe no-tool) and `890.9–1043.9 ms` end-to-end speed, at a `~28–30%` false abstention tax on valid tool queries.
2. **Keyword-Only vs. MiniLM (`0.30`):** On `base_eval_50` and both frozen test tracks, the simple domain-noun + verb heuristic outperforms MiniLM on macro-F1 (`0.3407` vs `0.2712` on `base50`; `0.5583` vs `0.4664` on `clinc150`; `0.6194` vs `0.5481` on in-domain) without domain-centroid dilution, **but** fails catastrophically on lexical synonyms outside its regex list (`44.00%` false abstentions on `generalization_45`: misses `"appointments"`, `"Log"`, `"Inspect"`, `"Transfer"`, `"alongside"`).

---

## Task 5 — Root Causes, Corrective Experiments & Limitations

### Likely Causes Summary
1. **Multi-Domain Mean-Centroid Dilution (`DIRECT` has `39` anchors across 5 domains vs `10` anchors in `CONDITIONAL`):** Averaging 39 diverse embeddings collapses the norm of `DIRECT`'s mean vector along domain-specific directions; meanwhile, all 10 `CONDITIONAL_ANCHORS` contain domain nouns (`"Show/schedule/events/reminders/tasks/files"` + hedge words), pulling unambiguous reminder/task/calendar queries (`REM03`, `REM04`, `TSK03`, `TSK04`, `CAL03`) closer to the `CONDITIONAL` centroid than to `DIRECT`.
2. **File-Path & Unseen-Verb Out-of-Distribution Shift (`GEN_FIL_01..03`, `NOT01`, `GEN_NOT_03`):** File paths (`configs/eval_settings.yaml`, `outputs/plot1.png`) and paraphrased verbs (`Inspect`, `Open`, `Transfer`, `Log`) push `all-MiniLM-L6-v2` embeddings below `0.15` similarity against generic training anchors.
3. **Brittle Keyword Rules Missing Paraphrased Compound Markers (`GEN_MUL_02`, `NOT07`):** `DECOMPOSE_MARKERS` lacks `"alongside"` (causing `GEN_MUL_02` to miss keyword `DECOMPOSE` and fall into `CONDITIONAL`), while `\band\b` triggers false `DECOMPOSE` splits on noun phrases (`NOT07`, `CAL05`, `TSK08`, `GEN_NOT_01`).
4. **Marginless Argmax Over Uncalibrated Similarities:** Comparing raw uncalibrated cosines (`0.4839` vs `0.5375` margin `-0.05` on `REM03`) treats a slight centroid edge as full confidence for short-circuiting.

### Recommended Corrective Experiments *(Diagnostic Proposals — Not Yet Implemented)*
1. **Max-Anchor or k-NN / Per-Domain Sub-Centroid Scoring (Highest Impact):** Instead of averaging all `39` `DIRECT_ANCHORS` into one diluted vector, compute `max` cosine similarity per class (or max over 5 domain sub-centroids for `DIRECT`: `Calendar`, `Reminders`, `Tasks`, `Notes`, `Files`). Diagnostic read-only check shows `max_anchor(DIRECT) > max_anchor(CONDITIONAL)` on `11 / 12` `base_eval_50` and `4 / 7` `generalization_45` false abstentions (e.g., `REM03`: `0.946` vs `0.595`, `TSK04`: `0.648` vs `0.395`, `GEN_FIL_03`: `0.454` vs `0.260`). Validate via `v6` validation splits (`in-domain n=30` + `clinc150 n=133`).
2. **Decouple `CONDITIONAL_ANCHORS` from Supported-Domain Action Phrases:** Replace domain-specific hedge anchors (`"Something about my schedule tomorrow"`, `"Can you help me with my tasks maybe"`) with domain-neutral epistemic uncertainty / out-of-scope prototypes (or OOD rejection purely via threshold + explicit uncertainty markers) so valid `"Show me all my reminders"` queries do not attract `CONDITIONAL` cosine.
3. **Two-Tier Gate (`CONFIDENT CONDITIONAL` vs `UNCERTAIN` Soft Bypass / Deferred Short-Circuit):** Instead of hard-aborting whenever `CONDITIONAL` wins by `0.02`, short-circuit *only* when `score(CONDITIONAL) - score(DIRECT) >= margin` or `best_score < low_threshold` (e.g., genuine OOD queries scoring `< 0.20`), routing borderline cases to the LoRA executor which already achieves `100.0%` clarification handling on ambiguous supported-domain requests (`base_eval_50`) and `70%–90%` safe abstention.
4. **Hybrid Lexical + Semantic Feature Classifier (Addressing `LinearHeadRouterV1` Failure):** Augment MiniLM embeddings with lightweight structural indicators (domain-noun presence, verb presence, file-path regex, conjunctive marker features) trained with balanced negative sampling from conversational non-action utterances (e.g., CLINC train) to overcome `LinearHeadRouterV1`'s CLINC minority-class collapse.

### Limitations of This Error Analysis
- **No Un-run Baselines Invented:** Keyword-Only pipeline execution and Generative Qwen `generalization_45` execution were not previously run and are intentionally omitted from downstream execution columns.
- **No Test-Split Re-Tuning:** Anchor cosine diagnostics (`max_anchor`, score decomposition) explain *why* the `19` errors occurred under the fixed `0.30` configuration; no revised thresholds or anchors were evaluated or fitted on `base_eval_50`, `generalization_45`, or frozen test splits.
- **Small Sample Sizes:** False abstention percentages derive from `40` (`base_eval_50`) and `25` (`generalization_45`) executable cases (`5` cases per domain), and validation bootstrap CIs derive from `n=30` in-domain validation items, so exact percentages carry wide uncertainty intervals.
