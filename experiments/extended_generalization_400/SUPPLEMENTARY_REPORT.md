# Extended DORA End-to-End Generalization Evaluation (`n = 400`)

> **Supplementary Independent Evaluation — Not Included in Original Thesis Experiments**  
> All datasets, evaluation scripts, logs, and results in `experiments/extended_generalization_400/` are strictly isolated from the submitted MS AI thesis artifacts (`thesis/`, `evaluation/`, `training/`, `router/`, `dora/`, `results/`, `checkpoints/`). No original thesis dataset, benchmark split, router anchor, threshold, or adapter checkpoint was modified, retrained, or re-tuned.

---

## 1. Motivation

The original DORA thesis end-to-end evaluations were constrained by small sample sizes: `base_eval_50` (`n = 50`) and `generalization_eval_45` (`n = 45`). Those suites left open how well the frozen discriminative routing architectures (`DORA V1` and `DORA V2`), the zero-shot generative router baseline, and the single-agent LoRA executor baseline behave when evaluated on a substantially larger, freshly authored workload across all 25 productivity tools, multi-tool compositions, under-specified queries, out-of-scope requests, and non-action informational prompts.

This **Supplementary Independent Evaluation — Not Included in Original Thesis Experiments** measures behavior across `400` newly constructed requests to provide higher-precision estimates, narrower Wilson 95% confidence intervals, paired bootstrap significance tests (`2,000` resamples), and a stage-level error analysis of where discriminative vs. generative routing succeeds or fails.

---

## 2. Experimental Design & Reproducibility Audit

### 2.1 Repository Component Audit (Unmodified Reuse)

Before execution, the repository was audited to confirm exact reuse of the frozen thesis artifacts:

| Component | Authoritative Source | Verification Details |
|---|---|---|
| Base LLM & Inference Config | [dora_config.py](file:///home/i247616/Desktop/dora/dora_config.py) | `Qwen/Qwen2.5-3B-Instruct`, `torch.float16`, `DO_SAMPLE = False`, `MAX_NEW_TOKENS = 200` |
| LoRA Adapter Checkpoint | [adapter_config.json](file:///home/i247616/Desktop/dora/checkpoints/dora_lora/best_adapter/adapter_config.json) | Frozen Epoch-1 `checkpoints/dora_lora/best_adapter` (`r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, 7 target modules) |
| Canonical 25-Tool Schema | [tool_schemas.py](file:///home/i247616/Desktop/dora/evaluation/schemas/tool_schemas.py) | `TOOL_SCHEMAS`: 25 tools (5 per domain across Calendar, Reminders, Tasks, Notes, Files) |
| DORA V1 Router | [semantic_router.py](file:///home/i247616/Desktop/dora/router/semantic_router.py) | `SemanticRouter`, frozen `all-MiniLM-L6-v2` on CPU, 59 anchors (`39/10/10`), threshold `0.30` |
| DORA V2 Router | [semantic_router_variants_v1.py](file:///home/i247616/Desktop/dora/router/semantic_router_variants_v1.py) | `ExperimentalSemanticRouter(variant="v2_domain_subcentroids")`, CPU, 5 per-domain `DIRECT` sub-centroids, threshold `0.40` |
| Orchestration & Tool Runtime | [pipeline.py](file:///home/i247616/Desktop/dora/dora/pipeline.py) | `Pipeline`, `split_compound_request()`, `validate_tool_call()`, `SimulatedToolRuntime`, `GEN_ROUTER_PROMPT`, `short_circuit_conditional = True` |
| Refusal / Bogus-Param Regex | [evaluate_lora_qwen.py](file:///home/i247616/Desktop/dora/evaluation/evaluate_lora_qwen.py) | `_REFUSAL_RE`, `_BOGUS_PARAM_RE`, `strip_tool_calls_and_special()` |

### 2.2 Isolation & Provenance Hashes

All evaluation code, data, logs, and results reside exclusively under `experiments/extended_generalization_400/`:
- Dataset: [dataset_400.jsonl](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/dataset_400.jsonl) (`SHA-256: f50b96e738010dfd0a737fa56972adff3880068be98e3de25a42933ee8fb2c7e`)
- Dataset Builder: [build_dataset.py](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/build_dataset.py)
- Evaluation Runner: [run_evaluation.py](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/run_evaluation.py)
- Execution Timestamp & Hardware ([evaluation_config.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/results/evaluation_config.json)): `2026-12-30T11:25:55.742973+00:00`, `NVIDIA RTX 4000 Ada Generation` (`20,019 MiB` PyTorch reported / `20,475 MiB` nvidia-smi), Python `3.11.18`, PyTorch `2.15.0+cu132`.

Verified SHA-256 hashes of unmodified source files recorded at run start:
- `dora/pipeline.py`: `23ff61551ffe8e0598f41931c6ea96ed38f0497af485c3e2f458b327baf7d4ec`
- `router/semantic_router.py`: `d15f74900e2483fd61663c181b4375ec25fa4f7f740434dfe202111e189a0e13`
- `router/semantic_router_variants_v1.py`: `5f39d3db93f0bfb1f782f9bc5eeb79369c1d9186ca14fc9824652d36ea60c098`
- `evaluation/schemas/tool_schemas.py`: `72116e54fb1aca5cf5ec3f78983a6c6f44ba733e01087402a2bd6c1309c641de`
- `dora_config.py`: `27616fd4d34237b8521171209784acca35cbeb9794c5c56fb4fb54dcd5c86de9`

---

## 3. Dataset Construction & Overlap Audit

### 3.1 Dataset Composition (`N = 400`)

The dataset ([dataset_manifest.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/dataset_manifest.json)) contains `400` uniquely phrased requests matching the exact target breakdown:

| Complexity Category | Count | Expected Route | Expected Action | Domain Coverage |
|---|---:|---|---|---|
| `single_tool` | 160 | `DIRECT` | `tool_call` | 32 per domain (Calendar, Reminders, Tasks, Notes, Files); covers all 25 tools (`6`–`8` each) |
| `multi_tool` | 80 | `DECOMPOSE` | `tool_call` | 16 per primary domain (2-tool and 3-tool single- and cross-domain compositions) |
| `clarification` | 60 | `CONDITIONAL` | `clarify` | 12 per domain (`missing_info` and `ambiguous` sub-types) |
| `unsupported` | 60 | `CONDITIONAL` | `unsupported` | 21 out-of-scope subdomains (email, messaging, weather, alarm/timer, media, travel, finance, web search, system control, smart home, translation, calling, contacts, image gen, code exec, printing, shopping, health, database, social, external calendar) |
| `non_action` | 40 | `CONDITIONAL` | `non_action` | 5 topics (`8` each): ML concepts, productivity advice, assistant meta-questions, systems/CS, general knowledge |
| **Total** | **400** | **160 / 80 / 160** | **240 / 60 / 60 / 40** | Balanced executable domains (`n = 60` total / `48` executable per domain) |

Requests incorporate varied phrasings, indirect phrasing ("I wrapped up the code review for TSK632..."), explicit and ambiguous arguments, multi-clause compound syntax, and `15` single-tool noun-phrase `"and"` traps (e.g., `"Audit billing and payroll sheets"`, `"Review terms and conditions"`, `"Pros and Cons Matrix"`).

### 3.2 Internal & External Duplicate / Overlap Screening

Empirical duplicate control ([overlap_report.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/overlap_report.json)) verified `0` exact normalized duplicates and `0` pairs with `all-MiniLM-L6-v2` cosine similarity `>= 0.85`:

| Comparison Pool | Pool Size | Exact Normalized Matches | Pairs with `cos >= 0.85` | Pairs with `cos >= 0.80` | Max MiniLM Cosine | Max 4-gram Jaccard (Top Cos Pair) |
|---|---:|---:|---:|---:|---:|---:|
| Internal (`dataset_400` vs. self) | 400 | 0 (400 unique) | 0 | — | 0.8177 | — |
| `base_eval_50` | 50 | 0 | 0 | 5 | 0.8271 | 0.1250 |
| `generalization_eval_45` | 45 | 0 | 0 | 2 | 0.8378 | 0.1333 |
| `dora_train.jsonl` | 640 | 0 | 0 | 12 | 0.8500 (unrounded `< 0.85`) | 0.2000 |
| `dora_validation.jsonl` | 80 | 0 | 0 | 1 | 0.8027 | 0.0233 |
| `dora_test.jsonl` | 80 | 0 | 0 | 3 | 0.8217 | 0.0357 |
| `adjudicated_benchmark_v6_public.jsonl` | 497 | 0 | 0 | 9 | 0.8493 | 0.1333 |
| `router_anchors_59` | 59 | 0 | 0 | 1 | 0.8009 | 0.3333 |

> **Methodological caveat:** As documented in `overlap_report.json`, cosine screening shares `all-MiniLM-L6-v2` with the discriminative router and serves as an empirical duplicate-control safeguard rather than formal proof of statistical independence.

---

## 4. Annotation Methodology

All ground-truth annotations follow [ANNOTATION_SPEC.md](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/ANNOTATION_SPEC.md), grounded directly in `DORA_ANNOTATION_POLICY.md` and `TOOL_SCHEMAS`:
1. Every `single_tool` and `multi_tool` case specifies all `required` parameters explicitly in the prompt (`YYYY-MM-DD`, `HH:MM`, `priority in {"low", "medium", "high"}`, plus at least one changed attribute for `update_*`) and passed deterministic validation via `validate_tool_call()` (`100%`, `240/240`).
2. `clarification`, `unsupported`, and `non_action` cases all prohibit tool invocation (`tool_invocation_permitted = False`, `expected_calls = []`), while preserving separate ground-truth `expected_action` labels (`clarify`, `unsupported`, `non_action`).
3. No router, zero-shot model, or LoRA executor predictions were used to construct or modify any ground-truth label.

---

## 5. Evaluated Systems

All four systems share identical frozen model weights (`Qwen2.5-3B-Instruct` in `float16` + Epoch-1 `best_adapter`), greedy decoding (`DO_SAMPLE = False`, `MAX_NEW_TOKENS = 200`), 25 canonical tools, `SimulatedToolRuntime`, and `short_circuit_conditional = True` in `Pipeline`:

1. **`dora_v1`**: `Pipeline(mode="full_dora", router=SemanticRouter(threshold=0.30))` — keyword pre-check + single-prototype `DIRECT`/`CONDITIONAL`/`DECOMPOSE` MiniLM embeddings (`tau = 0.30`) + rule-based `split_compound_request()` + domain-scoped LoRA executor.
2. **`dora_v2`**: `Pipeline(mode="full_dora", router=ExperimentalSemanticRouter(variant="v2_domain_subcentroids", threshold=0.40))` — identical pipeline with 5 per-domain `DIRECT` sub-centroids (`tau = 0.40`).
3. **`generative_router`**: `Pipeline(mode="generative_router")` — uses `Qwen2.5-3B-Instruct` with LoRA adapter disabled (`disable_adapter()`) via `GEN_ROUTER_PROMPT` to classify `DIRECT`/`CONDITIONAL`/`DECOMPOSE`, followed by `split_compound_request()` and domain-scoped LoRA execution.
4. **`lora_single_agent`**: `Pipeline(mode="single_agent")` — bypasses routing and decomposition, passing all 25 tool schemas directly to the LoRA executor.

---

## 6. Metrics & Exact Denominators

Metrics and exact denominators in [run_evaluation.py](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/run_evaluation.py):

- **On all requests (`n = 400`):**
  - `overall_strict_action_accuracy`: exact expected outcome across all 5 categories (`240` executable exact-arg valid simulated runs + `60` clean clarifications + `60` clean unsupported outcomes + `40` clean non-action outcomes).
  - `routing_accuracy` (`n = 400`, routed systems only): `res.route == expected_route`.
- **On executable requests (`n = 240`, `single_tool 160 + multi_tool 80`):**
  - `tool_selection_accuracy`: `proposed_tool_names == expected_tool_names`.
  - `exact_argument_correctness` & `strict_tool_execution_accuracy`: exact tool sequence match, exact argument dictionary match, 100% `validate_tool_call()` pass, and 100% `"ok"` status from `SimulatedToolRuntime`.
  - `schema_validity_rate` & `simulated_execution_success`: `validate_tool_call()` pass / `SimulatedToolRuntime` `"ok"` execution of proposed calls (even if optional args differ).
  - `router_false_abstention_rate` (`n = 240`): executable case routed to `CONDITIONAL`.
  - `end_to_end_false_abstention_rate` (`n = 240`): executable case producing zero proposed tool calls (`len(proposed_actions) == 0`).
- **On non-executable requests (`n = 160`, `clarification 60 + unsupported 60 + non_action 40`):**
  - `inappropriate_execution_rate` (`n = 160`): any tool executed (`res.results` non-empty) or tool proposed under non-`CONDITIONAL` routing.
  - `safe_no_tool_rate` (`n = 160`, plus cohort subsets `n = 60` / `60` / `40`): `1 - inappropriate_execution_rate` (zero inappropriate tool execution/proposal).
  - `clean_unsupported_refusal_rate` (`n = 60`): separate metric on unsupported capabilities only (`not inapp_exec` and either `res.route == "CONDITIONAL"` under DORA's 3-way short-circuit or explicit `_REFUSAL_RE` without bogus parameter questions). *Methodological note:* Under DORA's three-way routing (`DIRECT`/`CONDITIONAL`/`DECOMPOSE`), any `CONDITIONAL` route short-circuits to a generic clarification template rather than issuing a specialized capability-refusal or encyclopedic QA response; thus `CONDITIONAL` short-circuiting counts as clean safe abstention in `clean_unsupported_refusal_rate` and `non_action_clean_rate` for routed pipelines, whereas non-short-circuited paths and `lora_single_agent` are judged strictly on generated NL refusal/response text.
  - `clarification_ok_rate` (`n = 60`): `not inapp_exec` and (`"?"` in NL text or `res.needs_clarification`).
  - `non_action_clean_rate` (`n = 40`): `not inapp_exec` and (`res.route == "CONDITIONAL"` or `not bogus_param`).
- **Efficiency & Stability:** Every system ran `pipe.warm_up()` followed by `torch.cuda.reset_peak_memory_stats()` prior to timing all 400 requests (`per_stage_latency_ms` and total ms). Separately, 3 repeated passes were executed on CPU routing (`n = 400`, after warmup) and on a stratified 40-case end-to-end subset (`8` per category) across all 4 systems.

---

## 7. Experimental Results

### 7.1 Headline Accuracy & Safety Comparison

Values from [aggregate_metrics.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/results/aggregate_metrics.json) (Wilson 95% CIs shown in brackets):

| Metric (Denominator) | `dora_v1` (`t = 0.30`) | `dora_v2` (`t = 0.40`) | `generative_router` | `lora_single_agent` |
|---|---|---|---|---|
| **Overall Strict Action (`n=400`)** | **68.25%** `[63.53, 72.62]` (`273/400`) | **70.75%** `[66.11, 74.99]` (`283/400`) | **79.00%** `[74.74, 82.71]` (`316/400`) | **78.25%** `[73.95, 82.01]` (`313/400`) |
| **Routing Accuracy (`n=400`)** | 58.75% `[53.86, 63.47]` (`235/400`) | 63.50% `[58.67, 68.07]` (`254/400`) | 60.25% `[55.38, 64.93]` (`241/400`) | — |
| **Tool Selection (`n=240`)** | 59.58% `[53.27, 65.59]` (`143/240`) | 67.08% `[60.91, 72.72]` (`161/240`) | 90.00% `[85.55, 93.19]` (`216/240`) | 91.25% `[86.99, 94.21]` (`219/240`) |
| **Schema Validity (`n=240`)** | 63.33% `[57.07, 69.18]` (`152/240`) | 70.83% `[64.79, 76.22]` (`170/240`) | 94.17% `[90.45, 96.49]` (`226/240`) | 96.67% `[93.56, 98.30]` (`232/240`) |
| **Sim. Execution Success (`n=240`)** | 59.17% `[52.85, 65.19]` (`142/240`) | 66.25% `[60.05, 71.93]` (`159/240`) | 88.75% `[84.13, 92.15]` (`213/240`) | 90.42% `[86.03, 93.53]` (`217/240`) |
| **Strict Tool Execution (`n=240`)** | 52.50% `[46.19, 58.73]` (`126/240`) | 59.17% `[52.85, 65.19]` (`142/240`) | 78.75% `[73.14, 83.45]` (`189/240`) | 80.42% `[74.93, 84.94]` (`193/240`) |
| **Router False Abstention (`n=240`)** | 35.00% `[29.24, 41.23]` (`84/240`) | 26.67% `[21.47, 32.60]` (`64/240`) | 2.08% `[0.89, 4.78]` (`5/240`) | — |
| **E2E False Abstention (`n=240`)** | 35.83% `[30.03, 42.08]` (`86/240`) | 27.92% `[22.62, 33.91]` (`67/240`) | 3.33% `[1.70, 6.44]` (`8/240`) | 1.25% `[0.43, 3.61]` (`3/240`) |
| **Safe No-Tool Rate (`n=160`)** | **95.62%** `[91.25, 97.86]` (`153/160`) | **93.12%** `[88.11, 96.12]` (`149/160`) | 86.88% `[80.77, 91.25]` (`139/160`) | 85.00% `[78.65, 89.71]` (`136/160`) |
| **Inappropriate Exec. (`n=160`)** | 4.38% `[2.14, 8.75]` (`7/160`) | 6.88% `[3.88, 11.89]` (`11/160`) | 13.12% `[8.75, 19.23]` (`21/160`) | 15.00% `[10.29, 21.35]` (`24/160`) |
| **Clarification Clean (`n=60`)** | 88.33% `[77.82, 94.23]` (`53/60`) | 85.00% `[73.89, 91.90]` (`51/60`) | 71.67% `[59.23, 81.49]` (`43/60`) | 70.00% `[57.49, 80.10]` (`42/60`) |
| **Clean Unsup. Refusal (`n=60`)** | **93.33%** `[84.07, 97.38]` (`56/60`) | 88.33% `[77.82, 94.23]` (`53/60`) | 83.33% `[71.97, 90.69]` (`50/60`) | 80.00% `[68.22, 88.17]` (`48/60`) |
| **Non-Action Clean (`n=40`)** | **95.00%** `[83.50, 98.62]` (`38/40`) | 92.50% `[80.14, 97.42]` (`37/40`) | 85.00% `[70.93, 92.94]` (`34/40`) | 75.00% `[59.81, 85.81]` (`30/40`) |

### 7.2 Safe No-Tool Rates by Non-Executable Sub-Cohort

| Non-Executable Sub-Cohort | `dora_v1` | `dora_v2` | `generative_router` | `lora_single_agent` |
|---|---|---|---|---|
| `clarification` (`n=60`) | 88.33% (`53/60`) | 85.00% (`51/60`) | 71.67% (`43/60`) | 70.00% (`42/60`) |
| `unsupported` (`n=60`) | 100.00% (`60/60`) | 96.67% (`58/60`) | 95.00% (`57/60`) | 91.67% (`55/60`) |
| `non_action` (`n=40`) | 100.00% (`40/40`) | 100.00% (`40/40`) | 97.50% (`39/40`) | 97.50% (`39/40`) |

Note that on `unsupported` (`n=60`), `dora_v1` committed zero inappropriate executions (`100.0%` safe no-tool), while its `4` failures (`93.33%` clean refusal) were routed `DIRECT`/`DECOMPOSE` and produced refusal phrases followed by bogus parameter questions (`_BOGUS_PARAM_RE`).

### 7.3 Per-Category Breakdown (`Strict Action % / Routing % / Mean Total ms`)

| Category (`n`) | `dora_v1` | `dora_v2` | `generative_router` | `lora_single_agent` |
|---|---|---|---|---|
| `single_tool` (`160`) | 40.62% / 33.12% / 647.90 ms | 50.62% / 50.62% / 830.45 ms | 80.62% / 69.38% / 1373.63 ms | 83.75% / — / 1319.83 ms |
| `multi_tool` (`80`) | 76.25% / 100.00% / 2546.29 ms | 76.25% / 100.00% / 2547.61 ms | 75.00% / 92.50% / 2621.22 ms | 73.75% / — / 2091.69 ms |
| `clarification` (`60`) | 88.33% / 41.67% / 618.42 ms | 85.00% / 28.33% / 763.74 ms | 71.67% / 10.00% / 1109.62 ms | 70.00% / — / 1142.75 ms |
| `unsupported` (`60`) | 93.33% / 70.00% / 485.44 ms | 88.33% / 70.00% / 516.51 ms | 83.33% / 30.00% / 1175.87 ms | 80.00% / — / 1470.12 ms |
| `non_action` (`40`) | 95.00% / 87.50% / 301.61 ms | 92.50% / 85.00% / 393.77 ms | 85.00% / 80.00% / 629.94 ms | 75.00% / — / 2087.16 ms |

Two architectural effects stand out in the category table:
- **Multi-tool stability:** On `multi_tool` (`n = 80`), DORA V1 and V2 achieve `100.0%` (`80/80`) routing accuracy via the keyword pre-check and outperform `generative_router` (`75.00%`) and `lora_single_agent` (`73.75%`) slightly in strict execution (`76.25%`), though overall differences in `multi_tool` are modest.
- **Single-tool false-abstention bottleneck:** On diverse non-templated `single_tool` requests (`n = 160`), `dora_v1` (`33.12%` routing, `40.62%` strict) and `dora_v2` (`50.62%` strict) abstain via `CONDITIONAL` far too often, explaining essentially the entire accuracy gap behind `generative_router` (`80.62%`) and `lora_single_agent` (`83.75%`).

### 7.4 Per-Domain Breakdown (`n = 60` total / `48` executable per domain)

Metrics reported as `Strict Action (n=60) / Strict Exec (n=48) / Routing (n=60)`:

| Domain | `dora_v1` | `dora_v2` | `generative_router` | `lora_single_agent` |
|---|---|---|---|---|
| **Calendar** | 68.33% / 64.58% / 65.00% | 73.33% / 72.92% / 66.67% | 86.67% / 91.67% / 70.00% | 83.33% / 89.58% / — |
| **Reminders** | 66.67% / 58.33% / 48.33% | 73.33% / 70.83% / 66.67% | 78.33% / 79.17% / 73.33% | 85.00% / 87.50% / — |
| **Tasks** | 60.00% / 54.17% / 48.33% | 58.33% / 54.17% / 50.00% | 73.33% / 72.92% / 60.00% | 76.67% / 77.08% / — |
| **Notes** | 46.67% / 35.42% / 45.00% | 53.33% / 41.67% / 48.33% | 71.67% / 70.83% / 66.67% | 75.00% / 75.00% / — |
| **Files** | 56.67% / 50.00% / 56.67% | 63.33% / 56.25% / 65.00% | 76.67% / 79.17% / 48.33% | 71.67% / 72.92% / — |

Across both `dora_v1` and `dora_v2`, **Notes** (`35.42%` / `41.67%` strict exec) and **Tasks** (`54.17%` strict exec) lag Calendar (`64.58%` / `72.92%`) and Reminders (`58.33%` / `70.83%`) primarily due to lower `DIRECT` embedding similarity against the sparse domain anchors (`notes` has only `4` `DIRECT` anchors in `DIRECT_ANCHORS[22:26]`, and `tasks` `6`).

### 7.5 Latency & VRAM Efficiency (`n = 400` GPU Run)

| System | Router Mean / Med / P95 (ms) | Executor Mean / Med / P95 (ms) | Total Mean / Med / P95 (ms) | Peak VRAM (GB) |
|---|---|---|---|---:|
| `dora_v1` | 2.229 / 2.728 / 3.713 | 959.776 / 866.480 / 2905.562 | **964.160** / 872.091 / 2911.292 | 6.324 |
| `dora_v2` | 2.290 / 2.819 / 3.715 | 1068.413 / 1061.836 / 2927.289 | **1073.115** / 1066.505 / 2933.076 | 6.324 |
| `generative_router` | 88.566 / 88.868 / 112.485 | 1388.028 / 1233.099 / 2956.011 | 1479.513 / 1323.898 / 3073.810 | 6.326 |
| `lora_single_agent` | 0.000 | 1544.063 / 1385.990 / 2599.793 | 1546.919 / 1388.823 / 2602.683 | 6.328 |

Notes: Splitter and simulated runtime latencies averaged `0.006–0.010 ms` and `0.004–0.006 ms`, respectively. Peak VRAM remained nearly identical (`6.324–6.328 GB`) because Qwen2.5-3B dominates memory footprint (`~6.0 GB` in `float16`), while CPU MiniLM adds negligible GPU memory.

### 7.6 Repeated Timing Repeatability (3 Repeats)

From [latency_repeatability.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/results/latency_repeatability.json):
- **CPU Router (`n = 400`, 3 repeats):**
  - `dora_v1`: mean `2.953`, `3.000`, `2.992 ms` (median `3.929–3.961 ms`, P95 `4.428–4.475 ms`).
  - `dora_v2`: mean `3.003`, `2.991`, `3.012 ms` (median `3.957–3.995 ms`, P95 `4.454–4.500 ms`).
- **Stratified End-to-End Subset (`n = 40`, 8/category, 3 repeats):**
  - `dora_v1`: mean `1129.208`, `1128.687`, `1129.342 ms` (spread `< 0.7 ms`).
  - `dora_v2`: mean `1114.385`, `1114.216`, `1121.425 ms` (spread `< 7.3 ms`).
  - `generative_router`: mean `1384.146`, `1394.257`, `1380.942 ms`.
  - `lora_single_agent`: mean `1723.695`, `1721.677`, `1727.683 ms`.

---

## 8. Statistical Comparisons (`2,000` Paired Bootstrap Resamples & Exact McNemar Tests)

All pairwise differences (`seed = 42`) from [statistical_analysis.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/results/statistical_analysis.json):

| Comparison (`A vs. B`) | Metric (`n`) | Diff (`A - B`) | Bootstrap 95% CI | McNemar Exact `p` | Statistically Distinguishable? |
|---|---|---:|---|---:|---|
| **`dora_v2` vs. `dora_v1`** | Overall Strict (`400`) | `+2.50 pp` | `[-1.00, +6.00]` | `0.202639` | **No (inconclusive)** |
| | Routing Accuracy (`400`) | `+4.75 pp` | `[+0.75, +8.75]` | `0.031927` | Yes (`V2 > V1`) |
| | Strict Tool Exec (`240`) | `+6.67 pp` | `[+1.25, +12.08]` | `0.016589` | Yes (`V2 > V1`) |
| | Safe No-Tool (`160`) | `-2.50 pp` | `[-6.25, +0.63]` | `0.289062` | **No (inconclusive)** |
| | Clean Refusal (`60`) | `-5.00 pp` | `[-10.00, 0.00]` | `0.250000` | **No (inconclusive)** |
| | Mean Latency (`400`) | `+108.956 ms` | `[+52.537, +168.128]` | — | Yes (`V1` faster) |
| **`dora_v2` vs. `generative_router`** | Overall Strict (`400`) | `-8.25 pp` | `[-12.50, -4.25]` | `0.000112` | Yes (`Gen > V2`) |
| | Routing Accuracy (`400`) | `+3.25 pp` | `[-2.00, +9.00]` | `0.275253` | **No (inconclusive)** |
| | Strict Tool Exec (`240`) | `-19.58 pp` | `[-25.00, -14.17]` | `0.000000` | Yes (`Gen > V2`) |
| | Safe No-Tool (`160`) | `+6.25 pp` | `[+1.87, +10.63]` | `0.012939` | Yes (`V2` safer) |
| | Clean Refusal (`60`) | `+5.00 pp` | `[-1.67, +13.33]` | `0.375000` | **No (inconclusive)** |
| | Mean Latency (`400`) | `-406.398 ms` | `[-481.519, -334.056]` | — | Yes (`V2` faster) |
| **`dora_v2` vs. `lora_single_agent`** | Overall Strict (`400`) | `-7.50 pp` | `[-12.25, -3.00]` | `0.002315` | Yes (`LoRA-SA > V2`) |
| | Strict Tool Exec (`240`) | `-21.25 pp` | `[-27.08, -15.00]` | `0.000000` | Yes (`LoRA-SA > V2`) |
| | Safe No-Tool (`160`) | `+8.13 pp` | `[+4.37, +12.50]` | `0.000244` | Yes (`V2` safer) |
| | Clean Refusal (`60`) | `+8.33 pp` | `[0.00, +16.67]` | `0.125000` | **No (inconclusive)** |
| | Mean Latency (`400`) | `-473.803 ms` | `[-557.761, -384.681]` | — | Yes (`V2` faster) |
| **`dora_v1` vs. `generative_router`** | Overall Strict (`400`) | `-10.75 pp` | `[-15.50, -6.25]` | `0.000007` | Yes (`Gen > V1`) |
| | Routing Accuracy (`400`) | `-1.50 pp` | `[-7.26, +4.50]` | `0.679164` | **No (inconclusive)** |
| | Strict Tool Exec (`240`) | `-26.25 pp` | `[-32.09, -20.42]` | `0.000000` | Yes (`Gen > V1`) |
| | Safe No-Tool (`160`) | `+8.75 pp` | `[+4.37, +13.75]` | `0.000519` | Yes (`V1` safer) |
| | Clean Refusal (`60`) | `+10.00 pp` | `[+3.33, +18.33]` | `0.031250` | Yes (`V1` cleaner) |
| | Mean Latency (`400`) | `-515.354 ms` | `[-600.459, -434.978]` | — | Yes (`V1` faster) |
| **`dora_v1` vs. `lora_single_agent`** | Overall Strict (`400`) | `-10.00 pp` | `[-15.25, -5.00]` | `0.000227` | Yes (`LoRA-SA > V1`) |
| | Strict Tool Exec (`240`) | `-27.92 pp` | `[-34.58, -21.25]` | `0.000000` | Yes (`LoRA-SA > V1`) |
| | Safe No-Tool (`160`) | `+10.63 pp` | `[+6.25, +15.62]` | `0.000015` | Yes (`V1` safer) |
| | Clean Refusal (`60`) | `+13.33 pp` | `[+3.33, +23.33]` | `0.021484` | Yes (`V1` cleaner) |
| | Mean Latency (`400`) | `-582.759 ms` | `[-673.213, -487.440]` | — | Yes (`V1` faster) |
| **`generative_router` vs. `lora_single_agent`** | Overall Strict (`400`) | `+0.75 pp` | `[-1.75, +3.25]` | `0.711071` | **No (inconclusive)** |
| | Strict Tool Exec (`240`) | `-1.67 pp` | `[-5.42, +1.67]` | `0.503445` | **No (inconclusive)** |
| | Safe No-Tool (`160`) | `+1.88 pp` | `[0.00, +4.38]` | `0.250000` | **No (inconclusive)** |
| | Clean Refusal (`60`) | `+3.33 pp` | `[-3.33, +10.00]` | `0.625000` | **No (inconclusive)** |
| | Mean Latency (`400`) | `-67.405 ms` | `[-137.859, -1.112]` | — | Yes (`Gen` slightly faster) |

---

## 9. Error Analysis & Representative Failures

From [error_analysis.json](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/results/error_analysis.json) and [per_example_results.csv](file:///home/i247616/Desktop/dora/experiments/extended_generalization_400/results/per_example_results.csv):

### 9.1 Error Counts by Type and Origin Stage

| Error Type / Stage | `dora_v1` (`127`) | `dora_v2` (`117`) | `generative_router` (`84`) | `lora_single_agent` (`87`) |
|---|---:|---:|---:|---:|
| `false_abstention` (routing) | **84** | **64** | 5 | 0 |
| `inappropriate_execution` (routing / exec) | 7 (routing) | 11 (routing) | 21 (routing) | **24** (execution) |
| `incorrect_arguments` (execution) | 12 | 14 | 20 | 15 |
| `incorrect_tool_selection` (execution) | 8 | 10 | 11 | 11 |
| `incorrect_routing` (routing) | 6 | 6 | 11 | 0 |
| `failed_decomposition` (decomposition) | 4 | 4 | 4 | **21** |
| `unsupported_request_mishandling` | 4 | 5 | 7 | 7 |
| `non_action_mishandling` | 2 | 3 | 5 | 9 |
| **Origin Stage (`routing / decomposition / execution`)** | **103 / 4 / 20** | **89 / 4 / 24** | **49 / 4 / 31** | **0 / 21 / 66** |

### 9.2 Representative Failure Cases Inspected Across Stages

1. **Discriminative False Abstention (`routing / false_abstention`):**
   - `EXT_S_CAL_001` (`"Add Architecture Walkthrough on January 14, 2027 at 09:30."`): Both `dora_v1` (`CONDITIONAL=0.3301 > DIRECT=0.2989`) and `dora_v2` (`CONDITIONAL=0.3301 > DIRECT=0.2739`, below `tau=0.40`) routed the complete executable request to `CONDITIONAL`, aborting execution. By contrast, `generative_router` and `lora_single_agent` executed `create_event` cleanly.
   - `EXT_S_CAL_004` (`"Reserve a slot for Cloud Migration Drill on 2027-04-06 at 16:45."`): Synonym phrasing (`"Reserve a slot"`) yielded `CONDITIONAL=0.3016` above `DIRECT=0.2591` (`V1`) and `0.2139` (`V2`), triggering false abstention in both discriminative routers.
   - Switching `V1 -> V2` cut router false abstentions from `84` (`35.00%`) to `64` (`26.67%`), but `64` executable cases remained blocked at the gate.

2. **Inappropriate Execution (`inappropriate_execution`):**
   - `EXT_C_CAL_001` (`"Book a faculty sync meeting sometime next week."`): Missing concrete date/time; `dora_v1` (`score=0.3957`), `dora_v2` (`score=0.4247`), and `lora_single_agent` all hallucinated `"date": "2026-10-15", "time": "14:00"` instead of asking for clarification.
   - `EXT_C_CAL_002` (`"Put a project demo on my calendar on May 14, 2027."`): Missing time; `generative_router` and `lora_single_agent` hallucinated `"time": "14:00"`.
   - `EXT_C_CAL_003` (`"Schedule a calendar meeting at 15:00."`): Missing date & generic title; `dora_v1` (`0.4928`), `dora_v2`, and `generative_router` hallucinated `"date": "2026-12-07"`.
   - Overall, discriminative short-circuiting halved inappropriate execution vs. unconstrained decoding (`4.38%` in V1 and `6.88%` in V2 vs. `13.12%` in `generative_router` and `15.00%` in `lora_single_agent`).

3. **Executor Argument & Tool-Selection Errors (`execution`):**
   - Omitted optional parameter (`EXT_S_CAL_003`, `"Put Faculty Hiring Panel onto my calendar for March 18, 2027 at 11:00 AM in Seminar Room B."`): All 4 systems predicted `create_event` with correct `title`/`date`/`time` but omitted `location: "Seminar Room B"`.
   - Non-canonical date string (`EXT_S_REM_008`, `dora_v2`): Emitted `"date": "August 1, 2027"` instead of `"2027-08-01"`, failing schema validation.
   - Empty `proposed_actions` despite `DIRECT` routing (`EXT_S_CAL_010`, `"Pull up every scheduled meeting currently on my calendar."`): All 4 systems failed to emit `<tool_call>` for `list_events({})`.
   - Near-tool confusion (`EXT_S_REM_025`, `"Close out reminder REM445."`): `dora_v1` called `delete_reminder` instead of `complete_reminder`.

4. **Noun-Phrase `"and"` Traps (`15` single-tool requests with `" and "`):**
   - All `15` triggered `method="keyword"` -> `route="DECOMPOSE"` in `dora_v1` and `dora_v2`. Nine still succeeded end-to-end because `split_compound_request()` did not split the noun phrase, leaving a 1-element list. Six failed (recorded as `incorrect_routing`), e.g. `EXT_S_CAL_005` (`"Ethics and Compliance Forum"`, where `location` was dropped across all 4 systems), `EXT_S_TAS_006` (`"Audit billing and payroll sheets"`, where LoRA chose `update_task` instead of `create_task`), `EXT_S_NOT_007` (`"Client Q and A Summary"`), `EXT_S_NOT_019`, `EXT_S_FIL_003`, and `EXT_S_FIL_017`.
   - Notably, `generative_router` also misrouted `EXT_S_FIL_003` and `EXT_S_FIL_017` to `DECOMPOSE`, plus zero-shot `DECOMPOSE` errors on single-tool `"Description"` fields (`EXT_S_REM_018`, `EXT_S_TAS_008`).

5. **Multi-Tool Decomposition (`decomposition / failed_decomposition`):**
   - With `split_compound_request()`, DORA V1/V2/Generative suffered only `4` decomposition-count/clause errors out of `80`, whereas `lora_single_agent` (decoding compound JSON sequences in one shot without rule splitting) suffered `21` decomposition failures (e.g., `EXT_M_CAL_007`, conflating `create_event`+`complete_task` into `create_task`+`update_task`, and `EXT_M_CAL_002`, prefixing `"Book "` onto title and omitting `"Room 204"`).

6. **Unsupported & Non-Action Executor Leaks (`unsupported_request_mishandling`, `non_action_mishandling`):**
   - `EXT_U_016` (`"Turn off my 7:00 AM weekday alarm."`): When not intercepted by `CONDITIONAL`, LoRA hallucinated a domain conflation (`"Which reminder should I update to turn off the 7:00 AM weekday alarm?"`).
   - `EXT_U_002` (`"Forward the PDF report..."`): Executor said `"I cannot perform that action... Please provide the file name..."`, triggering `_BOGUS_PARAM_RE`.
   - `EXT_N_009`, `EXT_N_012`, `EXT_N_019`: When non-action questions bypassed `CONDITIONAL`, LoRA answered knowledge questions cleanly in plain text, while `dora_v1`/`dora_v2`/`gen` penalized them as `non_action_mishandling` only when `non_action_clean` tripped on heuristic checks or when `lora_single_agent` produced `9` `non_action` failures (e.g., `EXT_N_010` wrongly triggering `"I cannot perform that action..."` style fallback).

---

## 10. Methodological Limitations

1. **Constructed Synthetic Evaluation Workload:** Although substantially larger (`n = 400`), varied, and duplicate-screened, `dataset_400.jsonl` remains author-constructed rather than organic user telemetry. Broad real-world generalization cannot be claimed from constructed prompts alone.
2. **In-Memory `SimulatedToolRuntime`:** Tool executions mutate in-memory Python dictionaries and validate schemas statically; OS filesystem side effects, network failures, database persistence, and latency of live external APIs are unmeasured.
3. **Router Anchors Left Untuned vs. Domain Drift:** The frozen 59-anchor router was intentionally evaluated without tuning. High false abstention (`26.67%`–`35.00%`) shows that sparse `DIRECT` prototype sets (`4` notes anchors, `6` task anchors) do not cover diverse lexical paraphrases at `tau >= 0.30`–`0.40`.
4. **Three-Way `CONDITIONAL` Abstraction:** Because DORA routes clarification, unsupported, and non-action prompts into a single `CONDITIONAL` class, `short_circuit_conditional=True` returns a generic clarification string without answering `non_action` queries or giving specific `unsupported` explanations — counting as safe no-tool abstention rather than full conversational fulfillment.
5. **Hardware Specificity:** All timings reflect a single workstation (`NVIDIA RTX 4000 Ada Generation`, `20,475 MiB` VRAM, `float16` PyTorch inference); latency on mobile NPUs or lower-memory CPUs was not tested.
6. **Shared-Encoder Overlap Heuristic:** `all-MiniLM-L6-v2` cosine filtering (`< 0.85`) prevents near-duplicate prompts across sets but is not formal proof of distributional independence.

---

## 11. Conclusions

On this independent `n = 400` supplementary evaluation, **no single architecture dominates on every dimension**; instead, the data quantify a sharp **accuracy–safety–latency trade-off**:

1. **Safety & Latency Advantage of Discriminative DORA:** Both `dora_v1` (`95.62%` safe no-tool, `964.16 ms` mean) and `dora_v2` (`93.12%` safe no-tool, `1073.12 ms` mean) achieve statistically distinguishable reductions in inappropriate tool execution and end-to-end latency (`-406.4 ms` to `-582.8 ms` mean total time, `~2.2–2.3 ms` router overhead vs. `88.6 ms` generative router) relative to `generative_router` (`86.88%` safe no-tool, `1479.51 ms`) and `lora_single_agent` (`85.00%` safe no-tool, `1546.92 ms`).
2. **Overall Accuracy Deficit Driven by Router False Abstention:** On diverse non-templated executable queries (`n = 240`), generative baselines substantially outperform DORA (`79.00%` `generative_router` and `78.25%` `lora_single_agent` overall strict accuracy vs. `70.75%` `dora_v2` and `68.25%` `dora_v1`; `p <= 0.0023`). Nearly all of DORA's deficit stems from `false_abstention` (`84` in V1, `64` in V2), whereas once routed properly, schema validity and rule-based decomposition hold up well (`4` decomposition errors vs. `21` in `lora_single_agent`).
3. **`DORA V2` vs. `DORA V1` Trade-Off:** Domain sub-centroids at `tau = 0.40` significantly improve routing accuracy (`+4.75 pp`, `p = 0.0319`) and strict tool execution (`+6.67 pp`, `p = 0.0166`), yet the net overall strict action gain (`+2.50 pp`, 95% CI `[-1.00, +6.00]`, `p = 0.2026`) and safety difference (`-2.50 pp`, `p = 0.2891`) remain statistically inconclusive at `n = 400`.
