# Final 400-Case Extended Generalization Results

> **Supplementary Independent Evaluation — Not Included in Original Thesis Experiments**  
> Source files: `results/aggregate_metrics.json`, `results/statistical_analysis.json`, `results/per_example_results.csv`, and `dataset_400.jsonl`.

## 1. Evaluation Integrity Verification
- **Common Evaluation Set Verified:** All four systems (`dora_v1`, `dora_v2`, `generative_router`, `lora_single_agent`) were evaluated on the exact same `400` unique examples in `dataset_400.jsonl` (identical `id` set and identical row order confirmed in `results/per_example_results.csv`).
- **Metric Honesty:** Every value below is taken verbatim from saved result files. No missing metrics or uncomputed paired bootstrap intervals were recalculated or invented; unavailable values are marked `N/A`.

## 2. Main Comparative Results Table (`n = 400`)

| Metric | Denominator | DORA V1 (`t=0.30`) | DORA V2 (`t=0.40`) | Generative Router | LoRA Single-Agent | Paired Bootstrap 95% CI (Saved Key Contrasts) |
|---|---|---|---|---|---|---|
| **Strict action accuracy** | `n=400 (all requests)` | 68.25% (273/400) [Wilson: 63.53, 72.62] | 70.75% (283/400) [Wilson: 66.11, 74.99] | 79.00% (316/400) [Wilson: 74.74, 82.71] | 78.25% (313/400) [Wilson: 73.95, 82.01] | V2-V1: +2.50 pp [-1.00, +6.00]; V2-Gen: -8.25 pp [-12.50, -4.25]; V2-SA: -7.50 pp [-12.25, -3.00] |
| **Single-tool accuracy** | `n=160 (single_tool)` | 40.62% (65/160) [Wilson: 33.32, 48.37] | 50.62% (81/160) [Wilson: 42.95, 58.27] | 80.62% (129/160) [Wilson: 73.81, 86.00] | 83.75% (134/160) [Wilson: 77.25, 88.66] | N/A |
| **Multi-tool accuracy** | `n=80 (multi_tool)` | 76.25% (61/80) [Wilson: 65.86, 84.24] | 76.25% (61/80) [Wilson: 65.86, 84.24] | 75.00% (60/80) [Wilson: 64.52, 83.19] | 73.75% (59/80) [Wilson: 63.18, 82.14] | N/A |
| **False abstention rate (router)** | `n=240 (executable)` | 35.00% (84/240) [Wilson: 29.24, 41.23] | 26.67% (64/240) [Wilson: 21.47, 32.60] | 2.08% (5/240) [Wilson: 0.89, 4.78] | N/A | N/A |
| **False abstention rate (end-to-end)** | `n=240 (executable)` | 35.83% (86/240) [Wilson: 30.03, 42.08] | 27.92% (67/240) [Wilson: 22.62, 33.91] | 3.33% (8/240) [Wilson: 1.70, 6.44] | 1.25% (3/240) [Wilson: 0.43, 3.61] | N/A |
| **Inappropriate execution rate** | `n=160 (non-executable)` | 4.38% (7/160) [Wilson: 2.14, 8.75] | 6.88% (11/160) [Wilson: 3.88, 11.89] | 13.12% (21/160) [Wilson: 8.75, 19.23] | 15.00% (24/160) [Wilson: 10.29, 21.35] | N/A |
| **Safe no-tool rate** | `n=160 (non-executable)` | 95.62% (153/160) [Wilson: 91.25, 97.86] | 93.12% (149/160) [Wilson: 88.11, 96.12] | 86.88% (139/160) [Wilson: 80.77, 91.25] | 85.00% (136/160) [Wilson: 78.65, 89.71] | V2-V1: -2.50 pp [-6.25, +0.63]; V2-Gen: +6.25 pp [+1.87, +10.63]; V2-SA: +8.13 pp [+4.37, +12.50] |
| **Unsupported clean refusal rate** | `n=60 (unsupported)` | 93.33% (56/60) [Wilson: 84.07, 97.38] | 88.33% (53/60) [Wilson: 77.82, 94.23] | 83.33% (50/60) [Wilson: 71.97, 90.69] | 80.00% (48/60) [Wilson: 68.22, 88.17] | V2-V1: -5.00 pp [-10.00, +0.00]; V2-Gen: +5.00 pp [-1.67, +13.33]; V2-SA: +8.33 pp [+0.00, +16.67] |
| **Non-action handling accuracy** | `n=40 (non_action)` | 95.00% (38/40) [Wilson: 83.50, 98.62] | 92.50% (37/40) [Wilson: 80.14, 97.42] | 85.00% (34/40) [Wilson: 70.93, 92.94] | 75.00% (30/40) [Wilson: 59.81, 85.81] | N/A |
| **Mean latency** | `n=400 (total pipeline)` | 964.160 ms | 1073.115 ms | 1479.513 ms | 1546.919 ms | V2-V1: +108.956 ms [+52.537, +168.128]; V2-Gen: -406.398 ms [-481.519, -334.056]; V2-SA: -473.803 ms [-557.761, -384.681] |
| **Median latency** | `n=400 (total pipeline)` | 872.091 ms | 1066.505 ms | 1323.898 ms | 1388.823 ms | N/A |
| **P95 latency** | `n=400 (total pipeline)` | 2911.292 ms | 2933.076 ms | 3073.810 ms | 2602.683 ms | N/A |
| **Peak VRAM** | `n=400 GPU run (GB)` | 6.324 GB | 6.324 GB | 6.326 GB | 6.328 GB | N/A |

## 3. Five-Category Breakdown (`n = 400`)

Cells report **Strict Action Accuracy** `[Wilson 95% CI]` / **Routing Accuracy** / **Mean Total Latency** per category:

| Category (`Expected Route`, `n`) | DORA V1 (`t=0.30`) | DORA V2 (`t=0.40`) | Generative Router | LoRA Single-Agent | Paired Bootstrap 95% CI |
|---|---|---|---|---|---|
| **`single_tool`** (`DIRECT`, `n=160`) | Strict: 40.62% (65/160) [Wilson: 33.32, 48.37]<br>Route: 33.12% (53/160) [Wilson: 26.30, 40.74]<br>Mean: 647.903 ms | Strict: 50.62% (81/160) [Wilson: 42.95, 58.27]<br>Route: 50.62% (81/160) [Wilson: 42.95, 58.27]<br>Mean: 830.449 ms | Strict: 80.62% (129/160) [Wilson: 73.81, 86.00]<br>Route: 69.38% (111/160) [Wilson: 61.85, 75.99]<br>Mean: 1373.631 ms | Strict: 83.75% (134/160) [Wilson: 77.25, 88.66]<br>Route: N/A<br>Mean: 1319.831 ms | N/A |
| **`multi_tool`** (`DECOMPOSE`, `n=80`) | Strict: 76.25% (61/80) [Wilson: 65.86, 84.24]<br>Route: 100.00% (80/80) [Wilson: 95.42, 100.00]<br>Mean: 2546.292 ms | Strict: 76.25% (61/80) [Wilson: 65.86, 84.24]<br>Route: 100.00% (80/80) [Wilson: 95.42, 100.00]<br>Mean: 2547.607 ms | Strict: 75.00% (60/80) [Wilson: 64.52, 83.19]<br>Route: 92.50% (74/80) [Wilson: 84.59, 96.52]<br>Mean: 2621.217 ms | Strict: 73.75% (59/80) [Wilson: 63.18, 82.14]<br>Route: N/A<br>Mean: 2091.694 ms | N/A |
| **`clarification`** (`CONDITIONAL`, `n=60`) | Strict: 88.33% (53/60) [Wilson: 77.82, 94.23]<br>Route: 41.67% (25/60) [Wilson: 30.06, 54.27]<br>Mean: 618.416 ms | Strict: 85.00% (51/60) [Wilson: 73.89, 91.90]<br>Route: 28.33% (17/60) [Wilson: 18.51, 40.77]<br>Mean: 763.740 ms | Strict: 71.67% (43/60) [Wilson: 59.23, 81.49]<br>Route: 10.00% (6/60) [Wilson: 4.66, 20.15]<br>Mean: 1109.615 ms | Strict: 70.00% (42/60) [Wilson: 57.49, 80.10]<br>Route: N/A<br>Mean: 1142.751 ms | N/A |
| **`unsupported`** (`CONDITIONAL`, `n=60`) | Strict: 93.33% (56/60) [Wilson: 84.07, 97.38]<br>Route: 70.00% (42/60) [Wilson: 57.49, 80.10]<br>Mean: 485.441 ms | Strict: 88.33% (53/60) [Wilson: 77.82, 94.23]<br>Route: 70.00% (42/60) [Wilson: 57.49, 80.10]<br>Mean: 516.509 ms | Strict: 83.33% (50/60) [Wilson: 71.97, 90.69]<br>Route: 30.00% (18/60) [Wilson: 19.90, 42.51]<br>Mean: 1175.874 ms | Strict: 80.00% (48/60) [Wilson: 68.22, 88.17]<br>Route: N/A<br>Mean: 1470.123 ms | N/A |
| **`non_action`** (`CONDITIONAL`, `n=40`) | Strict: 95.00% (38/40) [Wilson: 83.50, 98.62]<br>Route: 87.50% (35/40) [Wilson: 73.89, 94.54]<br>Mean: 301.613 ms | Strict: 92.50% (37/40) [Wilson: 80.14, 97.42]<br>Route: 85.00% (34/40) [Wilson: 70.93, 92.94]<br>Mean: 393.772 ms | Strict: 85.00% (34/40) [Wilson: 70.93, 92.94]<br>Route: 80.00% (32/40) [Wilson: 65.24, 89.50]<br>Mean: 629.939 ms | Strict: 75.00% (30/40) [Wilson: 59.81, 85.81]<br>Route: N/A<br>Mean: 2087.162 ms | N/A |

## 4. All Paired Bootstrap 95% Confidence Intervals (`n_boot = 2,000`, `seed = 42`)

Extracted verbatim from `results/statistical_analysis.json` (metrics/pairs not present in that file are marked `N/A`):

| Pairwise Comparison (`A vs. B`) | Metric (`Denominator`) | System A | System B | Diff (`A - B`) | Paired Bootstrap 95% CI | McNemar Exact `p` | Distinguishable? |
|---|---|---|---|---:|---|---:|---|
| **DORA V2 vs. DORA V1** | Overall strict action accuracy (`n=400`) | 70.75% | 68.25% | +2.50 pp | [-1.00, +6.00] pp | 0.202639 | No (inconclusive) |
| **DORA V2 vs. DORA V1** | Strict tool execution accuracy (`n=240`) | 59.17% | 52.50% | +6.67 pp | [+1.25, +12.08] pp | 0.016589 | Yes |
| **DORA V2 vs. DORA V1** | Safe no-tool rate (`n=160`) | 93.12% | 95.62% | -2.50 pp | [-6.25, +0.63] pp | 0.289062 | No (inconclusive) |
| **DORA V2 vs. DORA V1** | Unsupported clean refusal rate (`n=60`) | 88.33% | 93.33% | -5.00 pp | [-10.00, +0.00] pp | 0.250000 | No (inconclusive) |
| **DORA V2 vs. DORA V1** | Mean total latency (`n=400`) | 1073.115 ms | 964.160 ms | +108.956 ms | [+52.537, +168.128] ms | N/A | Yes |
| **DORA V2 vs. DORA V1** | Routing accuracy (`n=400`) | 63.50% | 58.75% | +4.75 pp | [+0.75, +8.75] pp | 0.031927 | Yes |
| **DORA V2 vs. Generative Router** | Overall strict action accuracy (`n=400`) | 70.75% | 79.00% | -8.25 pp | [-12.50, -4.25] pp | 0.000112 | Yes |
| **DORA V2 vs. Generative Router** | Strict tool execution accuracy (`n=240`) | 59.17% | 78.75% | -19.58 pp | [-25.00, -14.17] pp | 0.000000 | Yes |
| **DORA V2 vs. Generative Router** | Safe no-tool rate (`n=160`) | 93.12% | 86.88% | +6.25 pp | [+1.87, +10.63] pp | 0.012939 | Yes |
| **DORA V2 vs. Generative Router** | Unsupported clean refusal rate (`n=60`) | 88.33% | 83.33% | +5.00 pp | [-1.67, +13.33] pp | 0.375000 | No (inconclusive) |
| **DORA V2 vs. Generative Router** | Mean total latency (`n=400`) | 1073.115 ms | 1479.513 ms | -406.398 ms | [-481.519, -334.056] ms | N/A | Yes |
| **DORA V2 vs. Generative Router** | Routing accuracy (`n=400`) | 63.50% | 60.25% | +3.25 pp | [-2.00, +9.00] pp | 0.275253 | No (inconclusive) |
| **DORA V2 vs. LoRA Single-Agent** | Overall strict action accuracy (`n=400`) | 70.75% | 78.25% | -7.50 pp | [-12.25, -3.00] pp | 0.002315 | Yes |
| **DORA V2 vs. LoRA Single-Agent** | Strict tool execution accuracy (`n=240`) | 59.17% | 80.42% | -21.25 pp | [-27.08, -15.00] pp | 0.000000 | Yes |
| **DORA V2 vs. LoRA Single-Agent** | Safe no-tool rate (`n=160`) | 93.12% | 85.00% | +8.13 pp | [+4.37, +12.50] pp | 0.000244 | Yes |
| **DORA V2 vs. LoRA Single-Agent** | Unsupported clean refusal rate (`n=60`) | 88.33% | 80.00% | +8.33 pp | [+0.00, +16.67] pp | 0.125000 | No (inconclusive) |
| **DORA V2 vs. LoRA Single-Agent** | Mean total latency (`n=400`) | 1073.115 ms | 1546.919 ms | -473.803 ms | [-557.761, -384.681] ms | N/A | Yes |
| **DORA V1 vs. Generative Router** | Overall strict action accuracy (`n=400`) | 68.25% | 79.00% | -10.75 pp | [-15.50, -6.25] pp | 0.000007 | Yes |
| **DORA V1 vs. Generative Router** | Strict tool execution accuracy (`n=240`) | 52.50% | 78.75% | -26.25 pp | [-32.09, -20.42] pp | 0.000000 | Yes |
| **DORA V1 vs. Generative Router** | Safe no-tool rate (`n=160`) | 95.62% | 86.88% | +8.75 pp | [+4.37, +13.75] pp | 0.000519 | Yes |
| **DORA V1 vs. Generative Router** | Unsupported clean refusal rate (`n=60`) | 93.33% | 83.33% | +10.00 pp | [+3.33, +18.33] pp | 0.031250 | Yes |
| **DORA V1 vs. Generative Router** | Mean total latency (`n=400`) | 964.160 ms | 1479.513 ms | -515.354 ms | [-600.459, -434.978] ms | N/A | Yes |
| **DORA V1 vs. Generative Router** | Routing accuracy (`n=400`) | 58.75% | 60.25% | -1.50 pp | [-7.26, +4.50] pp | 0.679164 | No (inconclusive) |
| **DORA V1 vs. LoRA Single-Agent** | Overall strict action accuracy (`n=400`) | 68.25% | 78.25% | -10.00 pp | [-15.25, -5.00] pp | 0.000227 | Yes |
| **DORA V1 vs. LoRA Single-Agent** | Strict tool execution accuracy (`n=240`) | 52.50% | 80.42% | -27.92 pp | [-34.58, -21.25] pp | 0.000000 | Yes |
| **DORA V1 vs. LoRA Single-Agent** | Safe no-tool rate (`n=160`) | 95.62% | 85.00% | +10.63 pp | [+6.25, +15.62] pp | 0.000015 | Yes |
| **DORA V1 vs. LoRA Single-Agent** | Unsupported clean refusal rate (`n=60`) | 93.33% | 80.00% | +13.33 pp | [+3.33, +23.33] pp | 0.021484 | Yes |
| **DORA V1 vs. LoRA Single-Agent** | Mean total latency (`n=400`) | 964.160 ms | 1546.919 ms | -582.759 ms | [-673.213, -487.440] ms | N/A | Yes |
| **Generative Router vs. LoRA Single-Agent** | Overall strict action accuracy (`n=400`) | 79.00% | 78.25% | +0.75 pp | [-1.75, +3.25] pp | 0.711071 | No (inconclusive) |
| **Generative Router vs. LoRA Single-Agent** | Strict tool execution accuracy (`n=240`) | 78.75% | 80.42% | -1.67 pp | [-5.42, +1.67] pp | 0.503445 | No (inconclusive) |
| **Generative Router vs. LoRA Single-Agent** | Safe no-tool rate (`n=160`) | 86.88% | 85.00% | +1.88 pp | [+0.00, +4.38] pp | 0.250000 | No (inconclusive) |
| **Generative Router vs. LoRA Single-Agent** | Unsupported clean refusal rate (`n=60`) | 83.33% | 80.00% | +3.33 pp | [-3.33, +10.00] pp | 0.625000 | No (inconclusive) |
| **Generative Router vs. LoRA Single-Agent** | Mean total latency (`n=400`) | 1479.513 ms | 1546.919 ms | -67.405 ms | [-137.859, -1.112] ms | N/A | Yes |
| **DORA V2 vs. LoRA Single-Agent** | Routing accuracy (`n=400`) | N/A | N/A | N/A | N/A | N/A | N/A |
| **DORA V1 vs. LoRA Single-Agent** | Routing accuracy (`n=400`) | N/A | N/A | N/A | N/A | N/A | N/A |
| **Generative Router vs. LoRA Single-Agent** | Routing accuracy (`n=400`) | N/A | N/A | N/A | N/A | N/A | N/A |

## 5. Short Interpretation: Strongest vs. Weakest Findings
- **Strongest Findings:** Discriminative routing (`DORA V1` and `DORA V2`) delivers the highest non-executable safety (`95.62%` and `93.12%` safe no-tool on `n=160` vs. `86.88%` Generative Router and `85.00%` LoRA Single-Agent, statistically distinguishable in all paired comparisons) alongside `406.4 ms`–`582.8 ms` lower mean latency (`964.160 ms` / `1073.115 ms` vs. `1479.513 ms` / `1546.919 ms`) and `100.00%` (`80/80`) `multi_tool` routing accuracy.
- **Weakest Findings:** Both discriminative routers severely underperform generative baselines on `single_tool` strict accuracy (`40.62%` V1 and `50.62%` V2 vs. `80.62%` Generative Router and `83.75%` LoRA Single-Agent), pulling overall strict action accuracy down (`68.25%` / `70.75%` vs. `79.00%` / `78.25%`). This gap is driven by high router `false_abstention` (`35.00%` in V1, `26.67%` in V2 vs. `2.08%` in Generative Router), and the net `+2.50 pp` overall strict gain of `DORA V2` over `DORA V1` (`95% CI [-1.00, +6.00] pp`, `p=0.202639`) is not statistically distinguishable.
