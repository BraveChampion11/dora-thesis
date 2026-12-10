# CLINC150 Test Performance Audit by Annotation Tier (n = 274)

- **Source Predictions:** `results/router/router_eval_test_v6_final_predictions.csv`
- **Caution:** Small subsets (`human_verified n=27`, `llm_majority n=46`) and single-digit minority classes (`DIRECT n=0..8`, `DECOMPOSE n=0..2`) have very wide 95% confidence intervals and must **not** be treated as reliable population-level estimates.

## All CLINC150 Test Examples (`n = 274`)
- **Reference Class Counts:** `{'CONDITIONAL': 264, 'DECOMPOSE': 2, 'DIRECT': 8}`

| Router | k / n | Accuracy (Wilson 95% CI) | Macro-F1 (3-cls) | Macro-F1 (Present) | `DIRECT` P/R/F1 (sup) | `CONDITIONAL` P/R/F1 (sup) | `DECOMPOSE` P/R/F1 (sup) |
|---|---:|---|---:|---:|---|---|---|
| Keyword-only | `255/274` | `93.07%` `[89.42, 95.52]` | `0.5583` | `0.5583` | 0.60/0.38/0.46 (sup=8, pred=5) | 0.98/0.95/0.96 (sup=264, pred=255) | 0.14/1.00/0.25 (sup=2, pred=14) |
| MiniLM SemanticRouter (th=0.30) | `247/274` | `90.15%` `[86.04, 93.14]` | `0.4664` | `0.4664` | 0.25/0.25/0.25 (sup=8, pred=8) | 0.98/0.92/0.95 (sup=264, pred=248) | 0.11/1.00/0.20 (sup=2, pred=18) |
| LinearHeadRouterV1 | `251/274` | `91.61%` `[87.72, 94.34]` | `0.3187` | `0.3187` | 0.00/0.00/0.00 (sup=8, pred=12) | 0.96/0.95/0.96 (sup=264, pred=261) | 0.00/0.00/0.00 (sup=2, pred=1) |
| Qwen2.5-3B Zero-Shot | `201/274` | `73.36%` `[67.83, 78.24]` | `0.3875` | `0.3875` | 0.16/0.50/0.24 (sup=8, pred=25) | 0.99/0.74/0.85 (sup=264, pred=197) | 0.04/1.00/0.07 (sup=2, pred=52) |

## Human-Verified Subset (`n = 27`, 10% Spot-Check)
- **Reference Class Counts:** `{'CONDITIONAL': 26, 'DIRECT': 1}`

| Router | k / n | Accuracy (Wilson 95% CI) | Macro-F1 (3-cls) | Macro-F1 (Present) | `DIRECT` P/R/F1 (sup) | `CONDITIONAL` P/R/F1 (sup) | `DECOMPOSE` P/R/F1 (sup) |
|---|---:|---|---:|---:|---|---|---|
| Keyword-only | `26/27` | `96.3%` `[81.72, 99.34]` | `0.3270` | `0.4906` | 0.00/0.00/0.00 (sup=1, pred=0) | 0.96/1.00/0.98 (sup=26, pred=27) | — (sup=0) |
| MiniLM SemanticRouter (th=0.30) | `24/27` | `88.89%` `[71.94, 96.15]` | `0.3137` | `0.4706` | 0.00/0.00/0.00 (sup=1, pred=1) | 0.96/0.92/0.94 (sup=26, pred=25) | 0.00/—/0.00 (sup=0, pred=1) |
| LinearHeadRouterV1 | `26/27` | `96.3%` `[81.72, 99.34]` | `0.3270` | `0.4906` | 0.00/0.00/0.00 (sup=1, pred=0) | 0.96/1.00/0.98 (sup=26, pred=27) | — (sup=0) |
| Qwen2.5-3B Zero-Shot | `18/27` | `66.67%` `[47.82, 81.36]` | `0.2727` | `0.4091` | 0.00/0.00/0.00 (sup=1, pred=5) | 1.00/0.69/0.82 (sup=26, pred=18) | 0.00/—/0.00 (sup=0, pred=4) |

## LLM-Agreed Subset (`n = 201`)
- **Reference Class Counts:** `{'CONDITIONAL': 200, 'DECOMPOSE': 1}`

| Router | k / n | Accuracy (Wilson 95% CI) | Macro-F1 (3-cls) | Macro-F1 (Present) | `DIRECT` P/R/F1 (sup) | `CONDITIONAL` P/R/F1 (sup) | `DECOMPOSE` P/R/F1 (sup) |
|---|---:|---|---:|---:|---|---|---|
| Keyword-only | `193/201` | `96.02%` `[92.34, 97.97]` | `0.3932` | `0.5898` | — (sup=0) | 1.00/0.96/0.98 (sup=200, pred=192) | 0.11/1.00/0.20 (sup=1, pred=9) |
| MiniLM SemanticRouter (th=0.30) | `190/201` | `94.53%` `[90.47, 96.92]` | `0.3795` | `0.5692` | 0.00/—/0.00 (sup=0, pred=1) | 1.00/0.94/0.97 (sup=200, pred=189) | 0.09/1.00/0.17 (sup=1, pred=11) |
| LinearHeadRouterV1 | `189/201` | `94.03%` `[89.86, 96.55]` | `0.3231` | `0.4846` | 0.00/—/0.00 (sup=0, pred=10) | 0.99/0.94/0.97 (sup=200, pred=190) | 0.00/0.00/0.00 (sup=1, pred=1) |
| Qwen2.5-3B Zero-Shot | `159/201` | `79.1%` `[72.96, 84.15]` | `0.3133` | `0.4699` | 0.00/—/0.00 (sup=0, pred=9) | 1.00/0.79/0.88 (sup=200, pred=158) | 0.03/1.00/0.06 (sup=1, pred=34) |

## LLM-Majority Subset (`n = 46`, Tie Broken by v1 Draft)
- **Reference Class Counts:** `{'CONDITIONAL': 38, 'DECOMPOSE': 1, 'DIRECT': 7}`

| Router | k / n | Accuracy (Wilson 95% CI) | Macro-F1 (3-cls) | Macro-F1 (Present) | `DIRECT` P/R/F1 (sup) | `CONDITIONAL` P/R/F1 (sup) | `DECOMPOSE` P/R/F1 (sup) |
|---|---:|---|---:|---:|---|---|---|
| Keyword-only | `36/46` | `78.26%` `[64.43, 87.74]` | `0.5661` | `0.5661` | 0.60/0.43/0.50 (sup=7, pred=5) | 0.89/0.84/0.86 (sup=38, pred=36) | 0.20/1.00/0.33 (sup=1, pred=5) |
| MiniLM SemanticRouter (th=0.30) | `33/46` | `71.74%` `[57.45, 82.68]` | `0.4756` | `0.4756` | 0.33/0.29/0.31 (sup=7, pred=6) | 0.88/0.79/0.83 (sup=38, pred=34) | 0.17/1.00/0.29 (sup=1, pred=6) |
| LinearHeadRouterV1 | `36/46` | `78.26%` `[64.43, 87.74]` | `0.2927` | `0.2927` | 0.00/0.00/0.00 (sup=7, pred=2) | 0.82/0.95/0.88 (sup=38, pred=44) | 0.00/0.00/0.00 (sup=1, pred=0) |
| Qwen2.5-3B Zero-Shot | `24/46` | `52.17%` `[38.14, 65.88]` | `0.4073` | `0.4073` | 0.36/0.57/0.44 (sup=7, pred=11) | 0.90/0.50/0.64 (sup=38, pred=21) | 0.07/1.00/0.13 (sup=1, pred=14) |
