# DORA Human Review & Benchmark Calibration Report (v6)

- **Generated UTC:** `2026-12-10T09:30:18.247651+00:00`
- **Pre-declared Rule Applied:** On all items where human label differed from authored intended label (`4/90`), **human label is final** (`review_status="human_verified"`, `reference_label_source="human"`). Unlabelled items (`367` remaining `clinc150`) keep their LLM status (`llm_agreed` / `llm_majority`).
- **`unsure` Notes Count:** `0` (`0` rows had `unsure` in `notes`). Because `unsure_count=0`, the `with_unsure` (`n=90`, `n=40`) and `excluding_unsure` (`n=90`, `n=40`) cohorts are identical; both are recorded explicitly in `results/router/human_review_analysis_v6.json`.
- **Test Split & Router Integrity:** Test split untouched; `benchmark_manifest.json` NOT frozen; `router/semantic_router.py` NOT edited (`threshold` stays `0.30` until author decision).

## 1. In-Domain (`n=90`): Human Labels vs. Authored Intended Labels
- **Raw Agreement:** `86/90` (`95.56%`, 95% Wilson CI `[89.12%, 98.26%]`)
- **Cohen's Kappa:** `0.9333`
- **3x3 Confusion (`['DIRECT', 'CONDITIONAL', 'DECOMPOSE']`, rows=Human, cols=Authored):** `[[29, 1, 2], [1, 29, 0], [0, 0, 28]]`
- **Human Class Distribution:** `{'CONDITIONAL': 30, 'DECOMPOSE': 28, 'DIRECT': 32}`
- **Disagreement Export (`4` items):** `results/router/human_authored_disagreements_v6.csv`

| Class | Human n | Authored n | Both | Union | Jaccard | Recall wrt Authored | Precision wrt Authored | One-vs-Rest Agree (Wilson 95% CI) | One-vs-Rest Kappa |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `DIRECT` | 32 | 30 | 29 | 33 | 0.8788 | `29/30` (`96.67%`, 95% Wilson CI `[83.33%, 99.41%]`) | `29/32` (`90.62%`, 95% Wilson CI `[75.78%, 96.76%]`) | `86/90` (`95.56%`, 95% Wilson CI `[89.12%, 98.26%]`) | 0.9016 |
| `CONDITIONAL` | 30 | 30 | 29 | 31 | 0.9355 | `29/30` (`96.67%`, 95% Wilson CI `[83.33%, 99.41%]`) | `29/30` (`96.67%`, 95% Wilson CI `[83.33%, 99.41%]`) | `88/90` (`97.78%`, 95% Wilson CI `[92.26%, 99.39%]`) | 0.9500 |
| `DECOMPOSE` | 28 | 30 | 28 | 30 | 0.9333 | `28/30` (`93.33%`, 95% Wilson CI `[78.68%, 98.15%]`) | `28/28` (`100.0%`, 95% Wilson CI `[87.94%, 100.0%]`) | `88/90` (`97.78%`, 95% Wilson CI `[92.26%, 99.39%]`) | 0.9492 |

## 2 & 3. Per-Annotator Agreement & Accuracy Against Human Labels (Per Track, Wilson 95% CIs)

### A. Constructed In-Domain Track (`n=90`, Human Class Dist: `{'CONDITIONAL': 30, 'DECOMPOSE': 28, 'DIRECT': 32}`)
| Source / Annotator | Accuracy (k/n, %, Wilson 95% CI) | Assigned n | Assigned-Only Acc | Cohen's Kappa | Confusion (`human rows x pred cols`) |
|---|---|---:|---|---:|---|
| Pass 1 (Phi-3.5 normalized) | `46/90` (`51.11%`, 95% Wilson CI `[40.95%, 61.18%]`) | 89 | 51.69% (`46/89`, [41.45, 61.78]) | 0.2761 | `[[5, 19, 8, 0], [1, 26, 3, 0], [0, 12, 15, 1], [0, 0, 0, 0]]` |
| Pass 2 (Mistral-7B normalized) | `61/90` (`67.78%`, 95% Wilson CI `[57.57%, 76.53%]`) | 90 | 67.78% (`61/90`, [57.57, 76.53]) | 0.5101 | `[[29, 1, 2], [15, 15, 0], [11, 0, 17]]` |
| v1 Draft (text-matched subset) | `66/69` (`95.65%`, 95% Wilson CI `[87.98%, 98.51%]`) | 69 | 95.65% (`66/69`, [87.98, 98.51]) | 0.9297 | `[[9, 1, 2], [0, 29, 0], [0, 0, 28]]` |
| v1 Draft (by example_id, incl. 21 pre-rewrite texts) | `86/90` (`95.56%`, 95% Wilson CI `[89.12%, 98.26%]`) | 90 | 95.56% (`86/90`, [89.12, 98.26]) | 0.9333 | `[[29, 1, 2], [1, 29, 0], [0, 0, 28]]` |
| Adjudicated v5 (all 90; needs_review=None) | `60/90` (`66.67%`, 95% Wilson CI `[56.42%, 75.55%]`) | 64 | 93.75% (`60/64`, [85.0, 97.54]) | 0.5652 | `[[10, 1, 2, 19], [1, 26, 0, 3], [0, 0, 24, 4], [0, 0, 0, 0]]` |

### B. CLINC150 Spot-Check Track (`n=40`, Human Class Dist: `{'CONDITIONAL': 39, 'DIRECT': 1}`)
| Source / Annotator | Accuracy (k/n, %, Wilson 95% CI) | Assigned n | Cohen's Kappa | Confusion (`human rows x pred cols`) |
|---|---|---:|---:|---|
| Pass 1 (Phi-3.5 normalized) | `39/40` (`97.5%`, 95% Wilson CI `[87.12%, 99.56%]`) | 40 | 0.0000 | `[[0, 1, 0], [0, 39, 0], [0, 0, 0]]` |
| Pass 2 (Mistral-7B normalized) | `26/40` (`65.0%`, 95% Wilson CI `[49.51%, 77.87%]`) | 40 | 0.0850 | `[[1, 0, 0], [12, 25, 2], [0, 0, 0]]` |
| v1 Draft | `39/40` (`97.5%`, 95% Wilson CI `[87.12%, 99.56%]`) | 40 | 0.6552 | `[[1, 0, 0], [1, 38, 0], [0, 0, 0]]` |
| Adjudicated v5 | `39/40` (`97.5%`, 95% Wilson CI `[87.12%, 99.56%]`) | 40 | 0.6552 | `[[1, 0, 0], [1, 38, 0], [0, 0, 0]]` |

## 4. CLINC Spot-Check (`n=40`): Human Labels vs. Adjudicated v5 by Status Tier
- **`llm_agreed`:** `25/25` (`100.0%`, 95% Wilson CI `[86.68%, 100.0%]`) | Mismatches: `{}`
- **`llm_majority` (tie broken by v1 draft):** `14/15` (`93.33%`, 95% Wilson CI `[70.18%, 98.81%]`) | Mismatches: `{'human:CONDITIONAL vs adj:DIRECT': 1}`
- **Overall CLINC Spot-Check:** `39/40` (`97.5%`, 95% Wilson CI `[87.12%, 99.56%]`)

## 7. Validation-Only Threshold Sweep (`{0.20..0.50}`, Test Split Untouched, `semantic_router.py` Unedited)
- **In-Domain Validation Cohort:** `n=30` (`100% human_verified`, class counts `{'CONDITIONAL': 10, 'DECOMPOSE': 10, 'DIRECT': 10}`).
- **CLINC Validation Cohort:** `n=133` (`13` `human_verified` + `120` `llm_agreed`/`llm_majority`, class counts `{'CONDITIONAL': 132, 'DIRECT': 1}`).

| Threshold | In-Domain Val Macro-F1 (n=30) | In-Domain Val Acc (Wilson 95% CI) | CLINC Val Macro-F1 (n=133) | CLINC Val Acc (Wilson 95% CI) | CLINC Human-Only Sub Macro-F1 (n=13) | Mean Track Macro-F1 |
|---:|---:|---|---:|---|---:|---:|
| `0.20` | `0.4936` | 50.00% ([33.15, 66.85]) | `0.3091` | 86.47% ([79.62, 91.26]) | `0.2899` | `0.4013` |
| `0.25` | `0.4899` | 50.00% ([33.15, 66.85]) | `0.3176` | 90.98% ([84.89, 94.76]) | `0.3200` | `0.4037` |
| `0.30` | `0.4749` | 50.00% ([33.15, 66.85]) | `0.3243` | 94.74% ([89.53, 97.43]) | `0.3333` | `0.3996` |
| `0.35` | `0.4298` | 46.67% ([30.23, 63.86]) | `0.3243` | 94.74% ([89.53, 97.43]) | `0.3333` | `0.3770` |
| `0.40` | `0.3889` | 46.67% ([30.23, 63.86]) | `0.3243` | 94.74% ([89.53, 97.43]) | `0.3333` | `0.3566` |
| `0.45` | `0.3889` | 46.67% ([30.23, 63.86]) | `0.3243` | 94.74% ([89.53, 97.43]) | `0.3333` | `0.3566` |
| `0.50` | `0.4061` | 50.00% ([33.15, 66.85]) | `0.3256` | 95.49% ([90.51, 97.92]) | `0.3333` | `0.3659` |

- **Best by In-Domain Validation Macro-F1:** `0.20`
- **Best by Mean Track Macro-F1:** `0.25`
- **PROPOSED Threshold (NOT Applied Yet):** `0.20` (awaiting author decision before any change to `router/semantic_router.py` or benchmark freeze).
