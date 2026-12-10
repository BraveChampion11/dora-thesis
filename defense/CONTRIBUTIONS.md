# DORA — Summary of Research Contributions

1. **Discriminative vs. Generative On-Device Routing Benchmark & Centroid-Dilution Study**
   - Evaluated `Keyword-only`, Baseline `MiniLM v1 (0.30)`, Candidate `MiniLM v2 Domain Sub-Centroids (0.40)`, `LinearHeadRouterV1` (Step 4), and `Zero-Shot Qwen2.5-3B` across two unpooled tracks (`clinc150` test `n=274`; `human_verified` in-domain test `n=60`).
   - Diagnosed multi-domain centroid dilution via controlled validation experiments (`router_architecture_experiment_v1/`): partitioning `DIRECT` anchors into 5 domain sub-centroids at `th=0.40` raised `clinc150` test Macro-F1 (`0.4664 -> 0.5385`, `DIRECT` recall `0.250 -> 0.625`; paired bootstrap diffs vs `v1` on test remain non-significant) and cut downstream pipeline false abstentions by `-66.7%` on `base50` (`60.0% -> 74.00%`) and `-42.9%` on `generalization_45` (`71.11% -> 80.00%`, **`100.0%`** unsupported clean refusal at **`1081.6 ms`** vs `1552.2 ms` `lora_single_agent`).
   - Demonstrated via Step 4 (`5-fold StratifiedGroupKFold`, `cos >= 0.80` leak barrier) that a supervised linear head on synthetic data improves in-domain F1 (`0.5021` val / `0.5562` test) yet collapses minority classes on out-of-domain CLINC (`0.3187` macro-F1).

2. **Epoch-1 QLoRA Compact Tool-Calling Executor (`Qwen2.5-3B-Instruct`)**
   - Fine-tuned with assistant-only loss masking (`dora_train.jsonl`, `n=640`), identifying Epoch-1 (`val_loss=0.1264`) as the pre-overfitting optimum (`Epochs 2–3` overfit to `0.1904`/`0.1991`).
   - Verified consistent strict execution gains over base `Qwen2.5-3B` under identical training schemas (`unified_v2`): `+12.0` pts on `base_eval_50` (`68.0% -> 80.0%`), `+17.5` pts on `dora_test` (`70.0% -> 87.5%`), and **`+26.67` pts** on zero-overlap non-templated `generalization_45` (`53.33% -> 80.00%`).

3. **Methodological Rigor: Unified Strict Scoring & Multi-Tier Frozen Benchmark (`v6`)**
   - Eliminated legacy metric inflation (`94.0%`/`97.5%`) by introducing `unified_v2` scoring (`evaluation/evaluate_lora_qwen.py`) enforcing ISO dates/times, training-matched tool schemas, and clean refusal without bogus parameter solicitation.
   - Curated a `497`-item frozen benchmark (`benchmark_manifest.json`) combining `cos >= 0.85` leakage filtering, symmetric two-pass local LLM annotation (`Phi-3.5-mini` + `Mistral-7B`), `v6` opaque blind human verification (`130` items, `kappa=0.9333` vs authored), and paired bootstrap threshold validation (`n_boot=2000`).

4. **Safe End-to-End Pipeline & Engineering Repair (`dora/pipeline.py`)**
   - Delivered an integrated modular runtime (`Pipeline.handle`) with compound splitting, destructive-action approval gating (`requires_approval`), strict schema validation, and `CONDITIONAL` short-circuiting avoiding redundant 3B LLM invocations on abstained requests.
