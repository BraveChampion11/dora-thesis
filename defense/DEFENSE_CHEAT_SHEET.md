# DORA Oral Defense Cheat Sheet (1-Page Rapid Reference)

**Thesis Title:** DORA — Discriminative On-device Routing Agent  
**System Runtime:** 100% On-Device (`Qwen2.5-3B-Instruct` `float16` + Epoch-1 QLoRA adapter trained with 4-bit NF4, `all-MiniLM-L6-v2` router, RTX 4000 Ada 20 GB)  
**Benchmark Integrity:** Frozen `v6` manifest (`n=497`, SHA-256 hashed), single Step 5 test pass + `v7` candidate test pass (`v2_domain_subcentroids @ 0.40` vs `v1_baseline @ 0.30`), separate tracks (`clinc150` + `constructed_in_domain`).

---

## Core Elevator Pitch (30 Seconds)
1. **Problem:** Small 3B local tool-calling agents suffer high end-to-end latency when generating full tool/refusal completions on every ambiguous or unsupported turn, and struggle to abstain cleanly on out-of-scope requests.
2. **Approach:** DORA inserts a lightweight **`~2–4 ms` discriminative gate (`DIRECT`, `CONDITIONAL`, `DECOMPOSE`)** ahead of `Qwen2.5-3B` + Epoch-1 LoRA (`+17.5 pp` strict execution accuracy over base Qwen on `dora_test`: `87.5%` vs `70.0%`).
3. **Honest Finding (Nuanced Outcome):**
   - **Baseline (`v1_baseline @ 0.30`):** Rejects OOD queries cleanly (`90.15%` Acc / `0.4664` Macro-F1 on CLINC vs `73.36%` Qwen ZS) and cuts mean pipeline latency (`889–1039 ms` via 0 ms `CONDITIONAL` short-circuiting), but over-abstains on valid `DIRECT` requests due to multi-domain centroid dilution (`60.0%` strict on `base50`; `71.11%` on `gen45`).
   - **Final Candidate (`v2_domain_subcentroids @ 0.40`, selected strictly on validation):** Splitting `DIRECT` into 5 domain sub-centroids raises end-to-end strict accuracy to **`74.00%`** on `base_eval_50` (`FA: 30% -> 10%`, `1100.1 ms` vs `1217.4 ms` single-agent) and **`80.00%`** on non-templated `generalization_45` — matching `lora_single_agent` (`80.00%`) while achieving **`100.0%` unsupported clean refusal** (vs `70.0%`) and **`30.3%` lower mean latency** (`1081.6 ms` vs `1552.2 ms`). On frozen standalone router test splits, paired bootstrap Macro-F1 differences vs baseline (`0.5385` vs `0.4664` CLINC; `0.5391` vs `0.5481` in-domain) are **not statistically significant** (`95%` CIs cross zero).

---

## Critical Numbers to Have Ready

| Claim Area | Exact Number | Source / Caveat |
|---|---|---|
| **Base -> LoRA Executor** | `base_eval_50`: `68.0% -> 80.0%`; `dora_test`: `70.0% -> 87.5%` | `unified_v2` strict scorer; Epoch-1 best val loss (`0.1264`). `dora_test` = 13 scenarios. |
| **Router Latency vs Generative** | MiniLM CPU `1.99`–`3.85 ms` vs Qwen zero-shot `70.74`–`71.09 ms` (`18×`–`36×` faster) | `router_eval_test_v6_final.json`; `0` extra GPU VRAM during CPU routing. |
| **CLINC150 Test (`n=274`)** | Baseline `v1 (0.30)`: `90.15%` / `0.4664` F1; **Candidate `v2 (0.40)`: `90.51%` / `0.5385` F1** | Keyword `0.5583`, Qwen ZS `0.3875`. `v7` paired diff `+0.0721` (CI `[-0.025, +0.168]`, NS). |
| **In-Domain Test (`n=60`, human)** | Baseline `v1 (0.30)`: `56.67%` / `0.5481` F1; **Candidate `v2 (0.40)`: `56.67%` / `0.5391` F1** | Keyword `0.6194`, Qwen ZS `0.5544`. `v7` paired diff `-0.0090` (CI `[-0.127, +0.105]`, NS; `COND` recall `0.35 -> 0.25`). |
| **Threshold Decisions** | `v1`: `0.30` retained (Step 2); **`v2`: `0.40` selected on validation** | `v2 @ 0.40` kept `clinc150_val` OOD leaks at `6.82%` vs `13.64%` at `0.30`. |
| **`base_eval_50` Pipeline (`v7`, `short_circuit=True`)** | **Candidate `74.00%`** vs Baseline `60.00%` vs `gen_router` `80.00%` / `single_agent` `80.00%`; **Lat `1100.1 ms` vs `1217.4` / `1292.1 ms`** | Candidate cut false abstentions `12/40 -> 4/40` (`100%` safe no-tool). |
| **`generalization_45` (`v7`, `short_circuit=True`)** | **Candidate `80.00%`** = LoRA SA `80.00%` > Baseline `71.11%` > Base Qwen `53.33%`; **Clean Refusal `100.0%` vs `70.0%` / `0.0%`** | **Lat `1081.6 ms` vs `1552.2 ms`** (`-30.3%` vs LoRA single-agent); `0%` template overlap vs `dora_train`. |
| **Human Calibration (`v6`)** | In-domain `95.56%` (`86/90`, Kappa `0.9333`); CLINC spot-check `97.5%` (`39/40`, Kappa `0.6552`) | `4` disagreements logged; `v5` blind file had ID-prefix exposure before `v6` fix. |

---

## Tough Question Defenses (3-Second Pivots)

1. **"Keyword-only beat MiniLM on macro-F1—why did you keep MiniLM?"**
   - Anchor: In Step 4, we *did* test a learned Linear Head (`384->3`), and it collapsed minority classes on CLINC (`0.3187` F1). Keyword rules work well on explicit trigger phrases (`and`, `what is`, `?`) built into test items, whereas MiniLM preserves semantic similarity without brittle regex tuning; honestly reporting **where heuristic rules beat MiniLM** is a key empirical finding of this thesis.
2. **"Does DORA hurt accuracy compared to a single agent?"**
   - Answer: Under the single-centroid baseline (`v1 @ 0.30`), yes (`60.0%` vs `80.0%` on `base50`; `71.11%` vs `80.0%` on `gen45`) due to `DIRECT` centroid dilution. Under the validation-selected candidate (**`v2_domain_subcentroids @ 0.40`**), DORA **matches `lora_single_agent` on unseen `generalization_45` (`80.00%` vs `80.00%`)** with `100.0%` clean refusal (vs `70.0%`) and `30.3%` lower latency (`1081.6` vs `1552.2 ms`), while closing `70%` of the `base50` gap (`74.00%` vs `80.00%`).
3. **"Did the blind-file exposure invalidate your benchmark?"**
   - Answer: Disclosed openly: `v5` IDs (`dir/con/dec`) exposed intended class on the in-domain file; we froze zero-leakage `v6` shuffled opaque IDs (`IND-`/`CLN-`), logged `4/90` disagreements cleanly, and separately spot-checked CLINC tiers (`27` human vs `201` agreed vs `46` majority), proving accuracy drops primarily on noisy `llm_majority` items (`71.74%`).
4. **"Why is `tool_selection_accuracy` lower in `v3_shortcircuit` than `v2_th030`?"**
   - Answer: In `v2`, `CONDITIONAL`-routed items still ran `_run_executor()`, producing un-executed `proposed_actions` (`97.5%` tool selection despite `0%` execution on misroutes). Short-circuiting stops `CONDITIONAL` before the LLM, saving ~`370–660 ms` and making `proposed_actions = []` honest—overall strict accuracy is identical (`60.0%` and `71.11%`).

---

## What NOT to Claim in the Viva
- **Do NOT claim** MiniLM routing improves overall strict action accuracy over the LoRA single-agent (it lowers accuracy due to false-`CONDITIONAL` abstention).
- **Do NOT claim** embedding similarity `>= 0.85` proves zero semantic leakage (it is a heuristic check).
- **Do NOT claim** `367` unlabelled CLINC items are human ground truth (they are two-model LLM reference labels; CLINC test tier audit quantifies `llm_agreed` vs `llm_majority` behavior).
- **Do NOT claim** energy savings without direct power/watt-hour instrumentation.
