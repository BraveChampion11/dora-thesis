# DORA Thesis Defense — Examiner Questions & Evidence-Based Answers (54 Questions)

*Every answer is grounded strictly in repository code, configs, and saved JSON/CSV results. Where direct empirical evidence or design motivation is missing from repository artifacts, the answer explicitly states **`Requires confirmation`**.*

---

## Topic 1: Why Discriminative Routing Instead of Generative Routing?

**Q1. On `constructed_in_domain` test (`n=60`), Zero-Shot Qwen routing achieved `61.67%` accuracy (`0.5544` macro-F1) vs MiniLM Prototype's `56.67%` (`0.5481` macro-F1). Why claim discriminative routing is preferable?**  
**A:** Discriminative routing (`all-MiniLM-L6-v2` @ `0.30`) is not claimed to beat Qwen on in-domain accuracy (`56.67%` vs `61.67%`, overlapping 95% CIs `[45.0, 68.3]` vs `[50.0, 73.3]`). Its empirical advantage is **out-of-domain abstention and latency**: on `clinc150` test (`n=274`), MiniLM achieved **`90.15%`** accuracy (`0.4664` macro-F1) vs Qwen's **`73.36%`** (`0.3875` macro-F1), while running in **`3.85 ms` CPU** vs Qwen's **`70.74 ms` GPU** (`18.4x` faster) with `0` extra LLM VRAM (`5.94 GB` if Qwen is loaded separately).

**Q2. On `base_eval_50`, why did `baseline_a_generative_router` (`74.0%` routing acc, `80.0%` strict) outperform `full_dora` baseline (`48.0%` routing acc, `60.0%` strict), and did candidate `v2_domain_subcentroids @ 0.40` close that gap?**  
**A:** On `base_eval_50`, Qwen zero-shot correctly recognized `37/40` `DIRECT` commands (`74.0%` route accuracy), whereas baseline `v1 @ 0.30` suffered `12/40` false abstentions from multi-domain centroid dilution (`60.0%` strict). In `v7`, candidate `v2_domain_subcentroids @ 0.40` cut false abstentions `12/40 -> 4/40` and lifted `full_dora` to **`74.00%`** strict (`68.0%` routing acc) at `1100.1 ms` vs `1292.1 ms`.

**Q3. Can generative routing (`Qwen2.5-3B` with adapter disabled) share the executor's GPU weights at zero extra VRAM?**  
**A:** Yes—`Pipeline._generative_route()` uses `with self.model.disable_adapter():` on the already loaded `Qwen2.5-3B` executor (`6.324 GB` peak VRAM for both `full_dora` and `baseline_a`). However, it still adds **`~73.8 ms`** GPU generation overhead per query (`~20x` slower than MiniLM CPU) and drops CLINC abstention accuracy from `90.15%` to `73.36%`.

---

## Topic 2: Why MiniLM (`all-MiniLM-L6-v2`)?

**Q4. Why choose `all-MiniLM-L6-v2` over larger embedding models (e.g., BGE-large or E5-large)?**  
**A:** `all-MiniLM-L6-v2` produces 384-dimensional embeddings (`~22M` parameters), executes in **`1.99–3.85 ms` on CPU** and **`1.06–1.77 ms` on GPU**, and consumes negligible memory alongside a 3B LLM. Larger embedding models were not benchmarked—**`Requires confirmation`** regarding whether alternative lightweight encoders were screened before `router/semantic_router.py` was written.

**Q5. Doesn't using `all-MiniLM-L6-v2` for both `SemanticRouter` and the `cos >= 0.85` leakage filter invalidate benchmark independence?**  
**A:** Yes, partially. We explicitly disclose in `docs/LIMITATIONS.md` that using the same embedding backbone as a leakage filter is an **empirical heuristic, not formal proof of distributional independence** (`prepare_benchmark_pool_v2.py`). Filtering `46/453` CLINC items removed only direct embedding-space collisions against anchors and training templates.

**Q6. Why use mean prototype cosine similarity instead of nearest-neighbor (`max`) anchor similarity or a learned classifier?**  
**A:** Mean normalized prototypes (`SemanticRouter._prototype()`) offer training-free, zero-shot calibration via a single threshold (`0.30`). In Step 4 (`LinearHeadRouterV1`), we explicitly tested a learned `nn.Linear(384, 3)` head trained with 5-fold grouped CV (`803` items): while it raised in-domain validation (`0.5021` vs `0.4749`) and test (`0.5562` vs `0.5481`) macro-F1, it collapsed `DIRECT` (`0/8`) and `DECOMPOSE` (`0/2`) on `clinc150` test (`0.3187` macro-F1 vs Prototype's `0.4664`). Max-anchor (`k-NN`) similarity was not tested—**`Requires confirmation`**.

---

## Topic 3: Why Qwen2.5-3B (`Qwen/Qwen2.5-3B-Instruct`)?

**Q7. Why select a 3B-parameter model instead of a 0.5B–1.5B or 7B–8B model?**  
**A:** `Qwen2.5-3B-Instruct` fits comfortably in `float16` (~`6.03–6.32 GB` peak VRAM) on an RTX 4000 Ada (`20 GB`) and target consumer GPUs while supporting native `<tool_call>` JSON chat templates. Direct empirical ablation against 1.5B or 7B executors was not run in this repository—**`Requires confirmation`** if earlier pilot screening eliminated other sizes.

**Q8. Why does `base_qwen_single_agent` show `11.895 GB` peak VRAM on `generalization_45` vs `6.034 GB` in `unified_v2`?**  
**A:** In `evaluation/evaluate_pipeline_baselines.py` (`--suite generalization`), `lora_model` is loaded first (`6.324 GB`) and deleted before loading `base_model` in the same Python process (`torch.cuda.max_memory_allocated()` without resetting peak stats after `del lora_model` / residual CUDA allocator caching), whereas standalone `evaluate_lora_qwen.py --base-only` runs in a clean process (`6.034–6.035 GB`). Thus `6.035 GB` is the true standalone base model peak allocation.

**Q9. Does `Qwen2.5-3B` + LoRA generalize without memorizing `dora_train.jsonl`?**  
**A:** On `dora_test` (`n=80`, paraphrasing `13` scenarios), strict overall accuracy is `87.5%` (`96.55%` tool exec), which reflects in-template fit. To test true non-templated generalization, we constructed `generalization_eval_45.json` (`0` template prefix/exact overlap, max 4-gram Jaccard `0.1429`, max MiniLM cos `0.8331`), where Epoch-1 LoRA still beat Base Qwen by **`+26.67` pts** (`80.00%` vs `53.33%`).

---

## Topic 4: Why LoRA (QLoRA Epoch-1 Adapter)?

**Q10. Why fine-tune with QLoRA (`r=16, alpha=32`) instead of full fine-tuning or zero-shot prompting?**  
**A:** On `base_eval_50`, zero-shot Base Qwen achieved `68.0%` strict accuracy (`65.0%` exact args due to non-ISO date/time formatting and missing clarifications), while Epoch-1 LoRA reached **`80.0%`** (`+12.0` pts) and jumped from `53.33% -> 80.00%` (`0% -> 70%` clean unsupported refusal) on `generalization_45`. QLoRA keeps trainable adapter weights small (~`checkpoints/dora_lora/best_adapter`) on 4-bit NF4 base weights during training. Full fine-tuning was not run.

**Q11. Why stop at Epoch 1 (`best_adapter`) when training was configured for 3 epochs?**  
**A:** `checkpoints/dora_lora/epoch_history.json` shows severe validation overfitting after Epoch 1: validation cross-entropy loss rose from **`0.1264` (Epoch 1)** to `0.1904` (Epoch 2) and `0.1991` (Epoch 3) while training loss collapsed (`0.2059 -> 0.0020 -> 0.0003`). Selecting Epoch 1 prevented memorization.

**Q12. Why did LoRA only achieve `20.0%` clean refusal on `dora_test` unsupported requests (`80.0%` bogus-parameter requests)?**  
**A:** In `unified_v2` evaluation on `dora_test`, LoRA emitted `0%` inappropriate tool calls and `100%` refusal phrases, yet appended follow-up questions/parameter requests (e.g., asking for an email address or file path despite no email tool existing) on `8/10` cases (`results/unified_v2/unsupported_cases_review.csv`), likely due to the strong `clarification` pattern learned from `120` clarification examples in `dora_train.jsonl`.

---

## Topic 5: Why a Rule-Based Decomposer?

**Q13. Why use regex splitting (`split_compound_request()`) instead of an LLM query-decomposition agent?**  
**A:** Deterministic regex splitting executes in **`< 0.02 ms`** CPU (`mean 0.008–0.011 ms`), introduces zero extra model latency or hallucination risk, and avoids recursively prompting a 3B LLM before tool execution.

**Q14. What are the verified failure modes of the keyword pre-check + rule-based splitter?**  
**A:** Two concrete flaws: (1) `\band\b` in `DECOMPOSE_MARKERS` triggers **false-positive `DECOMPOSE` routes** on noun-phrase conjunctions (e.g., `"research and development"`, accounting for `8/22` `DIRECT` errors on in-domain test); although `split_compound_request()` protects `"research and development"` from splitting (`1` chunk passed to executor), the router still misclassifies the label as `DECOMPOSE`; (2) `GEN_MUL_09` on `generalization_45` failed multi-tool execution when a compound boundary was missed or second sub-query failed.

**Q15. If `split_compound_request()` returns 1 chunk on `"research and development"`, why does end-to-end execution still work?**  
**A:** Because `Pipeline.handle()` passes `[text]` to the executor when `split_compound_request()` does not find an `\band <action_verb>\b` boundary, allowing single-tool execution (`tool_selection=92–97.5%`)—though router classification accuracy (`DECOMPOSE` vs `DIRECT`) penalizes the upstream misroute.

---

## Topic 6: Why BFCL (`data/BFCL/`)?

**Q16. Why are 25+ BFCL v3 JSON files (`data/BFCL/`) in the repository if none of the final tables report BFCL scores?**  
**A:** BFCL v3 files were downloaded early via `download_bfcl.py` as reference/planned evaluation scope. During thesis scoping (Dec 9–10), the BFCL evaluation slice was cut to prioritize completing frozen custom in-domain, CLINC150, `base_eval_50`, and non-templated `generalization_45` evaluations cleanly.

**Q17. Were any BFCL examples used in training `dora_lora` or calibrating `SemanticRouter`?**  
**A:** No—verified in `training/prepare_dora_dataset.py` and `training/train_dora_lora_fixed.py`: training used exclusively the `640` synthetic dialogues across DORA's 25 tool schemas.

**Q18. Did BFCL inspire DORA's `<tool_call>` AST / schema validation design?**  
**A:** **`Requires confirmation`**—`evaluation/schemas/tool_schemas.py` and `evaluate_lora_qwen.py` validate OpenAI/Qwen JSON function-call schemas directly against DORA's 5 productivity domains; whether early schema conventions drew directly from BFCL v3's AST rubric is not documented in source comments.

---

## Topic 7: Why Custom Benchmarks (`base_eval_50`, `constructed_in_domain`, `generalization_45`)?

**Q19. Why build custom 50-, 90-, and 45-case datasets rather than evaluating purely on public benchmarks?**  
**A:** Public benchmarks like CLINC150 contain predominantly out-of-domain intents (`96.4% CONDITIONAL`), lacking balanced multi-step tool chains (`DECOMPOSE`), missing-parameter traps (`CONDITIONAL` `missing_info`), and noun-phrase `"and"` traps mapped to DORA's 25 executable schemas. Using CLINC alone cannot measure `DIRECT` vs `DECOMPOSE` execution accuracy.

**Q20. Isn't evaluating on benchmarks authored by your own project biased (`constructed_in_domain`, `generalization_45`)?**  
**A:** Yes—this is explicitly acknowledged in `docs/LIMITATIONS.md`. Mitigation steps included: (1) blind human verification of all `90` in-domain queries (`4/90` authored labels overridden by human labels), (2) programmatic zero-overlap verification on `generalization_45` (`0` template prefixes, max 4-gram Jaccard `0.1429`, max MiniLM cos `0.8331`), and (3) reporting CLINC150 separately without pooling.

**Q21. Why does `dora_test` (`n=80`) show higher strict accuracy (`87.5%`) than `base_eval_50` (`80.0%`) and `generalization_45` LoRA (`80.0%`)?**  
**A:** Verified in `training/prepare_dora_dataset.py`: `dora_test.jsonl` consists of prefix paraphrases of only `13` underlying scenarios drawn from the same template distribution as `dora_train.jsonl`, whereas `generalization_45` uses natural non-templated dates and unseen phrasing (`0` prefix matches).

---

## Topic 8: Annotation Reliability

**Q22. Phi-3.5 and Mistral-7B achieved only `kappa = 0.0071–0.0214` (CLINC) and `0.0731–0.1232` (in-domain). Doesn't this prove LLM annotation failed?**  
**A:** It proves **low inter-model consistency between small local models** (Phi-3.5 systematically over-predicted `CONDITIONAL` [`57/90` in-domain]; Mistral over-predicted `DIRECT` [`55/90`]), which directly justified **not** trusting raw LLM consensus as ground truth and performing `100%` human verification on all `90` in-domain cases (`130` human-verified items total). On CLINC `llm_agreed` (`25` spot-checked items), both passes agreed and matched human labels **`25/25` (`100.0%`)**.

**Q23. Why did Mistral-7B produce `135/497` `invalid_label` rows in `v4`, and did `v5` normalization cheat?**  
**A:** All `135` rows were valid JSON where Mistral wrote `CONDITIONAL` sub-reason strings (`non_action_or_query`: `97`, `unsupported_capability`: `38`) into `"label"`. `v5` preserved `v4` untouched, applied the exact four-reason mapping symmetrically to both passes (`0` mapped in Pass 1, `135` in Pass 2), and reported both `strict (invalid=disagree)` and `normalized` kappa side-by-side (`scripts/normalize_and_adjudicate_v5.py`).

**Q24. How reliable are the `llm_majority` CLINC labels (`n=66`, `46` in test) broken by `v1` auto-drafts?**  
**A:** `v1` used CLINC `original_label` lookup tables (`scripts/generate_clinc_draft_annotations.py`), making it non-independent. In the human spot-check, `llm_majority` matched human labels `14/15` (`93.33%`, Wilson CI `[70.18, 98.81]`) vs `25/25` (`100.0%`) for `llm_agreed`. On `clinc150` test, `llm_majority` (`n=46`) held `7/8` of all `DIRECT` items and lowered router accuracies (`71.74%` MiniLM vs `94.53%` on `llm_agreed`), showing those `46` borderline cases remain noisier.

---

## Topic 9: Label Leakage

**Q25. Did you inspect `v5` blind CSVs containing `_(dir|con|dec)_` before completing `v6` human labelling?**  
**A:** Yes—this is transparently documented in `reports/blind_files_audit_2026-12-10.md` and `docs/LIMITATIONS.md`. When `v5` ID leakage was caught, `v5` files were marked `LEAKED`, re-shuffled with `seed=20261210` into opaque `IND-`/`CLN-` IDs (`v6`), and labelled blindly—but prior exposure means `v6` cannot be claimed as strictly naive double-blind annotation.

**Q26. How did Step 4's Linear-Head CV prevent paraphrase/template leakage across folds?**  
**A:** `scripts/step4_linear_head_experiment.py` clustered all `803` train+validation items using `Union-Find` over training `group_id` (`104` scenario groups), CLINC `original_label`, exact normalized text, and **`cos >= 0.80` MiniLM similarity** (`19` cosine merges, `1` cross-source merge), then asserted zero group intersection across all 5 `StratifiedGroupKFold` splits.

**Q27. Did test-set predictions or test labels ever influence threshold `0.30` or `LinearHeadRouterV1`?**  
**A:** No. `evaluation/evaluate_router.py --mode test` enforces `benchmark_manifest.json["status"] == "frozen"` plus SHA-256 verification before loading test data; threshold `0.30` (Step 2) and `LinearHeadRouterV1` (`weight_decay=0.1`, Step 4) were locked exclusively on validation/CV before Step 5 ran `--mode test` **once**.

---

## Topic 10: Threshold Selection

**Q28. Why retain `0.30` when `0.20` gave higher in-domain validation macro-F1 (`0.4936` vs `0.4749`) and `0.25` gave highest mean macro-F1?**  
**A:** Under Step 2's decision rule (`paired bootstrap n_boot=2000`), `0.25` (`+0.0150`, 95% CI `[-0.0718, +0.1137]`) and `0.20` (`+0.0187`, `[-0.1101, +0.1508]`) failed to demonstrate a statistically non-zero gain on `n=30` in-domain validation while **significantly degrading** `clinc150` validation (`-0.0067` `[-0.0135, -0.0013]` and `-0.0152` `[-0.0250, -0.0068]`).

**Q29. Was macro-F1 pre-registered as the threshold selection criterion before the initial sweep?**  
**A:** No—honestly disclosed in `threshold_decision_step2_v6.json` and `docs/LIMITATIONS.md`: macro-F1 was adopted after inspecting the initial validation sweep results rather than pre-declared beforehand.

**Q30. What is the real operational effect of moving from `0.40` to `0.30` in the end-to-end pipeline?**  
**A:** On `base_eval_50`, strict overall accuracy rose from `44.0%` (`0.40`) to `60.0%` (`0.30`) with `100.0%` safe no-tool maintained; on `generalization_45`, strict overall accuracy rose from `64.44%` to `71.11%` (`44.0% -> 68.0%` sim exec), while `1` unsafe pass-through appeared (`safe_no_tool` `100.0% -> 95.0%`).

---

## Topic 11: Baseline Fairness

**Q31. Did all three end-to-end pipeline conditions receive identical inputs, tool schemas, and scoring rules?**  
**A:** Yes—verified in `evaluation/evaluate_pipeline_baselines.py`: `full_dora`, `baseline_a_generative_router`, and `baseline_b_single_agent` loop over the exact same `base_eval_50` / `generalization_45` JSON cases, use the exact same `Qwen2.5-3B` + Epoch-1 LoRA checkpoint, 25 `dora_tools.jsonl` definitions, `SimulatedToolRuntime`, and strict scorer.

**Q32. Why did `baseline_a` (`generative_router`) disable the LoRA adapter during routing?**  
**A:** Because LoRA was fine-tuned on tool calling/clarification formatted with 25 tools (`dora_tools.jsonl`), NOT on outputting bare `"DIRECT | CONDITIONAL | DECOMPOSE"` strings (`with self.model.disable_adapter():` restores base `Qwen2.5-3B-Instruct` instruction-following for zero-shot 3-way classification).

**Q33. Why wasn't `LinearHeadRouterV1` compared inside `evaluate_pipeline_baselines.py`?**  
**A:** `LinearHeadRouterV1` was an isolated Step 4 routing experiment. Because it collapsed `DIRECT` and `DECOMPOSE` to `0.00` F1 on `clinc150` test (`0.3187` macro-F1 vs Prototype's `0.4664`), deploying it inside `full_dora` was unnecessary and counterproductive.

---

## Topic 12: Latency Measurement

**Q34. How did you measure CPU/GPU latency and prevent cold-start distortion?**  
**A:** Both `evaluate_router.py` and `evaluate_pipeline_baselines.py` execute warm-up calls before timing, wrap GPU generation in `torch.cuda.synchronize()`, measure wall time with `time.perf_counter()`, and report `mean`, `median`, and `p95` separately per component (`router`, `splitter`, `executor`, `runtime`, `total`).

**Q35. Before Task 1, why didn't MiniLM's `3 ms` speed reduce `full_dora` end-to-end `total_ms` on `base_eval_50`?**  
**A:** Because `Pipeline.handle()` originally invoked `_run_executor()` even on `CONDITIONAL` routes before discarding tool calls. After fixing Task 1 (`short_circuit_conditional=True`), any query routed to `CONDITIONAL` avoids the 3B LLM (`executor_ms = 0.0`—measured in the `v3_shortcircuit` rerun).

**Q36. Why shouldn't your workstation latency (`RTX 4000 Ada`) be reported as mobile edge latency?**  
**A:** An RTX 4000 Ada (`20 GB` VRAM) + 28-core desktop CPU has far higher compute bandwidth than a smartphone SoC or Raspberry Pi. Results demonstrate relative speedups (`MiniLM CPU ~3.85 ms` vs `Qwen GPU ~70.74 ms`), not absolute phone runtime—real mobile hardware benchmarking remains future work (`Requires confirmation` on target deployment device).

---

## Topic 13: End-to-End Execution Accuracy

**Q37. Under `v1_baseline (0.30)`, `full_dora` scored lower strictly than `single_agent` (`60.0%` vs `80.0%` `base50`; `71.11%` vs `80.0%` `gen45`). What changed under the `v7` candidate (`v2_domain_subcentroids @ 0.40`)?**  
**A:** Baseline `v1` suffered false abstentions from averaging `39` multi-domain `DIRECT` anchors (`12/40` `base50`, `7/25` `gen45`). Candidate `v2_domain_subcentroids @ 0.40` (selected strictly on validation) cut false abstentions to `4/40` (`base50` -> `74.00%` strict) and `4/25` (`gen45` -> **`80.00%`**, tying `lora_single_agent` with `100.0%` clean refusal vs `70.0%` and `30.3%` lower mean latency `1081.6 vs 1552.2 ms`). On `base50`, `4` remaining false abstentions and `1` `\band\b` splitter miss (`CAL05`) leave a `6 pp` gap vs single-agent (`74.0%` vs `80.0%`).

**Q38. Why was `overall_action_accuracy` (`94.0%`) in early logs dropped in favor of `overall_strict_action_accuracy` (`68.0%`)?**  
**A:** Legacy `overall_action_accuracy` credited `create_event(date="December 10, 2026")` as correct just for choosing `create_event`, ignoring invalid non-ISO dates and wrong arguments (`exact_arg = 60.0%`). `unified_v2` enforces exact arguments, ISO `YYYY-MM-DD`/`HH:MM` schema validity, and clean refusal without bogus parameter requests.

**Q39. Does `SimulatedToolRuntime` verify real file/calendar side effects?**  
**A:** No—it validates typed schema constraints and executes deterministic in-memory state updates (`create`, `list`, `update`, `delete`, `complete`, `move`, `rename`), which isolates model accuracy from OS/permission failures; persistence/OS integration is future work.

---

## Topic 14: Privacy

**Q40. What evidence backs DORA's "privacy-preserving" claim?**  
**A:** Zero cloud API keys, zero network SDK imports (`openai`, `anthropic`, `google.generativeai`) exist in `dora/`, `router/`, or `evaluation/`, and all inference (`all-MiniLM-L6-v2` + `Qwen2.5-3B-Instruct` + LoRA) executes locally. No telemetry or remote API calls occur during `Pipeline.handle()`.

**Q41. Are the dataset annotation tools also private/local?**  
**A:** Yes—Pass 1 (`Phi-3.5-mini-instruct`) and Pass 2 (`Mistral-7B-Instruct-v0.3` 4-bit) ran 100% locally on the RTX 4000 Ada GPU (`scripts/run_llm_annotation_passes.py`). Model weights were fetched from HuggingFace Hub during initial setup caching.

**Q42. What sensitive/restricted files exist in the repo and how are they protected for GitHub release?**  
**A:** `evaluation/router_benchmark/private/` (`chmod 700` dir, `chmod 600` files mapping `IND-`/`CLN-` to source IDs and authored keys), `internal/`, `checkpoints/`, `logs/`, and `dora_env/` are explicitly excluded via `.gitignore` and omitted from all public documentation.

---

## Topic 15: Offline Operation

**Q43. Can `Pipeline.handle()` run with the network cable unplugged?**  
**A:** Yes, once `Qwen/Qwen2.5-3B-Instruct` and `sentence-transformers/all-MiniLM-L6-v2` are present in the local HuggingFace cache (`HF_HUB_OFFLINE=1`). Full cold-start network-disabled container testing (`HF_HUB_OFFLINE=1`) was not formally re-executed as an isolated test—**`Requires confirmation`**.

**Q44. Why does `scripts/run_llm_annotation_passes.py` log `Fetching 21 files` if running locally?**  
**A:** `transformers`/`huggingface_hub` prints shard index checks against the local HF cache (`3000–4000 it/s`, sub-millisecond cache hits) rather than external downloads after initial cache warm-up.

---

## Topic 16: Generalization

**Q45. How do you know `generalization_eval_45.json` isn't memorized from `dora_train.jsonl`?**  
**A:** Verified programmatically in `evaluation/datasets/generalization_overlap_report.json`: `0` shared scenario prefixes, `0` exact duplicates, max 4-gram Jaccard **`0.1429`**, and max MiniLM cosine **`0.8331`** (`< 0.85`). LoRA still outperforms Base Qwen `80.00% -> 53.33%` (`+26.67` pts) on this set.

**Q46. Why did MiniLM Prototype achieve only `56.67%` on in-domain test vs `90.15%` on CLINC test?**  
**A:** `DIRECT` and `CONDITIONAL` boundaries in personal productivity commands often differ by a single missing slot (`"Move my slides to archive"` vs `"Move drafts/chapter2.tex to submitted/chapter2.tex"`), which produces very close sentence-level MiniLM cosine embeddings across `DIRECT` vs `CONDITIONAL` prototypes, whereas CLINC's out-of-domain intents (flights, banking, cooking) sit cleanly below `0.30` similarity.

**Q47. Could semantic router performance generalize better with more diverse `DIRECT`/`CONDITIONAL` anchors or a non-linear MLP head?**  
**A:** Likely yes, especially with negative out-of-domain samples included cleanly—however, per strict protocol we froze `semantic_router.py` anchors (`combined_anchors_sha256: 98a335d1...`) and rejected tuning on test data, leaving anchor expansion or larger training corpora for future work.

---

## Topic 17: Research Novelty

**Q48. What is the defensible thesis contribution considering both baseline `v1 (0.30)` and candidate `v2 (0.40)` results?**  
**A:** An honest, reproducible empirical characterization of on-device routing–execution tradeoffs: (1) MiniLM routing rejects OOD queries at `< 4 ms` CPU (`90.15%–90.51%` vs `73.36%` Qwen), (2) Epoch-1 QLoRA lifts 3B strict execution `+12` to `+27` pts (`unified_v2`), and (3) diagnosing `DIRECT` centroid dilution on validation led to `v2_domain_subcentroids @ 0.40`, matching `lora_single_agent` (`80.00%`) on non-templated queries at `100.0%` clean refusal and `30.3%` lower latency—while candidly reporting non-significant standalone test macro-F1 differences, `\band\b` traps, and LinearHead OOD collapse.

**Q49. Why compare Keyword-only, MiniLM Prototype, LinearHead v1, and Zero-Shot Qwen rather than just MiniLM vs Qwen?**  
**A:** Keyword-only (`0.002 ms`) exposes how much accuracy comes purely from regex/lexicon cues (`93.07%` CLINC, `63.33%` in-domain with weak `DIRECT` recall `36.36%`), while LinearHead v1 (`Step 4`) tests whether supervised training on synthetic structure solves prototype limitations (revealing the CLINC collapse tradeoff).

**Q50. Is two-pass local LLM annotation with tie-breaking a methodological contribution or just dataset prep?**  
**A:** It serves both as dataset construction and as an empirical cautionary finding (`kappa=0.02–0.12` between 3.8B and 7B local models, Mistral's `135/497` sub-reason label confusion, and why `human_verified` anchor subsets remain essential).

---

## Topic 18: Limitations

**Q51. Why are confidence intervals on `constructed_in_domain` (`n=60` test, `n=30` val) so wide (`±11–16` pts)?**  
**A:** Sample size `n=30` / `60` is inherently underpowered for small effect sizes (`<5%` differences between `56.67%` and `61.67%` cannot reach statistical significance). Collecting hundreds of real user productivity commands was outside single-semester thesis scope.

**Q52. Why did you only run QLoRA training with a single seed (`42`)?**  
**A:** Time/compute scoping focused on strict evaluation rigor and preventing test leakage rather than multi-seed training variance; single-seed training variance remains an explicit limitation (`docs/LIMITATIONS.md`).

**Q53. If an examiner asks why energy/battery savings aren't reported in Watts or Joules, how do you answer?**  
**A:** No hardware power meter (`nvidia-smi` power draw integration or mobile battery telemetry) was logged; therefore we report **latency (ms)** and **avoided LLM invocations**, never claiming unmeasured energy figures.

**Q54. What happens if `EVALUATOR` checks `dora_tools.jsonl` with different tool descriptions?**  
**A:** `evaluation/evaluate_lora_qwen.py` (`build_tools()`) asserts byte/structural equality against `training/datasets/dora_tools.jsonl` (`DORA tool: <name>`) and raises `ValueError` if mismatched—preventing the training-vs-evaluation prompt skew that inflated legacy `lora_qwen_heldout` scores.
