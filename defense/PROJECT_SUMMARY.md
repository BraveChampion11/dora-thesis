# DORA — Thesis Defense Project Summary

## Identity
- **Title:** DORA — Discriminative On-Device Routing Agent
- **Author:** Tehami Azmat (24i-7616) · **Supervisor:** Dr. Mehreen Alam
- **Program:** MS AI, FAST-NUCES Islamabad · **Completion Target:** Dec 15, 2026

## One-Paragraph Elevator Pitch
DORA is a zero-cloud, fully local personal productivity assistant (`Calendar`, `Reminders`, `Notes`, `Tasks`, `Files`; 25 typed tools) combining a lightweight discriminative `all-MiniLM-L6-v2` router (`DIRECT`, `CONDITIONAL`, `DECOMPOSE`), a deterministic regex compound splitter, a schema/safety gate (`requires_approval`), and a `float16` `Qwen2.5-3B-Instruct` executor with an Epoch-1 QLoRA adapter. On the frozen benchmark (`v6`, `n=497`), baseline `v1 @ 0.30` rejects out-of-domain queries (`clinc150` test, `n=274`) at `90.15%` accuracy (`0.4664` macro-F1), vs zero-shot `Qwen2.5-3B` (`73.36%`, `70.74 ms` GPU); candidate `v2_domain_subcentroids @ 0.40` (`v7`, selected strictly on validation) reaches **`90.51%`** (`0.5385` macro-F1; standalone test paired deltas vs baseline are not statistically significant). End-to-end (`v7`, `short_circuit_conditional=True`), candidate DORA reaches **`74.00%`** strict accuracy on `base_eval_50` (`60.00%` baseline) and **`80.00%`** on non-templated `generalization_45` (`71.11%` baseline)—matching `lora_single_agent` (`80.00%`) at **`100.0%` unsupported clean refusal** (vs `70.0%`) and **`30.3%` lower mean latency** (`1081.6` vs `1552.2 ms`).

## Four Architectural Layers
1. **Discriminative Router (`router/semantic_router.py` baseline `v1 @ 0.30`; `router/semantic_router_variants_v1.py` candidate `v2_domain_subcentroids @ 0.40`)**: Whole-word `DECOMPOSE_MARKERS` pre-check + cosine similarity vs L2-normalized prototypes (`5` `DIRECT` domain sub-centroids in candidate `v2` vs single diluted centroid in `v1`).
2. **Compound Splitter & `CONDITIONAL` Short-Circuit (`dora/pipeline.py`)**: Protects noun-phrase conjunctions during splitting (`split_compound_request`), short-circuits `CONDITIONAL` routes before calling the 3B executor (`short_circuit_conditional=True`), and flags destructive tools (`requires_approval=True`).
3. **Fine-Tuned Local Executor (`Qwen2.5-3B-Instruct` `float16` + Epoch-1 QLoRA adapter)**: Generates `<tool_call>` JSON blocks across all 25 `dora_tools.jsonl` definitions (`float16`, greedy `do_sample=False`).
4. **Strict Schema Validator & In-Memory Runtime**: Validates required/optional keys, ISO dates (`YYYY-MM-DD`), 24h times (`HH:MM`), priority enums, and `update_*` payload constraints before simulated execution.
