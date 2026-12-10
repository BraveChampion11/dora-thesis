# DORA — Research Overview

## 1. Problem Statement & Motivation

Personal productivity assistants must translate natural-language commands into typed API calls (calendar, reminders, notes, tasks, files) while safely handling incomplete, ambiguous, unsupported, or multi-step requests. Sending all queries to cloud APIs creates privacy risks, whereas running a large generative LLM indiscriminately on-device introduces latency, memory pressure, and uncontrolled hallucinated tool calls when queries fall outside supported tools.

**DORA (Discriminative On-device Routing Agent)** investigates whether placing a lightweight discriminative sentence-embedding router (`all-MiniLM-L6-v2`) in front of a compact fine-tuned local tool-calling model (`Qwen/Qwen2.5-3B-Instruct` + Epoch-1 QLoRA) improves the accuracy–latency–safety tradeoff relative to zero-shot generative routing or single-agent tool calling—with zero cloud API dependencies at runtime.

---

## 2. Core Research Questions

1. **RQ1 (Discriminative vs. Generative Routing Efficiency & Abstention):** Does a lightweight discriminative embedding router (`all-MiniLM-L6-v2`) classify requests into `DIRECT`, `CONDITIONAL`, and `DECOMPOSE` more accurately and faster than zero-shot `Qwen2.5-3B-Instruct` routing across both in-domain tasks and out-of-domain (`clinc150`) queries?
2. **RQ2 (Compact Fine-Tuned Tool Execution):** Does Epoch-1 QLoRA fine-tuning of `Qwen2.5-3B-Instruct` on structured productivity dialogues (`dora_train.jsonl`, `n=640`) improve strict argument/schema accuracy and safe no-tool behavior over un-tuned `Qwen2.5-3B-Instruct` on both `base_eval_50` and non-templated `generalization_45`?
3. **RQ3 (End-to-End Routing–Execution Tradeoff):** How does discriminative routing affect end-to-end strict completion accuracy, safety (`safe_no_tool_rate`), and stage-level latency relative to generative routing and direct single-agent execution?

---

## 3. Summary of Scientific Findings

- **Out-of-Domain Abstention Advantage (RQ1):** On frozen `clinc150` test (`n=274`), Baseline MiniLM (`v1 @ 0.30`) achieves **`90.15%`** accuracy (`0.4664` macro-F1) in `3.85 ms` CPU (`v6`) / `2.37 ms` (`v7`), beating zero-shot Qwen (`73.36%`, `0.3875` macro-F1, `70.74 ms` GPU, `5.94 GB` VRAM). Candidate **`v2_domain_subcentroids @ 0.40`** (`v7`) lifts CLINC Macro-F1 to **`0.5385`** (`90.51%` Acc, `DIRECT` recall `0.250 -> 0.625`, `2.33 ms` CPU).
- **In-Domain Boundary Sensitivity (RQ1):** On `human_verified` in-domain test (`n=60`), Baseline `v1` (`56.67%`, `0.5481` F1) and Candidate `v2` (`56.67%`, `0.5391` F1, `CONDITIONAL` recall `0.35 -> 0.25`) tie in accuracy and trail Keyword-only (`63.33%`, `0.6194` F1) and Qwen ZS (`61.67%`, `0.5544` F1) within overlapping 95% CIs (`[45%, 68%]`); paired bootstrap macro-F1 differences between `v2` and `v1` on test (`n=274`, `n=60`) are **not statistically significant**. LinearHead v1 (`Step 4`) reached `0.5562` in-domain test F1 yet collapsed minority classes on `clinc150` (`0.3187` F1).
- **Executor Fine-Tuning Gains & Safety Caveat (RQ2):** Epoch-1 QLoRA boosts strict overall accuracy from `68.0% -> 80.0%` (`base_eval_50`), `70.0% -> 87.5%` (`dora_test`, 13 scenarios), and `53.33% -> 80.00%` on unseen non-templated `generalization_45` (`+26.67` pts), while keeping inappropriate tool execution at `0.0%` on `base50`/`dora_test`—though unsupported clean refusal without bogus follow-up parameter prompts on `dora_test` remains `20.0%` (`80.0%` bogus-parameter solicitation).
- **End-to-End Safety vs. Recall Tradeoff (RQ3):** Under `v1_baseline (0.30)` with `CONDITIONAL` short-circuiting (`v3_shortcircuit`), DORA suppresses inappropriate execution (`95.0%` safe no-tool on `generalization_45`, `100.0%` on `base50`) and cuts latency, but loses recall (`60.00%` `base50`, `71.11%` `gen45`) due to `DIRECT` centroid dilution. Candidate **`v2_domain_subcentroids @ 0.40`** (`v7`) cuts executable false abstentions by `-66.7%` on `base50` (`12/40 -> 4/40`, raising strict accuracy to **`74.00%`** at `1100.1 ms` vs `1217.4 ms` single-agent) and **`-42.9%`** on `generalization_45` (`7/25 -> 4/25`), matching `lora_single_agent` strict accuracy (**`80.00%` vs `80.00%`**) with **`100.0%` unsupported clean refusal** (vs `70.0%`) and **`30.3%` lower mean latency (`1081.6 ms` vs `1552.2 ms`)**.
