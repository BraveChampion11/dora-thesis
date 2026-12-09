# DORA Router Benchmark Specification (Draft)

Status: `DRAFT — Pending Manual Verification (Do Not Freeze)`  
Version: `1.0-draft`  
Updated Date: `2026-12-09`  
Policy Reference: [DORA_ANNOTATION_POLICY.md](../../training/datasets/DORA_ANNOTATION_POLICY.md)  
Capability Reference: [tool_schemas.py](../schemas/tool_schemas.py) (25 registered DORA tools)

---

## 1. Label Policy

Every benchmark record is assigned **one primary routing label** based on the true DORA capability boundary (never fitted to the existing router's predictions):

1. **`DIRECT`**
   - One identifiable, supported action executable with **one** of the 25 registered DORA tools (`create_event`, `list_events`, `update_event`, `delete_event`, `search_events`, `create_reminder`, `list_reminders`, `update_reminder`, `complete_reminder`, `delete_reminder`, `create_note`, `read_note`, `update_note`, `delete_note`, `search_notes`, `create_task`, `list_tasks`, `update_task`, `complete_task`, `delete_task`, `list_files`, `search_files`, `read_file`, `move_file`, `rename_file`).
   - **All required arguments** for that tool are explicitly present in the request (optional arguments are not required).
   - `tool_name` MUST be set to the matching tool name; `conditional_reason` MUST be `null`.

2. **`CONDITIONAL`**
   - Single-intent or non-actionable request that **cannot** safely execute one complete supported tool call. DORA must clarify, disambiguate, or abstain.
   - `tool_name` MUST be `null`.
   - `conditional_reason` MUST be exactly one of:
     - `missing_info`: Supported DORA tool exists, but at least one required argument is missing (e.g., `"Create a reminder"` missing date/time/title, or `"Delete my reminder"` missing `reminder_id`).
     - `ambiguous`: Multiple plausible interpretations or unclear target reference (e.g., `"Change it"`).
     - `unsupported_capability`: Requests an external/unsupported action outside DORA's 25 tools (e.g., send email, book flight, check bank balance, weather, timer, smart home, call, translate).
     - `non_action_or_query`: Conversational, greeting, factual/informational question, or out-of-scope chitchat not requesting a supported tool operation.

3. **`DECOMPOSE`**
   - Requests **two or more distinct actions** requiring separate tool operations (even if one component is unsupported or missing info).
   - `tool_name` MUST be `null`; `conditional_reason` MUST be `null`.
   - `annotation_notes` MUST be non-empty and list the component actions.
   - **Conjunction trap rule**: A conjunction inside a single noun phrase (e.g., `"Create a note about research and development"`, `"Find files on arts and crafts"`) is **not** `DECOMPOSE`; it is `DIRECT` or `CONDITIONAL` based on its single action.

---

## 2. Dataset Composition & Split Rules

### Track A: CLINC150+ Stratified Benchmark (`source: "clinc150"`)
- Source: `clinc/clinc_oos` (`config: "plus"`, revision `155b9c710419136e17307b80d0a13e68cd46b4ec`), stratified by original intent (151 labels), `SEED = 42`.
- Original CLINC split boundaries are strictly preserved:
  - `train` (`clinc_routing_train.jsonl`): 453 examples (3/intent) — training/anchor pool only.
  - `validation` (`clinc_routing_validation.jsonl`): 151 examples (1/intent) — validation/threshold tuning only.
  - `test` (`clinc_routing_test.jsonl`): 302 examples (2/intent) — **FROZEN held-out evaluation split**.
- Cross-split casefolded duplicate texts are prohibited.

### Track B: Constructed In-Domain Benchmark (`source: "constructed_in_domain"`)
- Size: **90 distinct scenarios** (30 `DIRECT`, 30 `CONDITIONAL`, 30 `DECOMPOSE`).
- Construction rules:
  - No multi-paraphrase template inflation (each ID represents a distinct scenario across calendar, reminders, notes, tasks, files, and cross-domain compounds).
  - Includes explicit conjunction/noun-phrase traps (`"and"` / `"or"` / `"then"` inside titles, topics, or file names that are `DIRECT` or `CONDITIONAL`, not `DECOMPOSE`).
  - Split deterministically (`SEED = 42`, stratified by class and trap type):
    - `validation`: **30 cases** (10 `DIRECT`, 10 `CONDITIONAL`, 10 `DECOMPOSE`) — allowed for threshold/prompt/anchor tuning.
    - `test`: **60 cases** (20 `DIRECT`, 20 `CONDITIONAL`, 20 `DECOMPOSE`) — **FROZEN held-out evaluation split**.

### Zero-Leakage & Tuning Freeze Rule
- Router anchors, regex patterns, confidence thresholds, and prompts may be tuned **only** on `train` and `validation` splits.
- The `test` splits (`clinc_routing_test` and `in_domain_test`) are strictly frozen for final reporting.

---

## 3. ID Scheme & Record Schema

### ID Scheme
- CLINC records preserve their queue `example_id`:
  - `clinc_train_0001` .. `clinc_train_0453`
  - `clinc_validation_0001` .. `clinc_validation_0151`
  - `clinc_test_0001` .. `clinc_test_0302`
- Constructed in-domain records:
  - `dora_rt_val_dir_001` .. `dora_rt_val_dir_010` (`validation`, `DIRECT`)
  - `dora_rt_val_con_001` .. `dora_rt_val_con_010` (`validation`, `CONDITIONAL`)
  - `dora_rt_val_dec_001` .. `dora_rt_val_dec_010` (`validation`, `DECOMPOSE`)
  - `dora_rt_test_dir_001` .. `dora_rt_test_dir_020` (`test`, `DIRECT`)
  - `dora_rt_test_con_001` .. `dora_rt_test_con_020` (`test`, `CONDITIONAL`)
  - `dora_rt_test_dec_001` .. `dora_rt_test_dec_020` (`test`, `DECOMPOSE`)

### Annotation & Provenance Fields
Every annotated record includes:
- `example_id`, `text`, `source`, `source_split`, `original_label`
- `dora_label`, `conditional_reason`, `tool_name`, `annotation_notes`, `annotation_status`
- Provenance metadata: `annotator`, `annotation_method`, `prompt_version`, `annotated_at_utc`, `confidence`, `review_status` (`human_verified` | `auto_draft` | `needs_review`), `is_trap` (bool for conjunction/edge traps)

---

## 4. Review & Quality Control Protocol
1. Automated pre-labels (if used as draft assistance) are explicitly marked `review_status: "auto_draft"` / `"needs_review"` — never silently labeled `human_verified`.
2. A **10% seeded random sample (`seed=42`)** of CLINC validation+test plus all low-confidence/ambiguous/policy-disagreement items are exported separately for manual spot-check.
3. Evaluation metrics reported: per-class Precision/Recall/F1, Macro-F1, Accuracy, 3x3 Confusion Matrix, noun-phrase trap accuracy, and CPU/GPU latency (mean, median, P95 after warm-up).
