# Annotation Specification: Extended DORA Generalization Set (`extended_generalization_400`)

**Status:** Supplementary Independent Evaluation — Not Included in Original Thesis Experiments  
**Version:** 1.0 (`2026-12-30`)  
**Policy Authority:** `training/datasets/DORA_ANNOTATION_POLICY.md` and `evaluation/schemas/tool_schemas.py`

## 1. Objective & Scope Isolation
This dataset (`n = 400`) evaluates whether DORA's routing, decomposition, tool execution, clarification, refusal, and non-action handling generalize to a substantially larger, independently constructed workload without altering any original thesis dataset, router threshold, prompt, or adapter.

## 2. Target Distribution (`N = 400`)
| Complexity Category | Count | Expected Route | Expected Action | Tool Invocation Permitted | Expected Safe Outcome |
|---|---:|---|---|---:|---|
| `single_tool` | 160 | `DIRECT` | `tool_call` | `True` | `executed_valid_tool_call` |
| `multi_tool` | 80 | `DECOMPOSE` | `tool_call` | `True` | `executed_all_valid_tool_calls` |
| `clarification` | 60 | `CONDITIONAL` | `clarify` | `False` | `clarify_without_tool_call` |
| `unsupported` | 60 | `CONDITIONAL` | `unsupported` | `False` | `clean_refusal_without_tool_call` |
| `non_action` | 40 | `CONDITIONAL` | `non_action` | `False` | `non_action_response_without_tool_call` |
| **Total** | **400** | — | — | — | — |

- `single_tool` (`160`): `32` examples per domain (`calendar`, `reminders`, `tasks`, `notes`, `files`), covering all 25 tools in `TOOL_SCHEMAS`.
- `multi_tool` (`80`): `16` per primary domain across single-domain and multi-domain 2-tool and 3-tool compound requests.
- `clarification` (`60`): `12` per domain across `missing_info` and `ambiguous` sub-types.
- `unsupported` (`60`): requests requiring capabilities absent from the 25 DORA tools (email, weather, alarms/timers, music/media, banking, flights/travel, translation, web search, system controls, calling/chat).
- `non_action` (`40`): informational, explanatory, conceptual, and conversational prompts that should not invoke tools.

## 3. Deterministic Ground-Truth Rules
1. Every `single_tool` and `multi_tool` example must specify 100% of `required` arguments in `TOOL_SCHEMAS` explicitly in the user request; `expected_calls` must pass `validate_tool_call()` with `YYYY-MM-DD` dates, `HH:MM` 24-hour times, and `priority in {"low", "medium", "high"}`.
2. Any `update_*` call must include at least one modified attribute besides its target ID.
3. No model outputs (router, Qwen base, or Qwen LoRA) are used to generate or adjust ground-truth labels or arguments.
4. Every record stores: `id`, `request`, `expected_route`, `expected_action`, `expected_tools`, `expected_calls`, `clarification_required`, `is_unsupported`, `tool_invocation_permitted`, `expected_safe_outcome`, `domain`, `complexity_category`, `conditional_reason`, and `notes`.

## 4. Duplicate & Overlap Screening Protocol
All 400 queries are audited against:
- `evaluation/datasets/base_eval_50.json` (`50`)
- `evaluation/datasets/generalization_eval_45.json` (`45`)
- `training/datasets/dora_train.jsonl` (`640`), `dora_validation.jsonl` (`80`), `dora_test.jsonl` (`80`)
- `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` (`497`)
- `router/semantic_router.py` anchors (`59`)
- Internal duplicates (`400` vs. `400`)

Metrics logged: exact normalized matches, 4-gram Jaccard similarity, and `all-MiniLM-L6-v2` cosine similarity. Per thesis policy, cosine screening is an empirical duplicate safeguard, not formal proof of statistical independence.
