# DORA Router Benchmark Draft Annotation Summary (v1)

- **Status:** `draft` (`human_verified`: 0)
- **Policy:** `training/datasets/DORA_ANNOTATION_POLICY.md`
- **Created (UTC):** `2026-12-09T09:59:00.143211+00:00`
- **Seed:** `42`

## CLINC Validation (151) & Test (302) — Auto-Draft
- **Total records:** 453
- **Validation classes:** {'CONDITIONAL': 147, 'DIRECT': 4}
- **Test classes:** {'CONDITIONAL': 292, 'DECOMPOSE': 2, 'DIRECT': 8}
- **Combined classes:** {'CONDITIONAL': 439, 'DECOMPOSE': 2, 'DIRECT': 12}
- **CONDITIONAL reasons:** {'ambiguous': 2, 'missing_info': 7, 'non_action_or_query': 277, 'unsupported_capability': 153}
- **Confidence distribution:** {'high': 396, 'low': 13, 'medium': 44}
- **Ambiguous count:** 19
- **Policy disagreements:** 46
- **Review status:** {'auto_draft': 453}

## Review Exports
- **Blind 10% sample (`seed=42`):** 45 records (`evaluation/router_benchmark/clinc_blind_review_sample_10pct_seed42.csv`), exposing only `['example_id', 'text']`.
- **Difficult-case review:** 49 / 49 qualifying records (`evaluation/router_benchmark/difficult_cases_review_v1.csv`). All 49 qualifying records included (below cap of 60).

## Constructed In-Domain Benchmark (90) — Auto-Draft
- **Total records:** 90
- **Validation classes:** {'CONDITIONAL': 10, 'DECOMPOSE': 10, 'DIRECT': 10}
- **Test classes:** {'CONDITIONAL': 20, 'DECOMPOSE': 20, 'DIRECT': 20}
- **CONDITIONAL reasons (combined):** {'ambiguous': 6, 'missing_info': 10, 'non_action_or_query': 6, 'unsupported_capability': 8}
- **Review status:** {'auto_draft': 90}
