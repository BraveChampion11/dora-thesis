# LEAKAGE & DEPRECATION NOTICE: v5 Blind Labelling Files

- **Recorded UTC:** `2026-12-10T08:24:13.034666+00:00`
- **Status:** `LEAKED` — **EXCLUDED FROM ALL ANALYSIS AND HUMAN REVIEW**
- **Affected files (preserved untouched on disk, never overwritten):**
  - `evaluation/router_benchmark/in_domain_90_blind_v5.csv` (exposed `_(dir|con|dec)_` class codes and `val`/`test` split tokens in `example_id`, `source`/`source_split` columns, and lacked annotation columns)
  - `evaluation/router_benchmark/clinc_blind_spotcheck_10pct_seed42_v5.csv` (exposed `validation`/`test` split + sequential source index in `example_id`, ascending source ordering, `source`/`source_split` columns, and lacked annotation columns)
  - `evaluation/router_benchmark/blind_spotcheck_10pct_seed42_v5.csv` & `.jsonl` (same `example_id` and `source_split` exposure)
- **Replacement blind files (v6):**
  - `evaluation/router_benchmark/in_domain_90_blind_v6.csv` (`90` rows, opaque `IND-001`..`IND-090` IDs, seed `20261210`)
  - `evaluation/router_benchmark/clinc_blind_spotcheck_v6.csv` (`40` rows, opaque `CLN-001`..`CLN-040` IDs, seed `20261210`)
- **Manifest policy:** `benchmark_manifest.json` has NOT been modified or frozen (`status: draft`).
