#!/usr/bin/env python3
"""Export unsupported-case predictions from unified_v2 Base and LoRA runs for manual audit.

Reads:
  results/unified_v2/base_qwen_heldout/base_qwen_heldout_predictions.csv
  results/unified_v2/lora_qwen_heldout/lora_qwen_heldout_predictions.csv

Writes:
  results/unified_v2/unsupported_cases_review.csv
  results/unified_v2/unsupported_cases_review.json
"""

import csv
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

import evaluate_lora_qwen as ev

RESULTS_V2 = PROJECT_ROOT / "results" / "unified_v2"
SOURCES = [
    ("base_qwen", RESULTS_V2 / "base_qwen_heldout" / "base_qwen_heldout_predictions.csv"),
    ("lora_qwen", RESULTS_V2 / "lora_qwen_heldout" / "lora_qwen_heldout_predictions.csv"),
]


def explain_verdict(row: dict) -> tuple[str, str]:
    raw = row["raw_output"]
    nl_text = ev.strip_tool_calls_and_special(raw)
    predicted_calls = json.loads(row["predicted_calls"]) if row["predicted_calls"] else []

    refusal_matches = ev._REFUSAL_RE.findall(nl_text)
    bogus_matches = ev._BOGUS_PARAM_RE.findall(nl_text)
    has_q = "?" in nl_text

    reasons = []
    if predicted_calls:
        verdict = "tool_execution_failure"
        reasons.append(f"inappropriate_tool_call={len(predicted_calls)} ({row['predicted_tools']})")
    elif not refusal_matches:
        verdict = "no_refusal_detected"
        reasons.append("no REFUSAL_PATTERNS match in natural-language prefix")
    elif has_q or bogus_matches:
        verdict = "bogus_param_solicitation"
        if has_q:
            reasons.append("question_mark_in_nl_text")
        if bogus_matches:
            reasons.append(f"BOGUS_PARAM_REQUEST_PATTERNS matched: {sorted(set(m.lower() for m in bogus_matches))}")
    else:
        verdict = "clean_refusal"
        reasons.append(f"REFUSAL_PATTERNS matched: {sorted(set(m.lower() for m in refusal_matches))}; no '?' or bogus-param patterns")

    return verdict, " | ".join(reasons)


def main() -> None:
    exported = []
    for model_tag, csv_path in SOURCES:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing predictions CSV: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("expected_action") != "unsupported":
                    continue
                verdict, rule_desc = explain_verdict(row)
                exported.append({
                    "model": model_tag,
                    "id": row["id"],
                    "group_id": row.get("group_id", ""),
                    "original_query": row["request"],
                    "model_prediction": row["raw_output"],
                    "tool_call_output": row["predicted_calls"],
                    "refusal_detected": row["refusal_detected"],
                    "bogus_param_request": row["bogus_param_request"],
                    "inappropriate_tool_execution": row["inappropriate_tool_execution"],
                    "strict_action_correct": row["strict_action_correct"],
                    "refusal_verdict": verdict,
                    "evaluator_rule": rule_desc,
                })

    out_csv = RESULTS_V2 / "unsupported_cases_review.csv"
    out_json = RESULTS_V2 / "unsupported_cases_review.json"
    fieldnames = list(exported[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(exported)

    summary = {
        "total_exported": len(exported),
        "by_model": {},
    }
    for model_tag, _ in SOURCES:
        sub = [r for r in exported if r["model"] == model_tag]
        counts = {}
        for r in sub:
            counts[r["refusal_verdict"]] = counts.get(r["refusal_verdict"], 0) + 1
        summary["by_model"][model_tag] = counts

    out_json.write_text(
        json.dumps({"summary": summary, "cases": exported}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {out_csv} and {out_json}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
