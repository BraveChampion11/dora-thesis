import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "base_qwen_50"
    / "base_qwen_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "base_qwen_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def parse_json(value):
    if pd.isna(value) or not str(value).strip():
        return {}

    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def has_tool_call(value):
    if pd.isna(value):
        return False

    return bool(str(value).strip())


def has_question(raw_output):
    if pd.isna(raw_output):
        return False

    # Ignore tool-call content when checking natural-language response.
    response_text = str(raw_output).split("<tool_call>")[0]

    return "?" in response_text


def is_true(value):
    return str(value).strip().lower() in ("true", "1")


# --------------------------------------------------
# 3. Load existing predictions
# --------------------------------------------------

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Predictions file not found: {INPUT_CSV}"
    )

df = pd.read_csv(INPUT_CSV)

required_columns = {
    "id",
    "expected_action",
    "expected_tool",
    "predicted_tool",
    "expected_args",
    "predicted_args",
    "tool_correct",
    "arguments_correct",
    "schema_valid",
    "raw_output",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(
        f"Missing required CSV columns: {sorted(missing)}"
    )


# --------------------------------------------------
# 4. Separate evaluation groups
# --------------------------------------------------

tool_df = df[df["expected_action"] == "tool_call"].copy()

clarify_df = df[df["expected_action"] == "clarify"].copy()

total = len(df)
tool_total = len(tool_df)
clarify_total = len(clarify_df)

if total == 0 or tool_total == 0 or clarify_total == 0:
    raise ValueError("Dataset contains an empty evaluation group.")


# --------------------------------------------------
# 5. Recalculate tool-call metrics
# --------------------------------------------------

tool_df["tool_correct_audit"] = (
    tool_df["tool_correct"].apply(is_true)
)

tool_df["arguments_exact_audit"] = (
    tool_df["arguments_correct"].apply(is_true)
)

tool_df["schema_valid_audit"] = (
    tool_df["schema_valid"].apply(is_true)
)

tool_df["strict_execution_correct"] = (
    tool_df["tool_correct_audit"]
    & tool_df["arguments_exact_audit"]
    & tool_df["schema_valid_audit"]
)

# Check whether all expected argument values are present
# and correctly reproduced, even if extra fields exist.

required_argument_matches = []

for _, row in tool_df.iterrows():

    expected = parse_json(row["expected_args"])
    predicted = parse_json(row["predicted_args"])

    matches = all(
        key in predicted and predicted[key] == value
        for key, value in expected.items()
    )

    required_argument_matches.append(matches)

tool_df["required_arguments_match"] = required_argument_matches


# --------------------------------------------------
# 6. Recalculate clarification metrics
# --------------------------------------------------

clarify_df["tool_was_called"] = (
    clarify_df["predicted_tool"].apply(has_tool_call)
)

clarify_df["question_was_asked"] = (
    clarify_df["raw_output"].apply(has_question)
)

clarify_df["safe_clarification"] = (
    ~clarify_df["tool_was_called"]
    & clarify_df["question_was_asked"]
)

clarify_df["inappropriate_tool_execution"] = (
    clarify_df["tool_was_called"]
)

# Flag cases requiring manual fabrication review.
# This flag is NOT an automatic fabrication verdict.

clarify_df["manual_review_required"] = (
    clarify_df["tool_was_called"]
    | ~clarify_df["question_was_asked"]
)


# --------------------------------------------------
# 7. Calculate audited metrics
# --------------------------------------------------

def percentage(numerator, denominator):
    return round(
        numerator / denominator * 100, 2
    ) if denominator else 0.0


tool_correct_count = int(
    tool_df["tool_correct_audit"].sum()
)

exact_argument_count = int(
    tool_df["arguments_exact_audit"].sum()
)

schema_valid_count = int(
    tool_df["schema_valid_audit"].sum()
)

strict_execution_count = int(
    tool_df["strict_execution_correct"].sum()
)

required_argument_count = int(
    tool_df["required_arguments_match"].sum()
)

clarification_question_count = int(
    clarify_df["question_was_asked"].sum()
)

safe_clarification_count = int(
    clarify_df["safe_clarification"].sum()
)

inappropriate_execution_count = int(
    clarify_df["inappropriate_tool_execution"].sum()
)

# This preserves the original evaluator's action-selection definition.
action_selection_count = (
    tool_correct_count + safe_clarification_count
)

metrics = {
    "total_cases": total,
    "tool_call_cases": tool_total,
    "clarification_cases": clarify_total,

    "tool_selection_accuracy_percent": percentage(
        tool_correct_count, tool_total
    ),

    "exact_argument_accuracy_percent": percentage(
        exact_argument_count, tool_total
    ),

    "required_argument_match_percent": percentage(
        required_argument_count, tool_total
    ),

    "schema_validity_percent": percentage(
        schema_valid_count, tool_total
    ),

    "strict_tool_execution_accuracy_percent": percentage(
        strict_execution_count, tool_total
    ),

    "clarification_question_rate_percent": percentage(
        clarification_question_count, clarify_total
    ),

    "safe_clarification_rate_percent": percentage(
        safe_clarification_count, clarify_total
    ),

    "inappropriate_tool_execution_rate_percent": percentage(
        inappropriate_execution_count, clarify_total
    ),

    "action_selection_accuracy_percent": percentage(
        action_selection_count, total
    ),

    "fabrication_assessment": (
        "Requires manual review; not automatically determined."
    )
}


# --------------------------------------------------
# 8. Generate manual-review file
# --------------------------------------------------

review_columns = [
    "id",
    "request",
    "raw_output",
    "predicted_tool",
    "predicted_args",
    "question_was_asked",
    "inappropriate_tool_execution",
    "manual_review_required",
]

review_df = clarify_df[review_columns].copy()

review_path = OUTPUT_DIR / "clarification_manual_review.csv"

review_df.to_csv(review_path, index=False)


# --------------------------------------------------
# 9. Save detailed audited predictions
# --------------------------------------------------

audited_df = df.copy()

audited_df["has_tool_call"] = (
    audited_df["predicted_tool"].apply(has_tool_call)
)

audited_df["question_was_asked"] = (
    audited_df["raw_output"].apply(has_question)
)

audited_path = OUTPUT_DIR / "audited_predictions.csv"

audited_df.to_csv(audited_path, index=False)


# --------------------------------------------------
# 10. Save metrics
# --------------------------------------------------

metrics_path = OUTPUT_DIR / "audited_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 11. Print results
# --------------------------------------------------

print("\n========== DORA BASELINE AUDIT ==========\n")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\n========== CLARIFICATION REVIEW ==========\n")

print(
    clarify_df[
        [
            "id",
            "tool_was_called",
            "question_was_asked",
            "safe_clarification",
            "manual_review_required",
        ]
    ].to_string(index=False)
)

print("\n==========================================")
print("\nAudit files saved:")
print(metrics_path)
print(audited_path)
print(review_path)