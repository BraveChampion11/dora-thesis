import json
import re
from pathlib import Path

from schemas.tool_schemas import TOOL_SCHEMAS

DATASET_PATH = Path("evaluation/datasets/base_eval_50.json")


def validate_case(case):
    errors = []

    tool = case.get("expected_tool")
    args = case.get("expected_args")

    if tool not in TOOL_SCHEMAS:
        return [f"Unknown tool: {tool}"]

    if not isinstance(args, dict):
        return ["Expected arguments must be a dictionary"]

    schema = TOOL_SCHEMAS[tool]
    required = schema["required"]
    optional = schema["optional"]

    missing = set(required) - set(args)
    unexpected = set(args) - set(required) - set(optional)

    if missing:
        errors.append(f"Missing required arguments: {sorted(missing)}")

    if unexpected:
        errors.append(f"Unexpected arguments: {sorted(unexpected)}")

    for key, value in args.items():
        expected_type = required.get(key, optional.get(key))

        if expected_type and not isinstance(value, expected_type):
            errors.append(f"{key} must be {expected_type.__name__}")

    # Validate date formats
    for key in ("date", "due_date"):
        if key in args and not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}", args[key]
        ):
            errors.append(f"{key} must use YYYY-MM-DD")

    # Validate time format
    if "time" in args and not re.fullmatch(
        r"(?:[01]\d|2[0-3]):[0-5]\d", args["time"]
    ):
        errors.append("time must use HH:MM")

    # Validate task priority
    if "priority" in args and args["priority"] not in {
        "low", "medium", "high"
    }:
        errors.append("priority must be low, medium, or high")

    # Update operations need at least one field besides the ID
    update_ids = {
        "update_event": "event_id",
        "update_reminder": "reminder_id",
        "update_note": "note_id",
        "update_task": "task_id",
    }

    if tool in update_ids:
        id_field = update_ids[tool]
        if not (set(args) - {id_field}):
            errors.append(
                "Update operation requires at least one field to update"
            )

    return errors


def main():
    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    cases = dataset["cases"]
    total_errors = 0

    print(f"Dataset: {dataset['dataset_name']}")
    print(f"Total cases: {len(cases)}")
    print(f"Registered tools: {len(TOOL_SCHEMAS)}\n")

    for case in cases:
        if case["expected_action"] != "tool_call":
            continue

        errors = validate_case(case)

        if errors:
            total_errors += len(errors)
            print(f"\n{case['id']} - {case['expected_tool']}")

            for error in errors:
                print(f"  ERROR: {error}")

    tool_call_count = sum(
        c["expected_action"] == "tool_call"
        for c in cases
    )

    print(f"\nTool-call cases checked: {tool_call_count}")
    print("\n------------------------------")

    if total_errors == 0:
        print("PASS: All tool-call cases match the schemas.")
    else:
        print(f"FAIL: Found {total_errors} validation errors.")


if __name__ == "__main__":
    main()