#!/usr/bin/env python3
"""Interactive CLI annotation tool for CLINC routing queues (supports train, validation, test).

Reads input queues from training/datasets/annotations/ (read-only) and writes
annotated outputs into evaluation/router_benchmark/ so training/ is never modified.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ANNOTATION_DIR = PROJECT_ROOT / "training" / "datasets" / "annotations"
BENCHMARK_OUT_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"

sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.schemas.tool_schemas import TOOL_SCHEMAS

LABELS = {
    "1": "DIRECT",
    "2": "CONDITIONAL",
    "3": "DECOMPOSE",
}

REASONS = [
    "missing_info",
    "ambiguous",
    "unsupported_capability",
    "non_action_or_query",
]

TOOLS = list(TOOL_SCHEMAS.keys())


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temp_path, path)


def choose_tool() -> str | None:
    print("\nRegistered DORA tools:")
    for index, tool in enumerate(TOOLS, start=1):
        required = TOOL_SCHEMAS[tool]["required"]
        required_names = ", ".join(required.keys()) or "None"
        print(f"{index:2}. {tool} | Required: {required_names}")

    while True:
        value = input("\nTool number (or 0 to cancel): ").strip()
        if value == "0":
            return None
        if value.isdigit() and 1 <= int(value) <= len(TOOLS):
            return TOOLS[int(value) - 1]
        print("Invalid selection.")


def annotate_record(record: dict, annotator: str) -> str:
    print("\n" + "=" * 75)
    print(f"ID: {record['example_id']}")
    print(f"Original CLINC intent: {record['original_label']}")
    print(f"Source split: {record['source_split']}")
    if record.get("dora_label"):
        print(f"Existing draft label: {record['dora_label']} ({record.get('conditional_reason')})")
    print(f"\nQUERY:\n{record['text']}")
    print("=" * 75)

    print("\nChoose DORA label:")
    print("1. DIRECT")
    print("2. CONDITIONAL")
    print("3. DECOMPOSE")
    print("s. Skip")
    print("q. Save and quit")

    while True:
        choice = input("\nYour choice: ").strip().lower()
        if choice == "s":
            return "skip"
        if choice == "q":
            return "quit"
        if choice in LABELS:
            break
        print("Invalid choice.")

    label = LABELS[choice]
    record["dora_label"] = label
    record["conditional_reason"] = None
    record["tool_name"] = None
    record["annotation_notes"] = ""

    if label == "DIRECT":
        tool = choose_tool()
        if tool is None:
            record["dora_label"] = None
            return "skip"
        required = TOOL_SCHEMAS[tool]["required"]
        print(f"\nRequired arguments for {tool}:")
        print(", ".join(required.keys()) if required else "No required arguments.")
        if required:
            confirmed = input(
                "Are ALL required arguments available in the query? (y/n): "
            ).strip().lower()
            if confirmed != "y":
                print("DIRECT rejected: required arguments are not all available.")
                record["dora_label"] = None
                return "skip"
        record["tool_name"] = tool

    elif label == "CONDITIONAL":
        print("\nChoose reason code:")
        for index, reason in enumerate(REASONS, start=1):
            print(f"{index}. {reason}")
        while True:
            value = input("Reason number: ").strip()
            if value.isdigit() and 1 <= int(value) <= len(REASONS):
                record["conditional_reason"] = REASONS[int(value) - 1]
                break
            print("Invalid selection.")

    elif label == "DECOMPOSE":
        print("\nDescribe the distinct actions in this compound request.")
        notes = input("Component actions: ").strip()
        if not notes:
            print("DECOMPOSE requires notes identifying at least two actions.")
            record["dora_label"] = None
            return "skip"
        record["annotation_notes"] = notes

    record["annotation_status"] = "annotated"
    record["review_status"] = "human_verified"
    record["annotator"] = annotator
    record["annotated_at_utc"] = datetime.now(timezone.utc).isoformat()
    return "annotated"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive CLINC routing annotation CLI (supports train, validation, test)."
    )
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        required=True,
    )
    parser.add_argument(
        "--annotator",
        default="human_author",
        help="Annotator identifier stored in provenance metadata.",
    )
    parser.add_argument(
        "--review-auto-drafts",
        action="store_true",
        help="Also prompt on records with review_status=='auto_draft'.",
    )
    args = parser.parse_args()

    input_path = SOURCE_ANNOTATION_DIR / f"clinc_routing_{args.split}.jsonl"
    output_path = BENCHMARK_OUT_DIR / f"clinc_routing_{args.split}_annotated_v1.jsonl"

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    if output_path.exists():
        records = load_records(output_path)
        print(f"Resuming from existing annotations: {output_path}")
    else:
        records = load_records(input_path)

    if args.review_auto_drafts:
        pending = [
            i for i, r in enumerate(records)
            if r.get("review_status") != "human_verified"
        ]
    else:
        pending = [
            i for i, r in enumerate(records)
            if r.get("annotation_status") != "annotated"
        ]

    print(f"\nSplit: {args.split}")
    print(f"Total records: {len(records)}")
    print(f"Completed: {len(records) - len(pending)}")
    print(f"Remaining: {len(pending)}")

    for index in pending:
        result = annotate_record(records[index], args.annotator)
        if result == "quit":
            break
        if result == "annotated":
            save_records(output_path, records)

    save_records(output_path, records)
    print(f"\nAnnotation progress saved to {output_path}")


if __name__ == "__main__":
    main()
