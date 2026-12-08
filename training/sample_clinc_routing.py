#!/usr/bin/env python3

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "training" / "datasets" / "raw"
ANNOTATION_DIR = PROJECT_ROOT / "training" / "datasets" / "annotations"

SEED = 42

SPLIT_CONFIG = {
    "train": {
        "input": "clinc150_plus_train.jsonl",
        "per_label": 3,
        "output": "clinc_routing_train.jsonl",
    },
    "validation": {
        "input": "clinc150_plus_validation.jsonl",
        "per_label": 1,
        "output": "clinc_routing_validation.jsonl",
    },
    "test": {
        "input": "clinc150_plus_test.jsonl",
        "per_label": 2,
        "output": "clinc_routing_test.jsonl",
    },
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {error}"
                ) from error
    return records


def get_label(record):
    for key in ("label_name", "original_label", "intent_name", "label"):
        value = record.get(key)
        if isinstance(value, str):
            return value

    raise ValueError(
        "Could not identify the original label. "
        f"Available fields: {list(record.keys())}"
    )


def get_text(record):
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Encountered an empty or invalid text field.")
    return text.strip()


def sample_split(split_name, config, rng):
    input_path = RAW_DIR / config["input"]

    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    records = load_jsonl(input_path)
    groups = defaultdict(list)

    for record in records:
        groups[get_label(record)].append(record)

    selected = []

    for label in sorted(groups):
        candidates = groups[label]
        requested = config["per_label"]

        if len(candidates) < requested:
            raise ValueError(
                f"{split_name}: label {label!r} has only "
                f"{len(candidates)} examples; requested {requested}."
            )

        selected.extend(rng.sample(candidates, requested))

    rng.shuffle(selected)

    output_records = []
    label_counts = Counter()

    for index, original in enumerate(selected, start=1):
        label = get_label(original)
        text = get_text(original)

        record = dict(original)
        record.update({
            "example_id": f"clinc_{split_name}_{index:04d}",
            "text": text,
            "source": "clinc150",
            "source_split": split_name,
            "original_label": label,
            "dora_label": None,
            "conditional_reason": None,
            "annotation_notes": "",
            "annotation_status": "pending",
        })

        output_records.append(record)
        label_counts[label] += 1

    return output_records, label_counts, input_path


def main():
    parser = argparse.ArgumentParser(
        description="Create reproducible stratified CLINC annotation queues."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing sampled annotation files and manifest.",
    )
    args = parser.parse_args()

    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = [
        ANNOTATION_DIR / config["output"]
        for config in SPLIT_CONFIG.values()
    ]
    manifest_path = ANNOTATION_DIR / "clinc_sampling_manifest.json"

    existing = [path for path in output_paths + [manifest_path] if path.exists()]

    if existing and not args.overwrite:
        names = "\n".join(str(path) for path in existing)
        raise FileExistsError(
            "Sampling outputs already exist. Nothing was overwritten.\n"
            f"{names}\nUse --overwrite only if replacement is intentional."
        )

    rng = random.Random(SEED)
    manifest = {
        "project": "DORA",
        "purpose": "Stratified CLINC routing annotation queues",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": SEED,
        "policy": "DORA_ANNOTATION_POLICY.md",
        "sampling_unit": "original CLINC intent label",
        "splits": {},
        "notes": [
            "Original CLINC split boundaries are preserved.",
            "Original labels are preserved separately from DORA labels.",
            "DORA annotations are initially pending.",
            "SNIPS and constructed examples are excluded.",
            "No router, executor, or existing executor dataset is modified."
        ],
    }

    selected_texts = {}

    for split_name, config in SPLIT_CONFIG.items():
        sampled, label_counts, input_path = sample_split(
            split_name, config, rng
        )

        output_path = ANNOTATION_DIR / config["output"]

        for record in sampled:
            text = get_text(record).casefold()
            if text in selected_texts:
                previous_split = selected_texts[text]
                raise ValueError(
                    "Duplicate query selected across splits: "
                    f"{previous_split} and {split_name}: {text!r}"
                )
            selected_texts[text] = split_name

        with output_path.open("w", encoding="utf-8") as file:
            for record in sampled:
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        manifest["splits"][split_name] = {
            "input_file": input_path.name,
            "input_sha256": sha256_file(input_path),
            "output_file": output_path.name,
            "output_sha256": sha256_file(output_path),
            "num_examples": len(sampled),
            "examples_per_original_label": config["per_label"],
            "num_original_labels": len(label_counts),
            "label_counts": dict(sorted(label_counts.items())),
        }

        print(
            f"{split_name}: {len(sampled)} examples "
            f"across {len(label_counts)} original labels"
        )
        print(f"  Output: {output_path}")

    total = sum(
        split["num_examples"]
        for split in manifest["splits"].values()
    )
    manifest["total_examples"] = total

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    print("\nSampling completed.")
    print(f"Total examples: {total}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
