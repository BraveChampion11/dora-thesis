#!/usr/bin/env python3

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

from datasets import __version__ as datasets_version
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCES = [
    {
        "source_key": "clinc150_plus",
        "repo_id": "clinc/clinc_oos",
        "config": "plus",
        "revision": "155b9c710419136e17307b80d0a13e68cd46b4ec",
        "text_field": "text",
        "label_field": "intent",
    },
    {
        "source_key": "snips_built_in_intents",
        "repo_id": "sonos-nlu-benchmark/snips_built_in_intents",
        "config": None,
        "revision": "7a3f9329f396a746c867f370c7ab210dff9c789b",
        "text_field": "text",
        "label_field": "label",
    },
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "to_dict"):
        return json_safe(value.to_dict())
    return str(value)


def acquire_source(source, output_dir, overwrite):
    print(f"\nAcquiring {source['repo_id']}")

    kwargs = {
        "path": source["repo_id"],
        "revision": source["revision"],
    }

    if source["config"]:
        kwargs["name"] = source["config"]

    dataset = load_dataset(**kwargs)

    text_field = source["text_field"]
    label_field = source["label_field"]

    feature = dataset["train"].features[label_field]
    label_names = list(feature.names) if hasattr(feature, "names") else None

    source_info = {
        "source_key": source["source_key"],
        "repo_id": source["repo_id"],
        "config": source["config"],
        "requested_revision": source["revision"],
        "text_field": text_field,
        "label_field": label_field,
        "label_names": label_names,
        "features": json_safe(dataset["train"].features),
        "splits": {},
    }

    for split_name, split_data in dataset.items():
        filename = f"{source['source_key']}_{split_name}.jsonl"
        output_path = output_dir / filename

        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"{output_path} exists. Use --overwrite to replace it."
            )

        label_counts = {}

        with output_path.open("w", encoding="utf-8") as f:
            for index, row in enumerate(split_data):
                label_id = int(row[label_field])
                label_name = (
                    label_names[label_id]
                    if label_names is not None
                    else str(label_id)
                )

                label_counts[label_name] = label_counts.get(label_name, 0) + 1

                record = {
                    "record_index": index,
                    "text": row[text_field],
                    "original_label_id": label_id,
                    "original_label": label_name,
                    "source": source["source_key"],
                    "source_repo": source["repo_id"],
                    "source_config": source["config"],
                    "source_split": split_name,
                    "source_revision": source["revision"],
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        source_info["splits"][split_name] = {
            "num_examples": len(split_data),
            "label_counts": dict(sorted(label_counts.items())),
            "output_file": filename,
            "output_sha256": sha256_file(output_path),
            "dataset_fingerprint": getattr(split_data, "_fingerprint", None),
        }

        print(f"  {split_name}: {len(split_data)} examples")

    return source_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "training" / "datasets" / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "acquisition_manifest.json"

    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"{manifest_path} exists. Use --overwrite to replace it."
        )

    print("DORA dataset acquisition")
    print("Python:", platform.python_version())
    print("Datasets:", datasets_version)
    print("Output:", output_dir)

    source_results = [
        acquire_source(source, output_dir, args.overwrite)
        for source in SOURCES
    ]

    manifest = {
        "project": "DORA",
        "purpose": "Raw source acquisition and provenance",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "datasets_library_version": datasets_version,
        "sources": source_results,
        "notes": [
            "Original source labels are preserved.",
            "CLINC train, validation and test splits are unchanged.",
            "SNIPS source train split is preserved.",
            "No DORA annotations or synthetic examples are created.",
        ],
    }

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nAcquisition completed.")
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
