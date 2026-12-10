#!/usr/bin/env python3
"""Repair leaked v5 router-benchmark blind labelling CSVs by creating opaque v6 files.

Refuses to overwrite any existing file. Never modifies v4 or v5 files.
Writes:
  - evaluation/router_benchmark/in_domain_90_blind_v6.csv (5 cols: item_id,query,label,reason,notes)
  - evaluation/router_benchmark/clinc_blind_spotcheck_v6.csv (5 cols: item_id,query,label,reason,notes)
  - evaluation/router_benchmark/private/ (chmod 700) containing restricted files (chmod 600):
      * v6_item_id_mapping.jsonl
      * in_domain_90_authored_intended_v6.jsonl
      * v6_adjudicated_and_pass_labels_restricted.jsonl
  - evaluation/router_benchmark/V5_BLIND_FILES_LEAKAGE_NOTE.md
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
PRIVATE_DIR = RB_DIR / "private"

IND_V5_CSV = RB_DIR / "in_domain_90_blind_v5.csv"
CLN_V5_CSV = RB_DIR / "clinc_blind_spotcheck_10pct_seed42_v5.csv"
ADJ_V5_PATH = RB_DIR / "adjudicated_benchmark_v5.jsonl"
V2_IND_VAL_PATH = RB_DIR / "in_domain_validation_v2.jsonl"
V2_IND_TEST_PATH = RB_DIR / "in_domain_test_v2.jsonl"

IND_V6_CSV = RB_DIR / "in_domain_90_blind_v6.csv"
CLN_V6_CSV = RB_DIR / "clinc_blind_spotcheck_v6.csv"
MAPPING_PATH = PRIVATE_DIR / "v6_item_id_mapping.jsonl"
AUTHORED_PATH = PRIVATE_DIR / "in_domain_90_authored_intended_v6.jsonl"
ADJUDICATED_RESTRICTED_PATH = PRIVATE_DIR / "v6_adjudicated_and_pass_labels_restricted.jsonl"
LEAKAGE_NOTE_PATH = RB_DIR / "V5_BLIND_FILES_LEAKAGE_NOTE.md"

SHUFFLE_SEED = 20261210
REVIEWER_COLUMNS = ["item_id", "query", "label", "reason", "notes"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_not_exists(paths: list[Path]) -> None:
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output file(s): " + ", ".join(existing)
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_exclusive_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def write_exclusive_jsonl(path: Path, rows: list[dict[str, Any]], mode: int | None = None) -> None:
    with path.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if mode is not None:
        os.chmod(path, mode)


def deterministic_shuffle(records: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Sort canonically by original example_id ascending, then apply random.Random(seed).shuffle."""
    ordered = sorted(records, key=lambda r: r["example_id"])
    shuffled_a = list(ordered)
    random.Random(seed).shuffle(shuffled_a)
    # Self-verify determinism on second independent pass
    shuffled_b = list(ordered)
    random.Random(seed).shuffle(shuffled_b)
    assert [r["example_id"] for r in shuffled_a] == [r["example_id"] for r in shuffled_b], "Shuffle non-deterministic!"
    return shuffled_a


def main() -> None:
    targets = [
        IND_V6_CSV,
        CLN_V6_CSV,
        MAPPING_PATH,
        AUTHORED_PATH,
        ADJUDICATED_RESTRICTED_PATH,
        LEAKAGE_NOTE_PATH,
    ]
    assert_not_exists(targets)

    ind_v5 = load_csv(IND_V5_CSV)
    cln_v5 = load_csv(CLN_V5_CSV)
    assert len(ind_v5) == 90, f"Expected 90 in-domain rows, got {len(ind_v5)}"
    assert len(cln_v5) == 40, f"Expected 40 CLINC rows, got {len(cln_v5)}"

    adj_map = {r["example_id"]: r for r in load_jsonl(ADJ_V5_PATH)}
    v2_ind_map = {
        r["example_id"]: r
        for r in (load_jsonl(V2_IND_VAL_PATH) + load_jsonl(V2_IND_TEST_PATH))
    }

    ind_shuffled = deterministic_shuffle(ind_v5, SHUFFLE_SEED)
    cln_shuffled = deterministic_shuffle(cln_v5, SHUFFLE_SEED)

    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(PRIVATE_DIR, 0o700)

    ind_reviewer_rows: list[dict[str, str]] = []
    cln_reviewer_rows: list[dict[str, str]] = []
    mapping_rows: list[dict[str, Any]] = []
    authored_rows: list[dict[str, Any]] = []
    adjudicated_restricted_rows: list[dict[str, Any]] = []

    created_utc = datetime.now(timezone.utc).isoformat()

    for idx, src in enumerate(ind_shuffled, 1):
        item_id = f"IND-{idx:03d}"
        eid = src["example_id"]
        q = src["query"]
        adj = adj_map[eid]
        assert adj["query"] == q, f"Query mismatch for {eid}"
        v2 = v2_ind_map[eid]
        assert v2["text"] == q, f"v2 text mismatch for {eid}"

        ind_reviewer_rows.append({
            "item_id": item_id,
            "query": q,
            "label": "",
            "reason": "",
            "notes": "",
        })
        mapping_rows.append({
            "item_id": item_id,
            "track": "constructed_in_domain",
            "example_id": eid,
            "source": adj["source"],
            "source_split": adj["source_split"],
            "query": q,
            "query_sha256": sha256_text(q),
            "shuffle_seed": SHUFFLE_SEED,
            "shuffle_position": idx - 1,
            "created_at_utc": created_utc,
        })
        authored_rows.append({
            "item_id": item_id,
            "example_id": eid,
            "source_split": v2["source_split"],
            "query": q,
            "authored_intended_label": v2.get("seed_expected_label"),
            "authored_conditional_reason": v2.get("seed_conditional_reason"),
            "authored_tool_name": v2.get("seed_tool_name"),
            "is_trap": v2.get("is_trap", False),
            "original_domain_tag": v2.get("original_label"),
        })
        adjudicated_restricted_rows.append({
            "item_id": item_id,
            "track": "constructed_in_domain",
            **adj,
        })

    for idx, src in enumerate(cln_shuffled, 1):
        item_id = f"CLN-{idx:03d}"
        eid = src["example_id"]
        q = src["query"]
        adj = adj_map[eid]
        assert adj["query"] == q, f"Query mismatch for {eid}"

        cln_reviewer_rows.append({
            "item_id": item_id,
            "query": q,
            "label": "",
            "reason": "",
            "notes": "",
        })
        mapping_rows.append({
            "item_id": item_id,
            "track": "clinc150",
            "example_id": eid,
            "source": adj["source"],
            "source_split": adj["source_split"],
            "query": q,
            "query_sha256": sha256_text(q),
            "shuffle_seed": SHUFFLE_SEED,
            "shuffle_position": idx - 1,
            "created_at_utc": created_utc,
        })
        adjudicated_restricted_rows.append({
            "item_id": item_id,
            "track": "clinc150",
            **adj,
        })

    write_exclusive_csv(IND_V6_CSV, ind_reviewer_rows, REVIEWER_COLUMNS)
    write_exclusive_csv(CLN_V6_CSV, cln_reviewer_rows, REVIEWER_COLUMNS)
    write_exclusive_jsonl(MAPPING_PATH, mapping_rows, mode=0o600)
    write_exclusive_jsonl(AUTHORED_PATH, authored_rows, mode=0o600)
    write_exclusive_jsonl(ADJUDICATED_RESTRICTED_PATH, adjudicated_restricted_rows, mode=0o600)

    os.chmod(PRIVATE_DIR, 0o700)

    leakage_note = "\n".join([
        "# LEAKAGE & DEPRECATION NOTICE: v5 Blind Labelling Files",
        "",
        f"- **Recorded UTC:** `{created_utc}`",
        "- **Status:** `LEAKED` — **EXCLUDED FROM ALL ANALYSIS AND HUMAN REVIEW**",
        "- **Affected files (preserved untouched on disk, never overwritten):**",
        "  - `evaluation/router_benchmark/in_domain_90_blind_v5.csv` (exposed `_(dir|con|dec)_` class codes and `val`/`test` split tokens in `example_id`, `source`/`source_split` columns, and lacked annotation columns)",
        "  - `evaluation/router_benchmark/clinc_blind_spotcheck_10pct_seed42_v5.csv` (exposed `validation`/`test` split + sequential source index in `example_id`, ascending source ordering, `source`/`source_split` columns, and lacked annotation columns)",
        "  - `evaluation/router_benchmark/blind_spotcheck_10pct_seed42_v5.csv` & `.jsonl` (same `example_id` and `source_split` exposure)",
        "- **Replacement blind files (v6):**",
        "  - `evaluation/router_benchmark/in_domain_90_blind_v6.csv` (`90` rows, opaque `IND-001`..`IND-090` IDs, seed `20261210`)",
        "  - `evaluation/router_benchmark/clinc_blind_spotcheck_v6.csv` (`40` rows, opaque `CLN-001`..`CLN-040` IDs, seed `20261210`)",
        "- **Manifest policy:** `benchmark_manifest.json` has NOT been modified or frozen (`status: draft`).",
        "",
    ])
    with LEAKAGE_NOTE_PATH.open("x", encoding="utf-8") as f:
        f.write(leakage_note)

    # Verify permissions
    priv_mode = oct(os.stat(PRIVATE_DIR).st_mode & 0o777)
    file_stats = {}
    for p in (MAPPING_PATH, AUTHORED_PATH, ADJUDICATED_RESTRICTED_PATH):
        file_stats[str(p.relative_to(PROJECT_ROOT))] = {
            "mode": oct(os.stat(p).st_mode & 0o777),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }

    summary = {
        "created_at_utc": created_utc,
        "shuffle_seed": SHUFFLE_SEED,
        "reviewer_v6_files": {
            str(IND_V6_CSV.relative_to(PROJECT_ROOT)): {
                "rows": len(ind_reviewer_rows),
                "sha256": sha256_file(IND_V6_CSV),
            },
            str(CLN_V6_CSV.relative_to(PROJECT_ROOT)): {
                "rows": len(cln_reviewer_rows),
                "sha256": sha256_file(CLN_V6_CSV),
            },
        },
        "private_dir_mode": priv_mode,
        "restricted_files": file_stats,
        "leakage_note": str(LEAKAGE_NOTE_PATH.relative_to(PROJECT_ROOT)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
