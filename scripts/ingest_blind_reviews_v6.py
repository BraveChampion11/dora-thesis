#!/usr/bin/env python3
"""Ingest and validate human-labelled v6 blind review CSVs via the private mapping.

Rules enforced:
- Preserves all existing v4/v5 scripts and files untouched.
- Rejects deprecated/leaked v5 blind CSV paths.
- Joins labelled v6 CSVs strictly through evaluation/router_benchmark/private/v6_item_id_mapping.jsonl.
- Rejects (raises ValueError, never silently discards):
    * missing labels or unmatched item_ids / missing expected items / query mismatch
    * duplicate item_ids
    * unexpected label values (valid: DIRECT, CONDITIONAL, DECOMPOSE)
    * unexpected reason values (valid ONLY on CONDITIONAL:
      missing_info, ambiguous, unsupported_capability, non_action_or_query;
      must be empty on DIRECT and DECOMPOSE)
- Trims whitespace and ignores case on label/reason while logging EVERY normalization.
- Refuses to overwrite existing output files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
PRIVATE_DIR = RB_DIR / "private"

DEFAULT_IND_V6 = RB_DIR / "in_domain_90_blind_v6.csv"
DEFAULT_CLN_V6 = RB_DIR / "clinc_blind_spotcheck_v6.csv"
DEFAULT_MAPPING = PRIVATE_DIR / "v6_item_id_mapping.jsonl"
DEFAULT_ADJ_V5 = RB_DIR / "adjudicated_benchmark_v5.jsonl"

VALID_LABELS = {"DIRECT", "CONDITIONAL", "DECOMPOSE"}
VALID_REASONS = {
    "missing_info",
    "ambiguous",
    "unsupported_capability",
    "non_action_or_query",
}
REQUIRED_COLUMNS = ["item_id", "query", "label", "reason", "notes"]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_mapping(mapping_path: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for line in mapping_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        iid = rec["item_id"]
        if iid in mapping:
            raise ValueError(f"Duplicate item_id in mapping: {iid}")
        mapping[iid] = rec
    return mapping


def validate_and_normalize_csv(
    csv_path: Path,
    mapping: dict[str, dict[str, Any]],
    expected_track: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if "v5" in csv_path.name or "LEAKED" in csv_path.name.upper():
        raise ValueError(f"Refusing leaked/deprecated v5 blind file: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REQUIRED_COLUMNS:
            raise ValueError(
                f"{csv_path.name}: expected columns {REQUIRED_COLUMNS}, got {reader.fieldnames}"
            )
        raw_rows = list(reader)

    expected_ids = {k for k, v in mapping.items() if v["track"] == expected_track}
    seen_ids: set[str] = set()
    validated: list[dict[str, Any]] = []
    norm_logs: list[dict[str, Any]] = []

    for row_num, r in enumerate(raw_rows, 2):
        iid = (r.get("item_id") or "").strip()
        if not iid:
            raise ValueError(f"{csv_path.name} row {row_num}: empty item_id")
        if iid in seen_ids:
            raise ValueError(f"{csv_path.name} row {row_num}: duplicate item_id {iid!r}")
        seen_ids.add(iid)

        if iid not in expected_ids:
            raise ValueError(
                f"{csv_path.name} row {row_num}: unmatched item_id {iid!r} for track {expected_track!r}"
            )
        mrec = mapping[iid]
        if sha256_text(r.get("query", "")) != mrec["query_sha256"]:
            raise ValueError(
                f"{csv_path.name} row {row_num} ({iid}): query text does not match private mapping"
            )

        raw_label = r.get("label")
        if raw_label is None or not raw_label.strip():
            raise ValueError(f"{csv_path.name} row {row_num} ({iid}): missing label")
        norm_label = raw_label.strip().upper()
        if norm_label not in VALID_LABELS:
            raise ValueError(
                f"{csv_path.name} row {row_num} ({iid}): unexpected label {raw_label!r}"
            )
        if raw_label != norm_label:
            norm_logs.append({
                "file": csv_path.name,
                "row": row_num,
                "item_id": iid,
                "field": "label",
                "raw_value": raw_label,
                "normalized_value": norm_label,
                "reason": "trim_whitespace_and_uppercase",
            })

        raw_reason = r.get("reason") or ""
        norm_reason = raw_reason.strip().lower()
        if raw_reason != norm_reason:
            norm_logs.append({
                "file": csv_path.name,
                "row": row_num,
                "item_id": iid,
                "field": "reason",
                "raw_value": raw_reason,
                "normalized_value": norm_reason,
                "reason": "trim_whitespace_and_lowercase",
            })

        if norm_label == "CONDITIONAL":
            if norm_reason not in VALID_REASONS:
                raise ValueError(
                    f"{csv_path.name} row {row_num} ({iid}): CONDITIONAL requires valid reason in {sorted(VALID_REASONS)}, got {raw_reason!r}"
                )
        else:
            if norm_reason != "":
                raise ValueError(
                    f"{csv_path.name} row {row_num} ({iid}): reason must be empty for {norm_label}, got {raw_reason!r}"
                )

        validated.append({
            "item_id": iid,
            "example_id": mrec["example_id"],
            "track": expected_track,
            "source_split": mrec["source_split"],
            "query": r["query"],
            "human_label": norm_label,
            "human_conditional_reason": norm_reason if norm_label == "CONDITIONAL" else None,
            "human_notes": (r.get("notes") or "").strip(),
        })

    missing_ids = expected_ids - seen_ids
    if missing_ids:
        raise ValueError(
            f"{csv_path.name}: missing {len(missing_ids)} expected item_ids (e.g. {sorted(missing_ids)[:3]})"
        )

    return validated, norm_logs


def ingest_v6_reviews(
    ind_csv: Path,
    cln_csv: Path,
    mapping_path: Path,
    adj_v5_path: Path,
    out_adjudicated: Path,
    out_ingestion_log: Path,
) -> dict[str, Any]:
    for out_p in (out_adjudicated, out_ingestion_log):
        if out_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output file: {out_p}")

    mapping = load_mapping(mapping_path)
    ind_rows, ind_logs = validate_and_normalize_csv(ind_csv, mapping, "constructed_in_domain")
    cln_rows, cln_logs = validate_and_normalize_csv(cln_csv, mapping, "clinc150")
    all_norm_logs = ind_logs + cln_logs

    authored_path = mapping_path.parent / "in_domain_90_authored_intended_v6.jsonl"
    authored_map: dict[str, dict[str, Any]] = {}
    if authored_path.is_file():
        for line in authored_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                arec = json.loads(line)
                authored_map[arec["example_id"]] = arec

    human_by_eid = {r["example_id"]: r for r in (ind_rows + cln_rows)}
    adj_rows = [
        json.loads(line)
        for line in adj_v5_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    merged: list[dict[str, Any]] = []
    authored_disagreements: list[dict[str, Any]] = []
    unsure_count = 0

    for rec in adj_rows:
        eid = rec["example_id"]
        new_rec = dict(rec)
        if eid in human_by_eid:
            hr = human_by_eid[eid]
            is_unsure = "unsure" in (hr["human_notes"] or "").lower()
            if is_unsure:
                unsure_count += 1
            new_rec["human_label"] = hr["human_label"]
            new_rec["human_conditional_reason"] = hr["human_conditional_reason"]
            new_rec["human_notes"] = hr["human_notes"]
            new_rec["blind_item_id"] = hr["item_id"]
            new_rec["is_unsure"] = is_unsure
            new_rec["review_status"] = "human_verified"
            new_rec["reference_label_source"] = "human"
            new_rec["reference_label"] = hr["human_label"]
            new_rec["reference_conditional_reason"] = hr["human_conditional_reason"]

            if eid in authored_map:
                authored_lbl = authored_map[eid].get("authored_intended_label")
                if authored_lbl != hr["human_label"]:
                    authored_disagreements.append({
                        "item_id": hr["item_id"],
                        "example_id": eid,
                        "human_label": hr["human_label"],
                        "human_conditional_reason": hr["human_conditional_reason"],
                        "authored_intended_label": authored_lbl,
                        "authored_conditional_reason": authored_map[eid].get("authored_conditional_reason"),
                        "resolution": "human_label_final",
                    })
        else:
            new_rec["is_unsure"] = False
            new_rec["reference_label_source"] = rec["review_status"]
            new_rec["reference_label"] = rec.get("adjudicated_label")
            new_rec["reference_conditional_reason"] = rec.get("adjudicated_conditional_reason")
        merged.append(new_rec)

    assert len(merged) == len(adj_rows), "Record count mismatch; silent drop prohibited."

    out_adjudicated.parent.mkdir(parents=True, exist_ok=True)
    with out_adjudicated.open("x", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log_payload = {
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
        "in_domain_rows": len(ind_rows),
        "clinc_spotcheck_rows": len(cln_rows),
        "human_verified_total": len(human_by_eid),
        "llm_retained_total": len(merged) - len(human_by_eid),
        "total_benchmark_records": len(merged),
        "unsure_notes_count": unsure_count,
        "authored_disagreements_count": len(authored_disagreements),
        "authored_disagreements": authored_disagreements,
        "normalization_event_count": len(all_norm_logs),
        "normalization_events": all_norm_logs,
    }
    with out_ingestion_log.open("x", encoding="utf-8") as f:
        f.write(json.dumps(log_payload, indent=2, ensure_ascii=False) + "\n")
    return log_payload


def run_self_tests() -> None:
    import tempfile

    mapping = load_mapping(DEFAULT_MAPPING)
    ind_src = list(csv.DictReader(DEFAULT_IND_V6.open(encoding="utf-8")))
    cln_src = list(csv.DictReader(DEFAULT_CLN_V6.open(encoding="utf-8")))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def write_test_csv(name: str, rows: list[dict[str, str]]) -> Path:
            p = tmp / name
            with p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            return p

        # Prepare valid rows with mixed whitespace/case to test normalization logging
        valid_ind = []
        for i, r in enumerate(ind_src):
            lbl = [" direct ", "CoNdItIoNaL", "decompose "][i % 3]
            rsn = " Missing_Info " if "conditional" in lbl.lower() else ""
            valid_ind.append({**r, "label": lbl, "reason": rsn, "notes": "ok"})
        valid_cln = [{**r, "label": "conditional", "reason": "non_action_or_query", "notes": ""} for r in cln_src]

        p_ind = write_test_csv("ind_ok.csv", valid_ind)
        p_cln = write_test_csv("cln_ok.csv", valid_cln)

        # 1. Valid ingestion & normalization log
        out_adj = tmp / "adj_v6.jsonl"
        out_log = tmp / "ingest_log.json"
        res = ingest_v6_reviews(p_ind, p_cln, DEFAULT_MAPPING, DEFAULT_ADJ_V5, out_adj, out_log)
        assert res["in_domain_rows"] == 90 and res["clinc_spotcheck_rows"] == 40
        assert res["human_verified_total"] == 130 and res["llm_retained_total"] == 367
        assert res["normalization_event_count"] > 0
        merged_recs = [json.loads(l) for l in out_adj.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert sum(1 for x in merged_recs if x["review_status"] == "human_verified" and x["reference_label_source"] == "human") == 130
        assert sum(1 for x in merged_recs if x["review_status"] in ("llm_agreed", "llm_majority") and x["reference_label_source"] == x["review_status"]) == 367

        # 2. Refuse overwrite
        try:
            ingest_v6_reviews(p_ind, p_cln, DEFAULT_MAPPING, DEFAULT_ADJ_V5, out_adj, tmp / "log2.json")
            raise AssertionError("Should refuse overwrite")
        except FileExistsError:
            pass

        # 3. Missing label
        bad = [dict(x) for x in valid_ind]
        bad[0]["label"] = "   "
        try:
            validate_and_normalize_csv(write_test_csv("missing_lbl.csv", bad), mapping, "constructed_in_domain")
            raise AssertionError("Should reject missing label")
        except ValueError:
            pass

        # 4. Duplicate item_id
        bad = [dict(x) for x in valid_ind]
        bad[1]["item_id"] = bad[0]["item_id"]
        try:
            validate_and_normalize_csv(write_test_csv("dup_id.csv", bad), mapping, "constructed_in_domain")
            raise AssertionError("Should reject duplicate item_id")
        except ValueError:
            pass

        # 5. Unmatched mapping
        bad = [dict(x) for x in valid_ind]
        bad[0]["item_id"] = "IND-999"
        try:
            validate_and_normalize_csv(write_test_csv("unmatched.csv", bad), mapping, "constructed_in_domain")
            raise AssertionError("Should reject unmatched item_id")
        except ValueError:
            pass

        # 6. Unexpected label
        bad = [dict(x) for x in valid_ind]
        bad[0]["label"] = "UNKNOWN"
        try:
            validate_and_normalize_csv(write_test_csv("bad_lbl.csv", bad), mapping, "constructed_in_domain")
            raise AssertionError("Should reject unexpected label")
        except ValueError:
            pass

        # 7. Reason on DIRECT
        bad = [dict(x) for x in valid_ind]
        bad[0]["label"] = "DIRECT"
        bad[0]["reason"] = "ambiguous"
        try:
            validate_and_normalize_csv(write_test_csv("dir_reason.csv", bad), mapping, "constructed_in_domain")
            raise AssertionError("Should reject reason on DIRECT")
        except ValueError:
            pass

        # 8. Invalid reason on CONDITIONAL
        bad = [dict(x) for x in valid_ind]
        bad[1]["label"] = "CONDITIONAL"
        bad[1]["reason"] = "made_up_reason"
        try:
            validate_and_normalize_csv(write_test_csv("bad_reason.csv", bad), mapping, "constructed_in_domain")
            raise AssertionError("Should reject unexpected reason")
        except ValueError:
            pass

        # 9. Reject leaked v5 filename
        try:
            validate_and_normalize_csv(RB_DIR / "in_domain_90_blind_v5.csv", mapping, "constructed_in_domain")
            raise AssertionError("Should reject v5 leaked filename")
        except ValueError:
            pass

    print("ingest_blind_reviews_v6.py --self-test: ALL 9 CHECKS PASSED")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--ind-csv", type=Path, default=DEFAULT_IND_V6)
    parser.add_argument("--cln-csv", type=Path, default=DEFAULT_CLN_V6)
    parser.add_argument("--out-adjudicated", type=Path, default=RB_DIR / "adjudicated_benchmark_v6.jsonl")
    parser.add_argument("--out-log", type=Path, default=RB_DIR / "v6_review_ingestion_log.json")
    args = parser.parse_args()

    if args.self_test:
        run_self_tests()
        return

    res = ingest_v6_reviews(
        args.ind_csv,
        args.cln_csv,
        DEFAULT_MAPPING,
        DEFAULT_ADJ_V5,
        args.out_adjudicated,
        args.out_log,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
