#!/usr/bin/env python3
"""Apply symmetric reason-in-label -> CONDITIONAL normalization (v5) and re-adjudicate.

Rules:
- Preserves all v4 files completely untouched.
- Applies the exact same deterministic normalization rule to BOTH Pass 1 and Pass 2:
    If the raw JSON "label" field is one of the four CONDITIONAL reason strings
    {"missing_info", "ambiguous", "unsupported_capability", "non_action_or_query"},
    map normalized_label -> "CONDITIONAL" and preserve/set conditional_reason.
    Log normalization provenance on every v5 pass record.
- Recomputes agreement and Cohen's kappa TWO ways per track and per class:
    1. strict (invalid counts as disagree)
    2. normalized (after symmetric reason->CONDITIONAL normalization)
- Re-adjudicates with normalized labels, describing "llm_majority" as
  "tie broken by v1 draft".
- Explicitly states v1 provenance (whether v1 used CLINC original intent labels,
  MiniLM router outputs, or Qwen outputs).
- Exports:
    - needs_review_v5.{jsonl,csv} (cap 60)
    - blind_spotcheck_10pct_seed42_v5.{jsonl,csv} (stratified 10%, labels hidden)
    - clinc_blind_spotcheck_10pct_seed42_v5.{jsonl,csv} (CLINC spot-check subset)
    - in_domain_90_blind_v5.csv (all 90 in-domain items, labels hidden)
    - internal/in_domain_90_authored_intended_v5.jsonl (authored intended classes kept separate)
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
INTERNAL_DIR = RB_DIR / "internal"

PASS1_V4_PATH = RB_DIR / "llm_pass1_phi35_v4.jsonl"
PASS2_V4_PATH = RB_DIR / "llm_pass2_mistral7b_v4.jsonl"

PASS1_V5_PATH = RB_DIR / "llm_pass1_phi35_v5.jsonl"
PASS2_V5_PATH = RB_DIR / "llm_pass2_mistral7b_v5.jsonl"

V1_CLINC_PATH = RB_DIR / "clinc_val_test_auto_draft_v1.jsonl"
V1_INDOMAIN_PATH = RB_DIR / "in_domain_all_v1.jsonl"
V2_INDOMAIN_VAL_PATH = RB_DIR / "in_domain_validation_v2.jsonl"
V2_INDOMAIN_TEST_PATH = RB_DIR / "in_domain_test_v2.jsonl"

SEED = 42
CONF_THRESHOLD = 0.8
NEEDS_REVIEW_CAP = 60
LABELS = ["DIRECT", "CONDITIONAL", "DECOMPOSE"]
REASON_TO_CONDITIONAL = {
    "missing_info",
    "ambiguous",
    "unsupported_capability",
    "non_action_or_query",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def extract_raw_parsed_json(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    candidates = [text]
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates.extend(fenced)
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def normalize_pass_record(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    strict_label = row["label"]
    parsed_obj = extract_raw_parsed_json(row.get("raw_response", ""))
    raw_parsed_label = str(parsed_obj.get("label")).strip() if (parsed_obj and parsed_obj.get("label") is not None) else None
    raw_lower = raw_parsed_label.lower() if raw_parsed_label else ""

    if raw_lower in REASON_TO_CONDITIONAL and strict_label == "INVALID":
        norm_label = "CONDITIONAL"
        norm_reason = row.get("conditional_reason") or raw_lower
        was_norm = True
        norm_rule = f"map_reason_in_label:{raw_lower}->CONDITIONAL"
    else:
        norm_label = strict_label
        norm_reason = row.get("conditional_reason")
        was_norm = False
        norm_rule = "none" if strict_label in LABELS else "unmapped_invalid_preserved"

    out["strict_label"] = strict_label
    out["raw_parsed_label"] = raw_parsed_label
    out["normalized_label"] = norm_label
    out["normalized_conditional_reason"] = norm_reason
    out["was_label_normalized"] = was_norm
    out["label_normalization_rule"] = norm_rule
    out["label"] = norm_label
    out["conditional_reason"] = norm_reason
    return out


def compute_two_way_metrics(rows: list[dict[str, Any]], label_key: str) -> dict[str, Any]:
    y1_raw = [r["pass_1"][label_key] for r in rows]
    y2_raw = [r["pass_2"][label_key] for r in rows]
    n = len(rows)

    # Strict rule: invalid = disagree (including if both are INVALID)
    agree_flags = [(a == b) and (a in LABELS) for a, b in zip(y1_raw, y2_raw)]
    raw_agree = sum(agree_flags) / n if n else 0.0

    # For Cohen's kappa under "invalid = disagree", keep INVALID distinct per pass so invalid never counts as agreement
    y1_k = ["INVALID_P1" if a not in LABELS else a for a in y1_raw]
    y2_k = ["INVALID_P2" if b not in LABELS else b for b in y2_raw]
    kappa_labels = sorted(set(y1_k) | set(y2_k))
    kappa = float(cohen_kappa_score(y1_k, y2_k, labels=kappa_labels)) if len(kappa_labels) > 1 else (1.0 if agree_flags and all(agree_flags) else 0.0)

    cm_labels = LABELS + (["INVALID"] if ("INVALID" in y1_raw or "INVALID" in y2_raw) else [])
    cm = confusion_matrix(y1_raw, y2_raw, labels=cm_labels).tolist()

    per_class = {}
    for c in LABELS:
        b1 = [1 if x == c else 0 for x in y1_raw]
        b2 = [1 if x == c else 0 for x in y2_raw]
        p1_c = sum(b1)
        p2_c = sum(b2)
        both_c = sum(1 for a, b in zip(b1, b2) if a == 1 and b == 1)
        union_c = sum(1 for a, b in zip(b1, b2) if a == 1 or b == 1)
        bin_agree = sum(1 for a, b in zip(b1, b2) if a == b) / n if n else 0.0
        jacc = (both_c / union_c) if union_c > 0 else None
        if len(set(b1) | set(b2)) > 1:
            c_kappa = float(cohen_kappa_score(b1, b2))
        else:
            c_kappa = 1.0 if b1 == b2 else 0.0
        per_class[c] = {
            "pass1_count": p1_c,
            "pass2_count": p2_c,
            "both_agreed_count": both_c,
            "union_count": union_c,
            "class_jaccard_agreement": round(jacc, 4) if jacc is not None else None,
            "one_vs_rest_raw_agreement": round(bin_agree, 4),
            "one_vs_rest_kappa": round(c_kappa, 4),
        }

    return {
        "n": n,
        "raw_agreement_invalid_disagree": round(raw_agree, 4),
        "cohens_kappa_invalid_disagree": round(kappa, 4),
        "pass1_label_counts": dict(sorted(Counter(y1_raw).items())),
        "pass2_label_counts": dict(sorted(Counter(y2_raw).items())),
        "pass1_invalid_count": sum(1 for x in y1_raw if x not in LABELS),
        "pass2_invalid_count": sum(1 for x in y2_raw if x not in LABELS),
        "confusion_matrix_labels": cm_labels,
        "confusion_matrix_pass1_rows_pass2_cols": cm,
        "per_class": per_class,
    }


def load_v1_third_votes() -> dict[str, dict[str, Any]]:
    votes: dict[str, dict[str, Any]] = {}
    for p in (V1_CLINC_PATH, V1_INDOMAIN_PATH):
        if not p.exists():
            continue
        for r in load_jsonl(p):
            key = r["text"].strip().casefold()
            votes[key] = {
                "example_id": r["example_id"],
                "dora_label": r.get("dora_label"),
                "conditional_reason": r.get("conditional_reason"),
                "tool_name": r.get("tool_name"),
                "source_file": str(p.relative_to(PROJECT_ROOT)),
                "annotation_method": r.get("annotation_method"),
            }
    return votes


def conf_bucket(min_conf: float) -> str:
    if min_conf >= 0.8:
        return ">=0.8"
    if min_conf >= 0.6:
        return "0.6-0.8"
    return "<0.6"


def main() -> None:
    p1_v4 = load_jsonl(PASS1_V4_PATH)
    p2_v4 = load_jsonl(PASS2_V4_PATH)
    p1_v5 = [normalize_pass_record(r) for r in p1_v4]
    p2_v5 = [normalize_pass_record(r) for r in p2_v4]

    write_jsonl(PASS1_V5_PATH, p1_v5)
    write_jsonl(PASS2_V5_PATH, p2_v5)

    p1_map = {r["example_id"]: r for r in p1_v5}
    p2_map = {r["example_id"]: r for r in p2_v5}
    if set(p1_map.keys()) != set(p2_map.keys()):
        raise ValueError("Pass 1 and Pass 2 example_id sets do not match.")

    v1_map = load_v1_third_votes()
    all_ids = sorted(p1_map.keys())
    adjudicated: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []

    for eid in all_ids:
        r1 = p1_map[eid]
        r2 = p2_map[eid]
        assert r1["query"] == r2["query"], f"Query mismatch on {eid}"

        l1, l2 = r1["normalized_label"], r2["normalized_label"]
        c1, c2 = float(r1["confidence"]), float(r2["confidence"])
        min_conf = round(min(c1, c2), 4)
        agreed_norm = (l1 == l2) and (l1 in LABELS)
        high_conf = (c1 >= CONF_THRESHOLD) and (c2 >= CONF_THRESHOLD)

        v1_vote = v1_map.get(r1["query"].strip().casefold())
        v1_label = v1_vote["dora_label"] if v1_vote else None
        has_majority = False

        if agreed_norm and high_conf:
            review_status = "llm_agreed"
            adj_label = l1
            adj_reason = (
                r1["normalized_conditional_reason"]
                if r1["normalized_conditional_reason"] == r2["normalized_conditional_reason"]
                else (r1["normalized_conditional_reason"] or r2["normalized_conditional_reason"])
            )
            adj_tool = r1["tool_name"] if r1["tool_name"] == r2["tool_name"] else (r1["tool_name"] or r2["tool_name"])
            adj_method = "pass1_pass2_agreed_conf_ge_0.8"
        elif (not agreed_norm) and (v1_label in LABELS) and (v1_label in (l1, l2)):
            review_status = "llm_majority"
            has_majority = True
            adj_label = v1_label
            winner = r1 if l1 == v1_label else r2
            adj_reason = winner["normalized_conditional_reason"]
            adj_tool = winner["tool_name"]
            adj_method = "tie_broken_by_v1_draft"
        else:
            review_status = "needs_review"
            adj_label = None
            adj_reason = None
            adj_tool = None
            adj_method = "pending_manual_review"

        if not agreed_norm:
            disagreements.append({
                "example_id": eid,
                "source": r1["source"],
                "source_split": r1["source_split"],
                "query": r1["query"],
                "is_trap": r1.get("is_trap", False),
                "pass1_strict_label": r1["strict_label"],
                "pass1_normalized_label": l1,
                "pass1_reason": r1["normalized_conditional_reason"],
                "pass1_conf": c1,
                "pass1_rationale": r1["rationale"],
                "pass2_strict_label": r2["strict_label"],
                "pass2_normalized_label": l2,
                "pass2_reason": r2["normalized_conditional_reason"],
                "pass2_conf": c2,
                "pass2_rationale": r2["rationale"],
                "v1_third_vote_label": v1_label,
                "resolved_to": review_status,
                "resolved_description": "tie broken by v1 draft" if review_status == "llm_majority" else review_status,
                "adjudicated_label": adj_label,
            })

        adjudicated.append({
            "example_id": eid,
            "query": r1["query"],
            "source": r1["source"],
            "source_split": r1["source_split"],
            "original_label": r1.get("original_label"),
            "is_trap": r1.get("is_trap", False),
            "adjudicated_label": adj_label,
            "adjudicated_conditional_reason": adj_reason,
            "adjudicated_tool_name": adj_tool,
            "review_status": review_status,
            "adjudication_description": "tie broken by v1 draft" if review_status == "llm_majority" else review_status,
            "adjudication_method": adj_method,
            "passes_agree_strict": (r1["strict_label"] == r2["strict_label"]) and (r1["strict_label"] in LABELS),
            "passes_agree_normalized": agreed_norm,
            "has_tie_broken_majority": agreed_norm or has_majority,
            "min_confidence": min_conf,
            "v1_third_vote": v1_vote,
            "pass_1": {
                "strict_label": r1["strict_label"],
                "normalized_label": l1,
                "was_label_normalized": r1["was_label_normalized"],
                "label_normalization_rule": r1["label_normalization_rule"],
                "conditional_reason": r1["normalized_conditional_reason"],
                "tool_name": r1["tool_name"],
                "component_actions": r1["component_actions"],
                "confidence": c1,
                "latency_seconds": r1.get("latency_seconds"),
                "rationale": r1["rationale"],
                "model_name": r1["model_name"],
                "model_version": r1["model_version"],
                "prompt_version": r1["prompt_version"],
                "temperature": r1["temperature"],
                "annotated_at_utc": r1["annotated_at_utc"],
                "parse_status": r1["parse_status"],
            },
            "pass_2": {
                "strict_label": r2["strict_label"],
                "normalized_label": l2,
                "was_label_normalized": r2["was_label_normalized"],
                "label_normalization_rule": r2["label_normalization_rule"],
                "conditional_reason": r2["normalized_conditional_reason"],
                "tool_name": r2["tool_name"],
                "component_actions": r2["component_actions"],
                "confidence": c2,
                "latency_seconds": r2.get("latency_seconds"),
                "rationale": r2["rationale"],
                "model_name": r2["model_name"],
                "model_version": r2["model_version"],
                "prompt_version": r2["prompt_version"],
                "temperature": r2["temperature"],
                "annotated_at_utc": r2["annotated_at_utc"],
                "parse_status": r2["parse_status"],
            },
        })

    assert all(r["review_status"] in {"llm_agreed", "llm_majority", "needs_review"} for r in adjudicated)

    # Prioritize needs_review (cap 60): in-domain test -> unresolved disagreement -> low confidence
    needs_review_all = [r for r in adjudicated if r["review_status"] == "needs_review"]
    needs_review_sorted = sorted(
        needs_review_all,
        key=lambda r: (
            0 if (r["source"] == "constructed_in_domain" and r["source_split"] == "test") else 1,
            0 if not r["has_tie_broken_majority"] else 1,
            r["min_confidence"],
            r["example_id"],
        ),
    )
    needs_review_export = needs_review_sorted[:NEEDS_REVIEW_CAP]
    needs_review_remainder = needs_review_sorted[NEEDS_REVIEW_CAP:]

    needs_review_flat = [
        {
            "example_id": r["example_id"],
            "source": r["source"],
            "source_split": r["source_split"],
            "query": r["query"],
            "passes_agree_strict": r["passes_agree_strict"],
            "passes_agree_normalized": r["passes_agree_normalized"],
            "has_tie_broken_majority": r["has_tie_broken_majority"],
            "min_confidence": r["min_confidence"],
            "pass1_strict_label": r["pass_1"]["strict_label"],
            "pass1_normalized_label": r["pass_1"]["normalized_label"],
            "pass1_reason": r["pass_1"]["conditional_reason"],
            "pass1_conf": r["pass_1"]["confidence"],
            "pass1_rationale": r["pass_1"]["rationale"],
            "pass2_strict_label": r["pass_2"]["strict_label"],
            "pass2_normalized_label": r["pass_2"]["normalized_label"],
            "pass2_reason": r["pass_2"]["conditional_reason"],
            "pass2_conf": r["pass_2"]["confidence"],
            "pass2_rationale": r["pass_2"]["rationale"],
            "v1_third_vote_label": r["v1_third_vote"]["dora_label"] if r["v1_third_vote"] else None,
            "review_status": r["review_status"],
        }
        for r in needs_review_export
    ]

    # Blind 10% spot-check sample (seed 42), stratified across (source, source_split)
    rng = random.Random(SEED)
    blind_selected: list[dict[str, Any]] = []
    for src, spl in (
        ("clinc150", "validation"),
        ("clinc150", "test"),
        ("constructed_in_domain", "validation"),
        ("constructed_in_domain", "test"),
    ):
        bucket = [r for r in adjudicated if r["source"] == src and r["source_split"] == spl]
        k = max(1, round(len(bucket) * 0.10))
        blind_selected.extend(rng.sample(bucket, k))
    blind_selected.sort(key=lambda r: r["example_id"])
    blind_rows = [
        {
            "example_id": r["example_id"],
            "source": r["source"],
            "source_split": r["source_split"],
            "query": r["query"],
        }
        for r in blind_selected
    ]
    clinc_blind_rows = [r for r in blind_rows if r["source"] == "clinc150"]

    # All 90 in-domain items: blind CSV (shuffled deterministically so classes aren't grouped) + separate internal authored file
    in_domain_raw = load_jsonl(V2_INDOMAIN_VAL_PATH) + load_jsonl(V2_INDOMAIN_TEST_PATH)
    in_domain_map = {r["example_id"]: r for r in in_domain_raw}
    in_domain_adj = [r for r in adjudicated if r["source"] == "constructed_in_domain"]
    rng_ind = random.Random(SEED)
    in_domain_shuffled = list(in_domain_adj)
    rng_ind.shuffle(in_domain_shuffled)

    in_domain_blind_rows = [
        {
            "example_id": r["example_id"],
            "source": r["source"],
            "source_split": r["source_split"],
            "query": r["query"],
        }
        for r in in_domain_shuffled
    ]
    in_domain_authored_rows = [
        {
            "example_id": eid,
            "source_split": in_domain_map[eid]["source_split"],
            "query": in_domain_map[eid]["text"],
            "authored_intended_label": in_domain_map[eid].get("seed_expected_label"),
            "authored_conditional_reason": in_domain_map[eid].get("seed_conditional_reason"),
            "authored_tool_name": in_domain_map[eid].get("seed_tool_name"),
            "is_trap": in_domain_map[eid].get("is_trap", False),
            "original_domain_tag": in_domain_map[eid].get("original_label"),
        }
        for eid in sorted(in_domain_map.keys())
    ]

    # Track reports
    tracks_out = {}
    for tname in ("clinc150", "constructed_in_domain"):
        sub = [r for r in adjudicated if r["source"] == tname]
        strict_m = compute_two_way_metrics(sub, "strict_label")
        norm_m = compute_two_way_metrics(sub, "normalized_label")
        buckets_norm = {}
        for bname in ("<0.6", "0.6-0.8", ">=0.8"):
            bsub = [r for r in sub if conf_bucket(r["min_confidence"]) == bname]
            buckets_norm[bname] = {
                "count": len(bsub),
                "normalized_agreement_rate": round(sum(r["passes_agree_normalized"] for r in bsub) / len(bsub), 4) if bsub else None,
            }
        splits_out = {}
        for spl in ("validation", "test"):
            ssub = [r for r in sub if r["source_split"] == spl]
            splits_out[spl] = {
                "total": len(ssub),
                "review_status_counts": dict(sorted(Counter(r["review_status"] for r in ssub).items())),
                "adjudicated_label_counts": dict(sorted(Counter(str(r["adjudicated_label"]) for r in ssub).items())),
                "strict_raw_agreement": round(sum(r["passes_agree_strict"] for r in ssub) / len(ssub), 4) if ssub else None,
                "normalized_raw_agreement": round(sum(r["passes_agree_normalized"] for r in ssub) / len(ssub), 4) if ssub else None,
                "pass1_invalid_count": sum(1 for r in ssub if r["pass_1"]["strict_label"] not in LABELS),
                "pass2_strict_invalid_count": sum(1 for r in ssub if r["pass_2"]["strict_label"] not in LABELS),
                "pass2_normalized_invalid_count": sum(1 for r in ssub if r["pass_2"]["normalized_label"] not in LABELS),
            }
        tracks_out[tname] = {
            "total": len(sub),
            "strict_invalid_disagree": strict_m,
            "normalized": norm_m,
            "review_status_counts": dict(sorted(Counter(r["review_status"] for r in sub).items())),
            "adjudicated_label_counts": dict(sorted(Counter(str(r["adjudicated_label"]) for r in sub).items())),
            "agreement_by_min_confidence_bucket_normalized": buckets_norm,
            "splits": splits_out,
        }

    # Write v5 outputs
    write_jsonl(RB_DIR / "adjudicated_benchmark_v5.jsonl", adjudicated)
    write_jsonl(RB_DIR / "needs_review_v5.jsonl", needs_review_export)
    write_csv(
        RB_DIR / "needs_review_v5.csv",
        needs_review_flat,
        list(needs_review_flat[0].keys()) if needs_review_flat else ["example_id"],
    )
    write_jsonl(RB_DIR / "blind_spotcheck_10pct_seed42_v5.jsonl", blind_rows)
    write_csv(
        RB_DIR / "blind_spotcheck_10pct_seed42_v5.csv",
        blind_rows,
        ["example_id", "source", "source_split", "query"],
    )
    write_jsonl(RB_DIR / "clinc_blind_spotcheck_10pct_seed42_v5.jsonl", clinc_blind_rows)
    write_csv(
        RB_DIR / "clinc_blind_spotcheck_10pct_seed42_v5.csv",
        clinc_blind_rows,
        ["example_id", "source", "source_split", "query"],
    )
    write_csv(
        RB_DIR / "in_domain_90_blind_v5.csv",
        in_domain_blind_rows,
        ["example_id", "source", "source_split", "query"],
    )
    write_jsonl(INTERNAL_DIR / "in_domain_90_authored_intended_v5.jsonl", in_domain_authored_rows)
    write_jsonl(RB_DIR / "pass_disagreements_v5.jsonl", disagreements)

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "version": "v5",
        "normalization_rule": {
            "description": "Identical deterministic rule on Pass 1 and Pass 2: map strict INVALID records whose raw JSON 'label' field is one of {missing_info, ambiguous, unsupported_capability, non_action_or_query} -> CONDITIONAL, logging provenance per record.",
            "reason_set": sorted(REASON_TO_CONDITIONAL),
            "pass1_normalized_count": sum(1 for r in p1_v5 if r["was_label_normalized"]),
            "pass2_normalized_count": sum(1 for r in p2_v5 if r["was_label_normalized"]),
            "pass1_strict_invalid_count": sum(1 for r in p1_v5 if r["strict_label"] not in LABELS),
            "pass1_normalized_invalid_count": sum(1 for r in p1_v5 if r["normalized_label"] not in LABELS),
            "pass2_strict_invalid_count": sum(1 for r in p2_v5 if r["strict_label"] not in LABELS),
            "pass2_normalized_invalid_count": sum(1 for r in p2_v5 if r["normalized_label"] not in LABELS),
        },
        "v1_draft_provenance_audit": {
            "llm_majority_meaning": "tie broken by v1 draft",
            "clinc_v1_file": "evaluation/router_benchmark/clinc_val_test_auto_draft_v1.jsonl",
            "clinc_v1_script": "scripts/generate_clinc_draft_annotations.py",
            "clinc_v1_used_clinc_original_intent_labels": True,
            "clinc_v1_used_minilm_router_outputs": False,
            "clinc_v1_used_qwen_outputs": False,
            "clinc_v1_detail": "Verified in generate_clinc_draft_annotations.py: classified records via INFO_OR_CHAT_INTENTS / UNSUPPORTED_ACTION_INTENTS lookup on record['original_label'], regex heuristics, and EXPLICIT_CASES overrides (zero SemanticRouter or Qwen calls).",
            "in_domain_v1_file": "evaluation/router_benchmark/in_domain_all_v1.jsonl",
            "in_domain_v1_script": "scripts/build_in_domain_router_benchmark.py",
            "in_domain_v1_used_clinc_original_intent_labels": False,
            "in_domain_v1_used_minilm_router_outputs": False,
            "in_domain_v1_used_qwen_outputs": False,
            "in_domain_v1_detail": "Verified in build_in_domain_router_benchmark.py: authored scenarios assigned by dora_eng_assistant with zero SemanticRouter, Qwen, or CLINC calls.",
            "independence_caveat": "v1 drafts were produced by dora_eng_assistant and CLINC v1 depended on CLINC original_label strings; therefore 'llm_majority' ('tie broken by v1 draft') is NOT an independent third annotator.",
        },
        "threshold_selection_record": {
            "final_fixed_threshold": 0.30,
            "status": "FINAL_FIXED_NO_FURTHER_TUNING",
            "selected_on_file": "results/router/router_eval_validation_v1_draft.json",
            "selection_criterion": "Maximum macro-F1 on adjudicated constructed_in_domain validation split (tie-break closest to 0.40).",
            "exact_data_used": {
                "constructed_in_domain_validation_adjudicated_n": 21,
                "constructed_in_domain_validation_total_n": 30,
                "excluded_unresolved_needs_review_n": 9,
                "class_counts_in_selection_split": {"DIRECT": 4, "CONDITIONAL": 8, "DECOMPOSE": 9},
                "clinc150_validation_n": 133,
                "note": "Sweep values [0.25..0.65] yielded macro-F1=0.5135 at 0.30 vs 0.3977 at 0.40 on n=21 constructed_in_domain validation (clinc150 validation at 0.30: 93.98% acc, 0.3230 macro-F1).",
            },
        },
        "tracks": tracks_out,
        "disagreement_count_normalized": len(disagreements),
        "needs_review_summary": {
            "total_needs_review": len(needs_review_sorted),
            "cap": NEEDS_REVIEW_CAP,
            "exported_count": len(needs_review_export),
            "remainder_count": len(needs_review_remainder),
        },
        "blind_exports": {
            "stratified_blind_spotcheck_csv": "evaluation/router_benchmark/blind_spotcheck_10pct_seed42_v5.csv",
            "stratified_blind_spotcheck_count": len(blind_rows),
            "clinc_blind_spotcheck_csv": "evaluation/router_benchmark/clinc_blind_spotcheck_10pct_seed42_v5.csv",
            "clinc_blind_spotcheck_count": len(clinc_blind_rows),
            "in_domain_all_90_blind_csv": "evaluation/router_benchmark/in_domain_90_blind_v5.csv",
            "in_domain_all_90_blind_count": len(in_domain_blind_rows),
            "internal_authored_intended_jsonl": "evaluation/router_benchmark/internal/in_domain_90_authored_intended_v5.jsonl",
        },
    }

    (RB_DIR / "annotation_agreement_report_v5.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    nr = report["normalization_rule"]
    vp = report["v1_draft_provenance_audit"]
    ts = report["threshold_selection_record"]
    md_lines = [
        "# DORA Two-Pass LLM Annotation Normalization & Adjudication Report (v5)",
        "",
        "## 1. Symmetric Normalization Rule (`v4` -> `v5`, `v4` untouched)",
        f"- **Rule:** {nr['description']}",
        f"- **Invalid-label counts per pass:** Pass 1 `strict={nr['pass1_strict_invalid_count']}` -> `normalized={nr['pass1_normalized_invalid_count']}` (`{nr['pass1_normalized_count']}` mapped); Pass 2 `strict={nr['pass2_strict_invalid_count']}` -> `normalized={nr['pass2_normalized_invalid_count']}` (`{nr['pass2_normalized_count']}` mapped).",
        "",
        "## 2. Provenance of `v1` Drafts & Meaning of `llm_majority`",
        "- **`llm_majority` definition:** **tie broken by v1 draft** (Pass 1 and Pass 2 disagreed on normalized labels, and the `v1` auto-draft matched one pass).",
        f"- **Did `clinc_val_test_auto_draft_v1.jsonl` use CLINC original intent labels?** **Yes** (`{vp['clinc_v1_detail']}`).",
        f"- **Did `v1` drafts (`clinc` or `in_domain`) use MiniLM `SemanticRouter` outputs or Qwen outputs?** **No** (`SemanticRouter=False`, `Qwen=False`, verified across `generate_clinc_draft_annotations.py` and `build_in_domain_router_benchmark.py`).",
        f"- **Caveat:** {vp['independence_caveat']} Inter-annotator agreement and Cohen's kappa measure model consistency, **not human ground truth**.",
        "",
    ]
    for tname, tdata in tracks_out.items():
        st = tdata["strict_invalid_disagree"]
        nm = tdata["normalized"]
        md_lines.extend([
            f"## 3. Track: `{tname}` (n={tdata['total']})",
            f"- **Strict (invalid = disagree):** raw agreement=`{st['raw_agreement_invalid_disagree']}`, Cohen's kappa=`{st['cohens_kappa_invalid_disagree']}`, invalid counts=`P1:{st['pass1_invalid_count']}, P2:{st['pass2_invalid_count']}`",
            f"- **Normalized:** raw agreement=`{nm['raw_agreement_invalid_disagree']}`, Cohen's kappa=`{nm['cohens_kappa_invalid_disagree']}`, invalid counts=`P1:{nm['pass1_invalid_count']}, P2:{nm['pass2_invalid_count']}`",
            f"- **Adjudication counts (`v5`):** `{tdata['review_status_counts']}` | Labels: `{tdata['adjudicated_label_counts']}`",
            f"- **Strict per-class:** `{st['per_class']}`",
            f"- **Normalized per-class:** `{nm['per_class']}`",
            f"- **Splits:** `{tdata['splits']}`",
            "",
        ])
    md_lines.extend([
        "## 4. Final Fixed Router Threshold (`0.30`)",
        f"- **Fixed threshold:** `{ts['final_fixed_threshold']}` (selected once on `{ts['selected_on_file']}`; **no further router/anchor/threshold tuning allowed**).",
        f"- **Exact validation data used:** `constructed_in_domain` `validation` adjudicated subset (`n={ts['exact_data_used']['constructed_in_domain_validation_adjudicated_n']}` of `{ts['exact_data_used']['constructed_in_domain_validation_total_n']}`, `{ts['exact_data_used']['excluded_unresolved_needs_review_n']}` `needs_review` excluded; class counts `{ts['exact_data_used']['class_counts_in_selection_split']}`), alongside `clinc150` validation (`n={ts['exact_data_used']['clinc150_validation_n']}`).",
        "",
        "## 5. Exports for Author Review (Labels Hidden Where Blind)",
        f"- **`needs_review_v5.csv`:** `{report['needs_review_summary']['exported_count']}` items (remainder `{report['needs_review_summary']['remainder_count']}`).",
        f"- **All 90 In-Domain Blind CSV:** `evaluation/router_benchmark/in_domain_90_blind_v5.csv` (`{len(in_domain_blind_rows)}` items, labels hidden).",
        f"- **CLINC Blind 10% Spot-Check CSV:** `evaluation/router_benchmark/clinc_blind_spotcheck_10pct_seed42_v5.csv` (`{len(clinc_blind_rows)}` items, labels hidden; also included in stratified `blind_spotcheck_10pct_seed42_v5.csv` [`{len(blind_rows)}` items]).",
        "- **Authored Intended Classes (Do Not Open Until Review Done):** `evaluation/router_benchmark/internal/in_domain_90_authored_intended_v5.jsonl`.",
    ])
    (RB_DIR / "annotation_agreement_report_v5.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "tracks"}, indent=2))
    print("TRACK SUMMARIES:")
    for tname, tdata in tracks_out.items():
        print(
            tname,
            "strict_agree=", tdata["strict_invalid_disagree"]["raw_agreement_invalid_disagree"],
            "strict_kappa=", tdata["strict_invalid_disagree"]["cohens_kappa_invalid_disagree"],
            "norm_agree=", tdata["normalized"]["raw_agreement_invalid_disagree"],
            "norm_kappa=", tdata["normalized"]["cohens_kappa_invalid_disagree"],
            "review_status=", tdata["review_status_counts"],
        )


if __name__ == "__main__":
    main()
