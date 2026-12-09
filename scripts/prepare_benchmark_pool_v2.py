#!/usr/bin/env python3
"""Prepare leakage-free v2 benchmark candidate splits (without overwriting v1 drafts).

1. Generates 90 constructed in-domain cases (30/class) independent of router anchors
   and dora_train templates, split 30 validation / 60 test (seed=42).
2. Removes exact and near-duplicate CLINC validation/test items (MiniLM cosine >= 0.85)
   against router anchors, dora_train.jsonl, clinc_routing_train.jsonl, and cross-split
   validation-vs-test overlaps (dropping the test-side duplicate so test stays clean).
3. Verifies zero remaining collisions >= 0.85 across all v2 candidate splits and references.
"""

import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.schemas.tool_schemas import TOOL_SCHEMAS
from router import semantic_router as sr

RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
ANNOT_SRC_DIR = PROJECT_ROOT / "training" / "datasets" / "annotations"

SEED = 42
SIM_THRESHOLD = 0.85
NOW_UTC = datetime.now(timezone.utc).isoformat()

# 30 DIRECT, 30 CONDITIONAL, 30 DECOMPOSE — authored independently of router anchors & dora_train
DIRECT_CASES = [
    # Calendar (6, incl. 2 traps)
    ("Schedule a dentist checkup on 2026-12-18 at 10:30.", "create_event", None, "calendar", False),
    ("Pull up every calendar booking on 2026-12-22.", "list_events", None, "calendar", False),
    ("Look up quarterly review sessions on my calendar.", "search_events", None, "calendar", False),
    ("Clear appointment EVT204 from my schedule.", "delete_event", None, "calendar", False),
    ("Change the venue of event EVT310 to Auditorium B.", "update_event", None, "calendar", False),
    ("Book a calendar event for Research and Development sync on 2026-12-19 at 14:00.", "create_event", None, "calendar", True),
    # Reminders (6, incl. 2 traps)
    ("Remind me to renew my passport on 2026-12-28 at 09:00.", "create_reminder", None, "reminders", False),
    ("Display my reminder entries dated 2026-12-16.", "list_reminders", None, "reminders", False),
    ("Check off reminder REM208 as finished.", "complete_reminder", None, "reminders", False),
    ("Erase alert REM312 from my reminders.", "delete_reminder", None, "reminders", False),
    ("Shift reminder REM401 to 17:30.", "update_reminder", None, "reminders", False),
    ("Set a reminder on 2026-12-21 at 08:30 for health and safety inspection.", "create_reminder", None, "reminders", True),
    # Notes (6, incl. 2 traps)
    ("Create a note titled Lab Protocol with content: Calibrate sensor before logging.", "create_note", None, "notes", False),
    ("Display the text saved in note NOTE215.", "read_note", None, "notes", False),
    ("Rename note NOTE309 to Hardware Inventory.", "update_note", None, "notes", False),
    ("Purge note NOTE418.", "delete_note", None, "notes", False),
    ("Create a note titled Arts and Crafts with content: Buy acrylic paint and brushes.", "create_note", None, "notes", True),
    ("Look through saved notes for terms and conditions.", "search_notes", None, "notes", True),
    # Tasks (6, incl. 2 traps)
    ("Add a high-priority task titled Submit ethics clearance form.", "create_task", None, "tasks", False),
    ("Filter my task backlog to medium priority items.", "list_tasks", None, "tasks", False),
    ("Reschedule task TSK220 deadline to 2026-12-29.", "update_task", None, "tasks", False),
    ("Finish up task TSK305.", "complete_task", None, "tasks", False),
    ("Drop task TSK411 from my backlog.", "delete_task", None, "tasks", False),
    ("Create a task called Review supply and demand report.", "create_task", None, "tasks", True),
    # Files (6, incl. 2 traps)
    ("Browse files stored inside the invoices directory.", "list_files", None, "files", False),
    ("Locate all csv spreadsheets inside datasets.", "search_files", None, "files", False),
    ("Print out configs/pipeline.yaml.", "read_file", None, "files", False),
    ("Relocate drafts/chapter2.tex into submitted/chapter2.tex.", "move_file", None, "files", False),
    ("Change filename notes/raw_log.txt to clean_log.txt.", "rename_file", None, "files", False),
    ("Search my files for questions and answers.", "search_files", None, "files", True),
]

CONDITIONAL_CASES = [
    ("Schedule a team retrospective next week.", None, "missing_info", "calendar", False),
    ("Update my dentist appointment to another room.", None, "missing_info", "calendar", False),
    ("Remind me to take my medication.", None, "missing_info", "reminders", False),
    ("Postpone reminder REM205.", None, "missing_info", "reminders", False),
    ("Save a quick note about the seminar.", None, "missing_info", "notes", False),
    ("Rename that report file.", None, "missing_info", "files", False),
    ("Move my presentation slides into the archive folder.", None, "missing_info", "files", False),
    ("Cancel one of my tasks.", None, "missing_info", "tasks", False),
    ("Schedule a research and development workshop.", None, "missing_info", "calendar", True),
    ("Create a note on pros and cons.", None, "missing_info", "notes", True),
    ("Change it to tomorrow evening.", None, "ambiguous", "calendar", False),
    ("Remove the old entry from my list.", None, "ambiguous", "tasks", False),
    ("Maybe clean up my reminders later.", None, "ambiguous", "reminders", False),
    ("Do something with the budget document.", None, "ambiguous", "files", False),
    ("I might want to adjust the schedule for Friday.", None, "ambiguous", "calendar", False),
    ("Sort out my notes and stuff.", None, "ambiguous", "notes", True),
    ("Send an email to Dr. Mehreen with the draft PDF.", None, "unsupported_capability", "external", False),
    ("Book a train ticket from Islamabad to Lahore.", None, "unsupported_capability", "external", False),
    ("Compress the logs folder into a zip archive.", None, "unsupported_capability", "external", False),
    ("Play ambient focus music on my speakers.", None, "unsupported_capability", "external", False),
    ("Translate the abstract from English to German.", None, "unsupported_capability", "external", False),
    ("Check the weather forecast for Karachi tomorrow.", None, "unsupported_capability", "external", False),
    ("Download and install pandas into my environment.", None, "unsupported_capability", "external", True),
    ("Sign and encrypt the PDF contract.", None, "unsupported_capability", "external", True),
    ("What is the difference between LoRA and QLoRA?", None, "non_action_or_query", "general", True),
    ("How does cosine similarity work in sentence embeddings?", None, "non_action_or_query", "general", False),
    ("Why is privacy important for on-device assistants?", None, "non_action_or_query", "general", False),
    ("Thanks, that helps a lot!", None, "non_action_or_query", "general", False),
    ("Compare precision and recall for imbalanced routing.", None, "non_action_or_query", "general", True),
    ("Good morning, how are you doing today?", None, "non_action_or_query", "general", False),
]

DECOMPOSE_CASES = [
    ("Schedule a code review on 2026-12-18 at 11:00 and add a task to prepare the diff.", None, None, "compound", False),
    ("List my calendar events for 2026-12-20 and show my high-priority tasks.", None, None, "compound", False),
    ("Create a note titled Sprint Summary with content: All tests green, then mark task TSK108 as completed.", None, None, "compound", False),
    ("Search my notes for dataset splits and search files for manifest.", None, None, "compound", False),
    ("Delete reminder REM112 and remove calendar event EVT119.", None, None, "compound", False),
    ("Read note NOTE201, also list all files in reports.", None, None, "compound", False),
    ("Rename logs/run1.txt to baseline.txt and move it to archive/baseline.txt.", None, None, "compound", False),
    ("Create a reminder to call the clinic on 2026-12-21 at 10:00 plus create a task to collect lab results.", None, None, "compound", False),
    ("Update task TSK204 priority to high and update event EVT209 time to 16:00.", None, None, "compound", False),
    ("Show all my reminders and list files in documents.", None, None, "compound", False),
    ("Read file notes/agenda.md and create a note titled Meeting Agenda with content: Review Q4 milestones.", None, None, "compound", False),
    ("Complete reminder REM301, after that delete note NOTE302.", None, None, "compound", False),
    ("Search calendar events for thesis defense and search notes for committee feedback.", None, None, "compound", False),
    ("Move reports/v1.pdf to archive/v1.pdf as well as update task TSK310 due date to 2026-12-24.", None, None, "compound", False),
    ("Update note NOTE405 content to Finalized draft and complete task TSK405.", None, None, "compound", False),
    ("Create a calendar event for Flight Check-in on 2026-12-23 at 07:00 and set a reminder to pack passport on 2026-12-22 at 20:00.", None, None, "compound", False),
    ("Show my low-priority tasks and show my reminders for 2026-12-19.", None, None, "compound", False),
    ("Delete task TSK501, delete reminder REM501, and delete note NOTE501.", None, None, "compound", False),
    ("Rename data/temp.csv to eval_v2.csv, then read data/eval_v2.csv.", None, None, "compound", False),
    ("Search files for pdf proposals and create a task titled Organize proposal PDFs.", None, None, "compound", False),
    ("First check my calendar for 2026-12-27; next email the summary to Dr. Alam.", None, None, "compound", False),
    ("Set a reminder for tomorrow at 9 AM, then send a WhatsApp message to Ali.", None, None, "compound", False),
    ("Read reports/summary.txt. Create a task to fix the formatting.", None, None, "compound", True),
    ("List all my tasks; additionally show my calendar events.", None, None, "compound", False),
    ("Update reminder REM602 date to 2026-12-26 and book a flight to Karachi.", None, None, "compound", False),
    ("Create a note titled Groceries with content: Milk and bread, then add a task to visit the store.", None, None, "compound", True),
    ("Find files named invoice in finance, open the latest one.", None, None, "compound", True),
    ("Clear task TSK610 as done while creating a reminder to archive logs on 2026-12-30 at 18:00.", None, None, "compound", True),
    ("Check my tasks for today; also remind me to back up the drive on 2026-12-25 at 21:00.", None, None, "compound", False),
    ("Search my notes for research and development and create a task to summarize findings.", None, None, "compound", True),
]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_in_domain_v2() -> tuple[list[dict], list[dict]]:
    grouped = {"DIRECT": DIRECT_CASES, "CONDITIONAL": CONDITIONAL_CASES, "DECOMPOSE": DECOMPOSE_CASES}
    rng = random.Random(SEED)
    prefix_map = {"DIRECT": "dir", "CONDITIONAL": "con", "DECOMPOSE": "dec"}
    val_records, test_records = [], []

    for label, items in grouped.items():
        traps = [item for item in items if item[4]]
        non_traps = [item for item in items if not item[4]]
        rng.shuffle(traps)
        rng.shuffle(non_traps)
        val_trap_n = max(1, round(len(traps) / 3)) if traps else 0
        val_items = traps[:val_trap_n] + non_traps[: (10 - val_trap_n)]
        test_items = traps[val_trap_n:] + non_traps[(10 - val_trap_n) :]
        rng.shuffle(val_items)
        rng.shuffle(test_items)

        for split_name, split_tag, split_list, bucket in (
            ("validation", "val", val_items, val_records),
            ("test", "test", test_items, test_records),
        ):
            for idx, (text, tool_name, reason, domain, is_trap) in enumerate(split_list, start=1):
                if label == "DIRECT" and tool_name not in TOOL_SCHEMAS:
                    raise ValueError(f"Unknown tool {tool_name}")
                bucket.append({
                    "example_id": f"dora_rt_{split_tag}_{prefix_map[label]}_{idx:03d}",
                    "text": text,
                    "source": "constructed_in_domain",
                    "source_split": split_name,
                    "original_label": domain,
                    "seed_expected_label": label,
                    "seed_conditional_reason": reason,
                    "seed_tool_name": tool_name,
                    "is_trap": is_trap,
                    "created_at_utc": NOW_UTC,
                })
    rng.shuffle(val_records)
    rng.shuffle(test_records)
    return val_records, test_records


def main() -> None:
    model = SentenceTransformer(sr.MODEL_NAME, device="cuda")

    anchors = list(sr.DIRECT_ANCHORS) + list(sr.CONDITIONAL_ANCHORS) + list(sr.DECOMPOSE_ANCHORS)
    dora_train_texts = sorted({
        m["content"].strip()
        for r in load_jsonl(PROJECT_ROOT / "training/datasets/dora_train.jsonl")
        for m in r["messages"]
        if m["role"] == "user"
    })
    clinc_train_texts = [r["text"].strip() for r in load_jsonl(ANNOT_SRC_DIR / "clinc_routing_train.jsonl")]

    ref_pools = {
        "router_anchors": anchors,
        "dora_train": dora_train_texts,
        "clinc_train": clinc_train_texts,
    }
    ref_embs = {
        name: model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        for name, texts in ref_pools.items()
    }

    ind_val, ind_test = build_in_domain_v2()
    clinc_val = load_jsonl(ANNOT_SRC_DIR / "clinc_routing_validation.jsonl")
    clinc_test = load_jsonl(ANNOT_SRC_DIR / "clinc_routing_test.jsonl")

    # Verify in_domain_v2 has zero collisions >= 0.85 against references or each other
    for name, rows in (("in_domain_validation", ind_val), ("in_domain_test", ind_test)):
        emb = model.encode([r["text"] for r in rows], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        for ref_name, r_emb in ref_embs.items():
            sims = np.matmul(emb, r_emb.T)
            max_sim = float(np.max(sims))
            if max_sim >= SIM_THRESHOLD:
                idx = int(np.argmax(np.max(sims, axis=1)))
                raise RuntimeError(f"{name} collision {max_sim:.4f} on {rows[idx]['example_id']}: {rows[idx]['text']!r}")
    emb_iv = model.encode([r["text"] for r in ind_val], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    emb_it = model.encode([r["text"] for r in ind_test], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    assert float(np.max(np.matmul(emb_iv, emb_it.T))) < SIM_THRESHOLD

    # Filter CLINC val/test against reference pools and val-vs-test overlaps
    removed_log = []

    def filter_vs_refs(rows: list[dict], split_name: str) -> list[dict]:
        emb = model.encode([r["text"].strip() for r in rows], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        kept = []
        for i, row in enumerate(rows):
            best_sim = -1.0
            best_pool = None
            best_match = None
            exact_hit = False
            for ref_name, r_emb in ref_embs.items():
                sims = np.matmul(emb[i], r_emb.T)
                j = int(np.argmax(sims))
                sim = float(sims[j])
                is_exact = row["text"].strip().casefold() == ref_pools[ref_name][j].strip().casefold()
                if is_exact or sim > best_sim:
                    best_sim = sim
                    best_pool = ref_name
                    best_match = ref_pools[ref_name][j]
                    if is_exact:
                        exact_hit = True
            if exact_hit or best_sim >= SIM_THRESHOLD:
                removed_log.append({
                    "split": split_name,
                    "example_id": row["example_id"],
                    "text": row["text"],
                    "reason": f"near_duplicate_{best_pool}",
                    "matched_text": best_match,
                    "cosine_similarity": round(best_sim, 4),
                    "exact_match": exact_hit,
                })
            else:
                kept.append(row)
        return kept

    clinc_val_clean = filter_vs_refs(clinc_val, "clinc_validation")
    clinc_test_clean_step1 = filter_vs_refs(clinc_test, "clinc_test")

    # Cross-split filter: clinc_test vs clinc_val_clean (remove test side if >= 0.85)
    emb_cv = model.encode([r["text"].strip() for r in clinc_val_clean], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    emb_ct = model.encode([r["text"].strip() for r in clinc_test_clean_step1], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    clinc_test_clean = []
    for i, row in enumerate(clinc_test_clean_step1):
        sims = np.matmul(emb_ct[i], emb_cv.T)
        j = int(np.argmax(sims))
        sim = float(sims[j])
        is_exact = row["text"].strip().casefold() == clinc_val_clean[j]["text"].strip().casefold()
        if is_exact or sim >= SIM_THRESHOLD:
            removed_log.append({
                "split": "clinc_test",
                "example_id": row["example_id"],
                "text": row["text"],
                "reason": "near_duplicate_clinc_validation",
                "matched_text": clinc_val_clean[j]["text"],
                "cosine_similarity": round(sim, 4),
                "exact_match": is_exact,
            })
        else:
            clinc_test_clean.append(row)

    # Also check clinc splits vs in_domain splits
    for cname, crows in (("clinc_validation", clinc_val_clean), ("clinc_test", clinc_test_clean)):
        ce = model.encode([r["text"] for r in crows], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        for iname, iemb in (("in_domain_validation", emb_iv), ("in_domain_test", emb_it)):
            assert float(np.max(np.matmul(ce, iemb.T))) < SIM_THRESHOLD, f"{cname} vs {iname} collision"

    write_jsonl(RB_DIR / "in_domain_validation_v2.jsonl", ind_val)
    write_jsonl(RB_DIR / "in_domain_test_v2.jsonl", ind_test)
    write_jsonl(RB_DIR / "in_domain_all_v2.jsonl", ind_val + ind_test)
    write_jsonl(RB_DIR / "clinc_validation_clean_v2.jsonl", clinc_val_clean)
    write_jsonl(RB_DIR / "clinc_test_clean_v2.jsonl", clinc_test_clean)

    leakage_report = {
        "created_at_utc": NOW_UTC,
        "embedding_model": sr.MODEL_NAME,
        "cosine_similarity_threshold": SIM_THRESHOLD,
        "original_counts": {
            "clinc_validation": len(clinc_val),
            "clinc_test": len(clinc_test),
            "in_domain_validation": len(ind_val),
            "in_domain_test": len(ind_test),
        },
        "removed_counts": {
            "clinc_validation": len(clinc_val) - len(clinc_val_clean),
            "clinc_test": len(clinc_test) - len(clinc_test_clean),
            "in_domain_validation": 0,
            "in_domain_test": 0,
            "total_removed": len(removed_log),
        },
        "clean_counts": {
            "clinc_validation": len(clinc_val_clean),
            "clinc_test": len(clinc_test_clean),
            "in_domain_validation": len(ind_val),
            "in_domain_test": len(ind_test),
            "total_clean": len(clinc_val_clean) + len(clinc_test_clean) + len(ind_val) + len(ind_test),
        },
        "removed_items": removed_log,
    }
    (RB_DIR / "leakage_removal_report_v2.json").write_text(
        json.dumps(leakage_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in leakage_report.items() if k != "removed_items"}, indent=2))


if __name__ == "__main__":
    main()
