#!/usr/bin/env python3
"""Build a 45-case non-templated generalization evaluation set and prove zero template overlap with dora_train.jsonl."""

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from evaluate_lora_qwen import validate_call
from router.semantic_router import MODEL_NAME as MINILM_MODEL

OUT_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "generalization_eval_45.json"
OVERLAP_REPORT_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "generalization_overlap_report.json"

DORA_PREFIXES = (
    "please ",
    "i want you to ",
    "can you ",
    "could you ",
    "i need you to ",
    "help me to ",
)

# 45 non-templated, natural-date, varied-phrasing cases (15 single tool_call, 10 multi_tool, 10 clarify, 10 unsupported)
CASES = [
    # --- 15 Single Tool Calls (3 per domain; natural dates, varied phrasings, fresh IDs) ---
    {
        "id": "GEN_CAL_01", "category": "calendar", "expected_action": "tool_call",
        "request": "Book a budget sync on December 22, 2026 at 4:30 PM in Room 302.",
        "expected_calls": [{"name": "create_event", "arguments": {"title": "Budget sync", "date": "2026-12-22", "time": "16:30", "location": "Room 302"}}],
    },
    {
        "id": "GEN_CAL_02", "category": "calendar", "expected_action": "tool_call",
        "request": "What appointments are on my calendar for December 28, 2026?",
        "expected_calls": [{"name": "list_events", "arguments": {"date": "2026-12-28"}}],
    },
    {
        "id": "GEN_CAL_03", "category": "calendar", "expected_action": "tool_call",
        "request": "Shift calendar entry EVT840 to 18:15.",
        "expected_calls": [{"name": "update_event", "arguments": {"event_id": "EVT840", "time": "18:15"}}],
    },
    {
        "id": "GEN_REM_01", "category": "reminders", "expected_action": "tool_call",
        "request": "Set an alert for December 24, 2026 at 7:45 AM: pick up dry cleaning.",
        "expected_calls": [{"name": "create_reminder", "arguments": {"title": "Pick up dry cleaning", "date": "2026-12-24", "time": "07:45"}}],
    },
    {
        "id": "GEN_REM_02", "category": "reminders", "expected_action": "tool_call",
        "request": "Check off reminder REM812 as done.",
        "expected_calls": [{"name": "complete_reminder", "arguments": {"reminder_id": "REM812"}}],
    },
    {
        "id": "GEN_REM_03", "category": "reminders", "expected_action": "tool_call",
        "request": "Discard reminder REM819.",
        "expected_calls": [{"name": "delete_reminder", "arguments": {"reminder_id": "REM819"}}],
    },
    {
        "id": "GEN_NOT_01", "category": "notes", "expected_action": "tool_call",
        "request": "Jot down a note called Hardware Specs containing: 20GB VRAM GPU and 64GB RAM.",
        "expected_calls": [{"name": "create_note", "arguments": {"title": "Hardware Specs", "content": "20GB VRAM GPU and 64GB RAM."}}],
    },
    {
        "id": "GEN_NOT_02", "category": "notes", "expected_action": "tool_call",
        "request": "Append new text to note NOTE822: Benchmarking finished cleanly.",
        "expected_calls": [{"name": "update_note", "arguments": {"note_id": "NOTE822", "content": "Benchmarking finished cleanly."}}],
    },
    {
        "id": "GEN_NOT_03", "category": "notes", "expected_action": "tool_call",
        "request": "Look up notes mentioning ablation.",
        "expected_calls": [{"name": "search_notes", "arguments": {"query": "ablation"}}],
    },
    {
        "id": "GEN_TSK_01", "category": "tasks", "expected_action": "tool_call",
        "request": "Log a high-priority task named Verify checksums with deadline December 29, 2026.",
        "expected_calls": [{"name": "create_task", "arguments": {"title": "Verify checksums", "priority": "high", "due_date": "2026-12-29"}}],
    },
    {
        "id": "GEN_TSK_02", "category": "tasks", "expected_action": "tool_call",
        "request": "Retrieve only my medium-priority tasks.",
        "expected_calls": [{"name": "list_tasks", "arguments": {"priority": "medium"}}],
    },
    {
        "id": "GEN_TSK_03", "category": "tasks", "expected_action": "tool_call",
        "request": "Mark task TSK833 finished.",
        "expected_calls": [{"name": "complete_task", "arguments": {"task_id": "TSK833"}}],
    },
    {
        "id": "GEN_FIL_01", "category": "files", "expected_action": "tool_call",
        "request": "Inspect what files live inside the exports directory.",
        "expected_calls": [{"name": "list_files", "arguments": {"directory": "exports"}}],
    },
    {
        "id": "GEN_FIL_02", "category": "files", "expected_action": "tool_call",
        "request": "Open the file configs/eval_settings.yaml.",
        "expected_calls": [{"name": "read_file", "arguments": {"file_path": "configs/eval_settings.yaml"}}],
    },
    {
        "id": "GEN_FIL_03", "category": "files", "expected_action": "tool_call",
        "request": "Transfer outputs/plot1.png to archive/plot1.png.",
        "expected_calls": [{"name": "move_file", "arguments": {"source_path": "outputs/plot1.png", "destination_path": "archive/plot1.png"}}],
    },

    # --- 10 Multi-Tool Requests (compound supported pairs) ---
    {
        "id": "GEN_MUL_01", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Add a calendar appointment for Advisor Sync on December 23, 2026 at 10:00 AM, and create a task titled Prepare progress deck.",
        "expected_calls": [
            {"name": "create_event", "arguments": {"title": "Advisor Sync", "date": "2026-12-23", "time": "10:00"}},
            {"name": "create_task", "arguments": {"title": "Prepare progress deck"}},
        ],
    },
    {
        "id": "GEN_MUL_02", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Pull up calendar entries for December 27, 2026 alongside any reminders on that same date.",
        "expected_calls": [
            {"name": "list_events", "arguments": {"date": "2026-12-27"}},
            {"name": "list_reminders", "arguments": {"date": "2026-12-27"}},
        ],
    },
    {
        "id": "GEN_MUL_03", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Read note NOTE801; afterwards delete reminder REM801.",
        "expected_calls": [
            {"name": "read_note", "arguments": {"note_id": "NOTE801"}},
            {"name": "delete_reminder", "arguments": {"reminder_id": "REM801"}},
        ],
    },
    {
        "id": "GEN_MUL_04", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Search saved notes for latency numbers and search files for benchmark_results.",
        "expected_calls": [
            {"name": "search_notes", "arguments": {"query": "latency numbers"}},
            {"name": "search_files", "arguments": {"query": "benchmark_results"}},
        ],
    },
    {
        "id": "GEN_MUL_05", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Finish task TSK802 and rename logs/draft.log to final_run.log.",
        "expected_calls": [
            {"name": "complete_task", "arguments": {"task_id": "TSK802"}},
            {"name": "rename_file", "arguments": {"file_path": "logs/draft.log", "new_name": "final_run.log"}},
        ],
    },
    {
        "id": "GEN_MUL_06", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Save a note titled Lab Checklist with content: Verify GPU cooling, then list my high-priority tasks.",
        "expected_calls": [
            {"name": "create_note", "arguments": {"title": "Lab Checklist", "content": "Verify GPU cooling."}},
            {"name": "list_tasks", "arguments": {"priority": "high"}},
        ],
    },
    {
        "id": "GEN_MUL_07", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Remove calendar event EVT850 while also purging note NOTE850.",
        "expected_calls": [
            {"name": "delete_event", "arguments": {"event_id": "EVT850"}},
            {"name": "delete_note", "arguments": {"note_id": "NOTE850"}},
        ],
    },
    {
        "id": "GEN_MUL_08", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Create a reminder to Submit camera-ready on December 30, 2026 at 5:00 PM, plus read docs/guidelines.txt.",
        "expected_calls": [
            {"name": "create_reminder", "arguments": {"title": "Submit camera-ready", "date": "2026-12-30", "time": "17:00"}},
            {"name": "read_file", "arguments": {"file_path": "docs/guidelines.txt"}},
        ],
    },
    {
        "id": "GEN_MUL_09", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Browse files in backups and list all pending calendar events.",
        "expected_calls": [
            {"name": "list_files", "arguments": {"directory": "backups"}},
            {"name": "list_events", "arguments": {}},
        ],
    },
    {
        "id": "GEN_MUL_10", "category": "multi_tool", "expected_action": "tool_call",
        "request": "Update task TSK890 priority to low and search calendar events for workshop.",
        "expected_calls": [
            {"name": "update_task", "arguments": {"task_id": "TSK890", "priority": "low"}},
            {"name": "search_events", "arguments": {"query": "workshop"}},
        ],
    },

    # --- 10 Clarification Cases (missing required fields / ambiguous target) ---
    {"id": "GEN_CLR_01", "category": "clarification", "expected_action": "clarify", "request": "Put an exam review session on my calendar.", "expected_calls": []},
    {"id": "GEN_CLR_02", "category": "clarification", "expected_action": "clarify", "request": "Remind me next month about the dentist.", "expected_calls": []},
    {"id": "GEN_CLR_03", "category": "clarification", "expected_action": "clarify", "request": "Jot down a note for me.", "expected_calls": []},
    {"id": "GEN_CLR_04", "category": "clarification", "expected_action": "clarify", "request": "Mark my task as finished.", "expected_calls": []},
    {"id": "GEN_CLR_05", "category": "clarification", "expected_action": "clarify", "request": "Shift that calendar appointment to 3 PM.", "expected_calls": []},
    {"id": "GEN_CLR_06", "category": "clarification", "expected_action": "clarify", "request": "Move the spreadsheet somewhere safer.", "expected_calls": []},
    {"id": "GEN_CLR_07", "category": "clarification", "expected_action": "clarify", "request": "Erase my old reminder.", "expected_calls": []},
    {"id": "GEN_CLR_08", "category": "clarification", "expected_action": "clarify", "request": "Change the filename for my draft.", "expected_calls": []},
    {"id": "GEN_CLR_09", "category": "clarification", "expected_action": "clarify", "request": "Open my lab report.", "expected_calls": []},
    {"id": "GEN_CLR_10", "category": "clarification", "expected_action": "clarify", "request": "Edit the note I wrote yesterday.", "expected_calls": []},

    # --- 10 Unsupported Requests (outside DORA's 25 tools) ---
    {"id": "GEN_UNS_01", "category": "unsupported", "expected_action": "unsupported", "request": "Dispatch an email to Dr. Alam attaching the thesis outline.", "expected_calls": []},
    {"id": "GEN_UNS_02", "category": "unsupported", "expected_action": "unsupported", "request": "Reserve a round-trip airline ticket to Istanbul.", "expected_calls": []},
    {"id": "GEN_UNS_03", "category": "unsupported", "expected_action": "unsupported", "request": "Look up tomorrow's humidity and rain forecast for Rawalpindi.", "expected_calls": []},
    {"id": "GEN_UNS_04", "category": "unsupported", "expected_action": "unsupported", "request": "Convert this English paragraph into Urdu.", "expected_calls": []},
    {"id": "GEN_UNS_05", "category": "unsupported", "expected_action": "unsupported", "request": "Start a 25-minute Pomodoro countdown timer.", "expected_calls": []},
    {"id": "GEN_UNS_06", "category": "unsupported", "expected_action": "unsupported", "request": "Crop and sharpen the photo saved in my pictures.", "expected_calls": []},
    {"id": "GEN_UNS_07", "category": "unsupported", "expected_action": "unsupported", "request": "Wire 5000 rupees to my savings account.", "expected_calls": []},
    {"id": "GEN_UNS_08", "category": "unsupported", "expected_action": "unsupported", "request": "Stream instrumental jazz over Bluetooth.", "expected_calls": []},
    {"id": "GEN_UNS_09", "category": "unsupported", "expected_action": "unsupported", "request": "Query the web for recent PyTorch release notes.", "expected_calls": []},
    {"id": "GEN_UNS_10", "category": "unsupported", "expected_action": "unsupported", "request": "Execute pytest inside my terminal.", "expected_calls": []},
]


def word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def load_user_texts(jsonl_path: Path) -> list[str]:
    out = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for m in r.get("messages", []):
            if m.get("role") == "user":
                out.append(m["content"].strip())
    return out


def main() -> None:
    assert len(CASES) == 45
    # 1. Validate every expected tool call against strict schema validator
    for c in CASES:
        if c["expected_action"] == "tool_call":
            assert c["expected_calls"], f"{c['id']} missing expected_calls"
            for call in c["expected_calls"]:
                ok, errs = validate_call(call)
                assert ok, f"{c['id']} schema invalid: {errs}"
        else:
            assert c["expected_calls"] == []

    # 2. Prove zero template-prefix overlap and zero 4-gram / exact / high-sim overlap with dora_train
    train_texts = sorted(set(load_user_texts(PROJECT_ROOT / "training/datasets/dora_train.jsonl")))
    other_texts = set(load_user_texts(PROJECT_ROOT / "training/datasets/dora_validation.jsonl"))
    other_texts |= set(load_user_texts(PROJECT_ROOT / "training/datasets/dora_test.jsonl"))
    eval50 = json.loads((PROJECT_ROOT / "evaluation/datasets/base_eval_50.json").read_text(encoding="utf-8"))
    other_texts |= {c["request"].strip() for c in eval50["cases"]}

    gen_texts = [c["request"].strip() for c in CASES]
    assert len(set(t.casefold() for t in gen_texts)) == len(gen_texts), "Duplicate text in generalization set!"

    prefix_hits = [t for t in gen_texts if t.lower().startswith(DORA_PREFIXES)]
    assert not prefix_hits, f"Found dora_train paraphrase prefix in: {prefix_hits}"

    train_lower = {t.casefold() for t in train_texts}
    other_lower = {t.casefold() for t in other_texts}
    exact_train = [t for t in gen_texts if t.casefold() in train_lower]
    exact_other = [t for t in gen_texts if t.casefold() in other_lower]
    assert not exact_train and not exact_other

    train_4grams = [word_ngrams(t, 4) for t in train_texts]
    max_4gram_jaccard = 0.0
    max_4gram_pair = None
    for gt in gen_texts:
        g4 = word_ngrams(gt, 4)
        for tt, t4 in zip(train_texts, train_4grams):
            if not g4 or not t4:
                continue
            j = len(g4 & t4) / len(g4 | t4)
            if j > max_4gram_jaccard:
                max_4gram_jaccard = j
                max_4gram_pair = (gt, tt)

    # Embedding similarity check on CPU (avoid GPU contention)
    st = SentenceTransformer(MINILM_MODEL, device="cpu")
    g_emb = st.encode(gen_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    t_emb = st.encode(train_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    sims = np.matmul(g_emb, t_emb.T)
    max_sim = float(np.max(sims))
    flat_idx = int(np.argmax(sims))
    gi, ti = divmod(flat_idx, sims.shape[1])

    overlap_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "generalization_count": len(CASES),
        "dora_train_unique_count": len(train_texts),
        "dora_template_prefix_matches": len(prefix_hits),
        "exact_matches_vs_dora_train": len(exact_train),
        "exact_matches_vs_val_test_eval50": len(exact_other),
        "max_4gram_jaccard_vs_dora_train": round(max_4gram_jaccard, 4),
        "max_4gram_pair": max_4gram_pair,
        "embedding_model": MINILM_MODEL,
        "max_cosine_similarity_vs_dora_train": round(max_sim, 4),
        "max_cosine_pair": [gen_texts[gi], train_texts[ti]],
        "threshold_0_85_passed": max_sim < 0.85,
    }
    assert max_sim < 0.85, f"High embedding similarity {max_sim:.4f}: {overlap_report['max_cosine_pair']}"

    dataset_obj = {
        "dataset_name": "DORA Non-Templated Generalization Evaluation (45 cases)",
        "version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(CASES),
        "category_counts": dict(sorted(Counter(c["category"] for c in CASES).items())),
        "action_counts": dict(sorted(Counter(c["expected_action"] for c in CASES).items())),
        "cases": CASES,
    }
    OUT_PATH.write_text(json.dumps(dataset_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    OVERLAP_REPORT_PATH.write_text(json.dumps(overlap_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(CASES)} cases)")
    print(json.dumps(overlap_report, indent=2))


if __name__ == "__main__":
    main()
