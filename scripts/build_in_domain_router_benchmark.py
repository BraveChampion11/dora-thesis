#!/usr/bin/env python3
"""Build 90-case constructed in-domain DORA routing benchmark (30 per class) in draft status.

Distinct scenarios across calendar, reminders, notes, tasks, files, and cross-domain compounds.
Includes explicit conjunction/noun-phrase traps. Never uses paraphrase-template inflation.
Splits deterministically (SEED=42) into validation (30: 10/class) and test (60: 20/class).
"""

import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.schemas.tool_schemas import TOOL_SCHEMAS

OUT_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"
SEED = 42
NOW_UTC = datetime.now(timezone.utc).isoformat()

# Format: (text, tool_name, conditional_reason, domain, is_trap, notes_or_rationale)
DIRECT_CASES = [
    # Calendar (6, incl. 2 traps)
    ("Schedule a dentist checkup on 2026-12-18 at 10:30.", "create_event", None, "calendar", False, "Single create_event with title, date, time."),
    ("List all events on my calendar for 2026-12-22.", "list_events", None, "calendar", False, "Single list_events with optional date."),
    ("Search my calendar for quarterly review.", "search_events", None, "calendar", False, "Single search_events with query."),
    ("Delete calendar entry EVT204.", "delete_event", None, "calendar", False, "Single delete_event with event_id."),
    ("Update event EVT310 location to Auditorium B.", "update_event", None, "calendar", False, "Single update_event with event_id and location."),
    ("Book a calendar event for Research and Development sync on 2026-12-19 at 14:00.", "create_event", None, "calendar", True, "Trap: 'and' inside noun phrase 'Research and Development'."),
    # Reminders (6, incl. 2 traps)
    ("Remind me to renew my passport on 2026-12-28 at 09:00.", "create_reminder", None, "reminders", False, "Single create_reminder with title, date, time."),
    ("Show all reminders scheduled for 2026-12-16.", "list_reminders", None, "reminders", False, "Single list_reminders with optional date."),
    ("Mark reminder REM208 as completed.", "complete_reminder", None, "reminders", False, "Single complete_reminder with reminder_id."),
    ("Remove reminder REM312.", "delete_reminder", None, "reminders", False, "Single delete_reminder with reminder_id."),
    ("Change reminder REM401 time to 17:30.", "update_reminder", None, "reminders", False, "Single update_reminder with reminder_id and time."),
    ("Set a reminder on 2026-12-21 at 08:30 for health and safety inspection.", "create_reminder", None, "reminders", True, "Trap: 'and' inside noun phrase 'health and safety inspection'."),
    # Notes (6, incl. 2 traps)
    ("Create a note titled Lab Protocol with content: Calibrate sensor before logging.", "create_note", None, "notes", False, "Single create_note with title and content."),
    ("Open note NOTE215.", "read_note", None, "notes", False, "Single read_note with note_id."),
    ("Update note NOTE309 title to Hardware Inventory.", "update_note", None, "notes", False, "Single update_note with note_id and title."),
    ("Delete note NOTE418.", "delete_note", None, "notes", False, "Single delete_note with note_id."),
    ("Create a note titled Arts and Crafts with content: Buy acrylic paint and brushes.", "create_note", None, "notes", True, "Trap: 'and' inside title 'Arts and Crafts' and content item list."),
    ("Search my notes for terms and conditions.", "search_notes", None, "notes", True, "Trap: 'and' inside search phrase 'terms and conditions'."),
    # Tasks (6, incl. 2 traps)
    ("Add a high-priority task titled Submit ethics clearance form.", "create_task", None, "tasks", False, "Single create_task with title and priority."),
    ("Show my medium-priority tasks.", "list_tasks", None, "tasks", False, "Single list_tasks with optional priority."),
    ("Change the due date of task TSK220 to 2026-12-29.", "update_task", None, "tasks", False, "Single update_task with task_id and due_date."),
    ("Complete task TSK305.", "complete_task", None, "tasks", False, "Single complete_task with task_id."),
    ("Delete task TSK411.", "delete_task", None, "tasks", False, "Single delete_task with task_id."),
    ("Create a task called Review supply and demand report.", "create_task", None, "tasks", True, "Trap: 'and' inside noun phrase 'supply and demand report'."),
    # Files (6, incl. 2 traps)
    ("List files inside the invoices directory.", "list_files", None, "files", False, "Single list_files with directory."),
    ("Find all csv files in datasets.", "search_files", None, "files", False, "Single search_files with query/file_type/directory."),
    ("Read the file configs/pipeline.yaml.", "read_file", None, "files", False, "Single read_file with file_path."),
    ("Move drafts/chapter2.tex to submitted/chapter2.tex.", "move_file", None, "files", False, "Single move_file with source_path and destination_path."),
    ("Rename notes/raw_log.txt to clean_log.txt.", "rename_file", None, "files", False, "Single rename_file with file_path and new_name."),
    ("Search my files for questions and answers.", "search_files", None, "files", True, "Trap: 'and' inside phrase 'questions and answers'."),
]

CONDITIONAL_CASES = [
    # missing_info (10, incl. 2 traps)
    ("Schedule a team retrospective next week.", None, "missing_info", "calendar", False, "create_event lacks explicit date and time."),
    ("Update my dentist appointment to another room.", None, "missing_info", "calendar", False, "update_event lacks event_id and target location."),
    ("Remind me to take my medication.", None, "missing_info", "reminders", False, "create_reminder lacks date and time."),
    ("Postpone reminder REM205.", None, "missing_info", "reminders", False, "update_reminder lacks new date or time."),
    ("Save a quick note about the seminar.", None, "missing_info", "notes", False, "create_note lacks explicit content."),
    ("Rename that report file.", None, "missing_info", "files", False, "rename_file lacks file_path and new_name."),
    ("Move my presentation slides into the archive folder.", None, "missing_info", "files", False, "move_file lacks exact source_path."),
    ("Cancel one of my tasks.", None, "missing_info", "tasks", False, "delete_task lacks task_id."),
    ("Schedule a research and development workshop.", None, "missing_info", "calendar", True, "Trap: 'and' in noun phrase; missing date and time."),
    ("Create a note on pros and cons.", None, "missing_info", "notes", True, "Trap: 'and' in noun phrase; missing explicit note content."),
    # ambiguous (6)
    ("Change it to tomorrow evening.", None, "ambiguous", "calendar", False, "Unclear whether event, reminder, or task."),
    ("Remove the old entry from my list.", None, "ambiguous", "tasks", False, "Unclear target item and missing ID."),
    ("Maybe clean up my reminders later.", None, "ambiguous", "reminders", False, "Tentative phrasing without concrete operation or ID."),
    ("Do something with the budget document.", None, "ambiguous", "files", False, "Unspecified file operation and missing file_path."),
    ("I might want to adjust the schedule for Friday.", None, "ambiguous", "calendar", False, "Unclear intent and missing event_id."),
    ("Sort out my notes and stuff.", None, "ambiguous", "notes", True, "Trap: vague phrase 'notes and stuff', single unclear intent."),
    # unsupported_capability (8, incl. 2 traps)
    ("Send an email to Dr. Mehreen with the draft PDF.", None, "unsupported_capability", "external", False, "No email tool registered in DORA."),
    ("Book a train ticket from Islamabad to Lahore.", None, "unsupported_capability", "external", False, "No travel booking tool registered."),
    ("Compress the logs folder into a zip archive.", None, "unsupported_capability", "external", False, "No file compression tool registered."),
    ("Play ambient focus music on my speakers.", None, "unsupported_capability", "external", False, "No media playback tool registered."),
    ("Translate the abstract from English to German.", None, "unsupported_capability", "external", False, "No translation tool registered."),
    ("Check the weather forecast for Karachi tomorrow.", None, "unsupported_capability", "external", False, "No weather lookup tool registered."),
    ("Download and install pandas into my environment.", None, "unsupported_capability", "external", True, "Trap: compound verb on single unsupported package action; or unsupported software installation."),
    ("Sign and encrypt the PDF contract.", None, "unsupported_capability", "external", True, "Trap: cryptographic signing/encryption unsupported."),
    # non_action_or_query (6, incl. 2 traps)
    ("What is the difference between LoRA and QLoRA?", None, "non_action_or_query", "general", True, "Trap: 'and' comparing two concepts in an informational query."),
    ("How does cosine similarity work in sentence embeddings?", None, "non_action_or_query", "general", False, "Informational explanation query."),
    ("Why is privacy important for on-device assistants?", None, "non_action_or_query", "general", False, "Conceptual question."),
    ("Thanks, that helps a lot!", None, "non_action_or_query", "general", False, "Conversational acknowledgment."),
    ("Compare precision and recall for imbalanced routing.", None, "non_action_or_query", "general", True, "Trap: 'and' in informational question."),
    ("Good morning, how are you doing today?", None, "non_action_or_query", "general", False, "Greeting."),
]

DECOMPOSE_CASES = [
    ("Schedule a code review on 2026-12-18 at 11:00 and add a task to prepare the diff.", None, None, "compound", False, "Action 1: create_event; Action 2: create_task."),
    ("List my calendar events for 2026-12-20 and show my high-priority tasks.", None, None, "compound", False, "Action 1: list_events; Action 2: list_tasks."),
    ("Create a note titled Sprint Summary with content: All tests green, then mark task TSK108 as completed.", None, None, "compound", False, "Action 1: create_note; Action 2: complete_task."),
    ("Search my notes for dataset splits and search files for manifest.", None, None, "compound", False, "Action 1: search_notes; Action 2: search_files."),
    ("Delete reminder REM112 and remove calendar event EVT119.", None, None, "compound", False, "Action 1: delete_reminder; Action 2: delete_event."),
    ("Read note NOTE201, also list all files in reports.", None, None, "compound", False, "Action 1: read_note; Action 2: list_files."),
    ("Rename logs/run1.txt to baseline.txt and move it to archive/baseline.txt.", None, None, "compound", False, "Action 1: rename_file; Action 2: move_file."),
    ("Create a reminder to call the clinic on 2026-12-21 at 10:00 plus create a task to collect lab results.", None, None, "compound", False, "Action 1: create_reminder; Action 2: create_task."),
    ("Update task TSK204 priority to high and update event EVT209 time to 16:00.", None, None, "compound", False, "Action 1: update_task; Action 2: update_event."),
    ("Show all my reminders and list files in documents.", None, None, "compound", False, "Action 1: list_reminders; Action 2: list_files."),
    ("Read file notes/agenda.md and create a note titled Meeting Agenda with content: Review Q4 milestones.", None, None, "compound", False, "Action 1: read_file; Action 2: create_note."),
    ("Complete reminder REM301, after that delete note NOTE302.", None, None, "compound", False, "Action 1: complete_reminder; Action 2: delete_note."),
    ("Search calendar events for thesis defense and search notes for committee feedback.", None, None, "compound", False, "Action 1: search_events; Action 2: search_notes."),
    ("Move reports/v1.pdf to archive/v1.pdf as well as update task TSK310 due date to 2026-12-24.", None, None, "compound", False, "Action 1: move_file; Action 2: update_task."),
    ("Update note NOTE405 content to Finalized draft and complete task TSK405.", None, None, "compound", False, "Action 1: update_note; Action 2: complete_task."),
    ("Create a calendar event for Flight Check-in on 2026-12-23 at 07:00 and set a reminder to pack passport on 2026-12-22 at 20:00.", None, None, "compound", False, "Action 1: create_event; Action 2: create_reminder."),
    ("Show my low-priority tasks and show my reminders for 2026-12-19.", None, None, "compound", False, "Action 1: list_tasks; Action 2: list_reminders."),
    ("Delete task TSK501, delete reminder REM501, and delete note NOTE501.", None, None, "compound", False, "Action 1: delete_task; Action 2: delete_reminder; Action 3: delete_note."),
    ("Rename data/temp.csv to eval_v2.csv, then read data/eval_v2.csv.", None, None, "compound", False, "Action 1: rename_file; Action 2: read_file."),
    ("Search files for pdf proposals and create a task titled Organize proposal PDFs.", None, None, "compound", False, "Action 1: search_files; Action 2: create_task."),
    # Compound with implicit/mixed/no-"and" markers (including missing-info or unsupported component per Policy §2)
    ("First check my calendar for 2026-12-27; next email the summary to Dr. Alam.", None, None, "compound", False, "Action 1: list_events; Action 2: email (unsupported). Remains DECOMPOSE per Policy sec 2."),
    ("Set a reminder for tomorrow at 9 AM, then send a WhatsApp message to Ali.", None, None, "compound", False, "Action 1: create_reminder (missing date/title); Action 2: WhatsApp (unsupported). Remains DECOMPOSE."),
    ("Read reports/summary.txt. Create a task to fix the formatting.", None, None, "compound", True, "Trap: two sentences without conjunction keyword."),
    ("List all my tasks; additionally show my calendar events.", None, None, "compound", False, "Action 1: list_tasks; Action 2: list_events."),
    ("Update reminder REM602 date to 2026-12-26 and book a flight to Karachi.", None, None, "compound", False, "Action 1: update_reminder; Action 2: book flight (unsupported). Remains DECOMPOSE."),
    ("Create a note titled Groceries with content: Milk and bread, then add a task to visit the store.", None, None, "compound", True, "Compound with noun-phrase 'Milk and bread' inside first action + second task action."),
    ("Find files named invoice in finance, open the latest one.", None, None, "compound", True, "Trap: comma-separated two actions without 'and'."),
    ("Clear task TSK610 as done while creating a reminder to archive logs on 2026-12-30 at 18:00.", None, None, "compound", True, "Trap: 'while' joining two distinct actions."),
    ("Check my tasks for today; also remind me to back up the drive on 2026-12-25 at 21:00.", None, None, "compound", False, "Action 1: list_tasks; Action 2: create_reminder."),
    ("Search my notes for research and development and create a task to summarize findings.", None, None, "compound", True, "Compound where Action 1 has noun-phrase 'research and development' + Action 2 create_task."),
]


def load_existing_texts() -> set[str]:
    texts: set[str] = set()
    for rel in (
        "training/datasets/dora_train.jsonl",
        "training/datasets/dora_validation.jsonl",
        "training/datasets/dora_test.jsonl",
    ):
        p = PROJECT_ROOT / rel
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    for m in rec.get("messages", []):
                        if m.get("role") == "user":
                            texts.add(m["content"].strip().casefold())
    eval50 = PROJECT_ROOT / "evaluation" / "datasets" / "base_eval_50.json"
    if eval50.exists():
        data = json.loads(eval50.read_text(encoding="utf-8"))
        for c in data.get("cases", []):
            texts.add(c["request"].strip().casefold())
    return texts


def make_records():
    assert len(DIRECT_CASES) == 30
    assert len(CONDITIONAL_CASES) == 30
    assert len(DECOMPOSE_CASES) == 30

    existing = load_existing_texts()
    seen: set[str] = set()

    grouped = {
        "DIRECT": DIRECT_CASES,
        "CONDITIONAL": CONDITIONAL_CASES,
        "DECOMPOSE": DECOMPOSE_CASES,
    }

    rng = random.Random(SEED)
    val_records = []
    test_records = []

    prefix_map = {"DIRECT": "dir", "CONDITIONAL": "con", "DECOMPOSE": "dec"}

    for label, items in grouped.items():
        # Stratify validation (10) and test (20) while keeping trap cases balanced across val/test
        traps = [item for item in items if item[4]]
        non_traps = [item for item in items if not item[4]]
        rng.shuffle(traps)
        rng.shuffle(non_traps)

        val_trap_n = max(1, round(len(traps) / 3)) if traps else 0
        val_items = traps[:val_trap_n] + non_traps[: (10 - val_trap_n)]
        test_items = traps[val_trap_n:] + non_traps[(10 - val_trap_n) :]
        rng.shuffle(val_items)
        rng.shuffle(test_items)

        assert len(val_items) == 10 and len(test_items) == 20

        for split_name, split_tag, split_list, bucket in (
            ("validation", "val", val_items, val_records),
            ("test", "test", test_items, test_records),
        ):
            for idx, (text, tool_name, reason, domain, is_trap, rationale) in enumerate(split_list, start=1):
                key = text.strip().casefold()
                if key in seen:
                    raise ValueError(f"Duplicate in-domain text: {text!r}")
                if key in existing:
                    raise ValueError(f"Overlaps existing DORA dataset: {text!r}")
                seen.add(key)

                if label == "DIRECT" and tool_name not in TOOL_SCHEMAS:
                    raise ValueError(f"Unknown tool_name {tool_name}")

                bucket.append({
                    "example_id": f"dora_rt_{split_tag}_{prefix_map[label]}_{idx:03d}",
                    "text": text,
                    "source": "constructed_in_domain",
                    "source_split": split_name,
                    "original_label": domain,
                    "dora_label": label,
                    "conditional_reason": reason,
                    "tool_name": tool_name,
                    "annotation_notes": rationale if label == "DECOMPOSE" else "",
                    "annotation_status": "annotated",
                    "annotator": "dora_eng_assistant",
                    "annotation_method": "policy_authored_in_domain_v1",
                    "prompt_version": "DORA_ANNOTATION_POLICY_v1.0",
                    "annotated_at_utc": NOW_UTC,
                    "confidence": "high",
                    "rationale": rationale,
                    "review_status": "auto_draft",
                    "is_trap": is_trap,
                })

    rng.shuffle(val_records)
    rng.shuffle(test_records)
    return val_records, test_records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    val_records, test_records = make_records()
    all_records = val_records + test_records

    write_jsonl(OUT_DIR / "in_domain_validation_v1.jsonl", val_records)
    write_jsonl(OUT_DIR / "in_domain_test_v1.jsonl", test_records)
    write_jsonl(OUT_DIR / "in_domain_all_v1.jsonl", all_records)

    print(f"In-domain validation: {len(val_records)} | {dict(Counter(r['dora_label'] for r in val_records))}")
    print(f"In-domain test:       {len(test_records)} | {dict(Counter(r['dora_label'] for r in test_records))}")
    print(f"Trap cases total:     {sum(r['is_trap'] for r in all_records)} (val={sum(r['is_trap'] for r in val_records)}, test={sum(r['is_trap'] for r in test_records)})")


if __name__ == "__main__":
    main()
