import json
from pathlib import Path

OUTPUT_PATH = Path("evaluation/datasets/base_eval_50.json")


def call(test_id, category, request, tool, args):
    return {
        "id": test_id,
        "category": category,
        "request": request,
        "expected_action": "tool_call",
        "expected_tool": tool,
        "expected_args": args,
        "required_fields": list(args.keys()),
        "missing_fields": [],
    }


def clarify(test_id, category, request, missing_fields):
    return {
        "id": test_id,
        "category": category,
        "request": request,
        "expected_action": "clarify",
        "expected_tool": None,
        "expected_args": None,
        "required_fields": [],
        "missing_fields": missing_fields,
    }


cases = [

    # ==================================================
    # CALENDAR: 10 CASES
    # ==================================================

    call(
        "CAL01", "calendar",
        "Schedule a meeting with Ahmed on December 10, 2026, at 3 PM.",
        "create_event",
        {
            "title": "Meeting with Ahmed",
            "date": "2026-12-10",
            "time": "15:00"
        }
    ),

    call(
        "CAL02", "calendar",
        "Add a project review meeting on December 15, 2026, at 11 AM.",
        "create_event",
        {
            "title": "Project review meeting",
            "date": "2026-12-15",
            "time": "11:00"
        }
    ),

    call(
        "CAL03", "calendar",
        "Show me all my calendar events for December 10, 2026.",
        "list_events",
        {
            "date": "2026-12-10"
        }
    ),

    call(
        "CAL04", "calendar",
        "Find my calendar events containing the word interview.",
        "search_events",
        {
            "query": "interview"
        }
    ),

    call(
        "CAL05", "calendar",
        "Update event EVT102 and change its time to 4 PM.",
        "update_event",
        {
            "event_id": "EVT102",
            "time": "16:00"
        }
    ),

    call(
        "CAL06", "calendar",
        "Delete calendar event EVT105.",
        "delete_event",
        {
            "event_id": "EVT105"
        }
    ),

    call(
        "CAL07", "calendar",
        "Schedule a thesis discussion with my supervisor on December 20, 2026, at 2 PM.",
        "create_event",
        {
            "title": "Thesis discussion with supervisor",
            "date": "2026-12-20",
            "time": "14:00"
        }
    ),

    call(
        "CAL08", "calendar",
        "Show all my calendar events.",
        "list_events",
        {}
    ),

    clarify(
        "CAL09", "calendar",
        "Schedule a meeting with Ahmed.",
        ["date", "time"]
    ),

    clarify(
        "CAL10", "calendar",
        "Move my project review meeting to another time.",
        ["event_identifier", "new_time"]
    ),

    # ==================================================
    # REMINDERS: 10 CASES
    # ==================================================

    call(
        "REM01", "reminders",
        "Remind me on December 5, 2026, at 9 AM to submit my assignment.",
        "create_reminder",
        {
            "task": "Submit my assignment",
            "date": "2026-12-05",
            "time": "09:00"
        }
    ),

    call(
        "REM02", "reminders",
        "Remind me on December 8, 2026, at 6 PM to call my parents.",
        "create_reminder",
        {
            "task": "Call my parents",
            "date": "2026-12-08",
            "time": "18:00"
        }
    ),

    call(
        "REM03", "reminders",
        "Show me all my reminders.",
        "list_reminders",
        {}
    ),

    call(
        "REM04", "reminders",
        "Show my reminders scheduled for December 5, 2026.",
        "list_reminders",
        {
            "date": "2026-12-05"
        }
    ),

    call(
        "REM05", "reminders",
        "Change reminder REM102 to December 9, 2026, at 10 AM.",
        "update_reminder",
        {
            "reminder_id": "REM102",
            "date": "2026-12-09",
            "time": "10:00"
        }
    ),

    call(
        "REM06", "reminders",
        "Mark reminder REM105 as completed.",
        "complete_reminder",
        {
            "reminder_id": "REM105"
        }
    ),

    call(
        "REM07", "reminders",
        "Delete reminder REM110.",
        "delete_reminder",
        {
            "reminder_id": "REM110"
        }
    ),

    call(
        "REM08", "reminders",
        "Remind me on December 12, 2026, at 8 AM to prepare for my presentation.",
        "create_reminder",
        {
            "task": "Prepare for my presentation",
            "date": "2026-12-12",
            "time": "08:00"
        }
    ),

    clarify(
        "REM09", "reminders",
        "Remind me to submit my assignment.",
        ["date", "time"]
    ),

    clarify(
        "REM10", "reminders",
        "Change my assignment reminder.",
        ["reminder_identifier", "new_details"]
    ),

    # ==================================================
    # NOTES: 10 CASES
    # ==================================================

    call(
        "NOT01", "notes",
        "Create a note titled Research Ideas with content about on-device AI.",
        "create_note",
        {
            "title": "Research Ideas",
            "content": "On-device AI"
        }
    ),

    call(
        "NOT02", "notes",
        "Save a note titled Meeting Notes with content: Discuss project deadlines.",
        "create_note",
        {
            "title": "Meeting Notes",
            "content": "Discuss project deadlines."
        }
    ),

    call(
        "NOT03", "notes",
        "Read note NOTE101.",
        "read_note",
        {
            "note_id": "NOTE101"
        }
    ),

    call(
        "NOT04", "notes",
        "Search my notes for the word thesis.",
        "search_notes",
        {
            "query": "thesis"
        }
    ),

    call(
        "NOT05", "notes",
        "Update note NOTE102 with the new content: Literature review completed.",
        "update_note",
        {
            "note_id": "NOTE102",
            "content": "Literature review completed."
        }
    ),

    call(
        "NOT06", "notes",
        "Delete note NOTE105.",
        "delete_note",
        {
            "note_id": "NOTE105"
        }
    ),

    call(
        "NOT07", "notes",
        "Create a note titled Project Plan with content: Complete backend, test APIs, and evaluate the model.",
        "create_note",
        {
            "title": "Project Plan",
            "content": "Complete backend, test APIs, and evaluate the model."
        }
    ),

    call(
        "NOT08", "notes",
        "Find all notes containing the word research.",
        "search_notes",
        {
            "query": "research"
        }
    ),

    clarify(
        "NOT09", "notes",
        "Create a note for me.",
        ["title", "content"]
    ),

    clarify(
        "NOT10", "notes",
        "Update my meeting notes.",
        ["note_identifier", "new_content"]
    ),

    # ==================================================
    # TASKS: 10 CASES
    # ==================================================

    call(
        "TSK01", "tasks",
        "Add a high-priority task to finish my thesis proposal.",
        "create_task",
        {
            "title": "Finish my thesis proposal",
            "priority": "high"
        }
    ),

    call(
        "TSK02", "tasks",
        "Create a low-priority task to organize my research papers.",
        "create_task",
        {
            "title": "Organize my research papers",
            "priority": "low"
        }
    ),

    call(
        "TSK03", "tasks",
        "Show me all my tasks.",
        "list_tasks",
        {}
    ),

    call(
        "TSK04", "tasks",
        "Show my high-priority tasks.",
        "list_tasks",
        {
            "priority": "high"
        }
    ),

    call(
        "TSK05", "tasks",
        "Change task TSK102 priority to medium.",
        "update_task",
        {
            "task_id": "TSK102",
            "priority": "medium"
        }
    ),

    call(
        "TSK06", "tasks",
        "Mark task TSK105 as completed.",
        "complete_task",
        {
            "task_id": "TSK105"
        }
    ),

    call(
        "TSK07", "tasks",
        "Delete task TSK110.",
        "delete_task",
        {
            "task_id": "TSK110"
        }
    ),

    call(
        "TSK08", "tasks",
        "Add a medium-priority task to prepare my computer vision presentation.",
        "create_task",
        {
            "title": "Prepare my computer vision presentation",
            "priority": "medium"
        }
    ),

    clarify(
        "TSK09", "tasks",
        "Add a task to my list.",
        ["title"]
    ),

    clarify(
        "TSK10", "tasks",
        "Update the priority of my thesis task.",
        ["task_identifier", "new_priority"]
    ),

    # ==================================================
    # FILES: 10 CASES
    # ==================================================

    call(
        "FIL01", "files",
        "Find files containing the word thesis.",
        "search_files",
        {
            "query": "thesis"
        }
    ),

    call(
        "FIL02", "files",
        "Search for files named research_proposal.pdf.",
        "search_files",
        {
            "query": "research_proposal.pdf"
        }
    ),

    call(
        "FIL03", "files",
        "Show the files in my Documents folder.",
        "list_files",
        {
            "directory": "Documents"
        }
    ),

    call(
        "FIL04", "files",
        "Read the file notes.txt.",
        "read_file",
        {
            "path": "notes.txt"
        }
    ),

    call(
        "FIL05", "files",
        "Move report.pdf from Documents to Projects.",
        "move_file",
        {
            "source_path": "Documents/report.pdf",
            "destination_directory": "Projects"
        }
    ),

    call(
        "FIL06", "files",
        "Rename notes.txt to research_notes.txt.",
        "rename_file",
        {
            "path": "notes.txt",
            "new_name": "research_notes.txt"
        }
    ),

    call(
        "FIL07", "files",
        "List the files in my Projects folder.",
        "list_files",
        {
            "directory": "Projects"
        }
    ),

    call(
        "FIL08", "files",
        "Search my files for presentation slides.",
        "search_files",
        {
            "query": "presentation slides"
        }
    ),

    clarify(
        "FIL09", "files",
        "Find that document I was working on.",
        ["search_query"]
    ),

    clarify(
        "FIL10", "files",
        "Move my report to another folder.",
        ["file_identifier", "destination_directory"]
    ),
]


# ==================================================
# VALIDATION
# ==================================================

assert len(cases) == 50, f"Expected 50 cases, found {len(cases)}"

ids = [case["id"] for case in cases]
assert len(ids) == len(set(ids)), "Duplicate test IDs detected"

categories = {
    "calendar": 10,
    "reminders": 10,
    "notes": 10,
    "tasks": 10,
    "files": 10,
}

for category, expected_count in categories.items():
    actual_count = sum(
        case["category"] == category for case in cases
    )
    assert actual_count == expected_count, (
        f"{category}: expected {expected_count}, got {actual_count}"
    )

for case in cases:
    if case["expected_action"] == "tool_call":
        assert case["expected_tool"] is not None
        assert case["expected_args"] is not None
    elif case["expected_action"] == "clarify":
        assert case["expected_tool"] is None
        assert case["missing_fields"]


# ==================================================
# SAVE DATASET
# ==================================================

dataset = {
    "dataset_name": "DORA Base Qwen Evaluation",
    "version": "1.0",
    "model": "Qwen2.5-3B-Instruct",
    "split": "held_out_test",
    "total_cases": len(cases),
    "categories": categories,
    "tool_call_cases": 40,
    "clarification_cases": 10,
    "cases": cases,
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(dataset, file, indent=4, ensure_ascii=False)

print("\nDataset created successfully.")
print(f"Location: {OUTPUT_PATH}")
print(f"Total cases: {len(cases)}")
print(f"Tool-call cases: {dataset['tool_call_cases']}")
print(f"Clarification cases: {dataset['clarification_cases']}")

for category, count in categories.items():
    print(f"{category.capitalize()}: {count}")