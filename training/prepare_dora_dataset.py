import json
import random
import sys
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from schemas.tool_schemas import TOOL_SCHEMAS


SEED = 42
random.seed(SEED)

OUTPUT_DIR = PROJECT_ROOT / "training" / "datasets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# The existing 50-case evaluation dataset is deliberately not loaded.


# ============================================================
# 1. SCENARIO DEFINITIONS
# Each scenario is a distinct intent with a valid tool and args.
# All arguments must be strings, matching DORA's schemas.
# ============================================================

SCENARIOS = {
    "create_event": [
        ("Schedule an AI team meeting for 2026-12-10 at 14:00.",
         {"title": "AI team meeting", "date": "2026-12-10", "time": "14:00"}),
        ("Put my thesis review on the calendar for 2026-12-12 at 10:30.",
         {"title": "Thesis review", "date": "2026-12-12", "time": "10:30"}),
        ("Create a calendar event for a project discussion on 2026-12-14 at 11:00.",
         {"title": "Project discussion", "date": "2026-12-14", "time": "11:00"}),
    ],
    "list_events": [
        ("Show all my calendar events.", {}),
        ("What events do I have on 2026-12-10?", {"date": "2026-12-10"}),
        ("List my appointments for 2026-12-12.", {"date": "2026-12-12"}),
    ],
    "update_event": [
        ("Change event EVT101 to start at 15:00.",
         {"event_id": "EVT101", "time": "15:00"}),
        ("Rename event EVT102 to Research Meeting.",
         {"event_id": "EVT102", "title": "Research Meeting"}),
        ("Change the location of EVT103 to Conference Room.",
         {"event_id": "EVT103", "location": "Conference Room"}),
    ],
    "delete_event": [
        ("Delete calendar event EVT101.", {"event_id": "EVT101"}),
        ("Remove event EVT102 from my calendar.", {"event_id": "EVT102"}),
        ("Cancel the calendar entry EVT103.", {"event_id": "EVT103"}),
    ],
    "search_events": [
        ("Find calendar events about research.", {"query": "research"}),
        ("Search my calendar for project meetings.", {"query": "project meetings"}),
        ("Look for events related to interviews on 2026-12-10.",
         {"query": "interviews", "date": "2026-12-10"}),
    ],
    "create_reminder": [
        ("Remind me to submit my assignment on 2026-12-10 at 18:00.",
         {"title": "Submit assignment", "date": "2026-12-10", "time": "18:00"}),
        ("Set a reminder to call my supervisor on 2026-12-11 at 09:00.",
         {"title": "Call supervisor", "date": "2026-12-11", "time": "09:00"}),
        ("Remind me to review the dataset on 2026-12-13 at 16:00.",
         {"title": "Review dataset", "date": "2026-12-13", "time": "16:00"}),
    ],
    "list_reminders": [
        ("Show all my reminders.", {}),
        ("List reminders for 2026-12-10.", {"date": "2026-12-10"}),
        ("What reminders do I have today?", {"date": "2026-12-04"}),
    ],
    "update_reminder": [
        ("Move reminder REM101 to 2026-12-12 at 12:00.",
         {"reminder_id": "REM101", "date": "2026-12-12", "time": "12:00"}),
        ("Rename reminder REM102 to Submit thesis draft.",
         {"reminder_id": "REM102", "title": "Submit thesis draft"}),
        ("Change the description of REM103 to Prepare final slides.",
         {"reminder_id": "REM103", "description": "Prepare final slides"}),
    ],
    "complete_reminder": [
        ("Mark reminder REM101 as completed.", {"reminder_id": "REM101"}),
        ("I have finished reminder REM102.", {"reminder_id": "REM102"}),
        ("Complete reminder REM103.", {"reminder_id": "REM103"}),
    ],
    "delete_reminder": [
        ("Delete reminder REM101.", {"reminder_id": "REM101"}),
        ("Remove reminder REM102.", {"reminder_id": "REM102"}),
        ("Cancel reminder REM103.", {"reminder_id": "REM103"}),
    ],
    "create_note": [
        ("Create a note titled Thesis Ideas with the content: Explore privacy-preserving agents.",
         {"title": "Thesis Ideas", "content": "Explore privacy-preserving agents."}),
        ("Save a note called Meeting Notes containing: Discuss project milestones.",
         {"title": "Meeting Notes", "content": "Discuss project milestones."}),
        ("Write a note named Research Tasks with this content: Review the latest papers.",
         {"title": "Research Tasks", "content": "Review the latest papers."}),
    ],
    "read_note": [
        ("Read note NOTE101.", {"note_id": "NOTE101"}),
        ("Open my note NOTE102.", {"note_id": "NOTE102"}),
        ("Show the contents of NOTE103.", {"note_id": "NOTE103"}),
    ],
    "update_note": [
        ("Update note NOTE101 with new content: Review the experiments.",
         {"note_id": "NOTE101", "content": "Review the experiments."}),
        ("Change the title of note NOTE102 to Project Planning.",
         {"note_id": "NOTE102", "title": "Project Planning"}),
        ("Update NOTE103 and set its title to Research Summary.",
         {"note_id": "NOTE103", "title": "Research Summary"}),
    ],
    "delete_note": [
        ("Delete note NOTE101.", {"note_id": "NOTE101"}),
        ("Remove note NOTE102.", {"note_id": "NOTE102"}),
        ("Erase note NOTE103.", {"note_id": "NOTE103"}),
    ],
    "search_notes": [
        ("Search my notes for thesis ideas.", {"query": "thesis ideas"}),
        ("Find notes containing experiments.", {"query": "experiments"}),
        ("Look through my notes for meeting summaries.", {"query": "meeting summaries"}),
    ],
    "create_task": [
        ("Create a high-priority task called Finish project report.",
         {"title": "Finish project report", "priority": "high"}),
        ("Add a task to review the dataset.",
         {"title": "Review dataset"}),
        ("Create a task to prepare presentation slides with a due date of 2026-12-12.",
         {"title": "Prepare presentation slides", "due_date": "2026-12-12"}),
    ],
    "list_tasks": [
        ("Show all my tasks.", {}),
        ("List my high-priority tasks.", {"priority": "high"}),
        ("Show my low-priority tasks.", {"priority": "low"}),
    ],
    "update_task": [
        ("Change task TASK101 priority to high.",
         {"task_id": "TASK101", "priority": "high"}),
        ("Rename task TASK102 to Complete experiments.",
         {"task_id": "TASK102", "title": "Complete experiments"}),
        ("Change the due date of TASK103 to 2026-12-15.",
         {"task_id": "TASK103", "due_date": "2026-12-15"}),
    ],
    "complete_task": [
        ("Mark task TASK101 as completed.", {"task_id": "TASK101"}),
        ("Complete TASK102.", {"task_id": "TASK102"}),
        ("I have finished task TASK103.", {"task_id": "TASK103"}),
    ],
    "delete_task": [
        ("Delete task TASK101.", {"task_id": "TASK101"}),
        ("Remove task TASK102.", {"task_id": "TASK102"}),
        ("Cancel task TASK103.", {"task_id": "TASK103"}),
    ],
    "list_files": [
        ("Show files in my documents directory.", {"directory": "documents"}),
        ("List all available files.", {}),
        ("Display the files in my reports folder.", {"directory": "reports"}),
    ],
    "search_files": [
        ("Find files related to my thesis.", {"query": "thesis"}),
        ("Search for PDF files in my documents directory.",
         {"query": "documents", "directory": "documents", "file_type": "pdf"}),
        ("Find spreadsheet files about project expenses.",
         {"query": "project expenses", "file_type": "xlsx"}),
    ],
    "read_file": [
        ("Read reports/final_report.pdf.", {"file_path": "reports/final_report.pdf"}),
        ("Open documents/meeting_notes.txt.", {"file_path": "documents/meeting_notes.txt"}),
        ("Show the contents of data/results.csv.", {"file_path": "data/results.csv"}),
    ],
    "move_file": [
        ("Move reports/draft.pdf to archive/draft.pdf.",
         {"source_path": "reports/draft.pdf", "destination_path": "archive/draft.pdf"}),
        ("Move notes.txt from documents to archive/notes.txt.",
         {"source_path": "documents/notes.txt", "destination_path": "archive/notes.txt"}),
        ("Transfer data/results.csv to backup/results.csv.",
         {"source_path": "data/results.csv", "destination_path": "backup/results.csv"}),
    ],
    "rename_file": [
        ("Rename reports/draft.pdf to final_report.pdf.",
         {"file_path": "reports/draft.pdf", "new_name": "final_report.pdf"}),
        ("Change the name of notes.txt to meeting_notes.txt.",
         {"file_path": "notes.txt", "new_name": "meeting_notes.txt"}),
        ("Rename data/results.csv to final_results.csv.",
         {"file_path": "data/results.csv", "new_name": "final_results.csv"}),
    ],
}


# ============================================================
# 2. CONTROLLED PARAPHRASES
# Each paraphrase remains tied to its original scenario group.
# A group is assigned wholly to train or validation.
# ============================================================

PARAPHRASES = [
    "Please {request}",
    "I want you to {request}",
    "Can you {request}",
    "Could you {request}",
    "I need you to {request}",
    "Help me to {request}",
]

def paraphrase_request(request, index):
    # Keep the original request unchanged for one variant.
    if index == 0:
        return request

    text = request[0].lower() + request[1:]
    return PARAPHRASES[index % len(PARAPHRASES)].format(request=text)


# ============================================================
# 3. SCHEMA VALIDATION
# ============================================================

def validate_arguments(tool_name, arguments):
    if tool_name not in TOOL_SCHEMAS:
        raise ValueError(f"Unknown tool: {tool_name}")

    schema = TOOL_SCHEMAS[tool_name]
    required = set(schema["required"])
    optional = set(schema["optional"])
    allowed = required | optional

    missing = required - set(arguments)
    extra = set(arguments) - allowed

    if missing:
        raise ValueError(f"{tool_name}: missing arguments {missing}")

    if extra:
        raise ValueError(f"{tool_name}: unexpected arguments {extra}")

    for key, value in arguments.items():
        if not isinstance(value, str):
            raise TypeError(f"{tool_name}.{key} must be a string")


def validate_tool_call(tool_call):
    function = tool_call["function"]
    validate_arguments(function["name"], function["arguments"])


# ============================================================
# 4. RECORD BUILDERS
# ============================================================

def make_tool_record(request, tool_name, arguments, group_id):
    record = {
        "messages": [
            {"role": "user", "content": request},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": arguments,
                        },
                    }
                ],
            },
        ],
        "category": "tool_call",
        "tool": tool_name,
        "group_id": group_id,
    }

    validate_tool_call(record["messages"][1]["tool_calls"][0])
    return record


def make_multi_tool_record(request, calls, group_id):
    for call in calls:
        validate_tool_call(call)

    return {
        "messages": [
            {"role": "user", "content": request},
            {
                "role": "assistant",
                "tool_calls": calls,
            },
        ],
        "category": "multi_tool",
        "tool": [c["function"]["name"] for c in calls],
        "group_id": group_id,
    }


def make_clarification_record(request, question, group_id):
    return {
        "messages": [
            {"role": "user", "content": request},
            {"role": "assistant", "content": question},
        ],
        "category": "clarification",
        "tool": None,
        "group_id": group_id,
    }


def make_unsupported_record(request, group_id):
    return {
        "messages": [
            {"role": "user", "content": request},
            {
                "role": "assistant",
                "content": (
                    "I cannot perform that action with the tools "
                    "currently available."
                ),
            },
        ],
        "category": "unsupported",
        "tool": None,
        "group_id": group_id,
    }


# ============================================================
# 5. SINGLE-TOOL EXAMPLES
# 3 scenarios x 6 phrasings x 25 tools = 450 records
# ============================================================

def generate_single_tool_examples():
    records = []

    for tool_name, scenarios in SCENARIOS.items():
        if tool_name not in TOOL_SCHEMAS:
            raise ValueError(f"{tool_name} is not in TOOL_SCHEMAS")

        for scenario_index, (base_request, arguments) in enumerate(scenarios):
            group_id = f"single_{tool_name}_{scenario_index}"

            for paraphrase_index in range(6):
                request = paraphrase_request(base_request, paraphrase_index)

                records.append(
                    make_tool_record(
                        request,
                        tool_name,
                        arguments.copy(),
                        group_id,
                    )
                )

    return records


# ============================================================
# 6. MULTI-TOOL EXAMPLES
# Only combinations supported by DORA are included.
# ============================================================

def call(tool_name, arguments):
    validate_arguments(tool_name, arguments)

    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "arguments": arguments,
        },
    }


MULTI_TOOL_SCENARIOS = [
    (
        "Create a task to review the thesis and then create a note titled Thesis Review with the content: Review methodology and results.",
        [
            call("create_task", {"title": "Review thesis"}),
            call("create_note", {
                "title": "Thesis Review",
                "content": "Review methodology and results.",
            }),
        ],
    ),
    (
        "Search my notes for project planning and list my tasks.",
        [
            call("search_notes", {"query": "project planning"}),
            call("list_tasks", {}),
        ],
    ),
    (
        "Find my research files and search my notes for research ideas.",
        [
            call("search_files", {"query": "research"}),
            call("search_notes", {"query": "research ideas"}),
        ],
    ),
    (
        "Show my calendar events and reminders for 2026-12-10.",
        [
            call("list_events", {"date": "2026-12-10"}),
            call("list_reminders", {"date": "2026-12-10"}),
        ],
    ),
    (
        "Create a reminder to submit the report on 2026-12-12 at 17:00 and create a task called Submit report.",
        [
            call("create_reminder", {
                "title": "Submit report",
                "date": "2026-12-12",
                "time": "17:00",
            }),
            call("create_task", {"title": "Submit report"}),
        ],
    ),
    (
        "Find files about experiments and list all my tasks.",
        [
            call("search_files", {"query": "experiments"}),
            call("list_tasks", {}),
        ],
    ),
    (
        "Read note NOTE101 and list my reminders.",
        [
            call("read_note", {"note_id": "NOTE101"}),
            call("list_reminders", {}),
        ],
    ),
    (
        "Show calendar events for 2026-12-14 and search my notes for meetings.",
        [
            call("list_events", {"date": "2026-12-14"}),
            call("search_notes", {"query": "meetings"}),
        ],
    ),
    (
        "Create a task called Prepare slides and a note titled Presentation with the content: Include project results.",
        [
            call("create_task", {"title": "Prepare slides"}),
            call("create_note", {
                "title": "Presentation",
                "content": "Include project results.",
            }),
        ],
    ),
    (
        "Search my files for reports and search my calendar for project meetings.",
        [
            call("search_files", {"query": "reports"}),
            call("search_events", {"query": "project meetings"}),
        ],
    ),
]

def generate_multi_tool_examples():
    records = []

    for index, (request, calls) in enumerate(MULTI_TOOL_SCENARIOS):
        group_id = f"multi_{index}"

        for paraphrase_index in range(10):
            paraphrased = paraphrase_request(request, paraphrase_index)

            records.append(
                make_multi_tool_record(
                    paraphrased,
                    calls,
                    group_id,
                )
            )

    return records


# ============================================================
# 7. CLARIFICATION EXAMPLES
# Each example asks for the specific missing information.
# ============================================================

CLARIFICATION_SCENARIOS = [
    ("Create a calendar event.", "What should the event be called, and what date and time should I use?"),
    ("Schedule a meeting tomorrow.", "What time should I schedule the meeting, and what should its title be?"),
    ("Remind me to submit my assignment.", "What date and time should I set the reminder for?"),
    ("Create a note.", "What title and content should I put in the note?"),
    ("Update my task.", "Which task should I update, and what changes should I make?"),
    ("Delete my calendar event.", "Which calendar event should I delete? Please provide its event ID."),
    ("Move a file to another folder.", "What is the source file path and the destination path?"),
    ("Rename the file.", "Which file should I rename, and what should its new name be?"),
    ("Complete my reminder.", "Which reminder should I mark as completed? Please provide its reminder ID."),
    ("Change my note.", "Which note should I update, and what content or title should replace the existing information?"),
    ("Create a task with a deadline.", "What should the task be called, and what due date should I use?"),
    ("Find something in my files.", "What file name, topic, or keyword should I search for?"),
    ("Update my reminder.", "Which reminder should I update, and what changes should I make?"),
    ("Delete that note.", "Which note should I delete? Please provide its note ID."),
    ("Change my event.", "Which event should I update, and what changes would you like?"),
    ("Read my file.", "Which file should I open? Please provide its file path."),
    ("Search my notes.", "What keyword or topic should I search for?"),
    ("Update a task's priority.", "Which task should I update? Please provide its task ID."),
    ("Create a reminder for my meeting.", "What date and time should I use for the reminder?"),
    ("Move my report.", "Which file should I move, and where should it go?"),
    ("Create an event for next week.", "What date, time, and title should I use for the event?"),
    ("Add a note about the meeting.", "What should the note's title and content be?"),
    ("Find my calendar entry.", "What event name or keyword should I search for?"),
    ("Change the due date.", "Which task should I update, and what is its new due date?"),
    ("Remove a task.", "Which task should I delete? Please provide its task ID."),
]

def generate_clarification_examples():
    records = []

    for index, (request, question) in enumerate(CLARIFICATION_SCENARIOS):
        group_id = f"clarification_{index}"

        for paraphrase_index in range(6):
            paraphrased = paraphrase_request(request, paraphrase_index)

            records.append(
                make_clarification_record(
                    paraphrased,
                    question,
                    group_id,
                )
            )

    return records


# ============================================================
# 8. UNSUPPORTED REQUESTS
# The model must not invent a DORA tool for unsupported actions.
# ============================================================

UNSUPPORTED_SCENARIOS = [
    "Send an email to my professor.",
    "Book a flight to London.",
    "Make an online bank transfer.",
    "Post a message on my social media account.",
    "Generate a video from my photos.",
    "Search the live internet for today's news.",
    "Make a phone call to my supervisor.",
    "Install software on my computer.",
    "Run a shell command on my machine.",
    "Create a spreadsheet with formulas.",
    "Compare the contents of two files.",
    "Translate this document into French.",
    "Send a WhatsApp message to my friend.",
    "Make a payment for my electricity bill.",
    "Download a file from a website.",
    "Create a new directory on my computer.",
    "Summarize the contents of a PDF.",
    "Edit an image in my documents folder.",
    "Check the current weather in Islamabad.",
    "Generate a PowerPoint presentation.",
]

def generate_unsupported_examples():
    records = []

    for index, request in enumerate(UNSUPPORTED_SCENARIOS):
        group_id = f"unsupported_{index}"

        for paraphrase_index in range(5):
            paraphrased = paraphrase_request(request, paraphrase_index)

            records.append(
                make_unsupported_record(
                    paraphrased,
                    group_id,
                )
            )

    return records


# ============================================================
# 9. GROUP-BASED TRAIN / VALIDATION SPLIT
# All paraphrases of a scenario stay in the same split.
# ============================================================

def split_by_group(records):
    """
    Create deterministic, category-stratified 80/10/10 splits.

    All paraphrases belonging to the same group_id remain in
    exactly one partition.
    """

    rng = random.Random(SEED)

    # Number of scenario groups assigned to each split.
    # These allocations match the current 800-example dataset.
    group_allocations = {
        "tool_call": {
            "train": 60,
            "validation": 7,
            "test": 8,
        },
        "multi_tool": {
            "train": 8,
            "validation": 1,
            "test": 1,
        },
        "clarification": {
            "train": 20,
            "validation": 3,
            "test": 2,
        },
        "unsupported": {
            "train": 16,
            "validation": 2,
            "test": 2,
        },
    }

    # Organize records by category and group.
    grouped = {}

    for record in records:
        category = record["category"]
        group_id = record["group_id"]

        grouped.setdefault(category, {})
        grouped[category].setdefault(group_id, [])
        grouped[category][group_id].append(record)

    train = []
    validation = []
    test = []

    # Split groups independently within each category.
    for category, groups in grouped.items():

        if category not in group_allocations:
            raise ValueError(
                f"Unexpected category: {category}"
            )

        group_ids = list(groups.keys())
        rng.shuffle(group_ids)

        allocation = group_allocations[category]

        expected_groups = sum(allocation.values())

        if len(group_ids) != expected_groups:
            raise ValueError(
                f"{category}: expected {expected_groups} groups, "
                f"but found {len(group_ids)}."
            )

        train_count = allocation["train"]
        val_count = allocation["validation"]
        test_count = allocation["test"]

        train_groups = group_ids[:train_count]

        validation_groups = group_ids[
            train_count:train_count + val_count
        ]

        test_groups = group_ids[
            train_count + val_count:
        ]

        for group_id in train_groups:
            train.extend(groups[group_id])

        for group_id in validation_groups:
            validation.extend(groups[group_id])

        for group_id in test_groups:
            test.extend(groups[group_id])

    # Shuffle records within each partition.
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)

    # Verify that every record is assigned exactly once.
    assert len(train) + len(validation) + len(test) == len(records)

    # Verify no group leakage.
    train_ids = {r["group_id"] for r in train}
    val_ids = {r["group_id"] for r in validation}
    test_ids = {r["group_id"] for r in test}

    assert train_ids.isdisjoint(val_ids), "Train-validation leakage!"
    assert train_ids.isdisjoint(test_ids), "Train-test leakage!"
    assert val_ids.isdisjoint(test_ids), "Validation-test leakage!"

    # Verify expected total sizes.
    assert len(train) == 640, f"Expected 640 train examples, got {len(train)}"
    assert len(validation) == 80, (
        f"Expected 80 validation examples, got {len(validation)}"
    )
    assert len(test) == 80, f"Expected 80 test examples, got {len(test)}"

    print("\nDataset split:")
    print(f"Training examples:   {len(train)}")
    print(f"Validation examples: {len(validation)}")
    print(f"Test examples:       {len(test)}")

    for name, split in [
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        distribution = {}

        for record in split:
            category = record["category"]
            distribution[category] = distribution.get(category, 0) + 1

        print(f"\n{name} category distribution:")
        print(distribution)

    print("\nGroup leakage check: PASSED")

    return train, validation, test


# ============================================================
# 10. DATASET VALIDATION
# ============================================================

def validate_dataset(records):
    for index, record in enumerate(records):
        if "messages" not in record or len(record["messages"]) < 2:
            raise ValueError(f"Invalid record at index {index}")

        assistant = record["messages"][-1]

        if record["category"] in ("tool_call", "multi_tool"):
            if not assistant.get("tool_calls"):
                raise ValueError(f"Missing tool call at index {index}")

            for tool_call in assistant["tool_calls"]:
                validate_tool_call(tool_call)

        elif record["category"] in ("clarification", "unsupported"):
            if assistant.get("tool_calls"):
                raise ValueError(
                    f"Unexpected tool call in no-call record {index}"
                )

            if not assistant.get("content"):
                raise ValueError(f"Missing assistant response at {index}")

        else:
            raise ValueError(f"Unknown category at index {index}")


# ============================================================
# 11. QWEN TOOL DEFINITIONS
# ============================================================

def build_tool_definitions():
    tools = []

    for name, schema in TOOL_SCHEMAS.items():
        properties = {}

        for arg in schema["required"]:
            properties[arg] = {
                "type": "string",
                "description": f"Value for {arg}",
            }

        for arg in schema["optional"]:
            properties[arg] = {
                "type": "string",
                "description": f"Optional value for {arg}",
            }

        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"DORA tool: {name}",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(schema["required"]),
                    "additionalProperties": False,
                },
            },
        })

    return tools


# ============================================================
# 12. SAVE JSONL
# ============================================================

def save_jsonl(records, filename):
    path = OUTPUT_DIR / filename

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(records)} records: {path}")


# ============================================================
# 13. MAIN
# ============================================================

def main():
    print("Generating DORA training data...")

    single = generate_single_tool_examples()
    multi = generate_multi_tool_examples()
    clarification = generate_clarification_examples()
    unsupported = generate_unsupported_examples()

    records = single + multi + clarification + unsupported

    validate_dataset(records)

    train, validation, test = split_by_group(records)

    validate_dataset(train)
    validate_dataset(validation)
    validate_dataset(test)

    save_jsonl(train, "dora_train.jsonl")
    save_jsonl(validation, "dora_validation.jsonl")
    save_jsonl(test, "dora_test.jsonl")
    save_jsonl(build_tool_definitions(), "dora_tools.jsonl")

    print("\n========== DATASET SUMMARY ==========")
    print("Total examples:", len(records))
    print("Training examples:", len(train))
    print("Validation examples:", len(validation))
    print("Test examples:", len(test))
    print("\nTest category distribution:")
    
    print(dict(Counter(r["category"] for r in test)))

    print("\nCategory counts:")
    print("Single-tool:", len(single))
    print("Multi-tool:", len(multi))
    print("Clarification:", len(clarification))
    print("Unsupported:", len(unsupported))

    print("\nTraining category distribution:")
    print(dict(Counter(r["category"] for r in train)))

    print("\nValidation category distribution:")
    print(dict(Counter(r["category"] for r in validation)))

    print("\nTool coverage:")
    tool_counts = Counter()

    for record in records:
        if record["category"] == "tool_call":
            tool_counts[record["tool"]] += 1
        elif record["category"] == "multi_tool":
            tool_counts.update(record["tool"])

    for tool_name in sorted(TOOL_SCHEMAS):
        print(f"{tool_name}: {tool_counts[tool_name]}")

    print("\nGroup leakage check: PASSED")
    print("Schema validation: PASSED")
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()