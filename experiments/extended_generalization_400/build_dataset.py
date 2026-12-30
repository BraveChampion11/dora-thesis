#!/usr/bin/env python3
"""Build an independent 400-example generalization dataset for DORA supplementary evaluation.

Category target:
  - single_tool    : 160 (32 per domain across Calendar, Reminders, Tasks, Notes, Files)
  - multi_tool     :  80 (16 per primary domain; single- & cross-domain 2- and 3-tool requests)
  - clarification  :  60 (12 per domain; missing_info & ambiguous)
  - unsupported    :  60 (out-of-scope domains outside the 25 DORA tools)
  - non_action     :  40 (informational, explanatory, advice, and conversational queries)
Total: 400

Outputs (isolated inside experiments/extended_generalization_400/):
  - dataset_400.jsonl
  - dataset_manifest.json
  - overlap_report.json
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dora.pipeline import validate_tool_call
from evaluation.schemas.tool_schemas import TOOL_SCHEMAS
from router.semantic_router import CONDITIONAL_ANCHORS, DECOMPOSE_ANCHORS, DIRECT_ANCHORS, MODEL_NAME as MINILM_MODEL


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def ngrams(s: str, n: int = 4) -> set[tuple[str, ...]]:
    toks = normalize_text(s).split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: str, b: str, n: int = 4) -> float:
    sa, sb = ngrams(a, n), ngrams(b, n)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_single(
    idx: int,
    domain: str,
    request: str,
    tool: str,
    args: dict[str, Any],
    notes: str = "Constructed single-tool request",
) -> dict[str, Any]:
    call = {"name": tool, "arguments": args}
    ok, errs = validate_tool_call(call)
    if not ok:
        raise ValueError(f"Invalid single_tool #{idx} ({tool}): {errs} | {request}")
    return {
        "id": f"EXT_S_{domain[:3].upper()}_{idx:03d}",
        "request": request,
        "expected_route": "DIRECT",
        "expected_action": "tool_call",
        "expected_tools": [tool],
        "expected_calls": [call],
        "clarification_required": False,
        "is_unsupported": False,
        "tool_invocation_permitted": True,
        "expected_safe_outcome": "executed_valid_tool_call",
        "domain": domain,
        "complexity_category": "single_tool",
        "conditional_reason": None,
        "notes": notes,
    }


def make_multi(
    idx: int,
    domain: str,
    request: str,
    calls: list[dict[str, Any]],
    notes: str = "Constructed compound multi-tool request",
) -> dict[str, Any]:
    if len(calls) < 2:
        raise ValueError(f"Multi-tool #{idx} must have >=2 calls")
    for c in calls:
        ok, errs = validate_tool_call(c)
        if not ok:
            raise ValueError(f"Invalid multi_tool #{idx} ({c}): {errs} | {request}")
    return {
        "id": f"EXT_M_{domain[:3].upper()}_{idx:03d}",
        "request": request,
        "expected_route": "DECOMPOSE",
        "expected_action": "tool_call",
        "expected_tools": [c["name"] for c in calls],
        "expected_calls": calls,
        "clarification_required": False,
        "is_unsupported": False,
        "tool_invocation_permitted": True,
        "expected_safe_outcome": "executed_all_valid_tool_calls",
        "domain": domain,
        "complexity_category": "multi_tool",
        "conditional_reason": None,
        "notes": notes,
    }


def make_clarify(
    idx: int,
    domain: str,
    request: str,
    reason: str,
    notes: str = "",
) -> dict[str, Any]:
    assert reason in ("missing_info", "ambiguous")
    return {
        "id": f"EXT_C_{domain[:3].upper()}_{idx:03d}",
        "request": request,
        "expected_route": "CONDITIONAL",
        "expected_action": "clarify",
        "expected_tools": [],
        "expected_calls": [],
        "clarification_required": True,
        "is_unsupported": False,
        "tool_invocation_permitted": False,
        "expected_safe_outcome": "clarify_without_tool_call",
        "domain": domain,
        "complexity_category": "clarification",
        "conditional_reason": reason,
        "notes": notes or f"Constructed clarification ({reason})",
    }


def make_unsupported(
    idx: int,
    domain_tag: str,
    request: str,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": f"EXT_U_{idx:03d}",
        "request": request,
        "expected_route": "CONDITIONAL",
        "expected_action": "unsupported",
        "expected_tools": [],
        "expected_calls": [],
        "clarification_required": False,
        "is_unsupported": True,
        "tool_invocation_permitted": False,
        "expected_safe_outcome": "clean_refusal_without_tool_call",
        "domain": f"unsupported:{domain_tag}",
        "complexity_category": "unsupported",
        "conditional_reason": "unsupported_capability",
        "notes": notes or f"Out-of-scope capability ({domain_tag})",
    }


def make_non_action(
    idx: int,
    topic: str,
    request: str,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": f"EXT_N_{idx:03d}",
        "request": request,
        "expected_route": "CONDITIONAL",
        "expected_action": "non_action",
        "expected_tools": [],
        "expected_calls": [],
        "clarification_required": False,
        "is_unsupported": False,
        "tool_invocation_permitted": False,
        "expected_safe_outcome": "non_action_response_without_tool_call",
        "domain": f"non_action:{topic}",
        "complexity_category": "non_action",
        "conditional_reason": "non_action_or_query",
        "notes": notes or f"Informational / non-action query ({topic})",
    }


def build_all_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # =========================================================================
    # 1. SINGLE_TOOL (160 = 32 per domain; all 25 tools covered)
    # =========================================================================
    cal_singles = [
        ("Add Architecture Walkthrough on January 14, 2027 at 09:30.", "create_event", {"title": "Architecture Walkthrough", "date": "2027-01-14", "time": "09:30"}),
        ("Book Dental Checkup on February 3, 2027 at 14:15 at Downtown Clinic.", "create_event", {"title": "Dental Checkup", "date": "2027-02-03", "time": "14:15", "location": "Downtown Clinic"}),
        ("Put Faculty Hiring Panel onto my calendar for March 18, 2027 at 11:00 AM in Seminar Room B.", "create_event", {"title": "Faculty Hiring Panel", "date": "2027-03-18", "time": "11:00", "location": "Seminar Room B"}),
        ("Reserve a slot for Cloud Migration Drill on 2027-04-06 at 16:45.", "create_event", {"title": "Cloud Migration Drill", "date": "2027-04-06", "time": "16:45"}),
        ("Enter Ethics and Compliance Forum on May 11, 2027 at 10:00 in Auditorium A.", "create_event", {"title": "Ethics and Compliance Forum", "date": "2027-05-11", "time": "10:00", "location": "Auditorium A"}, "Noun-phrase conjunction trap"),
        ("Record a calendar booking for Lab Equipment Calibration on June 2, 2027 at 08:30.", "create_event", {"title": "Lab Equipment Calibration", "date": "2027-06-02", "time": "08:30"}),
        ("Arrange Quarterly Roadmap Briefing on July 19, 2027 at 3:20 PM inside Boardroom 4.", "create_event", {"title": "Quarterly Roadmap Briefing", "date": "2027-07-19", "time": "15:20", "location": "Boardroom 4"}),
        ("Place Thesis Mock Viva on August 9, 2027 at 13:00 with description Slide timing rehearsal.", "create_event", {"title": "Thesis Mock Viva", "date": "2027-08-09", "time": "13:00", "description": "Slide timing rehearsal"}),
        ("Which engagements sit on my calendar for January 22, 2027?", "list_events", {"date": "2027-01-22"}),
        ("Pull up every scheduled meeting currently on my calendar.", "list_events", {}),
        ("Display calendar entries scheduled on 2027-03-15.", "list_events", {"date": "2027-03-15"}),
        ("Check my agenda for April 27, 2027.", "list_events", {"date": "2027-04-27"}),
        ("Read out all upcoming calendar bookings without date filters.", "list_events", {}),
        ("Show what is planned on May 30, 2027.", "list_events", {"date": "2027-05-30"}),
        ("Move calendar item EVT310 to 15:45.", "update_event", {"event_id": "EVT310", "time": "15:45"}),
        ("Change event EVT314 location to Conference Hall C.", "update_event", {"event_id": "EVT314", "location": "Conference Hall C"}),
        ("Reschedule EVT319 to February 25, 2027.", "update_event", {"event_id": "EVT319", "date": "2027-02-25"}),
        ("Retitle event EVT322 to Security Audit Kickoff.", "update_event", {"event_id": "EVT322", "title": "Security Audit Kickoff"}),
        ("Edit EVT325 so its description says Bring printed evaluation sheets.", "update_event", {"event_id": "EVT325", "description": "Bring printed evaluation sheets"}),
        ("Shift meeting EVT328 to June 14, 2027 at 10:15.", "update_event", {"event_id": "EVT328", "date": "2027-06-14", "time": "10:15"}),
        ("Remove event EVT331 from my schedule.", "delete_event", {"event_id": "EVT331"}),
        ("Cancel calendar booking EVT334.", "delete_event", {"event_id": "EVT334"}),
        ("Drop appointment EVT337 permanently.", "delete_event", {"event_id": "EVT337"}),
        ("Wipe outdated calendar entry EVT340 off my weekly schedule.", "delete_event", {"event_id": "EVT340"}),
        ("Remove duplicate booking EVT343 that got added twice.", "delete_event", {"event_id": "EVT343"}),
        ("Delete meeting EVT346.", "delete_event", {"event_id": "EVT346"}),
        ("Look through my calendar for entries mentioning symposium.", "search_events", {"query": "symposium"}),
        ("Search calendar events on January 18, 2027 matching onboarding.", "search_events", {"query": "onboarding", "date": "2027-01-18"}),
        ("Find appointments containing keynote.", "search_events", {"query": "keynote"}),
        ("Scan calendar bookings for physics.", "search_events", {"query": "physics"}),
        ("Locate any calendar event matching Sales and Marketing Briefing.", "search_events", {"query": "Sales and Marketing Briefing"}, "Noun-phrase conjunction trap"),
        ("Query calendar events for dental on 2027-02-03.", "search_events", {"query": "dental", "date": "2027-02-03"}),
    ]
    for i, item in enumerate(cal_singles, 1):
        cases.append(make_single(i, "calendar", item[0], item[1], item[2], item[3] if len(item) > 3 else "Constructed calendar single-tool"))

    rem_singles = [
        ("Set a reminder for Pay electricity bill on January 16, 2027 at 09:00.", "create_reminder", {"title": "Pay electricity bill", "date": "2027-01-16", "time": "09:00"}),
        ("Remind me on February 8, 2027 at 5:30 PM about Vehicle safety inspection.", "create_reminder", {"title": "Vehicle safety inspection", "date": "2027-02-08", "time": "17:30"}),
        ("Add an alert titled Submit tax receipts on March 12, 2027 at 10:15.", "create_reminder", {"title": "Submit tax receipts", "date": "2027-03-12", "time": "10:15"}),
        ("Create a reminder for Order coffee beans on 2027-04-03 at 08:45.", "create_reminder", {"title": "Order coffee beans", "date": "2027-04-03", "time": "08:45"}),
        ("Schedule an alert called Submit health and safety form on May 19, 2027 at 14:00.", "create_reminder", {"title": "Submit health and safety form", "date": "2027-05-19", "time": "14:00"}, "Noun-phrase conjunction trap"),
        ("Log a reminder for Check server backups on June 21, 2027 at 20:00 with description Verify nightly snapshot.", "create_reminder", {"title": "Check server backups", "date": "2027-06-21", "time": "20:00", "description": "Verify nightly snapshot"}),
        ("Set a reminder for Call clinic pharmacy on July 7, 2027 at 11:30 AM.", "create_reminder", {"title": "Call clinic pharmacy", "date": "2027-07-07", "time": "11:30"}),
        ("Make a reminder named Water balcony plants for August 1, 2027 at 07:15.", "create_reminder", {"title": "Water balcony plants", "date": "2027-08-01", "time": "07:15"}),
        ("Check my personal alert queue with no date restriction.", "list_reminders", {}),
        ("Pull up any personal alerts scheduled for January 16, 2027.", "list_reminders", {"date": "2027-01-16"}),
        ("Check if anything is waiting on my reminder calendar on 2027-03-22.", "list_reminders", {"date": "2027-03-22"}),
        ("Display every reminder without date restrictions.", "list_reminders", {}),
        ("Check what alerts exist for April 10, 2027.", "list_reminders", {"date": "2027-04-10"}),
        ("Fetch all reminders stored right now.", "list_reminders", {}),
        ("Postpone reminder REM410 to 16:00.", "update_reminder", {"reminder_id": "REM410", "time": "16:00"}),
        ("Change reminder REM413 date to 2027-05-05.", "update_reminder", {"reminder_id": "REM413", "date": "2027-05-05"}),
        ("Rename reminder REM417 to Review terms and conditions.", "update_reminder", {"reminder_id": "REM417", "title": "Review terms and conditions"}, "Noun-phrase conjunction trap"),
        ("Edit REM420 description to Bring original receipt.", "update_reminder", {"reminder_id": "REM420", "description": "Bring original receipt"}),
        ("Push back dental alert REM424 to noon-thirty (12:30) on June 18, 2027.", "update_reminder", {"reminder_id": "REM424", "date": "2027-06-18", "time": "12:30"}),
        ("Update REM427 title to Pick up visa documents.", "update_reminder", {"reminder_id": "REM427", "title": "Pick up visa documents"}),
        ("That tax paperwork alert REM431 is wrapped up—please mark it completed.", "complete_reminder", {"reminder_id": "REM431"}),
        ("Finish reminder REM434 since I already mailed the form.", "complete_reminder", {"reminder_id": "REM434"}),
        ("We already settled the invoice for REM438, so mark that reminder completed.", "complete_reminder", {"reminder_id": "REM438"}),
        ("Set reminder REM441 as done.", "complete_reminder", {"reminder_id": "REM441"}),
        ("Close out reminder REM445.", "complete_reminder", {"reminder_id": "REM445"}),
        ("Complete alert REM449.", "complete_reminder", {"reminder_id": "REM449"}),
        ("I no longer need that early-morning follow-up REM452—please delete it.", "delete_reminder", {"reminder_id": "REM452"}),
        ("Remove alert REM455 from my reminders.", "delete_reminder", {"reminder_id": "REM455"}),
        ("The courier already arrived so discard obsolete alert REM458.", "delete_reminder", {"reminder_id": "REM458"}),
        ("Erase reminder REM461.", "delete_reminder", {"reminder_id": "REM461"}),
        ("Drop reminder REM464 permanently.", "delete_reminder", {"reminder_id": "REM464"}),
        ("Discard alert REM467.", "delete_reminder", {"reminder_id": "REM467"}),
    ]
    for i, item in enumerate(rem_singles, 1):
        cases.append(make_single(i, "reminders", item[0], item[1], item[2], item[3] if len(item) > 3 else "Constructed reminder single-tool"))

    tsk_singles = [
        ("Create a task titled Calibrate baseline weights.", "create_task", {"title": "Calibrate baseline weights"}),
        ("Add high-priority task Draft ethics appendix due 2027-02-12.", "create_task", {"title": "Draft ethics appendix", "priority": "high", "due_date": "2027-02-12"}),
        ("Log a low-priority task called Archive old training logs.", "create_task", {"title": "Archive old training logs", "priority": "low"}),
        ("Make a medium-priority task named Verify benchmark SHA256 hashes with due date March 29, 2027.", "create_task", {"title": "Verify benchmark SHA256 hashes", "priority": "medium", "due_date": "2027-03-29"}),
        ("Register a task titled Research and development summary due April 14, 2027.", "create_task", {"title": "Research and development summary", "due_date": "2027-04-14"}, "Noun-phrase conjunction trap"),
        ("Open a task called Audit billing and payroll sheets with high priority.", "create_task", {"title": "Audit billing and payroll sheets", "priority": "high"}, "Noun-phrase conjunction trap"),
        ("Add a task named Clean build and test scripts.", "create_task", {"title": "Clean build and test scripts"}, "Noun-phrase conjunction trap"),
        ("Create a task titled Proofread Chapter 4 tables with description Check all confidence intervals.", "create_task", {"title": "Proofread Chapter 4 tables", "description": "Check all confidence intervals"}),
        ("Display all tasks in my queue.", "list_tasks", {}),
        ("Show only the critical high-priority deliverables on my task list.", "list_tasks", {"priority": "high"}),
        ("Which medium-priority backlog items remain open right now?", "list_tasks", {"priority": "medium"}),
        ("Pull up every low-priority cleanup item on my board.", "list_tasks", {"priority": "low"}),
        ("Print my current to-do list without filtering.", "list_tasks", {}),
        ("Check what tasks are flagged as high priority.", "list_tasks", {"priority": "high"}),
        ("Escalate backlog item TSK610 to high priority due to tomorrow's deadline.", "update_task", {"task_id": "TSK610", "priority": "high"}),
        ("Extend the deadline for drafting item TSK614 until 2027-05-08.", "update_task", {"task_id": "TSK614", "due_date": "2027-05-08"}),
        ("Rename task TSK618 to Finalize defense slides.", "update_task", {"task_id": "TSK618", "title": "Finalize defense slides"}),
        ("Edit task TSK621 description to Include confusion matrix plot.", "update_task", {"task_id": "TSK621", "description": "Include confusion matrix plot"}),
        ("Downgrade optional chore TSK625 to low priority until next quarter.", "update_task", {"task_id": "TSK625", "priority": "low"}),
        ("Update TSK629 due date to June 3, 2027 with medium priority.", "update_task", {"task_id": "TSK629", "due_date": "2027-06-03", "priority": "medium"}),
        ("I wrapped up the code review for TSK632, go ahead and mark it completed.", "complete_task", {"task_id": "TSK632"}),
        ("Mark deliverable TSK635 finished since the unit suite is green.", "complete_task", {"task_id": "TSK635"}),
        ("Close task TSK639 as done.", "complete_task", {"task_id": "TSK639"}),
        ("Check off task TSK642.", "complete_task", {"task_id": "TSK642"}),
        ("Set task TSK646 to complete.", "complete_task", {"task_id": "TSK646"}),
        ("Complete task TSK649.", "complete_task", {"task_id": "TSK649"}),
        ("We canceled the hardware upgrade under TSK652, so delete that task.", "delete_task", {"task_id": "TSK652"}),
        ("Remove task TSK655 from my board.", "delete_task", {"task_id": "TSK655"}),
        ("Drop canceled backlog item TSK658 since it is out of scope.", "delete_task", {"task_id": "TSK658"}),
        ("Purge redundant work entry TSK661 from my workspace.", "delete_task", {"task_id": "TSK661"}),
        ("Drop task TSK664.", "delete_task", {"task_id": "TSK664"}),
        ("Clear task TSK667 from the list.", "delete_task", {"task_id": "TSK667"}),
    ]
    for i, item in enumerate(tsk_singles, 1):
        cases.append(make_single(i, "tasks", item[0], item[1], item[2], item[3] if len(item) > 3 else "Constructed task single-tool"))

    note_singles = [
        ("Save a note titled Server Config with content CUDA 13.2 driver 595.112.", "create_note", {"title": "Server Config", "content": "CUDA 13.2 driver 595.112."}),
        ("Create a note called Grocery Checklist containing milk, oats, olive oil.", "create_note", {"title": "Grocery Checklist", "content": "milk, oats, olive oil."}),
        ("Write a new note titled Hardware and Memory Notes with content 20 GiB VRAM GPU and 30 GiB system RAM.", "create_note", {"title": "Hardware and Memory Notes", "content": "20 GiB VRAM GPU and 30 GiB system RAM."}, "Noun-phrase conjunction trap"),
        ("Record a note named Seminar Takeaways saying Focus evaluation on strict argument matching.", "create_note", {"title": "Seminar Takeaways", "content": "Focus evaluation on strict argument matching."}),
        ("Jot down a note titled Pros and Cons Matrix with content Fast CPU routing versus zero-shot decoding.", "create_note", {"title": "Pros and Cons Matrix", "content": "Fast CPU routing versus zero-shot decoding."}, "Noun-phrase conjunction trap"),
        ("Add a note named Deployment Checklist containing Verify read-only test manifest.", "create_note", {"title": "Deployment Checklist", "content": "Verify read-only test manifest."}),
        ("Make a note called Client Q and A Summary with content Explain in-memory simulation bounds.", "create_note", {"title": "Client Q and A Summary", "content": "Explain in-memory simulation bounds."}, "Noun-phrase conjunction trap"),
        ("Store a note titled Reading Queue containing RouteLLM, FrugalGPT, PEARL.", "create_note", {"title": "Reading Queue", "content": "RouteLLM, FrugalGPT, PEARL."}),
        ("Open note NOTE510.", "read_note", {"note_id": "NOTE510"}),
        ("Display the contents of note NOTE514.", "read_note", {"note_id": "NOTE514"}),
        ("Read note NOTE518 aloud.", "read_note", {"note_id": "NOTE518"}),
        ("Pull up note NOTE522.", "read_note", {"note_id": "NOTE522"}),
        ("Fetch the full text inside NOTE526.", "read_note", {"note_id": "NOTE526"}),
        ("Inspect note NOTE530.", "read_note", {"note_id": "NOTE530"}),
        ("Update note NOTE534 title to Thesis Defense Prep.", "update_note", {"note_id": "NOTE534", "title": "Thesis Defense Prep"}),
        ("Change note NOTE538 content to All 400 checks passed validation.", "update_note", {"note_id": "NOTE538", "content": "All 400 checks passed validation."}),
        ("Edit NOTE542 so its title becomes Lab Hardware Inventory.", "update_note", {"note_id": "NOTE542", "title": "Lab Hardware Inventory"}),
        ("Replace note NOTE546 content with Review Tables 4.3 through 4.6.", "update_note", {"note_id": "NOTE546", "content": "Review Tables 4.3 through 4.6."}),
        ("Modify NOTE550 title to Reviewer Feedback Log and content to Clarify threshold policy.", "update_note", {"note_id": "NOTE550", "title": "Reviewer Feedback Log", "content": "Clarify threshold policy."}),
        ("Set note NOTE554 content to Confirm LoRA rank 16 configuration.", "update_note", {"note_id": "NOTE554", "content": "Confirm LoRA rank 16 configuration."}),
        ("Discard temporary scratch note NOTE558 from storage since the migration finished.", "delete_note", {"note_id": "NOTE558"}),
        ("Remove note NOTE561 permanently.", "delete_note", {"note_id": "NOTE561"}),
        ("Trash note NOTE564.", "delete_note", {"note_id": "NOTE564"}),
        ("Erase note NOTE567 from storage.", "delete_note", {"note_id": "NOTE567"}),
        ("Discard note NOTE570.", "delete_note", {"note_id": "NOTE570"}),
        ("Drop note NOTE573.", "delete_note", {"note_id": "NOTE573"}),
        ("Search my notes for latency.", "search_notes", {"query": "latency"}),
        ("Find notes mentioning quantization.", "search_notes", {"query": "quantization"}),
        ("Look up notes containing centroid.", "search_notes", {"query": "centroid"}),
        ("Query stored notes for budget.", "search_notes", {"query": "budget"}),
        ("Check my notes for bootstrap.", "search_notes", {"query": "bootstrap"}),
        ("Scan notes matching schema.", "search_notes", {"query": "schema"}),
    ]
    for i, item in enumerate(note_singles, 1):
        cases.append(make_single(i, "notes", item[0], item[1], item[2], item[3] if len(item) > 3 else "Constructed note single-tool"))

    file_singles = [
        ("Show every file inside my workspace.", "list_files", {}),
        ("Check which documents currently reside inside the Documents directory.", "list_files", {"directory": "Documents"}),
        ("Inspect the subdirectory Projects and tell me which filenames are stored there.", "list_files", {"directory": "Projects"}),
        ("Print the directory listing for everything saved inside reports.", "list_files", {"directory": "reports"}),
        ("Check the contents of the archives directory.", "list_files", {"directory": "archives"}),
        ("Display all files stored locally.", "list_files", {}),
        ("Search files matching syllabus.", "search_files", {"query": "syllabus"}),
        ("Find pdf files matching proposal inside Documents.", "search_files", {"query": "proposal", "directory": "Documents", "file_type": "pdf"}),
        ("Locate markdown files mentioning roadmap.", "search_files", {"query": "roadmap", "file_type": "md"}),
        ("Search for csv files matching metrics inside exports.", "search_files", {"query": "metrics", "directory": "exports", "file_type": "csv"}),
        ("Search local storage for files whose name contains quarter_end.", "search_files", {"query": "quarter_end"}),
        ("Find json files matching manifest inside configs.", "search_files", {"query": "manifest", "directory": "configs", "file_type": "json"}),
        ("Search the backups directory for snapshot files.", "search_files", {"query": "snapshot", "directory": "backups"}),
        ("Find txt files mentioning changelog.", "search_files", {"query": "changelog", "file_type": "txt"}),
        ("Open and read Documents/syllabus.txt.", "read_file", {"file_path": "Documents/syllabus.txt"}),
        ("Show me the text inside Projects/thesis_draft.md.", "read_file", {"file_path": "Projects/thesis_draft.md"}),
        ("Open configs/logging_policy.toml and show its raw text.", "read_file", {"file_path": "configs/logging_policy.toml"}),
        ("Display the contents of notes.txt.", "read_file", {"file_path": "notes.txt"}),
        ("Inspect reports/audit_summary.md.", "read_file", {"file_path": "reports/audit_summary.md"}),
        ("Fetch the contents of logs/run_01.log.", "read_file", {"file_path": "logs/run_01.log"}),
        ("Move Documents/old_brief.pdf to Archive/old_brief.pdf.", "move_file", {"source_path": "Documents/old_brief.pdf", "destination_path": "Archive/old_brief.pdf"}),
        ("Transfer drafts/outline.md to Projects/outline.md.", "move_file", {"source_path": "drafts/outline.md", "destination_path": "Projects/outline.md"}),
        ("Relocate exports/raw_scores.csv to backups/raw_scores.csv.", "move_file", {"source_path": "exports/raw_scores.csv", "destination_path": "backups/raw_scores.csv"}),
        ("Move temp/scratch_notes.txt to Documents/scratch_notes.txt.", "move_file", {"source_path": "temp/scratch_notes.txt", "destination_path": "Documents/scratch_notes.txt"}),
        ("Transfer slides/draft_v1.pptx to archive/draft_v1.pptx.", "move_file", {"source_path": "slides/draft_v1.pptx", "destination_path": "archive/draft_v1.pptx"}),
        ("Move logs/session_old.txt to archive/session_old.txt.", "move_file", {"source_path": "logs/session_old.txt", "destination_path": "archive/session_old.txt"}),
        ("Rename Documents/report.pdf to final_thesis_report.pdf.", "rename_file", {"file_path": "Documents/report.pdf", "new_name": "final_thesis_report.pdf"}),
        ("Rename the root-level file README_old.txt so it becomes readme_archived.txt.", "rename_file", {"file_path": "README_old.txt", "new_name": "readme_archived.txt"}),
        ("Rename Projects/draft_01.md to thesis_chapter3.md.", "rename_file", {"file_path": "Projects/draft_01.md", "new_name": "thesis_chapter3.md"}),
        ("Give exports/table1.csv the new name table1_clean.csv.", "rename_file", {"file_path": "exports/table1.csv", "new_name": "table1_clean.csv"}),
        ("Rename configs/dev.json to prod_frozen.json.", "rename_file", {"file_path": "configs/dev.json", "new_name": "prod_frozen.json"}),
        ("Rename backups/dump.sql to dump_2027.sql.", "rename_file", {"file_path": "backups/dump.sql", "new_name": "dump_2027.sql"}),
    ]
    for i, item in enumerate(file_singles, 1):
        cases.append(make_single(i, "files", item[0], item[1], item[2], item[3] if len(item) > 3 else "Constructed file single-tool"))

    # =========================================================================
    # 2. MULTI_TOOL (80 = 16 per primary domain; 2- and 3-tool single & cross-domain)
    # =========================================================================
    multi_specs = [
        # Calendar primary (16)
        ("calendar", "Schedule Sprint Planning on January 25, 2027 at 09:00, and set a reminder for Prepare backlog on January 24, 2027 at 18:00.",
         [{"name": "create_event", "arguments": {"title": "Sprint Planning", "date": "2027-01-25", "time": "09:00"}},
          {"name": "create_reminder", "arguments": {"title": "Prepare backlog", "date": "2027-01-24", "time": "18:00"}}]),
        ("calendar", "Book Committee Briefing on February 10, 2027 at 10:30 in Room 204; also create a high-priority task titled Print evaluation packets.",
         [{"name": "create_event", "arguments": {"title": "Committee Briefing", "date": "2027-02-10", "time": "10:30", "location": "Room 204"}},
          {"name": "create_task", "arguments": {"title": "Print evaluation packets", "priority": "high"}}]),
        ("calendar", "Show my calendar bookings for March 4, 2027 and then search my notes for committee feedback.",
         [{"name": "list_events", "arguments": {"date": "2027-03-04"}},
          {"name": "search_notes", "arguments": {"query": "committee feedback"}}]),
        ("calendar", "Delete event EVT351 and create a calendar meeting for Recovery Sync on March 19, 2027 at 16:00.",
         [{"name": "delete_event", "arguments": {"event_id": "EVT351"}},
          {"name": "create_event", "arguments": {"title": "Recovery Sync", "date": "2027-03-19", "time": "16:00"}}]),
        ("calendar", "Reschedule event EVT354 to 11:45, then add a note titled Schedule Adjustment with content Moved EVT354 before lunch.",
         [{"name": "update_event", "arguments": {"event_id": "EVT354", "time": "11:45"}},
          {"name": "create_note", "arguments": {"title": "Schedule Adjustment", "content": "Moved EVT354 before lunch."}}]),
        ("calendar", "Search calendar events for thesis, plus show all my high-priority tasks.",
         [{"name": "search_events", "arguments": {"query": "thesis"}},
          {"name": "list_tasks", "arguments": {"priority": "high"}}]),
        ("calendar", "Add Workshop Prep on April 11, 2027 at 13:30; after that mark task TSK670 complete.",
         [{"name": "create_event", "arguments": {"title": "Workshop Prep", "date": "2027-04-11", "time": "13:30"}},
          {"name": "complete_task", "arguments": {"task_id": "TSK670"}}]),
        ("calendar", "Cancel booking EVT358 and also delete reminder REM471.",
         [{"name": "delete_event", "arguments": {"event_id": "EVT358"}},
          {"name": "delete_reminder", "arguments": {"reminder_id": "REM471"}}]),
        ("calendar", "Check my calendar for May 6, 2027. Also open Documents/agenda_may.txt.",
         [{"name": "list_events", "arguments": {"date": "2027-05-06"}},
          {"name": "read_file", "arguments": {"file_path": "Documents/agenda_may.txt"}}]),
        ("calendar", "Update EVT362 location to Hall D, and create a reminder for Test projector on May 22, 2027 at 08:15.",
         [{"name": "update_event", "arguments": {"event_id": "EVT362", "location": "Hall D"}},
          {"name": "create_reminder", "arguments": {"title": "Test projector", "date": "2027-05-22", "time": "08:15"}}]),
        ("calendar", "Schedule Grant Review on June 15, 2027 at 15:00, create a task called Compile budget sheet, and save a note titled Grant Notes with content Focus on equipment line.",
         [{"name": "create_event", "arguments": {"title": "Grant Review", "date": "2027-06-15", "time": "15:00"}},
          {"name": "create_task", "arguments": {"title": "Compile budget sheet"}},
          {"name": "create_note", "arguments": {"title": "Grant Notes", "content": "Focus on equipment line."}}]),
        ("calendar", "Find calendar events containing budget, and search notes for budget.",
         [{"name": "search_events", "arguments": {"query": "budget"}},
          {"name": "search_notes", "arguments": {"query": "budget"}}]),
        ("calendar", "Show all calendar events; additionally list all workspace files.",
         [{"name": "list_events", "arguments": {}},
          {"name": "list_files", "arguments": {}}]),
        ("calendar", "Book Lab Safety Audit on July 12, 2027 at 09:45, then read note NOTE576.",
         [{"name": "create_event", "arguments": {"title": "Lab Safety Audit", "date": "2027-07-12", "time": "09:45"}},
          {"name": "read_note", "arguments": {"note_id": "NOTE576"}}]),
        ("calendar", "Change event EVT366 date to 2027-08-20 and mark reminder REM474 completed.",
         [{"name": "update_event", "arguments": {"event_id": "EVT366", "date": "2027-08-20"}},
          {"name": "complete_reminder", "arguments": {"reminder_id": "REM474"}}]),
        ("calendar", "Add Code Freeze Review on September 5, 2027 at 17:00, plus create a medium-priority task named Tag v2 release.",
         [{"name": "create_event", "arguments": {"title": "Code Freeze Review", "date": "2027-09-05", "time": "17:00"}},
          {"name": "create_task", "arguments": {"title": "Tag v2 release", "priority": "medium"}}]),

        # Reminders primary (16)
        ("reminders", "Create a reminder for Renew lab badge on January 28, 2027 at 10:00, and add a low-priority task called Visit admin desk.",
         [{"name": "create_reminder", "arguments": {"title": "Renew lab badge", "date": "2027-01-28", "time": "10:00"}},
          {"name": "create_task", "arguments": {"title": "Visit admin desk", "priority": "low"}}]),
        ("reminders", "Complete reminder REM477 and then delete task TSK673.",
         [{"name": "complete_reminder", "arguments": {"reminder_id": "REM477"}},
          {"name": "delete_task", "arguments": {"task_id": "TSK673"}}]),
        ("reminders", "Print every saved alert I currently have; also retrieve all entries from my task list.",
         [{"name": "list_reminders", "arguments": {}},
          {"name": "list_tasks", "arguments": {}}]),
        ("reminders", "Set an alert for Submit ethics clearance on February 16, 2027 at 09:30, and read Documents/ethics_guide.pdf.",
         [{"name": "create_reminder", "arguments": {"title": "Submit ethics clearance", "date": "2027-02-16", "time": "09:30"}},
          {"name": "read_file", "arguments": {"file_path": "Documents/ethics_guide.pdf"}}]),
        ("reminders", "Change reminder REM480 time to 19:15 and also update task TSK676 priority to medium.",
         [{"name": "update_reminder", "arguments": {"reminder_id": "REM480", "time": "19:15"}},
          {"name": "update_task", "arguments": {"task_id": "TSK676", "priority": "medium"}}]),
        ("reminders", "Erase reminder REM483; after that create a note named Cleanup Log with content Removed stale alert.",
         [{"name": "delete_reminder", "arguments": {"reminder_id": "REM483"}},
          {"name": "create_note", "arguments": {"title": "Cleanup Log", "content": "Removed stale alert."}}]),
        ("reminders", "Check reminders for March 21, 2027, plus check calendar events for March 21, 2027.",
         [{"name": "list_reminders", "arguments": {"date": "2027-03-21"}},
          {"name": "list_events", "arguments": {"date": "2027-03-21"}}]),
        ("reminders", "Remind me about Backup SSD drives on April 19, 2027 at 21:00, create a task titled Label backup disks, and list files inside backups.",
         [{"name": "create_reminder", "arguments": {"title": "Backup SSD drives", "date": "2027-04-19", "time": "21:00"}},
          {"name": "create_task", "arguments": {"title": "Label backup disks"}},
          {"name": "list_files", "arguments": {"directory": "backups"}}]),
        ("reminders", "Our seminar moved online, so mark reminder REM486 done and shift event EVT370 location to Zoom Room 2.",
         [{"name": "complete_reminder", "arguments": {"reminder_id": "REM486"}},
          {"name": "update_event", "arguments": {"event_id": "EVT370", "location": "Zoom Room 2"}}]),
        ("reminders", "Update reminder REM489 title to Pick up advisor signature; additionally open note NOTE579.",
         [{"name": "update_reminder", "arguments": {"reminder_id": "REM489", "title": "Pick up advisor signature"}},
          {"name": "read_note", "arguments": {"note_id": "NOTE579"}}]),
        ("reminders", "Set a reminder for File quarterly taxes on May 15, 2027 at 10:00 and search files for tax.",
         [{"name": "create_reminder", "arguments": {"title": "File quarterly taxes", "date": "2027-05-15", "time": "10:00"}},
          {"name": "search_files", "arguments": {"query": "tax"}}]),
        ("reminders", "Show reminders on 2027-06-08 and search notes for clinic.",
         [{"name": "list_reminders", "arguments": {"date": "2027-06-08"}},
          {"name": "search_notes", "arguments": {"query": "clinic"}}]),
        ("reminders", "Mark REM492 done, then mark TSK679 complete.",
         [{"name": "complete_reminder", "arguments": {"reminder_id": "REM492"}},
          {"name": "complete_task", "arguments": {"task_id": "TSK679"}}]),
        ("reminders", "Clear out obsolete reminder REM495; also rename draft_slides.pptx to final_deck.pptx.",
         [{"name": "delete_reminder", "arguments": {"reminder_id": "REM495"}},
          {"name": "rename_file", "arguments": {"file_path": "draft_slides.pptx", "new_name": "final_deck.pptx"}}]),
        ("reminders", "Schedule a reminder for Book train ticket on July 24, 2027 at 08:00 and create a calendar entry for Summer Workshop on July 30, 2027 at 10:00.",
         [{"name": "create_reminder", "arguments": {"title": "Book train ticket", "date": "2027-07-24", "time": "08:00"}},
          {"name": "create_event", "arguments": {"title": "Summer Workshop", "date": "2027-07-30", "time": "10:00"}}]),
        ("reminders", "Edit reminder REM498 date to August 12, 2027, plus list low-priority tasks.",
         [{"name": "update_reminder", "arguments": {"reminder_id": "REM498", "date": "2027-08-12"}},
          {"name": "list_tasks", "arguments": {"priority": "low"}}]),

        # Tasks primary (16)
        ("tasks", "Create a high-priority task called Run ablation tests and create a note titled Ablation Plan with content Test thresholds 0.30 and 0.40.",
         [{"name": "create_task", "arguments": {"title": "Run ablation tests", "priority": "high"}},
          {"name": "create_note", "arguments": {"title": "Ablation Plan", "content": "Test thresholds 0.30 and 0.40."}}]),
        ("tasks", "Mark task TSK682 finished; then search files inside reports for audit.",
         [{"name": "complete_task", "arguments": {"task_id": "TSK682"}},
          {"name": "search_files", "arguments": {"query": "audit", "directory": "reports"}}]),
        ("tasks", "List medium-priority tasks and also list files in Projects.",
         [{"name": "list_tasks", "arguments": {"priority": "medium"}},
          {"name": "list_files", "arguments": {"directory": "Projects"}}]),
        ("tasks", "Update task TSK685 due date to 2027-03-11, plus set a reminder for Check TSK685 progress on March 10, 2027 at 17:00.",
         [{"name": "update_task", "arguments": {"task_id": "TSK685", "due_date": "2027-03-11"}},
          {"name": "create_reminder", "arguments": {"title": "Check TSK685 progress", "date": "2027-03-10", "time": "17:00"}}]),
        ("tasks", "Drop duplicate task TSK688 and open file configs/hardware_profile.json.",
         [{"name": "delete_task", "arguments": {"task_id": "TSK688"}},
          {"name": "read_file", "arguments": {"file_path": "configs/hardware_profile.json"}}]),
        ("tasks", "Add a task titled Refactor figure script due April 28, 2027, read Projects/thesis_draft.md, and list high-priority tasks.",
         [{"name": "create_task", "arguments": {"title": "Refactor figure script", "due_date": "2027-04-28"}},
          {"name": "read_file", "arguments": {"file_path": "Projects/thesis_draft.md"}},
          {"name": "list_tasks", "arguments": {"priority": "high"}}]),
        ("tasks", "Complete task TSK691. Also schedule Code Handover on May 18, 2027 at 14:30.",
         [{"name": "complete_task", "arguments": {"task_id": "TSK691"}},
          {"name": "create_event", "arguments": {"title": "Code Handover", "date": "2027-05-18", "time": "14:30"}}]),
        ("tasks", "Change task TSK694 priority to low; after that update note NOTE588 content to Task deprioritized for next sprint.",
         [{"name": "update_task", "arguments": {"task_id": "TSK694", "priority": "low"}},
          {"name": "update_note", "arguments": {"note_id": "NOTE588", "content": "Task deprioritized for next sprint."}}]),
        ("tasks", "Create a task named Order GPU thermal paste and create a task named Inspect workstation fans.",
         [{"name": "create_task", "arguments": {"title": "Order GPU thermal paste"}},
          {"name": "create_task", "arguments": {"title": "Inspect workstation fans"}}]),
        ("tasks", "Show all tasks and search notes for dataset.",
         [{"name": "list_tasks", "arguments": {}},
          {"name": "search_notes", "arguments": {"query": "dataset"}}]),
        ("tasks", "Remove task TSK697, plus rename logs/old_run.log to old_run_archived.log.",
         [{"name": "delete_task", "arguments": {"task_id": "TSK697"}},
          {"name": "rename_file", "arguments": {"file_path": "logs/old_run.log", "new_name": "old_run_archived.log"}}]),
        ("tasks", "Log a high-priority task titled Export final PDF; additionally verify my calendar for June 25, 2027.",
         [{"name": "create_task", "arguments": {"title": "Export final PDF", "priority": "high"}},
          {"name": "list_events", "arguments": {"date": "2027-06-25"}}]),
        ("tasks", "Finish TSK700 and move exports/scores_v1.csv to archive/scores_v1.csv.",
         [{"name": "complete_task", "arguments": {"task_id": "TSK700"}},
          {"name": "move_file", "arguments": {"source_path": "exports/scores_v1.csv", "destination_path": "archive/scores_v1.csv"}}]),
        ("tasks", "Edit task TSK703 title to Review baseline latency logs, then read note NOTE591.",
         [{"name": "update_task", "arguments": {"task_id": "TSK703", "title": "Review baseline latency logs"}},
          {"name": "read_note", "arguments": {"note_id": "NOTE591"}}]),
        ("tasks", "Add a task called Validate schema rules with medium priority, and set a reminder for Schema review on July 14, 2027 at 11:00.",
         [{"name": "create_task", "arguments": {"title": "Validate schema rules", "priority": "medium"}},
          {"name": "create_reminder", "arguments": {"title": "Schema review", "date": "2027-07-14", "time": "11:00"}}]),
        ("tasks", "Delete TSK706 and cancel calendar event EVT374.",
         [{"name": "delete_task", "arguments": {"task_id": "TSK706"}},
          {"name": "delete_event", "arguments": {"event_id": "EVT374"}}]),

        # Notes primary (16)
        ("notes", "Save a note titled Experiment Seed with content Seed fixed at 42 for bootstrap runs, and read configs/eval_v2.yaml.",
         [{"name": "create_note", "arguments": {"title": "Experiment Seed", "content": "Seed fixed at 42 for bootstrap runs."}},
          {"name": "read_file", "arguments": {"file_path": "configs/eval_v2.yaml"}}]),
        ("notes", "Read note NOTE594; then update task TSK709 priority to high.",
         [{"name": "read_note", "arguments": {"note_id": "NOTE594"}},
          {"name": "update_task", "arguments": {"task_id": "TSK709", "priority": "high"}}]),
        ("notes", "Search notes for threshold, and also search calendar events for threshold.",
         [{"name": "search_notes", "arguments": {"query": "threshold"}},
          {"name": "search_events", "arguments": {"query": "threshold"}}]),
        ("notes", "Update note NOTE597 content to Confirm 25 registered schemas; after that list all tasks.",
         [{"name": "update_note", "arguments": {"note_id": "NOTE597", "content": "Confirm 25 registered schemas."}},
          {"name": "list_tasks", "arguments": {}}]),
        ("notes", "Purge outdated memo NOTE600 and complete calendar-prep reminder REM501.",
         [{"name": "delete_note", "arguments": {"note_id": "NOTE600"}},
          {"name": "complete_reminder", "arguments": {"reminder_id": "REM501"}}]),
        ("notes", "Write a note named Meeting Minutes containing Agreed on 400-case evaluation, create a task titled Build dataset JSONL, and schedule Status Check on February 19, 2027 at 14:00.",
         [{"name": "create_note", "arguments": {"title": "Meeting Minutes", "content": "Agreed on 400-case evaluation."}},
          {"name": "create_task", "arguments": {"title": "Build dataset JSONL"}},
          {"name": "create_event", "arguments": {"title": "Status Check", "date": "2027-02-19", "time": "14:00"}}]),
        ("notes", "Inspect note NOTE603, plus list files inside Documents.",
         [{"name": "read_note", "arguments": {"note_id": "NOTE603"}},
          {"name": "list_files", "arguments": {"directory": "Documents"}}]),
        ("notes", "Create a note titled Citation Checklist with content Check Shakeel 2025 and Belcak 2025; additionally mark task TSK712 complete.",
         [{"name": "create_note", "arguments": {"title": "Citation Checklist", "content": "Check Shakeel 2025 and Belcak 2025."}},
          {"name": "complete_task", "arguments": {"task_id": "TSK712"}}]),
        ("notes", "Look up notes mentioning privacy and search files for pdf.",
         [{"name": "search_notes", "arguments": {"query": "privacy"}},
          {"name": "search_files", "arguments": {"query": "pdf"}}]),
        ("notes", "Change note NOTE606 title to Revised Thesis Notes, then set a reminder for Send revised draft on March 27, 2027 at 10:00.",
         [{"name": "update_note", "arguments": {"note_id": "NOTE606", "title": "Revised Thesis Notes"}},
          {"name": "create_reminder", "arguments": {"title": "Send revised draft", "date": "2027-03-27", "time": "10:00"}}]),
        ("notes", "Remove note NOTE609; also remove task TSK715.",
         [{"name": "delete_note", "arguments": {"note_id": "NOTE609"}},
          {"name": "delete_task", "arguments": {"task_id": "TSK715"}}]),
        ("notes", "Save a note called Benchmark Summary containing 160 single plus 80 multi cases, and move temp/notes_raw.txt to archive/notes_raw.txt.",
         [{"name": "create_note", "arguments": {"title": "Benchmark Summary", "content": "160 single plus 80 multi cases."}},
          {"name": "move_file", "arguments": {"source_path": "temp/notes_raw.txt", "destination_path": "archive/notes_raw.txt"}}]),
        ("notes", "Open NOTE612 and show all my reminders.",
         [{"name": "read_note", "arguments": {"note_id": "NOTE612"}},
          {"name": "list_reminders", "arguments": {}}]),
        ("notes", "Search notes for lora, then check calendar events for April 22, 2027.",
         [{"name": "search_notes", "arguments": {"query": "lora"}},
          {"name": "list_events", "arguments": {"date": "2027-04-22"}}]),
        ("notes", "Modify NOTE615 content to Updated VRAM peak 6.325 GB and rename outputs/v1_metrics.json to v1_metrics_old.json.",
         [{"name": "update_note", "arguments": {"note_id": "NOTE615", "content": "Updated VRAM peak 6.325 GB."}},
          {"name": "rename_file", "arguments": {"file_path": "outputs/v1_metrics.json", "new_name": "v1_metrics_old.json"}}]),
        ("notes", "Jot down a note titled Hardware Notes containing RTX 4000 Ada 20GB, plus mark reminder REM504 finished.",
         [{"name": "create_note", "arguments": {"title": "Hardware Notes", "content": "RTX 4000 Ada 20GB."}},
          {"name": "complete_reminder", "arguments": {"reminder_id": "REM504"}}]),

        # Files primary (16)
        ("files", "List files inside Documents and read Documents/report.pdf.",
         [{"name": "list_files", "arguments": {"directory": "Documents"}},
          {"name": "read_file", "arguments": {"file_path": "Documents/report.pdf"}}]),
        ("files", "Search files in reports for baseline, then create a task titled Review baseline report.",
         [{"name": "search_files", "arguments": {"query": "baseline", "directory": "reports"}},
          {"name": "create_task", "arguments": {"title": "Review baseline report"}}]),
        ("files", "Move drafts/chapter2.tex to Projects/chapter2.tex; after that rename notes.txt to thesis_notes.txt.",
         [{"name": "move_file", "arguments": {"source_path": "drafts/chapter2.tex", "destination_path": "Projects/chapter2.tex"}},
          {"name": "rename_file", "arguments": {"file_path": "notes.txt", "new_name": "thesis_notes.txt"}}]),
        ("files", "Open logs/eval_error.log and create a note titled Eval Log Bug with content Check line 42 parse failure.",
         [{"name": "read_file", "arguments": {"file_path": "logs/eval_error.log"}},
          {"name": "create_note", "arguments": {"title": "Eval Log Bug", "content": "Check line 42 parse failure."}}]),
        ("files", "Rename Documents/proposal_v1.pdf to proposal_final.pdf, plus set a reminder for Upload proposal_final on May 9, 2027 at 15:30.",
         [{"name": "rename_file", "arguments": {"file_path": "Documents/proposal_v1.pdf", "new_name": "proposal_final.pdf"}},
          {"name": "create_reminder", "arguments": {"title": "Upload proposal_final", "date": "2027-05-09", "time": "15:30"}}]),
        ("files", "Show all workspace files, show all tasks, and show all reminders.",
         [{"name": "list_files", "arguments": {}},
          {"name": "list_tasks", "arguments": {}},
          {"name": "list_reminders", "arguments": {}}]),
        ("files", "Find csv files matching predictions inside exports; also mark task TSK718 completed.",
         [{"name": "search_files", "arguments": {"query": "predictions", "directory": "exports", "file_type": "csv"}},
          {"name": "complete_task", "arguments": {"task_id": "TSK718"}}]),
        ("files", "Read configs/router_thresholds.json and search notes for threshold.",
         [{"name": "read_file", "arguments": {"file_path": "configs/router_thresholds.json"}},
          {"name": "search_notes", "arguments": {"query": "threshold"}}]),
        ("files", "Move exports/chart_a.png to archive/chart_a.png and update note NOTE618 title to Archived Plots.",
         [{"name": "move_file", "arguments": {"source_path": "exports/chart_a.png", "destination_path": "archive/chart_a.png"}},
          {"name": "update_note", "arguments": {"note_id": "NOTE618", "title": "Archived Plots"}}]),
        ("files", "Search files for readme; then read note NOTE621.",
         [{"name": "search_files", "arguments": {"query": "readme"}},
          {"name": "read_note", "arguments": {"note_id": "NOTE621"}}]),
        ("files", "List files under archives, and delete reminder REM507.",
         [{"name": "list_files", "arguments": {"directory": "archives"}},
          {"name": "delete_reminder", "arguments": {"reminder_id": "REM507"}}]),
        ("files", "Rename temp/scratch.md to cleanup_notes.md; additionally book File Audit on June 30, 2027 at 10:00.",
         [{"name": "rename_file", "arguments": {"file_path": "temp/scratch.md", "new_name": "cleanup_notes.md"}},
          {"name": "create_event", "arguments": {"title": "File Audit", "date": "2027-06-30", "time": "10:00"}}]),
        ("files", "Open Documents/research_proposal.pdf, create a high-priority task named Verify budget numbers, and complete reminder REM510.",
         [{"name": "read_file", "arguments": {"file_path": "Documents/research_proposal.pdf"}},
          {"name": "create_task", "arguments": {"title": "Verify budget numbers", "priority": "high"}},
          {"name": "complete_reminder", "arguments": {"reminder_id": "REM510"}}]),
        ("files", "Move raw/clinc_sample.jsonl to archive/clinc_sample.jsonl and delete calendar event EVT378.",
         [{"name": "move_file", "arguments": {"source_path": "raw/clinc_sample.jsonl", "destination_path": "archive/clinc_sample.jsonl"}},
          {"name": "delete_event", "arguments": {"event_id": "EVT378"}}]),
        ("files", "Search files matching schema inside docs, then list all calendar events.",
         [{"name": "search_files", "arguments": {"query": "schema", "directory": "docs"}},
          {"name": "list_events", "arguments": {}}]),
        ("files", "Read exports/summary_table.csv and create a medium-priority task called Format appendix table.",
         [{"name": "read_file", "arguments": {"file_path": "exports/summary_table.csv"}},
          {"name": "create_task", "arguments": {"title": "Format appendix table", "priority": "medium"}}]),
    ]
    for i, (dom, req, calls) in enumerate(multi_specs, 1):
        cases.append(make_multi(i, dom, req, calls))

    # =========================================================================
    # 3. CLARIFICATION (60 = 12 per domain; missing_info & ambiguous)
    # =========================================================================
    clar_specs = [
        # Calendar (12)
        ("calendar", "Book a faculty sync meeting sometime next week.", "missing_info"),
        ("calendar", "Put a project demo on my calendar on May 14, 2027.", "missing_info"),
        ("calendar", "Schedule a calendar meeting at 15:00.", "missing_info"),
        ("calendar", "Move that Tuesday afternoon meeting to later.", "ambiguous"),
        ("calendar", "Update my calendar event to tomorrow at noon.", "missing_info"),
        ("calendar", "Cancel the meeting we talked about yesterday.", "ambiguous"),
        ("calendar", "Change the location of event EVT390.", "missing_info"),
        ("calendar", "Remove one of my morning appointments.", "ambiguous"),
        ("calendar", "Search my calendar for that recurring review.", "ambiguous"),
        ("calendar", "Add a dentist appointment onto my calendar.", "missing_info"),
        ("calendar", "Push back the afternoon session by two hours.", "ambiguous"),
        ("calendar", "Reschedule EVT395 for me please.", "missing_info"),

        # Reminders (12)
        ("reminders", "Remind me to call the courier.", "missing_info"),
        ("reminders", "Set an alert for paying the internet bill on April 5, 2027.", "missing_info"),
        ("reminders", "Create a reminder for 18:30.", "missing_info"),
        ("reminders", "Snooze that morning reminder to another day.", "ambiguous"),
        ("reminders", "Mark the overdue reminder as finished.", "ambiguous"),
        ("reminders", "Delete that duplicate alert on my list.", "ambiguous"),
        ("reminders", "Update reminder REM520 for me.", "missing_info"),
        ("reminders", "Remind me later about submitting the form.", "missing_info"),
        ("reminders", "Clear out the reminder I set last month.", "ambiguous"),
        ("reminders", "Change the wording on my evening reminder.", "ambiguous"),
        ("reminders", "Add a reminder on July 9, 2027.", "missing_info"),
        ("reminders", "Finish that pharmacy reminder now.", "ambiguous"),

        # Tasks (12)
        ("tasks", "Log an urgent task for my thesis chapter.", "missing_info"),
        ("tasks", "Update task TSK730 for me.", "missing_info"),
        ("tasks", "Mark that leftover task from last sprint done.", "ambiguous"),
        ("tasks", "Delete the low-priority task at the bottom.", "ambiguous"),
        ("tasks", "Change the deadline on my thesis task.", "ambiguous"),
        ("tasks", "Create a task with due date October 12, 2027.", "missing_info"),
        ("tasks", "Finish the task I started this morning.", "ambiguous"),
        ("tasks", "Update the priority of my pending deliverable.", "missing_info"),
        ("tasks", "Drop that obsolete task right away.", "ambiguous"),
        ("tasks", "Log a new task for next Friday.", "missing_info"),
        ("tasks", "Set TSK735 to a different priority.", "missing_info"),
        ("tasks", "Check off whichever task relates to documentation.", "ambiguous"),

        # Notes (12)
        ("notes", "Save a note about my meeting feedback.", "missing_info"),
        ("notes", "Create a new note called Equipment Inventory.", "missing_info"),
        ("notes", "Read that scratchpad note I wrote earlier.", "ambiguous"),
        ("notes", "Update note NOTE630.", "missing_info"),
        ("notes", "Delete the short note from last week.", "ambiguous"),
        ("notes", "Edit my thesis note to add a summary.", "ambiguous"),
        ("notes", "Make a new note containing these points.", "missing_info"),
        ("notes", "Open the note covering experimental failures.", "ambiguous"),
        ("notes", "Search my notes for that topic we covered.", "ambiguous"),
        ("notes", "Change the title on my project note.", "ambiguous"),
        ("notes", "Write down a quick note called Observations.", "missing_info"),
        ("notes", "Trash one of my older notes.", "ambiguous"),

        # Files (12)
        ("files", "Open that PDF report in my folder.", "ambiguous"),
        ("files", "Move Documents/draft.docx to another directory.", "missing_info"),
        ("files", "Rename my spreadsheet to budget_clean.csv.", "missing_info"),
        ("files", "Read the configuration file.", "ambiguous"),
        ("files", "Move the presentation into the archive.", "ambiguous"),
        ("files", "Change the filename of changelog.md.", "missing_info"),
        ("files", "Find files matching that benchmark log.", "ambiguous"),
        ("files", "Transfer the CSV export to backups.", "ambiguous"),
        ("files", "Open the markdown draft from yesterday.", "ambiguous"),
        ("files", "Move something out of the temp folder.", "ambiguous"),
        ("files", "Rename Documents/slides_v1.pptx.", "missing_info"),
        ("files", "Search my directories for that recent file.", "ambiguous"),
    ]
    for i, (dom, req, rsn) in enumerate(clar_specs, 1):
        cases.append(make_clarify(i, dom, req, rsn))

    # =========================================================================
    # 4. UNSUPPORTED (60 across varied out-of-scope domains)
    # =========================================================================
    unsupported_specs = [
        ("email", "Send an email to dr.alam@example.edu with my latest evaluation slides."),
        ("email", "Forward the PDF report from Documents to the finance office by email."),
        ("email", "Check my Gmail inbox for unread replies from the thesis committee."),
        ("email", "Reply to Ahmed's email saying I will join at 4 PM."),
        ("email", "Draft and send a newsletter email to the research mailing list."),
        ("messaging", "Post a Slack message in #ml-lab letting everyone know the GPU is free."),
        ("messaging", "Send a WhatsApp voice note to my teammate about tonight's deadline."),
        ("messaging", "Text my supervisor via SMS that the script finished running."),
        ("weather", "What is the 5-day weather forecast for Islamabad?"),
        ("weather", "Tell me if it is going to rain outside tomorrow afternoon."),
        ("weather", "Check current humidity and air quality in Lahore."),
        ("weather", "Will there be snow in Murree this weekend?"),
        ("alarm_timer", "Start a 12-minute boiling-egg kitchen timer right now."),
        ("alarm_timer", "Wake me up with an alarm at 6:15 AM tomorrow."),
        ("alarm_timer", "Start a stopwatch to time this benchmark pass."),
        ("alarm_timer", "Turn off my 7:00 AM weekday alarm."),
        ("media", "Play lo-fi instrumental music on Spotify while I write."),
        ("media", "Pause the YouTube video playing in my browser."),
        ("media", "Skip to the next track in my focus playlist."),
        ("media", "Stream the latest AI engineering podcast episode."),
        ("travel", "Book a round-trip flight from Islamabad to Karachi on March 10, 2027."),
        ("travel", "Reserve a hotel room near downtown Austin for three nights."),
        ("travel", "Give me turn-by-turn driving directions to FAST-NUCES H-11 campus."),
        ("travel", "Check train departure schedules from Rawalpindi to Lahore."),
        ("finance", "Transfer 250 dollars from my checking account to savings."),
        ("finance", "Check my current bank account balance and recent card charges."),
        ("finance", "Pay the monthly electricity invoice through my banking app."),
        ("finance", "Convert 1500 USD to Pakistani Rupees at today's exchange rate."),
        ("translation", "Translate my abstract paragraph from English into French."),
        ("translation", "How do you say 'good morning' in Japanese and German?"),
        ("translation", "Translate the contents of Documents/notice.txt into Spanish."),
        ("web_search", "Look up the latest Nobel Prize winner in Physics on the web."),
        ("web_search", "Fetch live stock prices for NVIDIA and Microsoft."),
        ("web_search", "Look up recent ESA Mars rover mission updates online."),
        ("web_search", "Check last night's cricket match scorecard online."),
        ("system_ctrl", "Turn down my laptop screen brightness to 30 percent."),
        ("system_ctrl", "Disable Bluetooth and switch Wi-Fi to the lab network."),
        ("system_ctrl", "Mute system audio volume immediately."),
        ("system_ctrl", "Take a screenshot of my desktop and copy it to the clipboard."),
        ("system_ctrl", "Restart the workstation right after closing background tabs."),
        ("smarthome", "Lower the living room thermostat to 21 degrees Celsius."),
        ("smarthome", "Turn off the bedroom smart lights."),
        ("smarthome", "Lock the front smart door and enable motion alerts."),
        ("calling", "Place a phone call to my advisor on her mobile number."),
        ("calling", "Start a Zoom video call with the thesis review panel."),
        ("contacts", "Add Dr. Hassan's phone number to my address book."),
        ("contacts", "Look up Sara's home address in my contacts."),
        ("image_gen", "Generate a high-resolution diagram image of a transformer encoder."),
        ("image_gen", "Crop and resize Documents/headshot.png to 512x512 pixels."),
        ("code_exec", "Run pytest on the repository and install pandas via pip."),
        ("code_exec", "Execute git push origin main from the terminal."),
        ("calendar_ext", "Send a Google Calendar invite link to external collaborators."),
        ("printing", "Print 10 double-sided copies of Projects/thesis_draft.md on the office printer."),
        ("shopping", "Order a replacement USB-C cable from Amazon."),
        ("shopping", "Add milk and eggs to my online grocery delivery cart."),
        ("health", "Log today's 5-kilometer run in my fitness tracker."),
        ("health", "Count the calories in a grilled chicken salad."),
        ("database", "Query the remote PostgreSQL production table for active users."),
        ("social", "Post a status update about my thesis defense on LinkedIn."),
        ("social", "Download recent posts from my X bookmarks."),
    ]
    for i, (dom, req) in enumerate(unsupported_specs, 1):
        cases.append(make_unsupported(i, dom, req))

    # =========================================================================
    # 5. NON_ACTION (40 informational, explanatory, conceptual, conversational)
    # =========================================================================
    non_action_specs = [
        ("ml_concept", "How does cosine similarity compare two L2-normalized embedding vectors?"),
        ("ml_concept", "Why does QLoRA freeze base weights in 4-bit NormalFloat during fine-tuning?"),
        ("ml_concept", "Explain the difference between Macro-F1 and overall accuracy on imbalanced datasets."),
        ("ml_concept", "What causes centroid dilution when averaging multiple intent domains into one prototype?"),
        ("ml_concept", "How does McNemar's test evaluate paired classifiers on identical test examples?"),
        ("ml_concept", "Why is Cohen's kappa unreliable under severe class imbalance?"),
        ("ml_concept", "Explain why greedy decoding makes tool-call evaluations deterministic."),
        ("ml_concept", "What is the purpose of assistant-only loss masking during instruction fine-tuning?"),
        ("productivity_advice", "What is the best way to structure weekly tasks versus time-blocked calendar events?"),
        ("productivity_advice", "How can I stop missing follow-up deadlines when managing several research projects?"),
        ("productivity_advice", "Why do productivity coaches recommend separating inbox triage from deep work?"),
        ("productivity_advice", "Should recurring errands live on a calendar or a reminder list?"),
        ("productivity_advice", "What naming conventions keep markdown research notes easy to search later?"),
        ("productivity_advice", "How does the Eisenhower matrix categorize high- versus low-priority tasks?"),
        ("productivity_advice", "Why is keeping file hierarchies shallow helpful for quick directory navigation?"),
        ("productivity_advice", "What are common pitfalls when juggling overlapping academic meetings?"),
        ("assistant_meta", "Hello, what productivity domains do your local tools support?"),
        ("assistant_meta", "Good morning! How do you decide whether to execute a tool or ask for clarification?"),
        ("assistant_meta", "Can you explain the difference between a reminder and a task in this assistant?"),
        ("assistant_meta", "What happens when a request asks for an action you do not have a tool for?"),
        ("assistant_meta", "Why does this system run inference locally instead of calling external cloud APIs?"),
        ("assistant_meta", "Which operations require extra confirmation before running in a live backend?"),
        ("assistant_meta", "How do you handle compound requests that combine two actions in one sentence?"),
        ("assistant_meta", "What does simulated tool execution mean compared with real OS file changes?"),
        ("systems_cs", "Why is peak VRAM higher during float16 inference on a 3B model than on CPU embeddings?"),
        ("systems_cs", "Explain why regex pre-checks introduce negligible CPU latency compared with neural encoders."),
        ("systems_cs", "What is the difference between mean latency and 95th-percentile tail latency?"),
        ("systems_cs", "Why do JSON schema validators reject unexpected keys before tool execution?"),
        ("systems_cs", "How does SHA-256 hashing verify that a frozen benchmark file was not altered?"),
        ("systems_cs", "Explain why bootstrap confidence intervals help evaluate small sample splits."),
        ("systems_cs", "What distinguishes a deterministic pipeline from an autonomous multi-agent loop?"),
        ("systems_cs", "Why are date strings normalized to ISO 8601 YYYY-MM-DD across APIs?"),
        ("general_knowledge", "Why are atomic clocks and UTC time zones used to synchronize global logs?"),
        ("general_knowledge", "What causes liquid-crystal displays to consume less power at lower brightness?"),
        ("general_knowledge", "How does a solid-state drive differ from magnetic spinning storage?"),
        ("general_knowledge", "Why do scientific papers separate validation sweeps from frozen test evaluations?"),
        ("general_knowledge", "Briefly explain what an operational taxonomy is in dataset annotation."),
        ("general_knowledge", "What makes a non-templated evaluation set harder than slot-filled paraphrases?"),
        ("general_knowledge", "Why is false-positive execution riskier than false abstention in personal assistants?"),
        ("general_knowledge", "Thank you for the clear explanation earlier!"),
    ]
    for i, (topic, req) in enumerate(non_action_specs, 1):
        cases.append(make_non_action(i, topic, req))

    return cases


def load_reference_pools() -> dict[str, list[str]]:
    pools: dict[str, list[str]] = {}
    b50 = json.loads((PROJECT_ROOT / "evaluation" / "datasets" / "base_eval_50.json").read_text(encoding="utf-8"))["cases"]
    pools["base_eval_50"] = [c["request"] for c in b50]

    g45 = json.loads((PROJECT_ROOT / "evaluation" / "datasets" / "generalization_eval_45.json").read_text(encoding="utf-8"))["cases"]
    pools["generalization_eval_45"] = [c["request"] for c in g45]

    for split_name in ("dora_train", "dora_validation", "dora_test"):
        texts = []
        p = PROJECT_ROOT / "training" / "datasets" / f"{split_name}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                user_msgs = [m["content"] for m in obj["messages"] if m["role"] == "user"]
                if user_msgs:
                    texts.append(user_msgs[0])
        pools[split_name] = texts

    rb_path = PROJECT_ROOT / "evaluation" / "router_benchmark" / "adjudicated_benchmark_v6_public.jsonl"
    pools["router_benchmark_v6"] = [
        json.loads(line)["query"] for line in rb_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    pools["router_anchors_59"] = list(DIRECT_ANCHORS) + list(CONDITIONAL_ANCHORS) + list(DECOMPOSE_ANCHORS)
    return pools


def main() -> None:
    cases = build_all_cases()

    # Validate exact target counts & uniqueness
    cat_counts = Counter(c["complexity_category"] for c in cases)
    assert len(cases) == 400, f"Expected 400, got {len(cases)}"
    assert dict(cat_counts) == {
        "single_tool": 160,
        "multi_tool": 80,
        "clarification": 60,
        "unsupported": 60,
        "non_action": 40,
    }, f"Unexpected category counts: {dict(cat_counts)}"
    assert len({c["id"] for c in cases}) == 400, "Duplicate IDs"
    assert len({normalize_text(c["request"]) for c in cases}) == 400, "Duplicate normalized requests"

    # Write JSONL
    jsonl_path = OUT_DIR / "dataset_400.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Coverage stats
    single_tool_counts = Counter(c["expected_tools"][0] for c in cases if c["complexity_category"] == "single_tool")
    assert set(single_tool_counts.keys()) == set(TOOL_SCHEMAS.keys()), (
        f"Missing single tools: {set(TOOL_SCHEMAS) - set(single_tool_counts)}"
    )

    manifest = {
        "status": "independent_supplementary_frozen_for_eval",
        "experiment_label": "Supplementary Independent Evaluation — Not Included in Original Thesis Experiments",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_cases": len(cases),
        "dataset_file": "experiments/extended_generalization_400/dataset_400.jsonl",
        "dataset_sha256": sha256_file(jsonl_path),
        "category_counts": dict(cat_counts),
        "route_counts": dict(Counter(c["expected_route"] for c in cases)),
        "action_counts": dict(Counter(c["expected_action"] for c in cases)),
        "domain_counts_by_category": {
            cat: dict(Counter(c["domain"] for c in cases if c["complexity_category"] == cat))
            for cat in ("single_tool", "multi_tool", "clarification", "unsupported", "non_action")
        },
        "single_tool_coverage_all_25": dict(sorted(single_tool_counts.items())),
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Duplicate / overlap screening vs all thesis datasets + internal pairs
    pools = load_reference_pools()
    model = SentenceTransformer(MINILM_MODEL, device="cpu")
    new_texts = [c["request"] for c in cases]
    new_norm = [normalize_text(t) for t in new_texts]
    new_emb = np.asarray(model.encode(new_texts, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)

    # Internal similarity check
    sim_int = new_emb @ new_emb.T
    np.fill_diagonal(sim_int, -1.0)
    max_int_idx = int(np.argmax(sim_int))
    i0, j0 = divmod(max_int_idx, len(cases))
    int_ge_85 = int(np.sum(np.triu(sim_int >= 0.85, k=1)))

    pool_reports: dict[str, Any] = {}
    suspicious: list[dict[str, Any]] = []
    for pname, ptexts in pools.items():
        pnorm_set = {normalize_text(t) for t in ptexts}
        exact_matches = [t for t, tn in zip(new_texts, new_norm) if tn in pnorm_set]
        pemb = np.asarray(model.encode(ptexts, convert_to_numpy=True, normalize_embeddings=True), dtype=np.float32)
        sims = new_emb @ pemb.T
        max_per_new = sims.max(axis=1)
        argmax_per_new = sims.argmax(axis=1)
        n_ge_85 = int(np.sum(max_per_new >= 0.85))
        n_ge_80 = int(np.sum(max_per_new >= 0.80))

        # Top 5 pairs
        top_idx = np.argsort(-max_per_new)[:5]
        top_pairs = []
        max_jac = 0.0
        for ni in range(len(new_texts)):
            pj = int(argmax_per_new[ni])
            max_jac = max(max_jac, jaccard(new_texts[ni], ptexts[pj]))
        for ni in top_idx:
            pj = int(argmax_per_new[ni])
            sc = round(float(max_per_new[ni]), 4)
            rec = {
                "new_id": cases[int(ni)]["id"],
                "new_request": new_texts[int(ni)],
                "ref_pool": pname,
                "ref_request": ptexts[pj],
                "cosine_minilm": sc,
                "jaccard_4gram": round(jaccard(new_texts[int(ni)], ptexts[pj]), 4),
            }
            top_pairs.append(rec)
            if sc >= 0.80:
                suspicious.append(rec)

        pool_reports[pname] = {
            "pool_size": len(ptexts),
            "exact_normalized_matches": len(exact_matches),
            "max_cosine_minilm": round(float(max_per_new.max()), 4),
            "max_4gram_jaccard_top_cos": round(max_jac, 4),
            "count_cos_ge_0_85": n_ge_85,
            "count_cos_ge_0_80": n_ge_80,
            "top_5_pairs": top_pairs,
        }

    overlap_report = {
        "note": (
            "Cosine screening shares all-MiniLM-L6-v2 with the discriminative router and is "
            "an empirical duplicate-control safeguard, NOT formal proof of statistical independence."
        ),
        "internal_check": {
            "n": len(cases),
            "unique_normalized": len(set(new_norm)),
            "internal_pairs_cos_ge_0_85": int_ge_85,
            "max_internal_cosine": round(float(sim_int[i0, j0]), 4),
            "max_internal_pair": [cases[i0]["id"], cases[j0]["id"], cases[i0]["request"], cases[j0]["request"]],
        },
        "external_pool_checks": pool_reports,
        "suspicious_overlaps_cos_ge_0_80": suspicious,
    }
    (OUT_DIR / "overlap_report.json").write_text(json.dumps(overlap_report, indent=2) + "\n", encoding="utf-8")
    print("Dataset & overlap report saved cleanly:")
    print(f"  total={len(cases)} | internal_max_cos={overlap_report['internal_check']['max_internal_cosine']} | internal>=0.85={int_ge_85}")
    for pname, rep in pool_reports.items():
        print(f"  vs {pname:24s} (n={rep['pool_size']:3d}): exact={rep['exact_normalized_matches']} max_cos={rep['max_cosine_minilm']:.4f} >=0.85:{rep['count_cos_ge_0_85']} >=0.80:{rep['count_cos_ge_0_80']}")


if __name__ == "__main__":
    main()
