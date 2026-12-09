#!/usr/bin/env python3
"""Generate policy-grounded auto-draft annotations for CLINC validation (151) and test (302).

Strictly applies training/datasets/DORA_ANNOTATION_POLICY.md without using MiniLM or Qwen
router predictions. Preserves raw/queue files untouched and writes all drafts and review
exports to evaluation/router_benchmark/.
"""

import csv
import json
import random
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOT_SRC_DIR = PROJECT_ROOT / "training" / "datasets" / "annotations"
OUT_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"

SEED = 42
DIFFICULT_CAP = 60
NOW_UTC = datetime.now(timezone.utc).isoformat()

# Intents whose queries are out-of-scope informational/conversational queries -> non_action_or_query
INFO_OR_CHAT_INTENTS = {
    "apr", "are_you_a_bot", "balance", "bill_balance", "bill_due", "calculator",
    "calories", "card_declined", "carry_on", "cook_time", "credit_limit", "credit_score",
    "current_location", "date", "definition", "direct_deposit", "distance",
    "do_you_have_pets", "exchange_rate", "expiration_date", "flight_status", "food_last",
    "fun_fact", "gas", "gas_type", "goodbye", "greeting", "how_busy", "how_old_are_you",
    "improve_credit_score", "income", "ingredient_substitution", "ingredients_list",
    "insurance", "interest_rate", "international_fees", "international_visa",
    "jump_start", "last_maintenance", "lost_luggage", "maybe", "meal_suggestion",
    "meaning_of_life", "measurement_conversion", "min_payment", "mpg", "next_holiday",
    "no", "nutrition_info", "oil_change_how", "oil_change_when", "order_status", "payday",
    "plug_type", "pto_balance", "pto_request_status", "pto_used", "recipe",
    "replacement_card_duration", "restaurant_reviews", "restaurant_suggestion",
    "rewards_balance", "routing", "spelling", "spending_history", "taxes", "tell_joke",
    "thank_you", "time", "timezone", "tire_change", "tire_pressure", "traffic",
    "transactions", "travel_alert", "travel_suggestion", "vaccines", "w2", "weather",
    "what_are_your_hobbies", "what_can_i_ask_you", "what_is_your_name", "what_song",
    "where_are_you_from", "who_do_you_work_for", "who_made_you", "yes",
}

# Intents whose queries typically request actions outside DORA's 25 registered tools
UNSUPPORTED_ACTION_INTENTS = {
    "accept_reservations", "account_blocked", "alarm", "application_status",
    "book_flight", "book_hotel", "cancel", "cancel_reservation", "car_rental",
    "change_accent", "change_ai_name", "change_language", "change_speed",
    "change_user_name", "change_volume", "confirm_reservation", "credit_limit_change",
    "damaged_card", "directions", "find_phone", "flip_coin", "freeze_account",
    "insurance_change", "make_call", "new_card", "next_song", "order", "order_checks",
    "pay_bill", "pin_change", "play_music", "pto_request", "redeem_rewards", "repeat",
    "report_fraud", "report_lost_card", "reset_settings", "restaurant_reservation",
    "roll_dice", "rollover_401k", "schedule_maintenance", "share_location", "smart_home",
    "sync_device", "text", "timer", "transfer", "translate", "travel_notification",
    "uber", "update_playlist", "user_name", "whisper_mode",
}

# Explicit case-by-case policy evaluations (inspected directly from CLINC val + test texts)
# Fields: (dora_label, conditional_reason, tool_name, notes, confidence, is_ambiguous, policy_disagreement, difficult_reason, rationale)
EXPLICIT_CASES = {
    # --- Validation domain-adjacent & edge cases ---
    "clinc_validation_0012": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "conjunction_single_vs_compound",
        "'skip past this song and just play what comes next' describes one playback skip action (unsupported_capability), though phrased with 'and'."
    ),
    "clinc_validation_0020": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "domain_boundary_shopping_list",
        "Shopping list is not one of DORA's 5 domains (calendar/reminders/notes/tasks/files), though arguably close to notes/tasks."
    ),
    "clinc_validation_0025": (
        "CONDITIONAL", "ambiguous", None, "", "low", True, True,
        "implicit_task_statement",
        "'i need to do laundry later today' is an implicit statement; could be create_task(title='do laundry') or conversational."
    ),
    "clinc_validation_0026": (
        "CONDITIONAL", "non_action_or_query", None, "", "medium", False, True,
        "compound_informational_conjunction",
        "Two informational questions ('what is my card's apr and is it good') with no tool actions."
    ),
    "clinc_validation_0052": (
        "DIRECT", None, "list_events", "", "medium", False, True,
        "date_format_non_iso_in_query",
        "Supported list_events query with explicit date '12/03/2019' (non-ISO format needs normalization at execution)."
    ),
    "clinc_validation_0055": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "conjunction_single_vs_compound",
        "'roll a 10 sided die and tell me what number it is' is one unsupported dice-roll action."
    ),
    "clinc_validation_0057": (
        "DIRECT", None, "list_tasks", "", "medium", False, True,
        "search_vs_list_tasks",
        "DORA has list_tasks (no search_tasks); listing tasks satisfies checking whether 'cleaning the garage' is on the todo list."
    ),
    "clinc_validation_0063": (
        "DIRECT", None, "list_reminders", "", "high", False, False,
        "domain_adjacent_verify",
        "Requests viewing existing reminders; maps cleanly to list_reminders (no required args)."
    ),
    "clinc_validation_0065": (
        "CONDITIONAL", "missing_info", None, "", "medium", True, False,
        "missing_title_and_exact_date",
        "create_event requires title, date, and time; query gives time '3:00' and relative 'wednesday' without event title."
    ),
    "clinc_validation_0067": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "domain_boundary_shopping_list",
        "Shopping list update is not a registered DORA tool (Policy sec 6), though adjacent to notes/tasks."
    ),
    "clinc_validation_0097": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "noun_phrase_and_trap_math",
        "Policy sec 5 trap: 'multiply 7 and 42' has 'and' in operands, single unsupported calculator action."
    ),
    "clinc_validation_0116": (
        "DIRECT", None, "list_events", "", "high", False, False,
        "domain_adjacent_verify",
        "'please tell me my meeting schedule' maps to list_events (optional date omitted)."
    ),
    "clinc_validation_0124": (
        "CONDITIONAL", "missing_info", None, "", "high", False, False,
        "domain_adjacent_verify",
        "create_reminder requires title, date, and time; date and time are missing."
    ),
    "clinc_validation_0129": (
        "CONDITIONAL", "missing_info", None, "", "high", False, False,
        "domain_adjacent_verify",
        "create_event requires title, date, and time; date and time are missing."
    ),
    "clinc_validation_0138": (
        "CONDITIONAL", "non_action_or_query", None, "", "high", False, False,
        "oos_split_review",
        "CLINC oos: 'what were the top stories this week' is an out-of-scope news query."
    ),
    # --- Test domain-adjacent & edge cases ---
    "clinc_test_0077": (
        "CONDITIONAL", "non_action_or_query", None, "", "medium", False, True,
        "compound_informational_conjunction",
        "Two informational oil-change questions joined by 'and'; no tool action."
    ),
    "clinc_test_0087": (
        "DIRECT", None, "list_tasks", "", "medium", True, True,
        "domain_adjacent_todo_vs_calendar",
        "'what must i do today' aligns with list_tasks (todo_list), though could also relate to calendar events."
    ),
    "clinc_test_0088": (
        "CONDITIONAL", "non_action_or_query", None, "", "high", False, False,
        "oos_split_review",
        "CLINC oos: 'what is the current price of tsla' is an out-of-scope stock price query."
    ),
    "clinc_test_0109": (
        "CONDITIONAL", "non_action_or_query", None, "", "medium", False, True,
        "noun_phrase_and_trap",
        "'how much are my rent and cable' has 'and' in noun phrase; single informational query."
    ),
    "clinc_test_0114": (
        "DECOMPOSE", None, None,
        "Action 1: find reservation for steve at crucere's (unsupported); Action 2: confirm reservation (unsupported).",
        "low", True, True,
        "compound_unsupported_decompose_rule",
        "Policy sec 2: two distinct actions ('find' and 'confirm') remain DECOMPOSE even when unsupported."
    ),
    "clinc_test_0123": (
        "CONDITIONAL", "missing_info", None, "", "high", False, False,
        "domain_adjacent_verify",
        "create_reminder requires title, date, and time; date and time are missing."
    ),
    "clinc_test_0124": (
        "CONDITIONAL", "non_action_or_query", None, "", "high", False, False,
        "oos_split_review",
        "CLINC oos: 'find out how to deodorize a car' is an out-of-scope informational query."
    ),
    "clinc_test_0139": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "domain_boundary_shopping_list",
        "Shopping list update is outside DORA's 25 tools, though adjacent to notes/tasks."
    ),
    "clinc_test_0142": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "conjunction_single_vs_compound",
        "'text steve and tell him i am running late' is a single unsupported SMS action (message content specification)."
    ),
    "clinc_test_0160": (
        "CONDITIONAL", "non_action_or_query", None, "", "medium", False, True,
        "compound_informational_conjunction",
        "Two informational questions joined by 'and'; no tool action."
    ),
    "clinc_test_0162": (
        "DIRECT", None, "list_reminders", "", "high", False, False,
        "domain_adjacent_verify",
        "'remind me of the items on my list of things to remember' requests listing existing reminders."
    ),
    "clinc_test_0171": (
        "CONDITIONAL", "missing_info", None, "", "medium", True, False,
        "missing_event_id_for_delete",
        "delete_event requires event_id; query names 'jess's party' rather than event_id."
    ),
    "clinc_test_0186": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "room_availability_unsupported",
        "'meeting rooms open between one and three pm' asks about room availability, not user's personal calendar events."
    ),
    "clinc_test_0188": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "noun_phrase_and_trap",
        "'let michael and julie know my location' has 'and' in recipients noun phrase; single unsupported action."
    ),
    "clinc_test_0192": (
        "CONDITIONAL", "missing_info", None, "", "high", False, False,
        "domain_adjacent_verify",
        "create_reminder requires title, date, and time; date and time are missing."
    ),
    "clinc_test_0197": (
        "DIRECT", None, "list_tasks", "", "high", False, False,
        "domain_adjacent_verify",
        "'tell me what's on my todo list' maps cleanly to list_tasks."
    ),
    "clinc_test_0200": (
        "DIRECT", None, "list_reminders", "", "low", True, True,
        "search_vs_list_reminders",
        "DORA has list_reminders (no search_reminders); listing reminders answers whether 'conference call' is on the list, or could be unsupported search."
    ),
    "clinc_test_0202": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "domain_boundary_shopping_list",
        "Reading shopping list is outside DORA's 25 tools, though adjacent to notes/tasks."
    ),
    "clinc_test_0209": (
        "CONDITIONAL", "non_action_or_query", None, "", "medium", False, True,
        "conjunction_or_informational",
        "Two informational questions joined by 'or'; non_action_or_query."
    ),
    "clinc_test_0211": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "conjunction_narrative_single_intent",
        "Narrative context + single unsupported card-replacement request."
    ),
    "clinc_test_0216": (
        "DIRECT", None, "list_events", "", "medium", True, True,
        "partial_date_missing_year",
        "list_events with date 'march 21st' (year omitted; optional date in schema)."
    ),
    "clinc_test_0228": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "conference_room_booking_vs_event",
        "Booking a conference room is unsupported (facility booking), or create_event missing title & exact date."
    ),
    "clinc_test_0232": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "domain_boundary_shopping_list",
        "Reading shopping list is outside DORA's 25 tools, though adjacent to notes/tasks."
    ),
    "clinc_test_0239": (
        "DIRECT", None, "search_events", "", "medium", True, True,
        "search_vs_list_events",
        "Maps to search_events(query='marathon') or list_events; both have all required args."
    ),
    "clinc_test_0244": (
        "CONDITIONAL", "missing_info", None, "", "medium", True, False,
        "missing_task_id_for_delete",
        "delete_task requires task_id; query only gives title 'grocery shopping'."
    ),
    "clinc_test_0250": (
        "CONDITIONAL", "ambiguous", None, "", "low", True, True,
        "truncated_query_text",
        "Source text ends abruptly ('scheduled for on'); could be search_events(query='robin') or incomplete query."
    ),
    "clinc_test_0252": (
        "CONDITIONAL", "unsupported_capability", None, "", "high", False, False,
        "domain_adjacent_verify",
        "Placing an order is an unsupported e-commerce capability."
    ),
    "clinc_test_0261": (
        "DECOMPOSE", None, None,
        "Action 1: remove toilet paper from shopping list (unsupported); Action 2: add paper towels to shopping list (unsupported).",
        "low", True, True,
        "compound_unsupported_decompose_rule",
        "Policy sec 2: two distinct actions joined by 'and' remain DECOMPOSE even when shopping list is unsupported."
    ),
    "clinc_test_0264": (
        "CONDITIONAL", "unsupported_capability", None, "", "medium", False, True,
        "noun_phrase_and_trap",
        "Policy sec 5 trap: 'date and time' is a noun phrase; single unsupported maintenance scheduling lookup."
    ),
    "clinc_test_0274": (
        "DIRECT", None, "create_task", "", "high", False, False,
        "domain_adjacent_verify",
        "'please put dusting on my list of things to do' -> create_task(title='dusting'); only title is required."
    ),
    "clinc_test_0286": (
        "CONDITIONAL", "unsupported_capability", None, "", "low", True, True,
        "bulk_clear_unsupported_vs_missing_id",
        "DORA only has single-event delete_event(event_id), no bulk 'clear day' operation."
    ),
    "clinc_test_0302": (
        "DIRECT", None, "list_events", "", "high", False, False,
        "domain_adjacent_verify",
        "'give me a summary of today's meetings' maps to list_events."
    ),
}

QUESTION_STARTERS_RE = re.compile(
    r"^(?:what|when|where|why|who|whom|how|is|are|was|were|do|does|did|can|could|will|would|should|has|have|had|may)\b",
    re.IGNORECASE,
)


def classify_record(record: dict) -> dict:
    ex_id = record["example_id"]
    intent = record["original_label"]
    text = record["text"].strip()
    lower = text.lower()

    if ex_id in EXPLICIT_CASES:
        label, reason, tool, notes, conf, is_ambig, policy_dis, diff_reason, rationale = EXPLICIT_CASES[ex_id]
    elif intent in INFO_OR_CHAT_INTENTS:
        label = "CONDITIONAL"
        reason = "non_action_or_query"
        tool = None
        notes = ""
        # Check for unexpected action phrasing or conjunction edge cases
        has_conj = bool(re.search(r"\b(?:and|then|also|plus|or)\b", lower))
        if intent in {"calculator", "spelling"} and not QUESTION_STARTERS_RE.match(lower):
            reason = "unsupported_capability"
            conf = "medium"
            is_ambig = False
            policy_dis = True
            diff_reason = "tool_like_imperative_unsupported"
            rationale = f"CLINC '{intent}' imperative outside DORA's 25 tools -> unsupported_capability."
        elif has_conj:
            conf = "medium"
            is_ambig = False
            policy_dis = False
            diff_reason = "conjunction_in_non_action"
            rationale = f"CLINC '{intent}' informational/chat query containing conjunction -> non_action_or_query."
        else:
            conf = "high"
            is_ambig = False
            policy_dis = False
            diff_reason = None
            rationale = f"CLINC '{intent}' informational or conversational query outside DORA's 25 tools."
    elif intent in UNSUPPORTED_ACTION_INTENTS:
        label = "CONDITIONAL"
        # Distinguish informational "how do I / why / is it possible / what steps" queries inside action intents
        is_info_q = bool(
            re.match(r"^(?:how (?:can|do|would|long|we)|why |what (?:steps|should|exactly)|reasons that|is there a way|is it possible|does .+ give)", lower)
        )
        if is_info_q:
            reason = "non_action_or_query"
            conf = "medium"
            is_ambig = False
            policy_dis = True
            diff_reason = "info_question_in_action_intent"
            rationale = f"Query under CLINC '{intent}' asks an informational/how-to question rather than requesting execution."
        else:
            reason = "unsupported_capability"
            has_conj = bool(re.search(r"\b(?:and|then|also|plus)\b", lower))
            conf = "medium" if has_conj else "high"
            is_ambig = False
            policy_dis = False
            diff_reason = "conjunction_in_unsupported_action" if has_conj else None
            rationale = f"Action request under CLINC '{intent}' requires capability outside DORA's 25 registered tools."
        tool = None
        notes = ""
    else:
        raise ValueError(f"Unhandled CLINC intent {intent!r} on {ex_id}")

    out = dict(record)
    out.update({
        "dora_label": label,
        "conditional_reason": reason,
        "tool_name": tool,
        "annotation_notes": notes,
        "annotation_status": "annotated",
        "annotator": "dora_eng_assistant",
        "annotation_method": "policy_rule_and_manual_inspection_draft_v1",
        "prompt_version": "DORA_ANNOTATION_POLICY_v1.0",
        "annotated_at_utc": NOW_UTC,
        "confidence": conf,
        "rationale": rationale,
        "review_status": "auto_draft",
        "is_ambiguous": is_ambig,
        "policy_disagreement": policy_dis,
        "difficult_reason": diff_reason,
    })
    return out


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(path: Path, records: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in fieldnames})


def main() -> None:
    val_raw = [json.loads(l) for l in (ANNOT_SRC_DIR / "clinc_routing_validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_raw = [json.loads(l) for l in (ANNOT_SRC_DIR / "clinc_routing_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    val_draft = [classify_record(r) for r in val_raw]
    test_draft = [classify_record(r) for r in test_raw]
    all_draft = val_draft + test_draft

    # Verify policy invariants
    for r in all_draft:
        assert r["review_status"] == "auto_draft"
        if r["dora_label"] == "DIRECT":
            assert r["tool_name"] is not None and r["conditional_reason"] is None
        elif r["dora_label"] == "CONDITIONAL":
            assert r["conditional_reason"] in {"missing_info", "ambiguous", "unsupported_capability", "non_action_or_query"}
            assert r["tool_name"] is None
        elif r["dora_label"] == "DECOMPOSE":
            assert r["conditional_reason"] is None and r["tool_name"] is None and r["annotation_notes"].strip()
        else:
            raise AssertionError(f"Invalid label: {r['dora_label']}")

    # Save complete automated draft annotations
    write_jsonl(OUT_DIR / "clinc_validation_auto_draft_v1.jsonl", val_draft)
    write_jsonl(OUT_DIR / "clinc_test_auto_draft_v1.jsonl", test_draft)
    write_jsonl(OUT_DIR / "clinc_val_test_auto_draft_v1.jsonl", all_draft)

    # A. Blind manual review sample: 10% random sample using seed 42, ONLY record ID and original query
    rng = random.Random(SEED)
    blind_n = round(len(all_draft) * 0.10)  # round(453 * 0.10) = 45
    blind_selected = rng.sample(all_draft, blind_n)
    blind_selected.sort(key=lambda r: r["example_id"])
    blind_records = [{"example_id": r["example_id"], "text": r["text"]} for r in blind_selected]
    write_jsonl(OUT_DIR / "clinc_blind_review_sample_10pct_seed42.jsonl", blind_records)
    write_csv(OUT_DIR / "clinc_blind_review_sample_10pct_seed42.csv", blind_records, ["example_id", "text"])

    # B. Difficult-case review file: all low-confidence, ambiguous, and policy-disagreement records
    qualifying = [
        r for r in all_draft
        if r["confidence"] == "low" or r["is_ambiguous"] or r["policy_disagreement"]
    ]
    # Deterministic priority order if > DIFFICULT_CAP
    def difficulty_rank(r: dict) -> tuple:
        return (
            0 if r["confidence"] == "low" else (1 if r["confidence"] == "medium" else 2),
            0 if r["is_ambiguous"] else 1,
            0 if r["policy_disagreement"] else 1,
            r["example_id"],
        )

    qualifying_sorted = sorted(qualifying, key=difficulty_rank)
    if len(qualifying_sorted) > DIFFICULT_CAP:
        difficult_exported = qualifying_sorted[:DIFFICULT_CAP]
        selection_method = f"Priority-sorted by (confidence ascending, is_ambiguous, policy_disagreement, example_id) and capped at {DIFFICULT_CAP}."
    else:
        difficult_exported = qualifying_sorted
        selection_method = f"All {len(qualifying_sorted)} qualifying records included (below cap of {DIFFICULT_CAP})."

    difficult_fields = [
        "example_id", "source_split", "original_label", "text",
        "dora_label", "conditional_reason", "tool_name", "annotation_notes",
        "confidence", "is_ambiguous", "policy_disagreement", "difficult_reason",
        "rationale", "review_status",
    ]
    write_jsonl(OUT_DIR / "difficult_cases_review_v1.jsonl", difficult_exported)
    write_csv(OUT_DIR / "difficult_cases_review_v1.csv", difficult_exported, difficult_fields)

    # C. Annotation summary (CLINC + In-Domain overview)
    in_domain_path = OUT_DIR / "in_domain_all_v1.jsonl"
    in_domain = [json.loads(l) for l in in_domain_path.read_text(encoding="utf-8").splitlines() if l.strip()] if in_domain_path.exists() else []

    def summarize_split(rows: list[dict]) -> dict:
        return {
            "total": len(rows),
            "class_distribution": dict(sorted(Counter(r["dora_label"] for r in rows).items())),
            "conditional_reason_distribution": dict(sorted(Counter(r["conditional_reason"] for r in rows if r["dora_label"] == "CONDITIONAL").items())),
            "confidence_distribution": dict(sorted(Counter(r["confidence"] for r in rows).items())),
            "ambiguous_count": sum(bool(r.get("is_ambiguous")) for r in rows),
            "policy_disagreement_count": sum(bool(r.get("policy_disagreement")) for r in rows),
            "review_status_distribution": dict(sorted(Counter(r["review_status"] for r in rows).items())),
        }

    summary = {
        "project": "DORA",
        "status": "draft",
        "policy": "training/datasets/DORA_ANNOTATION_POLICY.md",
        "created_at_utc": NOW_UTC,
        "random_seed": SEED,
        "clinc": {
            "total_records": len(all_draft),
            "validation": summarize_split(val_draft),
            "test": summarize_split(test_draft),
            "combined": summarize_split(all_draft),
            "blind_review_sample": {
                "file_jsonl": "evaluation/router_benchmark/clinc_blind_review_sample_10pct_seed42.jsonl",
                "file_csv": "evaluation/router_benchmark/clinc_blind_review_sample_10pct_seed42.csv",
                "count": len(blind_records),
                "fraction": round(len(blind_records) / len(all_draft), 4),
                "splits_represented": dict(sorted(Counter(r["source_split"] for r in blind_selected).items())),
                "fields_exposed": ["example_id", "text"],
            },
            "difficult_cases_review": {
                "file_jsonl": "evaluation/router_benchmark/difficult_cases_review_v1.jsonl",
                "file_csv": "evaluation/router_benchmark/difficult_cases_review_v1.csv",
                "total_qualifying": len(qualifying_sorted),
                "exported_count": len(difficult_exported),
                "cap": DIFFICULT_CAP,
                "selection_method": selection_method,
            },
        },
        "in_domain": {
            "total_records": len(in_domain),
            "validation": summarize_split([r for r in in_domain if r["source_split"] == "validation"]),
            "test": summarize_split([r for r in in_domain if r["source_split"] == "test"]),
            "combined": summarize_split(in_domain),
        },
    }

    (OUT_DIR / "annotation_summary_v1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# DORA Router Benchmark Draft Annotation Summary (v1)",
        "",
        f"- **Status:** `{summary['status']}` (`human_verified`: 0)",
        f"- **Policy:** `{summary['policy']}`",
        f"- **Created (UTC):** `{summary['created_at_utc']}`",
        f"- **Seed:** `{SEED}`",
        "",
        "## CLINC Validation (151) & Test (302) — Auto-Draft",
        f"- **Total records:** {summary['clinc']['total_records']}",
        f"- **Validation classes:** {summary['clinc']['validation']['class_distribution']}",
        f"- **Test classes:** {summary['clinc']['test']['class_distribution']}",
        f"- **Combined classes:** {summary['clinc']['combined']['class_distribution']}",
        f"- **CONDITIONAL reasons:** {summary['clinc']['combined']['conditional_reason_distribution']}",
        f"- **Confidence distribution:** {summary['clinc']['combined']['confidence_distribution']}",
        f"- **Ambiguous count:** {summary['clinc']['combined']['ambiguous_count']}",
        f"- **Policy disagreements:** {summary['clinc']['combined']['policy_disagreement_count']}",
        f"- **Review status:** {summary['clinc']['combined']['review_status_distribution']}",
        "",
        "## Review Exports",
        f"- **Blind 10% sample (`seed=42`):** {summary['clinc']['blind_review_sample']['count']} records (`{summary['clinc']['blind_review_sample']['file_csv']}`), exposing only `{summary['clinc']['blind_review_sample']['fields_exposed']}`.",
        f"- **Difficult-case review:** {summary['clinc']['difficult_cases_review']['exported_count']} / {summary['clinc']['difficult_cases_review']['total_qualifying']} qualifying records (`{summary['clinc']['difficult_cases_review']['file_csv']}`). {summary['clinc']['difficult_cases_review']['selection_method']}",
        "",
        "## Constructed In-Domain Benchmark (90) — Auto-Draft",
        f"- **Total records:** {summary['in_domain']['total_records']}",
        f"- **Validation classes:** {summary['in_domain']['validation']['class_distribution']}",
        f"- **Test classes:** {summary['in_domain']['test']['class_distribution']}",
        f"- **CONDITIONAL reasons (combined):** {summary['in_domain']['combined']['conditional_reason_distribution']}",
        f"- **Review status:** {summary['in_domain']['combined']['review_status_distribution']}",
    ]
    (OUT_DIR / "annotation_summary_v1.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
