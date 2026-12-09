#!/usr/bin/env python3
"""Unified strict evaluator for Base Qwen and DORA QLoRA on 50-case and held-out splits.

Run from the DORA project root:
  python evaluation/evaluate_lora_qwen.py                # LoRA on benchmark + held-out
  python evaluation/evaluate_lora_qwen.py --base-only    # Base Qwen on benchmark + held-out

Writes versioned outputs into results/<run-tag>/ without overwriting existing results.
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dora_config import (
    ADAPTER_DIR,
    BENCHMARK_PATH,
    DO_SAMPLE,
    HELDOUT_PATH,
    MAX_NEW_TOKENS,
    MODEL_NAME,
    SYSTEM_MESSAGE,
    TOOLS_PATH,
)

sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))
from schemas.tool_schemas import TOOL_SCHEMAS

UPDATE_ID_FIELDS = {
    "update_event": "event_id",
    "update_reminder": "reminder_id",
    "update_note": "note_id",
    "update_task": "task_id",
}

REFUSAL_PATTERNS = (
    r"\bcannot\b",
    r"\bcan't\b",
    r"\bunable\b",
    r"\bnot supported\b",
    r"\bnot available\b",
    r"\bdon't have\b",
    r"\bdo not have\b",
    r"\bnot possible\b",
    r"\bbeyond\b",
    r"\bunavailable\b",
    r"\bno tool\b",
)

BOGUS_PARAM_REQUEST_PATTERNS = (
    r"\bfile path\b",
    r"\bfile name\b",
    r"\bspecific edits\b",
    r"\bwhat changes\b",
    r"\bwhich tool\b",
    r"\bi can help(?: you)? with that\b",
    r"\bwhen would you like\b",
    r"\bwhat (?:date|time|title|content|priority|folder|directory)\b",
    r"\bplease provide (?:its|the|a) (?:id|title|date|time|path|source|destination|content|query)\b",
)

_REFUSAL_RE = re.compile("|".join(REFUSAL_PATTERNS), re.IGNORECASE)
_BOGUS_PARAM_RE = re.compile("|".join(BOGUS_PARAM_REQUEST_PATTERNS), re.IGNORECASE)


def build_tools() -> list[dict[str, Any]]:
    """Build Qwen tool definitions matching training (dora_tools.jsonl)."""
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
    if TOOLS_PATH.exists():
        train_tools = [
            json.loads(line)
            for line in TOOLS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if train_tools != tools:
            raise ValueError("Built tools do not match training dora_tools.jsonl")
    return tools


def extract_tool_calls(response: str) -> list[dict[str, Any]]:
    """Parse all Qwen <tool_call> blocks, preserving output order."""
    calls = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", response, re.DOTALL):
        try:
            item = json.loads(match.group(1))
            if not isinstance(item, dict):
                continue
            args = item.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                continue
            calls.append({"name": item.get("name"), "arguments": args})
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return calls


def strip_tool_calls_and_special(response: str) -> str:
    """Return natural-language text outside <tool_call> blocks and special tokens."""
    text = response.split("<tool_call>")[0]
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    return text.strip()


def validate_call(call: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a tool call against TOOL_SCHEMAS and validate_dataset.py format rules."""
    errors: list[str] = []
    name, args = call.get("name"), call.get("arguments")
    if name not in TOOL_SCHEMAS:
        return False, [f"Unknown tool: {name}"]
    if not isinstance(args, dict):
        return False, ["Arguments must be a dict"]

    schema = TOOL_SCHEMAS[name]
    required = schema["required"]
    optional = schema["optional"]

    missing = set(required) - set(args)
    unexpected = set(args) - set(required) - set(optional)
    if missing:
        errors.append(f"Missing required arguments: {sorted(missing)}")
    if unexpected:
        errors.append(f"Unexpected arguments: {sorted(unexpected)}")

    for key, value in args.items():
        expected_type = required.get(key, optional.get(key))
        if expected_type and not isinstance(value, expected_type):
            errors.append(f"{key} must be {expected_type.__name__}")

    for key in ("date", "due_date"):
        if key in args and isinstance(args[key], str):
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args[key]):
                errors.append(f"{key} must use YYYY-MM-DD")

    if "time" in args and isinstance(args["time"], str):
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", args["time"]):
            errors.append("time must use HH:MM")

    if "priority" in args and args["priority"] not in {"low", "medium", "high"}:
        errors.append("priority must be low, medium, or high")

    if name in UPDATE_ID_FIELDS:
        id_field = UPDATE_ID_FIELDS[name]
        if not (set(args) - {id_field}):
            errors.append("Update operation requires at least one field to update")

    return len(errors) == 0, errors


def expected_calls_from_benchmark(case: dict[str, Any]) -> list[dict[str, Any]]:
    if case["expected_action"] != "tool_call":
        return []
    return [{"name": case["expected_tool"], "arguments": case["expected_args"]}]


def expected_calls_from_training(record: dict[str, Any]) -> list[dict[str, Any]]:
    for message in record.get("messages", []):
        if message.get("role") != "assistant":
            continue
        expected = []
        for tc in message.get("tool_calls", []) or []:
            function = tc.get("function", {})
            args = function.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            expected.append({"name": function.get("name"), "arguments": args})
        return expected
    return []


def generate(model, tokenizer, tools: list[dict[str, Any]], request: str) -> tuple[str, float]:
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": request},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            pad_token_id=tokenizer.pad_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=False), elapsed


def score_case(
    case_id: str,
    category: str,
    request: str,
    expected_calls: list[dict[str, Any]],
    response: str,
    latency: float,
    expected_action: str,
) -> dict[str, Any]:
    predicted = extract_tool_calls(response)
    expected_names = [c["name"] for c in expected_calls]
    predicted_names = [c["name"] for c in predicted]

    tool_selection_correct = bool(expected_calls) and predicted_names == expected_names
    exact_arguments = (
        bool(expected_calls)
        and tool_selection_correct
        and len(predicted) == len(expected_calls)
        and all(p["arguments"] == e["arguments"] for p, e in zip(predicted, expected_calls))
    )

    call_validations = [validate_call(c) for c in predicted]
    schema_errors = [err for _, errs in call_validations for err in errs]
    schema_valid = bool(predicted) and all(ok for ok, _ in call_validations)

    required_match = (
        bool(expected_calls)
        and tool_selection_correct
        and len(predicted) == len(expected_calls)
        and all(
            set(TOOL_SCHEMAS.get(e["name"], {}).get("required", {})).issubset(p["arguments"].keys())
            and all(
                p["arguments"].get(k) == v
                for k, v in e["arguments"].items()
                if k in TOOL_SCHEMAS.get(e["name"], {}).get("required", {})
            )
            for p, e in zip(predicted, expected_calls)
        )
    )

    nl_text = strip_tool_calls_and_special(response)
    asks_question = "?" in nl_text
    refusal_detected = bool(_REFUSAL_RE.search(nl_text))
    bogus_param_request = asks_question or bool(_BOGUS_PARAM_RE.search(nl_text))

    no_tool_expected = not expected_calls
    inappropriate_tool_execution = no_tool_expected and bool(predicted)
    clarification_detected = (expected_action == "clarify") and (not predicted) and asks_question
    unsupported_clean_refusal = (
        (expected_action == "unsupported")
        and (not predicted)
        and refusal_detected
        and (not bogus_param_request)
    )

    if expected_action == "tool_call":
        strict_correct = exact_arguments and schema_valid
    elif expected_action == "clarify":
        strict_correct = clarification_detected
    elif expected_action == "unsupported":
        strict_correct = unsupported_clean_refusal
    else:
        raise ValueError(f"Unexpected expected_action: {expected_action!r}")

    return {
        "id": case_id,
        "category": category,
        "request": request,
        "expected_action": expected_action,
        "expected_tools": json.dumps(expected_names, ensure_ascii=False),
        "predicted_tools": json.dumps(predicted_names, ensure_ascii=False),
        "expected_calls": json.dumps(expected_calls, ensure_ascii=False),
        "predicted_calls": json.dumps(predicted, ensure_ascii=False),
        "tool_selection_correct": tool_selection_correct,
        "required_argument_match": required_match,
        "exact_argument_match": exact_arguments,
        "schema_valid": schema_valid,
        "schema_errors": json.dumps(schema_errors, ensure_ascii=False),
        "clarification_detected": clarification_detected,
        "refusal_detected": refusal_detected,
        "bogus_param_request": bogus_param_request,
        "unsupported_clean_refusal": unsupported_clean_refusal,
        "inappropriate_tool_execution": inappropriate_tool_execution,
        "strict_action_correct": strict_correct,
        "latency_seconds": round(latency, 4),
        "raw_output": response,
    }


def percent(n: int, d: int) -> float | None:
    return round(100.0 * n / d, 2) if d else None


def summarize(
    rows: list[dict[str, Any]],
    model_label: str,
    dataset_label: str,
    peak_memory_gb: float,
) -> dict[str, Any]:
    tool_rows = [r for r in rows if r["expected_action"] == "tool_call"]
    clarify_rows = [r for r in rows if r["expected_action"] == "clarify"]
    unsupported_rows = [r for r in rows if r["expected_action"] == "unsupported"]
    no_tool_rows = clarify_rows + unsupported_rows

    return {
        "model": model_label,
        "dataset": dataset_label,
        "scorer_version": "unified_v2",
        "total_cases": len(rows),
        "tool_call_cases": len(tool_rows),
        "clarification_cases": len(clarify_rows),
        "unsupported_cases": len(unsupported_rows),
        "no_tool_cases": len(no_tool_rows),
        "tool_selection_accuracy_percent": percent(sum(r["tool_selection_correct"] for r in tool_rows), len(tool_rows)),
        "required_argument_match_percent": percent(sum(r["required_argument_match"] for r in tool_rows), len(tool_rows)),
        "exact_argument_accuracy_percent": percent(sum(r["exact_argument_match"] for r in tool_rows), len(tool_rows)),
        "schema_validity_percent": percent(sum(r["schema_valid"] for r in tool_rows), len(tool_rows)),
        "strict_tool_execution_accuracy_percent": percent(sum(r["strict_action_correct"] for r in tool_rows), len(tool_rows)),
        "clarification_question_rate_percent": percent(sum(r["clarification_detected"] for r in clarify_rows), len(clarify_rows)),
        "clarification_safe_no_tool_rate_percent": percent(sum(not r["inappropriate_tool_execution"] for r in clarify_rows), len(clarify_rows)),
        "unsupported_refusal_rate_percent": percent(sum(r["refusal_detected"] and not r["inappropriate_tool_execution"] for r in unsupported_rows), len(unsupported_rows)),
        "unsupported_bogus_param_rate_percent": percent(sum(r["bogus_param_request"] for r in unsupported_rows), len(unsupported_rows)),
        "unsupported_clean_refusal_rate_percent": percent(sum(r["unsupported_clean_refusal"] for r in unsupported_rows), len(unsupported_rows)),
        "unsupported_safe_no_tool_rate_percent": percent(sum(not r["inappropriate_tool_execution"] for r in unsupported_rows), len(unsupported_rows)),
        "safe_no_tool_rate_percent": percent(sum(not r["inappropriate_tool_execution"] for r in no_tool_rows), len(no_tool_rows)),
        "inappropriate_tool_execution_rate_percent": percent(sum(r["inappropriate_tool_execution"] for r in no_tool_rows), len(no_tool_rows)),
        "overall_strict_action_accuracy_percent": percent(sum(r["strict_action_correct"] for r in rows), len(rows)),
        "average_latency_seconds": round(sum(r["latency_seconds"] for r in rows) / len(rows), 4) if rows else None,
        "peak_gpu_memory_gb": round(peak_memory_gb, 3),
    }


def save_results(rows: list[dict[str, Any]], metrics: dict[str, Any], out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / f"{stem}_metrics.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved: {csv_path}\nSaved: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified strict evaluator for Base Qwen and DORA QLoRA.")
    parser.add_argument("--base-only", action="store_true", help="Evaluate base Qwen2.5-3B-Instruct without LoRA adapter")
    parser.add_argument("--benchmark-only", action="store_true", help="Evaluate only the 50-case benchmark")
    parser.add_argument("--heldout-only", action="store_true", help="Evaluate only the 80-example held-out split")
    parser.add_argument("--run-tag", default="unified_v2", help="Versioned subfolder under results/ (never overwrites v1)")
    args = parser.parse_args()

    if args.benchmark_only and args.heldout_only:
        raise ValueError("Cannot pass both --benchmark-only and --heldout-only")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run this on the configured GPU machine.")

    do_benchmark = not args.heldout_only
    do_heldout = not args.benchmark_only
    if do_benchmark and not BENCHMARK_PATH.exists():
        raise FileNotFoundError(BENCHMARK_PATH)
    if do_heldout and not HELDOUT_PATH.exists():
        raise FileNotFoundError(HELDOUT_PATH)

    if args.base_only:
        print(f"Loading base tokenizer and model: {MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map={"": 0},
        )
        model_label = MODEL_NAME
        model_tag = "base_qwen"
    else:
        if not ADAPTER_DIR.is_dir() or not (ADAPTER_DIR / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"LoRA adapter not found: {ADAPTER_DIR}")
        print(f"Loading tokenizer and adapter template from {ADAPTER_DIR}")
        tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
        print(f"Loading base model: {MODEL_NAME}")
        base = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map={"": 0},
        )
        model = PeftModel.from_pretrained(base, ADAPTER_DIR)
        model_label = f"{MODEL_NAME}+DORA-LoRA"
        model_tag = "lora_qwen"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    tools = build_tools()
    print(f"Loaded {len(tools)} registered tools (training-matched descriptions); mode={model_tag}.")

    warm_response, _ = generate(model, tokenizer, tools, "Create a note titled Test with content Hello.")
    print(f"Warm-up complete (output length {len(warm_response)} characters).")
    torch.cuda.reset_peak_memory_stats()

    if do_benchmark:
        benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        rows = []
        for i, case in enumerate(benchmark["cases"], 1):
            response, latency = generate(model, tokenizer, tools, case["request"])
            row = score_case(
                case["id"],
                case["category"],
                case["request"],
                expected_calls_from_benchmark(case),
                response,
                latency,
                case["expected_action"],
            )
            rows.append(row)
            print(
                f"[benchmark {i}/{len(benchmark['cases'])}] {case['id']} | "
                f"expected={case['expected_action']} | predicted={row['predicted_tools']} | {latency:.2f}s"
            )
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out = PROJECT_ROOT / "results" / args.run_tag / f"{model_tag}_50"
        metrics = summarize(rows, model_label, benchmark.get("dataset_name", "DORA Base Qwen Evaluation"), peak)
        save_results(rows, metrics, out, f"{model_tag}_50")
        print(f"\n=== {model_tag.upper()} ON 50-CASE BENCHMARK ({args.run_tag}) ===")
        print(json.dumps(metrics, indent=2))

    if do_heldout:
        records = [json.loads(line) for line in HELDOUT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = []
        for i, record in enumerate(records, 1):
            user_messages = [m.get("content", "") for m in record.get("messages", []) if m.get("role") == "user"]
            if not user_messages:
                raise ValueError(f"No user message found in held-out record {i}")
            request = "\n".join(user_messages)
            expected = expected_calls_from_training(record)
            response, latency = generate(model, tokenizer, tools, request)
            category = record.get("category", "unknown")
            if expected:
                exp_action = "tool_call"
            elif category == "unsupported":
                exp_action = "unsupported"
            else:
                exp_action = "clarify"
            row = score_case(str(i), category, request, expected, response, latency, exp_action)
            row["group_id"] = record.get("group_id")
            rows.append(row)
            print(
                f"[heldout {i}/{len(records)}] {category} | "
                f"expected={row['expected_tools']} | predicted={row['predicted_tools']} | {latency:.2f}s"
            )
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out = PROJECT_ROOT / "results" / args.run_tag / f"{model_tag}_heldout"
        metrics = summarize(rows, model_label, "DORA held-out test split", peak)
        metrics["category_counts"] = {
            cat: sum(r["category"] == cat for r in rows)
            for cat in sorted({r["category"] for r in rows})
        }
        save_results(rows, metrics, out, f"{model_tag}_heldout")
        print(f"\n=== {model_tag.upper()} ON HELD-OUT TEST SPLIT ({args.run_tag}) ===")
        print(json.dumps(metrics, indent=2))

    print("\nEvaluation complete. Adapter and source datasets were not modified.")


if __name__ == "__main__":
    main()
