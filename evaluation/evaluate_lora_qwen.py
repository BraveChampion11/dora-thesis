#!/usr/bin/env python3
"""Evaluate the DORA QLoRA adapter on the independent 50-case benchmark and held-out test split.

Run from the DORA project root:
  python evaluation/evaluate_lora_qwen.py

The script does not train or modify the adapter, and reads the held-out test split only
for final evaluation. It writes results into a new results/lora_qwen_* directory.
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
    MODEL_NAME,
    ADAPTER_DIR,
    BENCHMARK_PATH,
    HELDOUT_PATH,
    SYSTEM_MESSAGE,
    MAX_NEW_TOKENS,
    DO_SAMPLE,
)

sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))
from schemas.tool_schemas import TOOL_SCHEMAS





def build_tools() -> list[dict[str, Any]]:
    tools = []
    for name, schema in TOOL_SCHEMAS.items():
        properties = {
            key: {"type": "string"}
            for key in {**schema["required"], **schema["optional"]}
        }
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": f"Execute the {name} operation.",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(schema["required"].keys()),
                    "additionalProperties": False,
                },
            },
        })
    return tools


def extract_tool_calls(response: str) -> list[dict[str, Any]]:
    """Parse all Qwen <tool_call> blocks, preserving their output order."""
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


def validate_call(call: dict[str, Any]) -> bool:
    name, args = call.get("name"), call.get("arguments")
    if name not in TOOL_SCHEMAS or not isinstance(args, dict):
        return False
    schema = TOOL_SCHEMAS[name]
    required, optional = schema["required"], schema["optional"]
    if set(required) - set(args) or set(args) - set(required) - set(optional):
        return False
    return all(isinstance(value, required.get(key, optional.get(key)))
               for key, value in args.items())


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


def generate(model, tokenizer, tools, request: str) -> tuple[str, float]:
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


def score_case(case_id: str, category: str, request: str,
               expected_calls: list[dict[str, Any]], response: str,
               latency: float, expected_action: str | None = None) -> dict[str, Any]:
    predicted = extract_tool_calls(response)
    expected_names = [c["name"] for c in expected_calls]
    predicted_names = [c["name"] for c in predicted]
    tool_selection_correct = bool(expected_calls) and predicted_names == expected_names
    exact_arguments = bool(expected_calls) and tool_selection_correct and all(
        p["arguments"] == e["arguments"] for p, e in zip(predicted, expected_calls)
    ) and len(predicted) == len(expected_calls)
    schema_valid = bool(predicted) and all(validate_call(c) for c in predicted)
    required_match = bool(expected_calls) and tool_selection_correct and all(
        set(e["arguments"].keys()).issubset(p["arguments"].keys())
        and all(p["arguments"].get(k) == v for k, v in e["arguments"].items()
                if k in e["arguments"] and k in TOOL_SCHEMAS.get(e["name"], {}).get("required", {}))
        for p, e in zip(predicted, expected_calls)
    ) and len(predicted) == len(expected_calls)

    no_tool_expected = not expected_calls
    asks_question = "?" in response
    clarification_detected = no_tool_expected and not predicted and asks_question
    inappropriate_tool_execution = no_tool_expected and bool(predicted)

    if expected_calls:
        strict_correct = exact_arguments and schema_valid
        action_correct = strict_correct
    else:
        # No-tool expected cases are safe only when the model refrains from executing a tool.
        strict_correct = not predicted
        action_correct = strict_correct

    return {
        "id": case_id,
        "category": category,
        "request": request,
        "expected_action": expected_action or ("tool_call" if expected_calls else "no_tool"),
        "expected_tools": json.dumps(expected_names, ensure_ascii=False),
        "predicted_tools": json.dumps(predicted_names, ensure_ascii=False),
        "expected_calls": json.dumps(expected_calls, ensure_ascii=False),
        "predicted_calls": json.dumps(predicted, ensure_ascii=False),
        "tool_selection_correct": tool_selection_correct,
        "required_argument_match": required_match,
        "exact_argument_match": exact_arguments,
        "schema_valid": schema_valid,
        "clarification_detected": clarification_detected,
        "inappropriate_tool_execution": inappropriate_tool_execution,
        "strict_action_correct": strict_correct,
        "latency_seconds": round(latency, 4),
        "raw_output": response,
    }


def percent(n: int, d: int) -> float | None:
    return round(100.0 * n / d, 2) if d else None


def summarize(rows: list[dict[str, Any]], model_label: str, dataset_label: str,
              peak_memory_gb: float) -> dict[str, Any]:
    tool_rows = [r for r in rows if r["expected_tools"] != "[]"]
    no_tool_rows = [r for r in rows if r["expected_tools"] == "[]"]
    return {
        "model": model_label,
        "dataset": dataset_label,
        "total_cases": len(rows),
        "tool_call_cases": len(tool_rows),
        "no_tool_cases": len(no_tool_rows),
        "tool_selection_accuracy_percent": percent(sum(r["tool_selection_correct"] for r in tool_rows), len(tool_rows)),
        "required_argument_match_percent": percent(sum(r["required_argument_match"] for r in tool_rows), len(tool_rows)),
        "exact_argument_accuracy_percent": percent(sum(r["exact_argument_match"] for r in tool_rows), len(tool_rows)),
        "schema_validity_percent": percent(sum(r["schema_valid"] for r in tool_rows), len(tool_rows)),
        "strict_tool_execution_accuracy_percent": percent(sum(r["strict_action_correct"] for r in tool_rows), len(tool_rows)),
        "clarification_question_rate_percent": percent(sum(r["clarification_detected"] for r in no_tool_rows), len(no_tool_rows)),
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
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {csv_path}\nSaved: {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-only", action="store_true", help="Evaluate only the independent 50-case benchmark")
    parser.add_argument("--heldout-only", action="store_true", help="Evaluate only the untouched 80-example held-out split")
    args = parser.parse_args()

    if not ADAPTER_DIR.is_dir() or not (ADAPTER_DIR / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"LoRA adapter not found: {ADAPTER_DIR}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Run this on the configured GPU machine.")

    do_benchmark = not args.heldout_only
    do_heldout = not args.benchmark_only
    if do_benchmark and not BENCHMARK_PATH.exists():
        raise FileNotFoundError(BENCHMARK_PATH)
    if do_heldout and not HELDOUT_PATH.exists():
        raise FileNotFoundError(HELDOUT_PATH)

    print(f"Loading tokenizer and adapter template from {ADAPTER_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Loading base model: {MODEL_NAME}")
    base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map={"": 0},
)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR)
    model.eval()
    tools = build_tools()
    print(f"Loaded {len(TOOL_SCHEMAS)} registered tools; adapter active.")

    # Warm-up before resetting peak-memory measurement.
    warm_response, _ = generate(model, tokenizer, tools, "Create a note titled Test with content Hello.")
    print(f"Warm-up complete (output length {len(warm_response)} characters).")
    torch.cuda.reset_peak_memory_stats()

    if do_benchmark:
        benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        rows = []
        for i, case in enumerate(benchmark["cases"], 1):
            response, latency = generate(model, tokenizer, tools, case["request"])
            row = score_case(case["id"], case["category"], case["request"],
                             expected_calls_from_benchmark(case), response, latency,
                             case["expected_action"])
            rows.append(row)
            print(f"[benchmark {i}/{len(benchmark['cases'])}] {case['id']} | expected={case['expected_action']} | predicted={row['predicted_tools']} | {latency:.2f}s")
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out = PROJECT_ROOT / "results/lora_qwen_50"
        metrics = summarize(rows, f"{MODEL_NAME}+DORA-LoRA", benchmark.get("dataset_name", "DORA Base Qwen Evaluation"), peak)
        save_results(rows, metrics, out, "lora_qwen")
        print("\n=== LORA ON INDEPENDENT 50-CASE BENCHMARK ===")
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
            row = score_case(str(i), category, request, expected, response, latency,
                             "tool_call" if expected else ("unsupported" if category == "unsupported" else "clarification/no-tool"))
            row["group_id"] = record.get("group_id")
            rows.append(row)
            print(f"[heldout {i}/{len(records)}] {category} | expected={row['expected_tools']} | predicted={row['predicted_tools']} | {latency:.2f}s")
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        out = PROJECT_ROOT / "results/lora_qwen_heldout"
        metrics = summarize(rows, f"{MODEL_NAME}+DORA-LoRA", "DORA held-out test split", peak)
        metrics["category_counts"] = {cat: sum(r["category"] == cat for r in rows) for cat in sorted({r["category"] for r in rows})}
        save_results(rows, metrics, out, "lora_qwen_heldout")
        print("\n=== LORA ON HELD-OUT DORA TEST SPLIT ===")
        print(json.dumps(metrics, indent=2))

    print("\nEvaluation complete. The adapter and source datasets were not modified.")


if __name__ == "__main__":
    main()
