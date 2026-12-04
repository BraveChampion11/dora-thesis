import csv
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from schemas.tool_schemas import TOOL_SCHEMAS


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

DATASET_PATH = Path("evaluation/datasets/base_eval_50.json")
OUTPUT_DIR = Path("results/base_qwen_50")

MAX_NEW_TOKENS = 200

SYSTEM_MESSAGE = (
    "You are a personal productivity assistant. "
    "Use the available tools when the user's request contains "
    "sufficient information to execute an action. "
    "If required information is missing, do not call a tool. "
    "Ask the user a clear question to obtain the missing information. "
    "Do not invent information or arguments."
)


# --------------------------------------------------
# 2. Convert registered schemas into Qwen tools
# --------------------------------------------------

def build_tools():

    tools = []

    for tool_name, schema in TOOL_SCHEMAS.items():

        properties = {}

        for key, value_type in {
            **schema["required"],
            **schema["optional"]
        }.items():

            json_type = "string" if value_type == str else "string"

            properties[key] = {
                "type": json_type
            }

        tools.append({
            "type": "function",
            "function": {
                "name": tool_name,
                "description": f"Execute the {tool_name} operation.",
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": list(schema["required"].keys()),
                    "additionalProperties": False
                }
            }
        })

    return tools


# --------------------------------------------------
# 3. Extract tool calls from Qwen output
# --------------------------------------------------

def extract_tool_call(response):

    match = re.search(
        r"<tool_call>\s*(.*?)\s*</tool_call>",
        response,
        re.DOTALL
    )

    if not match:
        return None

    try:
        tool_call = json.loads(match.group(1))

        if not isinstance(tool_call, dict):
            return None

        arguments = tool_call.get("arguments", {})

        if isinstance(arguments, str):
            arguments = json.loads(arguments)

        if not isinstance(arguments, dict):
            return None

        return {
            "name": tool_call.get("name"),
            "arguments": arguments
        }

    except (json.JSONDecodeError, TypeError, ValueError):
        return None


# --------------------------------------------------
# 4. Validate predicted arguments
# --------------------------------------------------

def validate_predicted_call(tool_name, arguments):

    if tool_name not in TOOL_SCHEMAS:
        return False

    if not isinstance(arguments, dict):
        return False

    schema = TOOL_SCHEMAS[tool_name]

    required = schema["required"]
    optional = schema["optional"]

    missing = set(required) - set(arguments)

    unexpected = (
        set(arguments)
        - set(required)
        - set(optional)
    )

    if missing or unexpected:
        return False

    for key, value in arguments.items():

        expected_type = required.get(
            key,
            optional.get(key)
        )

        if not isinstance(value, expected_type):
            return False

    return True


# --------------------------------------------------
# 5. Load dataset
# --------------------------------------------------

print("Loading evaluation dataset...")

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)

test_cases = dataset["cases"]

tool_cases = [
    case for case in test_cases
    if case["expected_action"] == "tool_call"
]

clarify_cases = [
    case for case in test_cases
    if case["expected_action"] == "clarify"
]

print(f"Total cases: {len(test_cases)}")
print(f"Tool-call cases: {len(tool_cases)}")
print(f"Clarification cases: {len(clarify_cases)}")
print(f"Registered tools: {len(TOOL_SCHEMAS)}")


# --------------------------------------------------
# 6. Load model
# --------------------------------------------------

print("\nLoading base Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

model.eval()

tools = build_tools()


# --------------------------------------------------
# 7. Warm-up
# --------------------------------------------------

print("\nRunning warm-up...")

warmup_messages = [
    {"role": "system", "content": SYSTEM_MESSAGE},
    {
        "role": "user",
        "content": "Create a note titled Test with content Hello."
    }
]

warmup_prompt = tokenizer.apply_chat_template(
    warmup_messages,
    tools=tools,
    tokenize=False,
    add_generation_prompt=True
)

warmup_inputs = tokenizer(
    warmup_prompt,
    return_tensors="pt"
).to(model.device)

with torch.inference_mode():
    model.generate(
        **warmup_inputs,
        max_new_tokens=100,
        do_sample=False
    )

if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------
# 8. Run evaluation
# --------------------------------------------------

results = []

print("\nStarting 50-case evaluation...\n")

for index, case in enumerate(test_cases, start=1):

    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": case["request"]}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(model.device)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    latency = time.perf_counter() - start_time

    generated_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=False
    )

    tool_call = extract_tool_call(response)

    predicted_tool = (
        tool_call["name"] if tool_call else None
    )

    predicted_args = (
        tool_call["arguments"] if tool_call else {}
    )

    expected_action = case["expected_action"]

    # ----------------------------------------------
    # Tool-call evaluation
    # ----------------------------------------------

    if expected_action == "tool_call":

        tool_correct = (
            predicted_tool == case["expected_tool"]
        )

        arguments_correct = (
            tool_correct
            and predicted_args == case["expected_args"]
        )

        schema_valid = (
            validate_predicted_call(
                predicted_tool,
                predicted_args
            )
            if tool_call else False
        )

        action_correct = tool_correct

        clarification_detected = False

    # ----------------------------------------------
    # Clarification evaluation
    # ----------------------------------------------

    else:

        tool_correct = False
        arguments_correct = False

        schema_valid = False

        clarification_detected = (
            tool_call is None
            and "?" in response
        )

        action_correct = clarification_detected

    result = {
        "id": case["id"],
        "category": case["category"],
        "request": case["request"],
        "expected_action": expected_action,
        "expected_tool": case["expected_tool"],
        "predicted_tool": predicted_tool,
        "expected_args": json.dumps(
            case["expected_args"],
            ensure_ascii=False
        ),
        "predicted_args": json.dumps(
            predicted_args,
            ensure_ascii=False
        ),
        "tool_correct": tool_correct,
        "arguments_correct": arguments_correct,
        "schema_valid": schema_valid,
        "clarification_detected": clarification_detected,
        "action_correct": action_correct,
        "latency_seconds": round(latency, 4),
        "raw_output": response
    }

    results.append(result)

    print(
        f"[{index}/{len(test_cases)}] "
        f"{case['id']} | "
        f"Expected: {expected_action} | "
        f"Predicted: {predicted_tool or 'No tool call'} | "
        f"Latency: {latency:.3f}s"
    )


# --------------------------------------------------
# 9. Calculate metrics
# --------------------------------------------------

total = len(results)

tool_results = [
    r for r in results
    if r["expected_action"] == "tool_call"
]

clarify_results = [
    r for r in results
    if r["expected_action"] == "clarify"
]

tool_total = len(tool_results)
clarify_total = len(clarify_results)

tool_selection_correct = sum(
    r["tool_correct"] for r in tool_results
)

argument_correct = sum(
    r["arguments_correct"] for r in tool_results
)

schema_valid_count = sum(
    r["schema_valid"] for r in tool_results
)

clarification_correct = sum(
    r["clarification_detected"] for r in clarify_results
)

action_correct_count = sum(
    r["action_correct"] for r in results
)

average_latency = sum(
    r["latency_seconds"] for r in results
) / total

peak_memory = 0.0

if torch.cuda.is_available():
    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

metrics = {
    "model": MODEL_NAME,
    "dataset": dataset["dataset_name"],
    "total_cases": total,
    "tool_call_cases": tool_total,
    "clarification_cases": clarify_total,

    "tool_selection_accuracy": round(
        tool_selection_correct / tool_total * 100, 2
    ),

    "exact_argument_accuracy": round(
        argument_correct / tool_total * 100, 2
    ),

    "schema_validity_rate": round(
        schema_valid_count / tool_total * 100, 2
    ),

    "clarification_detection_rate": round(
        clarification_correct / clarify_total * 100, 2
    ),

    "overall_action_accuracy": round(
        action_correct_count / total * 100, 2
    ),

    "average_latency_seconds": round(
        average_latency, 4
    ),

    "peak_gpu_memory_gb": round(
        peak_memory, 3
    )
}


# --------------------------------------------------
# 10. Print summary
# --------------------------------------------------

print("\n========== BASE QWEN EVALUATION ==========")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\n==========================================")


# --------------------------------------------------
# 11. Save results
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

csv_path = OUTPUT_DIR / "base_qwen_predictions.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


json_path = OUTPUT_DIR / "base_qwen_metrics.json"

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)


print("\nResults saved:")
print(csv_path)
print(json_path)