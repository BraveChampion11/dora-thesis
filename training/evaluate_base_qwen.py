#replace the single-request test with a five-scenario evaluation script.

import csv
import json
import time
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# --------------------------------------------------
# 1. Load model
# --------------------------------------------------

print("Loading Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

# --------------------------------------------------
# 2. Define tools
# --------------------------------------------------

tools = [
    {
        "type": "function",
        "function": {
            "name": "create_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"}
                },
                "required": ["title", "date", "time"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": "Create a reminder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "date": {"type": "string"},
                    "time": {"type": "string"}
                },
                "required": ["task", "date", "time"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_note",
            "description": "Create a note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["title", "content"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": "Create a task.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"]
                    }
                },
                "required": ["title", "priority"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search for files by filename.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"}
                },
                "required": ["query"]
            }
        }
    }
]

# --------------------------------------------------
# 3. Evaluation scenarios
# --------------------------------------------------

test_cases = [
    {
        "id": 1,
        "request": "Schedule a meeting with Ahmed on December 10, 2026, at 3 PM.",
        "expected_tool": "create_event",
        "expected_args": {
            "title": "Meeting with Ahmed",
            "date": "2026-12-10",
            "time": "15:00"
        }
    },
    {
        "id": 2,
        "request": "Remind me on December 5, 2026, at 9 AM to submit my assignment.",
        "expected_tool": "create_reminder",
        "expected_args": {
            "task": "Submit my assignment",
            "date": "2026-12-05",
            "time": "09:00"
        }
    },
    {
        "id": 3,
        "request": "Create a note titled Research Ideas with content about on-device AI.",
        "expected_tool": "create_note",
        "expected_args": {
            "title": "Research Ideas",
            "content": "On-device AI"
        }
    },
    {
        "id": 4,
        "request": "Add a high-priority task to finish my thesis proposal.",
        "expected_tool": "create_task",
        "expected_args": {
            "title": "Finish my thesis proposal",
            "priority": "high"
        }
    },
    {
        "id": 5,
        "request": "Find files containing the word thesis.",
        "expected_tool": "search_files",
        "expected_args": {
            "query": "thesis"
        }
    }
]

# --------------------------------------------------
# 4. Helper: extract tool call
# --------------------------------------------------

def extract_tool_call(response):

    try:
        start = response.find("<tool_call>")
        end = response.find("</tool_call>")

        if start == -1 or end == -1:
            return None

        json_text = response[
            start + len("<tool_call>"):end
        ].strip()

        return json.loads(json_text)

    except (json.JSONDecodeError, ValueError):
        return None


# --------------------------------------------------
# 5. Run evaluation
# --------------------------------------------------

system_message = (
    "You are a personal productivity assistant. "
    "Use the available tools to perform user requests. "
    "Extract arguments accurately. "
    "Do not invent missing information."
)

results = []

# Warm-up run: excluded from measurements
warmup_messages = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": "Create a note titled Test with content Hello."}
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
        max_new_tokens=150,
        do_sample=False
    )

torch.cuda.synchronize()

for case in test_cases:

    messages = [
        {"role": "system", "content": system_message},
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

    torch.cuda.synchronize()
    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False
        )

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
        tool_call.get("name") if tool_call else None
    )

    predicted_args = (
        tool_call.get("arguments", {}) if tool_call else {}
    )

    tool_correct = (
        predicted_tool == case["expected_tool"]
    )

    arguments_correct = (
        tool_correct
        and predicted_args == case["expected_args"]
    )

    results.append({
        "id": case["id"],
        "request": case["request"],
        "expected_tool": case["expected_tool"],
        "predicted_tool": predicted_tool,
        "expected_args": json.dumps(case["expected_args"]),
        "predicted_args": json.dumps(predicted_args),
        "tool_correct": tool_correct,
        "arguments_correct": arguments_correct,
        "latency_seconds": round(latency, 4),
        "raw_output": response
    })

    print(f"\nTest {case['id']}: {case['request']}")
    print("Predicted tool:", predicted_tool)
    print("Predicted arguments:", predicted_args)
    print("Tool correct:", tool_correct)
    print("Arguments correct:", arguments_correct)
    print(f"Latency: {latency:.4f} seconds")

# --------------------------------------------------
# 6. Calculate metrics
# --------------------------------------------------

total = len(results)

tool_accuracy = sum(
    r["tool_correct"] for r in results
) / total * 100

argument_accuracy = sum(
    r["arguments_correct"] for r in results
) / total * 100

average_latency = sum(
    r["latency_seconds"] for r in results
) / total

peak_memory = torch.cuda.max_memory_allocated() / 1024**3

print("\n========== EVALUATION SUMMARY ==========")
print(f"Total tests: {total}")
print(f"Tool selection accuracy: {tool_accuracy:.2f}%")
print(f"Exact argument accuracy: {argument_accuracy:.2f}%")
print(f"Average generation latency: {average_latency:.4f} seconds")
print(f"Peak allocated GPU memory: {peak_memory:.2f} GB")

# --------------------------------------------------
# 7. Save CSV
# --------------------------------------------------

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "base_qwen_evaluation.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to: {csv_path}")
