#reate a small test for Qwen2.5-3B-Instruct native function calling, without LoRA or a backend.This tests Qwen2.5-3B-Instruct's native function-calling ability. It does not use LoRA, FastAPI, or SQLite yet.

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# 1. Load model
print("Loading Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

# 2. Define available tools
tools = [
    {
        "type": "function",
        "function": {
            "name": "create_event",
            "description": "Create a calendar event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title of the event."
                    },
                    "date": {
                        "type": "string",
                        "description": "Event date in YYYY-MM-DD format."
                    },
                    "time": {
                        "type": "string",
                        "description": "Event time in HH:MM format."
                    }
                },
                "required": ["title", "date", "time"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": "Create a reminder for the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "What the user needs to remember."
                    },
                    "date": {
                        "type": "string",
                        "description": "Reminder date in YYYY-MM-DD format."
                    },
                    "time": {
                        "type": "string",
                        "description": "Reminder time in HH:MM format."
                    }
                },
                "required": ["task", "date", "time"]
            }
        }
    }
]

# 3. User request
messages = [
    {
        "role": "system",
        "content": (
            "You are a personal productivity assistant. "
            "Use the available tools when the user requests an action. "
            "Do not invent missing dates or times. "
            "If required information is missing, ask the user."
        )
    },
    {
        "role": "user",
        "content": "Schedule a meeting with Ahmed tomorrow at 3 PM."
    }
]

# 4. Apply Qwen chat template with tools
prompt = tokenizer.apply_chat_template(
    messages,
    tools=tools,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# 5. Generate response
print("\nGenerating tool call...\n")

# 5. Generate response and measure inference time

import time

torch.cuda.synchronize()
start_time = time.perf_counter()

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False
    )

torch.cuda.synchronize()
end_time = time.perf_counter()

generation_time = end_time - start_time

print(f"\nGeneration time: {generation_time:.3f} seconds")

# 6. Decode only newly generated tokens
generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=False
)

print("MODEL OUTPUT:")
print(response)

print("\nGPU MEMORY:")
print(f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB")
