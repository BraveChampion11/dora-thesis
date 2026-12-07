#!/usr/bin/env python3
"""DORA QLoRA fine-tuning for Qwen2.5-3B-Instruct.

Reads dora_train.jsonl, dora_validation.jsonl and dora_tools.jsonl only.
The held-out dora_test.jsonl is deliberately never opened.
Assistant-only supervision uses a generation-marked Qwen2.5 chat template.
Run with --preflight-only to validate masks without loading the GPU model.
"""

import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


# ----------------------------- Configuration -----------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dora_config import (
    MODEL_NAME,
    DATA_DIR,
    CHECKPOINT_DIR,
)

OUTPUT_DIR = CHECKPOINT_DIR
BEST_DIR = OUTPUT_DIR / "best_adapter"
SEED = 42
EPOCHS = 3
BATCH_SIZE = 1
GRAD_ACCUM = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_LENGTH = 4096
GRAD_CLIP = 1.0
LOG_EVERY = 25

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

DEVICE = torch.device("cuda")
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
COMPUTE_DTYPE = torch.bfloat16 if BF16 else torch.float16


# ----------------------------- Data utilities -----------------------------

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    if not rows:
        raise ValueError(f"No records found in {path}")
    return rows


def load_splits():
    # Do not add dora_test.jsonl here.
    train = read_jsonl(DATA_DIR / "dora_train.jsonl")
    validation = read_jsonl(DATA_DIR / "dora_validation.jsonl")
    tools = read_jsonl(DATA_DIR / "dora_tools.jsonl")

    if len(train) != 640:
        raise ValueError(f"Expected 640 training records; found {len(train)}")
    if len(validation) != 80:
        raise ValueError(
            f"Expected 80 validation records; found {len(validation)}"
        )
    if len(tools) != 25:
        raise ValueError(f"Expected 25 tool definitions; found {len(tools)}")

    valid_categories = {"tool_call", "multi_tool", "clarification", "unsupported"}
    for split_name, rows in (("train", train), ("validation", validation)):
        for i, row in enumerate(rows):
            if row.get("category") not in valid_categories:
                raise ValueError(f"Unexpected category in {split_name}[{i}]")
            messages = row.get("messages")
            if not isinstance(messages, list) or len(messages) != 2:
                raise ValueError(f"{split_name}[{i}] must contain two messages")
            if messages[0].get("role") != "user":
                raise ValueError(f"{split_name}[{i}] first message must be user")
            if messages[1].get("role") != "assistant":
                raise ValueError(f"{split_name}[{i}] second message must be assistant")

            assistant = messages[1]
            if row["category"] in {"tool_call", "multi_tool"}:
                if not isinstance(assistant.get("tool_calls"), list) or not assistant["tool_calls"]:
                    raise ValueError(f"{split_name}[{i}] is missing tool_calls")
            else:
                if assistant.get("tool_calls"):
                    raise ValueError(f"{split_name}[{i}] should not contain tool_calls")
                if not str(assistant.get("content", "")).strip():
                    raise ValueError(f"{split_name}[{i}] has empty assistant content")

    return train, validation, tools


# ---------------------- Assistant-only tokenized dataset ------------------

class DoraDataset(Dataset):
    def __init__(self, rows, tokenizer, tools, split_name):
        self.examples = []
        for i, row in enumerate(rows):
            try:
                encoded = tokenizer.apply_chat_template(
                    row["messages"],
                    tools=tools,
                    tokenize=True,
                    add_generation_prompt=False,
                    return_dict=True,
                    return_assistant_tokens_mask=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Qwen chat-template serialization failed for "
                    f"{split_name} record {i}: {exc}"
                ) from exc

            ids = encoded.get("input_ids")
            mask = encoded.get("assistant_masks")
            if mask is None:
                mask = encoded.get("assistant_tokens_mask")

            if ids is None or mask is None:
                raise RuntimeError(
                    "Tokenizer did not return assistant_masks. The chat template "
                    "must support assistant generation masks; refusing unsafe training."
                )

            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            if isinstance(mask, torch.Tensor):
                mask = mask.tolist()
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if mask and isinstance(mask[0], list):
                mask = mask[0]

            if len(ids) != len(mask):
                raise RuntimeError(
                    f"Token/mask length mismatch in {split_name}[{i}]"
                )
            if len(ids) > MAX_LENGTH:
                raise ValueError(
                    f"{split_name}[{i}] has {len(ids)} tokens, above MAX_LENGTH "
                    f"{MAX_LENGTH}. Do not silently truncate tool definitions."
                )

            labels = [
                int(token) if int(is_assistant) == 1 else -100
                for token, is_assistant in zip(ids, mask)
            ]
            if all(label == -100 for label in labels):
                raise RuntimeError(
                    f"No assistant tokens selected for loss in {split_name}[{i}]"
                )

            self.examples.append({"input_ids": ids, "labels": labels})

        lengths = [len(x["input_ids"]) for x in self.examples]
        print(
            f"{split_name}: {len(lengths)} examples tokenized; "
            f"min={min(lengths)}, max={max(lengths)} tokens."
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, items):
        width = max(len(x["input_ids"]) for x in items)
        ids, masks, labels = [], [], []
        for item in items:
            pad = width - len(item["input_ids"])
            ids.append(item["input_ids"] + [self.pad_id] * pad)
            masks.append([1] * len(item["input_ids"]) + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }



# ----------------------- Assistant-mask compatibility --------------------

def install_assistant_generation_template(tokenizer):
    """Mark assistant outputs so Transformers can build assistant_masks."""
    template = r"""
{%- if tools %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0]['role'] == 'system' %}
        {{- messages[0]['content'] }}
    {%- else %}
        {{- 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.' }}
    {%- endif %}
    {{- "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n" }}
{%- else %}
    {%- if messages[0]['role'] == 'system' %}
        {{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}
    {%- else %}
        {{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if message.role == "user" or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" and not message.tool_calls %}
        {{- '<|im_start|>assistant\n' }}
        {%- generation %}
            {{- message.content }}
        {%- endgeneration %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {{- '<|im_start|>assistant' }}
        {%- if message.content %}
            {{- '\n' }}
            {%- generation %}
                {{- message.content }}
            {%- endgeneration %}
        {%- endif %}
        {%- for tool_call in message.tool_calls %}
            {%- if tool_call.function is defined %}
                {%- set tool_call = tool_call.function %}
            {%- endif %}
            {%- generation %}
                {{- '\n<tool_call>\n{"name": "' }}
                {{- tool_call.name }}
                {{- '", "arguments": ' }}
                {{- tool_call.arguments | tojson }}
                {{- '}\n</tool_call>' }}
            {%- endgeneration %}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.index0 == 0 or messages[loop.index0 - 1].role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {{- message.content }}
        {{- '\n</tool_response>' }}
        {%- if loop.last or messages[loop.index0 + 1].role != "tool" %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
{%- endif %}
"""
    if not tokenizer.chat_template or "{% generation %}" not in tokenizer.chat_template:
        tokenizer.chat_template = template
        print("Installed assistant-generation-marked Qwen2.5 chat template.")
    else:
        print("Tokenizer already has generation markers; keeping its template.")
    return tokenizer


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=False)
    if tokenizer.chat_template is None:
        raise RuntimeError("Tokenizer has no chat template.")
    install_assistant_generation_template(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise RuntimeError("Tokenizer has neither a pad token nor an EOS token.")
    return tokenizer


def verify_assistant_masks(tokenizer, tools, train_rows, val_rows):
    """Fail before model loading if any training/validation target is unmasked."""
    print("\n========== ASSISTANT-MASK PREFLIGHT ==========")
    category_totals = {}
    for split_name, rows in (("train", train_rows), ("validation", val_rows)):
        for index, row in enumerate(rows):
            try:
                encoded = tokenizer.apply_chat_template(
                    row["messages"], tools=tools, tokenize=True,
                    add_generation_prompt=False, return_dict=True,
                    return_assistant_tokens_mask=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Assistant-mask preflight failed for {split_name}[{index}]: {exc}"
                ) from exc

            ids = encoded.get("input_ids")
            mask = encoded.get("assistant_masks")
            if mask is None:
                mask = encoded.get("assistant_tokens_mask")
            if ids is None or mask is None:
                raise RuntimeError(
                    f"{split_name}[{index}]: tokenizer did not return "
                    "input_ids and assistant_masks."
                )
            if isinstance(ids, torch.Tensor):
                ids = ids.tolist()
            if isinstance(mask, torch.Tensor):
                mask = mask.tolist()
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if mask and isinstance(mask[0], list):
                mask = mask[0]
            if len(ids) != len(mask):
                raise RuntimeError(
                    f"{split_name}[{index}]: token/mask length mismatch."
                )
            supervised = sum(int(value) for value in mask)
            if supervised == 0:
                raise RuntimeError(
                    f"No assistant tokens selected for loss in "
                    f"{split_name}[{index}] ({row.get('category')})."
                )
            if len(ids) > MAX_LENGTH:
                raise ValueError(
                    f"{split_name}[{index}] has {len(ids)} tokens, above "
                    f"MAX_LENGTH={MAX_LENGTH}; refusing silent truncation."
                )
            key = (split_name, row["category"])
            category_totals[key] = category_totals.get(key, 0) + supervised

    for (split_name, category), count in sorted(category_totals.items()):
        print(f"{split_name:10s} | {category:14s} | supervised tokens: {count}")
    print("PASS: every train and validation record has assistant-only targets.")
    print("The held-out test split was not opened.")


# ------------------------------- Model ------------------------------------

def load_model(tokenizer):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected. Training stopped.")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map={"": 0},
        dtype=COMPUTE_DTYPE,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )

    config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model, tokenizer


# ----------------------------- Evaluation ---------------------------------

def to_device(batch):
    return {k: v.to(DEVICE) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    losses = []
    for batch in loader:
        batch = to_device(batch)
        with torch.autocast("cuda", dtype=COMPUTE_DTYPE):
            result = model(**batch)
        if not torch.isfinite(result.loss):
            raise RuntimeError("Non-finite validation loss.")
        losses.append(float(result.loss.item()))
    model.train()
    if not losses:
        raise RuntimeError("Validation loader is empty.")
    return sum(losses) / len(losses)


def save_best(model, tokenizer, epoch, val_loss, history):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    temp_dir = OUTPUT_DIR / "best_adapter_tmp"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    model.save_pretrained(temp_dir)
    tokenizer.save_pretrained(temp_dir)

    if BEST_DIR.exists():
        shutil.rmtree(BEST_DIR)
    temp_dir.rename(BEST_DIR)

    metadata = {
        "base_model": MODEL_NAME,
        "best_epoch": epoch,
        "best_validation_loss": val_loss,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "history": history,
    }
    with (OUTPUT_DIR / "training_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Best adapter saved: {BEST_DIR}")


# -------------------------------- Main -------------------------------------

def main():
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("========== DORA QLoRA TRAINING ==========")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"VRAM: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
    )
    print(f"Compute dtype: {'bfloat16' if BF16 else 'float16'}")
    print("Test split: NOT LOADED")

    train_rows, val_rows, tools = load_splits()
    tokenizer = load_tokenizer()
    verify_assistant_masks(tokenizer, tools, train_rows, val_rows)

    if "--preflight-only" in sys.argv:
        print("\nPreflight complete. QLoRA model was NOT loaded and training was NOT started.")
        return

    model, tokenizer = load_model(tokenizer)

    print("\nTokenizing train split with assistant-only labels...")
    train_ds = DoraDataset(train_rows, tokenizer, tools, "train")
    print("\nTokenizing validation split with assistant-only labels...")
    val_ds = DoraDataset(val_rows, tokenizer, tools, "validation")

    collator = PadCollator(tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collator, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        collate_fn=collator, num_workers=0, pin_memory=True
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters found.")

    optimizer = torch.optim.AdamW(
        trainable, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    updates_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
    total_updates = updates_per_epoch * EPOCHS
    warmup = max(1, int(total_updates * WARMUP_RATIO))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, warmup, total_updates
    )

    print("\n========== TRAINING CONFIGURATION ==========")
    print(f"Train records: {len(train_ds)}")
    print(f"Validation records: {len(val_ds)}")
    print(f"Updates per epoch: {updates_per_epoch}")
    print(f"Total optimizer updates: {total_updates}")
    print(f"Warmup updates: {warmup}")
    print(f"Max sequence length: {MAX_LENGTH}")

    best_val = float("inf")
    history = []
    step = 0
    started = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_train_loss = 0.0

        print(f"\n========== EPOCH {epoch}/{EPOCHS} ==========")
        for batch_idx, batch in enumerate(train_loader, start=1):
            batch = to_device(batch)
            with torch.autocast("cuda", dtype=COMPUTE_DTYPE):
                output = model(**batch)
                loss = output.loss

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch}, batch {batch_idx}"
                )

            total_train_loss += float(loss.detach().item())
            (loss / GRAD_ACCUM).backward()

            update_now = (
                batch_idx % GRAD_ACCUM == 0 or batch_idx == len(train_loader)
            )
            if update_now:
                torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

            if batch_idx % LOG_EVERY == 0 or batch_idx == len(train_loader):
                print(
                    f"Epoch {epoch} | batch {batch_idx}/{len(train_loader)} "
                    f"| loss {loss.item():.4f} | update {step}/{total_updates}"
                )

        train_loss = total_train_loss / len(train_loader)
        val_loss = evaluate(model, val_loader)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "optimizer_steps": step,
        })

        print(f"Epoch {epoch} train loss: {train_loss:.6f}")
        print(f"Epoch {epoch} validation loss: {val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            save_best(model, tokenizer, epoch, best_val, history)
        else:
            print("Validation loss did not improve; keeping previous best.")

        with (OUTPUT_DIR / "epoch_history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        torch.cuda.empty_cache()

    print("\n========== TRAINING FINISHED ==========")
    print(f"Elapsed: {(time.time() - started) / 60:.2f} minutes")
    print(f"Best validation loss: {best_val:.6f}")
    print(f"Adapter directory: {BEST_DIR}")
    print("The held-out test split was not loaded or evaluated.")


if __name__ == "__main__":
    main()
