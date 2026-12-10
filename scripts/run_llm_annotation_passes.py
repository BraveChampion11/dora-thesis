#!/usr/bin/env python3
"""Run local non-Qwen LLM annotation pass (Pass 1: Phi-3.5-mini-instruct, Pass 2: Mistral-7B-Instruct-v0.3).

Strictly derives labels from raw query text + DORA_ANNOTATION_POLICY prompt only.
Never passes CLINC original_label, seed labels, MiniLM router outputs, or Qwen outputs.
Persists smoke and full-run outputs separately, supports safe resume without duplicating
or overwriting completed items, records per-item latency, and saves pass config + shuffle order.
"""

import argparse
import hashlib
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RB_DIR = PROJECT_ROOT / "evaluation" / "router_benchmark"

PASS_CONFIGS = {
    1: {
        "pass_id": "pass_1",
        "model_name": "microsoft/Phi-3.5-mini-instruct",
        "model_revision": "2fe192450127",
        "model_family": "Phi-3",
        "quantization": "float16",
        "use_4bit": False,
        "prompt_file": "evaluation/router_benchmark/prompts/pass1_phi35_v4.txt",
        "prompt_version": "pass1_phi35_v4",
        "shuffle_seed": 101,
        "output_file": "llm_pass1_phi35_v4.jsonl",
        "smoke_file": "smoke_pass1_phi35_v4.jsonl",
        "config_file": "llm_pass1_config_v4.json",
    },
    2: {
        "pass_id": "pass_2",
        "model_name": "mistralai/Mistral-7B-Instruct-v0.3",
        "model_revision": "c170c708c41d",
        "model_family": "Mistral",
        "quantization": "4bit-nf4",
        "use_4bit": True,
        "prompt_file": "evaluation/router_benchmark/prompts/pass2_mistral7b_v4.txt",
        "prompt_version": "pass2_mistral7b_v4",
        "shuffle_seed": 202,
        "output_file": "llm_pass2_mistral7b_v4.jsonl",
        "smoke_file": "smoke_pass2_mistral7b_v4.jsonl",
        "config_file": "llm_pass2_config_v4.json",
    },
}

VALID_LABELS = {"DIRECT", "CONDITIONAL", "DECOMPOSE"}
VALID_REASONS = {"missing_info", "ambiguous", "unsupported_capability", "non_action_or_query"}

INPUT_SPLITS = [
    ("clinc150", "validation", RB_DIR / "clinc_validation_clean_v2.jsonl"),
    ("clinc150", "test", RB_DIR / "clinc_test_clean_v2.jsonl"),
    ("constructed_in_domain", "validation", RB_DIR / "in_domain_validation_v2.jsonl"),
    ("constructed_in_domain", "test", RB_DIR / "in_domain_test_v2.jsonl"),
]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_all_items() -> list[dict]:
    items = []
    for source_name, split_name, path in INPUT_SPLITS:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            items.append({
                "example_id": r["example_id"],
                "text": r["text"],
                "source": r.get("source", source_name),
                "source_split": r.get("source_split", split_name),
                "original_label": r.get("original_label"),
                "is_trap": r.get("is_trap", False),
            })
    return items


def parse_json_response(raw_text: str) -> tuple[dict | None, str]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    candidates = [cleaned]
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        candidates.append(m.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, "ok"
        except json.JSONDecodeError:
            continue
    return None, "json_parse_failed"


def normalize_output(parsed: dict | None, parse_status: str) -> dict:
    if parsed is None:
        return {
            "label": "INVALID",
            "conditional_reason": None,
            "tool_name": None,
            "component_actions": None,
            "confidence": 0.0,
            "rationale": "",
            "parse_status": parse_status,
        }

    label = str(parsed.get("label", "")).strip().upper()
    if label not in VALID_LABELS:
        label = "INVALID"
        parse_status = "invalid_label"

    reason = parsed.get("conditional_reason")
    if isinstance(reason, str):
        reason = reason.strip().lower()
        if reason in ("null", "none", ""):
            reason = None
    if label == "CONDITIONAL" and reason not in VALID_REASONS:
        reason = "ambiguous" if reason is None else reason
    if label in ("DIRECT", "DECOMPOSE"):
        reason = None

    tool_name = parsed.get("tool_name")
    if isinstance(tool_name, str):
        tool_name = tool_name.strip()
        if tool_name.lower() in ("null", "none", ""):
            tool_name = None
    if label != "DIRECT":
        tool_name = None

    comp = parsed.get("component_actions")
    if isinstance(comp, list):
        comp = "; ".join(str(x) for x in comp)
    elif isinstance(comp, str) and comp.strip().lower() in ("null", "none", ""):
        comp = None
    if label != "DECOMPOSE":
        comp = None

    try:
        conf = float(parsed.get("confidence", 0.0))
        conf = max(0.0, min(1.0, conf))
    except (TypeError, ValueError):
        conf = 0.0

    rationale = str(parsed.get("rationale", "") or "").strip()
    return {
        "label": label,
        "conditional_reason": reason,
        "tool_name": tool_name,
        "component_actions": comp,
        "confidence": round(conf, 4),
        "rationale": rationale,
        "parse_status": parse_status,
    }


def load_model_and_tokenizer(cfg: dict):
    model_id = cfg["model_name"]
    rev = cfg["model_revision"]
    print(f"Loading {model_id}@{rev} ({cfg['quantization']})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=rev, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if cfg["use_4bit"]:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=rev,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            dtype=torch.float16,
            trust_remote_code=False,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=rev,
            dtype=torch.float16,
            device_map={"": 0},
            trust_remote_code=False,
        )
    model.eval()
    return model, tokenizer


def run_pass(
    pass_num: int,
    limit: int | None = None,
    smoke: bool = False,
    batch_size: int = 8,
    resume: bool = False,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for local LLM annotation passes.")

    cfg = PASS_CONFIGS[pass_num]
    prompt_path = PROJECT_ROOT / cfg["prompt_file"]
    prompt_template = prompt_path.read_text(encoding="utf-8")
    prompt_sha256 = sha256_text(prompt_template)

    items = load_all_items()
    rng = random.Random(cfg["shuffle_seed"])
    rng.shuffle(items)

    # For smoke tests, sample diverse validation items (1 dora_rt_val_dir, 1 clinc_validation, 1 dora_rt_val_dec)
    if smoke and limit is not None:
        val_items = [it for it in items if it["source_split"] == "validation"]
        selected = []
        for target_pref in ("dora_rt_val_dir", "clinc_validation", "dora_rt_val_dec", "dora_rt_val_con"):
            for it in val_items:
                if it["example_id"].startswith(target_pref) and it not in selected:
                    selected.append(it)
                    break
            if len(selected) == limit:
                break
        if len(selected) < limit:
            for it in val_items:
                if it not in selected:
                    selected.append(it)
                if len(selected) == limit:
                    break
        items = selected
    elif limit is not None:
        items = items[:limit]

    out_path = RB_DIR / (cfg["smoke_file"] if smoke else cfg["output_file"])
    config_path = RB_DIR / (f"_smoke_{cfg['config_file']}" if smoke else cfg["config_file"])

    # Save config & exact shuffled item ID order
    run_meta = {
        "pass_id": cfg["pass_id"],
        "smoke": smoke,
        "model_name": cfg["model_name"],
        "model_revision": cfg["model_revision"],
        "model_family": cfg["model_family"],
        "quantization": cfg["quantization"],
        "temperature": 0.0,
        "do_sample": False,
        "max_new_tokens": 140,
        "batch_size": batch_size,
        "prompt_file": cfg["prompt_file"],
        "prompt_version": cfg["prompt_version"],
        "prompt_sha256": prompt_sha256,
        "shuffle_seed": cfg["shuffle_seed"],
        "total_items": len(items),
        "shuffled_example_ids": [it["example_id"] for it in items],
        "output_file": str(out_path.relative_to(PROJECT_ROOT)),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    config_path.write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    existing_map: dict[str, dict] = {}
    if resume and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_map[r["example_id"]] = r
        print(f"Resuming {cfg['pass_id']} from {out_path}: {len(existing_map)} already saved.", flush=True)
    elif out_path.exists() and not smoke:
        raise FileExistsError(
            f"{out_path} already exists. Pass --resume to continue or use a new versioned filename."
        )

    pending_items = [
        (order_idx, it)
        for order_idx, it in enumerate(items, start=1)
        if it["example_id"] not in existing_map
    ]
    results = [existing_map[it["example_id"]] for it in items if it["example_id"] in existing_map]

    if not pending_items:
        print(f"All {len(items)} items already completed in {out_path}.", flush=True)
        return

    model, tokenizer = load_model_and_tokenizer(cfg)
    # Warm-up 1 short call before timing
    warm_msg = tokenizer.apply_chat_template([{"role": "user", "content": "Reply with {\"ok\": true}."}], tokenize=False, add_generation_prompt=True)
    warm_in = tokenizer(warm_msg, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        model.generate(**warm_in, max_new_tokens=10, do_sample=False, pad_token_id=tokenizer.pad_token_id)

    t_start = time.perf_counter()
    for b_start in range(0, len(pending_items), batch_size):
        batch_pairs = pending_items[b_start : b_start + batch_size]
        formatted_prompts = []
        for _, item in batch_pairs:
            prompt_text = prompt_template.replace("{query}", item["text"])
            messages = [{"role": "user", "content": prompt_text}]
            formatted_prompts.append(
                tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            )
        inputs = tokenizer(formatted_prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_width = inputs["input_ids"].shape[1]

        torch.cuda.synchronize()
        b_t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        batch_elapsed = time.perf_counter() - b_t0
        per_item_latency = round(batch_elapsed / len(batch_pairs), 4)

        now_utc = datetime.now(timezone.utc).isoformat()
        new_records = []
        for offset, (order_idx, item) in enumerate(batch_pairs):
            gen_ids = out_ids[offset, prompt_width:]
            raw_resp = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            parsed, parse_status = parse_json_response(raw_resp)
            norm = normalize_output(parsed, parse_status)

            record = {
                "example_id": item["example_id"],
                "query": item["text"],
                "source": item["source"],
                "source_split": item["source_split"],
                "original_label": item["original_label"],
                "is_trap": item["is_trap"],
                "label": norm["label"],
                "conditional_reason": norm["conditional_reason"],
                "tool_name": norm["tool_name"],
                "component_actions": norm["component_actions"],
                "rationale": norm["rationale"],
                "confidence": norm["confidence"],
                "latency_seconds": per_item_latency,
                "batch_size": len(batch_pairs),
                "model_name": cfg["model_name"],
                "model_version": cfg["model_revision"],
                "model_family": cfg["model_family"],
                "quantization": cfg["quantization"],
                "temperature": 0.0,
                "prompt_file": cfg["prompt_file"],
                "prompt_version": cfg["prompt_version"],
                "prompt_sha256": prompt_sha256,
                "pass_id": cfg["pass_id"],
                "shuffle_seed": cfg["shuffle_seed"],
                "pass_order_index": order_idx,
                "annotated_at_utc": now_utc,
                "review_status": "pass_raw",
                "parse_status": norm["parse_status"],
                "raw_response": raw_resp,
                "provenance": {
                    "annotator_type": "local_open_weight_llm",
                    "model_name": cfg["model_name"],
                    "model_revision": cfg["model_revision"],
                    "prompt_version": cfg["prompt_version"],
                    "prompt_file": cfg["prompt_file"],
                    "prompt_sha256": prompt_sha256,
                    "temperature": 0.0,
                    "pass_id": cfg["pass_id"],
                    "shuffle_seed": cfg["shuffle_seed"],
                    "policy_reference": "training/datasets/DORA_ANNOTATION_POLICY.md",
                    "derived_from_router_or_qwen": False,
                },
            }
            new_records.append(record)
            results.append(record)

        # Append incrementally so nothing is lost on interruption and no duplicates occur
        mode = "a" if (out_path.exists() and (resume or b_start > 0)) else "w"
        with out_path.open(mode, encoding="utf-8") as f:
            for r in new_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        done_n = len(results)
        if done_n % 32 == 0 or b_start + batch_size >= len(pending_items):
            elapsed = time.perf_counter() - t_start
            parse_ok = sum(r["parse_status"] == "ok" for r in results)
            print(
                f"[{cfg['pass_id']}] {done_n}/{len(items)} | parse_ok={parse_ok}/{done_n} "
                f"| elapsed={elapsed:.1f}s | last_item_lat={per_item_latency:.2f}s",
                flush=True,
            )

    if smoke:
        print("\n=== SMOKE OUTPUT SAVED ===", out_path)
        for r in results:
            print(json.dumps({
                "example_id": r["example_id"],
                "query": r["query"],
                "label": r["label"],
                "conditional_reason": r["conditional_reason"],
                "tool_name": r["tool_name"],
                "confidence": r["confidence"],
                "latency_seconds": r["latency_seconds"],
                "parse_status": r["parse_status"],
                "rationale": r["rationale"],
            }, ensure_ascii=False))
    else:
        print(f"Completed {len(results)} records -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pass-id", type=int, choices=[1, 2], required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_pass(
        args.pass_id,
        limit=args.limit,
        smoke=args.smoke,
        batch_size=args.batch_size,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
