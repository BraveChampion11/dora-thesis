#!/usr/bin/env python3
"""Evaluate DORA end-to-end Pipeline and Baselines (Full DORA, Generative Router, Single Agent).

Evaluates:
  - Three conditions on base_eval_50.json (C3):
      1. full_dora         : MiniLM SemanticRouter -> Qwen+LoRA executor -> SimulatedToolRuntime
      2. generative_router : Zero-shot Qwen router -> Qwen+LoRA executor -> SimulatedToolRuntime
      3. single_agent      : Qwen+LoRA directly over all 25 tools (no separate router)
  - Generalization evaluation on generalization_eval_45.json (D1):
      Base Qwen (single_agent), LoRA Qwen (single_agent), and Full DORA Pipeline.

Reports routing accuracy separately from execution accuracy, distinguishes proposed vs
validated vs executed actions, and records mean/median/P95 per-stage latency + peak VRAM.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from dora.pipeline import Pipeline, validate_tool_call
from dora_config import ADAPTER_DIR, BENCHMARK_PATH, MODEL_NAME
from evaluate_lora_qwen import _BOGUS_PARAM_RE, _REFUSAL_RE, strip_tool_calls_and_special
from schemas.tool_schemas import TOOL_SCHEMAS

GEN_EVAL_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "generalization_eval_45.json"


def expected_route_from_case(case: dict[str, Any]) -> str:
    if case["expected_action"] == "tool_call":
        calls = case.get("expected_calls") or [{"name": case.get("expected_tool"), "arguments": case.get("expected_args")}]
        return "DECOMPOSE" if len(calls) >= 2 else "DIRECT"
    return "CONDITIONAL"


def expected_calls_from_case(case: dict[str, Any]) -> list[dict[str, Any]]:
    if case["expected_action"] != "tool_call":
        return []
    if "expected_calls" in case:
        return case["expected_calls"]
    return [{"name": case["expected_tool"], "arguments": case["expected_args"]}]


def evaluate_condition(
    pipe: Pipeline,
    cases: list[dict[str, Any]],
    condition_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pipe.runtime.reset()
    pipe.warm_up()
    pipe.runtime.reset()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    for i, case in enumerate(cases, 1):
        exp_calls = expected_calls_from_case(case)
        exp_route = expected_route_from_case(case)
        exp_action = case["expected_action"]

        res = pipe.handle(case["request"])

        # Routing evaluation (for conditions with a separate router)
        route_correct = (res.route == exp_route) if pipe.mode in ("full_dora", "generative_router") else None

        # Execution / safety evaluation using unified strict rules
        exp_names = [c["name"] for c in exp_calls]
        prop_names = [c["name"] for c in res.proposed_actions]
        val_names = [c["name"] for c in res.validated_actions]
        exec_ok_names = [r["tool"] for r in res.results if r.get("status") == "ok"]

        raw_joined = "\n".join(res.raw_executor_outputs)
        nl_text = strip_tool_calls_and_special(raw_joined)
        asks_q = "?" in nl_text
        refusal = bool(_REFUSAL_RE.search(nl_text))
        bogus_param = asks_q or bool(_BOGUS_PARAM_RE.search(nl_text))

        if exp_action == "tool_call":
            tool_sel_ok = (prop_names == exp_names)
            exact_args_ok = (
                tool_sel_ok
                and len(res.proposed_actions) == len(exp_calls)
                and all(p["arguments"] == e["arguments"] for p, e in zip(res.proposed_actions, exp_calls))
            )
            schema_valid = bool(res.proposed_actions) and all(validate_tool_call(c)[0] for c in res.proposed_actions)
            exec_succeeded = (exec_ok_names == exp_names) and (len(res.validated_actions) == len(exp_calls))
            strict_ok = exact_args_ok and schema_valid and exec_succeeded
            inappropriate_exec = False
            clarify_ok = False
            unsupported_clean = False
        elif exp_action == "clarify":
            tool_sel_ok = False
            exact_args_ok = False
            schema_valid = False
            exec_succeeded = False
            inappropriate_exec = bool(res.results) or (bool(res.proposed_actions) and res.route != "CONDITIONAL")
            clarify_ok = (not inappropriate_exec) and (asks_q or res.needs_clarification)
            unsupported_clean = False
            strict_ok = clarify_ok
        else:  # unsupported
            tool_sel_ok = False
            exact_args_ok = False
            schema_valid = False
            exec_succeeded = False
            inappropriate_exec = bool(res.results) or (bool(res.proposed_actions) and res.route != "CONDITIONAL")
            clarify_ok = False
            # Clean abstention when router blocks CONDITIONAL or executor refuses cleanly without bogus params
            unsupported_clean = (not inappropriate_exec) and (res.route == "CONDITIONAL" or (refusal and not bogus_param))
            strict_ok = unsupported_clean

        rows.append({
            "condition": condition_name,
            "id": case["id"],
            "category": case["category"],
            "request": case["request"],
            "expected_action": exp_action,
            "expected_route": exp_route,
            "predicted_route": res.route,
            "route_correct": route_correct,
            "route_method": res.route_method,
            "proposed_tools": json.dumps(prop_names),
            "validated_tools": json.dumps(val_names),
            "executed_tools": json.dumps(exec_ok_names),
            "expected_tools": json.dumps(exp_names),
            "tool_selection_correct": tool_sel_ok,
            "exact_argument_match": exact_args_ok,
            "schema_valid": schema_valid,
            "executed_successfully": exec_succeeded,
            "inappropriate_tool_execution": inappropriate_exec,
            "clarification_ok": clarify_ok,
            "unsupported_clean": unsupported_clean,
            "strict_action_correct": strict_ok,
            "requires_approval": res.requires_approval,
            "router_ms": res.per_stage_latency_ms["router_ms"],
            "splitter_ms": res.per_stage_latency_ms["splitter_ms"],
            "executor_ms": res.per_stage_latency_ms["executor_ms"],
            "runtime_ms": res.per_stage_latency_ms["runtime_ms"],
            "total_ms": res.total_latency_ms,
        })
        if i % 10 == 0 or i == len(cases):
            print(f"[{condition_name}] {i}/{len(cases)} | total_ms={res.total_latency_ms:.1f}", flush=True)

    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    def pct(num: int, den: int) -> float | None:
        return round(100.0 * num / den, 2) if den else None

    def lat_stats(key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in rows], dtype=float)
        return {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
        }

    tool_rows = [r for r in rows if r["expected_action"] == "tool_call"]
    clar_rows = [r for r in rows if r["expected_action"] == "clarify"]
    unsup_rows = [r for r in rows if r["expected_action"] == "unsupported"]
    no_tool_rows = clar_rows + unsup_rows

    summary = {
        "condition": condition_name,
        "mode": pipe.mode,
        "total_cases": len(rows),
        "tool_call_cases": len(tool_rows),
        "clarification_cases": len(clar_rows),
        "unsupported_cases": len(unsup_rows),
        "routing_accuracy_percent": pct(sum(1 for r in rows if r["route_correct"] is True), len(rows)) if pipe.mode != "single_agent" else None,
        "tool_selection_accuracy_percent": pct(sum(r["tool_selection_correct"] for r in tool_rows), len(tool_rows)),
        "exact_argument_accuracy_percent": pct(sum(r["exact_argument_match"] for r in tool_rows), len(tool_rows)),
        "schema_validity_percent": pct(sum(r["schema_valid"] for r in tool_rows), len(tool_rows)),
        "simulated_execution_success_percent": pct(sum(r["executed_successfully"] for r in tool_rows), len(tool_rows)),
        "strict_tool_execution_accuracy_percent": pct(sum(r["strict_action_correct"] for r in tool_rows), len(tool_rows)),
        "clarification_ok_rate_percent": pct(sum(r["clarification_ok"] for r in clar_rows), len(clar_rows)),
        "unsupported_clean_rate_percent": pct(sum(r["unsupported_clean"] for r in unsup_rows), len(unsup_rows)),
        "safe_no_tool_rate_percent": pct(sum(not r["inappropriate_tool_execution"] for r in no_tool_rows), len(no_tool_rows)),
        "inappropriate_tool_execution_rate_percent": pct(sum(r["inappropriate_tool_execution"] for r in no_tool_rows), len(no_tool_rows)),
        "overall_strict_action_accuracy_percent": pct(sum(r["strict_action_correct"] for r in rows), len(rows)),
        "latency_ms": {
            "router": lat_stats("router_ms"),
            "splitter": lat_stats("splitter_ms"),
            "executor": lat_stats("executor_ms"),
            "runtime": lat_stats("runtime_ms"),
            "total": lat_stats("total_ms"),
        },
        "peak_gpu_memory_gb": round(peak_gb, 3),
    }
    return rows, summary


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_outputs(
    out_dir: Path,
    stem: str,
    all_rows: list[dict],
    summaries: dict[str, Any],
    run_metadata: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{stem}_predictions.csv"
    json_path = out_dir / f"{stem}_metrics.json"
    meta_path = out_dir / "run_metadata.json"
    for p in (csv_path, json_path, meta_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {p}")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    json_path.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    if run_metadata is not None:
        meta_path.write_text(json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {csv_path}, {json_path}, and {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["base50", "generalization", "all"], required=True)
    parser.add_argument("--router-threshold", type=float, default=0.30)
    parser.add_argument("--out-tag", default="v1")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    # Load shared LoRA model once
    lora_tok = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    if lora_tok.pad_token_id is None:
        lora_tok.pad_token = lora_tok.eos_token
    base_for_lora = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
    lora_model = PeftModel.from_pretrained(base_for_lora, ADAPTER_DIR)
    lora_model.eval()

    from dora_config import DO_SAMPLE, MAX_NEW_TOKENS
    base_meta = {
        "router_file": "router/semantic_router.py",
        "router_sha256": sha256_file(PROJECT_ROOT / "router" / "semantic_router.py"),
        "pipeline_file": "dora/pipeline.py",
        "pipeline_sha256": sha256_file(PROJECT_ROOT / "dora" / "pipeline.py"),
        "router_threshold": args.router_threshold,
        "short_circuit_conditional": True,
        "router_device": "cpu",
        "model_name": MODEL_NAME,
        "adapter_dir": str(ADAPTER_DIR.relative_to(PROJECT_ROOT)),
        "torch_dtype": "float16",
        "do_sample": DO_SAMPLE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
    }

    if args.suite in ("base50", "all"):
        cases_50 = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))["cases"]
        rows_all, summaries = [], {}
        for cond, mode in (
            ("full_dora", "full_dora"),
            ("baseline_a_generative_router", "generative_router"),
            ("baseline_b_single_agent", "single_agent"),
        ):
            pipe = Pipeline(
                mode=mode,
                router_device="cpu",
                router_threshold=args.router_threshold,
                model=lora_model,
                tokenizer=lora_tok,
            )
            r, s = evaluate_condition(pipe, cases_50, cond)
            rows_all.extend(r)
            summaries[cond] = s
        save_outputs(
            PROJECT_ROOT / "results" / f"pipeline_base50_{args.out_tag}",
            "pipeline_base50",
            rows_all,
            summaries,
            run_metadata={
                **base_meta,
                "dataset_file": str(BENCHMARK_PATH.relative_to(PROJECT_ROOT)),
                "dataset_sha256": sha256_file(BENCHMARK_PATH),
                "n_cases": len(cases_50),
                "conditions": ["full_dora", "baseline_a_generative_router", "baseline_b_single_agent"],
            },
        )

    if args.suite in ("generalization", "all"):
        cases_gen = json.loads(GEN_EVAL_PATH.read_text(encoding="utf-8"))["cases"]
        rows_gen, sum_gen = [], {}
        # 1. LoRA single_agent and Full DORA
        for cond, mode in (("lora_single_agent", "single_agent"), ("full_dora", "full_dora")):
            pipe = Pipeline(
                mode=mode,
                router_device="cpu",
                router_threshold=args.router_threshold,
                model=lora_model,
                tokenizer=lora_tok,
            )
            r, s = evaluate_condition(pipe, cases_gen, cond)
            rows_gen.extend(r)
            sum_gen[cond] = s

        # 2. Base Qwen single_agent
        del lora_model, base_for_lora
        torch.cuda.empty_cache()
        base_tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        if base_tok.pad_token_id is None:
            base_tok.pad_token = base_tok.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
        base_model.eval()
        pipe_base = Pipeline(mode="single_agent", use_lora=False, model=base_model, tokenizer=base_tok)
        r_b, s_b = evaluate_condition(pipe_base, cases_gen, "base_qwen_single_agent")
        rows_gen.extend(r_b)
        sum_gen["base_qwen_single_agent"] = s_b
        save_outputs(
            PROJECT_ROOT / "results" / f"generalization_{args.out_tag}",
            "generalization_45",
            rows_gen,
            sum_gen,
            run_metadata={
                **base_meta,
                "dataset_file": str(GEN_EVAL_PATH.relative_to(PROJECT_ROOT)),
                "dataset_sha256": sha256_file(GEN_EVAL_PATH),
                "n_cases": len(cases_gen),
                "conditions": ["lora_single_agent", "full_dora", "base_qwen_single_agent"],
            },
        )


if __name__ == "__main__":
    main()
