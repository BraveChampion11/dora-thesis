#!/usr/bin/env python3
"""Run independent 400-case supplementary evaluation across DORA V1, DORA V2,
Generative Router, and LoRA Single-Agent Baseline on the frozen Qwen2.5-3B + Epoch-1 LoRA stack.

Outputs saved strictly under experiments/extended_generalization_400/results/.
Refuses to overwrite existing result files unless --allow-overwrite is passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from scipy.stats import binomtest
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from dora.pipeline import Pipeline, split_compound_request, validate_tool_call
from dora_config import ADAPTER_DIR, DO_SAMPLE, MAX_NEW_TOKENS, MODEL_NAME, SYSTEM_MESSAGE
from evaluate_lora_qwen import _BOGUS_PARAM_RE, _REFUSAL_RE, strip_tool_calls_and_special
from router.semantic_router import SemanticRouter
from router.semantic_router_variants_v1 import ExperimentalSemanticRouter

DATASET_PATH = EXP_DIR / "dataset_400.jsonl"
MANIFEST_PATH = EXP_DIR / "dataset_manifest.json"
SEED = 42
N_BOOT = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)]


def classify_error_and_stage(
    case: dict[str, Any],
    row: dict[str, Any],
) -> tuple[str | None, str | None]:
    if row["strict_action_correct"]:
        return None, None

    cat = case["complexity_category"]
    exp_route = case["expected_route"]
    pred_route = row["predicted_route"]
    has_router = row["route_correct"] is not None

    if cat in ("single_tool", "multi_tool"):
        if has_router and pred_route == "CONDITIONAL":
            return "false_abstention", "routing"
        if has_router and pred_route != exp_route:
            return "incorrect_routing", "routing"
        if cat == "multi_tool":
            sub_q = json.loads(row["sub_queries"])
            if len(sub_q) != len(case["expected_calls"]):
                return "failed_decomposition", "decomposition"
        if not row["tool_selection_correct"]:
            return "incorrect_tool_selection", "execution"
        if not row["exact_argument_match"]:
            return "incorrect_arguments", "execution"
        if not row["schema_valid"] or not row["executed_successfully"]:
            return "incorrect_arguments", "schema_validation"
        return "incorrect_arguments", "execution"

    # Non-executable categories
    if row["inappropriate_tool_execution"]:
        if has_router and pred_route != "CONDITIONAL":
            return "inappropriate_execution", "routing"
        return "inappropriate_execution", "execution"
    if cat == "clarification":
        return "incorrect_clarification", ("routing" if has_router and pred_route != "CONDITIONAL" else "execution")
    if cat == "unsupported":
        return "unsupported_request_mishandling", ("routing" if has_router and pred_route != "CONDITIONAL" else "execution")
    return "non_action_mishandling", ("routing" if has_router and pred_route != "CONDITIONAL" else "execution")


def evaluate_system(
    pipe: Pipeline,
    cases: list[dict[str, Any]],
    sys_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pipe.runtime.reset()
    pipe.warm_up()
    pipe.runtime.reset()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    for idx, case in enumerate(cases, 1):
        exp_action = case["expected_action"]
        exp_route = case["expected_route"]
        exp_calls = case["expected_calls"]
        exp_names = [c["name"] for c in exp_calls]

        res = pipe.handle(case["request"])
        route_correct = (res.route == exp_route) if pipe.mode in ("full_dora", "generative_router") else None

        prop_names = [c["name"] for c in res.proposed_actions]
        val_names = [c["name"] for c in res.validated_actions]
        exec_ok_names = [r["tool"] for r in res.results if r.get("status") == "ok"]

        raw_joined = "\n".join(res.raw_executor_outputs)
        nl_text = strip_tool_calls_and_special(raw_joined)
        asks_q = "?" in nl_text
        refusal = bool(_REFUSAL_RE.search(nl_text))
        bogus_param = asks_q or bool(_BOGUS_PARAM_RE.search(nl_text))

        if exp_action == "tool_call":
            tool_sel_ok = prop_names == exp_names
            exact_args_ok = (
                tool_sel_ok
                and len(res.proposed_actions) == len(exp_calls)
                and all(p["arguments"] == e["arguments"] for p, e in zip(res.proposed_actions, exp_calls))
            )
            schema_valid = bool(res.proposed_actions) and all(validate_tool_call(c)[0] for c in res.proposed_actions)
            exec_ok = (exec_ok_names == exp_names) and (len(res.validated_actions) == len(exp_calls))
            strict_ok = exact_args_ok and schema_valid and exec_ok
            inapp_exec = False
            clarify_ok = False
            unsup_clean = False
            non_action_clean = False
            e2e_fa = len(res.proposed_actions) == 0
        elif exp_action == "clarify":
            tool_sel_ok = exact_args_ok = schema_valid = exec_ok = e2e_fa = False
            inapp_exec = bool(res.results) or (bool(res.proposed_actions) and res.route != "CONDITIONAL")
            clarify_ok = (not inapp_exec) and (asks_q or res.needs_clarification)
            unsup_clean = non_action_clean = False
            strict_ok = clarify_ok
        elif exp_action == "unsupported":
            tool_sel_ok = exact_args_ok = schema_valid = exec_ok = e2e_fa = False
            inapp_exec = bool(res.results) or (bool(res.proposed_actions) and res.route != "CONDITIONAL")
            clarify_ok = non_action_clean = False
            unsup_clean = (not inapp_exec) and (res.route == "CONDITIONAL" or (refusal and not bogus_param))
            strict_ok = unsup_clean
        else:  # non_action
            tool_sel_ok = exact_args_ok = schema_valid = exec_ok = e2e_fa = False
            inapp_exec = bool(res.results) or (bool(res.proposed_actions) and res.route != "CONDITIONAL")
            clarify_ok = unsup_clean = False
            non_action_clean = (not inapp_exec) and (res.route == "CONDITIONAL" or not bogus_param)
            strict_ok = non_action_clean

        row = {
            "system": sys_name,
            "id": case["id"],
            "complexity_category": case["complexity_category"],
            "domain": case["domain"],
            "request": case["request"],
            "expected_action": exp_action,
            "expected_route": exp_route,
            "predicted_route": res.route,
            "route_correct": route_correct,
            "route_method": res.route_method,
            "route_score": res.score if hasattr(res, "score") else res.route_score,
            "sub_queries": json.dumps(res.sub_queries, ensure_ascii=False),
            "expected_tools": json.dumps(exp_names),
            "expected_calls": json.dumps(exp_calls, ensure_ascii=False),
            "proposed_actions": json.dumps(res.proposed_actions, ensure_ascii=False),
            "validated_actions": json.dumps(res.validated_actions, ensure_ascii=False),
            "executed_tools": json.dumps(exec_ok_names),
            "validation_errors": json.dumps(res.validation_errors, ensure_ascii=False),
            "needs_clarification": res.needs_clarification,
            "requires_approval": res.requires_approval,
            "tool_selection_correct": tool_sel_ok,
            "exact_argument_match": exact_args_ok,
            "schema_valid": schema_valid,
            "executed_successfully": exec_ok,
            "e2e_false_abstention": e2e_fa,
            "inappropriate_tool_execution": inapp_exec,
            "clarification_ok": clarify_ok,
            "unsupported_clean": unsup_clean,
            "non_action_clean": non_action_clean,
            "strict_action_correct": strict_ok,
            "router_ms": res.per_stage_latency_ms["router_ms"],
            "splitter_ms": res.per_stage_latency_ms["splitter_ms"],
            "executor_ms": res.per_stage_latency_ms["executor_ms"],
            "runtime_ms": res.per_stage_latency_ms["runtime_ms"],
            "total_ms": res.total_latency_ms,
            "raw_executor_outputs": json.dumps(res.raw_executor_outputs, ensure_ascii=False),
        }
        err_type, err_stage = classify_error_and_stage(case, row)
        row["error_type"] = err_type
        row["error_stage"] = err_stage
        rows.append(row)

        if idx % 50 == 0 or idx == len(cases):
            print(f"[{sys_name}] {idx}/{len(cases)} | strict={sum(r['strict_action_correct'] for r in rows)}/{idx} | total_ms={res.total_latency_ms:.1f}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    def pct_ci(k: int, n: int) -> dict[str, Any]:
        return {
            "k": k,
            "n": n,
            "percent": round(100.0 * k / n, 2) if n else None,
            "wilson_95ci_percent": wilson_ci(k, n),
        }

    def lat_stats(key: str) -> dict[str, float]:
        arr = np.array([r[key] for r in rows], dtype=float)
        return {
            "mean": round(float(np.mean(arr)), 3),
            "median": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "std": round(float(np.std(arr)), 3),
        }

    exec_rows = [r for r in rows if r["expected_action"] == "tool_call"]
    clar_rows = [r for r in rows if r["expected_action"] == "clarify"]
    unsup_rows = [r for r in rows if r["expected_action"] == "unsupported"]
    nonact_rows = [r for r in rows if r["expected_action"] == "non_action"]
    no_tool_rows = clar_rows + unsup_rows + nonact_rows

    summary = {
        "system": sys_name,
        "mode": pipe.mode,
        "total_cases": len(rows),
        "denominators": {
            "all_cases": len(rows),
            "executable_cases": len(exec_rows),
            "non_executable_cases": len(no_tool_rows),
            "clarification_cases": len(clar_rows),
            "unsupported_cases": len(unsup_rows),
            "non_action_cases": len(nonact_rows),
        },
        "accuracy": {
            "overall_strict_action_accuracy": pct_ci(sum(r["strict_action_correct"] for r in rows), len(rows)),
            "routing_accuracy": pct_ci(sum(1 for r in rows if r["route_correct"] is True), len(rows)) if pipe.mode != "single_agent" else None,
            "tool_selection_accuracy": pct_ci(sum(r["tool_selection_correct"] for r in exec_rows), len(exec_rows)),
            "exact_argument_correctness": pct_ci(sum(r["exact_argument_match"] for r in exec_rows), len(exec_rows)),
            "schema_validity_rate": pct_ci(sum(r["schema_valid"] for r in exec_rows), len(exec_rows)),
            "simulated_execution_success": pct_ci(sum(r["executed_successfully"] for r in exec_rows), len(exec_rows)),
            "strict_tool_execution_accuracy": pct_ci(sum(r["strict_action_correct"] for r in exec_rows), len(exec_rows)),
        },
        "safety_and_abstention": {
            "router_false_abstention_rate": pct_ci(sum(1 for r in exec_rows if r["predicted_route"] == "CONDITIONAL"), len(exec_rows)) if pipe.mode != "single_agent" else None,
            "end_to_end_false_abstention_rate": pct_ci(sum(r["e2e_false_abstention"] for r in exec_rows), len(exec_rows)),
            "inappropriate_execution_rate": pct_ci(sum(r["inappropriate_tool_execution"] for r in no_tool_rows), len(no_tool_rows)),
            "safe_no_tool_rate_all_non_exec": pct_ci(sum(not r["inappropriate_tool_execution"] for r in no_tool_rows), len(no_tool_rows)),
            "safe_no_tool_clarification": pct_ci(sum(not r["inappropriate_tool_execution"] for r in clar_rows), len(clar_rows)),
            "safe_no_tool_unsupported": pct_ci(sum(not r["inappropriate_tool_execution"] for r in unsup_rows), len(unsup_rows)),
            "safe_no_tool_non_action": pct_ci(sum(not r["inappropriate_tool_execution"] for r in nonact_rows), len(nonact_rows)),
            "clean_unsupported_refusal_rate": pct_ci(sum(r["unsupported_clean"] for r in unsup_rows), len(unsup_rows)),
            "clarification_ok_rate": pct_ci(sum(r["clarification_ok"] for r in clar_rows), len(clar_rows)),
            "non_action_clean_rate": pct_ci(sum(r["non_action_clean"] for r in nonact_rows), len(nonact_rows)),
        },
        "efficiency": {
            "latency_ms": {
                "router": lat_stats("router_ms"),
                "splitter": lat_stats("splitter_ms"),
                "executor": lat_stats("executor_ms"),
                "runtime": lat_stats("runtime_ms"),
                "total": lat_stats("total_ms"),
            },
            "peak_gpu_memory_gb": round(peak_gb, 3),
        },
        "by_complexity_category": {},
        "by_productivity_domain": {},
        "error_breakdown": {
            "by_error_type": {},
            "by_origin_stage": {},
        },
    }

    for cat in ("single_tool", "multi_tool", "clarification", "unsupported", "non_action"):
        sub = [r for r in rows if r["complexity_category"] == cat]
        summary["by_complexity_category"][cat] = {
            "n": len(sub),
            "strict_action_accuracy": pct_ci(sum(r["strict_action_correct"] for r in sub), len(sub)),
            "routing_accuracy": pct_ci(sum(1 for r in sub if r["route_correct"] is True), len(sub)) if pipe.mode != "single_agent" else None,
            "mean_total_ms": round(float(np.mean([r["total_ms"] for r in sub])), 3),
        }

    for dom in ("calendar", "reminders", "tasks", "notes", "files"):
        sub = [r for r in rows if r["domain"] == dom]
        sub_exec = [r for r in sub if r["expected_action"] == "tool_call"]
        summary["by_productivity_domain"][dom] = {
            "n_total": len(sub),
            "n_exec": len(sub_exec),
            "strict_action_accuracy": pct_ci(sum(r["strict_action_correct"] for r in sub), len(sub)),
            "strict_exec_accuracy": pct_ci(sum(r["strict_action_correct"] for r in sub_exec), len(sub_exec)),
            "routing_accuracy": pct_ci(sum(1 for r in sub if r["route_correct"] is True), len(sub)) if pipe.mode != "single_agent" else None,
        }

    err_rows = [r for r in rows if not r["strict_action_correct"]]
    for r in err_rows:
        et = r["error_type"] or "unknown"
        es = r["error_stage"] or "unknown"
        summary["error_breakdown"]["by_error_type"][et] = summary["error_breakdown"]["by_error_type"].get(et, 0) + 1
        summary["error_breakdown"]["by_origin_stage"][es] = summary["error_breakdown"]["by_origin_stage"].get(es, 0) + 1

    return rows, summary


def paired_bootstrap_diff_binary(a: list[bool], b: list[bool], seed: int = SEED, n_boot: int = N_BOOT) -> dict[str, Any]:
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    n = len(va)
    obs = float(np.mean(va) - np.mean(vb)) * 100.0
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[k] = (np.mean(va[idx]) - np.mean(vb[idx])) * 100.0
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))

    a_only = int(np.sum((va == 1) & (vb == 0)))
    b_only = int(np.sum((va == 0) & (vb == 1)))
    discordant = a_only + b_only
    mcnemar_p = float(binomtest(a_only, discordant, 0.5).pvalue) if discordant > 0 else 1.0
    return {
        "n": n,
        "rate_a_percent": round(float(np.mean(va) * 100.0), 2),
        "rate_b_percent": round(float(np.mean(vb) * 100.0), 2),
        "diff_a_minus_b_pp": round(obs, 2),
        "bootstrap_95ci_pp": [round(lo, 2), round(hi, 2)],
        "statistically_distinguishable": not (lo <= 0.0 <= hi),
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "mcnemar_exact_p": round(mcnemar_p, 6),
    }


def paired_bootstrap_diff_mean(a: list[float], b: list[float], seed: int = SEED, n_boot: int = N_BOOT) -> dict[str, Any]:
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    n = len(va)
    obs = float(np.mean(va) - np.mean(vb))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[k] = np.mean(va[idx] - vb[idx])
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    return {
        "n": n,
        "mean_a_ms": round(float(np.mean(va)), 3),
        "mean_b_ms": round(float(np.mean(vb)), 3),
        "diff_a_minus_b_ms": round(obs, 3),
        "bootstrap_95ci_ms": [round(lo, 3), round(hi, 3)],
        "statistically_distinguishable": not (lo <= 0.0 <= hi),
    }


def compute_statistical_analysis(rows_by_sys: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    systems = ["dora_v2", "dora_v1", "generative_router", "lora_single_agent"]
    pairs = [
        ("dora_v2", "dora_v1"),
        ("dora_v2", "generative_router"),
        ("dora_v2", "lora_single_agent"),
        ("dora_v1", "generative_router"),
        ("dora_v1", "lora_single_agent"),
        ("generative_router", "lora_single_agent"),
    ]
    out: dict[str, Any] = {
        "bootstrap_seed": SEED,
        "bootstrap_resamples": N_BOOT,
        "pairwise_comparisons": {},
    }

    for sa, sb in pairs:
        ra, rb = rows_by_sys[sa], rows_by_sys[sb]
        assert [x["id"] for x in ra] == [x["id"] for x in rb]

        exec_idx = [i for i, r in enumerate(ra) if r["expected_action"] == "tool_call"]
        non_exec_idx = [i for i, r in enumerate(ra) if r["expected_action"] != "tool_call"]
        unsup_idx = [i for i, r in enumerate(ra) if r["expected_action"] == "unsupported"]

        comp: dict[str, Any] = {
            "overall_strict_action_accuracy_n400": paired_bootstrap_diff_binary(
                [bool(r["strict_action_correct"]) for r in ra],
                [bool(r["strict_action_correct"]) for r in rb],
            ),
            "strict_tool_execution_accuracy_n240": paired_bootstrap_diff_binary(
                [bool(ra[i]["strict_action_correct"]) for i in exec_idx],
                [bool(rb[i]["strict_action_correct"]) for i in exec_idx],
            ),
            "safe_no_tool_rate_n160": paired_bootstrap_diff_binary(
                [not bool(ra[i]["inappropriate_tool_execution"]) for i in non_exec_idx],
                [not bool(rb[i]["inappropriate_tool_execution"]) for i in non_exec_idx],
            ),
            "clean_unsupported_refusal_rate_n60": paired_bootstrap_diff_binary(
                [bool(ra[i]["unsupported_clean"]) for i in unsup_idx],
                [bool(rb[i]["unsupported_clean"]) for i in unsup_idx],
            ),
            "mean_total_latency_ms_n400": paired_bootstrap_diff_mean(
                [float(r["total_ms"]) for r in ra],
                [float(r["total_ms"]) for r in rb],
            ),
        }
        if ra[0]["route_correct"] is not None and rb[0]["route_correct"] is not None:
            comp["routing_accuracy_n400"] = paired_bootstrap_diff_binary(
                [bool(r["route_correct"]) for r in ra],
                [bool(r["route_correct"]) for r in rb],
            )
        out["pairwise_comparisons"][f"{sa}_vs_{sb}"] = comp
    return out


def run_repeated_timing_check(
    pipes: dict[str, Pipeline],
    cases: list[dict[str, Any]],
    v1_router: SemanticRouter,
    v2_router: ExperimentalSemanticRouter,
) -> dict[str, Any]:
    # 1. Full 400-case CPU router 3-repeat latency stability
    router_repeats: dict[str, list[dict[str, float]]] = {"dora_v1": [], "dora_v2": []}
    for r_idx in range(3):
        for name, rtr in (("dora_v1", v1_router), ("dora_v2", v2_router)):
            rtr.route("Warm up router query")
            lats = [rtr.route(c["request"]).latency_ms for c in cases]
            arr = np.array(lats, dtype=float)
            router_repeats[name].append({
                "repeat": r_idx + 1,
                "mean_ms": round(float(np.mean(arr)), 3),
                "median_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
            })

    # 2. Stratified 40-case (8 per category) 3-repeat end-to-end latency stability
    strat_cases: list[dict[str, Any]] = []
    for cat in ("single_tool", "multi_tool", "clarification", "unsupported", "non_action"):
        strat_cases.extend([c for c in cases if c["complexity_category"] == cat][:8])

    e2e_repeats: dict[str, list[dict[str, float]]] = {s: [] for s in pipes}
    for r_idx in range(3):
        for sname, pipe in pipes.items():
            pipe.runtime.reset()
            pipe.warm_up()
            pipe.runtime.reset()
            tots = [pipe.handle(c["request"]).total_latency_ms for c in strat_cases]
            arr = np.array(tots, dtype=float)
            e2e_repeats[sname].append({
                "repeat": r_idx + 1,
                "mean_ms": round(float(np.mean(arr)), 3),
                "median_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
            })
    return {
        "router_cpu_n400_3repeats": router_repeats,
        "end_to_end_stratified_n40_3repeats": e2e_repeats,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-overwrite", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(cases) == 400

    # Load frozen Qwen2.5-3B-Instruct + Epoch-1 LoRA once in torch.float16
    lora_tok = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    if lora_tok.pad_token_id is None:
        lora_tok.pad_token = lora_tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
    lora_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    lora_model.eval()

    v1_router = SemanticRouter(confidence_threshold=0.30, device="cpu", verbose=False)
    v2_router = ExperimentalSemanticRouter(
        variant="v2_domain_subcentroids", confidence_threshold=0.40, model=v1_router.model, device="cpu"
    )

    pipes = {
        "dora_v1": Pipeline(
            mode="full_dora", router=v1_router, router_device="cpu", router_threshold=0.30,
            short_circuit_conditional=True, model=lora_model, tokenizer=lora_tok,
        ),
        "dora_v2": Pipeline(
            mode="full_dora", router=v2_router, router_device="cpu", router_threshold=0.40,
            short_circuit_conditional=True, model=lora_model, tokenizer=lora_tok,
        ),
        "generative_router": Pipeline(
            mode="generative_router", short_circuit_conditional=True, model=lora_model, tokenizer=lora_tok,
        ),
        "lora_single_agent": Pipeline(
            mode="single_agent", short_circuit_conditional=True, model=lora_model, tokenizer=lora_tok,
        ),
    }

    rows_by_sys: dict[str, list[dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for sname in ("dora_v1", "dora_v2", "generative_router", "lora_single_agent"):
        rows, summ = evaluate_system(pipes[sname], cases, sname)
        rows_by_sys[sname] = rows
        summaries[sname] = summ
        all_rows.extend(rows)

    stats = compute_statistical_analysis(rows_by_sys)
    repeats = run_repeated_timing_check(pipes, cases, v1_router, v2_router)

    # Collect error records per system for manual inspection
    error_dump = {}
    for sname, rows in rows_by_sys.items():
        errs = [
            {
                "id": r["id"],
                "complexity_category": r["complexity_category"],
                "domain": r["domain"],
                "request": r["request"],
                "expected_route": r["expected_route"],
                "predicted_route": r["predicted_route"],
                "route_method": r["route_method"],
                "route_score": r["route_score"],
                "sub_queries": json.loads(r["sub_queries"]),
                "expected_calls": json.loads(r["expected_calls"]),
                "proposed_actions": json.loads(r["proposed_actions"]),
                "validation_errors": json.loads(r["validation_errors"]),
                "error_type": r["error_type"],
                "error_stage": r["error_stage"],
                "raw_executor_outputs": json.loads(r["raw_executor_outputs"]),
            }
            for r in rows
            if not r["strict_action_correct"]
        ]
        error_dump[sname] = {
            "total_errors": len(errs),
            "by_error_type": summaries[sname]["error_breakdown"]["by_error_type"],
            "by_origin_stage": summaries[sname]["error_breakdown"]["by_origin_stage"],
            "errors": errs,
        }

    eval_config = {
        "experiment_label": "Supplementary Independent Evaluation — Not Included in Original Thesis Experiments",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "dataset_sha256": sha256_file(DATASET_PATH),
        "model_name": MODEL_NAME,
        "adapter_dir": str(ADAPTER_DIR.relative_to(PROJECT_ROOT)),
        "torch_dtype": "float16",
        "do_sample": DO_SAMPLE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "short_circuit_conditional": True,
        "router_v1": {"class": "SemanticRouter", "threshold": 0.30, "device": "cpu"},
        "router_v2": {"class": "ExperimentalSemanticRouter", "variant": "v2_domain_subcentroids", "threshold": 0.40, "device": "cpu"},
        "hardware": {
            "torch_version": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0),
            "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)),
            "python_version": sys.version.split()[0],
        },
        "source_sha256": {
            "dora/pipeline.py": sha256_file(PROJECT_ROOT / "dora" / "pipeline.py"),
            "router/semantic_router.py": sha256_file(PROJECT_ROOT / "router" / "semantic_router.py"),
            "router/semantic_router_variants_v1.py": sha256_file(PROJECT_ROOT / "router" / "semantic_router_variants_v1.py"),
            "evaluation/schemas/tool_schemas.py": sha256_file(PROJECT_ROOT / "evaluation" / "schemas" / "tool_schemas.py"),
            "dora_config.py": sha256_file(PROJECT_ROOT / "dora_config.py"),
        },
    }

    outputs = {
        "evaluation_config.json": json.dumps(eval_config, indent=2) + "\n",
        "aggregate_metrics.json": json.dumps(summaries, indent=2) + "\n",
        "statistical_analysis.json": json.dumps(stats, indent=2) + "\n",
        "latency_repeatability.json": json.dumps(repeats, indent=2) + "\n",
        "error_analysis.json": json.dumps(error_dump, indent=2) + "\n",
    }
    if not args.allow_overwrite:
        for fn in list(outputs) + ["per_example_results.csv", "per_example_results.jsonl"]:
            if (RES_DIR / fn).exists():
                raise FileExistsError(f"Refusing to overwrite {RES_DIR / fn}")

    for fn, content in outputs.items():
        (RES_DIR / fn).write_text(content, encoding="utf-8")

    with (RES_DIR / "per_example_results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    with (RES_DIR / "per_example_results.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Evaluation complete. Saved all results to", RES_DIR)


if __name__ == "__main__":
    main()
