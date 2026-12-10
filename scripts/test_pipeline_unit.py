#!/usr/bin/env python3
"""CPU unit tests for dora/pipeline.py covering CONDITIONAL short-circuiting, DIRECT, DECOMPOSE, and safety."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dora.pipeline import Pipeline, split_compound_request
from router.semantic_router import RoutingResult


class FakeRouter:
    def __init__(self, forced_category: str) -> None:
        self.forced_category = forced_category
        self.threshold = 0.30

    def route(self, text: str) -> RoutingResult:
        return RoutingResult(
            category=self.forced_category,  # type: ignore[arg-type]
            score=0.25 if self.forced_category == "CONDITIONAL" else 0.55,
            method="fake",
            latency_ms=1.5,
            reason="unit_test",
            device="cpu",
            all_scores={"DIRECT": 0.2, "CONDITIONAL": 0.2, "DECOMPOSE": 0.1},
        )


def make_stub_pipeline(route_cat: str, short_circuit: bool = True) -> tuple[Pipeline, list[str]]:
    calls_made: list[str] = []
    pipe = Pipeline(
        mode="full_dora",
        router=FakeRouter(route_cat),  # type: ignore[arg-type]
        short_circuit_conditional=short_circuit,
        model=MagicMock(),
        tokenizer=MagicMock(),
    )

    def fake_exec(q: str) -> tuple[str, float]:
        calls_made.append(q)
        if "delete" in q.lower():
            tc = {"name": "delete_event", "arguments": {"event_id": "EVT101"}}
        elif "reminder" in q.lower():
            tc = {"name": "create_reminder", "arguments": {"task": "Call", "date": "2026-12-20", "time": "10:00"}}
        else:
            tc = {"name": "create_note", "arguments": {"title": "Test", "content": "Hello"}}
        return f"<tool_call>\n{json.dumps(tc)}\n</tool_call><|im_end|>", 1200.0

    pipe._run_executor = fake_exec  # type: ignore[method-assign]
    return pipe, calls_made


def main() -> None:
    # 1. CONDITIONAL with short_circuit_conditional=True avoids _run_executor completely
    pipe_sc, exec_calls = make_stub_pipeline("CONDITIONAL", short_circuit=True)
    res_sc = pipe_sc.handle("Tell me a joke")
    assert len(exec_calls) == 0, f"Expected 0 executor calls on CONDITIONAL short-circuit, got {len(exec_calls)}"
    assert res_sc.needs_clarification is True
    assert res_sc.clarification_message and "?" in res_sc.clarification_message
    assert res_sc.proposed_actions == [] and res_sc.validated_actions == [] and res_sc.results == []
    assert res_sc.per_stage_latency_ms["executor_ms"] == 0.0
    assert res_sc.requires_approval is False

    # 2. Legacy short_circuit_conditional=False still invokes _run_executor while blocking tool execution
    pipe_leg, leg_calls = make_stub_pipeline("CONDITIONAL", short_circuit=False)
    res_leg = pipe_leg.handle("Tell me a joke")
    assert len(leg_calls) == 1
    assert res_leg.needs_clarification is True
    assert len(res_leg.proposed_actions) == 1 and res_leg.validated_actions == [] and res_leg.results == []
    assert res_leg.per_stage_latency_ms["executor_ms"] == 1200.0

    # 3. DIRECT route executes single action cleanly
    pipe_dir, dir_calls = make_stub_pipeline("DIRECT", short_circuit=True)
    res_dir = pipe_dir.handle("Create a note titled Test with content Hello")
    assert len(dir_calls) == 1 and len(res_dir.validated_actions) == 1 and res_dir.results[0]["status"] == "ok"

    # 4. DECOMPOSE splits compound requests and runs executor per sub-query
    pipe_dec, dec_calls = make_stub_pipeline("DECOMPOSE", short_circuit=True)
    res_dec = pipe_dec.handle("Create a note titled Test with content Hello and delete event EVT101")
    assert len(dec_calls) == 2 and len(res_dec.validated_actions) == 2 and res_dec.requires_approval is True

    # 5. Splitter noun-phrase protection
    assert split_compound_request("Create a note about research and development") == [
        "Create a note about research and development"
    ]

    print("scripts/test_pipeline_unit.py: ALL 5 CHECKS PASSED")


if __name__ == "__main__":
    main()
