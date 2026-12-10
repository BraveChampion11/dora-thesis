"""End-to-end DORA inference pipeline: Router -> Executor (Qwen2.5-3B + LoRA) -> In-Memory Runtime.

Supports three baseline/system modes with identical schemas, prompts, and runtime:
  - "full_dora": Discriminative SemanticRouter -> conditional abstention / DECOMPOSE split -> Qwen+LoRA -> SimulatedToolRuntime
  - "generative_router": Zero-shot Qwen2.5-3B routes DIRECT/CONDITIONAL/DECOMPOSE -> same executor & runtime
  - "single_agent": Qwen2.5-3B (+LoRA or base) selects directly from all 25 tools without a separate router

No cloud API calls. No real-world side effects (in-memory simulated runtime only).
"""

from __future__ import annotations

import copy
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "evaluation") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "evaluation"))

from dora_config import ADAPTER_DIR, DO_SAMPLE, MAX_NEW_TOKENS, MODEL_NAME, SYSTEM_MESSAGE, TOOLS_PATH
from evaluation.schemas.tool_schemas import TOOL_SCHEMAS
from router.semantic_router import SemanticRouter

PipelineMode = Literal["full_dora", "generative_router", "single_agent"]

UPDATE_ID_FIELDS = {
    "update_event": "event_id",
    "update_reminder": "reminder_id",
    "update_note": "note_id",
    "update_task": "task_id",
}

DESTRUCTIVE_TOOLS = {
    "delete_event",
    "delete_reminder",
    "delete_note",
    "delete_task",
    "move_file",
    "rename_file",
}

# Compound-action split regexes (ordered from strongest explicit markers to clause separators)
_SPLIT_PATTERNS = [
    r"\s*;\s*(?:and\s+then|and\s+also|then|also|additionally|next)\s+",
    r"\s*,\s*(?:and\s+then|and\s+also|then|also|after\s+that)\s+",
    r"\s+\band\s+then\b\s+",
    r"\s+\band\s+also\b\s+",
    r"\s+\bafter\s+that\b\s+",
    r"\s+\bas\s+well\s+as\b\s+",
    r"\s+\badditionally\b[,\s]+",
    r"\s+\bplus\b\s+",
    r"\s+\bthen\b\s+",
    r"\s*;\s*",
]

_ACTION_LEAD_VERBS = (
    r"schedule|book|add|create|make|set|list|show|display|find|search|look|read|open|"
    r"update|change|rename|move|relocate|transfer|delete|remove|cancel|erase|clear|"
    r"complete|mark|finish|remind|email|send|check|tell|write|save|copy"
)
_AND_VERB_SPLIT_RE = re.compile(
    rf"\s+\band\b\s+(?=(?:please\s+)?(?:{_ACTION_LEAD_VERBS})\b)",
    re.IGNORECASE,
)
_COMMA_VERB_SPLIT_RE = re.compile(
    rf"\s*,\s+(?=(?:{_ACTION_LEAD_VERBS})\b)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

GEN_ROUTER_PROMPT = """Classify the user request into exactly one routing label: DIRECT, CONDITIONAL, or DECOMPOSE.
- DIRECT: one supported action (calendar, reminders, notes, tasks, files) with all required info present.
- CONDITIONAL: missing info, ambiguous, unsupported capability (email, weather, flights, timers, etc.), or non-action query.
- DECOMPOSE: two or more distinct actions requiring separate operations.
Reply with ONLY one word: DIRECT, CONDITIONAL, or DECOMPOSE.

Request: {query}"""


@dataclass
class PipelineResult:
    query: str
    mode: str
    route: str
    route_method: str
    route_score: float
    sub_queries: list[str]
    proposed_actions: list[dict[str, Any]]
    validated_actions: list[dict[str, Any]]
    validation_errors: list[str]
    needs_clarification: bool
    clarification_message: str | None
    requires_approval: bool
    results: list[dict[str, Any]]
    raw_executor_outputs: list[str]
    per_stage_latency_ms: dict[str, float]
    total_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def split_compound_request(text: str) -> list[str]:
    """Rule-based splitter for DECOMPOSE requests.

    Splits only at explicit multi-action boundaries while protecting noun-phrase
    conjunctions such as 'research and development'.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    parts = [cleaned]
    for pat in _SPLIT_PATTERNS:
        regex = re.compile(pat, re.IGNORECASE)
        next_parts: list[str] = []
        for p in parts:
            next_parts.extend(seg.strip(" ,;") for seg in regex.split(p) if seg.strip(" ,;"))
        parts = next_parts

    # Split 'and <verb>' only when a recognizable action verb follows 'and'
    next_parts = []
    for p in parts:
        segs = [s.strip(" ,;") for s in _AND_VERB_SPLIT_RE.split(p) if s.strip(" ,;")]
        next_parts.extend(segs)
    parts = next_parts

    # Split sentence boundaries if still single chunk
    if len(parts) == 1:
        sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(parts[0]) if s.strip()]
        if len(sents) > 1:
            parts = sents

    # Split comma + imperative verb if still single chunk
    if len(parts) == 1:
        c_segs = [s.strip(" ,;") for s in _COMMA_VERB_SPLIT_RE.split(parts[0]) if s.strip(" ,;")]
        if len(c_segs) > 1:
            parts = c_segs

    return parts if parts else [cleaned]


def build_dora_tools() -> list[dict[str, Any]]:
    if TOOLS_PATH.exists():
        return [
            json.loads(line)
            for line in TOOLS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    tools = []
    for name, schema in TOOL_SCHEMAS.items():
        properties = {
            arg: {"type": "string", "description": f"Value for {arg}"}
            for arg in schema["required"]
        }
        for arg in schema["optional"]:
            properties[arg] = {"type": "string", "description": f"Optional value for {arg}"}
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
    return tools


def extract_tool_calls(response: str) -> list[dict[str, Any]]:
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


def validate_tool_call(call: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    name = call.get("name")
    args = call.get("arguments")
    if name not in TOOL_SCHEMAS:
        return False, [f"Unknown tool: {name}"]
    if not isinstance(args, dict):
        return False, ["Arguments must be a dict"]

    schema = TOOL_SCHEMAS[name]
    required, optional = schema["required"], schema["optional"]
    missing = set(required) - set(args)
    unexpected = set(args) - set(required) - set(optional)
    if missing:
        errors.append(f"Missing required arguments: {sorted(missing)}")
    if unexpected:
        errors.append(f"Unexpected arguments: {sorted(unexpected)}")

    for k, v in args.items():
        exp_t = required.get(k, optional.get(k))
        if exp_t and not isinstance(v, exp_t):
            errors.append(f"{k} must be {exp_t.__name__}")

    for k in ("date", "due_date"):
        if k in args and isinstance(args[k], str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args[k]):
            errors.append(f"{k} must use YYYY-MM-DD")
    if "time" in args and isinstance(args["time"], str) and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", args["time"]):
        errors.append("time must use HH:MM")
    if "priority" in args and args["priority"] not in {"low", "medium", "high"}:
        errors.append("priority must be low, medium, or high")
    if name in UPDATE_ID_FIELDS:
        id_field = UPDATE_ID_FIELDS[name]
        if not (set(args) - {id_field}):
            errors.append("Update operation requires at least one field to update")

    return len(errors) == 0, errors


class SimulatedToolRuntime:
    """Deterministic in-memory simulated backend for all 25 DORA productivity tools."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.events: dict[str, dict[str, Any]] = {
            "EVT101": {"event_id": "EVT101", "title": "Weekly Sync", "date": "2026-12-10", "time": "10:00"},
            "EVT102": {"event_id": "EVT102", "title": "Project Review", "date": "2026-12-11", "time": "14:00"},
            "EVT105": {"event_id": "EVT105", "title": "Old Meeting", "date": "2026-12-09", "time": "09:00"},
        }
        self.reminders: dict[str, dict[str, Any]] = {
            "REM101": {"reminder_id": "REM101", "title": "Submit draft", "date": "2026-12-10", "time": "09:00", "completed": False},
            "REM102": {"reminder_id": "REM102", "title": "Assignment", "date": "2026-12-08", "time": "18:00", "completed": False},
            "REM105": {"reminder_id": "REM105", "title": "Call advisor", "date": "2026-12-12", "time": "11:00", "completed": False},
            "REM110": {"reminder_id": "REM110", "title": "Renew ID", "date": "2026-12-15", "time": "12:00", "completed": False},
        }
        self.notes: dict[str, dict[str, Any]] = {
            "NOTE101": {"note_id": "NOTE101", "title": "Thesis Notes", "content": "Review routing experiments."},
            "NOTE102": {"note_id": "NOTE102", "title": "Meeting Notes", "content": "Initial draft."},
            "NOTE105": {"note_id": "NOTE105", "title": "Scratchpad", "content": "Temporary note."},
        }
        self.tasks: dict[str, dict[str, Any]] = {
            "TSK102": {"task_id": "TSK102", "title": "Literature review", "priority": "low", "completed": False},
            "TSK105": {"task_id": "TSK105", "title": "Run baseline", "priority": "high", "completed": False},
            "TSK110": {"task_id": "TSK110", "title": "Old task", "priority": "low", "completed": False},
            "TASK101": {"task_id": "TASK101", "title": "Prepare figures", "priority": "medium", "completed": False},
        }
        self.files: dict[str, str] = {
            "notes.txt": "Sample notes file content.",
            "Documents/report.pdf": "<PDF binary placeholder>",
            "Documents/research_proposal.pdf": "<PDF binary placeholder>",
            "Projects/thesis_draft.md": "# DORA Thesis Draft",
        }
        self._counters = {"EVT": 200, "REM": 200, "NOTE": 200, "TSK": 200}

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        ok, errs = validate_tool_call({"name": tool_name, "arguments": args})
        if not ok:
            return {"status": "validation_error", "tool": tool_name, "errors": errs}

        if tool_name == "create_event":
            self._counters["EVT"] += 1
            eid = f"EVT{self._counters['EVT']}"
            self.events[eid] = {"event_id": eid, **copy.deepcopy(args)}
            return {"status": "ok", "tool": tool_name, "record": self.events[eid]}
        if tool_name == "list_events":
            d = args.get("date")
            items = [v for v in self.events.values() if not d or v.get("date") == d]
            return {"status": "ok", "tool": tool_name, "items": items}
        if tool_name == "update_event":
            eid = args["event_id"]
            rec = self.events.setdefault(eid, {"event_id": eid})
            rec.update({k: v for k, v in args.items() if k != "event_id"})
            return {"status": "ok", "tool": tool_name, "record": rec}
        if tool_name == "delete_event":
            removed = self.events.pop(args["event_id"], None)
            return {"status": "ok", "tool": tool_name, "deleted": args["event_id"], "existed": removed is not None}
        if tool_name == "search_events":
            q = args["query"].lower()
            d = args.get("date")
            items = [v for v in self.events.values() if q in v.get("title", "").lower() and (not d or v.get("date") == d)]
            return {"status": "ok", "tool": tool_name, "items": items}

        if tool_name == "create_reminder":
            self._counters["REM"] += 1
            rid = f"REM{self._counters['REM']}"
            self.reminders[rid] = {"reminder_id": rid, "completed": False, **copy.deepcopy(args)}
            return {"status": "ok", "tool": tool_name, "record": self.reminders[rid]}
        if tool_name == "list_reminders":
            d = args.get("date")
            items = [v for v in self.reminders.values() if not d or v.get("date") == d]
            return {"status": "ok", "tool": tool_name, "items": items}
        if tool_name == "update_reminder":
            rid = args["reminder_id"]
            rec = self.reminders.setdefault(rid, {"reminder_id": rid, "completed": False})
            rec.update({k: v for k, v in args.items() if k != "reminder_id"})
            return {"status": "ok", "tool": tool_name, "record": rec}
        if tool_name == "complete_reminder":
            rid = args["reminder_id"]
            rec = self.reminders.setdefault(rid, {"reminder_id": rid})
            rec["completed"] = True
            return {"status": "ok", "tool": tool_name, "record": rec}
        if tool_name == "delete_reminder":
            removed = self.reminders.pop(args["reminder_id"], None)
            return {"status": "ok", "tool": tool_name, "deleted": args["reminder_id"], "existed": removed is not None}

        if tool_name == "create_note":
            self._counters["NOTE"] += 1
            nid = f"NOTE{self._counters['NOTE']}"
            self.notes[nid] = {"note_id": nid, **copy.deepcopy(args)}
            return {"status": "ok", "tool": tool_name, "record": self.notes[nid]}
        if tool_name == "read_note":
            nid = args["note_id"]
            return {"status": "ok", "tool": tool_name, "record": self.notes.get(nid, {"note_id": nid, "content": "(simulated empty)"})}
        if tool_name == "update_note":
            nid = args["note_id"]
            rec = self.notes.setdefault(nid, {"note_id": nid})
            rec.update({k: v for k, v in args.items() if k != "note_id"})
            return {"status": "ok", "tool": tool_name, "record": rec}
        if tool_name == "delete_note":
            removed = self.notes.pop(args["note_id"], None)
            return {"status": "ok", "tool": tool_name, "deleted": args["note_id"], "existed": removed is not None}
        if tool_name == "search_notes":
            q = args["query"].lower()
            items = [v for v in self.notes.values() if q in v.get("title", "").lower() or q in v.get("content", "").lower()]
            return {"status": "ok", "tool": tool_name, "items": items}

        if tool_name == "create_task":
            self._counters["TSK"] += 1
            tid = f"TSK{self._counters['TSK']}"
            self.tasks[tid] = {"task_id": tid, "completed": False, **copy.deepcopy(args)}
            return {"status": "ok", "tool": tool_name, "record": self.tasks[tid]}
        if tool_name == "list_tasks":
            pr = args.get("priority")
            items = [v for v in self.tasks.values() if not pr or v.get("priority") == pr]
            return {"status": "ok", "tool": tool_name, "items": items}
        if tool_name == "update_task":
            tid = args["task_id"]
            rec = self.tasks.setdefault(tid, {"task_id": tid, "completed": False})
            rec.update({k: v for k, v in args.items() if k != "task_id"})
            return {"status": "ok", "tool": tool_name, "record": rec}
        if tool_name == "complete_task":
            tid = args["task_id"]
            rec = self.tasks.setdefault(tid, {"task_id": tid})
            rec["completed"] = True
            return {"status": "ok", "tool": tool_name, "record": rec}
        if tool_name == "delete_task":
            removed = self.tasks.pop(args["task_id"], None)
            return {"status": "ok", "tool": tool_name, "deleted": args["task_id"], "existed": removed is not None}

        if tool_name == "list_files":
            d = args.get("directory")
            paths = [p for p in self.files if not d or p.lower().startswith(d.lower().rstrip("/") + "/")]
            return {"status": "ok", "tool": tool_name, "files": paths}
        if tool_name == "search_files":
            q = args["query"].lower()
            d = args.get("directory")
            ft = args.get("file_type")
            matches = [
                p for p in self.files
                if q in p.lower()
                and (not d or p.lower().startswith(d.lower().rstrip("/") + "/"))
                and (not ft or p.lower().endswith("." + ft.lower().lstrip(".")))
            ]
            return {"status": "ok", "tool": tool_name, "files": matches}
        if tool_name == "read_file":
            fp = args["file_path"]
            return {"status": "ok", "tool": tool_name, "file_path": fp, "content": self.files.get(fp, "(simulated file content)")}
        if tool_name == "move_file":
            src, dst = args["source_path"], args["destination_path"]
            content = self.files.pop(src, "<moved placeholder>")
            self.files[dst] = content
            return {"status": "ok", "tool": tool_name, "source_path": src, "destination_path": dst}
        if tool_name == "rename_file":
            fp, new_name = args["file_path"], args["new_name"]
            content = self.files.pop(fp, "<renamed placeholder>")
            parent = str(Path(fp).parent)
            new_path = new_name if parent == "." else f"{parent}/{new_name}"
            self.files[new_path] = content
            return {"status": "ok", "tool": tool_name, "old_path": fp, "new_path": new_path}

        return {"status": "error", "error": f"Unhandled tool {tool_name}"}


class Pipeline:
    """DORA end-to-end routing, tool-calling, validation, and simulated execution pipeline."""

    def __init__(
        self,
        mode: PipelineMode = "full_dora",
        router: SemanticRouter | None = None,
        router_device: str = "cpu",
        router_threshold: float = 0.30,
        use_lora: bool = True,
        execute_tools: bool = True,
        short_circuit_conditional: bool = True,
        model=None,
        tokenizer=None,
    ) -> None:
        self.mode = mode
        self.execute_tools = execute_tools
        self.short_circuit_conditional = short_circuit_conditional
        self.tools = build_dora_tools()
        self.runtime = SimulatedToolRuntime()

        self.router: SemanticRouter | None = None
        if mode == "full_dora":
            self.router = router or SemanticRouter(
                confidence_threshold=router_threshold,
                device=router_device,
                verbose=False,
            )

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            self._load_executor(use_lora=use_lora)

    def _load_executor(self, use_lora: bool) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required to load Qwen2.5-3B-Instruct executor.")
        if use_lora:
            self.tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
            base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
            self.model = PeftModel.from_pretrained(base, ADAPTER_DIR)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            self.model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map={"": 0})
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()

    def warm_up(self) -> None:
        if self.router is not None:
            self.router.route("Warm up router query")
        self._run_executor("Create a note titled Warmup with content ok.")

    def _generative_route(self, text: str) -> tuple[str, float, str, float]:
        t0 = time.perf_counter()
        messages = [{"role": "user", "content": GEN_ROUTER_PROMPT.format(query=text)}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        with torch.inference_mode():
            if isinstance(self.model, PeftModel):
                with self.model.disable_adapter():
                    out = self.model.generate(**inputs, max_new_tokens=12, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
            else:
                out = self.model.generate(**inputs, max_new_tokens=12, do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        resp = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
        for cand in ("DIRECT", "CONDITIONAL", "DECOMPOSE"):
            if cand in resp:
                return cand, 1.0, "generative_qwen", lat_ms
        return "CONDITIONAL", 0.0, "generative_qwen_fallback", lat_ms

    def _run_executor(self, query_text: str) -> tuple[str, float]:
        messages = [
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": query_text},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=self.tools, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=DO_SAMPLE,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        raw = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
        return raw, lat_ms

    def handle(self, text: str) -> PipelineResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"text must be non-empty string; got {text!r}")

        t_total0 = time.perf_counter()
        stage_ms = {"router_ms": 0.0, "splitter_ms": 0.0, "executor_ms": 0.0, "runtime_ms": 0.0}

        # Stage 1: Route
        if self.mode == "full_dora":
            assert self.router is not None
            rr = self.router.route(text)
            route = rr.category
            route_method = rr.method
            route_score = rr.score
            stage_ms["router_ms"] = round(rr.latency_ms, 3)
        elif self.mode == "generative_router":
            route, route_score, route_method, r_ms = self._generative_route(text)
            stage_ms["router_ms"] = round(r_ms, 3)
        else:
            route = "SINGLE_AGENT"
            route_method = "bypass"
            route_score = 1.0

        # Stage 2: Split / Prepare queries for executor
        sub_queries = [text]
        if route == "DECOMPOSE":
            t_sp0 = time.perf_counter()
            sub_queries = split_compound_request(text)
            stage_ms["splitter_ms"] = round((time.perf_counter() - t_sp0) * 1000.0, 3)

        # Stage 3: Execute LLM (short-circuit CONDITIONAL by default so router abstention avoids 3B LLM call)
        raw_outputs: list[str] = []
        proposed_actions: list[dict[str, Any]] = []
        validated_actions: list[dict[str, Any]] = []
        validation_errors: list[str] = []
        needs_clarification = False
        clarification_message: str | None = None

        exec_ms_total = 0.0
        if route == "CONDITIONAL" and self.short_circuit_conditional:
            needs_clarification = True
            clarification_message = (
                "Could you please clarify your request or provide any missing details? "
                "(Supported domains: calendar, reminders, notes, tasks, and files.)"
            )
        else:
            for sub_q in sub_queries:
                raw, ex_ms = self._run_executor(sub_q)
                exec_ms_total += ex_ms
                raw_outputs.append(raw)
                calls = extract_tool_calls(raw)

                if route == "CONDITIONAL":
                    # Legacy path (short_circuit_conditional=False): blocks execution after LLM call
                    nl_msg = raw.split("<tool_call>")[0].replace("<|im_end|>", "").strip()
                    needs_clarification = True
                    clarification_message = nl_msg or "Could you please provide the missing details or clarify your request?"
                    proposed_actions.extend(calls)
                    continue

                if not calls:
                    nl_msg = raw.split("<tool_call>")[0].replace("<|im_end|>", "").strip()
                    needs_clarification = True
                    clarification_message = nl_msg
                else:
                    for c in calls:
                        proposed_actions.append(c)
                        ok, errs = validate_tool_call(c)
                        if ok:
                            validated_actions.append(c)
                        else:
                            validation_errors.extend(errs)

        stage_ms["executor_ms"] = round(exec_ms_total, 3)

        # Stage 4: Approval gate & simulated execution
        requires_approval = any(a["name"] in DESTRUCTIVE_TOOLS for a in validated_actions)
        exec_results: list[dict[str, Any]] = []
        if self.execute_tools and route != "CONDITIONAL" and validated_actions:
            t_rt0 = time.perf_counter()
            for act in validated_actions:
                exec_results.append(self.runtime.execute(act["name"], act["arguments"]))
            stage_ms["runtime_ms"] = round((time.perf_counter() - t_rt0) * 1000.0, 3)

        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 3)

        return PipelineResult(
            query=text,
            mode=self.mode,
            route=route,
            route_method=route_method,
            route_score=round(route_score, 4),
            sub_queries=sub_queries,
            proposed_actions=proposed_actions,
            validated_actions=validated_actions,
            validation_errors=validation_errors,
            needs_clarification=needs_clarification,
            clarification_message=clarification_message,
            requires_approval=requires_approval,
            results=exec_results,
            raw_executor_outputs=raw_outputs,
            per_stage_latency_ms=stage_ms,
            total_latency_ms=total_ms,
        )
