# DORA — System Architecture

## 1. End-to-End Architecture

![DORA System Architecture](../outputs/diagrams/01_system_architecture.png)

Additional architectural views: [Router Architecture](../outputs/diagrams/02_router_architecture.png) · [Request Sequence](../outputs/diagrams/03_sequence_diagram.png) · [Decision Tree](../outputs/diagrams/04_decision_tree.png) · [Deployment Profile](../outputs/diagrams/05_deployment_diagram.png) · [Benchmark Pipeline](../outputs/diagrams/06_benchmark_pipeline.png)

Source: `dora/pipeline.py`, `router/semantic_router.py`, `evaluation/schemas/tool_schemas.py`

### Stage 1: Discriminative Semantic Router (`router/semantic_router.py`, `router/semantic_router_variants_v1.py`)
- **Keyword Pre-Check:** Matches whole-word conjunctive markers (`DECOMPOSE_MARKERS`: `\band\b`, `\balso\b`, `\bthen\b`, `\bplus\b`, `\bas well as\b`, `\badditionally\b`, `\bafter that\b`, `\bat the same time\b`). A match immediately routes to `DECOMPOSE` (`score=0.0`, `method="keyword"`, `< 0.01 ms`).
- **Prototype Embedding Classification:** Encodes the query with frozen `all-MiniLM-L6-v2` (384-dim, L2-normalized):
  - **Baseline (`v1_baseline`, `th = 0.30`):** Single L2-normalized mean centroid per class (`DIRECT_ANCHORS` `39`, `CONDITIONAL_ANCHORS` `10`, `DECOMPOSE_ANCHORS` `10`).
  - **Final Candidate (`v2_domain_subcentroids`, `th = 0.40`):** Partitions the exact same `39` `DIRECT_ANCHORS` into `5` domain sub-centroids (`Calendar: 10`, `Reminders: 6`, `Tasks: 6`, `Notes: 4`, `Files: 13`) and scores `DIRECT` via `max` domain cosine similarity, leaving `CONDITIONAL` and `DECOMPOSE` prototypes unchanged.
- **Confidence Gate:** If `best_score >= threshold` (`0.30` baseline, `0.40` candidate), assigns `argmax` category; otherwise falls back to `CONDITIONAL`.

### Stage 2: Route-Specific Handling & Splitter (`dora/pipeline.py`)
- **`DIRECT`**: Passes `[query]` unchanged to the Qwen2.5-3B+LoRA executor.
- **`DECOMPOSE`**: Runs `split_compound_request()`—a deterministic regex splitter handling semicolons, multi-word markers (`and then`, `and also`, `after that`, `as well as`), `\band <action_verb>\b`, multi-sentence boundaries, and comma+verb clauses—while protecting noun-phrase conjunctions (e.g., `"research and development"` remains a single chunk). Sub-queries run sequentially through the executor.
- **`CONDITIONAL` Short-Circuit (`short_circuit_conditional=True`, default after Task 1 repair)**: Avoids invoking `_run_executor()` entirely (`executor_ms = 0.0`), returns `needs_clarification=True` with a safe clarification template, leaves `proposed_actions = []`, `validated_actions = []`, and `results = []`, ensuring zero unintended LLM latency or tool execution. *(Legacy `short_circuit_conditional=False` runs the executor for diagnostics while blocking validation/execution.)*

### Stage 3: On-Device Executor (`dora_config.py`, `checkpoints/dora_lora/best_adapter`)
- **Model:** `Qwen/Qwen2.5-3B-Instruct` (`float16`) + Epoch-1 QLoRA adapter (`r=16`, `lora_alpha=32`, all attention & MLP linear projections), deterministic greedy decoding (`do_sample=False`, `max_new_tokens=200`).
- **Tool Interface:** Exact 25-tool OpenAI-style function definitions matching training (`training/datasets/dora_tools.jsonl`) across `Calendar`, `Reminders`, `Notes`, `Tasks`, and `Files` (`5` tools per domain). Extracts `<tool_call>{...}</tool_call>` JSON blocks.

### Stage 4: Schema Validation, Approval Flag & Simulated Runtime (`dora/pipeline.py`)
- **`validate_tool_call()`:** Enforces `TOOL_SCHEMAS` required/optional fields, `YYYY-MM-DD` dates, `HH:MM` 24-hour times, `priority in {"low", "medium", "high"}`, and requiring at least one modified attribute on `update_*` calls.
- **`requires_approval`:** Flags any validated call in `DESTRUCTIVE_TOOLS` (`delete_event`, `delete_reminder`, `delete_note`, `delete_task`, `move_file`, `rename_file`).
- **`SimulatedToolRuntime`:** Deterministic stateful in-memory store executing validated calls without OS/database side effects (`Future Work`: live SQLite/OS backend).

---

## 2. Pipeline Modes Evaluated (`evaluation/evaluate_pipeline_baselines.py`)

| Mode | Router | Splitter | Executor | Safety Gate | Purpose |
|---|---|---|---|---|---|
| `full_dora` *(Baseline `v1 @ 0.30` / Candidate `v2 @ 0.40`)* | MiniLM `SemanticRouter` (`0.30`) or `v2_domain_subcentroids` (`0.40`) | `split_compound_request` | `Qwen2.5-3B` (`float16`) + Epoch-1 LoRA | `CONDITIONAL` short-circuit + schema validator | Proposed DORA baseline & final candidate configurations |
| `generative_router` *(Baseline A)* | Zero-shot `Qwen2.5-3B` (adapter disabled) | `split_compound_request` | `Qwen2.5-3B` + Epoch-1 LoRA | `CONDITIONAL` short-circuit + schema validator | Generative vs discriminative routing baseline |
| `single_agent` *(Baseline B)* | None (`bypass`) | None | `Qwen2.5-3B` + Epoch-1 LoRA (or Base) over all 25 tools | Schema validator only | End-to-end tool-calling without external router |
