# Step 4: Frozen-MiniLM Linear Head Router Experiment (v1)

- **Decision:** **`ADOPT_AS_ALTERNATIVE_FOR_TEST`** (Runtime: `7.21s`, strictly within 2h cap).
- **Architecture:** Frozen all-MiniLM-L6-v2 (384-dim L2-normalized) + PyTorch nn.Linear(384, 3)
- **Module:** `router/linear_head_router_v1.py` (`SHA-256: c95bc75ce61fcaa5f2f68437e25309ad0f4f381c827ea65e80acf91c2a82c2fa`)
- **Weights:** `router/linear_head_weights_v1.npz` (`SHA-256: af5970ff9fd4e7a8bea9f01e8a713755cd971e1f353837a05245a746e7621194`)

## Label Derivation & Limitations
- `dora_train.jsonl` (`n=640`): derived exclusively from assistant `tool_calls` length and `category` field (`360` `DIRECT`, `80` `DECOMPOSE`, `200` `CONDITIONAL`). Zero router, Qwen, or LLM pseudo-labels used.
- **Limitation:** `dora_train.jsonl` consists of synthetic template variations (`104` scenario groups) without `non_action_or_query` conversational chatter; therefore out-of-domain generalization still relies heavily on validation CLINC items in grouped CV.
- **Grouped CV Deduplication (`cos >= 0.80` + base groups):** `{'n_items': 803, 'base_groups': 267, 'merged_connected_components': 248, 'text_duplicate_merges': 0, 'cosine_ge_0.80_merges': 19, 'cross_source_merges': 1}`.

## Validation Comparison (OOF Linear Head vs. Prototype SemanticRouter @ 0.30)
- **Selected Linear Head Config:** `weight_decay=0.1`, `class_weight=uniform`, `prob_threshold=0.0`

| Router | In-Domain Val Macro-F1 (n=30) | In-Domain Val Acc | CLINC Val Macro-F1 (n=133) | CLINC Val Acc | Mean Track Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Prototype `SemanticRouter` (`0.30`) | `0.4749` | `50.00%` | `0.3243` | `94.74%` | `0.3996` |
| Candidate `LinearHeadRouterV1` (5-fold OOF) | `0.5021` | `50.00%` | `0.3243` | `94.74%` | `0.4132` |
