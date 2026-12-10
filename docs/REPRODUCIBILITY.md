# DORA Reproducibility Guide

## 1. Hardware & Software Environment

Verified from `results/env.json`:
- **OS / Architecture**: Linux (`x86_64`), 28 CPUs
- **GPU**: NVIDIA RTX 4000 Ada Generation (`20,475 MiB` VRAM, Compute Capability `8.9`, Driver `595.112.07`)
- **Python**: `3.11.18` (dependencies pinned in `requirements.txt`)
- **Core Libraries**: `torch==2.15.0` (CUDA `13.2`, cuDNN `92600`), `transformers==5.25.1`, `peft==0.22.0`, `bitsandbytes==0.50.2`, `trl==1.19.0`, `sentence-transformers==6.3.0`, `accelerate==1.16.0`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `matplotlib==3.11.2`

Setup:
```bash
python3.11 -m venv dora_env
source dora_env/bin/activate
pip install -r requirements.txt
```

---

## 2. Model & Training Configuration (`dora_config.py`, `training/train_dora_lora_fixed.py`)

- **Router Backbone**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim L2-normalized embeddings; `router/semantic_router.py`, fixed cosine threshold `0.30`; candidate `router/linear_head_router_v1.py` with `weight_decay=0.1`)
- **Executor Base Model**: `Qwen/Qwen2.5-3B-Instruct` (`float16` at inference, `max_new_tokens=200`, `do_sample=False` deterministic greedy decoding)
- **QLoRA Fine-Tuning Config** (`checkpoints/dora_lora/training_metrics.json`, `adapter_config.json`):
  - Training / Validation / Held-Out Splits: `640` / `80` / `80` (`training/datasets/dora_{train,validation,test}.jsonl`, `25` tools in `dora_tools.jsonl`)
  - LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, target modules `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
  - Optimization: `epochs=3`, `batch_size=1`, `gradient_accumulation_steps=8`, `lr=1e-4`, `weight_decay=0.01`, `warmup_ratio=0.05`, `seed=42`, assistant-only loss masking
  - **Best Checkpoint**: Epoch `1` (`train_loss=0.2059`, `validation_loss=0.1264` vs `0.1904` Epoch 2, `0.1991` Epoch 3) saved locally to `checkpoints/dora_lora/best_adapter/`. *(Note: `checkpoints/` — including the `114 MB` safetensors weights and `epoch_history.json` — is excluded from Git via `.gitignore`. A new clone must run `python training/train_dora_lora_fixed.py` to generate LoRA weights and `epoch_history.json` before running LoRA-dependent evaluations or regenerating `fig1_training_val_loss`; retraining may exhibit minor hardware/kernel variance and does not guarantee bit-exact checkpoint reproduction without re-verification.)*

---

## 3. Exact Reproduction Commands

All commands run from the repository root using Python `>=3.11` (`requirements.txt` pins the Linux/CUDA-13 reference freeze). Scripts guard against overwriting saved results (`FileExistsError`); pass a new `--out-tag` / `--run-tag` when re-running alongside committed `results/`. Base models (`Qwen/Qwen2.5-3B-Instruct`, `sentence-transformers/all-MiniLM-L6-v2`) require HuggingFace download/cache.

### A. Unit & Sanity Verification (CPU / Local Router)
```bash
python scripts/log_env.py
python router/semantic_router.py
python scripts/test_pipeline_unit.py
python evaluation/evaluate_router.py --mode unit
python scripts/ingest_blind_reviews_v6.py --self-test
```

### B. Standalone Executor Evaluation (`unified_v2`, CUDA GPU Required)
```bash
python evaluation/evaluate_lora_qwen.py --base-only --benchmark-only --run-tag unified_v2/base_qwen_50
python evaluation/evaluate_lora_qwen.py --benchmark-only --run-tag unified_v2/lora_qwen_50
python evaluation/evaluate_lora_qwen.py --base-only --heldout-only --run-tag unified_v2/base_qwen_heldout
python evaluation/evaluate_lora_qwen.py --heldout-only --run-tag unified_v2/lora_qwen_heldout
python scripts/export_unsupported_review.py
```

### C. Benchmark Curation, Annotation, Adjudication & Freezing
*(Public sanitized copy: `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl` preserves all `497` records and reference labels with `blind_item_id` stripped; raw `adjudicated_benchmark_v6.jsonl` is excluded via `.gitignore` and frozen locally in `benchmark_manifest.json`.)*
```bash
python scripts/prepare_benchmark_pool_v2.py
python scripts/run_llm_annotation_passes.py --pass-id 1 --batch-size 8
python scripts/run_llm_annotation_passes.py --pass-id 2 --batch-size 8
python scripts/normalize_and_adjudicate_v5.py
python scripts/repair_blind_files_v6.py
# After human labelling of in_domain_90_blind_v6.csv and clinc_blind_spotcheck_v6.csv:
python scripts/ingest_blind_reviews_v6.py \
  --ind-csv evaluation/router_benchmark/in_domain_90_blind_v6_labelled.csv \
  --cln-csv evaluation/router_benchmark/clinc_blind_spotcheck_v6_labelled.csv
python scripts/analyze_human_review_v6.py
python scripts/freeze_benchmark_v6.py
```

### D. Threshold Decision, Linear-Head CV & Final Router Test (`v6-frozen`)
```bash
python scripts/step2_threshold_decision.py
python scripts/step4_linear_head_experiment.py
python evaluation/evaluate_router.py --mode test --out-tag v6_final --threshold 0.30 --include-linear-head
```

### E. End-to-End Pipeline, Centroid-Dilution Validation & Final `v7` Candidate Comparison (`CUDA GPU`)
```bash
python scripts/test_pipeline_unit.py
python scripts/build_generalization_eval.py
# Historical baseline short-circuit pipeline run (v3_shortcircuit, v1 @ 0.30):
python evaluation/evaluate_pipeline_baselines.py --suite all --router-threshold 0.30 --out-tag v3_shortcircuit
python scripts/audit_clinc_test_tiers.py
# Validation-only architecture study & final v7 test run (v2_domain_subcentroids @ 0.40 vs v1_baseline @ 0.30):
python scripts/run_router_architecture_experiment.py
python scripts/run_final_test_evaluation_v7.py
```

### F. Figures & Diagrams
```bash
python scripts/generate_thesis_figures.py
```

---

## 4. Artifact Integrity Checksums (SHA-256)

- `evaluation/router_benchmark/adjudicated_benchmark_v6_public.jsonl`: Sanitized public copy of `adjudicated_benchmark_v6.jsonl` (`7082d3ccc11e7b777c27d6485aa1ba8a323e2f91cf31a063f20a699dcc855a08`, identical `497` records & labels with `blind_item_id` removed)
- `router/semantic_router.py`: `d15f74900e2483fd61663c181b4375ec25fa4f7f740434dfe202111e189a0e13`
- `router/linear_head_router_v1.py`: `c95bc75ce61fcaa5f2f68437e25309ad0f4f381c827ea65e80acf91c2a82c2fa`
- `router/linear_head_weights_v1.npz`: `af5970ff9fd4e7a8bea9f01e8a713755cd971e1f353837a05245a746e7621194`
- `evaluation/datasets/base_eval_50.json`: `902dba498dc2e410b83789bfa6cd6698f3ddbc24dd8673703d6abf97f8612d2b`
- `router/semantic_router_variants_v1.py`: `5f39d3db93f0bfb1f782f9bc5eeb79369c1d9186ca14fc9824652d36ea60c098`
- `dora/pipeline.py`: `23ff61551ffe8e0598f41931c6ea96ed38f0497af485c3e2f458b327baf7d4ec`
- `evaluation/datasets/generalization_eval_45.json`: `6d1087629b8e1e8c0c789399d6333f86f9318a77d92aaaa7dcaaf02523c22965` (also recorded in `results/final_test_evaluation_v7_candidate/reproducibility_metadata.json`)
- Full frozen file & restricted-file SHA-256 inventory: `evaluation/router_benchmark/benchmark_manifest.json`
