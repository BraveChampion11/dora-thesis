from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent

TRAINING_DIR = PROJECT_ROOT / "training"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
DATA_DIR = TRAINING_DIR / "datasets"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "dora_lora"
ADAPTER_DIR = CHECKPOINT_DIR / "best_adapter"

RESULTS_DIR = PROJECT_ROOT / "results"

# Model
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# Inference instructions
SYSTEM_MESSAGE = (
    "You are a personal productivity assistant. "
    "Use the available tools when the user's request contains "
    "sufficient information to execute an action. "
    "If required information is missing, do not call a tool. "
    "Ask the user a clear question to obtain the missing information. "
    "Do not invent information or arguments."
)

# Generation
MAX_NEW_TOKENS = 200
DO_SAMPLE = False

# Evaluation datasets
BENCHMARK_PATH = EVALUATION_DIR / "datasets" / "base_eval_50.json"
HELDOUT_PATH = DATA_DIR / "dora_test.jsonl"

# Training datasets
TRAIN_PATH = DATA_DIR / "dora_train.jsonl"
VALIDATION_PATH = DATA_DIR / "dora_validation.jsonl"
TOOLS_PATH = DATA_DIR / "dora_tools.jsonl"