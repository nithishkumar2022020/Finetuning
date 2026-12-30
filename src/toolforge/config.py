"""Canonical paths, deterministic seeds, QLoRA constants, and slice quotas."""

from __future__ import annotations

from pathlib import Path

# Deterministic seeds
DATA_SEED: int = 42
TRAIN_SEED: int = 3407

# Canonical repository paths
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PROJECT_ROOT: Path = REPO_ROOT
SCHEMAS_PATH: Path = REPO_ROOT / "schemas" / "schemas.json"
DESIGN_PATH: Path = REPO_ROOT / "DESIGN.json"
DATA_DIR: Path = REPO_ROOT / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
TRAIN_SPLIT_PATH: Path = PROCESSED_DATA_DIR / "train_2500.jsonl"
VAL_SPLIT_PATH: Path = PROCESSED_DATA_DIR / "val_150.jsonl"
TEST_SPLIT_PATH: Path = PROCESSED_DATA_DIR / "test_50.jsonl"
MANIFEST_PATH: Path = PROCESSED_DATA_DIR / "manifest.json"
ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
BENCHMARK_REPORT_PATH: Path = ARTIFACTS_DIR / "benchmark_report.json"
TRAINING_METRICS_PATH: Path = ARTIFACTS_DIR / "training_metrics.json"
DASHBOARD_DIR: Path = REPO_ROOT / "dashboard"
DASHBOARD_PUBLIC_DATA_DIR: Path = DASHBOARD_DIR / "public" / "data"
OUTPUTS_DIR: Path = REPO_ROOT / "outputs"

# Model & Hub identifiers
BASE_MODEL_ID: str = "Qwen/Qwen2.5-3B-Instruct"
QUANTIZED_MODEL_ID: str = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
DEFAULT_ADAPTER_REPO: str = "nithishkumar2022020/qwen2.5-3b-toolforge-qlora"

# LoRA & Qwen2.5-3B architecture constants
LORA_R: int = 16
LORA_ALPHA: int = 32
LORA_DROPOUT: int = 0
LORA_BIAS: str = "none"
TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
QWEN25_3B_NUM_LAYERS: int = 36
QWEN25_3B_HIDDEN_SIZE: int = 2048
QWEN25_3B_INTERMEDIATE_SIZE: int = 11008
QWEN25_3B_KV_DIM: int = 256
QWEN25_3B_VOCAB_SIZE: int = 151936
EXPECTED_FROZEN_PARAMS: int = 3_085_938_688
EXPECTED_TRAINABLE_PARAMS: int = 29_933_568
EXPECTED_TOTAL_PEFT_PARAMS: int = 3_115_872_256
EXPECTED_TRAINABLE_PCT: float = 0.960680

# Training, Token & Decoding budgets
MAX_SEQ_LENGTH: int = 2048
MAX_PROMPT_TOKEN_BUDGET: int = 1792
MAX_TOKEN_BUDGET: int = MAX_PROMPT_TOKEN_BUDGET
PER_DEVICE_TRAIN_BATCH_SIZE: int = 2
GRADIENT_ACCUMULATION_STEPS: int = 4
EFFECTIVE_BATCH_SIZE: int = 8
LEARNING_RATE: float = 2e-4
WARMUP_STEPS: int = 16
WARMUP_RATIO: float = 0.05
NUM_TRAIN_EPOCHS: float = 1.0
WEIGHT_DECAY: float = 0.01
MAX_GRAD_NORM: float = 1.0
OPTIMIZER_NAME: str = "adamw_8bit"
LR_SCHEDULER_TYPE: str = "cosine"
MAX_NEW_TOKENS: int = 512
EVAL_WARMUP_SAMPLES: int = 3

# AST Scorer & FastAPI Bridge Security limits
MAX_RAW_OUTPUT_BYTES: int = 65_536
MAX_AST_DEPTH: int = 16
FLOAT_TOLERANCE: float = 1e-6
SERVE_HOST: str = "127.0.0.1"
SERVE_PORT: int = 8000
MAX_REQUEST_BODY_BYTES: int = 32_768
SEMAPHORE_TIMEOUT_SEC: float = 25.0
RATE_LIMIT_MAX_REQUESTS: int = 12
RATE_LIMIT_WINDOW_SEC: int = 60

# Stratified Slice Names, Upstream Datasets & Exact Quotas
SLICE_NAMES: tuple[str, ...] = (
    "single_tool",
    "multi_tool_selection",
    "parallel_calls",
    "abstention",
)
UPSTREAM_DATASETS: tuple[str, ...] = (
    "Team-ACE/ToolACE",
    "glaiveai/glaive-function-calling-v2",
    "MadeAgents/xlam-irrelevance-7.5k",
    "NousResearch/hermes-function-calling-v1",
)
TRAIN_SLICE_QUOTAS: dict[str, int] = {
    "single_tool": 600,
    "multi_tool_selection": 700,
    "parallel_calls": 600,
    "abstention": 600,
}
TRAIN_SAMPLE_COUNT: int = 2500
VAL_SLICE_QUOTAS: dict[str, int] = {
    "single_tool": 36,
    "multi_tool_selection": 42,
    "parallel_calls": 36,
    "abstention": 36,
}
VAL_SAMPLE_COUNT: int = 150
TEST_SLICE_QUOTAS: dict[str, int] = {
    "single_tool": 12,
    "multi_tool_selection": 14,
    "parallel_calls": 12,
    "abstention": 12,
}
TEST_SAMPLE_COUNT: int = 50
SPLIT_QUOTAS: dict[str, dict[str, int]] = {
    "train": TRAIN_SLICE_QUOTAS,
    "val": VAL_SLICE_QUOTAS,
    "test": TEST_SLICE_QUOTAS,
}
