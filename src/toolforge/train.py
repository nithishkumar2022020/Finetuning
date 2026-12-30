"""Qwen2.5-3B 4-bit QLoRA training pipeline (Unsloth primary + PEFT/TRL CUDA fallback)."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema
from referencing import Registry, Resource

from toolforge import config
from toolforge.prompts import build_messages, render_chatml, serialize_calls

# Pin single GPU on multi-GPU hosts (e.g., Kaggle T4 x2) before importing unsloth or torch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

TARGET_MODULES: list[str] = list(config.TARGET_MODULES)
CHATML_USER_PART: str = "<|im_start|>user\n"
CHATML_ASSISTANT_PART: str = "<|im_start|>assistant\n"
CHATML_IM_START: str = "<|im_start|>"
CHATML_IM_END: str = "<|im_end|>"
CHATML_ENDOFTEXT: str = "<|endoftext|>"
DEFAULT_LORA_OUTPUT_DIR: Path = config.OUTPUTS_DIR / "toolforge-qwen25-3b-lora"


def compute_qwen25_3b_lora_math(
    r: int = config.LORA_R,
    lora_alpha: int = config.LORA_ALPHA,
    lora_dropout: float = float(config.LORA_DROPOUT),
) -> dict[str, Any]:
    """Compute exact frozen and trainable parameter counts for Qwen/Qwen2.5-3B-Instruct QLoRA."""
    if r < 1:
        raise ValueError(f"LoRA rank r must be >= 1, got {r}")
    if lora_alpha < 1:
        raise ValueError(f"lora_alpha must be >= 1, got {lora_alpha}")
    if not (0.0 <= lora_dropout <= 1.0):
        raise ValueError(f"lora_dropout must be within [0.0, 1.0], got {lora_dropout}")

    num_layers = config.QWEN25_3B_NUM_LAYERS  # 36
    hidden_size = config.QWEN25_3B_HIDDEN_SIZE  # 2048
    intermediate_size = config.QWEN25_3B_INTERMEDIATE_SIZE  # 11008
    kv_dim = config.QWEN25_3B_KV_DIM  # 256 (N_kv=2 * head_dim=128)
    vocab_size = config.QWEN25_3B_VOCAB_SIZE  # 151936 (tie_word_embeddings=True)

    # Frozen Qwen2.5-3B-Instruct base parameter accounting
    embed_params = vocab_size * hidden_size  # 311,164,928 (lm_head tied -> +0)
    q_proj_base = hidden_size * hidden_size + hidden_size  # weight + Q bias
    k_proj_base = kv_dim * hidden_size + kv_dim  # weight + K bias
    v_proj_base = kv_dim * hidden_size + kv_dim  # weight + V bias
    o_proj_base = hidden_size * hidden_size  # bias=False
    mlp_proj_base = intermediate_size * hidden_size  # gate_proj, up_proj, down_proj (bias=False)
    layernorms_per_layer = 2 * hidden_size  # input_layernorm + post_attention_layernorm
    final_norm_params = hidden_size

    per_layer_frozen = (
        q_proj_base
        + k_proj_base
        + v_proj_base
        + o_proj_base
        + 3 * mlp_proj_base
        + layernorms_per_layer
    )
    non_embedding_frozen = num_layers * per_layer_frozen + final_norm_params
    frozen_base_params = embed_params + non_embedding_frozen
    assert frozen_base_params == config.EXPECTED_FROZEN_PARAMS, (
        f"Expected {config.EXPECTED_FROZEN_PARAMS} frozen base params, got {frozen_base_params}"
    )

    module_dims: dict[str, tuple[int, int]] = {
        "q_proj": (hidden_size, hidden_size),
        "k_proj": (hidden_size, kv_dim),
        "v_proj": (hidden_size, kv_dim),
        "o_proj": (hidden_size, hidden_size),
        "gate_proj": (hidden_size, intermediate_size),
        "up_proj": (hidden_size, intermediate_size),
        "down_proj": (intermediate_size, hidden_size),
    }

    per_layer_by_module = {name: r * (d_in + d_out) for name, (d_in, d_out) in module_dims.items()}
    per_layer_lora_params = sum(per_layer_by_module[m] for m in TARGET_MODULES)
    per_module_total_params = {m: per_layer_by_module[m] * num_layers for m in TARGET_MODULES}
    trainable_params = per_layer_lora_params * num_layers

    if r == config.LORA_R:
        assert trainable_params == config.EXPECTED_TRAINABLE_PARAMS, (
            f"Expected {config.EXPECTED_TRAINABLE_PARAMS} trainable params, got {trainable_params}"
        )

    total_params = frozen_base_params + trainable_params
    if r == config.LORA_R:
        assert total_params == config.EXPECTED_TOTAL_PEFT_PARAMS, (
            f"Expected {config.EXPECTED_TOTAL_PEFT_PARAMS} total PEFT params, got {total_params}"
        )

    trainable_pct = round(trainable_params / total_params * 100.0, 6)
    adapter_fp16_bytes = trainable_params * 2
    adapter_fp16_mib = round(adapter_fp16_bytes / (1024.0 * 1024.0), 2)

    return {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": float(lora_dropout),
        "bias": config.LORA_BIAS,
        "target_modules": list(TARGET_MODULES),
        "num_hidden_layers": num_layers,
        "per_layer_lora_params": per_layer_lora_params,
        "per_module_params": per_module_total_params,
        "frozen_base_params": frozen_base_params,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "adapter_fp16_bytes": adapter_fp16_bytes,
        "adapter_fp16_mib": adapter_fp16_mib,
    }


def build_lora_config_telemetry(lora_math: dict[str, Any]) -> dict[str, Any]:
    """Extract strict LoraConfigTelemetry object conforming to schemas.json."""
    return {
        "r": int(lora_math["r"]),
        "lora_alpha": int(lora_math["lora_alpha"]),
        "lora_dropout": float(lora_math["lora_dropout"]),
        "bias": str(lora_math["bias"]),
        "target_modules": list(lora_math["target_modules"]),
        "trainable_params": int(lora_math["trainable_params"]),
        "total_params": int(lora_math["total_params"]),
        "trainable_pct": float(lora_math["trainable_pct"]),
    }


def _tokenize_chatml_deterministic_cpu(text: str) -> list[int]:
    """Deterministic special-token-aware CPU fallback tokenizer for offline verification."""
    special_map = (
        (CHATML_ENDOFTEXT, 151643),
        (CHATML_IM_START, 151644),
        (CHATML_IM_END, 151645),
    )
    tokens: list[int] = []
    idx = 0
    n = len(text)
    while idx < n:
        matched = False
        for literal, tok_id in special_map:
            if text.startswith(literal, idx):
                tokens.append(tok_id)
                idx += len(literal)
                matched = True
                break
        if not matched:
            for b in text[idx].encode("utf-8"):
                tokens.append(256 + int(b))
            idx += 1
    return tokens


def compute_completion_only_labels(
    input_ids: list[int],
    response_token_ids: list[int],
) -> list[int]:
    """Build completion-only cross-entropy labels (-100 up through <|im_start|>assistant\\n).

    Supports `response_token_ids` passed either as:
    1. The assistant completion token suffix at the end of `input_ids`, or
    2. The `<|im_start|>assistant\\n` boundary marker subsequence preceding the completion.
    """
    if not input_ids:
        raise ValueError("input_ids must be non-empty")
    if not response_token_ids:
        raise ValueError("response_token_ids must be non-empty")
    if len(response_token_ids) >= len(input_ids):
        raise ValueError(
            "response_token_ids must be strictly shorter than input_ids so prompt tokens are masked"
        )

    seq_len = len(input_ids)
    resp_len = len(response_token_ids)
    mask_prefix_len: int | None = None

    # Case 1: response_token_ids is the assistant completion suffix at the end of input_ids.
    if input_ids[seq_len - resp_len :] == response_token_ids:
        mask_prefix_len = seq_len - resp_len
    else:
        # Case 2: response_token_ids is the `<|im_start|>assistant\n` response header marker.
        for start in range(seq_len - resp_len - 1, -1, -1):
            if input_ids[start : start + resp_len] == response_token_ids:
                mask_prefix_len = start + resp_len
                break

    if mask_prefix_len is None or mask_prefix_len <= 0 or mask_prefix_len >= seq_len:
        raise ValueError(
            "response_token_ids not found as a valid completion suffix or response header in input_ids"
        )

    labels = [-100] * mask_prefix_len + [int(tok) for tok in input_ids[mask_prefix_len:]]
    if any(tok < 0 for tok in labels[mask_prefix_len:]):
        raise ValueError("Active completion token IDs must be non-negative integers")
    assert sum(1 for x in labels if x != -100) > 0
    return labels


def format_chatml_training_example(
    sample: dict[str, Any],
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Render canonical ChatML training text, prompt-completion split, and -100 loss mask."""
    user_query = str(sample["user_query"])
    tools = list(sample["tools"])
    expected_calls = list(sample["expected_calls"])

    full_messages = build_messages(user_query, tools, expected_calls)
    prompt_messages = build_messages(user_query, tools, None)

    text = render_chatml(full_messages, add_generation_prompt=False, tokenizer=tokenizer)
    prompt = render_chatml(prompt_messages, add_generation_prompt=True, tokenizer=tokenizer)

    if not prompt.endswith(CHATML_ASSISTANT_PART):
        raise ValueError("Rendered ChatML prompt must end with '<|im_start|>assistant\\n'")
    if not text.startswith(prompt):
        raise ValueError("Full ChatML sequence must start with exact rendered prompt prefix")

    completion = text[len(prompt) :]
    expected_json = serialize_calls(expected_calls)
    if not completion.startswith(expected_json) or CHATML_IM_END not in completion:
        raise ValueError("ChatML completion does not match canonical serialized tool calls")

    if tokenizer is not None and hasattr(tokenizer, "encode"):
        prompt_ids = [int(x) for x in tokenizer.encode(prompt, add_special_tokens=False)]
        completion_ids = [int(x) for x in tokenizer.encode(completion, add_special_tokens=False)]
        header_ids = [
            int(x) for x in tokenizer.encode(CHATML_ASSISTANT_PART, add_special_tokens=False)
        ]
    else:
        prompt_ids = _tokenize_chatml_deterministic_cpu(prompt)
        completion_ids = _tokenize_chatml_deterministic_cpu(completion)
        header_ids = _tokenize_chatml_deterministic_cpu(CHATML_ASSISTANT_PART)

    input_ids = prompt_ids + completion_ids
    labels = compute_completion_only_labels(input_ids, completion_ids)
    labels_via_marker = compute_completion_only_labels(input_ids, header_ids)
    assert labels == labels_via_marker

    masked_count = sum(1 for x in labels if x == -100)
    active_count = sum(1 for x in labels if x != -100)
    assert masked_count == len(prompt_ids) and masked_count > 0
    assert active_count == len(completion_ids) and active_count > 0

    return {
        "messages": full_messages,
        "text": text,
        "prompt": prompt,
        "completion": completion,
        "input_ids": input_ids,
        "response_token_ids": completion_ids,
        "assistant_header_token_ids": header_ids,
        "labels": labels,
        "masked_prompt_tokens": masked_count,
        "active_completion_tokens": active_count,
    }


class TelemetryCollectorCallback:
    """Captures finite RFC-8259-safe step-level train/eval metrics matching schemas.json [D5].

    Avoids importing `transformers` at module import time so `unsloth` can always be
    imported first on GPU; implements standard `TrainerCallback` hook stubs and wraps
    into a native `transformers.TrainerCallback` subclass when attached to `SFTTrainer`.
    """

    def __init__(self) -> None:
        self.train_steps: list[dict[str, Any]] = []
        self.eval_steps: list[dict[str, Any]] = []

    def on_init_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_epoch_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_substep_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_predict(self, args: Any, control: Any, metrics: Any, state: Any, **kwargs: Any) -> None:
        return None

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        return None

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        step = int(getattr(state, "global_step", 0) or 0)
        if not logs or step < 1:
            return

        raw_epoch = float(getattr(state, "epoch", 0.0) or 0.0)
        safe_epoch = round(max(0.0, raw_epoch), 4) if math.isfinite(raw_epoch) else 0.0

        if "loss" in logs and "learning_rate" in logs:
            raw_loss = float(logs["loss"])
            raw_lr = float(logs["learning_rate"])
            if not (math.isfinite(raw_loss) and math.isfinite(raw_lr)):
                raise RuntimeError(
                    f"Non-finite training telemetry at step {step}: loss={raw_loss}, lr={raw_lr}"
                )
            raw_gn_obj = logs.get("grad_norm", 0.0)
            raw_gn = 0.0 if raw_gn_obj is None else float(raw_gn_obj)
            safe_gn = round(max(0.0, raw_gn), 6) if math.isfinite(raw_gn) else 0.0
            self.train_steps.append(
                {
                    "step": step,
                    "epoch": safe_epoch,
                    "loss": round(max(0.0, raw_loss), 6),
                    "grad_norm": safe_gn,
                    "lr": max(0.0, raw_lr),
                }
            )

        if "eval_loss" in logs:
            raw_eval_loss = float(logs["eval_loss"])
            if not math.isfinite(raw_eval_loss):
                raise RuntimeError(
                    f"Non-finite validation eval_loss at step {step}: {raw_eval_loss}"
                )
            self.eval_steps.append(
                {
                    "step": step,
                    "epoch": safe_epoch,
                    "eval_loss": round(max(0.0, raw_eval_loss), 6),
                }
            )


def _bind_hf_trainer_callback(
    collector: TelemetryCollectorCallback,
    trainer_callback_cls: type[Any],
) -> Any:
    """Wrap TelemetryCollectorCallback as an instance of transformers.TrainerCallback."""

    class _BoundTrainerCallback(trainer_callback_cls):  # type: ignore[valid-type,misc]
        def on_log(
            self,
            args: Any,
            state: Any,
            control: Any,
            logs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            collector.on_log(args, state, control, logs=logs, **kwargs)

    return _BoundTrainerCallback()


def _build_sft_config_kwargs(
    sft_config_cls: Any,
    output_dir: Path,
    *,
    max_seq_length: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    warmup_steps: int,
    num_train_epochs: float,
    max_steps: int,
    bf16_supported: bool,
    seed: int,
    use_completion_only_flag: bool,
    logging_steps: int = 5,
    eval_steps: int = 50,
    save_steps: int = 100,
) -> dict[str, Any]:
    """Construct version-compatible SFTConfig kwargs via inspect.signature."""
    sig_params = inspect.signature(sft_config_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "eval_strategy": "steps",
        "packing": False,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "lr_scheduler_type": config.LR_SCHEDULER_TYPE,
        "warmup_steps": warmup_steps,
        "num_train_epochs": num_train_epochs,
        "weight_decay": config.WEIGHT_DECAY,
        "max_grad_norm": config.MAX_GRAD_NORM,
        "optim": config.OPTIMIZER_NAME,
        "fp16": not bf16_supported,
        "bf16": bf16_supported,
        "logging_steps": logging_steps,
        "eval_steps": eval_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": 2,
        "seed": seed,
        "data_seed": seed,
        "report_to": "none",
    }
    if max_steps > 0:
        kwargs["max_steps"] = max_steps

    if "max_length" in sig_params:
        kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in sig_params:
        kwargs["max_seq_length"] = max_seq_length

    if use_completion_only_flag and "completion_only_loss" in sig_params:
        kwargs["completion_only_loss"] = True

    return kwargs


def _build_sft_trainer_kwargs(
    sft_trainer_cls: Any,
    *,
    model: Any,
    tokenizer: Any,
    train_dataset: Any,
    eval_dataset: Any,
    sft_args: Any,
    callbacks: list[Any],
    dataset_text_field: str | None = None,
) -> dict[str, Any]:
    """Construct version-compatible SFTTrainer kwargs via inspect.signature."""
    sig_params = inspect.signature(sft_trainer_cls.__init__).parameters
    kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "args": sft_args,
        "callbacks": callbacks,
    }
    if "processing_class" in sig_params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in sig_params:
        kwargs["tokenizer"] = tokenizer

    if dataset_text_field is not None and "dataset_text_field" in sig_params:
        kwargs["dataset_text_field"] = dataset_text_field

    return kwargs


def load_jsonl_split_and_sha256(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load JSONL dataset rows and compute lowercase 64-hex SHA-256 of raw file bytes."""
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    return rows, digest


def build_training_metrics_payload(
    *,
    is_placeholder: bool,
    run_id: str,
    adapter_repo_id: str,
    seed: int,
    gpu_name: str,
    compute_dtype: str,
    wall_time_sec: float,
    peak_train_vram_mb: float,
    train_samples: int,
    val_samples: int,
    train_sha256: str,
    val_sha256: str,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    learning_rate: float,
    warmup_steps: int,
    num_train_epochs: float,
    max_seq_length: int,
    lora_math: dict[str, Any],
    train_steps: list[dict[str, Any]],
    eval_steps: list[dict[str, Any]],
    created_at: str | None = None,
) -> dict[str, Any]:
    """Assemble strict TrainingMetrics payload matching schemas.json#/$defs/TrainingMetrics."""
    if compute_dtype not in ("float16", "bfloat16"):
        raise ValueError(f"compute_dtype must be 'float16' or 'bfloat16', got {compute_dtype!r}")

    timestamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_batch_size = per_device_train_batch_size * gradient_accumulation_steps

    return {
        "is_placeholder": bool(is_placeholder),
        "run_id": run_id,
        "created_at": timestamp,
        "base_model": config.BASE_MODEL_ID,
        "quantized_model_id": config.QUANTIZED_MODEL_ID,
        "adapter_repo_id": adapter_repo_id,
        "seed": int(seed),
        "gpu_name": gpu_name,
        "compute_dtype": compute_dtype,
        "wall_time_sec": round(max(0.0, float(wall_time_sec)), 2),
        "peak_train_vram_mb": round(max(0.0, float(peak_train_vram_mb)), 2),
        "dataset_stats": {
            "train_samples": int(train_samples),
            "val_samples": int(val_samples),
            "train_sha256": train_sha256,
            "val_sha256": val_sha256,
        },
        "hyperparameters": {
            "per_device_train_batch_size": int(per_device_train_batch_size),
            "gradient_accumulation_steps": int(gradient_accumulation_steps),
            "effective_batch_size": int(effective_batch_size),
            "learning_rate": float(learning_rate),
            "lr_scheduler_type": config.LR_SCHEDULER_TYPE,
            "warmup_ratio": float(config.WARMUP_RATIO),
            "warmup_steps": int(warmup_steps),
            "num_train_epochs": float(num_train_epochs),
            "weight_decay": float(config.WEIGHT_DECAY),
            "max_grad_norm": float(config.MAX_GRAD_NORM),
            "optim": config.OPTIMIZER_NAME,
            "max_seq_length": int(max_seq_length),
            "completion_only_loss": True,
        },
        "lora_config": build_lora_config_telemetry(lora_math),
        "train_steps": train_steps,
        "eval_steps": eval_steps,
    }


def validate_and_serialize_training_metrics(
    payload: dict[str, Any],
    schemas_path: Path = config.SCHEMAS_PATH,
) -> str:
    """Validate payload against Draft 2020-12 TrainingMetrics schema and dump RFC-8259 JSON."""
    raw_schema = json.loads(schemas_path.read_text(encoding="utf-8"))
    resource = Resource.from_contents(raw_schema)
    schema_id = str(raw_schema.get("$id", "https://toolforge.dev/schemas/v1/schemas.json"))
    registry = Registry().with_resource(schema_id, resource)
    validator = jsonschema.Draft202012Validator(
        {"$ref": f"{schema_id}#/$defs/TrainingMetrics"},
        registry=registry,
    )
    validator.validate(payload)
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _synthetic_dry_run_samples() -> list[dict[str, Any]]:
    """Deterministic fallback samples when processed splits have not been curated yet."""
    return [
        {
            "id": "tf_train_0001",
            "slice": "single_tool",
            "source_dataset": "glaiveai/glaive-function-calling-v2",
            "source_row_id": "dry_run_0",
            "user_query": "Fetch quarterly revenue and gross margin for NVDA.",
            "tools": [
                {
                    "name": "get_stock_fundamentals",
                    "description": "Retrieve fundamental financial metrics for an equity ticker.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ticker": {"type": "string"},
                            "period": {"type": "string", "enum": ["annual", "quarterly"]},
                            "metrics": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["ticker", "period", "metrics"],
                        "additionalProperties": False,
                    },
                }
            ],
            "expected_calls": [
                {
                    "name": "get_stock_fundamentals",
                    "arguments": {
                        "ticker": "NVDA",
                        "period": "quarterly",
                        "metrics": ["revenue", "gross_margin"],
                    },
                }
            ],
        },
        {
            "id": "tf_train_0002",
            "slice": "abstention",
            "source_dataset": "MadeAgents/xlam-irrelevance-7.5k",
            "source_row_id": "dry_run_1",
            "user_query": "How long should I proof sourdough bread in a cold refrigerator?",
            "tools": [
                {
                    "name": "get_fx_rate",
                    "description": "Fetch spot foreign exchange rate between two ISO currency codes.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "base": {"type": "string"},
                            "quote": {"type": "string"},
                        },
                        "required": ["base", "quote"],
                        "additionalProperties": False,
                    },
                }
            ],
            "expected_calls": [],
        },
    ]


@dataclass(frozen=True)
class _MockTrainerState:
    global_step: int
    epoch: float


def run_dry_run_cpu(
    *,
    train_path: Path = config.TRAIN_SPLIT_PATH,
    val_path: Path = config.VAL_SPLIT_PATH,
    schemas_path: Path = config.SCHEMAS_PATH,
    adapter_repo_id: str = config.DEFAULT_ADAPTER_REPO,
    metrics_out: Path | None = None,
    r: int = config.LORA_R,
    lora_alpha: int = config.LORA_ALPHA,
    lora_dropout: float = float(config.LORA_DROPOUT),
) -> dict[str, Any]:
    """Execute 100% CPU-testable QLoRA math, ChatML masking, callback, and schema self-checks."""
    t0 = time.perf_counter()
    lora_math = compute_qwen25_3b_lora_math(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)

    if train_path.is_file() and val_path.is_file():
        train_rows, train_sha = load_jsonl_split_and_sha256(train_path)
        val_rows, val_sha = load_jsonl_split_and_sha256(val_path)
        sample_source = "curated_jsonl"
        probe_samples = train_rows[:2] if len(train_rows) >= 2 else train_rows
        train_count = len(train_rows)
        val_count = len(val_rows)
    else:
        probe_samples = _synthetic_dry_run_samples()
        raw_synth = json.dumps(probe_samples, sort_keys=True, separators=(",", ":")).encode("utf-8")
        train_sha = hashlib.sha256(b"train:" + raw_synth).hexdigest()
        val_sha = hashlib.sha256(b"val:" + raw_synth).hexdigest()
        sample_source = "synthetic_fallback"
        train_count = config.TRAIN_SAMPLE_COUNT
        val_count = config.VAL_SAMPLE_COUNT

    formatted_examples = [format_chatml_training_example(s, tokenizer=None) for s in probe_samples]
    first_ex = formatted_examples[0]
    assert first_ex["masked_prompt_tokens"] > 0
    assert first_ex["active_completion_tokens"] > 0

    # Verify TelemetryCollectorCallback finite checks & FP16 overflow grad_norm coercion [D5]
    collector = TelemetryCollectorCallback()
    collector.on_log(
        None,
        _MockTrainerState(global_step=0, epoch=0.0),
        None,
        logs={"loss": 1.5, "learning_rate": 1e-4},
    )
    assert len(collector.train_steps) == 0

    collector.on_log(
        None,
        _MockTrainerState(global_step=5, epoch=0.016),
        None,
        logs={"loss": 1.1842, "grad_norm": float("nan"), "learning_rate": 6.25e-5},
    )
    collector.on_log(
        None,
        _MockTrainerState(global_step=50, epoch=0.16),
        None,
        logs={"loss": 0.4125, "grad_norm": float("inf"), "learning_rate": 1.92e-4},
    )
    collector.on_log(
        None,
        _MockTrainerState(global_step=50, epoch=0.16),
        None,
        logs={"eval_loss": 0.3984},
    )
    assert collector.train_steps[0]["grad_norm"] == 0.0
    assert collector.train_steps[1]["grad_norm"] == 0.0

    # Verify non-finite loss and eval_loss raise RuntimeError immediately
    nan_loss_rejected = False
    try:
        collector.on_log(
            None,
            _MockTrainerState(global_step=10, epoch=0.032),
            None,
            logs={"loss": float("nan"), "learning_rate": 1e-4},
        )
    except RuntimeError:
        nan_loss_rejected = True
    assert nan_loss_rejected, "TelemetryCollectorCallback failed to reject NaN loss"

    inf_eval_rejected = False
    try:
        collector.on_log(
            None,
            _MockTrainerState(global_step=100, epoch=0.32),
            None,
            logs={"eval_loss": float("inf")},
        )
    except RuntimeError:
        inf_eval_rejected = True
    assert inf_eval_rejected, "TelemetryCollectorCallback failed to reject Inf eval_loss"

    elapsed = time.perf_counter() - t0
    metrics_payload = build_training_metrics_payload(
        is_placeholder=True,
        run_id=f"dryrun_cpu_seed{config.TRAIN_SEED}",
        adapter_repo_id=adapter_repo_id,
        seed=config.TRAIN_SEED,
        gpu_name="CPU Dry-Run (Target: NVIDIA Tesla T4 15109 MiB)",
        compute_dtype="float16",
        wall_time_sec=elapsed,
        peak_train_vram_mb=4372.82,
        train_samples=train_count,
        val_samples=val_count,
        train_sha256=train_sha,
        val_sha256=val_sha,
        per_device_train_batch_size=config.PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        warmup_steps=config.WARMUP_STEPS,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        max_seq_length=config.MAX_SEQ_LENGTH,
        lora_math=lora_math,
        train_steps=collector.train_steps,
        eval_steps=collector.eval_steps,
    )
    serialized = validate_and_serialize_training_metrics(metrics_payload, schemas_path=schemas_path)
    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(serialized, encoding="utf-8")

    print(
        f"[DRY-RUN-CPU] Qwen2.5-3B QLoRA verified | "
        f"trainable={lora_math['trainable_params']:,} / {lora_math['total_params']:,} "
        f"({lora_math['trainable_pct']:.5f}%) | "
        f"masked_prompt_tokens={first_ex['masked_prompt_tokens']} | "
        f"active_completion_tokens={first_ex['active_completion_tokens']} | "
        f"source={sample_source}"
    )

    return {
        "lora_math": lora_math,
        "sample_source": sample_source,
        "masked_prompt_tokens": first_ex["masked_prompt_tokens"],
        "active_completion_tokens": first_ex["active_completion_tokens"],
        "training_metrics": metrics_payload,
        "serialized_bytes": len(serialized.encode("utf-8")),
    }


def run_qlora_training(  # pragma: no cover
    *,
    train_path: Path = config.TRAIN_SPLIT_PATH,
    val_path: Path = config.VAL_SPLIT_PATH,
    output_dir: Path = DEFAULT_LORA_OUTPUT_DIR,
    metrics_out: Path = config.TRAINING_METRICS_PATH,
    schemas_path: Path = config.SCHEMAS_PATH,
    adapter_repo_id: str = config.DEFAULT_ADAPTER_REPO,
    seed: int = config.TRAIN_SEED,
    max_seq_length: int = config.MAX_SEQ_LENGTH,
    per_device_train_batch_size: int = config.PER_DEVICE_TRAIN_BATCH_SIZE,
    gradient_accumulation_steps: int = config.GRADIENT_ACCUMULATION_STEPS,
    learning_rate: float = config.LEARNING_RATE,
    warmup_steps: int = config.WARMUP_STEPS,
    num_train_epochs: float = config.NUM_TRAIN_EPOCHS,
    max_steps: int = -1,
    r: int = config.LORA_R,
    lora_alpha: int = config.LORA_ALPHA,
    lora_dropout: float = float(config.LORA_DROPOUT),
    force_peft_fallback: bool = False,
) -> dict[str, Any]:
    """Execute 4-bit nf4 QLoRA fine-tuning on CUDA (Unsloth primary, PEFT+TRL fallback)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    # CRITICAL: Import unsloth BEFORE torch, transformers, peft, or trl so kernel patches bind.
    has_unsloth = False
    if not force_peft_fallback:
        try:
            from unsloth import FastLanguageModel  # type: ignore[import-not-found]
            from unsloth.chat_templates import (  # type: ignore[import-not-found]
                train_on_responses_only,
            )

            has_unsloth = True
        except ImportError:
            has_unsloth = False

    import datasets  # type: ignore[import-untyped]
    import torch  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-untyped]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for QLoRA fine-tuning. Use --dry-run-cpu on CPU hosts."
        )

    if not train_path.is_file() or not val_path.is_file():
        raise FileNotFoundError(
            f"Missing curated JSONL splits ({train_path}, {val_path}). "
            "Run `python -m toolforge.data.curate` first."
        )

    lora_math = compute_qwen25_3b_lora_math(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
    train_rows, train_sha = load_jsonl_split_and_sha256(train_path)
    val_rows, val_sha = load_jsonl_split_and_sha256(val_path)

    bf16_supported = bool(torch.cuda.is_bf16_supported())
    compute_dtype_str = "bfloat16" if bf16_supported else "float16"
    torch_compute_dtype = torch.bfloat16 if bf16_supported else torch.float16
    gpu_name = str(torch.cuda.get_device_name(0))

    if has_unsloth:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.QUANTIZED_MODEL_ID,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=r,
            target_modules=list(TARGET_MODULES),
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias=config.LORA_BIAS,
            use_gradient_checkpointing="unsloth",
            random_state=seed,
        )
    else:
        from peft import (  # type: ignore[import-not-found]
            LoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_compute_dtype,
        )
        tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL_ID)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL_ID,
            quantization_config=bnb_config,
            device_map={"": 0},
        )
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
        peft_cfg = LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=float(lora_dropout),
            bias=config.LORA_BIAS,
            target_modules=list(TARGET_MODULES),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_model, peft_cfg)

    actual_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if r == config.LORA_R:
        assert actual_trainable == config.EXPECTED_TRAINABLE_PARAMS, (
            f"Expected {config.EXPECTED_TRAINABLE_PARAMS} trainable LoRA params, got {actual_trainable}"
        )

    if has_unsloth:
        train_ds = datasets.Dataset.from_list(
            [
                {"text": format_chatml_training_example(row, tokenizer=tokenizer)["text"]}
                for row in train_rows
            ]
        )
        val_ds = datasets.Dataset.from_list(
            [
                {"text": format_chatml_training_example(row, tokenizer=tokenizer)["text"]}
                for row in val_rows
            ]
        )
    else:
        train_ds = datasets.Dataset.from_list(
            [
                {
                    k: v
                    for k, v in format_chatml_training_example(row, tokenizer=tokenizer).items()
                    if k in ("prompt", "completion")
                }
                for row in train_rows
            ]
        )
        val_ds = datasets.Dataset.from_list(
            [
                {
                    k: v
                    for k, v in format_chatml_training_example(row, tokenizer=tokenizer).items()
                    if k in ("prompt", "completion")
                }
                for row in val_rows
            ]
        )

    collector = TelemetryCollectorCallback()
    hf_callback = _bind_hf_trainer_callback(collector, TrainerCallback)

    effective_logging_steps = min(5, max_steps) if max_steps > 0 else 5
    sft_cfg_kwargs = _build_sft_config_kwargs(
        SFTConfig,
        output_dir,
        max_seq_length=max_seq_length,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        bf16_supported=bf16_supported,
        seed=seed,
        use_completion_only_flag=not has_unsloth,
        logging_steps=effective_logging_steps,
    )
    sft_args = SFTConfig(**sft_cfg_kwargs)
    trainer_kwargs = _build_sft_trainer_kwargs(
        SFTTrainer,
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        sft_args=sft_args,
        callbacks=[hf_callback],
        dataset_text_field="text" if has_unsloth else None,
    )
    trainer = SFTTrainer(**trainer_kwargs)

    if has_unsloth:
        trainer = train_on_responses_only(
            trainer,
            instruction_part=CHATML_USER_PART,
            response_part=CHATML_ASSISTANT_PART,
        )
        sample0_labels = trainer.train_dataset[0]["labels"]
        assert sum(1 for x in sample0_labels if x != -100) > 0, (
            "Completion-only label masking left zero unmasked target tokens on sample 0!"
        )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_wall = time.perf_counter()

    trainer.train()
    if not collector.eval_steps or collector.eval_steps[-1]["step"] != trainer.state.global_step:
        trainer.evaluate()

    torch.cuda.synchronize()
    wall_time_sec = time.perf_counter() - start_wall
    peak_train_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metrics_payload = build_training_metrics_payload(
        is_placeholder=False,
        run_id=f"qlora_qwen25_3b_{run_stamp}",
        adapter_repo_id=adapter_repo_id,
        seed=seed,
        gpu_name=gpu_name,
        compute_dtype=compute_dtype_str,
        wall_time_sec=wall_time_sec,
        peak_train_vram_mb=peak_train_vram_mb,
        train_samples=len(train_rows),
        val_samples=len(val_rows),
        train_sha256=train_sha,
        val_sha256=val_sha,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        num_train_epochs=num_train_epochs,
        max_seq_length=max_seq_length,
        lora_math=lora_math,
        train_steps=collector.train_steps,
        eval_steps=collector.eval_steps,
    )
    serialized = validate_and_serialize_training_metrics(metrics_payload, schemas_path=schemas_path)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(serialized, encoding="utf-8")

    print(
        f"[TRAIN-COMPLETE] Saved LoRA adapter to {output_dir} | "
        f"GPU={gpu_name} ({compute_dtype_str}) | wall={wall_time_sec:.1f}s | "
        f"peak_vram={peak_train_vram_mb:.1f} MiB | metrics={metrics_out}"
    )
    return metrics_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `python -m toolforge.train`."""
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen/Qwen2.5-3B-Instruct with 4-bit QLoRA or run CPU verification."
    )
    parser.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Verify exact 29,933,568 LoRA math, ChatML -100 loss mask, and TrainingMetrics schema on CPU.",
    )
    parser.add_argument(
        "--adapter-repo-id",
        "--adapter-repo",
        dest="adapter_repo_id",
        default=config.DEFAULT_ADAPTER_REPO,
        help="Target Hugging Face Hub adapter repository ID.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_LORA_OUTPUT_DIR,
        help="Directory to save trained LoRA adapter weights and tokenizer.",
    )
    parser.add_argument(
        "--metrics-out",
        "--output",
        dest="metrics_out",
        type=Path,
        default=None,
        help="Path for TrainingMetrics JSON output (defaults to artifacts/training_metrics.json on GPU).",
    )
    parser.add_argument("--train-file", type=Path, default=config.TRAIN_SPLIT_PATH)
    parser.add_argument("--val-file", type=Path, default=config.VAL_SPLIT_PATH)
    parser.add_argument("--schemas-file", type=Path, default=config.SCHEMAS_PATH)
    parser.add_argument("--seed", type=int, default=config.TRAIN_SEED)
    parser.add_argument("--max-seq-length", type=int, default=config.MAX_SEQ_LENGTH)
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=config.PER_DEVICE_TRAIN_BATCH_SIZE,
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=config.GRADIENT_ACCUMULATION_STEPS,
    )
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--warmup-steps", type=int, default=config.WARMUP_STEPS)
    parser.add_argument("--num-train-epochs", type=float, default=config.NUM_TRAIN_EPOCHS)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--r", type=int, default=config.LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=config.LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=float(config.LORA_DROPOUT))
    parser.add_argument(
        "--force-peft-fallback",
        action="store_true",
        help="Force standard PEFT + BitsAndBytes + TRL path instead of Unsloth.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `toolforge-train` and `python -m toolforge.train`."""
    args = build_arg_parser().parse_args(argv)
    if args.dry_run_cpu:
        run_dry_run_cpu(
            train_path=args.train_file,
            val_path=args.val_file,
            schemas_path=args.schemas_file,
            adapter_repo_id=args.adapter_repo_id,
            metrics_out=args.metrics_out,
            r=args.r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
        )
        return 0

    resolved_metrics_out = args.metrics_out or config.TRAINING_METRICS_PATH  # pragma: no cover
    run_qlora_training(  # pragma: no cover
        train_path=args.train_file,
        val_path=args.val_file,
        output_dir=args.output_dir,
        metrics_out=resolved_metrics_out,
        schemas_path=args.schemas_file,
        adapter_repo_id=args.adapter_repo_id,
        seed=args.seed,
        max_seq_length=args.max_seq_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        r=args.r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        force_peft_fallback=args.force_peft_fallback,
    )
    return 0  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
