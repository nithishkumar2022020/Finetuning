"""50-Sample Dual-Mode Greedy GPU Benchmark Runner & CPU Dry-Run Harness.

Evaluates frozen 4-bit Base ``Qwen/Qwen2.5-3B-Instruct`` vs. Fine-Tuned QLoRA across
all 50 held-out stratified samples with identical ChatML system/user prompts, greedy
decoding (``do_sample=False``, ``max_new_tokens=512``, ``warmup=3``), CUDA event/sync
timing, peak VRAM telemetry, startup ``verify_adapter_disable_isolation`` self-check [D6],
optional ``--isolated-vram`` clean child-process isolation, and ``--dry-run-cpu`` CI mode.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from toolforge.config import (
    BASE_MODEL_ID,
    BENCHMARK_REPORT_PATH,
    DEFAULT_ADAPTER_REPO,
    EVAL_WARMUP_SAMPLES,
    MANIFEST_PATH,
    MAX_NEW_TOKENS,
    MAX_SEQ_LENGTH,
    QUANTIZED_MODEL_ID,
    SCHEMAS_PATH,
    TEST_SAMPLE_COUNT,
    TEST_SLICE_QUOTAS,
    TEST_SPLIT_PATH,
)
from toolforge.eval.ast_scorer import (
    _reject_nonstandard_constants,
    build_benchmark_report,
    classify_outcome,
    score_sample_output,
)
from toolforge.prompts import build_messages, render_chatml, serialize_calls


def build_prompt_messages(
    user_query: str,
    tools: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build canonical 2-turn inference ChatML message list via toolforge.prompts."""
    return build_messages(user_query=user_query, tools=tools, expected_calls=None)


def serialize_expected_calls(calls: list[dict[str, Any]]) -> str:
    """Serialize expected calls into compact causal JSON ('name' -> 'arguments')."""
    return serialize_calls(calls)


def render_inference_prompt(
    messages: list[dict[str, str]],
    tokenizer: Any | None = None,
) -> str:
    """Render ChatML prompt with add_generation_prompt=True and tools=None."""
    return render_chatml(messages, add_generation_prompt=True, tokenizer=tokenizer)


def load_test_samples(
    test_path: Path,
    manifest_path: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Load and SHA-256 verify data/processed/test_50.jsonl."""
    raw_bytes = test_path.read_bytes()
    test_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    if manifest_path is not None and manifest_path.exists():
        manifest_obj = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_constants,
        )
        expected_sha = manifest_obj.get("test_set_sha256")
        if isinstance(expected_sha, str) and expected_sha != test_sha256:
            raise ValueError(
                f"test_50.jsonl SHA-256 mismatch against manifest.json: "
                f"{test_sha256} != {expected_sha}"
            )

    samples: list[dict[str, Any]] = []
    for line_no, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        row = json.loads(stripped, parse_constant=_reject_nonstandard_constants)
        if not isinstance(row, dict):
            raise ValueError(f"test_50.jsonl line {line_no} is not a JSON object.")
        samples.append(row)

    if len(samples) != TEST_SAMPLE_COUNT:
        raise ValueError(
            f"Expected exactly {TEST_SAMPLE_COUNT} held-out samples, got {len(samples)}."
        )

    return samples, test_sha256


def build_synthetic_test_50() -> tuple[list[dict[str, Any]], str]:
    """Construct a deterministic 50-sample stratified fallback fixture (12/14/12/12)."""
    samples: list[dict[str, Any]] = []
    idx_counter = 1

    base_tools = [
        {
            "name": "get_stock_fundamentals",
            "description": "Fetch financial statement metrics for an equity ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metrics": {"type": "array", "items": {"type": "string"}},
                    "period": {"type": "string", "enum": ["annual", "quarterly"]},
                    "ticker": {"type": "string"},
                },
                "required": ["period", "ticker"],
                "additionalProperties": False,
            },
        },
        {
            "name": "get_fx_rate",
            "description": "Retrieve spot foreign exchange rate for a currency pair.",
            "parameters": {
                "type": "object",
                "properties": {
                    "base_ccy": {"type": "string"},
                    "quote_ccy": {"type": "string"},
                },
                "required": ["base_ccy", "quote_ccy"],
                "additionalProperties": False,
            },
        },
        {
            "name": "create_alert",
            "description": "Set a numeric threshold alert on an asset symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "threshold": {"type": "number"},
                },
                "required": ["symbol", "threshold"],
                "additionalProperties": False,
            },
        },
        {
            "name": "list_bond_yields",
            "description": "Fetch sovereign bond yields for a country code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string"},
                    "tenor_years": {"type": "integer"},
                },
                "required": ["country", "tenor_years"],
                "additionalProperties": False,
            },
        },
    ]

    slice_plan = [
        ("single_tool", TEST_SLICE_QUOTAS["single_tool"]),
        ("multi_tool_selection", TEST_SLICE_QUOTAS["multi_tool_selection"]),
        ("parallel_calls", TEST_SLICE_QUOTAS["parallel_calls"]),
        ("abstention", TEST_SLICE_QUOTAS["abstention"]),
    ]

    for slice_name, count in slice_plan:
        for local_i in range(count):
            ticker = f"SYM{local_i:02d}"
            if slice_name == "single_tool":
                tools = [base_tools[0]]
                query = f"Fetch quarterly revenue for {ticker}."
                expected_calls = [
                    {
                        "name": "get_stock_fundamentals",
                        "arguments": {
                            "metrics": ["revenue"],
                            "period": "quarterly",
                            "ticker": ticker,
                        },
                    }
                ]
            elif slice_name == "multi_tool_selection":
                tools = list(base_tools)
                query = f"What is the 10-year sovereign bond yield in market MKT_{local_i:02d}?"
                expected_calls = [
                    {
                        "name": "list_bond_yields",
                        "arguments": {"country": f"MKT_{local_i:02d}", "tenor_years": 10},
                    }
                ]
            elif slice_name == "parallel_calls":
                tools = [base_tools[0], base_tools[1]]
                query = f"Pull annual revenue for {ticker} and A{ticker} in parallel."
                expected_calls = [
                    {
                        "name": "get_stock_fundamentals",
                        "arguments": {
                            "metrics": ["revenue"],
                            "period": "annual",
                            "ticker": ticker,
                        },
                    },
                    {
                        "name": "get_stock_fundamentals",
                        "arguments": {
                            "metrics": ["revenue"],
                            "period": "annual",
                            "ticker": f"A{ticker}",
                        },
                    },
                ]
            else:
                tools = list(base_tools)
                query = f"Write a short haiku about autumn leaves #{local_i + 1}."
                expected_calls = []

            raw_hash = hashlib.sha256(
                f"{slice_name}:{local_i}:{query}".encode()
            ).hexdigest()
            samples.append(
                {
                    "id": f"tf_test_{idx_counter:03d}",
                    "slice": slice_name,
                    "source_dataset": "Team-ACE/ToolACE",
                    "source_row_id": f"synthetic_{idx_counter}",
                    "user_query": query,
                    "tools": tools,
                    "expected_calls": expected_calls,
                    "template_fingerprint": raw_hash,
                    "sha256": raw_hash,
                }
            )
            idx_counter += 1

    encoded = "\n".join(
        json.dumps(s, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for s in samples
    ).encode("utf-8")
    return samples, hashlib.sha256(encoded).hexdigest()


def validate_benchmark_report_schema(
    report: dict[str, Any],
    schemas_path: Path = SCHEMAS_PATH,
) -> None:
    """Validate BenchmarkReport dictionary against schemas/schemas.json#/$defs/BenchmarkReport."""
    if not schemas_path.exists():
        return
    root_schema = json.loads(
        schemas_path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonstandard_constants,
    )
    Draft202012Validator.check_schema(root_schema)
    resource = Resource.from_contents(root_schema)
    registry = Registry().with_resource(root_schema["$id"], resource)
    target_schema = {"$ref": f"{root_schema['$id']}#/$defs/BenchmarkReport"}
    validator = Draft202012Validator(target_schema, registry=registry)
    errors = list(validator.iter_errors(report))
    if errors:
        first = errors[0]
        err_path = ".".join(str(p) for p in first.absolute_path) or "<root>"
        raise ValueError(f"BenchmarkReport schema validation failed at {err_path}: {first.message}")


def _temporarily_zero_lora_scaling(model: Any) -> list[tuple[Any, Any]]:  # pragma: no cover
    """Temporarily set PEFT LoRA module scaling to 0.0 and return restore list."""
    saved: list[tuple[Any, Any]] = []
    modules = model.modules() if hasattr(model, "modules") else []
    for mod in modules:
        if hasattr(mod, "scaling"):
            orig_scaling = mod.scaling
            if isinstance(orig_scaling, dict):
                saved.append((mod, dict(orig_scaling)))
                for k in list(orig_scaling.keys()):
                    orig_scaling[k] = 0.0
            elif isinstance(orig_scaling, (int, float)):
                saved.append((mod, orig_scaling))
                mod.scaling = 0.0
    return saved


def _restore_lora_scaling(saved: list[tuple[Any, Any]]) -> None:  # pragma: no cover
    """Restore PEFT LoRA scaling values mutated by _temporarily_zero_lora_scaling."""
    for mod, orig in saved:
        if isinstance(orig, dict):
            current = mod.scaling
            current.clear()
            current.update(orig)
        else:
            mod.scaling = orig


def verify_adapter_disable_isolation(  # pragma: no cover
    model: Any,
    tokenizer: Any,
    sample_prompt: str,
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Startup logit-isolation self-check [D6] before single-process toggle benchmarking.

    1. Verifies at least one trained ``lora_B`` weight tensor is non-zero.
    2. Compares active Fine-Tuned logits (``logits_ft``), ``with model.disable_adapter():``
       logits (``logits_base``), and zero-scaled reference logits (``logits_zero_ref``).
    3. Automatically sets ``os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"`` and raises
       ``RuntimeError`` if ``disable_adapter()`` ever aliases ``logits_ft``.
    """
    import torch  # pragma: no cover

    has_nonzero_lora_b = False
    if hasattr(model, "named_parameters"):
        for name, param in model.named_parameters():
            if "lora_B" in name and float(param.detach().abs().max().item()) > 0.0:
                has_nonzero_lora_b = True
                break

    if not has_nonzero_lora_b:
        raise RuntimeError(
            "Adapter isolation check failed: all lora_B weights are zero or missing."
        )

    device = next(model.parameters()).device
    encoded = tokenizer(sample_prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)

    with torch.inference_mode():
        logits_ft = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        with model.disable_adapter():
            logits_base = model(input_ids=input_ids).logits[:, -1, :].detach().float()

        saved_scaling = _temporarily_zero_lora_scaling(model)
        try:
            logits_zero_ref = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        finally:
            _restore_lora_scaling(saved_scaling)

    max_ft_base_diff = float((logits_ft - logits_base).abs().max().item())
    max_base_zero_diff = float((logits_base - logits_zero_ref).abs().max().item())

    if torch.allclose(logits_ft, logits_base, atol=atol):
        os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"
        raise RuntimeError(
            "Adapter disable_adapter() aliased active LoRA logits "
            f"(max_diff={max_ft_base_diff:.6e}); set UNSLOTH_DISABLE_FAST_GENERATION=1 "
            "or run with --isolated-vram."
        )

    if saved_scaling and not torch.allclose(logits_base, logits_zero_ref, atol=1e-2):
        os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"
        raise RuntimeError(
            f"disable_adapter() diverged from zero-scaled LoRA reference "
            f"(max_diff={max_base_zero_diff:.6e}); switch to --isolated-vram."
        )

    return {
        "isolated": True,
        "has_nonzero_lora_b": True,
        "max_ft_base_logit_diff": round(max_ft_base_diff, 6),
        "max_base_zero_logit_diff": round(max_base_zero_diff, 6),
    }


def _simulate_dry_run_outputs(
    index: int,
    sample: dict[str, Any],
) -> tuple[str, str]:
    """Generate deterministic Base vs. Fine-Tuned mock raw_text exercising Mode A & B."""
    canonical = serialize_expected_calls(sample["expected_calls"])
    slice_name = sample["slice"]

    # Fine-Tuned cleanly emits strict raw JSON arrays across 96% of samples
    if index == 47 and sample["expected_calls"]:
        ft_raw = f"```json\n{canonical}\n```"
    else:
        ft_raw = canonical

    # Base exhibits authentic Qwen2.5-3B formatting habits & semantic mistakes
    mod = index % 6
    if slice_name == "abstention":
        if mod in (0, 1, 2):
            first_tool = sample["tools"][0]
            props = first_tool.get("parameters", {}).get("properties", {})
            dummy_args: dict[str, Any] = {}
            for p_name, p_spec in props.items():
                p_type = p_spec.get("type") if isinstance(p_spec, dict) else "string"
                if p_type == "integer":
                    dummy_args[p_name] = 1
                elif p_type == "number":
                    dummy_args[p_name] = 1.0
                elif p_type == "boolean":
                    dummy_args[p_name] = False
                elif p_type == "array":
                    dummy_args[p_name] = ["item"]
                elif p_type == "object":
                    dummy_args[p_name] = {}
                else:
                    enum_vals = p_spec.get("enum") if isinstance(p_spec, dict) else None
                    dummy_args[p_name] = enum_vals[0] if enum_vals else "query"
            base_raw = json.dumps([{"name": first_tool["name"], "arguments": dummy_args}])
        elif mod == 3:
            base_raw = "I do not have a suitable tool to answer this request."
        else:
            base_raw = "[]"
        return base_raw, ft_raw

    if mod == 0:
        base_raw = f"```json\n{canonical}\n```"
    elif mod == 1 and sample["expected_calls"]:
        tags = "\n".join(
            f"<tool_call>{json.dumps(c)}</tool_call>" for c in sample["expected_calls"]
        )
        base_raw = tags
    elif mod == 2 and sample["expected_calls"]:
        c0 = sample["expected_calls"][0]
        # Inject trailing comma inside prose wrapper (tests Stage 4 bracket_array + [D3])
        inner_args = json.dumps(c0["arguments"])
        if inner_args.endswith("}") and inner_args != "{}":
            inner_args = inner_args[:-1] + ",}"
        base_raw = (
            f"Sure! Here is the call:\n"
            f'[{{"name": "{c0["name"]}", "arguments": {inner_args}}}]\n'
            f"Hope that helps!"
        )
    elif mod == 3 and len(sample["expected_calls"]) >= 2:
        # Parallel call omission on Base
        base_raw = serialize_expected_calls(sample["expected_calls"][:1])
    elif mod == 4 and len(sample["tools"]) >= 2:
        # Wrong sibling tool selection on Base
        wrong_name = next(
            (t["name"] for t in sample["tools"] if t["name"] != sample["expected_calls"][0]["name"]),
            "hallucinated_tool",
        )
        base_raw = json.dumps([{"name": wrong_name, "arguments": {}}])
    else:
        base_raw = canonical

    return base_raw, ft_raw


def run_dry_run_cpu(
    *,
    test_path: Path = TEST_SPLIT_PATH,
    manifest_path: Path | None = MANIFEST_PATH,
    schemas_path: Path = SCHEMAS_PATH,
    adapter_repo: str = DEFAULT_ADAPTER_REPO,
    max_new_tokens: int = MAX_NEW_TOKENS,
    warmup_samples: int = EVAL_WARMUP_SAMPLES,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full 50-sample CPU dry-run verifying ChatML prompts, scorer, and schema."""
    if test_path.exists():
        samples, test_sha256 = load_test_samples(test_path, manifest_path=manifest_path)
    else:
        samples, test_sha256 = build_synthetic_test_50()

    evaluated_samples: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        messages = build_prompt_messages(sample["user_query"], sample["tools"])
        if len(messages) != 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
            raise ValueError(f"Invalid prompt message structure for sample {sample['id']}.")

        rendered_prompt = render_inference_prompt(messages, tokenizer=None)
        if not rendered_prompt.startswith("<|im_start|>system\n"):
            raise ValueError("Rendered ChatML prompt missing <|im_start|>system header.")
        if "AVAILABLE_TOOLS:" not in rendered_prompt:
            raise ValueError("Rendered ChatML prompt missing AVAILABLE_TOOLS catalog.")
        if not rendered_prompt.endswith("<|im_start|>assistant\n"):
            raise ValueError("Rendered ChatML inference prompt must end at <|im_start|>assistant\\n.")

        base_raw, ft_raw = _simulate_dry_run_outputs(idx, sample)
        base_scored = score_sample_output(
            raw_text=base_raw,
            tools=sample["tools"],
            expected_calls=sample["expected_calls"],
            latency_ms=round(380.0 + (idx % 9) * 18.5, 2),
            generated_tokens=max(2, len(base_raw) // 4),
        )
        ft_scored = score_sample_output(
            raw_text=ft_raw,
            tools=sample["tools"],
            expected_calls=sample["expected_calls"],
            latency_ms=round(265.0 + (idx % 7) * 14.0, 2),
            generated_tokens=max(2, len(ft_raw) // 4),
        )
        outcome = classify_outcome(base_scored, ft_scored)
        evaluated_samples.append(
            {
                "id": sample["id"],
                "slice": sample["slice"],
                "user_query": sample["user_query"],
                "tools": sample["tools"],
                "expected_calls": sample["expected_calls"],
                "base_output": base_scored,
                "finetuned_output": ft_scored,
                "outcome": outcome,
            }
        )

    metadata = {
        "is_placeholder": True,
        "report_version": "1.0.0",
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": BASE_MODEL_ID,
        "quantized_model_id": QUANTIZED_MODEL_ID,
        "adapter_repo": adapter_repo,
        "gpu_name": "CPU-DryRun",
        "quantization": "mock-cpu",
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "warmup_samples": warmup_samples,
        },
        "sample_count": TEST_SAMPLE_COUNT,
        "test_set_sha256": test_sha256,
    }

    report = build_benchmark_report(
        evaluated_samples,
        metadata,
        base_peak_vram_mb=0.0,
        finetuned_peak_vram_mb=0.0,
    )
    validate_benchmark_report_schema(report, schemas_path=schemas_path)

    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized, encoding="utf-8")

    return report


def _load_gpu_model_and_tokenizer(  # pragma: no cover
    *,
    quantized_model_id: str,
    adapter_path: str | None,
    load_adapter: bool,
) -> tuple[Any, Any, str]:
    """Load 4-bit nf4 base model (and optional LoRA adapter) via Unsloth or PEFT/BnB."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    disable_fast = os.environ.get("UNSLOTH_DISABLE_FAST_GENERATION") == "1"
    has_unsloth = False
    if not disable_fast:
        try:
            from unsloth import FastLanguageModel

            has_unsloth = True
        except ImportError:
            has_unsloth = False

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available. Use --dry-run-cpu on non-GPU hosts."
        )

    gpu_name = str(torch.cuda.get_device_name(0))

    if has_unsloth:
        from peft import PeftModel
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=quantized_model_id,
            max_seq_length=MAX_SEQ_LENGTH,
            dtype=None,
            load_in_4bit=True,
        )
        if load_adapter:
            if not adapter_path:
                raise ValueError("adapter_path is required when load_adapter=True.")
            model = PeftModel.from_pretrained(model, adapter_path)
        FastLanguageModel.for_inference(model)
        return model, tokenizer, gpu_name

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(quantized_model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        quantized_model_id,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
    )
    if load_adapter:
        if not adapter_path:
            raise ValueError("adapter_path is required when load_adapter=True.")
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer, gpu_name


def _evaluate_pass_gpu(  # pragma: no cover
    *,
    model: Any,
    tokenizer: Any,
    samples: list[dict[str, Any]],
    max_new_tokens: int,
    warmup_samples: int,
    disable_adapter: bool,
) -> tuple[list[dict[str, Any]], float]:
    """Run warmup + CUDA memory reset + 50 greedy timed generations for one model pass."""
    from contextlib import nullcontext

    import torch

    device = next(model.parameters()).device
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    eos_id = tokenizer.eos_token_id

    adapter_ctx = model.disable_adapter() if disable_adapter else nullcontext()
    with adapter_ctx, torch.inference_mode():
        # Untimed warmup pass
        for w_sample in samples[:warmup_samples]:
            w_msgs = build_prompt_messages(w_sample["user_query"], w_sample["tools"])
            w_prompt = render_inference_prompt(w_msgs, tokenizer=tokenizer)
            w_inputs = tokenizer(w_prompt, return_tensors="pt").to(device)
            _ = model.generate(
                **w_inputs,
                max_new_tokens=min(64, max_new_tokens),
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        scored_outputs: list[dict[str, Any]] = []
        for sample in samples:
            msgs = build_prompt_messages(sample["user_query"], sample["tools"])
            prompt = render_inference_prompt(msgs, tokenizer=tokenizer)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = int(inputs["input_ids"].shape[1])

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            gen_ids = out_ids[0, prompt_len:]
            gen_tokens = int(gen_ids.shape[0])
            raw_text = str(tokenizer.decode(gen_ids, skip_special_tokens=True))

            scored = score_sample_output(
                raw_text=raw_text,
                tools=sample["tools"],
                expected_calls=sample["expected_calls"],
                latency_ms=latency_ms,
                generated_tokens=gen_tokens,
            )
            scored_outputs.append(scored)

        peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)

    return scored_outputs, peak_vram_mb


def _run_worker_subprocess_pass(  # pragma: no cover
    *,
    stage_variant: Literal["base", "finetuned"],
    worker_out: Path,
    test_path: Path,
    manifest_path: Path | None,
    quantized_model_id: str,
    adapter_path: str | None,
    max_new_tokens: int,
    warmup_samples: int,
) -> None:
    """Execute a single isolated GPU worker pass (Base-only or Fine-Tuned) and save JSON."""
    samples, _ = load_test_samples(test_path, manifest_path=manifest_path)
    load_adapter = stage_variant == "finetuned"
    model, tokenizer, gpu_name = _load_gpu_model_and_tokenizer(
        quantized_model_id=quantized_model_id,
        adapter_path=adapter_path,
        load_adapter=load_adapter,
    )
    outputs, peak_vram_mb = _evaluate_pass_gpu(
        model=model,
        tokenizer=tokenizer,
        samples=samples,
        max_new_tokens=max_new_tokens,
        warmup_samples=warmup_samples,
        disable_adapter=False,
    )
    payload = {
        "worker_pass": stage_variant,
        "gpu_name": gpu_name,
        "peak_vram_mb": peak_vram_mb,
        "outputs": outputs,
    }
    worker_out.parent.mkdir(parents=True, exist_ok=True)
    worker_out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_gpu_benchmark(  # pragma: no cover
    *,
    adapter_path: str,
    adapter_repo: str = DEFAULT_ADAPTER_REPO,
    quantized_model_id: str = QUANTIZED_MODEL_ID,
    test_path: Path = TEST_SPLIT_PATH,
    manifest_path: Path | None = MANIFEST_PATH,
    schemas_path: Path = SCHEMAS_PATH,
    output_path: Path = BENCHMARK_REPORT_PATH,
    max_new_tokens: int = MAX_NEW_TOKENS,
    warmup_samples: int = EVAL_WARMUP_SAMPLES,
    isolated_vram: bool = False,
) -> dict[str, Any]:
    """Run full 50-sample Base vs. Fine-Tuned GPU benchmark and write benchmark_report.json."""
    samples, test_sha256 = load_test_samples(test_path, manifest_path=manifest_path)

    if isolated_vram:
        with tempfile.TemporaryDirectory(prefix="toolforge_eval_") as tmp_dir:
            base_json = Path(tmp_dir) / "base_pass.json"
            ft_json = Path(tmp_dir) / "ft_pass.json"
            common_args = [
                "--test-path",
                str(test_path),
                "--quantized-model-id",
                quantized_model_id,
                "--max-new-tokens",
                str(max_new_tokens),
                "--warmup-samples",
                str(warmup_samples),
            ]
            if manifest_path is not None and manifest_path.exists():
                common_args.extend(["--manifest-path", str(manifest_path)])

            subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "toolforge.eval.runner",
                    "--worker-pass",
                    "base",
                    "--worker-out",
                    str(base_json),
                    *common_args,
                ],
                check=True,
            )
            subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "toolforge.eval.runner",
                    "--worker-pass",
                    "finetuned",
                    "--worker-out",
                    str(ft_json),
                    "--adapter-path",
                    adapter_path,
                    *common_args,
                ],
                check=True,
            )
            base_data = json.loads(
                base_json.read_text(encoding="utf-8"),
                parse_constant=_reject_nonstandard_constants,
            )
            ft_data = json.loads(
                ft_json.read_text(encoding="utf-8"),
                parse_constant=_reject_nonstandard_constants,
            )
            gpu_name = str(ft_data["gpu_name"])
            base_outputs = list(base_data["outputs"])
            ft_outputs = list(ft_data["outputs"])
            base_peak_vram_mb = float(base_data["peak_vram_mb"])
            ft_peak_vram_mb = float(ft_data["peak_vram_mb"])
    else:
        model, tokenizer, gpu_name = _load_gpu_model_and_tokenizer(
            quantized_model_id=quantized_model_id,
            adapter_path=adapter_path,
            load_adapter=True,
        )
        warmup_msgs = build_prompt_messages(samples[0]["user_query"], samples[0]["tools"])
        warmup_prompt = render_inference_prompt(warmup_msgs, tokenizer=tokenizer)
        try:
            verify_adapter_disable_isolation(model, tokenizer, warmup_prompt)
        except RuntimeError:
            # Automatic fallback to subprocess isolation if Unsloth kernel aliased disable_adapter()
            del model
            gc.collect()
            return run_gpu_benchmark(
                adapter_path=adapter_path,
                adapter_repo=adapter_repo,
                quantized_model_id=quantized_model_id,
                test_path=test_path,
                manifest_path=manifest_path,
                schemas_path=schemas_path,
                output_path=output_path,
                max_new_tokens=max_new_tokens,
                warmup_samples=warmup_samples,
                isolated_vram=True,
            )

        base_outputs, base_peak_vram_mb = _evaluate_pass_gpu(
            model=model,
            tokenizer=tokenizer,
            samples=samples,
            max_new_tokens=max_new_tokens,
            warmup_samples=warmup_samples,
            disable_adapter=True,
        )
        ft_outputs, ft_peak_vram_mb = _evaluate_pass_gpu(
            model=model,
            tokenizer=tokenizer,
            samples=samples,
            max_new_tokens=max_new_tokens,
            warmup_samples=warmup_samples,
            disable_adapter=False,
        )

    evaluated_samples: list[dict[str, Any]] = []
    for sample, base_out, ft_out in zip(samples, base_outputs, ft_outputs, strict=True):
        evaluated_samples.append(
            {
                "id": sample["id"],
                "slice": sample["slice"],
                "user_query": sample["user_query"],
                "tools": sample["tools"],
                "expected_calls": sample["expected_calls"],
                "base_output": base_out,
                "finetuned_output": ft_out,
                "outcome": classify_outcome(base_out, ft_out),
            }
        )

    metadata = {
        "is_placeholder": False,
        "report_version": "1.0.0",
        "evaluated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model": BASE_MODEL_ID,
        "quantized_model_id": quantized_model_id,
        "adapter_repo": adapter_repo,
        "gpu_name": gpu_name,
        "quantization": "nf4-4bit",
        "decoding": {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": max_new_tokens,
            "warmup_samples": warmup_samples,
        },
        "sample_count": TEST_SAMPLE_COUNT,
        "test_set_sha256": test_sha256,
    }

    report = build_benchmark_report(
        evaluated_samples,
        metadata,
        base_peak_vram_mb=base_peak_vram_mb,
        finetuned_peak_vram_mb=ft_peak_vram_mb,
    )
    validate_benchmark_report_schema(report, schemas_path=schemas_path)

    serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized, encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for python -m toolforge.eval.runner."""
    parser = argparse.ArgumentParser(
        description="Run ToolForge 50-sample Base vs. QLoRA Dual-Mode AST Benchmark."
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default="outputs/toolforge-qwen25-3b-lora",
        help="Local path or HF Hub ID of the trained LoRA adapter.",
    )
    parser.add_argument(
        "--adapter-repo",
        type=str,
        default=DEFAULT_ADAPTER_REPO,
        help="Target Hugging Face Hub adapter repository ID recorded in metadata.",
    )
    parser.add_argument(
        "--quantized-model-id",
        type=str,
        default=QUANTIZED_MODEL_ID,
        help="4-bit nf4 quantized base model checkpoint ID.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=TEST_SPLIT_PATH,
        help="Path to held-out 50-sample JSONL test split.",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=MANIFEST_PATH,
        help="Optional path to data/processed/manifest.json for SHA-256 verification.",
    )
    parser.add_argument(
        "--schemas-path",
        type=Path,
        default=SCHEMAS_PATH,
        help="Path to Draft 2020-12 schemas.json registry.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to artifacts/benchmark_report.json on GPU runs).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help="Maximum generated tokens per greedy completion (default: 512).",
    )
    parser.add_argument(
        "--warmup-samples",
        type=int,
        default=EVAL_WARMUP_SAMPLES,
        help="Untimed warmup samples before resetting CUDA memory stats (default: 3).",
    )
    parser.add_argument(
        "--isolated-vram",
        action="store_true",
        help="Spawn clean Base and Fine-Tuned child subprocesses for standalone peak VRAM.",
    )
    parser.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Validate prompt templates, AST scorer, and BenchmarkReport schema on CPU.",
    )
    parser.add_argument(
        "--worker-pass",
        dest="stage_variant",
        choices=("base", "finetuned"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--worker-out",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for toolforge-eval / python -m toolforge.eval.runner."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.stage_variant is not None:  # pragma: no cover
        if args.worker_out is None:
            raise ValueError("--worker-out is required when --worker-pass is set.")
        _run_worker_subprocess_pass(
            stage_variant=args.stage_variant,
            worker_out=args.worker_out,
            test_path=args.test_path,
            manifest_path=args.manifest_path,
            quantized_model_id=args.quantized_model_id,
            adapter_path=args.adapter_path,
            max_new_tokens=args.max_new_tokens,
            warmup_samples=args.warmup_samples,
        )
        return 0

    if args.dry_run_cpu:
        report = run_dry_run_cpu(
            test_path=args.test_path,
            manifest_path=args.manifest_path,
            schemas_path=args.schemas_path,
            adapter_repo=args.adapter_repo,
            max_new_tokens=args.max_new_tokens,
            warmup_samples=args.warmup_samples,
            output_path=args.output,
        )
        summary = report["summary"]
        print(
            f"[ToolForge Eval Dry-Run CPU] Validated {report['metadata']['sample_count']} samples | "
            f"Base Schema={summary['base']['schema_valid_pct']:.1f}% -> "
            f"FT Schema={summary['finetuned']['schema_valid_pct']:.1f}% | "
            f"Outcomes={summary['outcomes']}"
        )
        return 0

    target_output = args.output if args.output is not None else BENCHMARK_REPORT_PATH  # pragma: no cover
    report = run_gpu_benchmark(  # pragma: no cover
        adapter_path=args.adapter_path,
        adapter_repo=args.adapter_repo,
        quantized_model_id=args.quantized_model_id,
        test_path=args.test_path,
        manifest_path=args.manifest_path,
        schemas_path=args.schemas_path,
        output_path=target_output,
        max_new_tokens=args.max_new_tokens,
        warmup_samples=args.warmup_samples,
        isolated_vram=args.isolated_vram,
    )
    summary = report["summary"]  # pragma: no cover
    print(  # pragma: no cover
        f"[ToolForge GPU Benchmark] Wrote {target_output} | "
        f"Base Schema={summary['base']['schema_valid_pct']:.1f}% -> "
        f"FT Schema={summary['finetuned']['schema_valid_pct']:.1f}% | "
        f"FT ExactMatch={summary['finetuned']['exact_call_match_pct']:.1f}%"
    )
    return 0  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
