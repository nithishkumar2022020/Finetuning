"""Loopback FastAPI live GPU inference bridge for ToolForge Base vs. QLoRA comparison.

Exposes ``GET /health`` and ``POST /v1/compare`` on ``127.0.0.1:8000`` behind an optional
``cloudflared tunnel --url http://127.0.0.1:8000`` Quick Tunnel, with CPU-testable
``MockInferenceBackend`` injection and defense-in-depth middleware guardrails.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from jsonschema import Draft202012Validator  # type: ignore[import-untyped]
from jsonschema.exceptions import SchemaError  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from toolforge.config import (
    BASE_MODEL_ID,
    DEFAULT_ADAPTER_REPO,
    MAX_AST_DEPTH,
    MAX_NEW_TOKENS,
    MAX_REQUEST_BODY_BYTES,
    QUANTIZED_MODEL_ID,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SEC,
    SEMAPHORE_TIMEOUT_SEC,
    SERVE_HOST,
    SERVE_PORT,
)

TOOL_NAME_REGEX = r"^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$"
DEFAULT_CORS_ORIGIN_REGEX = (
    r"^https://[a-z0-9-]+(\.[a-z0-9-]+)*\.pages\.dev$"
    r"|^http://(localhost|127\.0\.0\.1)(:\d+)?$"
)
_ASCII_CONTROL_STRIP_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

ComputeDtype = Literal["float16", "bfloat16"]
LenientExtractionMode = Literal[
    "raw_json",
    "markdown_fence",
    "tool_call_xml",
    "bracket_array",
    "failed",
]
AstDiffStatus = Literal[
    "match",
    "missing_key",
    "extra_key",
    "value_mismatch",
    "type_mismatch",
    "wrong_tool",
    "missing_call",
    "extra_call",
]


class StrictJSONResponse(Response):
    """RFC 8259-compliant JSON response rejecting NaN/Infinity tokens."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


def _assert_finite_json_tree(value: Any, *, depth: int = 0) -> None:
    """Ensure arbitrary JSON values stay bounded in depth and contain only finite numbers."""
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"JSON structure exceeds maximum nesting depth of {MAX_AST_DEPTH}.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite float values (NaN/Infinity) are not allowed.")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError("JSON object keys must be strings.")
            _assert_finite_json_tree(v, depth=depth + 1)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_json_tree(item, depth=depth + 1)


def _validate_schema_node(schema_node: Any, *, depth: int = 0) -> None:
    """Recursively verify JSON Schema node invariants (no boolean 'required', bounded depth)."""
    if depth > MAX_AST_DEPTH:
        raise ValueError(f"Tool schema exceeds maximum nesting depth of {MAX_AST_DEPTH}.")
    if not isinstance(schema_node, dict):
        raise ValueError("JSON Schema definition node must be an object.")

    if "required" in schema_node:
        req = schema_node["required"]
        if isinstance(req, bool) or not isinstance(req, list):
            raise ValueError("JSON Schema 'required' must be an array of property name strings.")
        if any(not isinstance(item, str) or not item for item in req):
            raise ValueError("JSON Schema 'required' items must be non-empty strings.")
        if len(set(req)) != len(req):
            raise ValueError("JSON Schema 'required' items must be unique.")

    if "properties" in schema_node:
        props = schema_node["properties"]
        if not isinstance(props, dict):
            raise ValueError("JSON Schema 'properties' must be an object mapping.")
        for prop_name, prop_schema in props.items():
            if not isinstance(prop_name, str) or not prop_name:
                raise ValueError("Property names in 'properties' must be non-empty strings.")
            if not isinstance(prop_schema, dict):
                raise ValueError(f"Property schema for '{prop_name}' must be a JSON object.")
            _validate_schema_node(prop_schema, depth=depth + 1)

    if "items" in schema_node and isinstance(schema_node["items"], dict):
        _validate_schema_node(schema_node["items"], depth=depth + 1)


# ---------------- Strict Pydantic v2 Endpoint Contracts ----------------


class ToolDefinitionModel(BaseModel):
    """Strict Draft 2020-12 candidate tool schema definition."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(..., min_length=1, max_length=64, pattern=TOOL_NAME_REGEX)
    description: str = Field(..., min_length=1, max_length=2048)
    parameters: dict[str, Any]

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Tool description must be a string.")
        cleaned = _ASCII_CONTROL_STRIP_RE.sub("", value)
        if not cleaned.strip():
            raise ValueError("Tool description must not be empty or whitespace-only.")
        return cleaned

    @field_validator("parameters")
    @classmethod
    def _validate_parameters_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("Tool parameters must be a JSON Schema object.")
        if value.get("type") != "object":
            raise ValueError("Tool parameters root schema must specify '\"type\": \"object\"'.")
        if not isinstance(value.get("properties"), dict):
            raise ValueError("Tool parameters root schema must include a '\"properties\"' object.")

        _assert_finite_json_tree(value)
        _validate_schema_node(value)

        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as exc:
            raise ValueError(
                f"Invalid Draft 2020-12 JSON Schema in tool parameters: {exc.message}"
            ) from exc

        return value


class ToolCallModel(BaseModel):
    """Canonical tool invocation structure."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(..., min_length=1, max_length=64, pattern=TOOL_NAME_REGEX)
    arguments: dict[str, Any]

    @field_validator("arguments")
    @classmethod
    def _validate_arguments(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("ToolCall arguments must be a JSON object.")
        _assert_finite_json_tree(value)
        return value


class CompareRequest(BaseModel):
    """Inbound payload for ``POST /v1/compare``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    user_query: str = Field(..., min_length=1, max_length=4096)
    tools: list[ToolDefinitionModel] = Field(..., min_length=1, max_length=16)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, ge=1, le=MAX_NEW_TOKENS)
    expected_calls: list[ToolCallModel] | None = Field(default=None, max_length=16)

    @field_validator("user_query", mode="before")
    @classmethod
    def _sanitize_user_query(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("user_query must be a string.")
        cleaned = _ASCII_CONTROL_STRIP_RE.sub("", value)
        if not cleaned.strip():
            raise ValueError("user_query must not be empty or whitespace-only.")
        return cleaned

    @field_validator("max_new_tokens", mode="before")
    @classmethod
    def _reject_bool_max_tokens(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_new_tokens must be an integer, not a boolean.")
        return value


class AstDiffEntryModel(BaseModel):
    """Field-level AST comparison entry."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    call_index: int = Field(..., ge=0)
    tool_name: str
    path: str
    status: AstDiffStatus
    expected: Any = None
    actual: Any = None


class LiveModelOutput(BaseModel):
    """Dual-mode evaluation diagnostics for a single live model generation."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    raw_text: str
    strict_json_valid: bool
    strict_schema_valid: bool
    lenient_extracted_calls: list[ToolCallModel] | None
    lenient_extraction_mode: LenientExtractionMode
    schema_errors: list[str]
    tool_selection_match: bool | None = None
    arg_f1_pct: float | None = None
    exact_call_match: bool | None = None
    ast_diff: list[AstDiffEntryModel] | None = None
    latency_ms: float = Field(..., ge=0.0)
    generated_tokens: int = Field(..., ge=0)


class DecodingConfigModel(BaseModel):
    """Deterministic greedy decoding metadata."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    do_sample: Literal[False] = False
    temperature: float = 0.0
    max_new_tokens: int = Field(..., ge=1, le=MAX_NEW_TOKENS)


class CompareResponse(BaseModel):
    """Side-by-side Base vs. Fine-Tuned comparison response."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str
    gpu_name: str
    decoding: DecodingConfigModel
    base_output: LiveModelOutput
    finetuned_output: LiveModelOutput
    peak_vram_mb: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Hardware readiness and VRAM telemetry response for ``GET /health``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    status: Literal["ok"] = "ok"
    base_model: str
    quantized_model_id: str
    adapter_repo_id: str
    gpu_name: str
    compute_dtype: ComputeDtype
    vram_allocated_mb: float = Field(..., ge=0.0)
    vram_reserved_mb: float = Field(..., ge=0.0)


# ---------------- Injectable Inference Backends ----------------


@dataclass(frozen=True)
class ModelGeneration:
    """Single-model greedy generation output and timing telemetry."""

    raw_text: str
    latency_ms: float
    generated_tokens: int


@dataclass(frozen=True)
class BackendCompareOutput:
    """Paired Base and Fine-Tuned generation outputs from an inference backend."""

    base: ModelGeneration
    finetuned: ModelGeneration
    peak_vram_mb: float


@dataclass(frozen=True)
class BackendHealth:
    """Hardware and model metadata reported by an inference backend."""

    base_model: str
    quantized_model_id: str
    adapter_repo_id: str
    gpu_name: str
    compute_dtype: ComputeDtype
    vram_allocated_mb: float
    vram_reserved_mb: float


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol implemented by ``MockInferenceBackend`` and ``GpuInferenceBackend``."""

    def health(self) -> BackendHealth | dict[str, Any]:
        """Return model identifiers, compute dtype, and current VRAM stats."""
        ...

    def generate_comparison(
        self,
        user_query: str,
        tools: list[dict[str, Any]],
        max_new_tokens: int,
    ) -> BackendCompareOutput | dict[str, Any]:
        """Run greedy Base and Fine-Tuned generation on the identical ChatML prompt."""
        ...


def _synthesize_schema_value(prop_schema: dict[str, Any], prop_name: str) -> Any:
    """Build a deterministic schema-valid placeholder argument for CPU mock inference."""
    if "enum" in prop_schema and isinstance(prop_schema["enum"], list) and prop_schema["enum"]:
        return prop_schema["enum"][0]
    if "const" in prop_schema:
        return prop_schema["const"]

    schema_type = prop_schema.get("type", "string")
    if isinstance(schema_type, list):
        non_null = [t for t in schema_type if t != "null"]
        schema_type = non_null[0] if non_null else "string"

    if schema_type == "string":
        return f"mock_{prop_name}"
    if schema_type == "integer":
        minimum = prop_schema.get("minimum")
        return int(minimum) if isinstance(minimum, (int, float)) else 1
    if schema_type == "number":
        minimum = prop_schema.get("minimum")
        return float(minimum) if isinstance(minimum, (int, float)) else 1.0
    if schema_type == "boolean":
        return True
    if schema_type == "array":
        items_schema = prop_schema.get("items")
        if isinstance(items_schema, dict) and prop_schema.get("minItems", 0) > 0:
            return [_synthesize_schema_value(items_schema, f"{prop_name}_item")]
        return []
    if schema_type == "object":
        nested_props = prop_schema.get("properties", {})
        nested_req = prop_schema.get("required", [])
        if isinstance(nested_props, dict) and isinstance(nested_req, list):
            return {
                k: _synthesize_schema_value(nested_props.get(k, {"type": "string"}), k)
                for k in sorted(nested_req)
                if k in nested_props
            }
        return {}
    return f"mock_{prop_name}"


class MockInferenceBackend:
    """Deterministic CPU-safe backend simulating Base vs. Fine-Tuned QLoRA behavior."""

    def __init__(
        self,
        *,
        base_model: str = BASE_MODEL_ID,
        quantized_model_id: str = QUANTIZED_MODEL_ID,
        adapter_repo_id: str = DEFAULT_ADAPTER_REPO,
        gpu_name: str = "Tesla T4 (CPU Mock)",
        compute_dtype: ComputeDtype = "float16",
        delay_sec: float = 0.0,
        raise_error: Exception | None = None,
        base_raw_text: str | None = None,
        finetuned_raw_text: str | None = None,
    ) -> None:
        self.base_model = base_model
        self.quantized_model_id = quantized_model_id
        self.adapter_repo_id = adapter_repo_id
        self.gpu_name = gpu_name
        self.compute_dtype: ComputeDtype = compute_dtype
        self.delay_sec = delay_sec
        self.raise_error = raise_error
        self.base_raw_text = base_raw_text
        self.finetuned_raw_text = finetuned_raw_text

    def health(self) -> BackendHealth:
        return BackendHealth(
            base_model=self.base_model,
            quantized_model_id=self.quantized_model_id,
            adapter_repo_id=self.adapter_repo_id,
            gpu_name=self.gpu_name,
            compute_dtype=self.compute_dtype,
            vram_allocated_mb=0.0,
            vram_reserved_mb=0.0,
        )

    def _build_default_calls(
        self,
        user_query: str,
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        lowered = user_query.lower()
        if any(kw in lowered for kw in ("sourdough", "unrelated", "no tool", "abstain")):
            return []

        first_tool = tools[0]
        params = first_tool.get("parameters", {})
        props = params.get("properties", {}) if isinstance(params, dict) else {}
        req_keys = params.get("required", []) if isinstance(params, dict) else []
        chosen_keys = sorted(req_keys) if req_keys else sorted(props.keys())[:1]
        args: dict[str, Any] = {}
        for key in chosen_keys:
            prop_schema = props.get(key, {"type": "string"})
            args[key] = _synthesize_schema_value(
                prop_schema if isinstance(prop_schema, dict) else {"type": "string"},
                key,
            )
        return [{"name": str(first_tool["name"]), "arguments": args}]

    def generate_comparison(
        self,
        user_query: str,
        tools: list[dict[str, Any]],
        max_new_tokens: int,
    ) -> BackendCompareOutput:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        if self.raise_error is not None:
            raise self.raise_error

        synthesized_calls = self._build_default_calls(user_query, tools)
        compact_json = json.dumps(
            synthesized_calls,
            ensure_ascii=False,
            sort_keys=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        fenced_base = f"```json\n{json.dumps(synthesized_calls, indent=2, ensure_ascii=False)}\n```"

        base_text = self.base_raw_text if self.base_raw_text is not None else fenced_base
        ft_text = self.finetuned_raw_text if self.finetuned_raw_text is not None else compact_json

        base_tokens = min(max_new_tokens, max(1, len(base_text) // 4))
        ft_tokens = min(max_new_tokens, max(1, len(ft_text) // 4))

        return BackendCompareOutput(
            base=ModelGeneration(
                raw_text=base_text,
                latency_ms=12.4,
                generated_tokens=base_tokens,
            ),
            finetuned=ModelGeneration(
                raw_text=ft_text,
                latency_ms=9.8,
                generated_tokens=ft_tokens,
            ),
            peak_vram_mb=0.0,
        )


class GpuInferenceBackend:  # pragma: no cover - requires live CUDA / Tesla T4 hardware
    """Single-process 4-bit Base + LoRA adapter toggle backend for Tesla T4 GPUs."""

    def __init__(
        self,
        *,
        quantized_model_id: str = QUANTIZED_MODEL_ID,
        base_model: str = BASE_MODEL_ID,
        adapter_path: str | None = None,
        adapter_repo_id: str | None = None,
    ) -> None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

        self.base_model = base_model
        self.quantized_model_id = quantized_model_id
        self.adapter_repo_id = adapter_repo_id or os.environ.get(
            "TOOLFORGE_ADAPTER_REPO", DEFAULT_ADAPTER_REPO
        )
        resolved_adapter = adapter_path or os.environ.get(
            "TOOLFORGE_ADAPTER_PATH", self.adapter_repo_id
        )

        try:
            from unsloth import FastLanguageModel  # type: ignore[import-not-found]

            has_unsloth = True
        except ImportError:
            FastLanguageModel = None
            has_unsloth = False

        import torch  # type: ignore[import-not-found]
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-untyped]
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("GpuInferenceBackend requires an active CUDA GPU.")

        self._torch = torch
        use_bf16 = bool(torch.cuda.is_bf16_supported())
        self.compute_dtype: ComputeDtype = "bfloat16" if use_bf16 else "float16"
        torch_dtype = torch.bfloat16 if use_bf16 else torch.float16
        self.gpu_name = str(torch.cuda.get_device_name(0))

        if has_unsloth and FastLanguageModel is not None:
            base_m, tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.quantized_model_id,
                max_seq_length=2048,
                dtype=None,
                load_in_4bit=True,
            )
            peft_model = PeftModel.from_pretrained(base_m, resolved_adapter)
            FastLanguageModel.for_inference(peft_model)
            self._model = peft_model
            self._tokenizer = tokenizer
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            tokenizer = AutoTokenizer.from_pretrained(self.quantized_model_id)
            base_m = AutoModelForCausalLM.from_pretrained(
                self.quantized_model_id,
                quantization_config=bnb_cfg,
                device_map={"": 0},
            )
            peft_model = PeftModel.from_pretrained(base_m, resolved_adapter)
            peft_model.eval()
            self._model = peft_model
            self._tokenizer = tokenizer

        self._verify_adapter_isolation()

    def _verify_adapter_isolation(self) -> None:
        """Confirm ``with model.disable_adapter():`` restores distinct base logits."""
        torch = self._torch
        has_nonzero_lora_b = any(
            "lora_B" in name and float(param.detach().abs().max().item()) > 0.0
            for name, param in self._model.named_parameters()
        )
        if not has_nonzero_lora_b:
            return

        probe_ids = self._tokenizer(
            "<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\n",
            return_tensors="pt",
        )["input_ids"].to(self._model.device)

        with torch.inference_mode():
            logits_ft = self._model(input_ids=probe_ids).logits[:, -1, :].float()
            with self._model.disable_adapter():
                logits_base = self._model(input_ids=probe_ids).logits[:, -1, :].float()

        if torch.allclose(logits_ft, logits_base, atol=1e-4):
            os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"

    def health(self) -> BackendHealth:
        torch = self._torch
        allocated_mb = round(float(torch.cuda.memory_allocated(0)) / (1024 * 1024), 2)
        reserved_mb = round(float(torch.cuda.memory_reserved(0)) / (1024 * 1024), 2)
        return BackendHealth(
            base_model=self.base_model,
            quantized_model_id=self.quantized_model_id,
            adapter_repo_id=self.adapter_repo_id,
            gpu_name=self.gpu_name,
            compute_dtype=self.compute_dtype,
            vram_allocated_mb=allocated_mb,
            vram_reserved_mb=reserved_mb,
        )

    def _generate_single(self, input_ids: Any, attention_mask: Any, max_new_tokens: int) -> ModelGeneration:
        torch = self._torch
        prompt_len = int(input_ids.shape[-1])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        output_ids = self._model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        gen_ids = output_ids[0, prompt_len:]
        gen_tokens = int(gen_ids.shape[0])
        raw_text = str(self._tokenizer.decode(gen_ids, skip_special_tokens=True))
        return ModelGeneration(
            raw_text=raw_text,
            latency_ms=elapsed_ms,
            generated_tokens=gen_tokens,
        )

    def generate_comparison(
        self,
        user_query: str,
        tools: list[dict[str, Any]],
        max_new_tokens: int,
    ) -> BackendCompareOutput:
        from toolforge.prompts import build_messages

        torch = self._torch
        messages = build_messages(user_query=user_query, tools=tools, expected_calls=None)
        prompt_text = str(
            self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                tools=None,
            )
        )
        encoded = self._tokenizer(prompt_text, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self._model.device)
        attention_mask = encoded["attention_mask"].to(self._model.device)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        with self._model.disable_adapter(), torch.inference_mode():
            base_gen = self._generate_single(input_ids, attention_mask, max_new_tokens)

        with torch.inference_mode():
            ft_gen = self._generate_single(input_ids, attention_mask, max_new_tokens)

        peak_vram_mb = round(float(torch.cuda.max_memory_allocated(0)) / (1024 * 1024), 2)
        return BackendCompareOutput(
            base=base_gen,
            finetuned=ft_gen,
            peak_vram_mb=peak_vram_mb,
        )


# ---------------- Defense-in-Depth ASGI Middleware ----------------


class _PayloadTooLargeError(Exception):
    """Internal sentinel raised when streamed HTTP request chunks exceed max_body_bytes."""


class MaxBodySizeMiddleware:
    """Pure ASGI body-size cap checking both Content-Length and streamed byte chunks."""

    def __init__(self, app: ASGIApp, *, max_body_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def _send_413(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = StrictJSONResponse(
            status_code=413,
            content={"error": "payload_too_large", "max_bytes": self.max_body_bytes},
        )
        await response(scope, receive, send)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for raw_name, raw_val in scope.get("headers", []):
            if raw_name.lower() == b"content-length":
                try:
                    declared_len = int(raw_val.decode("latin-1").strip())
                except ValueError:
                    response = StrictJSONResponse(
                        status_code=400,
                        content={"error": "invalid_content_length"},
                    )
                    await response(scope, receive, send)
                    return
                if declared_len > self.max_body_bytes:
                    await self._send_413(scope, receive, send)
                    return

        received_bytes = 0
        response_started = False

        async def guarded_receive() -> Message:
            nonlocal received_bytes
            message = await receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_body_bytes:
                    raise _PayloadTooLargeError
            return message

        async def tracked_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, guarded_receive, tracked_send)
        except _PayloadTooLargeError:
            if not response_started:
                await self._send_413(scope, receive, send)


class SlidingWindowRateLimiter:
    """Per-IP in-memory sliding-window rate limiter keyed on CF-Connecting-IP."""

    def __init__(self, *, max_requests: int = RATE_LIMIT_MAX_REQUESTS, window_sec: float = float(RATE_LIMIT_WINDOW_SEC)) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._buckets: dict[str, collections.deque[float]] = {}

    def check_and_record(self, client_ip: str, *, now: float | None = None) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_sec)`` for ``client_ip`` at monotonic time ``now``."""
        current = time.monotonic() if now is None else now
        cutoff = current - self.window_sec

        if len(self._buckets) > 1024:
            stale_ips = [
                ip for ip, dq in self._buckets.items() if not dq or dq[-1] <= cutoff
            ]
            for ip in stale_ips:
                self._buckets.pop(ip, None)

        bucket = self._buckets.get(client_ip)
        if bucket is None:
            bucket = collections.deque()
            self._buckets[client_ip] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, math.ceil(self.window_sec - (current - bucket[0])))
            return False, retry_after

        bucket.append(current)
        return True, 0


class RateLimitMiddleware:
    """ASGI sliding-window rate limiter enforcing per-IP caps on POST routes."""

    def __init__(self, app: ASGIApp, *, limiter: SlidingWindowRateLimiter) -> None:
        self.app = app
        self.limiter = limiter

    @staticmethod
    def _extract_client_ip(scope: Scope) -> str:
        for raw_name, raw_val in scope.get("headers", []):
            if raw_name.lower() == b"cf-connecting-ip":
                decoded = raw_val.decode("latin-1").strip()
                if decoded:
                    return decoded.split(",")[0].strip()
        client = scope.get("client")
        if isinstance(client, (tuple, list)) and client and client[0]:
            return str(client[0])
        return "127.0.0.1"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if method == "POST":
            client_ip = self._extract_client_ip(scope)
            allowed, retry_after_sec = self.limiter.check_and_record(client_ip)
            if not allowed:
                response = StrictJSONResponse(
                    status_code=429,
                    content={
                        "error": "rate_limit_exceeded",
                        "retry_after_sec": retry_after_sec,
                    },
                    headers={"Retry-After": str(retry_after_sec)},
                )
                await response(scope, receive, send)
                return

        await self.app(scope, receive, send)


# ---------------- Normalization Helpers ----------------


def _coerce_backend_health(raw_health: BackendHealth | dict[str, Any]) -> HealthResponse:
    if isinstance(raw_health, BackendHealth):
        return HealthResponse(
            status="ok",
            base_model=raw_health.base_model,
            quantized_model_id=raw_health.quantized_model_id,
            adapter_repo_id=raw_health.adapter_repo_id,
            gpu_name=raw_health.gpu_name,
            compute_dtype=raw_health.compute_dtype,
            vram_allocated_mb=round(max(0.0, float(raw_health.vram_allocated_mb)), 2),
            vram_reserved_mb=round(max(0.0, float(raw_health.vram_reserved_mb)), 2),
        )
    return HealthResponse(
        status="ok",
        base_model=str(raw_health.get("base_model", BASE_MODEL_ID)),
        quantized_model_id=str(raw_health.get("quantized_model_id", QUANTIZED_MODEL_ID)),
        adapter_repo_id=str(raw_health.get("adapter_repo_id", DEFAULT_ADAPTER_REPO)),
        gpu_name=str(raw_health.get("gpu_name", "Unknown")),
        compute_dtype=(
            "bfloat16" if raw_health.get("compute_dtype") == "bfloat16" else "float16"
        ),
        vram_allocated_mb=round(max(0.0, float(raw_health.get("vram_allocated_mb", 0.0))), 2),
        vram_reserved_mb=round(max(0.0, float(raw_health.get("vram_reserved_mb", 0.0))), 2),
    )


def _coerce_generation(raw_gen: ModelGeneration | dict[str, Any]) -> ModelGeneration:
    if isinstance(raw_gen, ModelGeneration):
        return raw_gen
    return ModelGeneration(
        raw_text=str(raw_gen["raw_text"]),
        latency_ms=round(max(0.0, float(raw_gen.get("latency_ms", 0.0))), 2),
        generated_tokens=max(0, int(raw_gen.get("generated_tokens", 0))),
    )


def _coerce_compare_output(raw_comp: BackendCompareOutput | dict[str, Any]) -> BackendCompareOutput:
    if isinstance(raw_comp, BackendCompareOutput):
        return raw_comp
    return BackendCompareOutput(
        base=_coerce_generation(raw_comp["base"]),
        finetuned=_coerce_generation(raw_comp["finetuned"]),
        peak_vram_mb=round(max(0.0, float(raw_comp.get("peak_vram_mb", 0.0))), 2),
    )


def _parse_allowed_origins_env() -> list[str]:
    raw_origins = os.environ.get("TOOLFORGE_ALLOWED_ORIGINS", "")
    origins: list[str] = []
    for entry in raw_origins.split(","):
        cleaned = entry.strip()
        if cleaned and cleaned != "*":
            origins.append(cleaned)
    return origins


def _resolve_default_backend() -> InferenceBackend:
    if os.environ.get("TOOLFORGE_LOAD_GPU", "0").strip() == "1":  # pragma: no cover
        return GpuInferenceBackend()
    return MockInferenceBackend()


# ---------------- FastAPI Application Factory ----------------


def create_app(
    backend: InferenceBackend | None = None,
    max_body_bytes: int = MAX_REQUEST_BODY_BYTES,
    rate_limit_requests: int = RATE_LIMIT_MAX_REQUESTS,
    rate_limit_window_sec: float = float(RATE_LIMIT_WINDOW_SEC),
    gpu_timeout_sec: float = SEMAPHORE_TIMEOUT_SEC,
) -> FastAPI:
    """Create the hardened ToolForge Live GPU Bridge FastAPI application."""
    active_backend: InferenceBackend = backend if backend is not None else _resolve_default_backend()
    gpu_semaphore = asyncio.Semaphore(1)
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=rate_limit_requests,
        window_sec=rate_limit_window_sec,
    )

    fastapi_app = FastAPI(
        title="ToolForge Live GPU Inference Bridge",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        default_response_class=StrictJSONResponse,
    )
    fastapi_app.state.backend = active_backend
    fastapi_app.state.gpu_semaphore = gpu_semaphore
    fastapi_app.state.rate_limiter = rate_limiter

    @fastapi_app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> StrictJSONResponse:
        sanitized_errors: list[dict[str, Any]] = []
        for err in exc.errors():
            sanitized_errors.append(
                {
                    "loc": [str(part) for part in err.get("loc", ())],
                    "msg": str(err.get("msg", "Validation error")),
                    "type": str(err.get("type", "value_error")),
                }
            )
        return StrictJSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": sanitized_errors},
        )

    @fastapi_app.exception_handler(Exception)
    async def _handle_unexpected_exception(
        request: Request, _exc: Exception
    ) -> StrictJSONResponse:
        req_id = getattr(request.state, "request_id", f"req_{uuid4().hex[:12]}")
        return StrictJSONResponse(
            status_code=500,
            content={"error": "inference_failed", "request_id": req_id},
        )

    @fastapi_app.get("/health", response_model=HealthResponse)
    async def get_health() -> StrictJSONResponse:
        request_id = f"req_{uuid4().hex[:12]}"
        try:
            raw_health = await anyio.to_thread.run_sync(active_backend.health)
            validated = _coerce_backend_health(raw_health)
            return StrictJSONResponse(status_code=200, content=validated.model_dump())
        except Exception:
            return StrictJSONResponse(
                status_code=500,
                content={"error": "inference_failed", "request_id": request_id},
            )

    @fastapi_app.post("/v1/compare", response_model=CompareResponse)
    async def post_compare(payload: CompareRequest, request: Request) -> StrictJSONResponse:
        from toolforge.eval.ast_scorer import score_live_output

        request_id = f"req_{uuid4().hex[:12]}"
        request.state.request_id = request_id

        try:
            await asyncio.wait_for(gpu_semaphore.acquire(), timeout=gpu_timeout_sec)
        except TimeoutError:
            return StrictJSONResponse(
                status_code=503,
                content={
                    "error": "gpu_busy",
                    "detail": "Inference queue busy; retry shortly.",
                },
            )

        try:
            tools_dicts = [tool.model_dump() for tool in payload.tools]
            expected_calls_dicts = (
                [call.model_dump() for call in payload.expected_calls]
                if payload.expected_calls is not None
                else None
            )

            raw_comp = await anyio.to_thread.run_sync(
                active_backend.generate_comparison,
                payload.user_query,
                tools_dicts,
                payload.max_new_tokens,
            )
            comp = _coerce_compare_output(raw_comp)
            health_snapshot = _coerce_backend_health(
                await anyio.to_thread.run_sync(active_backend.health)
            )

            base_scored = score_live_output(
                comp.base.raw_text,
                tools_dicts,
                expected_calls=expected_calls_dicts,
                latency_ms=comp.base.latency_ms,
                generated_tokens=comp.base.generated_tokens,
            )
            ft_scored = score_live_output(
                comp.finetuned.raw_text,
                tools_dicts,
                expected_calls=expected_calls_dicts,
                latency_ms=comp.finetuned.latency_ms,
                generated_tokens=comp.finetuned.generated_tokens,
            )

            response_model = CompareResponse(
                request_id=request_id,
                gpu_name=health_snapshot.gpu_name,
                decoding=DecodingConfigModel(
                    do_sample=False,
                    temperature=0.0,
                    max_new_tokens=payload.max_new_tokens,
                ),
                base_output=LiveModelOutput.model_validate(base_scored),
                finetuned_output=LiveModelOutput.model_validate(ft_scored),
                peak_vram_mb=round(max(0.0, float(comp.peak_vram_mb)), 2),
            )
            return StrictJSONResponse(status_code=200, content=response_model.model_dump())
        except Exception:
            return StrictJSONResponse(
                status_code=500,
                content={"error": "inference_failed", "request_id": request_id},
            )
        finally:
            gpu_semaphore.release()

    # Register middleware from innermost to outermost so CORSMiddleware wraps all responses
    fastapi_app.add_middleware(RateLimitMiddleware, limiter=rate_limiter)
    fastapi_app.add_middleware(MaxBodySizeMiddleware, max_body_bytes=max_body_bytes)
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_allowed_origins_env(),
        allow_origin_regex=DEFAULT_CORS_ORIGIN_REGEX,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    return fastapi_app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    """Loopback CLI entrypoint (`127.0.0.1:8000` by default)."""
    parser = argparse.ArgumentParser(
        description="Start the ToolForge loopback FastAPI Live GPU Inference Bridge."
    )
    parser.add_argument(
        "--host",
        default=SERVE_HOST,
        help="Loopback bind address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=SERVE_PORT,
        help="Loopback TCP port (default: 8000).",
    )
    parser.add_argument(
        "--adapter-path",
        default=os.environ.get("TOOLFORGE_ADAPTER_PATH", "outputs/toolforge-qwen25-3b-lora"),
        help="Local LoRA directory or Hugging Face Hub repo ID.",
    )
    parser.add_argument(
        "--adapter-repo",
        default=os.environ.get("TOOLFORGE_ADAPTER_REPO", DEFAULT_ADAPTER_REPO),
        help="Canonical Hugging Face Hub adapter repo ID reported in /health.",
    )
    parser.add_argument(
        "--mock-cpu",
        action="store_true",
        help="Use deterministic MockInferenceBackend instead of loading CUDA weights.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Instantiate the FastAPI app and exit 0 without starting uvicorn.",
    )
    args = parser.parse_args(argv)

    backend: InferenceBackend
    if args.mock_cpu:
        backend = MockInferenceBackend(adapter_repo_id=args.adapter_repo)
    else:  # pragma: no cover
        backend = GpuInferenceBackend(
            adapter_path=args.adapter_path,
            adapter_repo_id=args.adapter_repo,
        )

    serve_app = create_app(backend=backend)
    if args.check_only:
        return 0

    import uvicorn  # pragma: no cover

    uvicorn.run(serve_app, host=args.host, port=args.port, log_level="info")  # pragma: no cover
    return 0  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
