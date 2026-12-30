"""Security, schema-validation, rate-limiting, concurrency, and CORS tests for `toolforge.serve`."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from toolforge.serve import (
    MockInferenceBackend,
    SlidingWindowRateLimiter,
    create_app,
)
from toolforge.serve import main as serve_main


def _valid_compare_payload(
    weather_tool: dict[str, Any],
    *,
    expected_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "user_query": "What is the current weather in Tokyo?",
        "tools": [weather_tool],
        "max_new_tokens": 256,
    }
    if expected_calls is not None:
        payload["expected_calls"] = expected_calls
    return payload


def test_health_endpoint_ok_and_zero_secret_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `GET /health` returns strict `HealthResponse` with zero environment/token leakage."""
    fake_hf = "hf_" + "SuperSecretTokenValue1234567890"  # noqa: S105
    fake_gh = "ghp_" + "SuperSecretGitHubToken1234567890"  # noqa: S105
    monkeypatch.setenv("HF_TOKEN", fake_hf)
    monkeypatch.setenv("GITHUB_TOKEN", fake_gh)

    app = create_app(backend=MockInferenceBackend())
    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert set(body.keys()) == {
        "status",
        "base_model",
        "quantized_model_id",
        "adapter_repo_id",
        "gpu_name",
        "compute_dtype",
        "vram_allocated_mb",
        "vram_reserved_mb",
    }
    assert fake_hf not in resp.text
    assert fake_gh not in resp.text


def test_compare_with_expected_calls_vs_none_nullable_contract(
    weather_tool: dict[str, Any],
) -> None:
    """Verify `POST /v1/compare` populates ground-truth metrics when `expected_calls` is set and `None` when omitted."""
    backend = MockInferenceBackend(
        base_raw_text='```json\n[{"name": "get_weather", "arguments": {"city": "Tokyo"}}]\n```',
        finetuned_raw_text='[{"name":"get_weather","arguments":{"city":"Tokyo"}}]',
    )
    app = create_app(backend=backend)

    with TestClient(app) as client:
        # 1. With expected_calls provided
        with_gt = client.post(
            "/v1/compare",
            json=_valid_compare_payload(
                weather_tool,
                expected_calls=[{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
            ),
        )
        assert with_gt.status_code == 200
        gt_data = with_gt.json()
        assert gt_data["decoding"] == {
            "do_sample": False,
            "temperature": 0.0,
            "max_new_tokens": 256,
        }
        assert gt_data["base_output"]["strict_schema_valid"] is False
        assert gt_data["base_output"]["lenient_extraction_mode"] == "markdown_fence"
        assert gt_data["base_output"]["exact_call_match"] is True
        assert gt_data["base_output"]["arg_f1_pct"] == 100.0
        assert isinstance(gt_data["base_output"]["ast_diff"], list)

        assert gt_data["finetuned_output"]["strict_schema_valid"] is True
        assert gt_data["finetuned_output"]["exact_call_match"] is True
        assert gt_data["finetuned_output"]["tool_selection_match"] is True
        assert gt_data["finetuned_output"]["arg_f1_pct"] == 100.0

        # 2. With expected_calls=None (custom ad-hoc prompt)
        without_gt = client.post(
            "/v1/compare",
            json=_valid_compare_payload(weather_tool, expected_calls=None),
        )
        assert without_gt.status_code == 200
        custom_data = without_gt.json()
        for model_key in ("base_output", "finetuned_output"):
            out = custom_data[model_key]
            assert out["tool_selection_match"] is None
            assert out["arg_f1_pct"] is None
            assert out["exact_call_match"] is None
            assert out["ast_diff"] is None


def test_request_body_over_32kib_returns_413(
    weather_tool: dict[str, Any],
) -> None:
    """Verify bodies exceeding `32,768` bytes are rejected with `HTTP 413`."""
    app = create_app(backend=MockInferenceBackend(), max_body_bytes=32_768)
    oversized_body = (
        '{"user_query":"' + ("A" * 33_500) + '","tools":[' + str(weather_tool).replace("'", '"') + "]}"
    ).encode("utf-8")
    assert len(oversized_body) > 32_768

    with TestClient(app) as client:
        resp = client.post(
            "/v1/compare",
            content=oversized_body,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413
        assert resp.json()["error"] == "payload_too_large"

        # Invalid Content-Length header returns 400
        bad_cl = client.post(
            "/v1/compare",
            content=b"{}",
            headers={"Content-Type": "application/json", "Content-Length": "not-an-int"},
        )
        assert bad_cl.status_code == 400


@pytest.mark.parametrize(
    ("mutator", "reason"),
    [
        (lambda p: p.update({"tools": []}), "empty_tools"),
        (lambda p: p.update({"max_new_tokens": 513}), "max_new_tokens_gt_512"),
        (lambda p: p.update({"max_new_tokens": True}), "bool_max_new_tokens"),
        (lambda p: p.update({"user_query": "   \t\n  "}), "whitespace_only_query"),
        (lambda p: p.update({"unknown_extra_field": "forbid_me"}), "unknown_extra_field"),
        (
            lambda p: p["tools"][0]["parameters"].update({"type": "array"}),
            "non_object_root_schema",
        ),
        (
            lambda p: p["tools"][0]["parameters"]["properties"]["city"].update(
                {"type": "invalid_draft202012_type"}
            ),
            "invalid_json_schema_type",
        ),
        (
            lambda p: p["tools"][0]["parameters"]["properties"]["city"].update(
                {"required": True}
            ),
            "boolean_required_inside_property",
        ),
    ],
)
def test_invalid_payloads_return_422(
    weather_tool: dict[str, Any],
    mutator: Any,
    reason: str,
) -> None:
    """Verify strict Pydantic v2 + `Draft202012Validator.check_schema` rejects invalid inputs with `422`."""
    import copy

    app = create_app(backend=MockInferenceBackend(), rate_limit_requests=100)
    payload = copy.deepcopy(_valid_compare_payload(weather_tool))
    mutator(payload)

    with TestClient(app) as client:
        resp = client.post("/v1/compare", json=payload)

    assert resp.status_code == 422, f"Expected 422 for {reason}, got {resp.status_code}: {resp.text}"
    assert resp.json()["error"] == "validation_error"


def test_rate_limiter_enforces_12_requests_per_60s_with_retry_after(
    weather_tool: dict[str, Any],
) -> None:
    """Verify 13th `POST /v1/compare` within 60s returns `HTTP 429` and `Retry-After` header."""
    app = create_app(
        backend=MockInferenceBackend(),
        rate_limit_requests=12,
        rate_limit_window_sec=60.0,
    )
    payload = _valid_compare_payload(weather_tool)
    headers = {"CF-Connecting-IP": "203.0.113.42"}

    with TestClient(app) as client:
        for i in range(12):
            ok_resp = client.post("/v1/compare", json=payload, headers=headers)
            assert ok_resp.status_code == 200, f"Request {i + 1} unexpectedly failed"

        throttled = client.post("/v1/compare", json=payload, headers=headers)
        assert throttled.status_code == 429
        assert "retry-after" in {k.lower() for k in throttled.headers}
        assert int(throttled.headers["Retry-After"]) >= 1
        assert throttled.json()["error"] == "rate_limit_exceeded"

        # Distinct client IP still has its own independent bucket, and GET /health is unthrottled
        other_ip = client.post(
            "/v1/compare",
            json=payload,
            headers={"CF-Connecting-IP": "203.0.113.99"},
        )
        assert other_ip.status_code == 200
        assert client.get("/health", headers=headers).status_code == 200


def test_semaphore_contention_returns_503(
    weather_tool: dict[str, Any],
) -> None:
    """Verify `asyncio.Semaphore(1)` contention returns `HTTP 503` (`gpu_busy`) on timeout."""
    slow_backend = MockInferenceBackend(delay_sec=0.25)
    app = create_app(
        backend=slow_backend,
        gpu_timeout_sec=0.04,
        rate_limit_requests=50,
    )
    payload = _valid_compare_payload(weather_tool)

    with TestClient(app) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(client.post, "/v1/compare", json=payload)
            f2 = pool.submit(client.post, "/v1/compare", json=payload)
            statuses = sorted([f1.result().status_code, f2.result().status_code])

    assert statuses == [200, 503]


def test_strict_cors_allows_pages_and_localhost_but_denies_evil_origin(
    weather_tool: dict[str, Any],
) -> None:
    """Verify strict CORS allowlist permits Cloudflare Pages & localhost while blocking `https://evil.com`."""
    app = create_app(backend=MockInferenceBackend(), rate_limit_requests=50)

    allowed_origins = [
        "https://toolforge-workbench.pages.dev",
        "https://preview-branch.toolforge-workbench.pages.dev",
        "http://localhost:5173",
        "http://127.0.0.1:8000",
    ]
    denied_origins = [
        "https://evil.com",
        "http://evil.com",
        "https://toolforge-workbench.pages.dev.evil.com",
        "http://pages.dev",
    ]

    with TestClient(app) as client:
        for origin in allowed_origins:
            preflight = client.options(
                "/v1/compare",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == origin

        for bad_origin in denied_origins:
            denied = client.options(
                "/v1/compare",
                headers={
                    "Origin": bad_origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type",
                },
            )
            assert "access-control-allow-origin" not in {k.lower() for k in denied.headers}

            post_denied = client.post(
                "/v1/compare",
                json=_valid_compare_payload(weather_tool),
                headers={"Origin": bad_origin},
            )
            assert "access-control-allow-origin" not in {k.lower() for k in post_denied.headers}


def test_sanitized_500_on_backend_failure_and_cli_check_only(
    weather_tool: dict[str, Any],
) -> None:
    """Ensure backend exceptions return sanitized `500` without leaking internal tracebacks, plus CLI `--check-only`."""
    failing_backend = MockInferenceBackend(
        raise_error=RuntimeError("Internal secret /root/private_key.pem")
    )
    app = create_app(backend=failing_backend)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/v1/compare", json=_valid_compare_payload(weather_tool))
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"] == "inference_failed"
        assert "private_key" not in resp.text

    # Dict-returning custom backend exercises coercion helpers + CLI --mock-cpu --check-only
    class _DictBackend:
        def health(self) -> dict[str, Any]:
            return {"gpu_name": "CustomDictGPU", "compute_dtype": "bfloat16"}

        def generate_comparison(
            self,
            user_query: str,
            tools: list[dict[str, Any]],
            max_new_tokens: int,
        ) -> dict[str, Any]:
            _ = (user_query, tools, max_new_tokens)
            return {
                "base": {"raw_text": "[]", "latency_ms": 5.0, "generated_tokens": 2},
                "finetuned": {"raw_text": "[]", "latency_ms": 4.0, "generated_tokens": 2},
                "peak_vram_mb": 128.5,
            }

    dict_app = create_app(backend=_DictBackend())
    with TestClient(dict_app) as client:
        assert client.get("/health").json()["compute_dtype"] == "bfloat16"
        assert client.post("/v1/compare", json=_valid_compare_payload(weather_tool)).status_code == 200

    assert serve_main(["--mock-cpu", "--check-only"]) == 0

    # Default MockInferenceBackend synthesis across rich schema types + abstention keywords
    rich_tool = {
        "name": "complex_action",
        "description": "Test all mock synthesis branches.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["fast", "accurate"]},
                "version": {"const": 2},
                "count": {"type": "integer", "minimum": 3},
                "score": {"type": "number", "minimum": 0.5},
                "flag": {"type": "boolean"},
                "items": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "meta": {
                    "type": "object",
                    "properties": {"tag": {"type": ["string", "null"]}},
                    "required": ["tag"],
                },
            },
            "required": ["mode", "version", "count", "score", "flag", "items", "meta"],
            "additionalProperties": False,
        },
    }
    synth_app = create_app(backend=MockInferenceBackend(), rate_limit_requests=50)
    with TestClient(synth_app) as client:
        r_call = client.post(
            "/v1/compare",
            json={"user_query": "Run complex action now.", "tools": [rich_tool]},
        )
        assert r_call.status_code == 200
        assert r_call.json()["finetuned_output"]["strict_schema_valid"] is True

        r_abs = client.post(
            "/v1/compare",
            json={"user_query": "How do I bake sourdough bread?", "tools": [rich_tool]},
        )
        assert r_abs.status_code == 200
        assert r_abs.json()["finetuned_output"]["lenient_extracted_calls"] == []

    # SlidingWindowRateLimiter stale-IP eviction when > 1024 IPs are tracked
    limiter = SlidingWindowRateLimiter(max_requests=2, window_sec=10.0)
    for idx in range(1030):
        assert limiter.check_and_record(f"10.0.{idx // 256}.{idx % 256}", now=100.0)[0] is True
    assert limiter.check_and_record("10.9.9.9", now=200.0)[0] is True
    assert len(limiter._buckets) < 100
