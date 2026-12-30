import { describe, expect, it, vi } from "vitest";
import {
  probeBridgeHealth,
  runBridgeCompare,
  validateBridgeUrl,
} from "../lib/liveBridge";
import type {
  CompareRequest,
  CompareResponse,
  HealthResponse,
} from "../types/schemas";

const VALID_COMPARE_REQ: CompareRequest = {
  user_query: "Fetch Q3 revenue for NVDA.",
  tools: [
    {
      name: "get_stock_fundamentals",
      description: "Fetch financial metrics for an equity ticker.",
      parameters: {
        type: "object",
        properties: {
          ticker: { type: "string" },
        },
        required: ["ticker"],
      },
    },
  ],
  max_new_tokens: 256,
  expected_calls: null,
};

const MOCK_HEALTH_OK: HealthResponse = {
  status: "ok",
  base_model: "Qwen/Qwen2.5-3B-Instruct",
  quantized_model_id: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
  adapter_repo_id: "nithishkumar2022020/qwen25-3b-toolforge-qlora",
  gpu_name: "Tesla T4",
  compute_dtype: "float16",
  vram_allocated_mb: 2940.2,
  vram_reserved_mb: 3200.0,
};

const MOCK_COMPARE_OK: CompareResponse = {
  request_id: "req_test_12345",
  gpu_name: "Tesla T4",
  decoding: {
    do_sample: false,
    temperature: 0.0,
    max_new_tokens: 256,
  },
  base_output: {
    raw_text:
      '```json\n[{"name":"get_stock_fundamentals","arguments":{"ticker":"NVDA"}}]\n```',
    strict_json_valid: false,
    strict_schema_valid: false,
    lenient_extracted_calls: [
      { name: "get_stock_fundamentals", arguments: { ticker: "NVDA" } },
    ],
    lenient_extraction_mode: "markdown_fence",
    schema_errors: ["Markdown code fence disallowed"],
    tool_selection_match: null,
    arg_f1_pct: null,
    exact_call_match: null,
    ast_diff: null,
    latency_ms: 380.4,
    generated_tokens: 28,
  },
  finetuned_output: {
    raw_text:
      '[{"name":"get_stock_fundamentals","arguments":{"ticker":"NVDA"}}]',
    strict_json_valid: true,
    strict_schema_valid: true,
    lenient_extracted_calls: [
      { name: "get_stock_fundamentals", arguments: { ticker: "NVDA" } },
    ],
    lenient_extraction_mode: "raw_json",
    schema_errors: [],
    tool_selection_match: null,
    arg_f1_pct: null,
    exact_call_match: null,
    ast_diff: null,
    latency_ms: 245.9,
    generated_tokens: 19,
  },
  peak_vram_mb: 3055.0,
};

describe("validateBridgeUrl", () => {
  it.each([
    [
      "https://abc-def.trycloudflare.com",
      "https://abc-def.trycloudflare.com",
    ],
    [
      "https://abc-def.trycloudflare.com/",
      "https://abc-def.trycloudflare.com",
    ],
    ["http://localhost:8000", "http://localhost:8000"],
    ["http://127.0.0.1:8000", "http://127.0.0.1:8000"],
    [
      "  https://abc-def.trycloudflare.com/  ",
      "https://abc-def.trycloudflare.com",
    ],
    ["http://localhost:8000/", "http://localhost:8000"],
    ["http://127.0.0.1:8000/", "http://127.0.0.1:8000"],
  ])(
    "accepts valid endpoint %j and normalizes origin to %s",
    (input, expectedOrigin) => {
      const result = validateBridgeUrl(input);
      expect(result.ok).toBe(true);
      expect(result.valid).toBe(true);
      if (result.ok) {
        expect(result.origin).toBe(expectedOrigin);
        expect(result.origin.endsWith("/")).toBe(false);
      }
    },
  );

  it.each([
    "https://evil.com",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "https://foo.trycloudflare.com:8443",
    "https://foo.trycloudflare.com:443",
    "https://sub.foo.trycloudflare.com",
    "http://foo.trycloudflare.com",
    "javascript:alert(1)",
    "https://user:pass@foo.trycloudflare.com",
    "https://foo.trycloudflare.com/v1",
    "https://foo.trycloudflare.com?token=1",
    "https://foo.trycloudflare.com#frag",
    "",
    "   ",
    "https://foo.trycloudflare.com /health",
  ])("rejects disallowed or malformed URL %j", (badUrl) => {
    const result = validateBridgeUrl(badUrl);
    expect(result.ok).toBe(false);
    expect(result.valid).toBe(false);
    if (!result.ok) {
      expect(result.error.length).toBeGreaterThan(0);
    }
  });
});

describe("probeBridgeHealth", () => {
  it("resolves HealthResponse on HTTP 200 and normalizes trailing slash", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(MOCK_HEALTH_OK), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const health = await probeBridgeHealth("https://abc-def.trycloudflare.com/");

    expect(health).toEqual(MOCK_HEALTH_OK);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "https://abc-def.trycloudflare.com/health",
    );
  });

  it("throws descriptive error on HTTP 503 during /health probe", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("Service Unavailable", { status: 503 }),
    );

    await expect(probeBridgeHealth("http://localhost:8000")).rejects.toThrow(
      /HTTP 503/,
    );
  });

  it("rejects disallowed bridge URLs before invoking fetch", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    await expect(probeBridgeHealth("https://evil.com")).rejects.toThrow(
      /trycloudflare\.com/,
    );
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});

describe("runBridgeCompare", () => {
  it("resolves CompareResponse on HTTP 200 and serializes expected_calls payload", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(MOCK_COMPARE_OK), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const reqWithExpected: CompareRequest = {
      ...VALID_COMPARE_REQ,
      expected_calls: [
        { name: "get_stock_fundamentals", arguments: { ticker: "NVDA" } },
      ],
    };

    const res = await runBridgeCompare(
      "https://abc-def.trycloudflare.com/",
      reqWithExpected,
    );

    expect(res).toEqual(MOCK_COMPARE_OK);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy.mock.calls[0]?.[0]).toBe(
      "https://abc-def.trycloudflare.com/v1/compare",
    );
    const requestInit = fetchSpy.mock.calls[0]?.[1];
    expect(JSON.parse(String(requestInit?.body))).toEqual(reqWithExpected);
  });

  it("maps HTTP 413 Payload Too Large to a clear 32 KiB limit error", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "Payload exceeds 32768 bytes" }), {
        status: 413,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(
      runBridgeCompare("http://localhost:8000", VALID_COMPARE_REQ),
    ).rejects.toThrow(/HTTP 413 Payload Too Large/);
  });

  it("maps HTTP 422 Unprocessable Entity including server validation detail", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({ detail: "max_new_tokens must be <= 512" }),
        {
          status: 422,
          headers: { "Content-Type": "application/json" },
        },
      ),
    );

    await expect(
      runBridgeCompare("http://127.0.0.1:8000", VALID_COMPARE_REQ),
    ).rejects.toThrow(
      /HTTP 422 Unprocessable Entity.*max_new_tokens must be <= 512/,
    );
  });

  it("maps HTTP 429 Too Many Requests and surfaces the Retry-After header", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "Rate limit exceeded" }), {
        status: 429,
        headers: {
          "Content-Type": "application/json",
          "Retry-After": "15",
        },
      }),
    );

    await expect(
      runBridgeCompare("https://abc-def.trycloudflare.com", VALID_COMPARE_REQ),
    ).rejects.toThrow(/HTTP 429 Too Many Requests, Retry-After: 15s/);
  });

  it("maps HTTP 503 Service Busy to single-flight GPU semaphore error", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: "GPU semaphore busy" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      }),
    );

    await expect(
      runBridgeCompare("https://abc-def.trycloudflare.com", VALID_COMPARE_REQ),
    ).rejects.toThrow(/HTTP 503 Service Busy/);
  });

  it("rejects disallowed bridge origins before sending /v1/compare POST", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    await expect(
      runBridgeCompare("http://localhost:5173", VALID_COMPARE_REQ),
    ).rejects.toThrow(/localhost:8000/);
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
