import type {
  CompareRequest,
  CompareResponse,
  HealthResponse,
} from "../types/schemas";

export type BridgeValidationResult =
  | {
      ok: true;
      valid: true;
      origin: string;
      error?: undefined;
    }
  | {
      ok: false;
      valid: false;
      error: string;
      origin?: undefined;
    };

const TRYCLOUDFLARE_HOST_RE =
  /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.trycloudflare\.com$/i;

const RAW_SCHEME_AUTHORITY_RE = /^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/([^/?#\\]+)(\/?)$/;

function rejectBridgeUrl(error: string): BridgeValidationResult {
  return { ok: false, valid: false, error };
}

/**
 * Strictly validates a live GPU bridge endpoint against the `_headers` CSP `connect-src` allowlist:
 * 1) `https://<subdomain>.trycloudflare.com` with empty port (no explicit `:443` or custom port, single DNS label)
 * 2) `http://localhost:8000` or `http://127.0.0.1:8000`
 */
export function validateBridgeUrl(rawUrl: string): BridgeValidationResult {
  if (typeof rawUrl !== "string") {
    return rejectBridgeUrl(
      "Bridge URL must be a string (https://<subdomain>.trycloudflare.com or http://localhost:8000).",
    );
  }

  const trimmed = rawUrl.trim();
  if (trimmed.length === 0) {
    return rejectBridgeUrl(
      "Enter an active https://<subdomain>.trycloudflare.com or http://localhost:8000 bridge URL.",
    );
  }

  if (/\s/.test(trimmed) || trimmed.includes("\\")) {
    return rejectBridgeUrl(
      "Malformed bridge URL. Whitespace and backslashes are not allowed.",
    );
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return rejectBridgeUrl(
      "Malformed URL. Expected https://<subdomain>.trycloudflare.com or http://localhost:8000.",
    );
  }

  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    return rejectBridgeUrl(
      `Unsupported URL scheme "${parsed.protocol}". Only https://*.trycloudflare.com or http://localhost:8000 are permitted.`,
    );
  }

  if (parsed.username !== "" || parsed.password !== "" || trimmed.includes("@")) {
    return rejectBridgeUrl(
      "Embedded credentials in bridge URLs are forbidden for security. Remove username and password.",
    );
  }

  if (
    parsed.search !== "" ||
    parsed.hash !== "" ||
    trimmed.includes("?") ||
    trimmed.includes("#")
  ) {
    return rejectBridgeUrl(
      "Query strings and URL fragments are not permitted. Provide only the base bridge origin.",
    );
  }

  if (parsed.pathname !== "/" && parsed.pathname !== "") {
    return rejectBridgeUrl(
      "Custom URL path prefixes are not permitted. Provide only the root bridge origin.",
    );
  }

  const rawMatch = RAW_SCHEME_AUTHORITY_RE.exec(trimmed);
  if (!rawMatch) {
    return rejectBridgeUrl(
      "Endpoint must be a bare root origin without path segments, query parameters, or fragments.",
    );
  }

  const rawAuthority = rawMatch[2];

  if (parsed.protocol === "https:") {
    if (parsed.port !== "" || rawAuthority.includes(":")) {
      return rejectBridgeUrl(
        "Custom or explicit ports on HTTPS tunnel URLs are blocked by CSP connect-src. Remove the :port suffix.",
      );
    }
    if (
      !TRYCLOUDFLARE_HOST_RE.test(parsed.hostname) ||
      rawAuthority.toLowerCase() !== parsed.hostname.toLowerCase()
    ) {
      return rejectBridgeUrl(
        "HTTPS bridge must match https://<subdomain>.trycloudflare.com (single-label subdomain, no custom port).",
      );
    }
    return {
      ok: true,
      valid: true,
      origin: parsed.origin,
    };
  }

  // parsed.protocol === "http:"
  const isLoopbackHost =
    parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1";
  const expectedAuthority = `${parsed.hostname}:8000`;
  if (
    !isLoopbackHost ||
    parsed.port !== "8000" ||
    rawAuthority.toLowerCase() !== expectedAuthority
  ) {
    return rejectBridgeUrl(
      "HTTP bridge is restricted strictly to http://localhost:8000 or http://127.0.0.1:8000.",
    );
  }

  return {
    ok: true,
    valid: true,
    origin: parsed.origin,
  };
}

function createTimeoutAbort(
  timeoutMs: number,
  externalSignal?: AbortSignal,
): { signal: AbortSignal; cleanup: () => void; didTimeout: () => boolean } {
  const controller = new AbortController();
  let timedOut = false;

  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort(new DOMException("Bridge request timed out", "TimeoutError"));
  }, timeoutMs);

  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason);
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      globalThis.clearTimeout(timer);
      controller.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const cleanup = () => {
    globalThis.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  };

  return {
    signal: controller.signal,
    cleanup,
    didTimeout: () => timedOut,
  };
}

async function extractErrorDetail(res: Response): Promise<string | null> {
  try {
    const body: unknown = await res.json();
    if (body && typeof body === "object") {
      const record = body as Record<string, unknown>;
      if (typeof record.detail === "string" && record.detail.trim().length > 0) {
        return record.detail.trim();
      }
      if (typeof record.error === "string" && record.error.trim().length > 0) {
        return record.error.trim();
      }
    }
  } catch {
    // Ignore non-JSON error bodies
  }
  return null;
}

export async function probeBridgeHealth(
  rawUrl: string,
  signal?: AbortSignal,
): Promise<HealthResponse> {
  const validation = validateBridgeUrl(rawUrl);
  if (!validation.ok) {
    throw new Error(validation.error);
  }

  const timeoutGuard = createTimeoutAbort(5_000, signal);
  try {
    const res = await fetch(`${validation.origin}/health`, {
      method: "GET",
      headers: {
        Accept: "application/json",
      },
      signal: timeoutGuard.signal,
    });

    if (!res.ok) {
      throw new Error(
        `GPU bridge /health probe failed with HTTP ${res.status}. Verify uvicorn toolforge.serve:app is running.`,
      );
    }

    const payload: unknown = await res.json();
    if (
      !payload ||
      typeof payload !== "object" ||
      (payload as Record<string, unknown>).status !== "ok"
    ) {
      throw new Error(
        "Unexpected /health payload from bridge (missing status: 'ok').",
      );
    }

    return payload as HealthResponse;
  } catch (err) {
    if (timeoutGuard.didTimeout()) {
      throw new Error(
        "GPU bridge /health probe timed out after 5.0s. Confirm your cloudflared tunnel or localhost:8000 server is active.",
      );
    }
    throw err instanceof Error
      ? err
      : new Error("Failed to connect to GPU bridge /health endpoint.");
  } finally {
    timeoutGuard.cleanup();
  }
}

export async function runBridgeCompare(
  rawUrl: string,
  req: CompareRequest,
  signal?: AbortSignal,
): Promise<CompareResponse> {
  const validation = validateBridgeUrl(rawUrl);
  if (!validation.ok) {
    throw new Error(validation.error);
  }

  const timeoutGuard = createTimeoutAbort(30_000, signal);
  try {
    const res = await fetch(`${validation.origin}/v1/compare`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(req),
      signal: timeoutGuard.signal,
    });

    if (!res.ok) {
      const detail = await extractErrorDetail(res);
      if (res.status === 413) {
        throw new Error(
          "Request payload exceeds the 32 KiB bridge limit (HTTP 413 Payload Too Large). Shorten user_query or tools[] definitions.",
        );
      }
      if (res.status === 422) {
        throw new Error(
          `Bridge rejected request validation (HTTP 422 Unprocessable Entity)${detail ? `: ${detail}` : ". Check user_query, Draft 2020-12 tools[], and max_new_tokens (1..512)."}`,
        );
      }
      if (res.status === 429) {
        const retryAfter = res.headers.get("Retry-After");
        throw new Error(
          `GPU bridge rate limit reached (HTTP 429 Too Many Requests${retryAfter ? `, Retry-After: ${retryAfter}s` : ""}). Wait before submitting another prompt.`,
        );
      }
      if (res.status === 503) {
        throw new Error(
          "T4 GPU single-flight semaphore is busy serving another request (HTTP 503 Service Busy). Retry in a few seconds.",
        );
      }
      throw new Error(
        `GPU bridge /v1/compare failed with HTTP ${res.status}${detail ? `: ${detail}` : "."}`,
      );
    }

    const payload: unknown = await res.json();
    if (
      !payload ||
      typeof payload !== "object" ||
      !("base_output" in payload) ||
      !("finetuned_output" in payload)
    ) {
      throw new Error(
        "Malformed /v1/compare response from GPU bridge (missing base_output or finetuned_output).",
      );
    }

    return payload as CompareResponse;
  } catch (err) {
    if (timeoutGuard.didTimeout()) {
      throw new Error(
        "GPU dual-model inference timed out after 30.0s. Check T4 GPU load or reduce max_new_tokens.",
      );
    }
    throw err instanceof Error
      ? err
      : new Error("Live GPU dual-model comparison request failed.");
  } finally {
    timeoutGuard.cleanup();
  }
}
