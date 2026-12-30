import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import { Activity, Check, Copy, Play, Server, Terminal, X } from "lucide-react";
import type {
  CompareResponse,
  HealthResponse,
  InspectorRenderMode,
  SampleEvaluation,
  ToolCall,
  ToolDefinition,
} from "../types/schemas";
import {
  probeBridgeHealth,
  runBridgeCompare,
  validateBridgeUrl,
} from "../lib/liveBridge";
import { SideBySideAstInspector } from "./SideBySideAstInspector";

export interface LiveGpuPlaygroundDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  samples: SampleEvaluation[];
  initialSample?: SampleEvaluation | null;
  onConnectionChange?: (connected: boolean) => void;
  onAnnounce?: (message: string) => void;
}

const DEFAULT_CUSTOM_QUERY =
  "Compare Q3 quarterly revenue and gross margin for NVDA and AMD in parallel.";

const DEFAULT_CUSTOM_TOOLS: ToolDefinition[] = [
  {
    name: "get_stock_fundamentals",
    description: "Fetch financial statement metrics for an equity ticker.",
    parameters: {
      type: "object",
      properties: {
        ticker: { type: "string" },
        period: { type: "string", enum: ["quarterly", "annual"] },
        metrics: { type: "array", items: { type: "string" } },
      },
      required: ["ticker", "period"],
    },
  },
];

const TUNNEL_SNIPPET = "cloudflared tunnel --url http://127.0.0.1:8000";

function parseToolsJson(rawJson: string): {
  tools: ToolDefinition[] | null;
  error: string | null;
} {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return {
      tools: null,
      error:
        "Candidate tools must be valid JSON (array of 1..16 tool definitions).",
    };
  }

  if (!Array.isArray(parsed) || parsed.length < 1 || parsed.length > 16) {
    return {
      tools: null,
      error:
        "Candidate tools JSON must be an array containing 1 to 16 tool definitions.",
    };
  }

  for (let i = 0; i < parsed.length; i += 1) {
    const item = parsed[i];
    if (typeof item !== "object" || item === null || Array.isArray(item)) {
      return {
        tools: null,
        error: `Tool at index ${i} must be a JSON object with name, description, and parameters.`,
      };
    }
    const rec = item as Record<string, unknown>;
    if (typeof rec.name !== "string" || rec.name.trim().length === 0) {
      return {
        tools: null,
        error: `Tool at index ${i} is missing a non-empty string 'name'.`,
      };
    }
    if (typeof rec.description !== "string") {
      return {
        tools: null,
        error: `Tool '${rec.name}' must include a string 'description'.`,
      };
    }
    if (
      typeof rec.parameters !== "object" ||
      rec.parameters === null ||
      Array.isArray(rec.parameters)
    ) {
      return {
        tools: null,
        error: `Tool '${rec.name}' must include a JSON Schema 'parameters' object.`,
      };
    }
  }

  return { tools: parsed as ToolDefinition[], error: null };
}

export function LiveGpuPlaygroundDrawer({
  isOpen,
  onClose,
  samples,
  initialSample,
  onConnectionChange,
  onAnnounce,
}: LiveGpuPlaygroundDrawerProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const bridgeUrlInputRef = useRef<HTMLInputElement | null>(null);
  const queryInputRef = useRef<HTMLTextAreaElement | null>(null);
  const toolsInputRef = useRef<HTMLTextAreaElement | null>(null);

  const [presetId, setPresetId] = useState<string>("custom");
  const [bridgeUrl, setBridgeUrl] = useState<string>("");
  const [bridgeUrlError, setBridgeUrlError] = useState<string | null>(null);
  const [userQuery, setUserQuery] = useState<string>(DEFAULT_CUSTOM_QUERY);
  const [toolsJson, setToolsJson] = useState<string>(() =>
    JSON.stringify(DEFAULT_CUSTOM_TOOLS, null, 2),
  );
  const [expectedCalls, setExpectedCalls] = useState<ToolCall[] | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [compareResponse, setCompareResponse] =
    useState<CompareResponse | null>(null);
  const [renderMode, setRenderMode] = useState<InspectorRenderMode>("ast");
  const [isProbing, setIsProbing] = useState<boolean>(false);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [copiedSnippet, setCopiedSnippet] = useState<boolean>(false);

  const supportsShowModal =
    typeof HTMLDialogElement !== "undefined" &&
    typeof HTMLDialogElement.prototype?.showModal === "function";

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (isOpen) {
      if (typeof dialog.showModal === "function") {
        if (!dialog.open) {
          try {
            dialog.showModal();
          } catch {
            dialog.setAttribute("open", "");
          }
        }
      } else {
        dialog.setAttribute("open", "");
      }
    } else if (typeof dialog.close === "function") {
      if (dialog.open) {
        try {
          dialog.close();
        } catch {
          dialog.removeAttribute("open");
        }
      }
    } else {
      dialog.removeAttribute("open");
    }
  }, [isOpen]);

  useEffect(() => {
    if (!initialSample) return;
    setPresetId(initialSample.id);
    setUserQuery(initialSample.user_query);
    setToolsJson(JSON.stringify(initialSample.tools, null, 2));
    setExpectedCalls(initialSample.expected_calls);
    setFormError(null);
  }, [initialSample]);

  const handlePresetChange = (event: ChangeEvent<HTMLSelectElement>) => {
    const nextId = event.target.value;
    setPresetId(nextId);
    setFormError(null);

    if (nextId === "custom") {
      setExpectedCalls(null);
      return;
    }

    const found = samples.find((s) => s.id === nextId);
    if (found) {
      setUserQuery(found.user_query);
      setToolsJson(JSON.stringify(found.tools, null, 2));
      setExpectedCalls(found.expected_calls);
      onAnnounce?.(
        `Loaded preset sample ${found.id} into Live GPU Playground.`,
      );
    }
  };

  const handleCopySnippet = () => {
    if (
      navigator.clipboard &&
      typeof navigator.clipboard.writeText === "function"
    ) {
      navigator.clipboard.writeText(TUNNEL_SNIPPET).catch(() => undefined);
    }
    setCopiedSnippet(true);
    onAnnounce?.("Copied cloudflared tunnel command to clipboard.");
    window.setTimeout(() => setCopiedSnippet(false), 1800);
  };

  const handleCheckHealth = async () => {
    setFormError(null);
    const validation = validateBridgeUrl(bridgeUrl);
    if (!validation.ok) {
      setBridgeUrlError(validation.error);
      setHealth(null);
      onConnectionChange?.(false);
      bridgeUrlInputRef.current?.focus();
      return;
    }

    setBridgeUrlError(null);
    setIsProbing(true);
    try {
      const resp = await probeBridgeHealth(bridgeUrl);
      setHealth(resp);
      onConnectionChange?.(true);
      onAnnounce?.(`Connected to live GPU bridge on ${resp.gpu_name}.`);
    } catch (err) {
      setHealth(null);
      onConnectionChange?.(false);
      setFormError(
        err instanceof Error
          ? err.message
          : "Unable to reach /health on the GPU bridge endpoint.",
      );
    } finally {
      setIsProbing(false);
    }
  };

  const handleSubmitCompare = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setFormError(null);

    const validation = validateBridgeUrl(bridgeUrl);
    if (!validation.ok) {
      setBridgeUrlError(validation.error);
      onConnectionChange?.(false);
      bridgeUrlInputRef.current?.focus();
      return;
    }
    setBridgeUrlError(null);

    const trimmedQuery = userQuery.trim();
    if (trimmedQuery.length < 1 || trimmedQuery.length > 4096) {
      setFormError("User prompt must be between 1 and 4,096 characters.");
      queryInputRef.current?.focus();
      return;
    }

    const parsedTools = parseToolsJson(toolsJson);
    if (!parsedTools.tools) {
      setFormError(parsedTools.error);
      toolsInputRef.current?.focus();
      return;
    }

    setIsRunning(true);
    try {
      const response = await runBridgeCompare(bridgeUrl, {
        user_query: trimmedQuery,
        tools: parsedTools.tools,
        max_new_tokens: 512,
        expected_calls: expectedCalls,
      });
      setCompareResponse(response);
      onConnectionChange?.(true);
      onAnnounce?.(
        `Completed live dual-model inference on ${response.gpu_name}.`,
      );
    } catch (err) {
      setFormError(
        err instanceof Error
          ? err.message
          : "Live GPU /v1/compare request failed.",
      );
    } finally {
      setIsRunning(false);
    }
  };

  return (
    <dialog
      id="live-gpu-drawer"
      className="live-drawer"
      aria-labelledby="drawer-title"
      ref={dialogRef}
      open={supportsShowModal ? undefined : isOpen}
      onClose={onClose}
    >
      <div className="drawer-stack">
        <div
          className="panel-header"
          style={{
            paddingBottom: "0.85rem",
            borderBottom: "1px solid var(--border-hairline)",
          }}
        >
          <div>
            <h2 id="drawer-title" className="panel-title-serif">
              Live Dual-Model GPU Playground
            </h2>
            <p className="panel-subtitle">
              Connect an ephemeral Colab T4{" "}
              <code className="mono" translate="no">
                cloudflared
              </code>{" "}
              Quick Tunnel or local port 8000 hardware bridge.
            </p>
          </div>
          <button
            type="button"
            className="btn"
            id="close-drawer-btn"
            aria-label="Close Live GPU Playground"
            onClick={onClose}
          >
            <X size={15} aria-hidden="true" />
            <span>Close</span>
          </button>
        </div>

        <div className="garage-ticket">
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.5rem",
              flexWrap: "wrap",
            }}
          >
            {health ? (
              <span className="badge badge-fixed tabular-nums">
                <Server size={13} aria-hidden="true" />
                <span>
                  Connected: {health.gpu_name} ({health.compute_dtype}) &middot;
                  VRAM {health.vram_allocated_mb.toFixed(0)} /{" "}
                  {health.vram_reserved_mb.toFixed(0)} MiB
                </span>
              </span>
            ) : (
              <span className="badge badge-both_pass" id="drawer-conn-badge">
                Static Artifact Mode — Live GPU Tunnel Disconnected
              </span>
            )}

            <span className="meta-chip tabular-nums">
              $0.00/mo Cloudflare Static
            </span>
          </div>

          <p
            style={{
              margin: 0,
              fontSize: "0.8125rem",
              color: "var(--text-primary)",
              lineHeight: 1.5,
            }}
          >
            <strong>
              No GPU running right now? Browse 50 pre-computed examples on the
              main page — or follow these 3 steps to connect a free Colab GPU:
            </strong>
          </p>

          <ol className="drawer-onboarding-steps">
            <li>
              Open our free Google Colab Tesla T4 notebook and start
              toolforge-serve on port 8000.
            </li>
            <li>
              Run the 1-command Cloudflare tunnel below inside Colab and copy
              the https://*.trycloudflare.com URL.
            </li>
            <li>
              Paste that URL into Ephemeral Bridge Endpoint below and click
              Connect &amp; Run on GPU.
            </li>
          </ol>

          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "0.5rem",
              flexWrap: "wrap",
            }}
          >
            <code
              className="meta-chip mono"
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "0.4rem",
                borderColor: "var(--border-control)",
                color: "var(--text-primary)",
              }}
              translate="no"
            >
              <Terminal size={13} aria-hidden="true" />
              <span>{TUNNEL_SNIPPET}</span>
            </code>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "0.5rem",
                flexWrap: "wrap",
              }}
            >
              <button
                type="button"
                className="btn"
                onClick={handleCopySnippet}
              >
                {copiedSnippet ? (
                  <Check size={14} aria-hidden="true" />
                ) : (
                  <Copy size={14} aria-hidden="true" />
                )}
                <span>
                  {copiedSnippet ? "Copied Command" : "Copy Tunnel Cmd"}
                </span>
              </button>
              <button
                type="button"
                id="close-and-browse-btn"
                className="btn"
                onClick={() => {
                  onClose();
                  document
                    .getElementById("forensic-50")
                    ?.scrollIntoView?.({ behavior: "smooth", block: "start" });
                }}
              >
                <span>Close &amp; Browse 50 Prompts</span>
              </button>
            </div>
          </div>
        </div>

        <form
          id="live-bridge-form"
          className="drawer-stack"
          noValidate
          onSubmit={handleSubmitCompare}
        >
          <div className="field-group">
            <label className="field-label" htmlFor="live-preset-select">
              Load Held-Out Sample Preset or Custom Prompt
            </label>
            <select
              id="live-preset-select"
              name="live_preset"
              autoComplete="off"
              className="control-select"
              value={presetId}
              onChange={handlePresetChange}
            >
              <option value="custom">
                Custom Prompt (expected_calls: null)
              </option>
              {samples.map((sample) => (
                <option key={sample.id} value={sample.id}>
                  {sample.id} ({sample.slice}) —{" "}
                  {sample.user_query.slice(0, 58)}
                  {sample.user_query.length > 58 ? "…" : ""}
                </option>
              ))}
            </select>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="bridge-url-input">
              Ephemeral Bridge Endpoint (
              <span translate="no">https://*.trycloudflare.com</span> or{" "}
              <span translate="no">http://localhost:8000</span>)
            </label>
            <input
              ref={bridgeUrlInputRef}
              type="url"
              id="bridge-url-input"
              name="bridge_url"
              className="control-input mono"
              placeholder="https://example-gpu-session.trycloudflare.com…"
              autoComplete="off"
              spellCheck={false}
              value={bridgeUrl}
              onChange={(e) => {
                setBridgeUrl(e.target.value);
                if (bridgeUrlError) setBridgeUrlError(null);
              }}
              aria-describedby="bridge-url-error"
              aria-invalid={Boolean(bridgeUrlError)}
            />
            <div
              id="bridge-url-error"
              className="inline-error"
              role="alert"
              hidden={!bridgeUrlError}
            >
              {bridgeUrlError ?? ""}
            </div>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="live-query-input">
              User Prompt (<code translate="no">max_length=4096</code>)
            </label>
            <textarea
              ref={queryInputRef}
              id="live-query-input"
              name="live_query"
              rows={3}
              autoComplete="off"
              className="control-input"
              value={userQuery}
              onChange={(e) => {
                setUserQuery(e.target.value);
                if (presetId !== "custom") {
                  setPresetId("custom");
                  setExpectedCalls(null);
                }
              }}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="live-tools-input">
              Candidate Tools JSON Schema (
              <code translate="no">1..16 tools</code>)
            </label>
            <textarea
              ref={toolsInputRef}
              id="live-tools-input"
              name="live_tools"
              rows={6}
              autoComplete="off"
              className="control-input mono"
              spellCheck={false}
              value={toolsJson}
              onChange={(e) => {
                setToolsJson(e.target.value);
                if (presetId !== "custom") {
                  setPresetId("custom");
                  setExpectedCalls(null);
                }
                if (formError) setFormError(null);
              }}
            />
          </div>

          {formError && (
            <div className="inline-error" role="alert">
              {formError}
            </div>
          )}

          <div
            style={{
              display: "flex",
              gap: "0.65rem",
              flexWrap: "wrap",
              alignItems: "center",
            }}
          >
            <button
              type="button"
              className="btn"
              onClick={handleCheckHealth}
              disabled={isProbing || isRunning}
            >
              <Activity size={15} aria-hidden="true" />
              <span>{isProbing ? "Checking /health…" : "Check /health"}</span>
            </button>

            <button
              type="submit"
              className="btn btn-primary"
              id="run-live-btn"
              disabled={isRunning || isProbing}
            >
              <Play size={15} aria-hidden="true" />
              <span>
                {isRunning ? "Running on GPU…" : "Connect & Run on GPU"}
              </span>
            </button>
          </div>
        </form>

        {compareResponse && (
          <div className="drawer-stack" id="live-result-container">
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.5rem",
                flexWrap: "wrap",
              }}
            >
              <div
                className="tabular-nums"
                style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}
              >
                <span className="meta-chip" translate="no">
                  req: {compareResponse.request_id}
                </span>
                <span className="meta-chip" translate="no">
                  GPU: {compareResponse.gpu_name}
                </span>
                <span className="meta-chip">
                  Peak VRAM: {compareResponse.peak_vram_mb.toFixed(1)} MiB
                </span>
              </div>

              <div
                className="segmented-group"
                role="group"
                aria-label="Live Output Render Mode"
              >
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={renderMode === "ast"}
                  onClick={() => setRenderMode("ast")}
                >
                  Parsed AST Diff
                </button>
                <button
                  type="button"
                  className="seg-btn"
                  aria-pressed={renderMode === "raw"}
                  onClick={() => setRenderMode("raw")}
                >
                  Raw String Output
                </button>
              </div>
            </div>

            <SideBySideAstInspector
              baseOutput={compareResponse.base_output}
              finetunedOutput={compareResponse.finetuned_output}
              renderMode={renderMode}
              showTechnicalDetails={true}
              baseTitle="Live Base (Adapter Disabled)"
              finetunedTitle="Live Fine-Tuned (QLoRA Active)"
            />
          </div>
        )}
      </div>
    </dialog>
  );
}

export default LiveGpuPlaygroundDrawer;
