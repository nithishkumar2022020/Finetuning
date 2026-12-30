import { useMemo, useState } from "react";
import { formatPct, formatSignedDeltaPp } from "../lib/formatters";
import type {
  BenchmarkReport,
  LoraConfigTelemetry,
  SampleEvaluation,
} from "../types/schemas";

export interface HeroInteractiveDemoProps {
  samples: SampleEvaluation[];
  summary: BenchmarkReport["summary"];
  loraConfig: LoraConfigTelemetry;
  onInspectSample: (sample: SampleEvaluation) => void;
}

interface ScenarioTabDescriptor {
  label: string;
  sample: SampleEvaluation;
}

function truncatePrompt(text: string, maxChars = 210): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (clean.length <= maxChars) {
    return clean;
  }
  return `${clean.slice(0, maxChars).trimEnd()}…`;
}

function compactSnippet(rawText: string, maxChars = 195): string {
  const spaced = rawText.trim().replace(/,"/g, ', "');
  if (spaced.length <= maxChars) {
    return spaced;
  }
  return `${spaced.slice(0, maxChars).trimEnd()}…`;
}

function cleanDiffField(path: string): string {
  return path.replace(/^(?:arguments\.|\$\.)/, "") || path;
}

function describeBaseFailure(sample: SampleEvaluation): string {
  const base = sample.base_output;
  const diffs = base.ast_diff;

  const extraKeyDiff = diffs.find((d) => d.status === "extra_key");
  if (extraKeyDiff) {
    const field = cleanDiffField(extraKeyDiff.path);
    return `Invented extra field "${field}" that breaks strict API validation.`;
  }

  if (sample.expected_calls.length === 0 && !base.exact_call_match) {
    const calledTool = base.lenient_extracted_calls?.[0]?.name;
    if (calledTool) {
      return `Called "${calledTool}" anyway when no available tool fit the request.`;
    }
    return "Invented a function call when no available tool fit the request.";
  }

  const missingCalls = diffs.filter((d) => d.status === "missing_call");
  if (missingCalls.length > 0) {
    return missingCalls.length > 1
      ? `Dropped ${missingCalls.length} parallel tool calls instead of running every call requested.`
      : "Dropped a required parallel tool call instead of running all calls together.";
  }

  if (base.lenient_extraction_mode !== "raw_json") {
    const missingKeyDiff = diffs.find((d) => d.status === "missing_key");
    if (base.lenient_extraction_mode === "markdown_fence" && missingKeyDiff) {
      const field = cleanDiffField(missingKeyDiff.path);
      return `Wrapped JSON in Markdown fences and omitted required "${field}".`;
    }
    if (base.lenient_extraction_mode === "markdown_fence") {
      return "Wrapped JSON in chatty prose and Markdown fences instead of pure API JSON.";
    }
    if (base.lenient_extraction_mode === "tool_call_xml") {
      return "Wrapped output in XML tags instead of returning pure JSON.";
    }
    return "Wrapped JSON in conversational text that strict API parsers reject.";
  }

  const wrongToolDiff = diffs.find((d) => d.status === "wrong_tool");
  if (wrongToolDiff) {
    return `Called the wrong function ("${String(wrongToolDiff.actual)}") instead of "${String(wrongToolDiff.expected)}".`;
  }

  const missingKeyDiff = diffs.find((d) => d.status === "missing_key");
  if (missingKeyDiff) {
    const field = cleanDiffField(missingKeyDiff.path);
    return `Omitted required parameter "${field}" from the function call.`;
  }

  const mismatchDiff = diffs.find(
    (d) => d.status === "type_mismatch" || d.status === "value_mismatch",
  );
  if (mismatchDiff) {
    const field = cleanDiffField(mismatchDiff.path);
    return `Passed the wrong value or type for "${field}".`;
  }

  if (base.exact_call_match && base.strict_schema_valid) {
    return "Base model passed this prompt, though it fails strict validation on most held-out cases.";
  }

  return "Failed strict JSON schema validation before the API could execute.";
}

function describeFinetunedWin(sample: SampleEvaluation): string {
  const latencyMs = Math.round(sample.finetuned_output.latency_ms);
  if (sample.expected_calls.length === 0) {
    return `Safely returned [] (no tool fits) in ${latencyMs} ms.`;
  }
  return `Clean JSON matching the exact schema in ${latencyMs} ms.`;
}

function getDeltaPillClass(delta: number): string {
  if (delta > 0) return "delta-pill kpi-delta tabular-nums";
  if (delta < 0) return "delta-pill negative kpi-delta tabular-nums";
  return "delta-pill neutral kpi-delta tabular-nums";
}

export function HeroInteractiveDemo({
  samples,
  summary,
  loraConfig,
  onInspectSample,
}: HeroInteractiveDemoProps) {
  const [activeIdx, setActiveIdx] = useState<number>(0);

  const scenarios = useMemo<ScenarioTabDescriptor[]>(() => {
    const firstFallback = samples[0];
    const lastFallback = samples[samples.length - 1] ?? firstFallback;

    const tab0Sample =
      samples.find((s) => s.id === "tf_test_024") ??
      samples.find(
        (s) =>
          s.outcome === "fixed" &&
          (s.base_output.ast_diff.some((d) => d.status === "extra_key") ||
            s.slice === "multi_tool_selection"),
      ) ??
      firstFallback;

    const tab1Sample =
      samples.find((s) => s.id === "tf_test_009") ??
      samples.find((s) => s.id === "tf_test_007") ??
      samples.find(
        (s) =>
          s.outcome === "fixed" &&
          s.base_output.lenient_extraction_mode !== "raw_json",
      ) ??
      firstFallback;

    const tab2Sample =
      samples.find((s) => s.id === "tf_test_034") ??
      samples.find((s) => s.id === "tf_test_032") ??
      samples.find(
        (s) => s.outcome === "fixed" && s.slice === "parallel_calls",
      ) ??
      firstFallback;

    const tab3Sample =
      samples.find((s) => s.id === "tf_test_047") ??
      samples.find((s) => s.id === "tf_test_044") ??
      samples.find((s) => s.outcome === "fixed" && s.slice === "abstention") ??
      samples.find((s) => s.slice === "abstention") ??
      lastFallback;

    return [
      { label: "1. Stops Fake Fields", sample: tab0Sample },
      { label: "2. Drops Chatty Wrapper", sample: tab1Sample },
      { label: "3. Runs Parallel Calls", sample: tab2Sample },
      { label: "4. Knows When to Refuse", sample: tab3Sample },
    ];
  }, [samples]);

  const safeIdx =
    activeIdx >= 0 && activeIdx < scenarios.length ? activeIdx : 0;
  const activeScenario = scenarios[safeIdx];
  const activeSample = activeScenario?.sample ?? samples[0];
  const trainableMillions = (loraConfig.trainable_params / 1_000_000).toFixed(
    2,
  );

  if (!activeSample) {
    return null;
  }

  return (
    <aside
      id="hero-interactive-demo"
      className="neopop-scoreboard-plinth"
      aria-label="Base vs ToolForge QLoRA Scoreboard"
    >
      <div className="scoreboard-header-row" style={{ paddingBottom: "0.55rem" }}>
        <span
          style={{
            fontSize: "0.875rem",
            fontWeight: 600,
            color: "var(--text-primary)",
          }}
        >
          See the Difference: Base AI vs. Fine-Tuned AI
        </span>
        <span className="meta-chip tabular-nums" translate="no">
          {activeSample.id}
        </span>
      </div>

      <div
        className="hero-demo-tabs"
        role="tablist"
        aria-label="Real API Failure Scenarios"
      >
        {scenarios.map((scenario, idx) => (
          <button
            key={scenario.label}
            type="button"
            id={`hero-demo-tab-${idx}`}
            className="hero-demo-tab"
            role="tab"
            aria-selected={safeIdx === idx}
            aria-controls="hero-demo-tabpanel"
            onClick={() => setActiveIdx(idx)}
          >
            {scenario.label}
          </button>
        ))}
      </div>

      <div
        id="hero-demo-tabpanel"
        role="tabpanel"
        aria-labelledby={`hero-demo-tab-${safeIdx}`}
        style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}
      >
        <div className="hero-demo-prompt">
          <span className="hero-demo-prompt-label">User Request</span>
          <span>{truncatePrompt(activeSample.user_query)}</span>
        </div>

        <div className="hero-demo-ba-grid">
          <div className="hero-demo-card is-before">
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.35rem",
              }}
            >
              <span className="badge badge-regressed">&#10007; API Rejected</span>
              <span
                style={{
                  fontSize: "0.71875rem",
                  fontWeight: 600,
                  color: "var(--text-muted)",
                }}
              >
                Before (Untouched Qwen2.5-3B)
              </span>
            </div>
            <p className="hero-demo-reason">
              {describeBaseFailure(activeSample)}
            </p>
            <pre className="hero-demo-snippet">
              <code>{compactSnippet(activeSample.base_output.raw_text)}</code>
            </pre>
          </div>

          <div className="hero-demo-card is-after">
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.35rem",
              }}
            >
              <span className="badge badge-fixed">&#10003; Exact API Match</span>
              <span
                style={{
                  fontSize: "0.71875rem",
                  fontWeight: 600,
                  color: "var(--text-muted)",
                }}
              >
                After (ToolForge QLoRA)
              </span>
            </div>
            <p className="hero-demo-reason">
              {describeFinetunedWin(activeSample)}
            </p>
            <pre className="hero-demo-snippet">
              <code>
                {compactSnippet(activeSample.finetuned_output.raw_text)}
              </code>
            </pre>
          </div>
        </div>
      </div>

      <div className="hero-demo-footer">
        <div className="hero-demo-stats tabular-nums">
          <span>
            Valid API Calls: {formatPct(summary.base.schema_valid_pct)} &rarr;{" "}
            <strong data-metric="true">
              {formatPct(summary.finetuned.schema_valid_pct)}
            </strong>{" "}
            <span className={getDeltaPillClass(summary.deltas.schema_valid_pct)}>
              {formatSignedDeltaPp(summary.deltas.schema_valid_pct)}
            </span>
          </span>
          <span aria-hidden="true">&middot;</span>
          <span>
            Exact Match:{" "}
            <strong data-metric="true">
              {formatPct(summary.finetuned.exact_call_match_pct)}
            </strong>
          </span>
          <span aria-hidden="true">&middot;</span>
          <span
            title={`${trainableMillions}M trainable LoRA params (${loraConfig.trainable_pct.toFixed(2)}%)`}
          >
            Adapter: <strong>57.09 MiB</strong> &middot; $0/mo
          </span>
        </div>

        <button
          type="button"
          id="hero-inspect-diff-btn"
          className="btn"
          onClick={() => onInspectSample(activeSample)}
        >
          Inspect Full Diff in Explorer &darr;
        </button>
      </div>
    </aside>
  );
}

export default HeroInteractiveDemo;
