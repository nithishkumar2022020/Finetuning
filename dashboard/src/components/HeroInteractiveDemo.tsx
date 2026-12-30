import { useMemo, useState } from "react";
import type {
  BenchmarkReport,
  LoraConfigTelemetry,
  SampleEvaluation,
} from "../types/schemas";
import { renderHighlightedJson } from "./SideBySideAstInspector";

export interface HeroInteractiveDemoProps {
  samples: SampleEvaluation[];
  summary?: BenchmarkReport["summary"];
  loraConfig?: LoraConfigTelemetry;
  onInspectSample: (sample: SampleEvaluation) => void;
}

interface ScenarioTabDescriptor {
  label: string;
  sample: SampleEvaluation;
}

function formatSnippet(rawText: string, strictJsonValid: boolean): string {
  const trimmed = rawText.trim();
  if (strictJsonValid) {
    try {
      const parsed: unknown = JSON.parse(trimmed);
      return JSON.stringify(parsed, null, 2);
    } catch {
      return trimmed;
    }
  }
  return trimmed;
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

export function HeroInteractiveDemo({
  samples,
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
      { label: "1. Fake Fields", sample: tab0Sample },
      { label: "2. Chatty Text", sample: tab1Sample },
      { label: "3. Parallel Calls", sample: tab2Sample },
      { label: "4. Knowing When to Refuse", sample: tab3Sample },
    ];
  }, [samples]);

  const safeIdx =
    activeIdx >= 0 && activeIdx < scenarios.length ? activeIdx : 0;
  const activeScenario = scenarios[safeIdx];
  const activeSample = activeScenario?.sample ?? samples[0];

  if (!activeSample) {
    return null;
  }

  return (
    <section
      id="before-after"
      className="chapter-section"
      aria-labelledby="before-after-heading"
    >
      <div className="chapter-header">
        <div>
          <h2 id="before-after-heading" className="chapter-title">
            Before vs. after fine-tuning.
          </h2>
          <p className="chapter-subtitle">
            Pick one of the four common failure modes below to see what changed
            on a real prompt.
          </p>
        </div>
      </div>

      <div id="hero-interactive-demo" className="before-after-plinth">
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
          style={{ display: "flex", flexDirection: "column", gap: "1rem" }}
        >
          <div className="hero-demo-prompt">
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                alignItems: "center",
                justifyContent: "space-between",
                gap: "0.5rem",
                marginBottom: "0.35rem",
              }}
            >
              <span
                className="hero-demo-prompt-label"
                style={{ marginBottom: 0 }}
              >
                User Question
              </span>
              <span className="meta-chip tabular-nums" translate="no">
                {activeSample.id}
              </span>
            </div>
            <div>{activeSample.user_query.replace(/\s+/g, " ").trim()}</div>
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
                <span className="badge badge-regressed">
                  &#10007; API Rejected
                </span>
                <span
                  style={{
                    fontSize: "0.75rem",
                    fontWeight: 600,
                    color: "var(--text-muted)",
                  }}
                >
                  Before (Untouched Base AI)
                </span>
              </div>
              <p className="hero-demo-reason">
                {describeBaseFailure(activeSample)}
              </p>
              <pre className="hero-demo-snippet">
                <code>
                  {activeSample.base_output.strict_json_valid
                    ? renderHighlightedJson(
                        formatSnippet(
                          activeSample.base_output.raw_text,
                          activeSample.base_output.strict_json_valid,
                        ),
                      )
                    : formatSnippet(
                        activeSample.base_output.raw_text,
                        activeSample.base_output.strict_json_valid,
                      )}
                </code>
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
                <span className="badge badge-fixed">
                  &#10003; Valid API Call
                </span>
                <span
                  style={{
                    fontSize: "0.75rem",
                    fontWeight: 600,
                    color: "var(--text-muted)",
                  }}
                >
                  After (ToolForge Fine-Tuned AI)
                </span>
              </div>
              <p className="hero-demo-reason">
                {describeFinetunedWin(activeSample)}
              </p>
              <pre className="hero-demo-snippet">
                <code>
                  {activeSample.finetuned_output.strict_json_valid
                    ? renderHighlightedJson(
                        formatSnippet(
                          activeSample.finetuned_output.raw_text,
                          activeSample.finetuned_output.strict_json_valid,
                        ),
                      )
                    : formatSnippet(
                        activeSample.finetuned_output.raw_text,
                        activeSample.finetuned_output.strict_json_valid,
                      )}
                </code>
              </pre>
            </div>
          </div>
        </div>

        <div className="hero-demo-footer">
          <button
            type="button"
            id="hero-inspect-diff-btn"
            className="btn"
            onClick={() => onInspectSample(activeSample)}
          >
            Open this prompt in the 50-Prompt Explorer &darr;
          </button>
        </div>
      </div>
    </section>
  );
}

export default HeroInteractiveDemo;
