import type { ReactNode } from "react";
import { AlertCircle, CheckCircle2, Cpu, Sparkles } from "lucide-react";
import type {
  AstDiffEntry,
  InspectorRenderMode,
  LiveModelOutput,
  ModelSampleOutput,
} from "../types/schemas";
import { formatInt, formatSampleArgF1 } from "../lib/formatters";

export interface SideBySideAstInspectorProps {
  baseOutput: ModelSampleOutput | LiveModelOutput;
  finetunedOutput: ModelSampleOutput | LiveModelOutput;
  renderMode: InspectorRenderMode;
  showTechnicalDetails?: boolean;
  baseTitle?: string;
  finetunedTitle?: string;
}

const JSON_TOKEN_REGEX =
  /("(?:\\u[0-9a-fA-F]{4}|\\[^u]|[^\\"])*")(\s*:)?|\b(true|false)\b|\b(null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g;

/**
 * Pure React JSX tokenizer for JSON payloads.
 * Emits safe React <span> elements and text nodes without HTML string injection,
 * preserving 100% of characters in textContent while keeping untrusted literals inert.
 */
export function renderHighlightedJson(source: string): ReactNode {
  if (!source) {
    return source;
  }

  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let tokenIndex = 0;

  for (const match of source.matchAll(JSON_TOKEN_REGEX)) {
    const matchStart = match.index ?? 0;
    if (matchStart > lastIndex) {
      nodes.push(source.slice(lastIndex, matchStart));
    }

    const fullMatch = match[0];
    const stringLiteral = match[1];
    const keyColonSuffix = match[2];
    const booleanLiteral = match[3];
    const nullLiteral = match[4];
    const numberLiteral = match[5];

    if (stringLiteral !== undefined) {
      if (keyColonSuffix !== undefined) {
        nodes.push(
          <span key={`k-${tokenIndex}`} className="syntax-key">
            {stringLiteral}
          </span>,
        );
        nodes.push(keyColonSuffix);
      } else {
        nodes.push(
          <span key={`s-${tokenIndex}`} className="syntax-string">
            {stringLiteral}
          </span>,
        );
      }
    } else if (booleanLiteral !== undefined) {
      nodes.push(
        <span key={`b-${tokenIndex}`} className="syntax-boolean">
          {booleanLiteral}
        </span>,
      );
    } else if (nullLiteral !== undefined) {
      nodes.push(
        <span key={`n-${tokenIndex}`} className="syntax-null">
          {nullLiteral}
        </span>,
      );
    } else if (numberLiteral !== undefined) {
      nodes.push(
        <span key={`num-${tokenIndex}`} className="syntax-number">
          {numberLiteral}
        </span>,
      );
    } else {
      nodes.push(fullMatch);
    }

    lastIndex = matchStart + fullMatch.length;
    tokenIndex += 1;
  }

  if (lastIndex < source.length) {
    nodes.push(source.slice(lastIndex));
  }

  return nodes;
}

function formatAstValue(val: unknown): string {
  if (val === undefined) {
    return "undefined";
  }
  return typeof val === "string" ? val : JSON.stringify(val);
}

interface VerdictDescriptor {
  toneClass: "is-pass" | "is-fail" | "is-neutral";
  headline: string;
  explanation: string;
}

function extractLeafFieldName(path: string): string {
  const stripped = path.replace(/^(?:arguments\.|\$\.)/, "");
  return stripped.length > 0 ? stripped : path;
}

function describeModelVerdict(
  output: ModelSampleOutput | LiveModelOutput,
): VerdictDescriptor {
  // Live custom prompt without ground-truth expected_calls
  if (output.exact_call_match === null) {
    if (output.strict_json_valid && output.strict_schema_valid) {
      return {
        toneClass: "is-pass",
        headline: "Valid API Call",
        explanation:
          "Returned clean JSON that obeys every parameter rule in your tool schema.",
      };
    }
    if (output.lenient_extraction_mode === "markdown_fence") {
      return {
        toneClass: "is-fail",
        headline: "API Rejected (Markdown Wrapper)",
        explanation:
          "Wrapped JSON inside ```json code fences instead of returning raw JSON.",
      };
    }
    if (output.lenient_extraction_mode === "tool_call_xml") {
      return {
        toneClass: "is-fail",
        headline: "API Rejected (XML Wrapper)",
        explanation:
          "Wrapped output in <tool_call> XML tags instead of strict JSON.",
      };
    }
    return {
      toneClass: "is-fail",
      headline: "API Rejected",
      explanation:
        "Output broke strict JSON or tool schema validation rules.",
    };
  }

  // 50-sample held-out benchmark with ground-truth AST evaluation
  if (
    output.strict_json_valid &&
    output.strict_schema_valid &&
    output.exact_call_match
  ) {
    if (
      Array.isArray(output.lenient_extracted_calls) &&
      output.lenient_extracted_calls.length === 0
    ) {
      return {
        toneClass: "is-pass",
        headline: "Passed (Correctly Refused)",
        explanation:
          "Recognized that no available API tool fits this prompt and safely returned [].",
      };
    }
    return {
      toneClass: "is-pass",
      headline: "Passed (Exact API Match)",
      explanation:
        "Returned clean, valid JSON calling the right function with every exact parameter.",
    };
  }

  const diffs = Array.isArray(output.ast_diff) ? output.ast_diff : [];
  const extraKeyDiff = diffs.find((d) => d.status === "extra_key");
  const missingKeyDiff = diffs.find((d) => d.status === "missing_key");
  const wrongToolDiff = diffs.find((d) => d.status === "wrong_tool");
  const missingCallDiff = diffs.find((d) => d.status === "missing_call");
  const extraCallDiff = diffs.find((d) => d.status === "extra_call");
  const mismatchDiff = diffs.find(
    (d) => d.status === "type_mismatch" || d.status === "value_mismatch",
  );

  const actualTool = wrongToolDiff
    ? typeof wrongToolDiff.actual === "string"
      ? wrongToolDiff.actual
      : String(wrongToolDiff.actual ?? "unknown")
    : "";
  const expectedTool = wrongToolDiff
    ? typeof wrongToolDiff.expected === "string"
      ? wrongToolDiff.expected
      : wrongToolDiff.tool_name
    : "";

  const headline =
    !output.strict_json_valid || !output.strict_schema_valid
      ? "API Rejected"
      : "Failed";

  if (output.lenient_extraction_mode === "markdown_fence") {
    let suffix = ".";
    if (wrongToolDiff) {
      suffix = ` and called the wrong function (${actualTool} instead of ${expectedTool}).`;
    } else if (missingKeyDiff) {
      suffix = ` and left out required parameter (${extractLeafFieldName(missingKeyDiff.path)}).`;
    } else if (extraKeyDiff) {
      suffix = ` and invented an undeclared field (${extractLeafFieldName(extraKeyDiff.path)}).`;
    }
    return {
      toneClass: "is-fail",
      headline,
      explanation: `Wrapped output in \`\`\`json Markdown fences (breaks strict JSON parsers)${suffix}`,
    };
  }

  if (output.lenient_extraction_mode === "tool_call_xml") {
    let suffix = ".";
    if (wrongToolDiff) {
      suffix = ` and called the wrong function (${actualTool} instead of ${expectedTool}).`;
    } else if (missingKeyDiff) {
      suffix = ` and left out required parameter (${extractLeafFieldName(missingKeyDiff.path)}).`;
    }
    return {
      toneClass: "is-fail",
      headline,
      explanation: `Wrapped output in <tool_call> XML tags instead of a clean JSON array${suffix}`,
    };
  }

  if (
    output.lenient_extraction_mode === "bracket_array" ||
    output.lenient_extraction_mode === "failed"
  ) {
    return {
      toneClass: "is-fail",
      headline,
      explanation:
        "Added chatty conversational text around the JSON instead of returning pure JSON.",
    };
  }

  if (extraKeyDiff) {
    return {
      toneClass: "is-fail",
      headline,
      explanation: `Invented an undeclared field (${extractLeafFieldName(extraKeyDiff.path)}) not allowed by the API schema.`,
    };
  }

  if (missingKeyDiff) {
    return {
      toneClass: "is-fail",
      headline,
      explanation: `Left out required parameter (${extractLeafFieldName(missingKeyDiff.path)}) needed by the API.`,
    };
  }

  if (wrongToolDiff) {
    return {
      toneClass: "is-fail",
      headline,
      explanation: `Called the wrong function (${actualTool} instead of ${expectedTool}).`,
    };
  }

  if (missingCallDiff) {
    return {
      toneClass: "is-fail",
      headline,
      explanation:
        "Only generated part of a multi-call request, dropping parallel API calls.",
    };
  }

  if (extraCallDiff) {
    return {
      toneClass: "is-fail",
      headline,
      explanation:
        "Called an API tool when it should have refused with [] (no tool fits).",
    };
  }

  if (mismatchDiff) {
    return {
      toneClass: "is-fail",
      headline,
      explanation: `Passed the wrong value or data type (${mismatchDiff.path}).`,
    };
  }

  return {
    toneClass: "is-fail",
    headline,
    explanation: "Failed strict JSON schema or exact parameter validation.",
  };
}

interface ModelColumnProps {
  title: string;
  output: ModelSampleOutput | LiveModelOutput;
  renderMode: InspectorRenderMode;
  showTechnicalDetails: boolean;
  isQlora: boolean;
}

function ModelColumn({
  title,
  output,
  renderMode,
  showTechnicalDetails,
  isQlora,
}: ModelColumnProps) {
  const f1Display =
    output.arg_f1_pct === null || output.arg_f1_pct === undefined
      ? "N/A (custom prompt)"
      : formatSampleArgF1(output.arg_f1_pct);

  const hasExtractedJson =
    output.lenient_extracted_calls !== null &&
    output.lenient_extracted_calls !== undefined;

  const formattedExtracted = hasExtractedJson
    ? JSON.stringify(output.lenient_extracted_calls, null, 2)
    : output.raw_text;

  const verdict = describeModelVerdict(output);

  return (
    <section className={`model-col${isQlora ? " qlora-col" : ""}`}>
      <div className="model-col-header">
        <div style={{ display: "flex", alignItems: "center", gap: "0.45rem" }}>
          {isQlora ? (
            <Sparkles
              size={15}
              aria-hidden="true"
              style={{ color: "var(--accent-qlora)", flexShrink: 0 }}
            />
          ) : (
            <Cpu
              size={15}
              aria-hidden="true"
              style={{ color: "var(--text-muted)", flexShrink: 0 }}
            />
          )}
          <h3 style={{ fontSize: "0.875rem", fontWeight: 600 }}>{title}</h3>
        </div>
        <span
          className="meta-chip mono latency-pill tabular-nums"
          style={{
            color: isQlora ? "var(--status-fixed-fg)" : "var(--text-muted)",
            borderColor: isQlora
              ? "var(--status-fixed-border)"
              : "var(--border-hairline)",
          }}
          translate="no"
        >
          {output.latency_ms.toFixed(0)} ms
        </span>
      </div>

      <div
        className={"verdict-callout " + verdict.toneClass}
        data-testid={isQlora ? "qlora-verdict-callout" : "base-verdict-callout"}
      >
        {verdict.toneClass === "is-pass" ? (
          <CheckCircle2
            size={16}
            aria-hidden="true"
            style={{ flexShrink: 0, marginTop: "0.12rem" }}
          />
        ) : (
          <AlertCircle
            size={16}
            aria-hidden="true"
            style={{ flexShrink: 0, marginTop: "0.12rem" }}
          />
        )}
        <div>
          <strong>{verdict.headline}:</strong> {verdict.explanation}
        </div>
      </div>

      {!showTechnicalDetails ? (
        <pre className="code-pre">
          <code>
            {output.strict_json_valid
              ? renderHighlightedJson(
                  hasExtractedJson ? formattedExtracted : output.raw_text,
                )
              : output.raw_text}
          </code>
        </pre>
      ) : (
        <>
          <div className="diagnostic-pills tabular-nums">
            <span
              className={`diag-pill tabular-nums ${output.strict_json_valid ? "pass" : "fail"}`}
            >
              {output.strict_json_valid
                ? "Raw JSON: Valid"
                : "Raw JSON: Invalid"}
            </span>
            <span
              className={`diag-pill tabular-nums ${output.strict_schema_valid ? "pass" : "fail"}`}
            >
              {output.strict_schema_valid ? "Schema: Pass" : "Schema: Fail"}
            </span>
            <span className="diag-pill tabular-nums" translate="no">
              Extract: {output.lenient_extraction_mode}
            </span>
            <span className="diag-pill tabular-nums">Arg F1: {f1Display}</span>
            <span className="diag-pill latency-pill tabular-nums">
              {output.latency_ms.toFixed(1)} ms &middot;{" "}
              {formatInt(output.generated_tokens)} tok
            </span>
          </div>

          {Array.isArray(output.schema_errors) &&
            output.schema_errors.length > 0 && (
              <ul
                className="schema-error-list"
                aria-label={`${title} schema errors`}
              >
                {output.schema_errors.map((err, idx) => (
                  <li key={`${idx}-${err.slice(0, 32)}`}>{err}</li>
                ))}
              </ul>
            )}

          {renderMode === "raw" ? (
            <pre className="code-pre">
              <code>
                {output.strict_json_valid
                  ? renderHighlightedJson(output.raw_text)
                  : output.raw_text}
              </code>
            </pre>
          ) : output.ast_diff === null || !Array.isArray(output.ast_diff) ? (
            <>
              <div
                className="meta-chip"
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  alignSelf: "flex-start",
                }}
              >
                <AlertCircle size={13} aria-hidden="true" />
                <span>
                  Ground-truth AST diff omitted (custom prompt without
                  expected_calls)
                </span>
              </div>
              <pre className="code-pre">
                <code>
                  {hasExtractedJson
                    ? renderHighlightedJson(formattedExtracted)
                    : formattedExtracted}
                </code>
              </pre>
            </>
          ) : output.ast_diff.length > 0 ? (
            <>
              <table className="ast-table tabular-nums">
                <thead>
                  <tr>
                    <th scope="col">Tool / Path</th>
                    <th scope="col">Status</th>
                    <th scope="col">Expected vs. Actual</th>
                  </tr>
                </thead>
                <tbody>
                  {output.ast_diff.map((entry: AstDiffEntry, idx: number) => {
                    const isMatch = entry.status === "match";
                    return (
                      <tr
                        key={`${entry.call_index}-${entry.tool_name}-${entry.path}-${idx}`}
                        className={isMatch ? "ast-row-match" : "ast-row-mismatch"}
                      >
                        <td translate="no">
                          [{entry.call_index}] {entry.tool_name} &middot;{" "}
                          {entry.path}
                        </td>
                        <td translate="no">{entry.status}</td>
                        <td>
                          {formatAstValue(entry.expected)} &rarr;{" "}
                          {formatAstValue(entry.actual)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <pre className="code-pre">
                <code>
                  {hasExtractedJson
                    ? renderHighlightedJson(formattedExtracted)
                    : formattedExtracted}
                </code>
              </pre>
            </>
          ) : (
            <>
              <div
                className={`diag-pill ${output.exact_call_match === false ? "fail" : "pass"}`}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  gap: "0.35rem",
                  alignSelf: "flex-start",
                }}
              >
                <CheckCircle2 size={13} aria-hidden="true" />
                <span>
                  {output.exact_call_match === false
                    ? "No AST diff rows recorded"
                    : "Clean Abstention Match ([])"}
                </span>
              </div>
              <pre className="code-pre">
                <code>
                  {output.strict_json_valid
                    ? renderHighlightedJson(output.raw_text)
                    : output.raw_text}
                </code>
              </pre>
            </>
          )}
        </>
      )}
    </section>
  );
}

export function SideBySideAstInspector({
  baseOutput,
  finetunedOutput,
  renderMode,
  showTechnicalDetails = true,
  baseTitle = "Base Model (Untouched Qwen2.5-3B)",
  finetunedTitle = "Fine-Tuned Model (ToolForge QLoRA)",
}: SideBySideAstInspectorProps) {
  return (
    <div className="compare-columns">
      <ModelColumn
        title={baseTitle}
        output={baseOutput}
        renderMode={renderMode}
        showTechnicalDetails={showTechnicalDetails}
        isQlora={false}
      />
      <ModelColumn
        title={finetunedTitle}
        output={finetunedOutput}
        renderMode={renderMode}
        showTechnicalDetails={showTechnicalDetails}
        isQlora={true}
      />
    </div>
  );
}

export default SideBySideAstInspector;
