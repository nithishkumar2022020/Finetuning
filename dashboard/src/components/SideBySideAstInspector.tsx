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

interface ModelColumnProps {
  title: string;
  subtitle: string;
  output: ModelSampleOutput | LiveModelOutput;
  renderMode: InspectorRenderMode;
  isQlora: boolean;
}

function ModelColumn({
  title,
  subtitle,
  output,
  renderMode,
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
          className="meta-chip mono"
          style={{
            color: isQlora ? "var(--status-fixed-fg)" : "var(--text-muted)",
            borderColor: isQlora
              ? "var(--status-fixed-border)"
              : "var(--border-hairline)",
          }}
          translate="no"
        >
          {subtitle}
        </span>
      </div>

      <div className="diagnostic-pills tabular-nums">
        <span
          className={`diag-pill tabular-nums ${output.strict_json_valid ? "pass" : "fail"}`}
        >
          {output.strict_json_valid ? "Raw JSON: Valid" : "Raw JSON: Invalid"}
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

      {Array.isArray(output.schema_errors) && output.schema_errors.length > 0 && (
        <ul className="schema-error-list" aria-label={`${title} schema errors`}>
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
              Ground-truth AST diff omitted (custom prompt without expected_calls)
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
                      [{entry.call_index}] {entry.tool_name} &middot; {entry.path}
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
    </section>
  );
}

export function SideBySideAstInspector({
  baseOutput,
  finetunedOutput,
  renderMode,
  baseTitle = "Base Model (Qwen2.5-3B 4-bit)",
  finetunedTitle = "Fine-Tuned Model (ToolForge QLoRA)",
}: SideBySideAstInspectorProps) {
  return (
    <div className="compare-columns">
      <ModelColumn
        title={baseTitle}
        subtitle="Frozen 4-bit Base"
        output={baseOutput}
        renderMode={renderMode}
        isQlora={false}
      />
      <ModelColumn
        title={finetunedTitle}
        subtitle="+LoRA Adapter"
        output={finetunedOutput}
        renderMode={renderMode}
        isQlora={true}
      />
    </div>
  );
}

export default SideBySideAstInspector;
