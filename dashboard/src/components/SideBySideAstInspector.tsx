import { AlertCircle, CheckCircle2 } from "lucide-react";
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

  const formattedExtracted =
    output.lenient_extracted_calls !== null &&
    output.lenient_extracted_calls !== undefined
      ? JSON.stringify(output.lenient_extracted_calls, null, 2)
      : output.raw_text;

  return (
    <section className={`model-col${isQlora ? " qlora-col" : ""}`}>
      <div className="model-col-header">
        <h3 style={{ fontSize: "0.875rem", fontWeight: 600 }}>{title}</h3>
        <span
          className="mono"
          style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}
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
        <span className="diag-pill tabular-nums">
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
          <code>{output.raw_text}</code>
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
            <code>{formattedExtracted}</code>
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
            <code>{formattedExtracted}</code>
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
            <code>{output.raw_text}</code>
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
