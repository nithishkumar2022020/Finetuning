import { useState } from "react";
import { ChevronDown, ChevronRight, Wrench } from "lucide-react";
import type { ToolDefinition } from "../types/schemas";

export interface CandidateToolsDrawerProps {
  tools: ToolDefinition[];
  sampleId?: string;
}

export function CandidateToolsDrawer({ tools, sampleId }: CandidateToolsDrawerProps) {
  const [expanded, setExpanded] = useState<boolean>(false);

  return (
    <div className="tools-disclosure" data-sample-id={sampleId}>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: "0.5rem",
        }}
      >
        <button
          type="button"
          id="toggle-tools-btn"
          className="btn"
          aria-expanded={expanded}
          aria-controls="candidate-tools-panel"
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? (
            <ChevronDown size={15} aria-hidden="true" />
          ) : (
            <ChevronRight size={15} aria-hidden="true" />
          )}
          <Wrench size={14} aria-hidden="true" />
          <span className="tabular-nums">Candidate Tool Schemas ({tools.length})</span>
        </button>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "0.35rem",
          }}
          aria-label="Candidate tool names"
        >
          {tools.map((tool, index) => (
            <span
              key={`${tool.name}-${index}`}
              className="meta-chip"
              translate="no"
            >
              {tool.name}
            </span>
          ))}
        </div>
      </div>

      <div
        id="candidate-tools-panel"
        hidden={!expanded}
        style={{ marginTop: "0.625rem" }}
      >
        {tools.length === 0 ? (
          <p
            style={{
              margin: 0,
              fontSize: "0.8125rem",
              color: "var(--text-muted)",
            }}
          >
            No candidate tools registered for this sample.
          </p>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "0.625rem" }}>
            {tools.map((tool, index) => {
              const requiredKeys = Array.isArray(tool.parameters?.required)
                ? tool.parameters.required
                : [];
              return (
                <article
                  key={`${tool.name}-${index}`}
                  style={{
                    backgroundColor: "var(--bg-panel)",
                    border: "1px solid var(--divider-subtle)",
                    borderRadius: "6px",
                    padding: "0.75rem",
                    display: "flex",
                    flexDirection: "column",
                    gap: "0.45rem",
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "0.4rem",
                    }}
                  >
                    <strong
                      className="mono"
                      style={{ fontSize: "0.8125rem", color: "var(--text-primary)" }}
                      translate="no"
                    >
                      {tool.name}
                    </strong>
                    <div
                      style={{
                        display: "flex",
                        flexWrap: "wrap",
                        gap: "0.3rem",
                      }}
                    >
                      {requiredKeys.length > 0 ? (
                        requiredKeys.map((reqField) => (
                          <span
                            key={reqField}
                            className="meta-chip"
                            translate="no"
                          >
                            required: {reqField}
                          </span>
                        ))
                      ) : (
                        <span className="meta-chip">no required fields</span>
                      )}
                    </div>
                  </div>

                  <p
                    style={{
                      margin: 0,
                      fontSize: "0.8125rem",
                      color: "var(--text-secondary)",
                    }}
                  >
                    {tool.description}
                  </p>

                  <pre className="code-pre">
                    <code>{JSON.stringify(tool.parameters, null, 2)}</code>
                  </pre>
                </article>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}

export default CandidateToolsDrawer;
