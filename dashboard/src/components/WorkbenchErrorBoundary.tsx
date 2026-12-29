import React from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

export interface WorkbenchLoadErrorCardProps {
  error: string;
  onRetry?: () => void;
}

export function WorkbenchLoadErrorCard({
  error,
  onRetry,
}: WorkbenchLoadErrorCardProps) {
  return (
    <section
      className="panel"
      role="alert"
      aria-labelledby="workbench-error-heading"
      style={{
        borderLeft: "4px solid var(--status-regressed-border)",
      }}
    >
      <div className="panel-header">
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "0.65rem",
            color: "var(--status-regressed-fg)",
          }}
        >
          <AlertTriangle size={22} aria-hidden="true" />
          <h2 id="workbench-error-heading" className="panel-title-serif">
            Benchmark Telemetry Load Failure
          </h2>
        </div>
      </div>

      <div className="inline-error mono">{error}</div>

      <p
        style={{
          margin: 0,
          fontSize: "0.875rem",
          lineHeight: 1.6,
          color: "var(--text-secondary)",
          maxWidth: "72ch",
        }}
      >
        Verify that validated JSON artifacts exist in{" "}
        <code className="mono" translate="no">
          dashboard/public/data/benchmark_report.json
        </code>{" "}
        and{" "}
        <code className="mono" translate="no">
          dashboard/public/data/training_metrics.json
        </code>
        . Run{" "}
        <code className="mono" translate="no">
          make sync-data
        </code>{" "}
        from the repository root to validate against{" "}
        <code className="mono" translate="no">
          schemas/schemas.json
        </code>{" "}
        and synchronize local telemetry files.
      </p>

      {onRetry && (
        <div>
          <button type="button" className="btn btn-primary" onClick={onRetry}>
            <RefreshCw size={15} aria-hidden="true" />
            <span>Retry Telemetry Fetch</span>
          </button>
        </div>
      )}
    </section>
  );
}

export interface WorkbenchErrorBoundaryProps {
  children: React.ReactNode;
}

interface WorkbenchErrorBoundaryState {
  errorMessage: string | null;
}

export class WorkbenchErrorBoundary extends React.Component<
  WorkbenchErrorBoundaryProps,
  WorkbenchErrorBoundaryState
> {
  constructor(props: WorkbenchErrorBoundaryProps) {
    super(props);
    this.state = { errorMessage: null };
  }

  static getDerivedStateFromError(error: unknown): WorkbenchErrorBoundaryState {
    const message =
      error instanceof Error
        ? error.message
        : "Unexpected rendering failure in ToolForge Evaluation Workbench.";
    return { errorMessage: message };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo): void {
    console.error("[WorkbenchErrorBoundary]", error, errorInfo.componentStack);
  }

  private handleReset = (): void => {
    this.setState({ errorMessage: null });
  };

  render(): React.ReactNode {
    if (this.state.errorMessage !== null) {
      return (
        <div className="workbench-main">
          <WorkbenchLoadErrorCard
            error={this.state.errorMessage}
            onRetry={this.handleReset}
          />
        </div>
      );
    }

    return this.props.children;
  }
}

export default WorkbenchErrorBoundary;
