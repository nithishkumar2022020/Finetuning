import { type ReactNode, useMemo, useState } from "react";
import { AlertTriangle, Check, CheckCircle2, XOctagon } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  formatInt,
  formatPct,
  formatSignedDeltaPp,
  formatSliceArgF1,
  getOutcomeLabel,
  getSliceLabel,
} from "../lib/formatters";
import type {
  BenchmarkReport,
  OutcomeCategory,
  OutcomeTransitionCounts,
  SliceBreakdownEntry,
  SliceMetricKey,
  SliceName,
} from "../types/schemas";

export interface SliceAndOutcomePanelProps {
  bySlice: BenchmarkReport["by_slice"];
  outcomes: OutcomeTransitionCounts;
  totalSamples: number;
  activeOutcome: OutcomeCategory | "all";
  onSelectOutcome: (outcome: OutcomeCategory | "all") => void;
}

const SLICE_ORDER: readonly SliceName[] = [
  "single_tool",
  "multi_tool_selection",
  "parallel_calls",
  "abstention",
];

const METRIC_OPTIONS: ReadonlyArray<{ value: SliceMetricKey; label: string }> = [
  { value: "exact_call_match_pct", label: "Metric: Exact Call Match (%)" },
  { value: "schema_valid_pct", label: "Metric: Strict Schema Valid (%)" },
  { value: "tool_selection_acc_pct", label: "Metric: Tool Selection Acc (%)" },
  { value: "arg_micro_f1_pct", label: "Metric: Argument Micro-F1 (%)" },
];

interface SliceChartRow {
  sliceKey: SliceName;
  sliceLabel: string;
  sampleCount: number;
  base: number | null;
  finetuned: number | null;
  delta: number | null;
}

interface SliceTooltipPayloadEntry {
  payload?: SliceChartRow;
}

interface SliceChartTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<SliceTooltipPayloadEntry>;
  metric: SliceMetricKey;
}

function formatSliceMetricCell(
  metric: SliceMetricKey,
  val: number | null | undefined
): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "N/A (0 expected args)";
  }
  if (metric === "arg_micro_f1_pct") {
    return formatSliceArgF1(val);
  }
  return formatPct(val);
}

function formatSliceDeltaCell(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "N/A (0 expected args)";
  }
  return formatSignedDeltaPp(val);
}

function SliceChartTooltip({
  active,
  payload,
  metric,
}: SliceChartTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  const row = payload[0]?.payload;
  if (!row) {
    return null;
  }

  return (
    <div
      className="tabular-nums"
      style={{
        backgroundColor: "var(--bg-panel)",
        border: "1px solid var(--border-control)",
        borderRadius: "6px",
        padding: "0.5rem 0.65rem",
        fontFamily: "var(--font-mono)",
        fontSize: "0.75rem",
        color: "var(--text-primary)",
      }}
    >
      <div style={{ fontWeight: 600, marginBottom: "0.25rem" }}>
        {`${row.sliceLabel} (n=${row.sampleCount})`}
      </div>
      <div style={{ color: "var(--text-secondary)" }}>
        {`Base: ${formatSliceMetricCell(metric, row.base)}`}
      </div>
      <div style={{ color: "var(--accent-qlora)" }}>
        {`Fine-Tuned: ${formatSliceMetricCell(metric, row.finetuned)}`}
      </div>
      <div style={{ color: "var(--text-muted)" }}>
        {`Delta: ${formatSliceDeltaCell(row.delta)}`}
      </div>
    </div>
  );
}

export function SliceAndOutcomePanel({
  bySlice,
  outcomes,
  totalSamples,
  activeOutcome,
  onSelectOutcome,
}: SliceAndOutcomePanelProps) {
  const [selectedMetric, setSelectedMetric] = useState<SliceMetricKey>(
    "exact_call_match_pct"
  );

  const sliceRows = useMemo<SliceChartRow[]>(() => {
    return SLICE_ORDER.map((sliceKey) => {
      const entry: SliceBreakdownEntry = bySlice[sliceKey];
      return {
        sliceKey,
        sliceLabel: getSliceLabel(sliceKey),
        sampleCount: entry.sample_count,
        base: entry.base[selectedMetric],
        finetuned: entry.finetuned[selectedMetric],
        delta: entry.deltas[selectedMetric],
      };
    });
  }, [bySlice, selectedMetric]);

  const outcomeButtons: ReadonlyArray<{
    key: OutcomeCategory;
    badgeClass: string;
    count: number;
    icon: ReactNode;
  }> = [
    {
      key: "fixed",
      badgeClass: "badge badge-fixed",
      count: outcomes.fixed,
      icon: <CheckCircle2 size={13} aria-hidden="true" />,
    },
    {
      key: "both_pass",
      badgeClass: "badge badge-both_pass",
      count: outcomes.both_pass,
      icon: <Check size={13} aria-hidden="true" />,
    },
    {
      key: "both_fail",
      badgeClass: "badge badge-both_fail",
      count: outcomes.both_fail,
      icon: <AlertTriangle size={13} aria-hidden="true" />,
    },
    {
      key: "regressed",
      badgeClass: "badge badge-regressed",
      count: outcomes.regressed,
      icon: <XOctagon size={13} aria-hidden="true" />,
    },
  ];

  const countsBreakdown = SLICE_ORDER.map(
    (s) => bySlice[s].sample_count
  ).join(" / ");

  return (
    <article className="panel" aria-labelledby="slice-panel-heading">
      <div className="panel-header">
        <div>
          <h2 id="slice-panel-heading" className="panel-title">
            4-Slice Performance &amp; Outcome Transitions
          </h2>
          <p className="panel-subtitle tabular-nums">
            {`Stratified held-out breakdown (${countsBreakdown} = ${formatInt(totalSamples)} samples)`}
          </p>
        </div>

        <div>
          <label htmlFor="slice-metric-select" className="sr-only">
            Select Slice Chart Metric
          </label>
          <select
            id="slice-metric-select"
            name="slice_metric"
            autoComplete="off"
            className="control-select"
            value={selectedMetric}
            onChange={(ev) =>
              setSelectedMetric(ev.target.value as SliceMetricKey)
            }
          >
            {METRIC_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="chart-frame tabular-nums">
        <ResponsiveContainer
          width="100%"
          height={195}
          minWidth={260}
          minHeight={195}
        >
          <BarChart
            data={sliceRows}
            margin={{ top: 8, right: 8, left: -12, bottom: 2 }}
          >
            <CartesianGrid
              stroke="var(--chart-grid)"
              strokeDasharray="3 3"
              vertical={false}
            />
            <XAxis
              dataKey="sliceKey"
              tick={{
                fill: "var(--text-secondary)",
                fontSize: 10,
                fontFamily: "var(--font-mono)",
              }}
              stroke="var(--divider-subtle)"
            />
            <YAxis
              domain={[0, 100]}
              tick={{
                fill: "var(--text-muted)",
                fontSize: 10,
                fontFamily: "var(--font-mono)",
              }}
              tickFormatter={(val: number | string) => `${val}%`}
              stroke="var(--divider-subtle)"
              width={44}
            />
            <Tooltip
              content={<SliceChartTooltip metric={selectedMetric} />}
            />
            <Bar
              dataKey="base"
              name="Base"
              fill="var(--accent-base)"
              radius={[3, 3, 0, 0]}
              isAnimationActive={false}
            />
            <Bar
              dataKey="finetuned"
              name="Fine-Tuned"
              fill="var(--accent-qlora)"
              radius={[3, 3, 0, 0]}
              isAnimationActive={false}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div style={{ overflowX: "auto" }}>
        <table
          className="ast-table tabular-nums"
          aria-label="Per-Slice Metric Breakdown"
        >
          <thead>
            <tr>
              <th scope="col">Slice</th>
              <th scope="col">Base</th>
              <th scope="col">Fine-Tuned</th>
              <th scope="col">Delta</th>
            </tr>
          </thead>
          <tbody>
            {sliceRows.map((row) => (
              <tr key={row.sliceKey}>
                <td>
                  <span className="mono" translate="no">
                    {row.sliceKey}
                  </span>
                  {row.sliceLabel !== row.sliceKey ? (
                    <span style={{ color: "var(--text-secondary)", marginLeft: "0.35rem" }}>
                      {`(${row.sliceLabel})`}
                    </span>
                  ) : null}{" "}
                  <span style={{ color: "var(--text-muted)" }}>
                    {`[n=${row.sampleCount}]`}
                  </span>
                </td>
                <td>{formatSliceMetricCell(selectedMetric, row.base)}</td>
                <td>{formatSliceMetricCell(selectedMetric, row.finetuned)}</td>
                <td>{formatSliceDeltaCell(row.delta)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div
        className="outcome-matrix"
        id="outcome-matrix"
        role="group"
        aria-label="Filter Samples by Outcome Transition"
      >
        {outcomeButtons.map((item) => {
          const isSelected = activeOutcome === item.key;
          return (
            <button
              key={item.key}
              type="button"
              className="outcome-btn"
              data-outcome-key={item.key}
              aria-pressed={isSelected}
              onClick={() =>
                onSelectOutcome(isSelected ? "all" : item.key)
              }
            >
              <span className={item.badgeClass}>
                {item.icon}
                <span>{getOutcomeLabel(item.key)}</span>
              </span>
              <span className="outcome-count tabular-nums">
                {`${formatInt(item.count)} / ${formatInt(totalSamples)}`}
              </span>
            </button>
          );
        })}
      </div>
    </article>
  );
}

export default SliceAndOutcomePanel;
