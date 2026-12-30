import { useMemo, useState } from "react";
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatInt, formatWallTime } from "../lib/formatters";
import type { TrainingMetrics } from "../types/schemas";

export interface TrainingDynamicsPanelProps {
  metrics: TrainingMetrics;
}

type AuxSeriesKey = "lr" | "grad_norm";

interface JoinedTrainingPoint {
  step: number;
  epoch: number;
  loss: number | null;
  eval_loss: number | null;
  lr: number | null;
  grad_norm: number | null;
}

interface TooltipPayloadEntry {
  dataKey?: string | number;
  name?: string;
  value?: number | null;
  color?: string;
  payload?: JoinedTrainingPoint;
}

interface TrainingChartTooltipProps {
  active?: boolean;
  label?: number | string;
  payload?: ReadonlyArray<TooltipPayloadEntry>;
  auxSeries: AuxSeriesKey;
}

function TrainingChartTooltip({
  active,
  label,
  payload,
  auxSeries,
}: TrainingChartTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  const point = payload[0]?.payload;

  return (
    <div className="neopop-tooltip tabular-nums">
      <div style={{ fontWeight: 600, marginBottom: "0.25rem" }}>
        {`Step ${String(label ?? point?.step ?? "")}`}
        {point !== undefined ? ` (ep ${point.epoch.toFixed(2)})` : ""}
      </div>
      {point?.loss !== null && point?.loss !== undefined && (
        <div style={{ color: "var(--chart-series-train-loss)" }}>
          {`Train Loss: ${point.loss.toFixed(4)}`}
        </div>
      )}
      {point?.eval_loss !== null && point?.eval_loss !== undefined && (
        <div style={{ color: "var(--chart-series-val-loss)" }}>
          {`Val Loss: ${point.eval_loss.toFixed(4)}`}
        </div>
      )}
      {auxSeries === "lr" && point?.lr !== null && point?.lr !== undefined && (
        <div style={{ color: "var(--chart-series-lr)" }}>
          {`Cosine LR: ${point.lr.toExponential(2)}`}
        </div>
      )}
      {auxSeries === "grad_norm" &&
        point?.grad_norm !== null &&
        point?.grad_norm !== undefined && (
          <div style={{ color: "var(--chart-series-lr)" }}>
            {`Grad Norm: ${point.grad_norm.toFixed(3)}`}
          </div>
        )}
    </div>
  );
}

export function TrainingDynamicsPanel({ metrics }: TrainingDynamicsPanelProps) {
  const [auxSeries, setAuxSeries] = useState<AuxSeriesKey>("lr");

  const joinedSteps = useMemo<JoinedTrainingPoint[]>(() => {
    const byStep = new Map<number, JoinedTrainingPoint>();

    for (const ts of metrics.train_steps) {
      const existing = byStep.get(ts.step);
      byStep.set(ts.step, {
        step: ts.step,
        epoch: ts.epoch,
        loss: ts.loss,
        eval_loss: existing?.eval_loss ?? null,
        lr: ts.lr,
        grad_norm: ts.grad_norm,
      });
    }

    for (const es of metrics.eval_steps) {
      const existing = byStep.get(es.step);
      byStep.set(es.step, {
        step: es.step,
        epoch: existing?.epoch ?? es.epoch,
        loss: existing?.loss ?? null,
        eval_loss: es.eval_loss,
        lr: existing?.lr ?? null,
        grad_norm: existing?.grad_norm ?? null,
      });
    }

    return Array.from(byStep.values()).sort((a, b) => a.step - b.step);
  }, [metrics.eval_steps, metrics.train_steps]);

  const { lora_config, hyperparameters, dataset_stats } = metrics;
  const firstLoss = metrics.train_steps[0]?.loss;
  const lastStep = metrics.train_steps[metrics.train_steps.length - 1]?.step ?? 0;
  const lastLoss = metrics.train_steps[metrics.train_steps.length - 1]?.loss;
  const lastEvalLoss =
    metrics.eval_steps[metrics.eval_steps.length - 1]?.eval_loss;

  return (
    <section
      id="training"
      className="chapter-section"
      aria-labelledby="training-heading"
    >
      <div className="chapter-header">
        <div>
          <h2 id="training-heading" className="chapter-title">
            Training curve.
          </h2>
          <p className="chapter-subtitle tabular-nums">
            How loss converged across {formatInt(lastStep)} steps (
            {formatWallTime(metrics.wall_time_sec)}) on a free Tesla T4 GPU.
          </p>
        </div>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "0.65rem",
          }}
        >
          <div className="legend-row">
            <span className="legend-item">
              <span
                className="swatch"
                style={{ backgroundColor: "var(--chart-series-train-loss)" }}
              />
              <span>Train Loss</span>
            </span>
            <span className="legend-item">
              <span
                className="swatch"
                style={{ backgroundColor: "var(--chart-series-val-loss)" }}
              />
              <span>Val Loss</span>
            </span>
            <span className="legend-item">
              <span
                className="swatch"
                style={{ backgroundColor: "var(--chart-series-lr)" }}
              />
              <span>{auxSeries === "lr" ? "Cosine LR" : "Grad Norm"}</span>
            </span>
          </div>

          <div
            className="segmented-group"
            role="group"
            aria-label="Auxiliary Right-Axis Telemetry"
          >
            <button
              type="button"
              className="seg-btn"
              aria-pressed={auxSeries === "lr"}
              onClick={() => setAuxSeries("lr")}
            >
              Cosine LR
            </button>
            <button
              type="button"
              className="seg-btn"
              aria-pressed={auxSeries === "grad_norm"}
              onClick={() => setAuxSeries("grad_norm")}
            >
              Grad Norm
            </button>
          </div>
        </div>
      </div>

      <div className="panel">
        <div
          className="chart-frame tabular-nums"
          role="region"
          aria-label={
            firstLoss !== undefined && lastLoss !== undefined
              ? `Training loss from ${firstLoss.toFixed(3)} to ${lastLoss.toFixed(3)}${
                  lastEvalLoss !== undefined
                    ? `, final validation loss ${lastEvalLoss.toFixed(3)}`
                    : ""
                }`
              : "QLoRA training and validation loss chart"
          }
        >
          <ResponsiveContainer
            width="100%"
            height={280}
            minWidth={260}
            minHeight={280}
          >
            <ComposedChart
              data={joinedSteps}
              margin={{ top: 8, right: 10, left: -8, bottom: 2 }}
            >
              <CartesianGrid
                stroke="var(--chart-grid)"
                strokeDasharray="3 3"
                vertical={false}
              />
              <XAxis
                dataKey="step"
                tick={{
                  fill: "var(--chart-axis-tick)",
                  fontSize: 11,
                  fontFamily: "var(--font-mono)",
                }}
                tickFormatter={(val: number | string) => `s${val}`}
                stroke="var(--divider-subtle)"
              />
              <YAxis
                yAxisId="loss"
                tick={{
                  fill: "var(--chart-axis-tick)",
                  fontSize: 11,
                  fontFamily: "var(--font-mono)",
                }}
                tickFormatter={(val: number | string) => Number(val).toFixed(2)}
                stroke="var(--divider-subtle)"
                width={44}
              />
              <YAxis
                yAxisId="aux"
                orientation="right"
                tick={{
                  fill: "var(--chart-axis-tick)",
                  fontSize: 10,
                  fontFamily: "var(--font-mono)",
                }}
                tickFormatter={(val: number | string) =>
                  auxSeries === "lr"
                    ? Number(val).toExponential(1)
                    : Number(val).toFixed(2)
                }
                stroke="var(--divider-subtle)"
                width={54}
              />
              <Tooltip
                content={<TrainingChartTooltip auxSeries={auxSeries} />}
              />
              <Line
                yAxisId="loss"
                type="monotone"
                dataKey="loss"
                name="Train Loss"
                stroke="var(--chart-series-train-loss)"
                strokeWidth={2.25}
                dot={false}
                activeDot={{ r: 4 }}
                connectNulls
                isAnimationActive={false}
              />
              <Line
                yAxisId="loss"
                type="monotone"
                dataKey="eval_loss"
                name="Val Loss"
                stroke="var(--chart-series-val-loss)"
                strokeWidth={2.25}
                dot={{
                  r: 3.5,
                  fill: "var(--chart-series-val-loss)",
                  strokeWidth: 0,
                }}
                activeDot={{ r: 5 }}
                connectNulls
                isAnimationActive={false}
              />
              <Line
                yAxisId="aux"
                type="monotone"
                dataKey={auxSeries}
                name={auxSeries === "lr" ? "Cosine LR" : "Grad Norm"}
                stroke="var(--chart-series-lr)"
                strokeWidth={1.75}
                strokeDasharray="4 3"
                dot={false}
                connectNulls
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div className="training-recipe-grid tabular-nums">
          <div className="recipe-stat-card">
            <span className="recipe-stat-label">Base Quantization</span>
            <span className="recipe-stat-value">4-bit NF4</span>
          </div>
          <div className="recipe-stat-card">
            <span className="recipe-stat-label">LoRA Adapter</span>
            <span className="recipe-stat-value">
              {`r=${lora_config.r}, \u03b1=${lora_config.lora_alpha} (${lora_config.trainable_pct.toFixed(2)}%)`}
            </span>
          </div>
          <div className="recipe-stat-card">
            <span className="recipe-stat-label">Loss Masking</span>
            <span className="recipe-stat-value">
              {hyperparameters.completion_only_loss
                ? "Completion-Only (-100)"
                : "Full Sequence"}
            </span>
          </div>
          <div className="recipe-stat-card">
            <span className="recipe-stat-label">Dataset Split</span>
            <span className="recipe-stat-value">
              {`${formatInt(dataset_stats.train_samples)} train / ${formatInt(dataset_stats.val_samples)} val`}
            </span>
          </div>
        </div>

        <div
          className="hyperparam-strip tabular-nums"
          aria-label="Verified QLoRA Hyperparameters"
        >
          <span className="meta-chip" translate="no">
            {`r=${lora_config.r}, \u03b1=${lora_config.lora_alpha}, dropout=${lora_config.lora_dropout}`}
          </span>
          <span className="meta-chip" translate="no">
            {`${lora_config.target_modules.length} target_modules`}
          </span>
          <span className="meta-chip" translate="no">
            {`${formatInt(lora_config.trainable_params)} params`}
          </span>
          <span className="meta-chip" translate="no">
            {`eff_batch=${hyperparameters.effective_batch_size}`}
          </span>
          <span className="meta-chip" translate="no">
            {`optim=${hyperparameters.optim}`}
          </span>
          <span className="meta-chip" translate="no">
            {`dtype=${metrics.compute_dtype}`}
          </span>
          <span className="meta-chip" translate="no">
            {`completion_only_loss=${String(hyperparameters.completion_only_loss)}`}
          </span>
          <span className="meta-chip" translate="no">
            {`wall_time=${formatWallTime(metrics.wall_time_sec)}`}
          </span>
        </div>
      </div>
    </section>
  );
}

export default TrainingDynamicsPanel;
