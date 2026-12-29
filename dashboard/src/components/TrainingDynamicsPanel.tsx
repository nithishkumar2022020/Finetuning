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
        {`Step ${String(label ?? point?.step ?? "")}`}
        {point !== undefined ? ` (ep ${point.epoch.toFixed(2)})` : ""}
      </div>
      {point?.loss !== null && point?.loss !== undefined && (
        <div style={{ color: "var(--accent-qlora)" }}>
          {`Train Loss: ${point.loss.toFixed(4)}`}
        </div>
      )}
      {point?.eval_loss !== null && point?.eval_loss !== undefined && (
        <div style={{ color: "var(--accent-val-loss)" }}>
          {`Val Loss: ${point.eval_loss.toFixed(4)}`}
        </div>
      )}
      {auxSeries === "lr" && point?.lr !== null && point?.lr !== undefined && (
        <div style={{ color: "var(--accent-lr)" }}>
          {`Cosine LR: ${point.lr.toExponential(2)}`}
        </div>
      )}
      {auxSeries === "grad_norm" &&
        point?.grad_norm !== null &&
        point?.grad_norm !== undefined && (
          <div style={{ color: "var(--accent-lr)" }}>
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
  const lastLoss = metrics.train_steps[metrics.train_steps.length - 1]?.loss;
  const lastEvalLoss = metrics.eval_steps[metrics.eval_steps.length - 1]?.eval_loss;

  return (
    <article className="panel" aria-labelledby="loss-panel-heading">
      <div className="panel-header">
        <div>
          <h2 id="loss-panel-heading" className="panel-title">
            QLoRA Training &amp; Validation Loss Curve
          </h2>
          <p className="panel-subtitle tabular-nums">
            Completion-only ChatML loss masking (
            <span className="mono" translate="no">
              train_on_responses_only
            </span>
            ) across {formatInt(dataset_stats.train_samples)} train /{" "}
            {formatInt(dataset_stats.val_samples)} val samples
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
                style={{ backgroundColor: "var(--accent-qlora)" }}
              />
              <span>Train Loss</span>
            </span>
            <span className="legend-item">
              <span
                className="swatch"
                style={{ backgroundColor: "var(--accent-val-loss)" }}
              />
              <span>Val Loss</span>
            </span>
            <span className="legend-item">
              <span
                className="swatch"
                style={{ backgroundColor: "var(--accent-lr)" }}
              />
              <span>{auxSeries === "lr" ? "Cosine LR" : "Grad Norm"}</span>
            </span>
          </div>

          <div role="group" aria-label="Auxiliary Right-Axis Telemetry">
            <button
              type="button"
              className="btn"
              aria-pressed={auxSeries === "lr"}
              onClick={() => setAuxSeries("lr")}
              style={{
                minHeight: "2rem",
                padding: "0.25rem 0.55rem",
                borderTopRightRadius: 0,
                borderBottomRightRadius: 0,
              }}
            >
              Cosine LR
            </button>
            <button
              type="button"
              className="btn"
              aria-pressed={auxSeries === "grad_norm"}
              onClick={() => setAuxSeries("grad_norm")}
              style={{
                minHeight: "2rem",
                padding: "0.25rem 0.55rem",
                borderTopLeftRadius: 0,
                borderBottomLeftRadius: 0,
                marginLeft: "-1px",
              }}
            >
              Grad Norm
            </button>
          </div>
        </div>
      </div>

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
          height={220}
          minWidth={260}
          minHeight={220}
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
                fill: "var(--text-muted)",
                fontSize: 11,
                fontFamily: "var(--font-mono)",
              }}
              tickFormatter={(val: number | string) => `s${val}`}
              stroke="var(--divider-subtle)"
            />
            <YAxis
              yAxisId="loss"
              tick={{
                fill: "var(--text-muted)",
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
                fill: "var(--text-muted)",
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
            <Tooltip content={<TrainingChartTooltip auxSeries={auxSeries} />} />
            <Line
              yAxisId="loss"
              type="monotone"
              dataKey="loss"
              name="Train Loss"
              stroke="var(--accent-qlora)"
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
              stroke="var(--accent-val-loss)"
              strokeWidth={2.25}
              dot={{ r: 3.5, fill: "var(--accent-val-loss)", strokeWidth: 0 }}
              activeDot={{ r: 5 }}
              connectNulls
              isAnimationActive={false}
            />
            <Line
              yAxisId="aux"
              type="monotone"
              dataKey={auxSeries}
              name={auxSeries === "lr" ? "Cosine LR" : "Grad Norm"}
              stroke="var(--accent-lr)"
              strokeWidth={1.75}
              strokeDasharray="4 3"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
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
    </article>
  );
}

export default TrainingDynamicsPanel;
