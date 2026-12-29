import {
  formatInt,
  formatMs,
  formatPct,
  formatSignedDeltaPp,
  formatSignedMs,
  formatSignedVramMb,
  formatVramMb,
} from "../lib/formatters";
import type { BenchmarkReport, TrainingMetrics } from "../types/schemas";

export interface KpiDeltaStripProps {
  summary: BenchmarkReport["summary"];
  metrics: TrainingMetrics;
}

type DeltaTone = "positive" | "neutral" | "negative";

interface KpiCardDescriptor {
  id: string;
  label: string;
  primaryValue: string;
  deltaLabel: string;
  deltaTone: DeltaTone;
  subLeft: string;
  subRight: string;
  highlight?: boolean;
  isLatency?: boolean;
}

function getHigherBetterTone(delta: number): DeltaTone {
  if (delta > 0) return "positive";
  if (delta < 0) return "negative";
  return "neutral";
}

function getLatencyDeltaTone(baseMs: number, deltaMs: number): DeltaTone {
  if (baseMs <= 0) return "neutral";
  const relChange = deltaMs / baseMs;
  if (relChange < -0.05) return "positive";
  if (relChange <= 0.05) return "neutral";
  return "negative";
}

function getDeltaPillClass(tone: DeltaTone): string {
  if (tone === "positive") {
    return "delta-pill kpi-delta tabular-nums";
  }
  if (tone === "negative") {
    return "delta-pill negative kpi-delta tabular-nums";
  }
  return "delta-pill neutral kpi-delta tabular-nums";
}

export function KpiDeltaStrip({ summary, metrics }: KpiDeltaStripProps) {
  const { base, finetuned, deltas } = summary;
  const { lora_config } = metrics;

  const cards: KpiCardDescriptor[] = [
    {
      id: "schema-validity",
      label: "Strict Schema Validity",
      primaryValue: formatPct(finetuned.schema_valid_pct),
      deltaLabel: formatSignedDeltaPp(deltas.schema_valid_pct),
      deltaTone: getHigherBetterTone(deltas.schema_valid_pct),
      subLeft: `Base: ${formatPct(base.schema_valid_pct)}`,
      subRight: `Raw JSON: ${formatPct(finetuned.strict_json_valid_pct)}`,
      highlight: true,
    },
    {
      id: "exact-call-match",
      label: "Exact Call Match (AST)",
      primaryValue: formatPct(finetuned.exact_call_match_pct),
      deltaLabel: formatSignedDeltaPp(deltas.exact_call_match_pct),
      deltaTone: getHigherBetterTone(deltas.exact_call_match_pct),
      subLeft: `Base: ${formatPct(base.exact_call_match_pct)}`,
      subRight: `Strict EM: ${formatPct(finetuned.strict_exact_call_match_pct)}`,
      highlight: true,
    },
    {
      id: "arg-micro-f1",
      label: "Argument Micro-F1",
      primaryValue: formatPct(finetuned.arg_micro_f1_pct),
      deltaLabel: formatSignedDeltaPp(deltas.arg_micro_f1_pct),
      deltaTone: getHigherBetterTone(deltas.arg_micro_f1_pct),
      subLeft: `Base: ${formatPct(base.arg_micro_f1_pct)}`,
      subRight: `P: ${formatPct(finetuned.arg_micro_precision_pct)} \u00b7 R: ${formatPct(finetuned.arg_micro_recall_pct)}`,
    },
    {
      id: "abstention-specificity",
      label: "Abstention Specificity",
      primaryValue: formatPct(finetuned.abstention_acc_pct),
      deltaLabel: formatSignedDeltaPp(deltas.abstention_acc_pct),
      deltaTone: getHigherBetterTone(deltas.abstention_acc_pct),
      subLeft: `Base: ${formatPct(base.abstention_acc_pct)}`,
      subRight: `Tool Sel: ${formatPct(finetuned.tool_selection_acc_pct)}`,
    },
    {
      id: "latency-p50-p95",
      label: "p50 / p95 Latency",
      primaryValue: formatMs(finetuned.latency_p50_ms),
      deltaLabel: formatSignedMs(deltas.latency_p50_ms),
      deltaTone: getLatencyDeltaTone(base.latency_p50_ms, deltas.latency_p50_ms),
      subLeft: `p95: ${formatMs(finetuned.latency_p95_ms)}`,
      subRight: `${finetuned.tokens_per_sec.toFixed(1)} tok/s`,
      isLatency: true,
    },
    {
      id: "vram-lora-params",
      label: "Peak VRAM & LoRA Params",
      primaryValue: formatVramMb(finetuned.peak_vram_mb),
      deltaLabel: formatSignedVramMb(deltas.peak_vram_mb),
      deltaTone: "neutral",
      subLeft: `Train: ${formatVramMb(metrics.peak_train_vram_mb)}`,
      subRight: `${formatInt(lora_config.trainable_params)} params (${lora_config.trainable_pct.toFixed(2)}%)`,
    },
  ];

  return (
    <section aria-labelledby="kpi-heading">
      <h2 id="kpi-heading" className="sr-only">
        Summary Benchmark KPIs
      </h2>
      <div className="kpi-grid" id="kpi-strip">
        {cards.map((card) => (
          <article
            key={card.id}
            className={`kpi-card${card.highlight ? " highlight" : ""}`}
          >
            <div className="kpi-label">
              <span>{card.label}</span>
            </div>

            <div className="kpi-values-row">
              <span
                className={`kpi-ft kpi-value tabular-nums${card.isLatency ? " latency-pill" : ""}`}
                data-metric="true"
              >
                {card.primaryValue}
              </span>
              <span className={getDeltaPillClass(card.deltaTone)}>
                {card.deltaLabel}
              </span>
            </div>

            <div className="kpi-sub tabular-nums">
              <span>{card.subLeft}</span>
              <span>{card.subRight}</span>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

export default KpiDeltaStrip;
