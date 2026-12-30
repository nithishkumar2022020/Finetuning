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
  meaning: string;
  primaryValue: string;
  deltaLabel: string;
  deltaTone: DeltaTone;
  subLeft: string;
  subRight: string;
  railPct: number;
  railTone?: "mint" | "brass";
  highlight?: boolean;
  isLatency?: boolean;
}

function clampRailPct(val: number): number {
  if (!Number.isFinite(val)) return 0;
  return Math.max(4, Math.min(100, val));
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

  const latencyCeiling = Math.max(
    base.latency_p95_ms,
    finetuned.latency_p95_ms,
    1,
  );
  const t4VramBudgetMb = 15_360;

  const cards: KpiCardDescriptor[] = [
    {
      id: "schema-validity",
      label: "Strict Schema Validity",
      meaning:
        "Did the output follow every API rule with zero fake fields or chatty text?",
      primaryValue: formatPct(finetuned.schema_valid_pct),
      deltaLabel: formatSignedDeltaPp(deltas.schema_valid_pct),
      deltaTone: getHigherBetterTone(deltas.schema_valid_pct),
      subLeft: `Base: ${formatPct(base.schema_valid_pct)}`,
      subRight: `Raw JSON: ${formatPct(finetuned.strict_json_valid_pct)}`,
      railPct: clampRailPct(finetuned.schema_valid_pct),
      railTone: "mint",
      highlight: true,
    },
    {
      id: "exact-call-match",
      label: "Exact Call Match (AST)",
      meaning:
        "Did it pick the right function AND pass every exact parameter value?",
      primaryValue: formatPct(finetuned.exact_call_match_pct),
      deltaLabel: formatSignedDeltaPp(deltas.exact_call_match_pct),
      deltaTone: getHigherBetterTone(deltas.exact_call_match_pct),
      subLeft: `Base: ${formatPct(base.exact_call_match_pct)}`,
      subRight: `Strict EM: ${formatPct(finetuned.strict_exact_call_match_pct)}`,
      railPct: clampRailPct(finetuned.exact_call_match_pct),
      railTone: "mint",
      highlight: true,
    },
    {
      id: "arg-micro-f1",
      label: "Argument Micro-F1",
      meaning:
        "Across every individual API parameter, how accurate were the values?",
      primaryValue: formatPct(finetuned.arg_micro_f1_pct),
      deltaLabel: formatSignedDeltaPp(deltas.arg_micro_f1_pct),
      deltaTone: getHigherBetterTone(deltas.arg_micro_f1_pct),
      subLeft: `Base: ${formatPct(base.arg_micro_f1_pct)}`,
      subRight: `P: ${formatPct(finetuned.arg_micro_precision_pct)} \u00b7 R: ${formatPct(finetuned.arg_micro_recall_pct)}`,
      railPct: clampRailPct(finetuned.arg_micro_f1_pct),
      railTone: "mint",
    },
    {
      id: "abstention-specificity",
      label: "Abstention Specificity",
      meaning:
        "When no tool fits the user's request, did it safely return [] instead of guessing?",
      primaryValue: formatPct(finetuned.abstention_acc_pct),
      deltaLabel: formatSignedDeltaPp(deltas.abstention_acc_pct),
      deltaTone: getHigherBetterTone(deltas.abstention_acc_pct),
      subLeft: `Base: ${formatPct(base.abstention_acc_pct)}`,
      subRight: `Tool Sel: ${formatPct(finetuned.tool_selection_acc_pct)}`,
      railPct: clampRailPct(finetuned.abstention_acc_pct),
      railTone: "mint",
    },
    {
      id: "latency-p50-p95",
      label: "p50 / p95 Latency",
      meaning:
        "Median response speed per prompt (dropping chatty text makes QLoRA faster).",
      primaryValue: formatMs(finetuned.latency_p50_ms),
      deltaLabel: formatSignedMs(deltas.latency_p50_ms),
      deltaTone: getLatencyDeltaTone(
        base.latency_p50_ms,
        deltas.latency_p50_ms,
      ),
      subLeft: `p95: ${formatMs(finetuned.latency_p95_ms)}`,
      subRight: `${finetuned.tokens_per_sec.toFixed(1)} tok/s`,
      railPct: clampRailPct((finetuned.latency_p50_ms / latencyCeiling) * 100),
      railTone: "brass",
      isLatency: true,
    },
    {
      id: "vram-lora-params",
      label: "Peak VRAM & LoRA Params",
      meaning:
        "GPU memory used — fits easily on a free 15 GB Colab Tesla T4 GPU.",
      primaryValue: formatVramMb(finetuned.peak_vram_mb),
      deltaLabel: formatSignedVramMb(deltas.peak_vram_mb),
      deltaTone: "neutral",
      subLeft: `Train: ${formatVramMb(metrics.peak_train_vram_mb)}`,
      subRight: `${formatInt(lora_config.trainable_params)} params (${lora_config.trainable_pct.toFixed(2)}%)`,
      railPct: clampRailPct((finetuned.peak_vram_mb / t4VramBudgetMb) * 100),
      railTone: "brass",
    },
  ];

  return (
    <section
      id="scoreboard"
      className="chapter-section"
      aria-labelledby="scoreboard-heading"
    >
      <div className="chapter-header">
        <div>
          <h2 id="scoreboard-heading" className="chapter-title">
            Overall scoreboard.
          </h2>
          <p className="chapter-subtitle">
            Tested across 50 held-out API prompts &mdash; comparing untouched
            Qwen2.5-3B against our free-GPU QLoRA fine-tune.
          </p>
        </div>
      </div>

      <div className="kpi-grid" id="kpi-strip">
        {cards.map((card) => (
          <article
            key={card.id}
            className={`kpi-card${card.highlight ? " highlight" : ""}`}
          >
            <div className="kpi-label">
              <span>{card.label}</span>
            </div>

            <p className="kpi-meaning">{card.meaning}</p>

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

            <div className="kpi-micro-rail" aria-hidden="true">
              <div
                className={
                  "kpi-micro-fill" +
                  (card.railTone === "brass" ? " brass" : "")
                }
                style={{ width: `${card.railPct}%` }}
              />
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
