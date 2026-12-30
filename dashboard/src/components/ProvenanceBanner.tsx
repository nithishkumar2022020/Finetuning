import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  ExternalLink,
  ShieldCheck,
} from "lucide-react";
import { formatTimestamp, truncateSha256 } from "../lib/formatters";
import type { BenchmarkMetadata, TrainingMetrics } from "../types/schemas";

export interface ProvenanceBannerProps {
  metadata: BenchmarkMetadata;
  metrics: TrainingMetrics;
}

const COLAB_NOTEBOOK_URL =
  "https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb";

export function ProvenanceBanner({ metadata, metrics }: ProvenanceBannerProps) {
  const isPlaceholder = metadata.is_placeholder || metrics.is_placeholder;
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const handleCopySha = () => {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      void navigator.clipboard
        .writeText(metadata.test_set_sha256)
        .catch(() => undefined);
    }
    setCopied(true);
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
    }
    timerRef.current = window.setTimeout(() => {
      setCopied(false);
      timerRef.current = null;
    }, 1800);
  };

  const shaButtonLabel = copied
    ? "Copied 64-hex SHA-256!"
    : `test_50 SHA-256: ${truncateSha256(metadata.test_set_sha256)}`;

  return (
    <section
      id="provenance-banner"
      className={"provenance-bar" + (isPlaceholder ? " is-placeholder" : "")}
      aria-label="Benchmark Provenance Status"
    >
      {isPlaceholder ? (
        <>
          <div className="provenance-main">
            <AlertCircle size={18} aria-hidden="true" />
            <strong>Placeholder Telemetry (Pre-GPU Staging)</strong>
            <span>
              Staging fixtures active &mdash; execute{" "}
              <code className="mono" translate="no">
                notebooks/qwen25_3b_qlora_toolforge.ipynb
              </code>{" "}
              on Colab T4 to seal GPU weights.
            </span>
          </div>

          <div className="provenance-meta">
            <a
              className="btn"
              href={COLAB_NOTEBOOK_URL}
              target="_blank"
              rel="noopener noreferrer"
            >
              <ExternalLink size={14} aria-hidden="true" />
              <span>
                Run 1-Click Colab T4 Notebook to Populate Real GPU Weights
              </span>
            </a>

            <button
              type="button"
              id="copy-sha-btn"
              className="sha-pill sha-badge tabular-nums"
              translate="no"
              onClick={handleCopySha}
              aria-label="Copy Held-Out Test Set SHA-256 Digest"
            >
              {copied ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Copy size={14} aria-hidden="true" />
              )}
              <span>{shaButtonLabel}</span>
            </button>
            <span className="sr-only" role="status" aria-live="polite">
              {copied ? "Copied 64-hex SHA-256 digest to clipboard." : ""}
            </span>
          </div>

          <p className="provenance-human-note">
            Interactive preview loaded with {metadata.sample_count} real
            API-calling test prompts &mdash; click any example below to explore,
            no GPU or login needed.
          </p>
        </>
      ) : (
        <>
          <div className="provenance-main">
            <ShieldCheck size={18} aria-hidden="true" />
            <strong>SHA-256 Verified T4 Run</strong>
            <span>
              Greedy decoding (
              <code className="mono" translate="no">
                do_sample=False, T=0.0
              </code>
              ) on <span translate="no">{metadata.gpu_name}</span> (
              <code className="mono" translate="no">
                {metadata.quantization}
              </code>
              ,{" "}
              <span className="tabular-nums">
                {`${metadata.sample_count} samples`}
              </span>
              ).
            </span>
          </div>

          <div className="provenance-meta">
            <span className="sha-pill tabular-nums">
              {`Evaluated: ${formatTimestamp(metadata.evaluated_at)}`}
            </span>

            <button
              type="button"
              id="copy-sha-btn"
              className="sha-pill sha-badge tabular-nums"
              translate="no"
              onClick={handleCopySha}
              aria-label="Copy Held-Out Test Set SHA-256 Digest"
            >
              {copied ? (
                <Check size={14} aria-hidden="true" />
              ) : (
                <Copy size={14} aria-hidden="true" />
              )}
              <span>{shaButtonLabel}</span>
            </button>
            <span className="sr-only" role="status" aria-live="polite">
              {copied ? "Copied 64-hex SHA-256 digest to clipboard." : ""}
            </span>
          </div>

          <p className="provenance-human-note">
            Interactive preview loaded with {metadata.sample_count} real
            API-calling test prompts &mdash; click any example below to explore,
            no GPU or login needed.
          </p>
        </>
      )}
    </section>
  );
}

export default ProvenanceBanner;
