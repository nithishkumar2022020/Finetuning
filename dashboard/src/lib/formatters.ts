import type { OutcomeCategory, SliceName } from "../types/schemas";

const INT_FORMATTER = new Intl.NumberFormat("en-US", {
  maximumFractionDigits: 0,
});

const VRAM_FORMATTER = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const UTC_TIMESTAMP_FORMATTER = new Intl.DateTimeFormat("en-US", {
  year: "numeric",
  month: "short",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
  timeZone: "UTC",
});

const OUTCOME_LABELS: Record<OutcomeCategory, string> = {
  fixed: "Fixed by QLoRA",
  both_pass: "Both Pass",
  both_fail: "Both Fail",
  regressed: "Regressed",
};

const SLICE_LABELS: Record<SliceName, string> = {
  single_tool: "Single Tool",
  multi_tool_selection: "Multi-Tool Selection",
  parallel_calls: "Parallel Calls",
  abstention: "Abstention",
};

export function formatPct(
  val: number | null | undefined,
  digits = 1,
): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "N/A (0 expected args)";
  }
  return `${val.toFixed(digits)}%`;
}

export function formatSignedDeltaPp(
  val: number | null | undefined,
  digits = 1,
): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "N/A";
  }
  const clean = Math.abs(val) < 1e-9 ? 0 : val;
  const prefix = clean > 0 ? "+" : "";
  return `${prefix}${clean.toFixed(digits)} pp`;
}

export function formatInt(val: number): string {
  if (!Number.isFinite(val)) {
    return "0";
  }
  return INT_FORMATTER.format(Math.round(val));
}

export function formatMs(val: number, digits = 1): string {
  if (!Number.isFinite(val)) {
    return "N/A";
  }
  return `${val.toFixed(digits)} ms`;
}

export function formatSignedMs(val: number, digits = 1): string {
  if (!Number.isFinite(val)) {
    return "N/A";
  }
  const clean = Math.abs(val) < 1e-9 ? 0 : val;
  const prefix = clean > 0 ? "+" : "";
  return `${prefix}${clean.toFixed(digits)} ms`;
}

export function formatVramMb(val: number): string {
  if (!Number.isFinite(val)) {
    return "N/A";
  }
  return `${VRAM_FORMATTER.format(val)} MiB`;
}

export function formatSignedVramMb(val: number): string {
  if (!Number.isFinite(val)) {
    return "N/A";
  }
  const clean = Math.abs(val) < 1e-9 ? 0 : val;
  const sign = clean > 0 ? "+" : clean < 0 ? "-" : "";
  return `${sign}${VRAM_FORMATTER.format(Math.abs(clean))} MiB`;
}

export function formatWallTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) {
    return "0s";
  }
  const total = Math.round(sec);
  if (total < 60) {
    return `${total}s`;
  }
  if (total < 3600) {
    const mins = Math.floor(total / 60);
    const secs = total % 60;
    return `${mins}m ${String(secs).padStart(2, "0")}s`;
  }
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  return `${hours}h ${String(mins).padStart(2, "0")}m ${String(secs).padStart(2, "0")}s`;
}

export function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso;
  }
  return `${UTC_TIMESTAMP_FORMATTER.format(parsed)} UTC`;
}

export function truncateSha256(sha: string): string {
  const trimmed = sha.trim();
  if (trimmed.length <= 18) {
    return trimmed;
  }
  return `${trimmed.slice(0, 12)}…${trimmed.slice(-4)}`;
}

export function formatSliceArgF1(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "N/A (0 expected args)";
  }
  return `${val.toFixed(1)}%`;
}

export function formatSampleArgF1(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return "N/A (custom prompt)";
  }
  return `${val.toFixed(1)}%`;
}

export function getOutcomeLabel(outcome: OutcomeCategory): string {
  return OUTCOME_LABELS[outcome];
}

export function getSliceLabel(slice: SliceName): string {
  return SLICE_LABELS[slice];
}
