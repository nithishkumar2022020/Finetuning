import type {
  DiagnosticFilter,
  InspectorRenderMode,
  OutcomeCategory,
  SliceName,
} from "../types/schemas";

export interface WorkbenchUrlState {
  outcome: OutcomeCategory | "all";
  slice: SliceName | "all";
  diag: DiagnosticFilter;
  mode: InspectorRenderMode;
  q: string;
  sample: string | null;
}

export const DEFAULT_URL_STATE: WorkbenchUrlState = {
  outcome: "all",
  slice: "all",
  diag: "all",
  mode: "ast",
  q: "",
  sample: null,
};

const VALID_OUTCOMES = new Set<OutcomeCategory | "all">([
  "all",
  "fixed",
  "both_pass",
  "both_fail",
  "regressed",
]);

const VALID_SLICES = new Set<SliceName | "all">([
  "all",
  "single_tool",
  "multi_tool_selection",
  "parallel_calls",
  "abstention",
]);

const VALID_DIAGS = new Set<DiagnosticFilter>([
  "all",
  "fence_wrapped",
  "xml_wrapped",
  "schema_error",
  "wrong_tool",
  "type_or_val_mismatch",
  "adversarial",
]);

const VALID_MODES = new Set<InspectorRenderMode>(["ast", "raw"]);

export function readUrlState(search?: string): WorkbenchUrlState {
  const rawSearch =
    search !== undefined
      ? search
      : typeof window !== "undefined"
        ? window.location.search
        : "";

  const params = new URLSearchParams(rawSearch);

  const rawOutcome = params.get("outcome");
  const outcome: OutcomeCategory | "all" =
    rawOutcome !== null &&
    VALID_OUTCOMES.has(rawOutcome as OutcomeCategory | "all")
      ? (rawOutcome as OutcomeCategory | "all")
      : DEFAULT_URL_STATE.outcome;

  const rawSlice = params.get("slice");
  const slice: SliceName | "all" =
    rawSlice !== null && VALID_SLICES.has(rawSlice as SliceName | "all")
      ? (rawSlice as SliceName | "all")
      : DEFAULT_URL_STATE.slice;

  const rawDiag = params.get("diag");
  const diag: DiagnosticFilter =
    rawDiag !== null && VALID_DIAGS.has(rawDiag as DiagnosticFilter)
      ? (rawDiag as DiagnosticFilter)
      : DEFAULT_URL_STATE.diag;

  const rawMode = params.get("mode");
  const mode: InspectorRenderMode =
    rawMode !== null && VALID_MODES.has(rawMode as InspectorRenderMode)
      ? (rawMode as InspectorRenderMode)
      : DEFAULT_URL_STATE.mode;

  const q = params.get("q") ?? DEFAULT_URL_STATE.q;
  const rawSample = params.get("sample");
  const sample =
    rawSample !== null && rawSample.trim().length > 0
      ? rawSample.trim()
      : null;

  return {
    outcome,
    slice,
    diag,
    mode,
    q,
    sample,
  };
}

export function writeUrlState(state: WorkbenchUrlState): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    const params = new URLSearchParams(window.location.search);

    if (state.outcome !== "all") {
      params.set("outcome", state.outcome);
    } else {
      params.delete("outcome");
    }

    if (state.slice !== "all") {
      params.set("slice", state.slice);
    } else {
      params.delete("slice");
    }

    if (state.diag !== "all") {
      params.set("diag", state.diag);
    } else {
      params.delete("diag");
    }

    if (state.mode !== "ast") {
      params.set("mode", state.mode);
    } else {
      params.delete("mode");
    }

    const trimmedQuery = state.q.trim();
    if (trimmedQuery.length > 0) {
      params.set("q", trimmedQuery);
    } else {
      params.delete("q");
    }

    if (state.sample !== null && state.sample.trim().length > 0) {
      params.set("sample", state.sample.trim());
    } else {
      params.delete("sample");
    }

    const qs = params.toString();
    const nextUrl = `${window.location.pathname}${qs ? `?${qs}` : ""}${window.location.hash}`;
    window.history.replaceState(null, "", nextUrl);
  } catch {
    // Ignore SecurityError in sandboxed or non-HTTP history environments
  }
}
