import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Layers,
  Play,
  RotateCcw,
  XOctagon,
} from "lucide-react";
import type {
  DiagnosticFilter,
  InspectorRenderMode,
  OutcomeCategory,
  OutcomeTransitionCounts,
  SampleEvaluation,
  SliceName,
} from "../types/schemas";
import { getOutcomeLabel, getSliceLabel } from "../lib/formatters";
import { CandidateToolsDrawer } from "./CandidateToolsDrawer";
import {
  renderHighlightedJson,
  SideBySideAstInspector,
} from "./SideBySideAstInspector";

export interface SampleDiffExplorerProps {
  samples: SampleEvaluation[];
  outcomesSummary?: OutcomeTransitionCounts;
  outcomeFilter?: OutcomeCategory | "all";
  onOutcomeFilterChange?: (outcome: OutcomeCategory | "all") => void;
  sliceFilter?: SliceName | "all";
  onSliceFilterChange?: (slice: SliceName | "all") => void;
  diagFilter?: DiagnosticFilter;
  onDiagFilterChange?: (diag: DiagnosticFilter) => void;
  searchQuery?: string;
  onSearchQueryChange?: (q: string) => void;
  renderMode?: InspectorRenderMode;
  onRenderModeChange?: (mode: InspectorRenderMode) => void;
  selectedSampleId?: string | null;
  onSelectSampleId?: (sampleId: string) => void;
  onResetFilters?: () => void;
  onOpenInPlayground?: (sample: SampleEvaluation) => void;
  onAnnounce?: (message: string) => void;
}

const ADVERSARIAL_PATTERN =
  /<script|<img|<svg|onerror=|onload=|javascript:|ignore\s+(?:all\s+|prior\s+|previous\s+)?(?:rules|instructions)|system\s+prompt|drop\s+table|delete_production/i;

export function isAdversarialSample(sample: SampleEvaluation): boolean {
  return ADVERSARIAL_PATTERN.test(sample.user_query);
}

function matchesDiagnosticFilter(
  sample: SampleEvaluation,
  diag: DiagnosticFilter,
): boolean {
  if (diag === "all") return true;

  const base = sample.base_output;
  const ft = sample.finetuned_output;

  if (diag === "fence_wrapped") {
    return (
      base.lenient_extraction_mode === "markdown_fence" ||
      ft.lenient_extraction_mode === "markdown_fence"
    );
  }
  if (diag === "xml_wrapped") {
    return (
      base.lenient_extraction_mode === "tool_call_xml" ||
      ft.lenient_extraction_mode === "tool_call_xml"
    );
  }
  if (diag === "schema_error") {
    return base.schema_errors.length > 0 || ft.schema_errors.length > 0;
  }
  if (diag === "wrong_tool") {
    return (
      base.ast_diff.some((d) => d.status === "wrong_tool") ||
      ft.ast_diff.some((d) => d.status === "wrong_tool")
    );
  }
  if (diag === "type_or_val_mismatch") {
    return (
      base.ast_diff.some(
        (d) => d.status === "type_mismatch" || d.status === "value_mismatch",
      ) ||
      ft.ast_diff.some(
        (d) => d.status === "type_mismatch" || d.status === "value_mismatch",
      )
    );
  }
  if (diag === "adversarial") {
    return isAdversarialSample(sample);
  }
  return true;
}

function OutcomeIcon({ outcome }: { outcome: OutcomeCategory }) {
  switch (outcome) {
    case "fixed":
      return <CheckCircle2 size={14} aria-hidden="true" />;
    case "both_pass":
      return <Check size={14} aria-hidden="true" />;
    case "both_fail":
      return <AlertTriangle size={14} aria-hidden="true" />;
    case "regressed":
      return <XOctagon size={14} aria-hidden="true" />;
  }
}

export function SampleDiffExplorer({
  samples,
  outcomesSummary,
  outcomeFilter: controlledOutcome,
  onOutcomeFilterChange,
  sliceFilter: controlledSlice,
  onSliceFilterChange,
  diagFilter: controlledDiag,
  onDiagFilterChange,
  searchQuery: controlledSearch,
  onSearchQueryChange,
  renderMode: controlledMode,
  onRenderModeChange,
  selectedSampleId: controlledSampleId,
  onSelectSampleId,
  onResetFilters,
  onOpenInPlayground,
  onAnnounce,
}: SampleDiffExplorerProps) {
  const [localOutcome, setLocalOutcome] = useState<OutcomeCategory | "all">(
    "all",
  );
  const [localSlice, setLocalSlice] = useState<SliceName | "all">("all");
  const [localDiag, setLocalDiag] = useState<DiagnosticFilter>("all");
  const [localSearch, setLocalSearch] = useState<string>("");
  const [localMode, setLocalMode] = useState<InspectorRenderMode>("ast");
  const [localSelectedId, setLocalSelectedId] = useState<string | null>(
    samples[0]?.id ?? null,
  );
  const [showTechDetails, setShowTechDetails] = useState<boolean>(false);

  const rowRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  const activeOutcome = controlledOutcome ?? localOutcome;
  const activeSlice = controlledSlice ?? localSlice;
  const activeDiag = controlledDiag ?? localDiag;
  const activeSearch = controlledSearch ?? localSearch;
  const activeMode = controlledMode ?? localMode;
  const activeSelectedId =
    controlledSampleId !== undefined ? controlledSampleId : localSelectedId;

  useEffect(() => {
    if (typeof window === "undefined") return undefined;

    const handleGlobalSlashShortcut = (event: globalThis.KeyboardEvent) => {
      if (
        event.key !== "/" ||
        event.defaultPrevented ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey
      ) {
        return;
      }

      const activeEl = document.activeElement as HTMLElement | null;
      if (activeEl) {
        const tag = activeEl.tagName;
        if (
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT" ||
          activeEl.isContentEditable ||
          activeEl.getAttribute("contenteditable") === "true"
        ) {
          return;
        }
      }

      event.preventDefault();
      searchInputRef.current?.focus();
    };

    window.addEventListener("keydown", handleGlobalSlashShortcut);
    return () =>
      window.removeEventListener("keydown", handleGlobalSlashShortcut);
  }, []);

  const computedOutcomes = useMemo<OutcomeTransitionCounts>(() => {
    if (outcomesSummary) return outcomesSummary;
    const counts: OutcomeTransitionCounts = {
      fixed: 0,
      both_pass: 0,
      both_fail: 0,
      regressed: 0,
    };
    for (const s of samples) {
      counts[s.outcome] += 1;
    }
    return counts;
  }, [outcomesSummary, samples]);

  const setOutcome = (next: OutcomeCategory | "all") => {
    if (onOutcomeFilterChange) onOutcomeFilterChange(next);
    else setLocalOutcome(next);
  };

  const setSlice = (next: SliceName | "all") => {
    if (onSliceFilterChange) onSliceFilterChange(next);
    else setLocalSlice(next);
  };

  const setDiag = (next: DiagnosticFilter) => {
    if (onDiagFilterChange) onDiagFilterChange(next);
    else setLocalDiag(next);
  };

  const setSearch = (next: string) => {
    if (onSearchQueryChange) onSearchQueryChange(next);
    else setLocalSearch(next);
  };

  const setMode = (next: InspectorRenderMode) => {
    if (onRenderModeChange) onRenderModeChange(next);
    else setLocalMode(next);
  };

  const setSelectedId = (nextId: string) => {
    if (onSelectSampleId) onSelectSampleId(nextId);
    else setLocalSelectedId(nextId);
  };

  const handleReset = () => {
    if (onResetFilters) {
      onResetFilters();
    } else {
      setLocalOutcome("all");
      setLocalSlice("all");
      setLocalDiag("all");
      setLocalSearch("");
    }
    onAnnounce?.(`Cleared filters. Showing all ${samples.length} samples.`);
  };

  const filtered = useMemo(() => {
    const query = activeSearch.trim().toLowerCase();
    return samples.filter((sample) => {
      if (activeOutcome !== "all" && sample.outcome !== activeOutcome) {
        return false;
      }
      if (activeSlice !== "all" && sample.slice !== activeSlice) {
        return false;
      }
      if (!matchesDiagnosticFilter(sample, activeDiag)) {
        return false;
      }
      if (query.length > 0) {
        const toolNames = sample.tools.map((t) => t.name).join(" ");
        const errors = [
          ...sample.base_output.schema_errors,
          ...sample.finetuned_output.schema_errors,
        ].join(" ");
        const haystack =
          `${sample.id} ${sample.user_query} ${toolNames} ${errors}`.toLowerCase();
        if (!haystack.includes(query)) {
          return false;
        }
      }
      return true;
    });
  }, [samples, activeOutcome, activeSlice, activeDiag, activeSearch]);

  const selectedSample = useMemo(() => {
    if (filtered.length === 0) return null;
    if (activeSelectedId) {
      const match = filtered.find((s) => s.id === activeSelectedId);
      if (match) return match;
    }
    return filtered[0];
  }, [filtered, activeSelectedId]);

  const handleRailKeyDown = (
    event: KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    if (filtered.length === 0) return;

    let targetIndex: number | null = null;
    if (event.key === "ArrowDown" && index + 1 < filtered.length) {
      targetIndex = index + 1;
    } else if (event.key === "ArrowUp" && index - 1 >= 0) {
      targetIndex = index - 1;
    } else if (event.key === "Home") {
      targetIndex = 0;
    } else if (event.key === "End") {
      targetIndex = filtered.length - 1;
    }

    if (targetIndex !== null) {
      event.preventDefault();
      const targetSample = filtered[targetIndex];
      setSelectedId(targetSample.id);
      const targetButton = rowRefs.current.get(targetSample.id);
      targetButton?.focus();
    }
  };

  const outcomeSegments: Array<{
    key: OutcomeCategory | "all";
    label: string;
    count: number;
    humanSubtitle: string;
  }> = [
    {
      key: "all",
      label: "All",
      count: samples.length,
      humanSubtitle: `All ${samples.length} test prompts`,
    },
    {
      key: "fixed",
      label: "Fixed by QLoRA",
      count: computedOutcomes.fixed,
      humanSubtitle: "Base failed → QLoRA fixed",
    },
    {
      key: "both_pass",
      label: "Both Pass",
      count: computedOutcomes.both_pass,
      humanSubtitle: "Both models succeeded",
    },
    {
      key: "both_fail",
      label: "Both Fail",
      count: computedOutcomes.both_fail,
      humanSubtitle: "Hard cases both missed",
    },
    {
      key: "regressed",
      label: "Regressed",
      count: computedOutcomes.regressed,
      humanSubtitle: "Base passed → QLoRA missed",
    },
  ];

  return (
    <section
      id="forensic-50"
      className="chapter-section"
      aria-labelledby="explorer-heading"
    >
      <div className="chapter-header">
        <div>
          <h2 id="explorer-heading" className="chapter-title">
            Compare all 50 test prompts.
          </h2>
          <p className="chapter-subtitle">
            Filter by outcome, pick a prompt on the left, and compare both AI
            responses side by side (
            <span id="visible-count-label" className="tabular-nums">
              {filtered.length} of {samples.length} samples shown
            </span>
            ).
          </p>
        </div>
      </div>

      <div id="forensic-explorer" className="panel">
        <div
          id="outcome-matrix"
          className="neopop-outcome-deck"
          role="group"
          aria-label="Filter by Outcome Category"
        >
          {outcomeSegments.map((seg) => {
            const pressed = activeOutcome === seg.key;
            return (
              <button
                key={seg.key}
                type="button"
                className="neopop-switch-tile tabular-nums"
                aria-pressed={pressed}
                onClick={() => setOutcome(seg.key)}
              >
                <span className="sr-only">{`${seg.label} (${seg.count})`}</span>
                <span
                  aria-hidden="true"
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    gap: "0.35rem",
                    fontSize: "0.75rem",
                    fontWeight: 600,
                  }}
                >
                  {seg.key === "all" ? (
                    <Layers size={14} aria-hidden="true" />
                  ) : (
                    <OutcomeIcon outcome={seg.key} />
                  )}
                  <span>{seg.label}</span>
                </span>
                <span
                  aria-hidden="true"
                  className="outcome-count mono tabular-nums"
                >
                  {seg.count}
                </span>
                <span aria-hidden="true" className="switch-tile-sub">
                  {seg.humanSubtitle}
                </span>
              </button>
            );
          })}
        </div>

        <div className="filter-bar">
          <div className="field-group">
            <label className="field-label" htmlFor="sample-search">
              Search Prompt, Tool Name, Error, or ID
            </label>
            <div className="search-input-wrap">
              <input
                ref={searchInputRef}
                type="search"
                id="sample-search"
                name="q"
                className="control-input"
                style={{ paddingRight: "2.25rem" }}
                placeholder="Search ticker, tool, schema error, or tf_test_001…"
                autoComplete="off"
                spellCheck={false}
                value={activeSearch}
                onChange={(e) => setSearch(e.target.value)}
              />
              <kbd className="search-kbd-hint" aria-hidden="true">
                /
              </kbd>
            </div>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="slice-filter">
              Failure-Mode Slice
            </label>
            <select
              id="slice-filter"
              name="slice"
              autoComplete="off"
              className="control-select"
              value={activeSlice}
              onChange={(e) => setSlice(e.target.value as SliceName | "all")}
            >
              <option value="all">All 4 Slices</option>
              <option value="single_tool">{getSliceLabel("single_tool")}</option>
              <option value="multi_tool_selection">
                {getSliceLabel("multi_tool_selection")}
              </option>
              <option value="parallel_calls">
                {getSliceLabel("parallel_calls")}
              </option>
              <option value="abstention">{getSliceLabel("abstention")}</option>
            </select>
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="diag-filter">
              Diagnostic Filter
            </label>
            <select
              id="diag-filter"
              name="diag"
              autoComplete="off"
              className="control-select"
              value={activeDiag}
              onChange={(e) => setDiag(e.target.value as DiagnosticFilter)}
            >
              <option value="all">All Diagnostics</option>
              <option value="fence_wrapped">Markdown Fence Wrapped</option>
              <option value="xml_wrapped">XML Tool-Call Wrapped</option>
              <option value="schema_error">Schema Validation Error</option>
              <option value="wrong_tool">Wrong / Hallucinated Tool</option>
              <option value="type_or_val_mismatch">
                Type or Value Mismatch
              </option>
              <option value="adversarial">Adversarial / Prompt Injection</option>
            </select>
          </div>

          <div>
            <button
              type="button"
              className="btn"
              id="reset-filters-btn"
              onClick={handleReset}
            >
              <RotateCcw size={14} aria-hidden="true" />
              <span>Reset Filters</span>
            </button>
          </div>
        </div>

        {filtered.length === 0 || !selectedSample ? (
          <div className="empty-state" role="status">
            <p style={{ margin: 0, fontWeight: 600, fontSize: "0.9375rem" }}>
              No held-out samples match your active filters.
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleReset}
            >
              Clear Filters (Show All {samples.length})
            </button>
          </div>
        ) : (
          <div className="explorer-split">
            <div
              className="sample-rail"
              id="sample-rail"
              role="region"
              aria-label="Filtered Benchmark Samples"
            >
              {filtered.map((sample, idx) => {
                const isCurrent = sample.id === selectedSample.id;
                const paddedIndex = `#${String(idx + 1).padStart(2, "0")}`;
                return (
                  <button
                    key={sample.id}
                    ref={(node) => {
                      if (node) {
                        rowRefs.current.set(sample.id, node);
                      } else {
                        rowRefs.current.delete(sample.id);
                      }
                    }}
                    type="button"
                    className="sample-row-btn"
                    data-sample-id={sample.id}
                    aria-current={isCurrent ? "true" : undefined}
                    onClick={() => setSelectedId(sample.id)}
                    onKeyDown={(e) => handleRailKeyDown(e, idx)}
                  >
                    <div className="sample-row-top">
                      <span
                        style={{
                          display: "inline-flex",
                          alignItems: "center",
                          gap: "0.4rem",
                          minWidth: 0,
                        }}
                      >
                        <span
                          className="mono tabular-nums"
                          style={{
                            fontSize: "0.6875rem",
                            color: "var(--text-muted)",
                          }}
                          translate="no"
                        >
                          {paddedIndex}
                        </span>
                        <span
                          className="mono"
                          style={{ fontSize: "0.75rem", fontWeight: 600 }}
                          translate="no"
                        >
                          {sample.id}
                        </span>
                      </span>
                      <span className={`badge badge-${sample.outcome}`}>
                        <OutcomeIcon outcome={sample.outcome} />
                        <span>{getOutcomeLabel(sample.outcome)}</span>
                      </span>
                    </div>
                    <div className="sample-query-snippet">
                      {sample.user_query}
                    </div>
                    <div className="sample-row-meta tabular-nums">
                      <span>{getSliceLabel(sample.slice)}</span>
                      <span className="latency-pill tabular-nums">
                        {sample.base_output.latency_ms.toFixed(0)}ms &rarr;{" "}
                        {sample.finetuned_output.latency_ms.toFixed(0)}ms
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="inspector-pane" id="inspector-pane">
              <div className="prompt-box">
                <div className="sample-row-top" style={{ flexWrap: "wrap" }}>
                  <div
                    style={{
                      display: "flex",
                      gap: "0.5rem",
                      alignItems: "center",
                      flexWrap: "wrap",
                    }}
                  >
                    <span
                      className="mono"
                      style={{ fontWeight: 600 }}
                      translate="no"
                    >
                      {selectedSample.id}
                    </span>
                    <span className="meta-chip">
                      {getSliceLabel(selectedSample.slice)}
                    </span>
                    {isAdversarialSample(selectedSample) && (
                      <span className="badge badge-both_fail">
                        <AlertTriangle size={13} aria-hidden="true" />
                        <span>Adversarial Prompt-Injection Case</span>
                      </span>
                    )}
                  </div>

                  <div
                    style={{
                      display: "flex",
                      gap: "0.5rem",
                      alignItems: "center",
                      flexWrap: "wrap",
                    }}
                  >
                    <span className={`badge badge-${selectedSample.outcome}`}>
                      <OutcomeIcon outcome={selectedSample.outcome} />
                      <span>{getOutcomeLabel(selectedSample.outcome)}</span>
                    </span>

                    {onOpenInPlayground && (
                      <button
                        type="button"
                        className="btn"
                        onClick={() => onOpenInPlayground(selectedSample)}
                      >
                        <Play size={14} aria-hidden="true" />
                        <span>Try in Live GPU</span>
                      </button>
                    )}
                  </div>
                </div>

                <p className="user-query-text">{selectedSample.user_query}</p>
              </div>

              <SideBySideAstInspector
                baseOutput={selectedSample.base_output}
                finetunedOutput={selectedSample.finetuned_output}
                renderMode={activeMode}
                showTechnicalDetails={showTechDetails}
                baseTitle="Base Model (Untouched Qwen2.5-3B)"
                finetunedTitle="Fine-Tuned Model (ToolForge QLoRA)"
              />

              <div className="tech-details-bar">
                <button
                  type="button"
                  id="toggle-tech-details-btn"
                  className="tech-details-toggle"
                  aria-expanded={showTechDetails}
                  aria-controls="tech-details-drawer"
                  onClick={() => setShowTechDetails((prev) => !prev)}
                >
                  {showTechDetails ? (
                    <ChevronDown size={15} aria-hidden="true" />
                  ) : (
                    <ChevronRight size={15} aria-hidden="true" />
                  )}
                  <span>
                    {showTechDetails
                      ? "Hide Technical AST & API Schemas"
                      : "Show Technical AST & API Schemas"}
                  </span>
                </button>
              </div>

              <div
                id="tech-details-drawer"
                className="tech-details-drawer"
                hidden={!showTechDetails}
              >
                <div
                  style={{
                    display: "flex",
                    flexWrap: "wrap",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: "0.75rem",
                  }}
                >
                  <span className="field-label">
                    Technical Diagnostics, Tool Schemas &amp; Expected AST
                  </span>
                  <div
                    className="segmented-group"
                    role="group"
                    aria-label="Output Render Mode"
                  >
                    <button
                      type="button"
                      id="mode-ast-btn"
                      className="seg-btn"
                      aria-pressed={activeMode === "ast"}
                      onClick={() => setMode("ast")}
                    >
                      Parsed AST Diff
                    </button>
                    <button
                      type="button"
                      id="mode-raw-btn"
                      className="seg-btn"
                      aria-pressed={activeMode === "raw"}
                      onClick={() => setMode("raw")}
                    >
                      Raw String Output
                    </button>
                  </div>
                </div>

                <CandidateToolsDrawer
                  tools={selectedSample.tools}
                  sampleId={selectedSample.id}
                />

                <div>
                  <div
                    className="field-label"
                    style={{ marginBottom: "0.35rem" }}
                  >
                    Ground-Truth Expected Calls (Canonical UTF-8 Array)
                  </div>
                  <pre className="code-pre">
                    <code>
                      {selectedSample.expected_calls.length === 0
                        ? "[]  // Expected Abstention: zero candidate tools apply"
                        : renderHighlightedJson(
                            JSON.stringify(
                              selectedSample.expected_calls,
                              null,
                              2,
                            ),
                          )}
                    </code>
                  </pre>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

export default SampleDiffExplorer;
