import { useCallback, useEffect, useState } from "react";
import type {
  BenchmarkReport,
  DiagnosticFilter,
  InspectorRenderMode,
  OutcomeCategory,
  SampleEvaluation,
  SliceName,
  ThemeMode,
  TrainingMetrics,
} from "./types/schemas";
import {
  DEFAULT_URL_STATE,
  readUrlState,
  writeUrlState,
  type WorkbenchUrlState,
} from "./lib/urlState";
import { TopCommandBar } from "./components/TopCommandBar";
import { WelcomeSection } from "./components/WelcomeSection";
import { HeroInteractiveDemo } from "./components/HeroInteractiveDemo";
import { KpiDeltaStrip } from "./components/KpiDeltaStrip";
import { SampleDiffExplorer } from "./components/SampleDiffExplorer";
import { SliceAndOutcomePanel } from "./components/SliceAndOutcomePanel";
import { TrainingDynamicsPanel } from "./components/TrainingDynamicsPanel";
import { TryAndVerifySection } from "./components/TryAndVerifySection";
import { LiveGpuPlaygroundDrawer } from "./components/LiveGpuPlaygroundDrawer";
import {
  WorkbenchErrorBoundary,
  WorkbenchLoadErrorCard,
} from "./components/WorkbenchErrorBoundary";

export interface AppProps {
  initialReport?: BenchmarkReport;
  initialMetrics?: TrainingMetrics;
}

const DARK_THEME_COLOR = "#0A0A0A";
const LIGHT_THEME_COLOR = "#F6F4EE";

const CHAPTER_IDS = [
  "welcome",
  "before-after",
  "scoreboard",
  "forensic-50",
  "scenarios",
  "training",
  "try-it",
] as const;

function getInitialChapter(): string {
  if (typeof window === "undefined") {
    return "welcome";
  }
  const rawHash = window.location.hash.replace(/^#/, "");
  if (CHAPTER_IDS.includes(rawHash as (typeof CHAPTER_IDS)[number])) {
    return rawHash;
  }
  return "welcome";
}

function getInitialTheme(): ThemeMode {
  if (typeof window === "undefined") {
    return "dark";
  }
  try {
    const stored = window.localStorage.getItem("toolforge-theme");
    if (stored === "light" || stored === "dark") {
      return stored;
    }
  } catch {
    // Ignore storage access failures in restricted environments
  }

  if (typeof document !== "undefined") {
    const attr = document.documentElement.getAttribute("data-theme");
    if (attr === "light" || attr === "dark") {
      return attr;
    }
  }

  if (
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-color-scheme: light)").matches
  ) {
    return "light";
  }
  return "dark";
}

function validateArtifacts(
  report: unknown,
  metrics: unknown,
): { report: BenchmarkReport; metrics: TrainingMetrics } {
  if (typeof report !== "object" || report === null) {
    throw new Error(
      "Invalid benchmark_report.json payload. Run `make sync-data` to refresh dashboard/public/data/.",
    );
  }
  if (typeof metrics !== "object" || metrics === null) {
    throw new Error(
      "Invalid training_metrics.json payload. Run `make sync-data` to refresh dashboard/public/data/.",
    );
  }

  const typedReport = report as BenchmarkReport;
  const typedMetrics = metrics as TrainingMetrics;

  if (
    !typedReport.metadata ||
    !typedReport.summary ||
    !typedReport.by_slice ||
    !Array.isArray(typedReport.samples) ||
    typedReport.samples.length === 0
  ) {
    throw new Error(
      "Schema violation in benchmark_report.json (expected non-empty samples[] and summary aggregates). Run `make sync-data`.",
    );
  }

  if (
    !typedMetrics.lora_config ||
    !Array.isArray(typedMetrics.train_steps)
  ) {
    throw new Error(
      "Schema violation in training_metrics.json (expected train_steps[] and lora_config). Run `make sync-data`.",
    );
  }

  return { report: typedReport, metrics: typedMetrics };
}

async function fetchJsonArtifact(
  url: string,
  signal: AbortSignal,
): Promise<unknown> {
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(
      `Failed to fetch ${url} (HTTP ${response.status}). Run \`make sync-data\` to copy verified artifacts into dashboard/public/data/.`,
    );
  }
  try {
    return await response.json();
  } catch {
    throw new Error(
      `Malformed JSON in ${url}. Run \`make sync-data\` to regenerate dashboard staging artifacts.`,
    );
  }
}

export function App({ initialReport, initialMetrics }: AppProps) {
  const hasInitialProps =
    initialReport !== undefined && initialMetrics !== undefined;

  const [report, setReport] = useState<BenchmarkReport | null>(() =>
    hasInitialProps ? initialReport : null,
  );
  const [metrics, setMetrics] = useState<TrainingMetrics | null>(() =>
    hasInitialProps ? initialMetrics : null,
  );
  const [loadError, setLoadError] = useState<string | null>(() => {
    if (!hasInitialProps) return null;
    try {
      validateArtifacts(initialReport, initialMetrics);
      return null;
    } catch (err) {
      return err instanceof Error ? err.message : String(err);
    }
  });
  const [isLoading, setIsLoading] = useState<boolean>(!hasInitialProps);
  const [reloadNonce, setReloadNonce] = useState<number>(0);

  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme);
  const [activeChapter, setActiveChapter] =
    useState<string>(getInitialChapter);
  const [urlState, setUrlState] = useState<WorkbenchUrlState>(() =>
    readUrlState(),
  );
  const [announcement, setAnnouncement] = useState<string>("");
  const [isLiveDrawerOpen, setIsLiveDrawerOpen] = useState<boolean>(false);
  const [bridgeConnected, setBridgeConnected] = useState<boolean>(false);
  const [playgroundSample, setPlaygroundSample] =
    useState<SampleEvaluation | null>(null);

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.setAttribute("data-theme", theme);
      const metaTheme = document.querySelector('meta[name="theme-color"]');
      if (metaTheme) {
        metaTheme.setAttribute(
          "content",
          theme === "dark" ? DARK_THEME_COLOR : LIGHT_THEME_COLOR,
        );
      }
    }
    if (typeof window !== "undefined") {
      try {
        window.localStorage.setItem("toolforge-theme", theme);
      } catch {
        // Ignore storage write errors
      }
    }
  }, [theme]);

  useEffect(() => {
    writeUrlState(urlState);
  }, [urlState]);

  useEffect(() => {
    if (typeof window === "undefined") return undefined;
    const onPopState = () => {
      setUrlState(readUrlState());
    };
    const onHashChange = () => {
      const rawHash = window.location.hash.replace(/^#/, "");
      if (CHAPTER_IDS.includes(rawHash as (typeof CHAPTER_IDS)[number])) {
        setActiveChapter(rawHash);
      }
    };
    window.addEventListener("popstate", onPopState);
    window.addEventListener("hashchange", onHashChange);
    return () => {
      window.removeEventListener("popstate", onPopState);
      window.removeEventListener("hashchange", onHashChange);
    };
  }, []);

  useEffect(() => {
    if (isLoading || loadError || !report || !metrics) return undefined;
    if (
      typeof window === "undefined" ||
      typeof document === "undefined" ||
      typeof window.IntersectionObserver !== "function"
    ) {
      return undefined;
    }

    const observer = new window.IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        const topEntry = visible[0];
        if (topEntry?.target.id) {
          setActiveChapter(topEntry.target.id);
        }
      },
      {
        rootMargin: "-20% 0px -55% 0px",
        threshold: [0, 0.25, 0.5],
      },
    );

    for (const id of CHAPTER_IDS) {
      const el = document.getElementById(id);
      if (el) {
        observer.observe(el);
      }
    }

    return () => observer.disconnect();
  }, [isLoading, loadError, report, metrics]);

  useEffect(() => {
    if (initialReport !== undefined && initialMetrics !== undefined) {
      try {
        const validated = validateArtifacts(initialReport, initialMetrics);
        setReport(validated.report);
        setMetrics(validated.metrics);
        setLoadError(null);
      } catch (err) {
        setReport(null);
        setMetrics(null);
        setLoadError(err instanceof Error ? err.message : String(err));
      }
      setIsLoading(false);
      return undefined;
    }

    const controller = new AbortController();
    setIsLoading(true);
    setLoadError(null);

    Promise.all([
      fetchJsonArtifact("/data/benchmark_report.json", controller.signal),
      fetchJsonArtifact("/data/training_metrics.json", controller.signal),
    ])
      .then(([rawReport, rawMetrics]) => {
        if (controller.signal.aborted) return;
        const validated = validateArtifacts(rawReport, rawMetrics);
        setReport(validated.report);
        setMetrics(validated.metrics);
        setIsLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        setReport(null);
        setMetrics(null);
        setLoadError(
          err instanceof Error
            ? err.message
            : "Failed to load ToolForge telemetry. Run `make sync-data`.",
        );
        setIsLoading(false);
      });

    return () => controller.abort();
  }, [initialReport, initialMetrics, reloadNonce]);

  const handleToggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next: ThemeMode = prev === "dark" ? "light" : "dark";
      setAnnouncement(`Switched to ${next} theme.`);
      return next;
    });
  }, []);

  const handleSelectOutcome = useCallback(
    (outcome: OutcomeCategory | "all") => {
      setUrlState((prev) => ({ ...prev, outcome }));
      setAnnouncement(
        outcome === "all"
          ? "Showing all sample outcome categories."
          : `Filtered explorer to ${outcome} samples.`,
      );
    },
    [],
  );

  const handleSliceChange = useCallback((slice: SliceName | "all") => {
    setUrlState((prev) => ({ ...prev, slice }));
  }, []);

  const handleDiagChange = useCallback((diag: DiagnosticFilter) => {
    setUrlState((prev) => ({ ...prev, diag }));
  }, []);

  const handleSearchChange = useCallback((q: string) => {
    setUrlState((prev) => ({ ...prev, q }));
  }, []);

  const handleRenderModeChange = useCallback((mode: InspectorRenderMode) => {
    setUrlState((prev) => ({ ...prev, mode }));
  }, []);

  const handleSelectSampleId = useCallback((sample: string) => {
    setUrlState((prev) => ({ ...prev, sample }));
  }, []);

  const handleResetFilters = useCallback(() => {
    setUrlState((prev) => ({
      ...DEFAULT_URL_STATE,
      mode: prev.mode,
      sample: prev.sample,
    }));
  }, []);

  const handleOpenSampleInPlayground = useCallback(
    (sample: SampleEvaluation) => {
      setPlaygroundSample(sample);
      setIsLiveDrawerOpen(true);
    },
    [],
  );

  const handleRetryLoad = useCallback(() => {
    setReloadNonce((prev) => prev + 1);
  }, []);

  const handleStartExploring = useCallback(() => {
    setActiveChapter("before-after");
    setAnnouncement("Scrolled to Before vs. After comparison.");
    if (typeof document !== "undefined") {
      document
        .getElementById("before-after")
        ?.scrollIntoView?.({ behavior: "smooth", block: "start" });
    }
  }, []);

  const handleExploreFixedExamples = useCallback(() => {
    if (!report || report.samples.length === 0) return;
    const preferredSample =
      report.samples.find((s) => s.id === "tf_test_024") ??
      report.samples.find((s) => s.outcome === "fixed") ??
      report.samples[0];
    if (!preferredSample) return;

    const targetOutcome: OutcomeCategory | "all" =
      preferredSample.outcome === "fixed" ? "fixed" : "all";

    setUrlState((prev) => ({
      ...DEFAULT_URL_STATE,
      mode: prev.mode,
      outcome: targetOutcome,
      sample: preferredSample.id,
    }));
    setActiveChapter("forensic-50");
    setAnnouncement(
      `Jumped to 50 test prompts, inspecting ${preferredSample.id}.`,
    );
    if (typeof document !== "undefined") {
      document
        .getElementById("forensic-50")
        ?.scrollIntoView?.({ behavior: "smooth", block: "start" });
    }
  }, [report]);

  const handleInspectSampleFromHero = useCallback(
    (sample: SampleEvaluation) => {
      const targetOutcome: OutcomeCategory | "all" =
        sample.outcome === "fixed" ? "fixed" : "all";
      setUrlState((prev) => ({
        ...DEFAULT_URL_STATE,
        mode: prev.mode,
        outcome: targetOutcome,
        slice: "all",
        diag: "all",
        q: "",
        sample: sample.id,
      }));
      setActiveChapter("forensic-50");
      setAnnouncement(
        `Inspecting sample ${sample.id} in the 50-Prompt Explorer.`,
      );
      if (typeof document !== "undefined") {
        document
          .getElementById("forensic-50")
          ?.scrollIntoView?.({ behavior: "smooth", block: "start" });
      }
    },
    [],
  );

  return (
    <WorkbenchErrorBoundary>
      <div
        id="live-announcer"
        className="sr-only"
        role="status"
        aria-live="polite"
      >
        {announcement}
      </div>

      {report && metrics && !loadError && (
        <TopCommandBar
          metadata={report.metadata}
          loraConfig={metrics.lora_config}
          theme={theme}
          onToggleTheme={handleToggleTheme}
          bridgeConnected={bridgeConnected}
          onOpenLiveDrawer={() => setIsLiveDrawerOpen(true)}
          activeChapter={activeChapter}
          onSelectChapter={setActiveChapter}
        />
      )}

      <main id="main-workbench" className="workbench-main">
        {isLoading ? (
          <div
            role="status"
            aria-live="polite"
            style={{
              display: "flex",
              flexDirection: "column",
              gap: "1rem",
              paddingTop: "2rem",
            }}
          >
            <span className="sr-only">
              Loading ToolForge benchmark telemetry…
            </span>
            <div
              className="panel"
              style={{ minHeight: "56px", justifyContent: "center" }}
            >
              <span
                className="mono"
                style={{ fontSize: "0.8125rem", color: "var(--text-muted)" }}
              >
                Loading verified benchmark_report.json &amp;
                training_metrics.json…
              </span>
            </div>
            <div
              className="panel"
              style={{ minHeight: "180px" }}
              aria-hidden="true"
            />
            <div
              className="panel"
              style={{ minHeight: "340px" }}
              aria-hidden="true"
            />
            <div
              className="panel"
              style={{ minHeight: "560px" }}
              aria-hidden="true"
            />
          </div>
        ) : loadError || !report || !metrics ? (
          <WorkbenchLoadErrorCard
            error={
              loadError ??
              "Telemetry artifacts unavailable. Run `make sync-data` to populate dashboard/public/data/."
            }
            onRetry={handleRetryLoad}
          />
        ) : (
          <>
            <WelcomeSection
              summary={report.summary}
              onStartExploring={handleStartExploring}
              onJumpToPrompts={handleExploreFixedExamples}
            />

            <HeroInteractiveDemo
              samples={report.samples}
              summary={report.summary}
              loraConfig={metrics.lora_config}
              onInspectSample={handleInspectSampleFromHero}
            />

            <KpiDeltaStrip summary={report.summary} metrics={metrics} />

            <SampleDiffExplorer
              samples={report.samples}
              outcomesSummary={report.summary.outcomes}
              outcomeFilter={urlState.outcome}
              onOutcomeFilterChange={handleSelectOutcome}
              sliceFilter={urlState.slice}
              onSliceFilterChange={handleSliceChange}
              diagFilter={urlState.diag}
              onDiagFilterChange={handleDiagChange}
              searchQuery={urlState.q}
              onSearchQueryChange={handleSearchChange}
              renderMode={urlState.mode}
              onRenderModeChange={handleRenderModeChange}
              selectedSampleId={urlState.sample}
              onSelectSampleId={handleSelectSampleId}
              onResetFilters={handleResetFilters}
              onOpenInPlayground={handleOpenSampleInPlayground}
              onAnnounce={setAnnouncement}
            />

            <SliceAndOutcomePanel
              bySlice={report.by_slice}
              outcomes={report.summary.outcomes}
              totalSamples={report.samples.length}
              activeOutcome={urlState.outcome}
              onSelectOutcome={handleSelectOutcome}
            />

            <TrainingDynamicsPanel metrics={metrics} />

            <TryAndVerifySection
              metadata={report.metadata}
              metrics={metrics}
              onOpenLiveDrawer={() => setIsLiveDrawerOpen(true)}
            />
          </>
        )}
      </main>

      {report && !loadError && (
        <LiveGpuPlaygroundDrawer
          isOpen={isLiveDrawerOpen}
          onClose={() => setIsLiveDrawerOpen(false)}
          samples={report.samples}
          initialSample={playgroundSample}
          onConnectionChange={setBridgeConnected}
          onAnnounce={setAnnouncement}
        />
      )}
    </WorkbenchErrorBoundary>
  );
}

export default App;
