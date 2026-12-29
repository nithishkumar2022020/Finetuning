import { Activity, ExternalLink, Moon, Play, Sun } from "lucide-react";
import { formatInt } from "../lib/formatters";
import type {
  BenchmarkMetadata,
  LoraConfigTelemetry,
  ThemeMode,
} from "../types/schemas";

export interface TopCommandBarProps {
  metadata: BenchmarkMetadata;
  loraConfig: LoraConfigTelemetry;
  theme: ThemeMode;
  onToggleTheme: () => void;
  bridgeConnected: boolean;
  onOpenLiveDrawer: () => void;
}

const COLAB_NOTEBOOK_URL =
  "https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb";

export function TopCommandBar({
  metadata,
  loraConfig,
  theme,
  onToggleTheme,
  bridgeConnected,
  onOpenLiveDrawer,
}: TopCommandBarProps) {
  const hfRepoUrl = `https://huggingface.co/${metadata.adapter_repo}`;
  const nextThemeLabel = theme === "dark" ? "Light Mode" : "Dark Mode";
  const nextThemeAria =
    theme === "dark" ? "Switch to Light Theme" : "Switch to Dark Theme";

  return (
    <>
      <a href="#main-workbench" className="skip-link">
        Skip to Main Workbench
      </a>

      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <span className="brand-mark" aria-hidden="true">
              <Activity size={18} aria-hidden="true" />
            </span>
            <div>
              <h1 className="brand-title">
                <span translate="no">ToolForge</span> Evaluation Workbench
              </h1>
              <div className="brand-sub">
                <span className="mono tabular-nums" translate="no">
                  {metadata.base_model}
                </span>
                <span aria-hidden="true">&middot;</span>
                <span className="mono tabular-nums" translate="no">
                  {`4-bit nf4 QLoRA (r=${loraConfig.r}, \u03b1=${loraConfig.lora_alpha})`}
                </span>
                <span aria-hidden="true">&middot;</span>
                <span className="tabular-nums">
                  {`${formatInt(metadata.sample_count)} Held-Out Stratified Samples`}
                </span>
              </div>
            </div>
          </div>

          <div className="toolbar-actions">
            <a
              className="btn"
              href={COLAB_NOTEBOOK_URL}
              target="_blank"
              rel="noopener noreferrer"
            >
              <Play size={15} aria-hidden="true" />
              <span>Open in Colab</span>
            </a>

            <a
              className="btn"
              href={hfRepoUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              <ExternalLink size={15} aria-hidden="true" />
              <span>HF Adapter Repo</span>
            </a>

            <button
              type="button"
              className="btn btn-primary"
              id="open-live-drawer-btn"
              onClick={onOpenLiveDrawer}
              aria-haspopup="dialog"
              aria-controls="live-gpu-drawer"
            >
              <span
                id="bridge-dot"
                className={`status-dot${bridgeConnected ? " online" : ""}`}
                aria-hidden="true"
              />
              <span>Live GPU Playground</span>
            </button>

            <button
              type="button"
              className="btn"
              id="theme-toggle-btn"
              onClick={onToggleTheme}
              aria-label={nextThemeAria}
            >
              {theme === "dark" ? (
                <Sun size={16} aria-hidden="true" />
              ) : (
                <Moon size={16} aria-hidden="true" />
              )}
              <span>{nextThemeLabel}</span>
            </button>
          </div>
        </div>
      </header>
    </>
  );
}

export default TopCommandBar;
