import { ExternalLink, Moon, Play, Sun } from "lucide-react";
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
  const nextThemeLabel = theme === "dark" ? "Alabaster" : "Obsidian";
  const nextThemeAria =
    theme === "dark"
      ? "Switch to Alabaster Light Theme"
      : "Switch to Obsidian Dark Theme";

  return (
    <>
      <a href="#main-workbench" className="skip-link">
        Skip to Main Workbench
      </a>

      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand-group">
            <span className="brand-crest" aria-hidden="true">
              <svg
                width="19"
                height="19"
                viewBox="0 0 24 24"
                fill="none"
                xmlns="http://www.w3.org/2000/svg"
                aria-hidden="true"
              >
                <path
                  d="M4 6.5L12 3L20 6.5V11.5L12 15L4 11.5V6.5Z"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinejoin="miter"
                />
                <path
                  d="M4 12.5L12 16L20 12.5"
                  stroke="var(--accent-qlora)"
                  strokeWidth="1.75"
                  strokeLinejoin="miter"
                />
                <path
                  d="M4 16.75L12 20.25L20 16.75"
                  stroke="currentColor"
                  strokeWidth="1.75"
                  strokeLinejoin="miter"
                />
                <path
                  d="M12 8.25V15"
                  stroke="currentColor"
                  strokeWidth="1.5"
                />
              </svg>
            </span>

            <div>
              <span className="brand-title">
                <span translate="no">ToolForge</span>
              </span>
              <div className="brand-sub">
                <span className="mono tabular-nums" translate="no">
                  {metadata.base_model}
                </span>
                <span aria-hidden="true">&middot;</span>
                <span className="mono tabular-nums" translate="no">
                  {`4-bit nf4 QLoRA (r=${loraConfig.r}, \u03b1=${loraConfig.lora_alpha})`}
                </span>
              </div>
            </div>
          </div>

          <nav aria-label="Workbench Sections" className="nav-jump-rail">
            <a href="#hero-overview" className="nav-jump-link">
              Overview
            </a>
            <a href="#convergence-deck" className="nav-jump-link">
              Convergence
            </a>
            <a href="#forensic-50" className="nav-jump-link">
              Forensic 50
            </a>
            <button
              type="button"
              className="border-0 bg-transparent nav-jump-link"
              onClick={onOpenLiveDrawer}
            >
              GPU Bridge
            </button>
          </nav>

          <div className="toolbar-actions">
            <a
              className="btn"
              href={COLAB_NOTEBOOK_URL}
              target="_blank"
              rel="noopener noreferrer"
            >
              <Play size={14} aria-hidden="true" />
              <span>Open in Colab</span>
            </a>

            <a
              className="btn"
              href={hfRepoUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              <ExternalLink size={14} aria-hidden="true" />
              <span>HF Adapter</span>
            </a>

            <button
              type="button"
              className="btn"
              id="theme-toggle-btn"
              onClick={onToggleTheme}
              aria-label={nextThemeAria}
            >
              {theme === "dark" ? (
                <Sun size={15} aria-hidden="true" />
              ) : (
                <Moon size={15} aria-hidden="true" />
              )}
              <span>{nextThemeLabel}</span>
            </button>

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
                className={"status-dot" + (bridgeConnected ? " online" : "")}
                aria-hidden="true"
              />
              <span>Live GPU Playground</span>
            </button>
          </div>
        </div>
      </header>
    </>
  );
}

export default TopCommandBar;
