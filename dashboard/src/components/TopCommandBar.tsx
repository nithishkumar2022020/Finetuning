import { Moon, Sun } from "lucide-react";
import type {
  BenchmarkMetadata,
  LoraConfigTelemetry,
  ThemeMode,
} from "../types/schemas";

export interface TopCommandBarProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  bridgeConnected: boolean;
  onOpenLiveDrawer: () => void;
  activeChapter?: string;
  onSelectChapter?: (chapterId: string) => void;
  metadata?: BenchmarkMetadata;
  loraConfig?: LoraConfigTelemetry;
}

const CHAPTER_NAV_ITEMS: ReadonlyArray<{
  id: string;
  label: string;
  href: string;
}> = [
  { id: "welcome", label: "Welcome", href: "#welcome" },
  { id: "before-after", label: "Before & After", href: "#before-after" },
  { id: "scoreboard", label: "Scoreboard", href: "#scoreboard" },
  { id: "forensic-50", label: "50 Prompts", href: "#forensic-50" },
  { id: "scenarios", label: "Scenarios", href: "#scenarios" },
  { id: "training", label: "Training", href: "#training" },
  { id: "try-it", label: "Try It", href: "#try-it" },
];

export function TopCommandBar({
  theme,
  onToggleTheme,
  bridgeConnected,
  onOpenLiveDrawer,
  activeChapter,
  onSelectChapter,
}: TopCommandBarProps) {
  const nextThemeLabel = theme === "dark" ? "Light" : "Dark";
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

            <span className="brand-title">
              <span translate="no">ToolForge</span>
            </span>
          </div>

          <nav aria-label="Page Chapters" className="nav-jump-rail">
            {CHAPTER_NAV_ITEMS.map((item) => {
              const isActive = activeChapter === item.id;
              return (
                <a
                  key={item.id}
                  href={item.href}
                  className={"nav-jump-link" + (isActive ? " is-active" : "")}
                  aria-current={isActive ? "true" : undefined}
                  onClick={() => onSelectChapter?.(item.id)}
                >
                  {item.label}
                </a>
              );
            })}
          </nav>

          <div className="toolbar-actions">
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
              <span>Try Prompt</span>
            </button>
          </div>
        </div>
      </header>
    </>
  );
}

export default TopCommandBar;
