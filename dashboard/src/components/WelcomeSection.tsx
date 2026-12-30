import { formatPct } from "../lib/formatters";
import type { BenchmarkReport } from "../types/schemas";

export interface WelcomeSectionProps {
  summary: BenchmarkReport["summary"];
  onStartExploring: () => void;
  onJumpToPrompts: () => void;
}

const WELCOME_STEPS: ReadonlyArray<{
  num: string;
  title: string;
  description: string;
}> = [
  {
    num: "01",
    title: "See Before vs. After",
    description:
      "Compare four real API mistakes the base AI made and how fine-tuning fixed them.",
  },
  {
    num: "02",
    title: "Browse All 50 Prompts",
    description:
      "Pick any test prompt to inspect both AI responses in plain English (with optional technical AST details).",
  },
  {
    num: "03",
    title: "Train or Test Your Own",
    description:
      "Run the free 20-minute Google Colab notebook yourself or connect a live GPU prompt.",
  },
];

export function WelcomeSection({
  summary,
  onStartExploring,
  onJumpToPrompts,
}: WelcomeSectionProps) {
  return (
    <section
      id="welcome"
      className="welcome-stage"
      aria-labelledby="welcome-heading"
    >
      <div className="welcome-inner">
        <div>
          <h1 id="welcome-heading" className="welcome-headline">
            Small AI models break APIs. ToolForge fixes that.
          </h1>
          <p className="welcome-lead">
            Out-of-the-box 3B open-source models wrap JSON in chatty text,
            invent fake parameters, or call the wrong tool. We fine-tuned
            Qwen2.5-3B on a free GPU so valid API calls jump from{" "}
            {formatPct(summary.base.schema_valid_pct, 0)} to{" "}
            {formatPct(summary.finetuned.schema_valid_pct, 0)} &mdash; explore
            every result below in three simple steps.
          </p>
        </div>

        <h2 className="sr-only">Three steps to explore</h2>

        <div className="welcome-steps-grid">
          {WELCOME_STEPS.map((step) => (
            <article key={step.num} className="welcome-step-card">
              <span className="welcome-step-num">{step.num}</span>
              <h3 className="welcome-step-title">{step.title}</h3>
              <p className="welcome-step-desc">{step.description}</p>
            </article>
          ))}
        </div>

        <div className="welcome-actions">
          <button
            type="button"
            id="welcome-start-btn"
            className="btn btn-primary"
            onClick={onStartExploring}
          >
            Start Exploring &darr;
          </button>
          <button
            type="button"
            id="welcome-jump-prompts-btn"
            className="welcome-secondary-link"
            onClick={onJumpToPrompts}
          >
            Jump straight to all 50 prompts &darr;
          </button>
        </div>
      </div>
    </section>
  );
}

export default WelcomeSection;
