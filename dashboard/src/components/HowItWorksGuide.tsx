export interface HowItWorksGuideProps {
  onExploreExamples: () => void;
  onOpenLiveDrawer: () => void;
}

const COLAB_NOTEBOOK_URL =
  "https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb";

export function HowItWorksGuide({
  onExploreExamples,
  onOpenLiveDrawer,
}: HowItWorksGuideProps) {
  return (
    <section
      id="how-it-works"
      className="how-it-works-section"
      aria-labelledby="how-it-works-heading"
    >
      <div className="section-head-row">
        <div>
          <h2 id="how-it-works-heading" className="section-display-title">
            How to use ToolForge in 3 steps.
          </h2>
          <p className="section-display-note">
            Start with Step 1 right in this browser &mdash; Steps 2 and 3 are
            optional if you want to train or run custom GPU prompts yourself.
          </p>
        </div>
      </div>

      <div className="how-it-works-grid">
        <article className="how-step-card">
          <div>
            <div className="how-step-header">
              <span className="how-step-num">Step 1</span>
              <span className="how-step-tag">Instant, No Setup</span>
            </div>
            <h3 className="how-step-title">Compare 50 Pre-Run Prompts</h3>
            <p className="how-step-desc">
              Pick any of the 50 real test cases right on this page. Filter by
              what fine-tuning fixed, see the exact candidate APIs given to the
              AI, and inspect every argument side by side.
            </p>
          </div>
          <div>
            <button
              type="button"
              id="guide-jump-examples-btn"
              className="btn btn-primary"
              onClick={onExploreExamples}
            >
              Jump to 50 Examples &darr;
            </button>
          </div>
        </article>

        <article className="how-step-card step-secondary">
          <div>
            <div className="how-step-header">
              <span className="how-step-num">Step 2</span>
              <span className="how-step-tag">~20 min on Google Colab</span>
            </div>
            <h3 className="how-step-title">Train Your Own Model for Free</h3>
            <p className="how-step-desc">
              Want to run the fine-tuning pipeline yourself? Open our 12-cell
              notebook on a free Colab Tesla T4 GPU &mdash; it streams 2,700
              real examples, trains the 57 MB QLoRA adapter, and exports fresh
              results.
            </p>
          </div>
          <div>
            <a
              className="btn"
              href={COLAB_NOTEBOOK_URL}
              target="_blank"
              rel="noopener noreferrer"
            >
              Open Free Colab Notebook &#8599;
            </a>
          </div>
        </article>

        <article className="how-step-card step-tertiary">
          <div>
            <div className="how-step-header">
              <span className="how-step-num">Step 3</span>
              <span className="how-step-tag">Optional Live GPU</span>
            </div>
            <h3 className="how-step-title">Test Your Own Custom Prompts</h3>
            <p className="how-step-desc">
              Because this site is hosted 100% free as static files, custom live
              generation connects to your own Colab GPU session via a 1-command
              Cloudflare tunnel.
            </p>
          </div>
          <div>
            <button
              type="button"
              id="guide-open-drawer-btn"
              className="btn"
              onClick={onOpenLiveDrawer}
            >
              Open Live GPU Guide
            </button>
          </div>
        </article>
      </div>
    </section>
  );
}

export default HowItWorksGuide;
