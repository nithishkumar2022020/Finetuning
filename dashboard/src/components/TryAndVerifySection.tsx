import type { BenchmarkMetadata, TrainingMetrics } from "../types/schemas";
import { ProvenanceBanner } from "./ProvenanceBanner";

export interface TryAndVerifySectionProps {
  metadata: BenchmarkMetadata;
  metrics: TrainingMetrics;
  onOpenLiveDrawer: () => void;
}

const COLAB_NOTEBOOK_URL =
  "https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb";

export function TryAndVerifySection({
  metadata,
  metrics,
  onOpenLiveDrawer,
}: TryAndVerifySectionProps) {
  const hfRepoUrl = `https://huggingface.co/${metadata.adapter_repo}`;

  return (
    <section
      id="try-it"
      className="chapter-section"
      aria-labelledby="try-it-heading"
    >
      <div className="chapter-header">
        <div>
          <h2 id="try-it-heading" className="chapter-title">
            Run it yourself or verify the dataset.
          </h2>
          <p className="chapter-subtitle">
            Test a custom prompt on a live GPU tunnel, run the 20-minute Colab
            notebook, or verify the SHA-256 benchmark lock.
          </p>
        </div>
      </div>

      <div className="try-cards-grid">
        <article className="try-action-card is-primary">
          <div>
            <h3 className="try-card-title">Test a Custom Prompt Live</h3>
            <p className="try-card-desc">
              Connect a live GPU endpoint to run your own user question and JSON
              tool schemas against untouched Qwen2.5-3B and our QLoRA adapter.
            </p>
          </div>
          <div>
            <button
              type="button"
              id="try-open-drawer-btn"
              className="btn btn-primary"
              onClick={onOpenLiveDrawer}
            >
              Open Live GPU Tester
            </button>
          </div>
        </article>

        <article className="try-action-card">
          <div>
            <h3 className="try-card-title">
              Train on Free Google Colab (~20 min)
            </h3>
            <p className="try-card-desc">
              Reproduce the 4-bit NF4 QLoRA fine-tuning run and 50-prompt
              evaluation end to end on a free Tesla T4 GPU.
            </p>
          </div>
          <div>
            <a
              className="btn"
              href={COLAB_NOTEBOOK_URL}
              target="_blank"
              rel="noopener noreferrer"
            >
              Open Colab Notebook &#8599;
            </a>
          </div>
        </article>

        <article className="try-action-card">
          <div>
            <h3 className="try-card-title">Inspect Weights on Hugging Face</h3>
            <p className="try-card-desc">
              Browse the LoRA adapter weights, training configuration, and model
              card published on Hugging Face.
            </p>
          </div>
          <div>
            <a
              className="btn"
              href={hfRepoUrl}
              target="_blank"
              rel="noopener noreferrer"
            >
              View Hugging Face Adapter &#8599;
            </a>
          </div>
        </article>
      </div>

      <ProvenanceBanner metadata={metadata} metrics={metrics} />
    </section>
  );
}

export default TryAndVerifySection;
