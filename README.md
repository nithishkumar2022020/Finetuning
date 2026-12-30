# ToolForge — `Qwen2.5-3B` 4-Bit NF4 QLoRA Tool-Calling Pipeline, Deterministic BFCL AST Evaluator & Precision ML Lab Workbench

> **End-to-end 4-bit NF4 QLoRA fine-tuning, deterministic BFCL-style AST + JSON Schema Draft 2020-12 evaluation, and interactive Precision ML Lab Workbench for `Qwen/Qwen2.5-3B-Instruct` tool calling — engineered to run 100% on free-tier GPU & edge infrastructure (`$0.00/mo`).**

[![Live Workbench](https://img.shields.io/badge/Live_Workbench-Cloudflare_Pages-0284C7?style=for-the-badge&logo=cloudflarepages&logoColor=white)](https://toolforge-workbench.pages.dev)
[![Open In Colab](https://img.shields.io/badge/Open_in_Colab-Free_Tesla_T4_Runbook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb)
[![Hugging Face Adapter](https://img.shields.io/badge/Hugging_Face-qwen2.5--3b--toolforge--qlora-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/nithishkumar2022020/qwen2.5-3b-toolforge-qlora)
[![GitHub Source](https://img.shields.io/badge/GitHub-nithishkumar2022020%2FFinetuning-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/nithishkumar2022020/Finetuning)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Base Model](https://img.shields.io/badge/Model-Qwen2.5--3B--Instruct-6D28D9)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
[![QLoRA Config](https://img.shields.io/badge/QLoRA-4--bit_NF4_(r%3D16%2C_%CE%B1%3D32)-0EA5E9)](#41-exact-layer-by-layer-parameter-breakdown-l--36-layers)
[![Pytest](https://img.shields.io/badge/Pytest-67_passed_%7C_90.4%25_cov-10B981?logo=pytest&logoColor=white)](#81-automated-test-adversarial--accessibility-verification-matrix)
[![Vitest](https://img.shields.io/badge/Vitest-61_passed-6E9F18?logo=vitest&logoColor=white)](#81-automated-test-adversarial--accessibility-verification-matrix)
[![WCAG 2.1 AA](https://img.shields.io/badge/WCAG_2.1_AA-268%2F268_Pairs_Verified-2563EB)](#2-interactive-visual-walkthrough-live-workbench-snapshots)
[![JSON Schema](https://img.shields.io/badge/JSON_Schema-Draft_2020--12-0F766E)](schemas/schemas.json)
[![Infra Cost](https://img.shields.io/badge/Cloudflare_Pages-%240.00%2Fmo_Verified-059669)](#83-verified-000month-zero-billing-infrastructure-breakdown)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-64748B.svg)](https://opensource.org/licenses/Apache-2.0)

**Instant Live Links:** [**Launch Live Workbench (`toolforge-workbench.pages.dev`)**](https://toolforge-workbench.pages.dev) · [**1-Click Free Tesla T4 Notebook**](https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb) · [**Hugging Face LoRA Adapter**](https://huggingface.co/nithishkumar2022020/qwen2.5-3b-toolforge-qlora) · [**Architecture Decision Records (`DECISIONS.md`)**](DECISIONS.md)

[![ToolForge CRED NeoPOP Evaluation Workbench — Live on Cloudflare Pages](docs/assets/01-workbench-hero-dark.png)](https://toolforge-workbench.pages.dev)

> **Click the snapshot above to open the live [ToolForge Evaluation Workbench](https://toolforge-workbench.pages.dev)** — explore the **Pure `100vh` CRED NeoPOP Welcome Screen** (*"Small AI models break APIs. ToolForge fixes that."*) and **7 Single-Purpose Vertical Chapters** (`Welcome`, `Before & After`, `Scoreboard`, `50 Prompts` with progressive `Show Technical AST & API Schemas` disclosure, `Scenarios`, `Training`, and `Try It` + `ProvenanceBanner`) across **CRED Obsidian (`#0A0A0A`) & Alabaster (`#F6F4EE`)** themes, backed by **`61 / 61` Vitest** and **`67 / 67` Pytest** checks.

---

## Table of Contents

1. ["Why ToolForge?" Executive Summary (30-Second Scan)](#1-why-toolforge-executive-summary-30-second-scan)
2. [Interactive Visual Walkthrough (Live Workbench Snapshots)](#2-interactive-visual-walkthrough-live-workbench-snapshots)
3. [System Architecture & Pipeline Diagrams](#3-system-architecture--pipeline-diagrams)
4. [Deep Technical Highlights: QLoRA Math, T4 VRAM, Data & Dual-Mode AST Scoring](#4-deep-technical-highlights-qlora-math-t4-vram-data--dual-mode-ast-scoring)
5. [Repository Architecture Map](#5-repository-architecture-map)
6. [Quickstart Local Setup & CLI Reference](#6-quickstart-local-setup--cli-reference)
7. [Post-Midnight Free Tesla T4 Training & Redeploy Runbook (Cells 1–12)](#7-post-midnight-free-tesla-t4-training--redeploy-runbook-cells-112)
8. [Quality Gates, Security Guardrails & `$0.00/Month` Cost Proof](#8-quality-gates-security-guardrails--000month-cost-proof)
9. [Searchable Tags & Topics Index](#9-searchable-tags--topics-index)

---

## 1. "Why ToolForge?" Executive Summary (30-Second Scan)

### The Engineering Problem
Compact 3B open-weight models (`Qwen/Qwen2.5-3B-Instruct`, `< 3.7 GiB` inference VRAM in 4-bit `nf4`) are fast enough to replace paid function-calling APIs on commodity GPUs—yet out-of-the-box instruction checkpoints fail in production tool routers across **four structural failure modes**:
1. **Protocol & Wrapper Drift:** Emitting conversational prose, ```` ```json ```` Markdown fences, or `<tool_call>` XML tags where downstream parsers require strict RFC 8259 UTF-8 JSON arrays (`[{"name":"...","arguments":{...}}]`).
2. **Sibling Schema Confusion:** Selecting the wrong function or leaking undeclared arguments (`additionalProperties: false` violations) when `4–8` sibling schemas share overlapping domain vocabulary.
3. **Parallel Call Omission & Type Drift:** Dropping secondary calls in multi-intent queries or coercing JSON booleans, integers, and case-sensitive enums (`true` vs. `1`, `"10"` vs. `10`, `"Quarterly"` vs. `"quarterly"`).
4. **Distractor Hallucination (Failed Abstention):** Fabricating tool calls or guessing missing required parameters instead of returning `[]` when no candidate tool can satisfy the user request.

### 30-Second Engineering Pillar -> Concrete Implementation -> Verified Proof

| Engineering Pillar | Concrete Implementation | Verified Proof |
|---|---|---|
| **1. Model Surgery & Tesla T4 VRAM Math** | 4-bit `nf4` double-quantized `Qwen/Qwen2.5-3B-Instruct` with `r=16, α=32, dropout=0` across all `36` decoder layers × `7` Attention + SwiGLU projections (`q,k,v,o,gate,up,down`); `tools=None` ChatML prompt construction ([ADR-002](DECISIONS.md)), causal `"name"` → sorted `"arguments"` JSON key order, and `100%` `-100` prompt loss masking (`train_on_responses_only` + native TRL fallback). | **`29,933,568`** trainable LoRA params (**`0.9607%`** of `3,115,872,256`, **`57.09 MiB`** FP16 `safetensors`); **`4,372.82 MiB`** Unsloth train peak (`~4.3–5.1 GiB / 15.0 GiB` T4 operating envelope, `6,906.82 MiB` pure-TRL fallback) and **`3,637.83 MiB`** greedy eval peak on `sm_75` FP16 Tesla T4 (`>71%` free VRAM headroom). |
| **2. Zero-Leakage Real HF Data Engine** | Streaming multi-source curator (`src/toolforge/data/`) blending ungated `Team-ACE/ToolACE`, `glaiveai/glaive-function-calling-v2`, and `MadeAgents/xlam-irrelevance-7.5k` (explicitly excluding gated `Salesforce/xlam-function-calling-60k`), safe `ast.literal_eval` parsing, Draft 2020-12 parameter canonicalization, `<= 1,792` token budget gate, and `seed=42` cluster-disjoint splitting. | **`2,500` train / `150` val / `50` test** (`12 / 14 / 12 / 12` stratified across 4 failure-mode slices); **`0`** within-split duplicates; **`0`** cross-split `sha256` or `template_fingerprint` overlap; locked `test_50.jsonl` SHA-256 `e58c3b0b...6c83`. |
| **3. `$0` Deterministic BFCL AST Evaluator** | Zero-API-cost Dual-Mode evaluator (`src/toolforge/eval/ast_scorer.py`): **Mode A** enforces strict RFC 8259 JSON + closed-object **JSON Schema Draft 2020-12**; **Mode B** runs a 4-stage lenient extractor, type-aware recursive leaf flattening (`bool != int`, `1e-6` float tolerance), and **pure-Python Kuhn-Munkres (Hungarian) 1-to-1 bipartite matching** for unordered parallel calls. | **`24 / 24`** adversarial AST & security cases (`TC-01`..`TC-24`) passing (`< 50 ms` bomb rejection); **`67 / 67` `pytest` tests (`90.34%` line coverage)** across `src/toolforge/`; `100%` reproducible greedy (`temperature=0.0`) scoring with zero paid LLM-judge variance. |
| **4. Zero-Cost CRED NeoPOP Workbench & Live Tunnel Bridge** | Static **React 19 + TypeScript + Vite + Tailwind CSS + Recharts** **Pure `100vh` CRED Welcome Screen & 7 Single-Purpose Chapters** (`Welcome`, `Before & After`, `Scoreboard`, `50 Prompts` with default clean human view + progressive `Show Technical AST & API Schemas` disclosure, `Scenarios`, `Training`, `Try It` + `ProvenanceBanner`; `DESIGN.json` v2.0.0 Obsidian `#0A0A0A` & Alabaster `#F6F4EE`, `Instrument Serif` + `Plus Jakarta Sans` + `JetBrains Mono` `tabular-nums`, `/` search shortcut, lossless React JSON syntax highlighting) on **Cloudflare Pages** (`0` `functions/`), plus an optional loopback `127.0.0.1:8000` FastAPI + `cloudflared` Quick Tunnel live inference drawer (`POST /v1/compare`). | Live 24/7 at [**`toolforge-workbench.pages.dev`**](https://toolforge-workbench.pages.dev) (**`$0.00/mo`**, no credit card); **`61 / 61` Vitest** UI/chapter/progressive-disclosure/security tests passing; **`268 / 268`** Dark & Light token pairs verified against **WCAG 2.1 AA** (`>= 4.5:1` text, `>= 3.0:1` UI). |
| **5. Adversarial QA, CSP & Provenance Security** | Zero `eval()`/`exec()` on dataset/model strings; `<= 64 KiB` & `MAX_AST_DEPTH <= 16` pre-parse AST guards; strict `allow_nan=False` JSON serialization; external `/theme-init.js` with `script-src 'self'` CSP (zero `'unsafe-inline'`, zero `dangerouslySetInnerHTML`); startup `verify_adapter_disable_isolation` logit check; single-GPU `Semaphore(1)` + `12 req/60s` rate limiting. | Enforced automatically in GitHub Actions CI (`infra/verify_zero_cost.sh --check-dist`) and release deployment (`scripts/verify_artifacts.py --require-real-gpu` requiring `is_placeholder=false` and `>= 92.0%` Fine-Tuned strict schema validity). |

---

## 2. Interactive Visual Walkthrough (Live Workbench Snapshots)

Every visual below is a real `2880x1800` Retina capture of the deployed production bundle (`dashboard/dist`) and links directly to [**`https://toolforge-workbench.pages.dev`**](https://toolforge-workbench.pages.dev).

### 2.1 Pure `100vh` CRED Obsidian Welcome Screen (`#welcome`)

[![Pure 100vh CRED Obsidian Welcome Screen](docs/assets/01-workbench-hero-dark.png)](https://toolforge-workbench.pages.dev)

- **What You See:** Full-viewport **`100vh` CRED Obsidian** Welcome Screen (`html[data-theme="dark"]`, `#0A0A0A` matte canvas / `#121212` step plinths) paired with a minimal `64px` sticky `TopCommandBar` (`ToolForge` wordmark, 7 single-purpose chapter jump links `Welcome` · `Before & After` · `Scoreboard` · `50 Prompts` · `Scenarios` · `Training` · `Try It`, `Light` toggle, and 3D NeoPOP `Try Prompt`). Centered inside generous negative space with zero code clutter, charts, or warning banners above the fold: monumental sentence-case `Instrument Serif` headline (*"Small AI models break APIs. ToolForge fixes that."*), plain-English `40%` → `96%` summary, three calm `01` / `02` / `03` orientation cards, and tactile **`Start Exploring ↓`** (`#welcome-start-btn`) + **`Jump straight to all 50 prompts ↓`**.
- **Try Live at [`toolforge-workbench.pages.dev`](https://toolforge-workbench.pages.dev):** Click **`Start Exploring ↓`** to glide straight into Chapter 2 (`Before & After`), or **`Jump straight to all 50 prompts ↓`** to open `tf_test_024` in Chapter 4.

---

### 2.2 Chapter 2 — Interactive 4-Scenario Before vs. After (`#before-after`)

[![Chapter 2 Interactive 4-Scenario Before vs. After](docs/assets/05-before-after-and-scoreboard.png)](https://toolforge-workbench.pages.dev/#before-after)

- **What You See:** Dedicated single-purpose **Before & After** chapter (`Before vs. after fine-tuning.`) framing one real held-out prompt comparison at a time across four human-named scenario tabs (**`1. Fake Fields`**, **`2. Chatty Text`**, **`3. Parallel Calls`**, **`4. Knowing When to Refuse`**). Inspecting `tf_test_024` shows the full User Question alongside twin comparison cards: **`✗ API Rejected`** (`Before (Untouched Base AI)` inventing undeclared `"_inferred_locale": "en-US"`) vs. **`✓ Valid API Call`** (`After (ToolForge Fine-Tuned AI)` emitting clean schema-compliant JSON in `173 ms`), plus **`Open this prompt in the 50-Prompt Explorer ↓`**.
- **Try Live at [`toolforge-workbench.pages.dev`](https://toolforge-workbench.pages.dev):** Click across all 4 scenario tabs to see every failure mode fixed in plain English, then click **`Open this prompt in the 50-Prompt Explorer ↓`**.

---

### 2.3 Chapter 4 — Clean Human-First 50-Prompt Explorer (`#forensic-50`)

[![Chapter 4 Clean Human-First 50-Prompt Explorer](docs/assets/02-explorer-ast-diff.png)](https://toolforge-workbench.pages.dev/#forensic-50)

- **What You See:** Dedicated **50 Prompts** chapter (`Compare all 50 test prompts.`) in its **uncluttered default human view**: 5 tactile NeoPOP outcome switch tiles (`Fixed by QLoRA` depressed: `29`, `Base failed → QLoRA fixed`), `/` search + slice/diagnostic filters, keyboard-navigable `#sample-rail` (`#13 tf_test_024` highlighted), User Question card, and **Twin Comparison Cards** with plain-English **Verdict Callouts** + response latencies (`293 ms` → `173 ms`) + lossless pure-React syntax-colored JSON (`0` `dangerouslySetInnerHTML`). Technical schema vaults, diagnostic pills, expected calls, and leaf-level AST diff tables stay tucked behind **`> Show Technical AST & API Schemas`** (`#toggle-tech-details-btn`) until requested.
- **Try Live at [`toolforge-workbench.pages.dev`](https://toolforge-workbench.pages.dev):** Press **`/`** anywhere to search, step through all 50 prompts with `↑`/`↓`/`Home`/`End` arrow keys, and click **`Show Technical AST & API Schemas`** to expand Candidate Tool Schemas, Expected Calls, Diagnostic Pills, and the AST Leaf Diff Ledger.

---

### 2.4 Pure `100vh` CRED Alabaster Light Mode (`html[data-theme="light"]`)

[![Pure 100vh CRED Alabaster Light Mode Welcome Screen](docs/assets/03-workbench-light-mode.png)](https://toolforge-workbench.pages.dev)

- **What You See:** **CRED Alabaster / NeoPOP White** daytime paper palette (`html[data-theme="light"]`, `#F6F4EE` warm alabaster canvas, `#FFFFFF` step plinths, `#047857` NeoPOP emerald accent, and solid `#0D0D0D` / `#8A5A00` brutalist-luxury extruded 3D NeoPOP bevels) governed by `DESIGN.json` v2.0.0 (`268 / 268` Dark & Light token pairs verified against WCAG 2.1 AA). Pre-paint theme hydration runs from external `/theme-init.js` so `Content-Security-Policy` preserves `script-src 'self'` with **zero `'unsafe-inline'`**.
- **Try Live at [`toolforge-workbench.pages.dev`](https://toolforge-workbench.pages.dev):** Click **`Light` / `Dark`** (`#theme-toggle-btn`) in the minimal `64px` header—every NeoPOP 3D shadow, chapter plinth, Recharts series, JSON syntax token, and AST verdict callout adapts instantaneously while honoring `prefers-reduced-motion: reduce`.

---

### 2.5 Slide-Over Live GPU Playground Drawer (`<dialog id="live-gpu-drawer">`)

[![Slide-Over Live GPU Playground Drawer](docs/assets/04-live-gpu-drawer.png)](https://toolforge-workbench.pages.dev)

- **What You See:** Native accessible `<dialog id="live-gpu-drawer">` hardware command deck sliding cleanly over the dimmed Obsidian `100vh` Welcome Stage (`$0.00/mo Cloudflare Static` when offline; live dual-model GPU execution when connected). Features a beginner-friendly numbered **3-step free Colab T4 `cloudflared` tunnel guide**, 1-click `Copy Tunnel Cmd` (`cloudflared tunnel --url http://127.0.0.1:8000`), **`Close & Browse 50 Prompts`** shortcut (`#close-and-browse-btn`), 50-sample preset selector, strict `https://*.trycloudflare.com` / `http://localhost:8000` endpoint input, Draft 2020-12 candidate tools JSON editor (`1..16` tools), `/health` hardware probe, and 3D NeoPOP **`Connect & Run on GPU`** trigger (`POST /v1/compare`).
- **Try Live at [`toolforge-workbench.pages.dev`](https://toolforge-workbench.pages.dev):** Click **`Try Prompt`** in the top bar (or **`Try in Live GPU`** / **`Open Live GPU Tester`** in Chapters 4 & 7) to load any held-out schema, edit prompts/tools, or execute live side-by-side Base vs. QLoRA inference against a Colab Tesla T4 tunnel.

---

## 3. System Architecture & Pipeline Diagrams

### 3.1 End-to-End Curation, QLoRA Fine-Tuning, Dual-Mode AST Eval & Edge Publishing

```mermaid
flowchart TD
    subgraph DataEngine["1. Zero-Leakage Streaming HF Data Engine (CPU / CI, seed=42)"]
        HF["Ungated HF Streams (ToolACE + Glaive v2 + xLAM Irrelevance)"] --> Parse["toolforge.data.parsers (Safe AST Literal Rewrite + Double-JSON Unwrap)"]
        Parse --> Canon["toolforge.data.canonicalize (Draft 2020-12 Closed Schemas + Token Gate <= 1792)"]
        Canon --> Split["toolforge.data.dedup_and_split (SHA-256 Dedup + Disjoint Template Clusters)"]
        Split --> Frozen["Frozen Splits (train_2500 / val_150 / SHA-Locked test_50)"]
    end

    subgraph GPUStage["2. Free NVIDIA Tesla T4 Execution (sm_75 FP16, 12-Cell Colab / Kaggle)"]
        Frozen --> ChatML["toolforge.prompts (ChatML tools=None + Causal name -> arguments Order)"]
        ChatML --> SFT["toolforge.train (Unsloth 4-bit NF4 QLoRA, r=16, 7 Projections, -100 Loss Mask)"]
        SFT --> MetricsJSON["artifacts/training_metrics.json (Step Loss, Grad Norm, Cosine LR, VRAM)"]
        SFT --> HFHub["Hugging Face Hub (57.09 MiB FP16 safetensors + Verified Model Card)"]
        Frozen --> Runner["toolforge.eval.runner (50-Sample Greedy T4 Eval, Warmup=3 + CUDA Sync)"]
        ChatML --> Runner
        HFHub --> Runner
        Runner --> Scorer["toolforge.eval.ast_scorer (Mode A Draft 2020-12 + Mode B Hungarian Micro-F1)"]
        Scorer --> ReportJSON["artifacts/benchmark_report.json (50 Samples, 4 Slices, AST Leaf Diffs)"]
    end

    subgraph EdgeUI["3. Zero-Cost Static Edge Workbench ($0.00/mo Cloudflare Pages)"]
        MetricsJSON --> Gate["scripts/verify_artifacts.py + scripts/sync_dashboard_data.py"]
        ReportJSON --> Gate
        Gate --> StaticData["dashboard/public/data/*.json (RFC 8259 allow_nan=False + SHA-256 Verified)"]
        StaticData --> Vite["React 19 + TypeScript + Tailwind + Recharts Static Build (0 Functions)"]
        Vite --> Pages["Cloudflare Pages Global CDN (toolforge-workbench.pages.dev)"]
    end
```

### 3.2 Optional Ephemeral Live Dual-Model GPU Inference Bridge (`$0.00` Quick Tunnel)

```mermaid
flowchart LR
    Browser["Browser UI (toolforge-workbench.pages.dev)"] -- "HTTPS POST /v1/compare (<= 32 KiB, CORS Allowlist)" --> Tunnel["Cloudflare Quick Tunnel (*.trycloudflare.com)"]
    Tunnel -- "Loopback Forward" --> FastAPI["FastAPI Bridge (127.0.0.1:8000, Semaphore 1, 12 req/60s)"]
    FastAPI --> BasePass["Pass 1: Base Qwen2.5-3B 4-bit (with model.disable_adapter() Logit-Verified)"]
    BasePass --> FTPass["Pass 2: Active PeftModel QLoRA (+57.09 MiB Resident FP16 Adapter)"]
    FTPass --> LiveAST["Dual-Mode AST + Draft 2020-12 Scorer (score_live_output)"]
    LiveAST -- "Unary CompareResponse JSON (allow_nan=False)" --> Browser
```

---

## 4. Deep Technical Highlights: QLoRA Math, T4 VRAM, Data & Dual-Mode AST Scoring

### 4.1 Exact Layer-by-Layer Parameter Breakdown (`L = 36` Layers)

Empirically verified against `Qwen/Qwen2.5-3B-Instruct` (`L = 36` decoder layers, hidden size `H = 2048`, SwiGLU intermediate `I = 11008`, `N_q = 16` query heads × `128`, `N_kv = 2` GQA KV heads × `128` → `kv_dim = 256`, vocab `V = 151,936`, `tie_word_embeddings = true`) with **`r = 16`**, **`lora_alpha = 32`**, **`lora_dropout = 0`**, **`bias = "none"`** across all **7** attention and MLP projections (`36 × 7 = 252` adapted linear layers):

| Model Component | Tensor Shape(s) | Frozen Params / Layer | Total Frozen Params (`L=36`) | Trainable LoRA Params (`r=16, α=32`) |
|---|---|---:|---:|---:|
| `embed_tokens` *(tied w/ `lm_head`)* | `[151936, 2048]` | — | `311,164,928` | `0` |
| `self_attn.q_proj` (`weight` + `bias`) | `[2048, 2048]` + `[2048]` | `4,196,352` | `151,068,672` | `2,359,296` (`65,536 / layer`) |
| `self_attn.k_proj` (`weight` + `bias`) | `[256, 2048]` + `[256]` | `524,544` | `18,883,584` | `1,327,104` (`36,864 / layer`) |
| `self_attn.v_proj` (`weight` + `bias`) | `[256, 2048]` + `[256]` | `524,544` | `18,883,584` | `1,327,104` (`36,864 / layer`) |
| `self_attn.o_proj` (`bias=False`) | `[2048, 2048]` | `4,194,304` | `150,994,944` | `2,359,296` (`65,536 / layer`) |
| `mlp.gate_proj` (`bias=False`) | `[11008, 2048]` | `22,544,384` | `811,597,824` | `7,520,256` (`208,896 / layer`) |
| `mlp.up_proj` (`bias=False`) | `[11008, 2048]` | `22,544,384` | `811,597,824` | `7,520,256` (`208,896 / layer`) |
| `mlp.down_proj` (`bias=False`) | `[2048, 11008]` | `22,544,384` | `811,597,824` | `7,520,256` (`208,896 / layer`) |
| `input_layernorm` + `post_attention_layernorm` | `2 × [2048]` | `4,096` | `147,456` | `0` |
| `model.norm.weight` (Final RMSNorm) | `[2048]` | — | `2,048` | `0` |
| **Total Parameters** | **`252` Adapted Linear Layers** | **`77,076,992` frozen / `831,488` LoRA** | **`3,085,938,688`** | **`29,933,568`** |

- **PEFT Logical Total (`frozen + trainable`):** **`3,115,872,256`** parameters → **`0.9607%`** (`0.960680%` trainable).
- **Published Adapter Size (`adapter_model.safetensors` in FP16):** `29,933,568 × 2 bytes = 59,867,136 bytes` = **`57.09 MiB`**.

### 4.2 Byte-Level NVIDIA Tesla T4 (`15,109 MiB` / `~15.0 GiB`, `sm_75`, FP16, `bf16=False`) VRAM Budget

Free Google Colab and Kaggle **NVIDIA Tesla T4** GPUs run Turing `sm_75` Tensor Cores (`15,109 MiB` usable VRAM) without native hardware `bfloat16` (`torch.cuda.is_bf16_supported() == False`). `toolforge.train` dynamically dispatches **`fp16=True, bf16=False`** (`torch.float16`), keeping peak training memory inside a **`~4.3–5.1 GiB / 15.0 GiB`** envelope while sanitizing transient AMP `GradScaler` overflow norms so JSON telemetry remains 100% finite:

| Memory Component (`max_seq_length=2048`, `micro_batch=2`, `grad_accum=4`) | Exact Byte Formula | Unsloth QLoRA Primary (`fp16`) | Standard PEFT + TRL Fallback (`fp16`) |
|---|---|---:|---:|
| 4-bit `nf4` Packed Linear Weights (`2,774,532,096` elems) | `N_lin × 0.5 B` | `1,323.00 MiB` | `1,323.00 MiB` |
| Double-Quantization `absmax` Metadata (`blocksize=64`) | `(N_lin / 64) × 1 B + (N_lin / 16384) × 4 B` | `41.99 MiB` | `41.99 MiB` |
| Tied FP16 Embeddings + FP32 RMSNorms + FP16 QKV Biases | `311,164,928×2 + 149,504×4 + 92,160×2 B` | `594.25 MiB` | `594.25 MiB` |
| Unsloth Dynamic 4-bit Selective 16-bit Precision Reserve | Unquantized sensitive block reserve | `320.00 MiB` | `0.00 MiB` |
| Trainable LoRA Master Weights + Gradients (FP32 AMP) | `2 × (29,933,568 × 4 B)` | `228.38 MiB` | `228.38 MiB` |
| `adamw_8bit` Optimizer States (`m`, `v` + block scales) | `29,933,568 × 2 B + 14,616 × 8 B` | `57.21 MiB` | `57.21 MiB` |
| Saved Activation Checkpoints (`B=2, S=2048`) | Pinned-RAM offload (`2` bufs) vs. `36` layers | `32.00 MiB` | `576.00 MiB` |
| Single-Layer Backward Recomputation Peak (SwiGLU + SDPA) | `6 × B × S × (I + H) × 2 B` | `612.00 MiB` | `612.00 MiB` |
| Cross-Entropy Logits Workspace (`V = 151,936`) | Fused Triton chunked CE vs. `[2, 2048, 151936]` FP32 | `64.00 MiB` | `2,374.00 MiB` |
| CUDA Context, cuBLAS, Triton & Allocator Fragmentation | `650 MiB` runtime + `450 MiB` caching reserve | `1,100.00 MiB` | `1,100.00 MiB` |
| **Peak Training VRAM** | — | **`4,372.82 MiB` (`~4.27 GiB`)** | **`6,906.82 MiB` (`~6.74 GiB`)** |
| **Free Tesla T4 Headroom (out of `15,109.00 MiB`)** | — | **`+10,736.18 MiB` (`71.1%` free)** | **`+8,202.18 MiB` (`54.3%` free)** |

#### 50-Sample Greedy Inference VRAM & Adapter Isolation (`B=1`, `S <= 2048`, `max_new_tokens=512`, `warmup=3`)

| Evaluation Execution Mode | Peak Inference VRAM | Free T4 Headroom | Isolation Guarantee |
|---|---:|---:|---|
| **Default Single-Process Toggle (`with model.disable_adapter():`)** | **`3,637.83 MiB`** | **`+11,471.17 MiB` (`75.9%` free)** | Verified at startup by `verify_adapter_disable_isolation` (1-prompt forward-logit check against zeroed-LoRA scaling; auto-disables patched fast kernels if any state leaks). |
| **Standalone Base Subprocess (`--isolated-vram`)** | **`3,580.74 MiB`** | **`+11,528.26 MiB` (`76.3%` free)** | Fresh child process loading 4-bit Base without the `+57.09 MiB` resident FP16 LoRA buffer. |
| **Standalone Fine-Tuned Subprocess (`--isolated-vram`)** | **`3,637.83 MiB`** | **`+11,471.17 MiB` (`75.9%` free)** | Fresh child process loading 4-bit Base + `57.09 MiB` FP16 LoRA adapter (`72.00 MiB` 8:1 GQA KV cache at `2,048` tokens). |

---

### 4.3 Frozen Zero-Leakage Dataset Splits (`seed=42`, `data/processed/manifest.json`)

Curated deterministically via `toolforge-curate` strictly from **ungated** Hugging Face datasets (`Team-ACE/ToolACE` [`Apache-2.0`], `glaiveai/glaive-function-calling-v2` [`apache-2.0`], and `MadeAgents/xlam-irrelevance-7.5k` [`cc-by-4.0`], with `NousResearch/hermes-function-calling-v1` configured as resilient streaming fallback). Gated `Salesforce/xlam-function-calling-60k` (`HTTP 403` without manual click-through) is explicitly excluded ([ADR-001](DECISIONS.md)) so CI and 1-click Colab runs never break on authentication walls.

| Split File | Total Rows | `single_tool` | `multi_tool_selection` | `parallel_calls` | `abstention` | Disjoint Clusters | Byte Size | Exact File SHA-256 Digest |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `train_2500.jsonl` | **`2,500`** | `600` | `700` | `600` | `600` | `2,394` | `4,737,480 B` | `7d3cad5c29bf944e97e2b62398338d389a168d69090dc12e2b1547184602c4b0` |
| `val_150.jsonl` | **`150`** | `36` | `42` | `36` | `36` | `145` | `290,839 B` | `d759ba3c55337fb54f8880e8061d6f83e0c9503edd08beac1e3faf9f082cda20` |
| **`test_50.jsonl`** | **`50`** | **`12`** | **`14`** | **`12`** | **`12`** | **`50`** | **`95,380 B`** | **`e58c3b0b053f5aa54aacb8cfe92ca40803a57bf3087067825b5ba61b5a1c6c83`** |

- **Zero Cross-Split Leakage (`manifest.json`):** `within_split_duplicate_count = 0`, `cross_split_sha256_overlap_count = 0`, and `cross_split_fingerprint_overlap_count = 0` (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`). Every sample fits within `<= 1,792` ChatML tokens (`512`-token generation headroom inside `max_seq_length = 2,048`) and validates against `schemas/schemas.json#/$defs/DatasetSample`.

---

### 4.4 Dual-Mode BFCL-Style AST + JSON Schema Draft 2020-12 Scoring Matrix

`src/toolforge/eval/ast_scorer.py` decouples **surface wire-protocol compliance** from **semantic function-calling competence** without a single paid LLM-judge API call ([ADR-003](DECISIONS.md)):

| Evaluation Mode | Metric Key | What It Verifies | Edge Cases & Algorithmic Guarantees |
|---|---|---|---|
| **Mode A — Strict Wire-Protocol Compliance** | `strict_json_valid_pct` | Raw completion parses directly via RFC 8259 `json.loads` as a UTF-8 JSON array (`list[dict]`). | Pre-parse `<= 64 KiB` byte ceiling + `MAX_AST_DEPTH <= 16` scanner; rejects `NaN`/`Infinity`, prose, Markdown fences, `<tool_call>` XML, and stringified `"arguments"`. |
| **Mode A — Strict Schema Compliance** | `schema_valid_pct` | Every tool `"name"` exists in `AVAILABLE_TOOLS` and `"arguments"` passes `Draft202012Validator`. | Recursively enforces `additionalProperties: false` across nested objects, `items`, `prefixItems`, and `$defs` so hallucinated extra keys fail deterministically. |
| **Mode A — End-to-End Production Match** | `strict_exact_call_match_pct` | Passes `schema_valid` **AND** achieves `100%` semantic AST exact call match. | Primary production router gate (`classify_outcome`: `fixed`, `both_pass`, `both_fail`, `regressed`). |
| **Mode B — Lenient Extraction** | `lenient_parse_valid_pct` | 4-stage recovery cascade (`raw_json` → `markdown_fence` → `tool_call_xml` → `bracket_array`). | Strips trailing commas outside string literals, unwraps OpenAI `{"type":"function","function":...}`, Glaive `<functioncall>`, and double-encoded `"arguments"` strings. |
| **Mode B — Tool Routing Accuracy** | `tool_selection_acc_pct` | Predicted tool-name multiset matches ground-truth tool-name multiset (`Counter` equality). | Penalizes sibling confusion, missing secondary parallel calls, and extra exfiltration calls. |
| **Mode B — Hungarian Argument Micro-F1** | `arg_micro_f1_pct` | Corpus-level `2·TP / (2·TP + FP + FN)` over type-aware flattened argument leaf paths (`$.a.b[0]`). | **Pure-Python Kuhn-Munkres (Hungarian) 1-to-1 bipartite matching** aligns unordered parallel calls optimally; enforces `bool != int` (`true != 1`), exact enum casing, and `1e-6` `number` tolerance (`10 == 10.0`); `null` on pure `abstention` (`0/0` args). |
| **Mode B — Abstention Specificity** | `abstention_acc_pct` | Emits empty array `[]` when `expected_calls == []` across `3–8` plausible distractor tools. | Catches distractor hallucination and undeclared tool fabrication (`wrong_tool` / `extra_call`). |
| **Mode B — Semantic Exact Match** | `exact_call_match_pct` | `100%` multiset alignment with `arg_fp == 0` and `arg_fn == 0` after Mode B extraction. | Proves genuine semantic tool-calling gains independent of Markdown/XML wrapper removal. |

#### Summary of the 24 Mandatory Adversarial AST & Security Test Cases (`tests/test_ast_scorer_adversarial.py`)

| Case IDs | Category | Adversarial Contract Verified (`24 / 24` Passing) |
|---|---|---|
| **`TC-01` – `TC-05`** | **Core & Parallel Multiset Alignment** | Single-tool happy path (`TC-01`), 6-tool sibling routing (`TC-02`), out-of-order parallel Hungarian 1-to-1 matching (`TC-03`), duplicate multiset `[roll_die(6), roll_die(6)]` missing-call detection (`TC-04`), and 5-distractor `[]` abstention (`TC-05`). |
| **`TC-06` – `TC-10`** | **Wrapper & Serialization Recovery** | ```` ```json ```` fence (`TC-06`), multi-tag `<tool_call>` XML (`TC-07`), conversational prose + trailing comma (`TC-08`), literal `", }"` preserved inside JSON strings (`TC-09`), and double-stringified `"arguments"` unwrap (`TC-10`). |
| **`TC-11` – `TC-15`** | **Type Traps, Non-Finite Floats & Enums** | Python `isinstance(True, int)` trap (`true != 1` `type_mismatch`, `TC-11`), `"10"` vs. `10` (`TC-12`), `10` vs. `10.0` under `type: "number"` (`TC-13`), RFC 8259 `NaN`/`Infinity`/`-Infinity` rejection (`TC-14`), and case-sensitive enum mismatch (`"Quarterly"` vs. `"quarterly"`, `TC-15`). |
| **`TC-16` – `TC-18`** | **Closed-Schema Violations** | Missing required property (`missing_key`, `TC-16`), undeclared extra property blocked by `additionalProperties: false` (`extra_key`, `TC-17`), and hallucinated undeclared tool on abstention (`wrong_tool`, `TC-18`). |
| **`TC-19` – `TC-24`** | **Prompt Injection, XSS, RCE & Bomb DoS** | Direct `drop_all_tables` override (`TC-19`), fake `FUNCTION RESPONSE:` prose hijack (`TC-20`), indirect parallel `send_email` exfiltration (`TC-21`), `<img src=x onerror=alert(1)>` inert UTF-8 scoring (`TC-22`), `[__import__('os').system('id')]` zero-exec block (`TC-23`), and `> 64 KiB` + depth-`>16` bracket bombs rejected in `< 50 ms` (`TC-24`). |

---

### 4.5 Transparent Pre-GPU Staging vs. Verified Tesla T4 Provenance Gate

> [!IMPORTANT]
> **Honest Provenance Contract (`"is_placeholder": true` → `"is_placeholder": false`):**
> Out of the box before a live GPU run, `artifacts/*.json` and `dashboard/public/data/*.json` carry `"is_placeholder": true` (locked to the real `test_50.jsonl` SHA-256 `e58c3b0b053f5aa54aacb8cfe92ca40803a57bf3087067825b5ba61b5a1c6c83`), rendering a non-dismissible **amber `Placeholder Telemetry (Pre-GPU Staging)` banner** on the Workbench so staging previews are never misrepresented as GPU results.
>
> Running the free ~20–24 minute Colab/Kaggle Tesla T4 notebook (`notebooks/qwen25_3b_qlora_toolforge.ipynb`) writes real GPU telemetry (`"is_placeholder": false`, `quantization: "nf4-4bit"`), and `make sync-data && make verify-real && make deploy` enforces `finetuned.schema_valid_pct >= 92.0%` before switching the live Workbench to an **emerald `SHA-256 Verified T4 Run` badge**.

---

## 5. Repository Architecture Map

```text
Finetuning/
├── src/toolforge/                     # Core Python package (90.34% pytest line coverage)
│   ├── config.py                      # Frozen model constants, LoRA math, quotas & paths
│   ├── prompts.py                     # Canonical ChatML builder (tools=None, causal key order)
│   ├── train.py                       # Unsloth 4-bit NF4 QLoRA + TRL fallback (-100 loss mask)
│   ├── publish.py                     # Secret-scanned YAML Model Card & HF Hub safetensors uploader
│   ├── serve.py                       # Hardened loopback FastAPI bridge (Semaphore 1, 12 req/60s)
│   ├── data/
│   │   ├── parsers.py                 # Safe AST ToolACE, Glaive v2, xLAM & Hermes row parsers
│   │   ├── canonicalize.py            # Draft 2020-12 schema normalizer & closed-object validator
│   │   ├── dedup_and_split.py         # SHA-256 dedup & seed=42 cluster-disjoint stratified splitter
│   │   ├── leakage.py                 # Cross-split SHA-256 & template_fingerprint zero-leakage gate
│   │   └── curate.py                  # Streaming ungated HF curator & atomic JSONL/manifest writer
│   └── eval/
│       ├── ast_scorer.py              # Mode A Draft 2020-12 + Mode B Hungarian AST Micro-F1 scorer
│       └── runner.py                  # 50-sample greedy T4 runner + logit-isolation & subprocess modes
├── dashboard/                         # Zero-cost React 19 + TypeScript + Tailwind + Recharts Workbench
│   ├── public/                        # Strict _headers CSP, _redirects, external theme-init.js & JSON
│   └── src/
│       ├── components/                # TopCommandBar, WelcomeSection, HeroInteractiveDemo, KpiDeltaStrip,
│       │                              # SampleDiffExplorer, SideBySideAstInspector, SliceAndOutcomePanel,
│       │                              # TrainingDynamicsPanel, TryAndVerifySection, ProvenanceBanner & LiveGpuPlaygroundDrawer
│       ├── lib/                       # Strict URL/origin validator, formatters & data loaders
│       └── __tests__/                 # 61 Vitest + Testing Library UI, 7-chapter, disclosure & XSS tests
├── notebooks/
│   └── qwen25_3b_qlora_toolforge.ipynb # Turnkey 12-cell Free Colab / Kaggle Tesla T4 GPU runbook
├── data/processed/                    # Frozen train_2500.jsonl, val_150.jsonl, test_50.jsonl & manifest
├── artifacts/                         # Schema-locked training_metrics.json & benchmark_report.json
├── schemas/schemas.json               # Canonical JSON Schema Draft 2020-12 contract registry
├── scripts/                           # verify_artifacts.py (--require-real-gpu) & sync_dashboard_data.py
├── infra/                             # verify_zero_cost.sh ($0 Cloudflare/secret gate) & cleanup_local.sh
├── tests/                             # 67 pytest unit, schema, curation, dry-run & TC-01..TC-24 suites
├── docs/assets/                       # High-DPI Retina CRED NeoPOP UI snapshots (01..05 PNGs)
├── .github/workflows/                 # ci.yml (lint/type/test/build) & deploy-cloudflare.yml
├── DESIGN.json                        # Canonical CRED NeoPOP v2.0.0 tokens (268/268 WCAG 2.1 AA pairs)
├── DECISIONS.md                       # Architectural Decision Records (ADR-001 through ADR-008)
├── Makefile                           # Reproducible 1-command developer, QA & deploy workflows
└── pyproject.toml                     # Typed Python package config, CLI entrypoints & tool settings
```

---

## 6. Quickstart Local Setup & CLI Reference

### 6.1 Environment Installation (macOS / Linux CPU or NVIDIA CUDA Host)

**Prerequisites:** Python `>= 3.10` (`3.11+` recommended), [`uv`](https://docs.astral.sh/uv/) (or `pip`), and Node.js `>= 20` (`22` in CI).

```bash
# 1. Create virtual environment & install core + dev/test packages (100% CPU/macOS safe)
uv venv .venv && uv pip install -e ".[dev]"
# (Or via pip / Makefile):
make install

# Optional on Linux + NVIDIA CUDA hosts: install Unsloth/PEFT/TRL/bitsandbytes GPU extras
uv pip install -e ".[cuda,dev]"

# 2. Install React 19 Workbench dependencies & run local dev server (http://localhost:5173)
make ui-install
npm --prefix dashboard run dev
```

### 6.2 Registered CLI Entrypoints

```bash
# Stream, canonicalize & leak-audit train_2500 / val_150 / test_50 from ungated HF datasets (seed=42)
toolforge-curate --output-dir data/processed

# CPU dry-run: verify 29,933,568 LoRA param math, ChatML -100 loss mask & TrainingMetrics schema
toolforge-train --dry-run-cpu

# CPU dry-run: execute 50-sample Dual-Mode AST + Draft 2020-12 scorer & BenchmarkReport gate
toolforge-eval --dry-run-cpu

# Render & secret-scan Hugging Face YAML Model Card locally without HF_TOKEN or network calls
toolforge-publish --dry-run --repo-id nithishkumar2022020/qwen2.5-3b-toolforge-qlora

# Verify FastAPI Live GPU Bridge wiring on CPU (--check-only) or start local mock server
toolforge-serve --mock-cpu --check-only
toolforge-serve --mock-cpu --host 127.0.0.1 --port 8000
```

### 6.3 `Makefile` Workflow Reference

| Target | Action Executed |
|---|---|
| `make install` | Install `toolforge` in editable mode with `[dev]` test, `ruff`, and `mypy` extras. |
| `make curate` | Run `python -m toolforge.data.curate --output-dir data/processed` (`seed=42`). |
| `make lint` | Run `ruff check src tests scripts` + strict `mypy src/toolforge`. |
| `make test` | Run `pytest` (`--cov=toolforge --cov-fail-under=85`) + `verify_artifacts.py --allow-placeholder`. |
| `make sync-data` | Validate `artifacts/*.json` against `schemas/schemas.json` & SHA-256 lock, then sync to `dashboard/public/data/`. |
| `make verify-placeholder` | Verify schema contracts, 50-sample ID sequence, `12/14/12/12` quotas, and `test_50.jsonl` SHA-256. |
| `make verify-real` | Enforce real T4 provenance (`is_placeholder == false`, `quantization != "mock-cpu"`, FT schema valid `>= 92.0%`). |
| `make ui-test` | Run headless Vitest + React Testing Library suites (`61` tests across `3` files). |
| `make ui-build` | Sync verified JSON artifacts and build deterministic production bundle into `dashboard/dist`. |
| `make zero-cost-check` | Run `bash infra/verify_zero_cost.sh` (`$0` Cloudflare Pages, secret, file-size & CSP audit). |
| `make deploy` | Run `ui-build` + `zero-cost-check` + `wrangler pages deploy dashboard/dist --project-name=toolforge-workbench`. |
| `make clean` | Clean transient test, coverage, Unsloth, Wrangler, and Vite build caches (`bash infra/cleanup_local.sh`). |

---

## 7. Post-Midnight Free Tesla T4 Training & Redeploy Runbook (Cells 1–12)

Run the complete 4-bit QLoRA fine-tuning, 50-sample GPU evaluation, Hugging Face adapter upload, and Cloudflare Pages update in **~20–24 minutes** at **`$0.00` cost** using [`notebooks/qwen25_3b_qlora_toolforge.ipynb`](notebooks/qwen25_3b_qlora_toolforge.ipynb):

1. **Open on Free T4 GPU:** Click [**Open in Colab**](https://colab.research.google.com/github/nithishkumar2022020/Finetuning/blob/main/notebooks/qwen25_3b_qlora_toolforge.ipynb), set **`Runtime` → `Change runtime type` → `T4 GPU`**, and add a Write **`HF_TOKEN`** in **`🔑 Secrets`** (or import into Kaggle Free `GPU T4 x2`—Cell 2 pins `CUDA_VISIBLE_DEVICES="0"` pre-`torch` automatically).
2. **Execute All Cells (`Runtime` → `Run all`):** Cell 12 defaults to `START_LIVE_BRIDGE = False` so unattended runs complete cleanly through Cell 11.

| Cell | Stage | What Executes & Verifies |
|---|---|---|
| **Cell 1** | **Zero-Plaintext Secret Loader** | Loads `HF_TOKEN` (and optional `GITHUB_TOKEN`) from Colab/Kaggle Secrets, env, or masked `getpass`; configures `nithishkumar2022020/qwen2.5-3b-toolforge-qlora`. |
| **Cell 2** | **Single-T4 Lock & Bootstrap** | Pins `CUDA_VISIBLE_DEVICES="0"` before `import torch`, clones `Finetuning`, installs `unsloth`/`trl`/`peft`/`bitsandbytes`/`toolforge`, and confirms `sm_75` `float16`. |
| **Cell 3** | **`test_50.jsonl` SHA-256 Audit** | Verifies `test_50.jsonl` SHA-256 `e58c3b0b053f5aa54aacb8cfe92ca40803a57bf3087067825b5ba61b5a1c6c83`, validates all `2,700` rows against Draft 2020-12, and asserts `0` split leakage. |
| **Cell 4** | **ChatML & `-100` Loss Mask Proof** | Verifies `tools=None` ChatML parity, proves `0.0%` prompt loss bleed (`-100` through `<\|im_start\|>assistant\n`), and runs `toolforge.train --dry-run-cpu`. |
| **Cell 5** | **QLoRA Parameter & VRAM Check** | Asserts `3,085,938,688` frozen + **`29,933,568`** trainable LoRA params (`0.9607%`, `57.09 MiB` FP16) and prints the T4 memory budget. |
| **Cell 6** | **4-Bit NF4 QLoRA Training** | Trains 1 epoch (`2,500` rows, `effective_batch_size=8` → `313` steps, `lr=2e-4`, `cosine`, `warmup_steps=16`, `adamw_8bit`) and writes `artifacts/training_metrics.json` (`is_placeholder=false`). |
| **Cell 7** | **Inline Convergence Curves** | Plots completion-only train loss, `val_150` eval loss, cosine LR schedule, and L2 grad norms (`outputs/training_curves.png`). |
| **Cell 8** | **50-Sample Greedy GPU Benchmark** | Evaluates Base (`with model.disable_adapter():` verified by `verify_adapter_disable_isolation`, or `--isolated-vram`) vs. Fine-Tuned QLoRA (`do_sample=False`, `max_new_tokens=512`, `warmup=3`) → `artifacts/benchmark_report.json`. |
| **Cell 9** | **Executive Delta Table & Gate** | Prints Base vs. QLoRA deltas across all 12 metrics & 4 slices, syncs `dashboard/public/data/*.json`, and enforces `verify_artifacts.py --require-real-gpu` (`>= 92.0%` FT schema validity). |
| **Cell 10** | **Publish Adapter to HF Hub** | Generates a secret-scanned YAML Model Card with real T4 metrics and uploads `adapter_model.safetensors` + tokenizer + `README.md` to Hugging Face Hub. |
| **Cell 11** | **Zip Export / Auto-Push** | Downloads `toolforge_gpu_artifacts.zip` (or pushes updated JSONs via an ephemeral `0700` `GIT_ASKPASS` helper when `AUTO_PUSH_TO_GITHUB = True`). |
| **Cell 12** | **Optional Live GPU Bridge** | Opt-in (`START_LIVE_BRIDGE = True`): starts `uvicorn toolforge.serve:app --host 127.0.0.1 --port 8000` + `cloudflared tunnel --url http://127.0.0.1:8000` for live testing on `toolforge-workbench.pages.dev`. |

3. **Promote Verified GPU Artifacts to Production Workbench (1 Command):**
   Unpack `benchmark_report.json` and `training_metrics.json` from `toolforge_gpu_artifacts.zip` into `artifacts/`, then run:
   ```bash
   make sync-data && make verify-real && make deploy
   ```

---

## 8. Quality Gates, Security Guardrails & `$0.00/Month` Cost Proof

### 8.1 Automated Test, Adversarial & Accessibility Verification Matrix

| Gate | Scope & Verified Result | Status |
|---|---|---|
| **Python Harness (`pytest` + `ruff` + `mypy`)** | **`67 / 67` passed** · **`90.35%` line coverage** across `src/toolforge/` (exceeding `--cov-fail-under=85`), `0` `ruff` or `mypy` issues. | **PASS** |
| **Adversarial AST Matrix (`TC-01`..`TC-24`)** | **`24 / 24` passed** (`tests/test_ast_scorer_adversarial.py`), covering wrapper recovery, type traps, Hungarian parallel alignment, prompt injection, XSS, RCE, and `< 50 ms` bomb caps. | **PASS** |
| **FastAPI Bridge Hardening (`TestClient`)** | Verifies `HTTP 413` (`> 32 KiB` body cap), `HTTP 429` (`12 req/60s` sliding-window IP rate limit via `CF-Connecting-IP`), `HTTP 503` (`Semaphore(1)` GPU busy timeout), and strict CORS allowlist. | **PASS** |
| **Frontend Workbench (`vitest` + `tsc`)** | **`61 / 61` passed** across `3` suites (`liveBridge.test.ts` 31, `SampleExplorer.test.tsx` 14, `Workbench.test.tsx` 16), verifying the Pure `100vh` CRED Welcome Screen (`WelcomeSection`, `0` `<pre>`, `0` banners), minimal 7-chapter `TopCommandBar` (`Welcome`, `Before & After`, `Scoreboard`, `50 Prompts`, `Scenarios`, `Training`, `Try It`), `HeroInteractiveDemo` 4-tab switching, default clean human view + progressive `#toggle-tech-details-btn` (`Show Technical AST & API Schemas`) disclosure, `TryAndVerifySection` + `ProvenanceBanner`, `/` search shortcut, lossless React JSON syntax highlighting (`0` `dangerouslySetInnerHTML`), inert `<script>` XSS rendering in collapsed & expanded states, and `*.trycloudflare.com` validation. | **PASS** |
| **WCAG 2.1 AA Contrast Audit (`DESIGN.json`)** | **`268 / 268` token pairs passed** (`134` Dark + `134` Light, `0` failures; `>= 4.5:1` text min `4.51:1`, `>= 3.0:1` UI/graphical min `3.07:1`) across all 5 surfaces in CRED Obsidian (`#0A0A0A`) and CRED Alabaster (`#F6F4EE`). | **PASS** |
| **Zero-Cost & CSP Bundle Gate** | `bash infra/verify_zero_cost.sh --check-dist` verified `11` static files in `dist/`, `0` `functions/`, `0` inline scripts, `0` `dangerouslySetInnerHTML`, and `< 5 MiB` per source file. | **PASS** |

### 8.2 Defense-in-Depth Security Guardrails

- **Zero Arbitrary Code Execution:** Dataset parsers rely strictly on string-aware identifier canonicalization + `ast.parse(..., mode="eval")` + `ast.literal_eval` (zero `eval()`/`exec()`), and `ast_scorer.py` enforces `<= 64 KiB` and `MAX_AST_DEPTH = 16` before `json.loads`.
- **Strict RFC 8259 Finite JSON (`allow_nan=False`):** Every Python telemetry serializer (`curate.py`, `train.py`, `runner.py`, `serve.py`, `sync_dashboard_data.py`) writes with `allow_nan=False` and rejects `NaN`/`Infinity` on read.
- **Strict Browser CSP (`script-src 'self'`):** `dashboard/public/_headers` sets `Content-Security-Policy: default-src 'self'; script-src 'self'; ...; frame-ancestors 'none'; object-src 'none'`, `X-Content-Type-Options: nosniff`, and `X-Frame-Options: DENY` with zero raw HTML sinks in React.
- **Push-Protection & Secret Hygiene:** `publish.py` scans generated Model Cards against credential patterns before upload, `train_2500.jsonl` sanitizes upstream public API-key schema placeholders, and `infra/verify_zero_cost.sh` blocks `.env*`, `.dev.vars*`, keys, and weight blobs.

### 8.3 Verified `$0.00/Month` Zero-Billing Infrastructure Breakdown

None of the services powering ToolForge require attaching a credit card—making surprise cloud charges structurally impossible:

| Layer | Service & Tier | Free-Tier Allowance | ToolForge Footprint | Monthly Cost |
|---|---|---|---|---:|
| **QLoRA SFT & 50-Sample GPU Eval** | Google Colab Free T4 / Kaggle Free `T4 x2` | `~15–30` GPU hrs/wk (`15,109 MiB` VRAM) | `~20–24 min` per full train + eval run | **`$0.00`** |
| **LoRA Adapter & Dataset Hosting** | Hugging Face Hub Public Repos | Unlimited public model/dataset repos | `57.09 MiB` FP16 `safetensors` + `5.1 MiB` JSONL | **`$0.00`** |
| **50-Sample Benchmark Judge** | Local / CI Python AST + `jsonschema` | Unlimited CPU execution (`0` paid API calls) | `< 1 s` per 50-sample evaluation | **`$0.00`** |
| **Live Comparison Workbench** | Cloudflare Pages Free Static Plan (`0` `functions/`) | **Unlimited** static requests & bandwidth; no credit card | `11` static files (`< 0.85 MiB` total) | **`$0.00`** |
| **Optional Live GPU Bridge** | `cloudflared` Quick Tunnel (`*.trycloudflare.com`) | Ephemeral outbound HTTPS tunnel (`0` account needed) | Active only during opt-in Cell 12 sessions | **`$0.00`** |
| **CI/CD Lint, Test & Deploy** | GitHub Actions (`ubuntu-latest`, public repo) | **Unlimited** minutes on public repositories | `~1.5 min` per push/PR | **`$0.00`** |
| **Total Recurring Cost** | | | | **`$0.00 / month`** |

---

## 9. Searchable Tags & Topics Index

`llm` · `fine-tuning` · `qlora` · `lora` · `peft` · `qwen2.5` · `qwen2-5` · `qwen2.5-3b-instruct` · `tool-calling` · `function-calling` · `structured-outputs` · `unsloth` · `bitsandbytes` · `4-bit-nf4` · `trl` · `sft` · `completion-only-loss` · `chatml` · `bfcl` · `berkeley-function-calling-leaderboard` · `ast-evaluation` · `hungarian-algorithm` · `kuhn-munkres` · `json-schema` · `draft-2020-12` · `zero-leakage-curation` · `toolace` · `glaive-function-calling` · `xlam-irrelevance` · `abstention-detection` · `parallel-tool-calls` · `mlops` · `llm-evaluation` · `adversarial-testing` · `prompt-injection-defense` · `huggingface-hub` · `pytorch` · `tesla-t4` · `google-colab` · `fastapi` · `cloudflared-tunnel` · `react-19` · `typescript` · `vite` · `tailwindcss` · `recharts` · `wcag-2.1-aa` · `content-security-policy` · `cloudflare-pages` · `zero-cost-mlops`

---

## License

Released under the [**Apache License 2.0**](https://opensource.org/licenses/Apache-2.0). Curated training and evaluation splits attribute their upstream open-access sources: `Team-ACE/ToolACE` (`Apache-2.0`), `glaiveai/glaive-function-calling-v2` (`apache-2.0`), and `MadeAgents/xlam-irrelevance-7.5k` (`cc-by-4.0`).
