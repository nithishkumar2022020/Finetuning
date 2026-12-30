# Architectural Decision Records (`DECISIONS.md`)

This document records the core architectural, ML systems, evaluation, security, and zero-cost infrastructure decisions governing **ToolForge** ([`README.md`](README.md) · Live Workbench: [`https://toolforge-workbench.pages.dev`](https://toolforge-workbench.pages.dev) · HF Adapter: [`nithishkumar2022020/qwen2.5-3b-toolforge-qlora`](https://huggingface.co/nithishkumar2022020/qwen2.5-3b-toolforge-qlora)). Every decision below was empirically validated against Hugging Face Hub metadata, Qwen2.5 ChatML tokenizer behavior, Tesla T4 (`sm_75`) CUDA/VRAM profiles, Draft 2020-12 JSON Schema rules, and Cloudflare Pages Free Plan invariants (`$0.00/month`).

---

## Decision Index

| ID | Title | Status | Governing Modules / Files |
|---|---|---|---|
| **[ADR-001](#adr-001-multi-source-ungated-hf-dataset-curation--exclusion-of-gated-salesforcexlam-function-calling-60k)** | Multi-Source Ungated HF Dataset Curation & Exclusion of Gated `Salesforce/xlam-function-calling-60k` | Accepted & Verified | `src/toolforge/data/curate.py`, `src/toolforge/data/leakage.py`, `data/processed/*` |
| **[ADR-002](#adr-002-system-embedded-tool-schemas-toolsnone-in-apply_chat_template--causal-name---arguments-json-target)** | System-Embedded Tool Schemas (`tools=None` in `apply_chat_template`) & Causal `"name"` -> `"arguments"` JSON Target | Accepted & Verified | `src/toolforge/prompts.py`, `tests/test_prompts.py` |
| **[ADR-003](#adr-003-dual-mode-deterministic-ast--draft-2020-12-schema-scorer-vs-paid-llm-as-a-judge)** | Dual-Mode Deterministic AST + Draft 2020-12 Schema Scorer vs. Paid LLM-as-a-Judge | Accepted & Verified | `src/toolforge/eval/ast_scorer.py`, `schemas/schemas.json` |
| **[ADR-004](#adr-004-unsloth-4-bit-nf4-qlora-r16-all-7-projections-fp16-on-sm_75-t4--completion-only-loss--native-trl-fallback)** | Unsloth 4-bit `nf4` QLoRA (`r=16`, All 7 Projections, FP16 on `sm_75` T4) + Completion-Only Loss + Native TRL Fallback | Accepted & Verified | `src/toolforge/train.py`, `src/toolforge/config.py`, `notebooks/qwen25_3b_qlora_toolforge.ipynb` |
| **[ADR-005](#adr-005-single-process-with-modeldisable_adapter-toggle-logit-isolation-verified----isolated-vram-subprocess-mode)** | Single-Process `with model.disable_adapter():` Toggle (Logit-Isolation Verified) + `--isolated-vram` Subprocess Mode | Accepted & Verified | `src/toolforge/eval/runner.py`, `src/toolforge/serve.py` |
| **[ADR-006](#adr-006-static-react-19--vite-workbench-on-cloudflare-pages-000mo-vs-gradio-on-hf-spaces-or-google-cloud-run)** | Static React 19 + Vite Workbench on Cloudflare Pages (`$0.00/mo`) vs. Gradio on HF Spaces or Google Cloud Run | Accepted & Verified | `dashboard/`, `.github/workflows/deploy-cloudflare.yml`, `infra/verify_zero_cost.sh` |
| **[ADR-007](#adr-007-ephemeral-loopback-fastapi--cloudflared-quick-tunnel-with-unary-json-post-v1compare)** | Ephemeral Loopback FastAPI + `cloudflared` Quick Tunnel with Unary JSON `POST /v1/compare` | Accepted & Verified | `src/toolforge/serve.py`, `dashboard/src/lib/liveBridge.ts` |
| **[ADR-008](#adr-008-strict-csp-script-src-self--external-theme-initjs-zero-raw-html-sinks--allow_nanfalse-artifacts)** | Strict CSP (`script-src 'self'` + External `/theme-init.js`), Zero Raw HTML Sinks & `allow_nan=False` Artifacts | Accepted & Verified | `dashboard/public/_headers`, `dashboard/public/theme-init.js`, `scripts/sync_dashboard_data.py` |

---

## ADR-001: Multi-Source Ungated HF Dataset Curation & Exclusion of Gated `Salesforce/xlam-function-calling-60k`

- **Status:** Accepted & Verified
- **Context:** ToolForge requires a balanced, high-signal function-calling training corpus and a SHA-256-locked 50-sample held-out evaluation suite spanning four failure-mode slices: `single_tool` (`12`), `multi_tool_selection` (`14`), `parallel_calls` (`12`), and `abstention` (`12`). Dataset downloads must run unattended in automated CI and 1-click Google Colab / Kaggle notebooks without manual web-portal approval or secret tokens.
- **Options Considered:**
  1. Single dataset (`glaiveai/glaive-function-calling-v2` only).
  2. Include `Salesforce/xlam-function-calling-60k` alongside `ToolACE` and `Glaive`.
  3. **Chosen:** Stratified blend of **`Team-ACE/ToolACE`** (`Apache-2.0`, `gated: false`), **`glaiveai/glaive-function-calling-v2`** (`apache-2.0`, `gated: false`), and **`MadeAgents/xlam-irrelevance-7.5k`** (`cc-by-4.0`, `gated: false`), with **`NousResearch/hermes-function-calling-v1`** (`apache-2.0`, `gated: false`) as backup.
- **Decision:** Curate strictly from verified ungated Hugging Face datasets (`ToolACE` + `Glaive v2` + `MadeAgents/xlam-irrelevance-7.5k`, with `hermes-function-calling-v1` fallback), normalize all tool parameter definitions to Draft 2020-12 JSON Schema, deduplicate by canonical SHA-256 digest, and partition `train` / `val` / `test_50` via cluster-disjoint `template_fingerprint` hashing (`seed=42`).
- **Trade-Offs & Consequences:**
  - `Glaive v2` alone under-represents multi-tool parallel invocations and multi-distractor abstentions.
  - Live Hugging Face Hub verification confirmed `Salesforce/xlam-function-calling-60k` is **gated** (`HTTP 403` without manual browser terms acceptance), which breaks unauthenticated CI and turnkey Colab execution.
  - Combining `ToolACE` (rich parallel & 4–8 candidate tool selection), `Glaive v2` (clean typed single-tool calls), and `MadeAgents/xlam-irrelevance-7.5k` (hard near-miss abstentions) delivers 100% unauthenticated programmatic access across all 4 slices (`train_2500.jsonl`: `600/700/600/600`, SHA-256 `7d3cad5c29bf944e97e2b62398338d389a168d69090dc12e2b1547184602c4b0`; `val_150.jsonl`: `36/42/36/36`, SHA-256 `d759ba3c55337fb54f8880e8061d6f83e0c9503edd08beac1e3faf9f082cda20`; `test_50.jsonl`: `12/14/12/12`, SHA-256 `e58c3b0b053f5aa54aacb8cfe92ca40803a57bf3087067825b5ba61b5a1c6c83`) while enforcing zero exact-hash or template-cluster leakage between splits.

---

## ADR-002: System-Embedded Tool Schemas (`tools=None` in `apply_chat_template`) & Causal `"name"` -> `"arguments"` JSON Target

- **Status:** Accepted & Verified
- **Context:** `Qwen/Qwen2.5-3B-Instruct` includes a built-in Jinja chat template branch (`{%- if tools %}`) that instructs the model to emit XML `<tool_call>...</tool_call>` wrappers. Meanwhile, naive canonical serialization (`json.dumps(..., sort_keys=True)`) orders dictionary keys alphabetically across the entire `ToolCall` object, placing `"arguments"` before `"name"`.
- **Options Considered:**
  1. Pass `tools=sample["tools"]` natively into `Qwen/Qwen2.5-3B-Instruct`'s `tokenizer.apply_chat_template(...)`.
  2. Serialize `AVAILABLE_TOOLS` in `system` with `json.dumps(..., sort_keys=True)` on assistant calls (`{"arguments":..., "name":...}`).
  3. **Chosen:** Embed deterministic `AVAILABLE_TOOLS` JSON inside `messages[0]` (`role="system"`), invoke `apply_chat_template(..., tools=None)`, and serialize assistant targets as compact JSON arrays with causal **`"name"` -> sorted `"arguments"`** key order (`[{"name":"...","arguments":{...}}]` or `[]`).
- **Decision:** Centralize prompt construction in `src/toolforge/prompts.py` with `tools=None` in `apply_chat_template` and enforce `{"name": c["name"], "arguments": _canonicalize_json(c["arguments"])}` for all assistant targets across training, batch evaluation, and live FastAPI inference.
- **Trade-Offs & Consequences:**
  - Bypassing Qwen2.5's `{%- if tools %}` XML template eliminates the conflict between `<tool_call>` tags and strict raw JSON array output (`[{"name": ..., "arguments": ...}]`).
  - Alphabetical `sort_keys=True` on top-level `ToolCall` objects forces a left-to-right autoregressive Causal LM to generate argument keys and values *before* conditioning on which function `"name"` it selected. Ordering `"name"` first and recursively sorting inner `"arguments"` keys aligns token generation order with causal semantics while keeping targets 100% deterministic.

---

## ADR-003: Dual-Mode Deterministic AST + Draft 2020-12 Schema Scorer vs. Paid LLM-as-a-Judge

- **Status:** Accepted & Verified
- **Context:** Evaluating Base `Qwen/Qwen2.5-3B-Instruct` against a fine-tuned QLoRA adapter requires separating superficial formatting failures (such as wrapping valid JSON inside ```` ```json ... ``` ```` Markdown fences) from genuine semantic improvements in tool routing, nested parameter adherence, parallel call completeness, and abstention specificity—without incurring paid API costs or judge non-determinism.
- **Options Considered:**
  1. LLM-as-a-Judge via Gemini Flash or GPT-4o-mini.
  2. Naive string exact-match (`pred.strip() == gold.strip()`).
  3. **Chosen:** Zero-cost **BFCL-style Dual-Mode AST & Draft 2020-12 `jsonschema` Evaluator** separating **Mode A (Strict Raw Protocol Validity)** from **Mode B (4-Stage Lenient Extraction + Type-Aware Recursive Leaves + Pure-Python Hungarian 1-to-1 Multiset Argument Micro-F1)**.
- **Decision:** Implement a 100% local, deterministic evaluator (`src/toolforge/eval/ast_scorer.py`) using `json.loads`, `jsonschema.Draft202012Validator`, type-aware recursive leaf flattening, and optimal 1-to-1 bipartite matching (pure-Python Kuhn-Munkres / Hungarian algorithm) for unordered parallel tool calls, emitting granular `AstDiffEntry` diagnostics per sample.
- **Trade-Offs & Consequences:**
  - Paid LLM judges violate reproducibility, risk exceeding the strict `$0.00/month` budget on repeated CI/eval runs, and obscure structural failure categories.
  - Naive string matching unfairly penalizes valid reordered parallel tool calls (`[call_B, call_A]`) or equivalent JSON numeric representations (`10` vs. `10.0` for `number` properties).
  - Reporting Mode A (`strict_json_valid_pct`, `schema_valid_pct`, `strict_exact_call_match_pct`) alongside Mode B (`lenient_parse_valid_pct`, `tool_selection_acc_pct`, `arg_micro_f1_pct`, `abstention_acc_pct`, `exact_call_match_pct`) rigorously proves semantic capability gains beyond Markdown fence removal.

---

## ADR-004: Unsloth 4-bit `nf4` QLoRA (`r=16`, All 7 Projections, FP16 on `sm_75` T4) + Completion-Only Loss + Native TRL Fallback

- **Status:** Accepted & Verified
- **Context:** Fine-tuning `Qwen/Qwen2.5-3B-Instruct` (`3,115,872,256` total parameters, `151,936`-token vocabulary) must complete comfortably within a single free Google Colab / Kaggle Tesla T4 GPU (`15 GiB` VRAM, Turing `sm_75` compute capability without hardware `bfloat16` support) in `~20–24` minutes while compatible with modern `trl >= 0.20` APIs.
- **Options Considered:**
  1. Attention-only LoRA (`q_proj`, `v_proj`) with uniform full-sequence cross-entropy loss.
  2. `bf16=True` QLoRA with `DataCollatorForCompletionOnlyLM`.
  3. **Chosen:** Full 7-module QLoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`; `r=16`, `lora_alpha=32`, `lora_dropout=0`, `bias="none"` = `29,933,568` trainable parameters / `0.960680%`), dynamic T4-safe precision (`fp16 = not torch.cuda.is_bf16_supported()`), `unsloth.chat_templates.train_on_responses_only` primary path (`4,372.82 MiB` peak VRAM), and native TRL prompt-completion (`{"prompt", "completion"}` + `completion_only_loss=True`) CUDA fallback (`6,906.82 MiB` peak VRAM).
- **Decision:** Target all 7 attention + SwiGLU MLP linear projections with `lora_dropout=0`, dynamically dispatch `fp16` vs. `bf16` from GPU capability, and mask 100% of system/schema/user prompt tokens (`labels = -100`) via Unsloth's response-only trainer with an automatic pure-PEFT/TRL fallback path.
- **Trade-Offs & Consequences:**
  - Multi-tool schema adherence relies heavily on SwiGLU MLP projections (`gate/up/down_proj`), while `lora_dropout=0` enables Unsloth's fused Triton cross-entropy kernels, saving `~2.53 GiB` VRAM by avoiding materialization of Qwen2.5's `[2, 2048, 151936]` FP32 logit tensor.
  - Because Tesla T4 (`sm_75`) lacks native `bf16` tensor cores and `trl >= 0.20` removed `DataCollatorForCompletionOnlyLM`, dynamic precision selection + dual-path completion-only loss avoids runtime crashes and concentrates 100% of gradient updates on the assistant JSON tool-call array + `<|im_end|>`.

---

## ADR-005: Single-Process `with model.disable_adapter():` Toggle (Logit-Isolation Verified) + `--isolated-vram` Subprocess Mode

- **Status:** Accepted & Verified
- **Context:** Side-by-side benchmarking and live interactive comparison require running greedy (`temperature=0.0`, `do_sample=False`) inference on both Base `Qwen/Qwen2.5-3B-Instruct` and the QLoRA adapter on a single T4 GPU without silent adapter state leakage or misleading VRAM attribution.
- **Options Considered:**
  1. Load two separate 3B 4-bit models concurrently in GPU memory (`~7.2 GiB` VRAM).
  2. Use `with model.disable_adapter():` blindly without verifying fast-inference kernel compatibility.
  3. **Chosen:** Default single-process `with model.disable_adapter():` guarded at startup by `verify_adapter_disable_isolation` (1-prompt forward-logit check against zeroed-scaling reference logits, auto-falling back to `UNSLOTH_DISABLE_FAST_GENERATION="1"` if needed), paired with `--isolated-vram` sequential child-process mode (`3,580.74 MiB` Base vs. `3,637.83 MiB` FT).
- **Decision:** Run `verify_adapter_disable_isolation` before evaluation or serving whenever sharing one 4-bit backbone with `with model.disable_adapter():`, and support `--isolated-vram` clean-subprocess benchmarking for exact per-model peak memory telemetry.
- **Trade-Offs & Consequences:**
  - Single-process adapter toggling keeps resident GPU memory under `3.64 GiB` and avoids reloading model weights between Base and Fine-Tuned passes in `serve.py`.
  - Startup logit-isolation verification guarantees patched fast-generation kernels never silently leak LoRA weights when disabled, while `--isolated-vram` removes the `+57.09 MiB` resident adapter footprint from Base peak VRAM measurements.

---

## ADR-006: Static React 19 + Vite Workbench on Cloudflare Pages (`$0.00/mo`) vs. Gradio on HF Spaces or Google Cloud Run

- **Status:** Accepted & Verified
- **Context:** The ToolForge Comparison Workbench must remain globally accessible 24/7 with zero cold-start latency, rich interactive side-by-side AST diff exploration across all 50 held-out samples, and a guaranteed `$0.00/month` hosting bill with zero surprise-charge exposure.
- **Options Considered:**
  1. Gradio app on Hugging Face Spaces Free CPU tier.
  2. Containerized FastAPI + React on Google Cloud Run (`min-instances=0`).
  3. **Chosen:** Static **React 19 + TypeScript + Vite + Tailwind + Recharts** application deployed via Direct Upload to **Cloudflare Pages Free Plan** (`wrangler pages deploy`, zero `functions/`).
- **Decision:** Build the Comparison Workbench as a 100% static single-page application consuming schema-validated JSON artifacts (`dashboard/public/data/*.json`) and deploy via `cloudflare/wrangler-action@v3` Direct Upload with `infra/verify_zero_cost.sh` enforcing the absence of `functions/`, `< 20,000` files, and `< 25 MiB` per file.
- **Trade-Offs & Consequences:**
  - Free HF Spaces hibernate after inactivity (`30–90s` cold-start delay) and constrain custom keyboard-navigable AST diff UIs; Cloud Run requires an active GCP billing account and container registry maintenance.
  - Cloudflare Pages Free Plan requires **no credit card**, serves unmetered static bandwidth and HTTP requests globally in `< 50 ms` at `$0.00/month`, and eliminates Pages Functions quota consumption (`100k/day`) by forbidding `functions/`.

---

## ADR-007: Ephemeral Loopback FastAPI + `cloudflared` Quick Tunnel with Unary JSON `POST /v1/compare`

- **Status:** Accepted & Verified
- **Context:** While the static Cloudflare Pages Workbench provides instant 24/7 exploration of pre-computed T4 benchmark telemetry, users running the Colab/Kaggle GPU notebook also benefit from testing custom tool schemas and ad-hoc prompts live against both Base and QLoRA models at `$0.00` cost.
- **Options Considered:**
  1. Paid persistent GPU endpoint (Hugging Face Inference Endpoints / RunPod / Modal).
  2. Server-Sent Events (`text/event-stream`) token streaming over `cloudflared` Quick Tunnel.
  3. **Chosen:** Loopback-bound FastAPI (`127.0.0.1:8000`) inside Cell 12 of the Colab/Kaggle notebook exposed on demand via `cloudflared tunnel --url http://127.0.0.1:8000` (`https://*.trycloudflare.com`), using atomic unary JSON `POST /v1/compare` (`<= 32 KiB` body cap, `asyncio.Semaphore(1)`, `12 req/60s` rate limit).
- **Decision:** Expose an optional hardened FastAPI live bridge (`src/toolforge/serve.py`) bound strictly to `127.0.0.1:8000` and tunneled via ephemeral `cloudflared` Quick Tunnels, returning unary `CompareResponse` payloads with full Mode A + Mode B AST diagnostics.
- **Trade-Offs & Consequences:**
  - Persistent cloud GPUs violate the `$0.00/month` invariant, and `cloudflared` Quick Tunnels buffer chunked SSE streams unpredictably.
  - Because compact 3B JSON tool-call completions (`15–60` tokens) finish in `~250–550 ms` on a Tesla T4, atomic unary JSON responses are fast, deterministic over Quick Tunnels, protected by single-flight `asyncio.Semaphore(1)` GPU serialization, and gracefully decoupled when no Colab session is active.

---

## ADR-008: Strict CSP (`script-src 'self'` + External `/theme-init.js`), Zero Raw HTML Sinks & `allow_nan=False` Artifacts

- **Status:** Accepted & Verified
- **Context:** Adversarial function-calling benchmarks deliberately include `<script>alert('xss')</script>` and `onerror=` payloads inside `user_query` and raw LLM outputs, while T4 FP16 AMP `GradScaler` overflow steps can transiently produce `NaN` or `Infinity` in `grad_norm` telemetry—which breaks RFC 8259 browser `JSON.parse()`.
- **Options Considered:**
  1. Allow `'unsafe-inline'` in `script-src` for flash-free dark/light theme initialization and use regex-based HTML syntax highlighting.
  2. **Chosen:** Move pre-paint theme hydration into external synchronous `dashboard/public/theme-init.js` so `dashboard/public/_headers` enforces `script-src 'self'` with **zero `'unsafe-inline'`**, ban `dangerouslySetInnerHTML` / `innerHTML` across all UI code, and enforce `json.dumps(..., allow_nan=False)` + `math.isfinite(...)` sanitization across all Python artifact writers.
- **Decision:** Enforce defense-in-depth across both telemetry generation and browser rendering: strict `Content-Security-Policy` (`default-src 'self'; script-src 'self'; frame-ancestors 'none'; object-src 'none'`), external `/theme-init.js`, pure React text-node JSON syntax tokenization, `connect-src` parity with `validateBridgeUrl`, and strict RFC 8259 finite-float serialization (`allow_nan=False`), audited in CI by `infra/verify_zero_cost.sh`.
- **Trade-Offs & Consequences:**
  - Externalizing `/theme-init.js` adds one tiny cached `< 1 KiB` same-origin request while eliminating `'unsafe-inline'` from `script-src`.
  - Combining React text-node rendering (`0` raw HTML sinks), strict CSP headers, and `allow_nan=False` JSON serialization prevents stored/reflected XSS from untrusted model outputs and guarantees browser-parseable telemetry across every training and evaluation run.
