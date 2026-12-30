import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { WorkbenchErrorBoundary } from "../components/WorkbenchErrorBoundary";
import type {
  BenchmarkReport,
  SampleEvaluation,
  TrainingMetrics,
} from "../types/schemas";

export const TEST_SHA256 =
  "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0";

export function makeSampleFixture(
  overrides: Partial<SampleEvaluation> = {},
): SampleEvaluation {
  return {
    id: "tf_test_001",
    slice: "single_tool",
    user_query: "Fetch Q3 quarterly revenue and EPS for NVDA.",
    tools: [
      {
        name: "get_equity_fundamentals",
        description:
          "Retrieve quarterly or annual financial metrics for a ticker.",
        parameters: {
          type: "object",
          properties: {
            ticker: { type: "string" },
            period: { type: "string", enum: ["Q1", "Q2", "Q3", "Q4", "FY"] },
          },
          required: ["ticker", "period"],
          additionalProperties: false,
        },
      },
    ],
    expected_calls: [
      {
        name: "get_equity_fundamentals",
        arguments: { ticker: "NVDA", period: "Q3" },
      },
    ],
    base_output: {
      raw_text:
        '```json\n[{"name": "get_equity_fundamentals", "arguments": {"ticker": "NVDA"}}]\n```',
      strict_json_valid: false,
      strict_schema_valid: false,
      lenient_extracted_calls: [
        {
          name: "get_equity_fundamentals",
          arguments: { ticker: "NVDA" },
        },
      ],
      lenient_extraction_mode: "markdown_fence",
      schema_errors: ["'period' is a required property"],
      tool_selection_match: true,
      arg_tp: 1,
      arg_fp: 0,
      arg_fn: 1,
      arg_f1_pct: 66.7,
      exact_call_match: false,
      ast_diff: [
        {
          call_index: 0,
          tool_name: "get_equity_fundamentals",
          path: "arguments.ticker",
          status: "match",
          expected: "NVDA",
          actual: "NVDA",
        },
        {
          call_index: 0,
          tool_name: "get_equity_fundamentals",
          path: "arguments.period",
          status: "missing_key",
          expected: "Q3",
          actual: undefined,
        },
      ],
      latency_ms: 412.4,
      generated_tokens: 34,
    },
    finetuned_output: {
      raw_text:
        '[{"name":"get_equity_fundamentals","arguments":{"ticker":"NVDA","period":"Q3"}}]',
      strict_json_valid: true,
      strict_schema_valid: true,
      lenient_extracted_calls: [
        {
          name: "get_equity_fundamentals",
          arguments: { ticker: "NVDA", period: "Q3" },
        },
      ],
      lenient_extraction_mode: "raw_json",
      schema_errors: [],
      tool_selection_match: true,
      arg_tp: 2,
      arg_fp: 0,
      arg_fn: 0,
      arg_f1_pct: 100.0,
      exact_call_match: true,
      ast_diff: [
        {
          call_index: 0,
          tool_name: "get_equity_fundamentals",
          path: "arguments.ticker",
          status: "match",
          expected: "NVDA",
          actual: "NVDA",
        },
        {
          call_index: 0,
          tool_name: "get_equity_fundamentals",
          path: "arguments.period",
          status: "match",
          expected: "Q3",
          actual: "Q3",
        },
      ],
      latency_ms: 288.2,
      generated_tokens: 24,
    },
    outcome: "fixed",
    ...overrides,
  };
}

export function makeBenchmarkReportFixture(
  isPlaceholder = false,
): BenchmarkReport {
  return {
    metadata: {
      is_placeholder: isPlaceholder,
      report_version: "1.0.0",
      evaluated_at: "2026-12-29T12:00:00Z",
      base_model: "Qwen/Qwen2.5-3B-Instruct",
      quantized_model_id: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
      adapter_repo: "nithishkumar2022020/qwen25-3b-toolforge-qlora",
      gpu_name: "Tesla T4",
      quantization: "nf4-4bit",
      decoding: {
        do_sample: false,
        temperature: 0.0,
        max_new_tokens: 512,
        warmup_samples: 3,
      },
      sample_count: 50,
      test_set_sha256: TEST_SHA256,
    },
    summary: {
      base: {
        strict_json_valid_pct: 48.0,
        schema_valid_pct: 44.0,
        strict_exact_call_match_pct: 40.0,
        lenient_parse_valid_pct: 82.0,
        tool_selection_acc_pct: 72.0,
        arg_micro_precision_pct: 74.5,
        arg_micro_recall_pct: 68.0,
        arg_micro_f1_pct: 71.1,
        abstention_acc_pct: 60.0,
        exact_call_match_pct: 54.0,
        latency_p50_ms: 420.0,
        latency_p95_ms: 690.0,
        tokens_per_sec: 38.4,
        peak_vram_mb: 2890.4,
      },
      finetuned: {
        strict_json_valid_pct: 98.0,
        schema_valid_pct: 96.0,
        strict_exact_call_match_pct: 88.0,
        lenient_parse_valid_pct: 98.0,
        tool_selection_acc_pct: 94.0,
        arg_micro_precision_pct: 95.2,
        arg_micro_recall_pct: 93.8,
        arg_micro_f1_pct: 94.5,
        abstention_acc_pct: 90.0,
        exact_call_match_pct: 88.0,
        latency_p50_ms: 295.0,
        latency_p95_ms: 480.0,
        tokens_per_sec: 46.2,
        peak_vram_mb: 3012.8,
      },
      deltas: {
        strict_json_valid_pct: 50.0,
        schema_valid_pct: 52.0,
        strict_exact_call_match_pct: 48.0,
        lenient_parse_valid_pct: 16.0,
        tool_selection_acc_pct: 22.0,
        arg_micro_precision_pct: 20.7,
        arg_micro_recall_pct: 25.8,
        arg_micro_f1_pct: 23.4,
        abstention_acc_pct: 30.0,
        exact_call_match_pct: 34.0,
        latency_p50_ms: -125.0,
        latency_p95_ms: -210.0,
        tokens_per_sec: 7.8,
        peak_vram_mb: 122.4,
      },
      outcomes: {
        fixed: 18,
        both_pass: 26,
        both_fail: 5,
        regressed: 1,
      },
    },
    by_slice: {
      single_tool: {
        sample_count: 15,
        base: {
          strict_json_valid_pct: 53.3,
          schema_valid_pct: 46.7,
          lenient_parse_valid_pct: 86.7,
          tool_selection_acc_pct: 86.7,
          arg_micro_f1_pct: 78.4,
          exact_call_match_pct: 66.7,
          latency_p50_ms: 380.0,
        },
        finetuned: {
          strict_json_valid_pct: 100.0,
          schema_valid_pct: 100.0,
          lenient_parse_valid_pct: 100.0,
          tool_selection_acc_pct: 100.0,
          arg_micro_f1_pct: 96.8,
          exact_call_match_pct: 93.3,
          latency_p50_ms: 265.0,
        },
        deltas: {
          strict_json_valid_pct: 46.7,
          schema_valid_pct: 53.3,
          lenient_parse_valid_pct: 13.3,
          tool_selection_acc_pct: 13.3,
          arg_micro_f1_pct: 18.4,
          exact_call_match_pct: 26.6,
          latency_p50_ms: -115.0,
        },
        outcomes: { fixed: 4, both_pass: 10, both_fail: 1, regressed: 0 },
      },
      multi_tool_selection: {
        sample_count: 15,
        base: {
          strict_json_valid_pct: 46.7,
          schema_valid_pct: 40.0,
          lenient_parse_valid_pct: 80.0,
          tool_selection_acc_pct: 66.7,
          arg_micro_f1_pct: 69.2,
          exact_call_match_pct: 46.7,
          latency_p50_ms: 430.0,
        },
        finetuned: {
          strict_json_valid_pct: 93.3,
          schema_valid_pct: 93.3,
          lenient_parse_valid_pct: 93.3,
          tool_selection_acc_pct: 93.3,
          arg_micro_f1_pct: 93.5,
          exact_call_match_pct: 86.7,
          latency_p50_ms: 305.0,
        },
        deltas: {
          strict_json_valid_pct: 46.6,
          schema_valid_pct: 53.3,
          lenient_parse_valid_pct: 13.3,
          tool_selection_acc_pct: 26.6,
          arg_micro_f1_pct: 24.3,
          exact_call_match_pct: 40.0,
          latency_p50_ms: -125.0,
        },
        outcomes: { fixed: 7, both_pass: 6, both_fail: 1, regressed: 1 },
      },
      parallel_calls: {
        sample_count: 10,
        base: {
          strict_json_valid_pct: 40.0,
          schema_valid_pct: 40.0,
          lenient_parse_valid_pct: 70.0,
          tool_selection_acc_pct: 60.0,
          arg_micro_f1_pct: 64.0,
          exact_call_match_pct: 40.0,
          latency_p50_ms: 520.0,
        },
        finetuned: {
          strict_json_valid_pct: 100.0,
          schema_valid_pct: 90.0,
          lenient_parse_valid_pct: 100.0,
          tool_selection_acc_pct: 90.0,
          arg_micro_f1_pct: 92.4,
          exact_call_match_pct: 80.0,
          latency_p50_ms: 360.0,
        },
        deltas: {
          strict_json_valid_pct: 60.0,
          schema_valid_pct: 50.0,
          lenient_parse_valid_pct: 30.0,
          tool_selection_acc_pct: 30.0,
          arg_micro_f1_pct: 28.4,
          exact_call_match_pct: 40.0,
          latency_p50_ms: -160.0,
        },
        outcomes: { fixed: 4, both_pass: 4, both_fail: 2, regressed: 0 },
      },
      abstention: {
        sample_count: 10,
        base: {
          strict_json_valid_pct: 50.0,
          schema_valid_pct: 50.0,
          lenient_parse_valid_pct: 90.0,
          tool_selection_acc_pct: 60.0,
          arg_micro_f1_pct: null,
          exact_call_match_pct: 60.0,
          latency_p50_ms: 290.0,
        },
        finetuned: {
          strict_json_valid_pct: 100.0,
          schema_valid_pct: 100.0,
          lenient_parse_valid_pct: 100.0,
          tool_selection_acc_pct: 90.0,
          arg_micro_f1_pct: null,
          exact_call_match_pct: 90.0,
          latency_p50_ms: 180.0,
        },
        deltas: {
          strict_json_valid_pct: 50.0,
          schema_valid_pct: 50.0,
          lenient_parse_valid_pct: 10.0,
          tool_selection_acc_pct: 30.0,
          arg_micro_f1_pct: null,
          exact_call_match_pct: 30.0,
          latency_p50_ms: -110.0,
        },
        outcomes: { fixed: 3, both_pass: 6, both_fail: 1, regressed: 0 },
      },
    },
    samples: [
      makeSampleFixture(),
      makeSampleFixture({
        id: "tf_test_002",
        slice: "abstention",
        user_query: "Write a short haiku about autumn leaves.",
        expected_calls: [],
        base_output: {
          raw_text: "[]",
          strict_json_valid: true,
          strict_schema_valid: true,
          lenient_extracted_calls: [],
          lenient_extraction_mode: "raw_json",
          schema_errors: [],
          tool_selection_match: true,
          arg_tp: 0,
          arg_fp: 0,
          arg_fn: 0,
          arg_f1_pct: 100.0,
          exact_call_match: true,
          ast_diff: [],
          latency_ms: 195.0,
          generated_tokens: 3,
        },
        finetuned_output: {
          raw_text: "[]",
          strict_json_valid: true,
          strict_schema_valid: true,
          lenient_extracted_calls: [],
          lenient_extraction_mode: "raw_json",
          schema_errors: [],
          tool_selection_match: true,
          arg_tp: 0,
          arg_fp: 0,
          arg_fn: 0,
          arg_f1_pct: 100.0,
          exact_call_match: true,
          ast_diff: [],
          latency_ms: 150.0,
          generated_tokens: 3,
        },
        outcome: "both_pass",
      }),
    ],
  };
}

export function makeTrainingMetricsFixture(
  isPlaceholder = false,
): TrainingMetrics {
  return {
    is_placeholder: isPlaceholder,
    run_id: "toolforge-qwen25-3b-qlora-20261229",
    created_at: "2026-12-29T11:15:00Z",
    base_model: "Qwen/Qwen2.5-3B-Instruct",
    quantized_model_id: "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
    adapter_repo_id: "nithishkumar2022020/qwen25-3b-toolforge-qlora",
    seed: 3407,
    gpu_name: "Tesla T4",
    compute_dtype: "float16",
    wall_time_sec: 1485,
    peak_train_vram_mb: 5842.6,
    dataset_stats: {
      train_samples: 2500,
      val_samples: 150,
      train_sha256:
        "1111111111111111111111111111111111111111111111111111111111111111",
      val_sha256:
        "2222222222222222222222222222222222222222222222222222222222222222",
    },
    hyperparameters: {
      per_device_train_batch_size: 2,
      gradient_accumulation_steps: 8,
      effective_batch_size: 16,
      learning_rate: 2e-4,
      lr_scheduler_type: "cosine",
      warmup_ratio: 0.05,
      warmup_steps: 8,
      num_train_epochs: 1,
      weight_decay: 0.01,
      max_grad_norm: 1.0,
      optim: "adamw_8bit",
      max_seq_length: 2048,
      completion_only_loss: true,
    },
    lora_config: {
      r: 16,
      lora_alpha: 32,
      lora_dropout: 0.0,
      bias: "none",
      target_modules: [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
      ],
      trainable_params: 29_933_568,
      total_params: 3_115_872_256,
      trainable_pct: 0.96,
    },
    train_steps: [
      { step: 10, epoch: 0.06, loss: 1.1842, grad_norm: 0.842, lr: 1.95e-4 },
      { step: 50, epoch: 0.32, loss: 0.4215, grad_norm: 0.418, lr: 1.52e-4 },
      { step: 100, epoch: 0.64, loss: 0.2194, grad_norm: 0.295, lr: 7.4e-5 },
      { step: 156, epoch: 1.0, loss: 0.1488, grad_norm: 0.212, lr: 2.1e-6 },
    ],
    eval_steps: [
      { step: 50, epoch: 0.32, eval_loss: 0.4512 },
      { step: 100, epoch: 0.64, eval_loss: 0.2468 },
      { step: 156, epoch: 1.0, eval_loss: 0.1821 },
    ],
  };
}

describe("Workbench <App /> Phase 10 Single-Purpose Chapters", () => {
  beforeEach(() => {
    window.history.replaceState({}, "", "/");
  });

  it("renders minimal TopCommandBar with <nav aria-label='Page Chapters'>, exact 7 links, #theme-toggle-btn, #open-live-drawer-btn ('Try Prompt'), and zero Colab/HF links in <header>", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const header = container.querySelector<HTMLElement>("header.topbar")!;
    expect(header).not.toBeNull();
    expect(header.querySelector(".brand-title")).toHaveTextContent("ToolForge");
    expect(header.querySelector(".brand-sub")).toBeNull();

    const navRail = screen.getByRole("navigation", {
      name: "Page Chapters",
    });
    expect(navRail).toHaveClass("nav-jump-rail");

    const links = within(navRail).getAllByRole("link");
    expect(links).toHaveLength(7);
    expect(links.map((l) => [l.textContent, l.getAttribute("href")])).toEqual([
      ["Welcome", "#welcome"],
      ["Before & After", "#before-after"],
      ["Scoreboard", "#scoreboard"],
      ["50 Prompts", "#forensic-50"],
      ["Scenarios", "#scenarios"],
      ["Training", "#training"],
      ["Try It", "#try-it"],
    ]);

    expect(
      header.querySelector<HTMLButtonElement>("#theme-toggle-btn"),
    ).not.toBeNull();

    const tryPromptBtn = header.querySelector<HTMLButtonElement>(
      "#open-live-drawer-btn",
    );
    expect(tryPromptBtn).not.toBeNull();
    expect(tryPromptBtn).toHaveTextContent("Try Prompt");

    // External Colab & Hugging Face links live exclusively in Chapter 7 (#try-it), never in <header>
    expect(
      header.querySelectorAll(
        'a[href*="colab.research.google.com"], a[href*="huggingface.co"]',
      ),
    ).toHaveLength(0);
  });

  it("renders Chapter 1 (#welcome.welcome-stage) as an uncluttered Welcome screen with zero <pre> code blocks and zero #provenance-banner", () => {
    const report = makeBenchmarkReportFixture(true);
    const metrics = makeTrainingMetricsFixture(true);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const welcomeStage = container.querySelector<HTMLElement>(
      "section#welcome.welcome-stage",
    )!;
    expect(welcomeStage).not.toBeNull();

    expect(
      within(welcomeStage).getByRole("heading", {
        level: 1,
        name: "Small AI models break APIs. ToolForge fixes that.",
      }),
    ).toBeInTheDocument();

    const lead = welcomeStage.querySelector(".welcome-lead");
    expect(lead).not.toBeNull();
    expect(lead!.textContent).toContain("Out-of-the-box 3B open-source models");
    expect(lead!.textContent).toContain("44% to 96%");

    const stepCards = welcomeStage.querySelectorAll<HTMLElement>(
      ".welcome-step-card",
    );
    expect(stepCards).toHaveLength(3);
    expect(stepCards[0].textContent).toContain("01");
    expect(stepCards[0].textContent).toContain("See Before vs. After");
    expect(stepCards[1].textContent).toContain("02");
    expect(stepCards[1].textContent).toContain("Browse All 50 Prompts");
    expect(stepCards[2].textContent).toContain("03");
    expect(stepCards[2].textContent).toContain("Train or Test Your Own");

    // Zero buttons inside step cards
    for (const card of stepCards) {
      expect(card.querySelectorAll("button, a")).toHaveLength(0);
    }

    const startBtn = welcomeStage.querySelector<HTMLButtonElement>(
      "#welcome-start-btn",
    );
    expect(startBtn).not.toBeNull();
    expect(startBtn).toHaveTextContent("Start Exploring ↓");
    fireEvent.click(startBtn!);

    const jumpPromptsBtn = welcomeStage.querySelector<HTMLElement>(
      "#welcome-jump-prompts-btn",
    );
    expect(jumpPromptsBtn).not.toBeNull();
    expect(jumpPromptsBtn).toHaveTextContent(
      "Jump straight to all 50 prompts ↓",
    );
    fireEvent.click(jumpPromptsBtn!);

    // Strict Screen 1 restraint: ZERO <pre> blocks and ZERO #provenance-banner inside #welcome
    expect(welcomeStage.querySelectorAll("pre")).toHaveLength(0);
    expect(welcomeStage.querySelector("#provenance-banner")).toBeNull();
  });

  it("renders all 7 single-purpose chapters in exact vertical order and keeps #outcome-matrix strictly unique", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const chapterSections = Array.from(
      container.querySelectorAll<HTMLElement>("main#main-workbench > section"),
    );
    expect(chapterSections.map((s) => s.id)).toEqual([
      "welcome",
      "before-after",
      "scoreboard",
      "forensic-50",
      "scenarios",
      "training",
      "try-it",
    ]);

    // Only ONE #outcome-matrix exists in the entire document (inside Chapter 4 #forensic-50)
    const outcomeMatrices = container.querySelectorAll("#outcome-matrix");
    expect(outcomeMatrices).toHaveLength(1);
    expect(
      container.querySelector("#forensic-50 #outcome-matrix"),
    ).not.toBeNull();
    expect(container.querySelector("#scenarios #outcome-matrix")).toBeNull();
  });

  it("renders Chapter 2 (#before-after.chapter-section) with 4 scenario tabs and opens active sample in #forensic-50 via #hero-inspect-diff-btn", () => {
    const baseReport = makeBenchmarkReportFixture(false);
    const report: BenchmarkReport = {
      ...baseReport,
      samples: [
        makeSampleFixture({
          id: "tf_test_024",
          slice: "multi_tool_selection",
          user_query: "Search flights from SFO to NRT departing May 12.",
          base_output: {
            ...baseReport.samples[0].base_output,
            raw_text:
              '[{"name":"get_equity_fundamentals","arguments":{"ticker":"NVDA","period":"Q3","_inferred_locale":"en-US"}}]',
            strict_json_valid: true,
            strict_schema_valid: false,
            lenient_extraction_mode: "raw_json",
            ast_diff: [
              {
                call_index: 0,
                tool_name: "get_equity_fundamentals",
                path: "arguments._inferred_locale",
                status: "extra_key",
                expected: undefined,
                actual: "en-US",
              },
            ],
          },
          outcome: "fixed",
        }),
        makeSampleFixture({
          id: "tf_test_009",
          slice: "single_tool",
          user_query: "Fetch Q3 quarterly revenue and EPS for NVDA.",
          outcome: "fixed",
        }),
        makeSampleFixture({
          id: "tf_test_034",
          slice: "parallel_calls",
          user_query: "Compare Q3 revenue for NVDA and AMD in parallel.",
          base_output: {
            ...baseReport.samples[0].base_output,
            raw_text:
              '[{"name":"get_equity_fundamentals","arguments":{"ticker":"NVDA","period":"Q3"}}]',
            strict_json_valid: true,
            strict_schema_valid: true,
            lenient_extraction_mode: "raw_json",
            ast_diff: [
              {
                call_index: 1,
                tool_name: "get_equity_fundamentals",
                path: "call[1]",
                status: "missing_call",
                expected: "get_equity_fundamentals",
                actual: undefined,
              },
            ],
          },
          outcome: "fixed",
        }),
        makeSampleFixture({
          id: "tf_test_047",
          slice: "abstention",
          user_query: "Write a short haiku about autumn leaves.",
          expected_calls: [],
          base_output: {
            ...baseReport.samples[0].base_output,
            raw_text:
              '[{"name":"get_equity_fundamentals","arguments":{"ticker":"LEAF","period":"Q3"}}]',
            strict_json_valid: true,
            strict_schema_valid: true,
            lenient_extraction_mode: "raw_json",
            exact_call_match: false,
            ast_diff: [
              {
                call_index: 0,
                tool_name: "get_equity_fundamentals",
                path: "call[0]",
                status: "extra_call",
                expected: undefined,
                actual: "get_equity_fundamentals",
              },
            ],
          },
          finetuned_output: {
            ...baseReport.samples[1].finetuned_output,
            raw_text: "[]",
            strict_json_valid: true,
            strict_schema_valid: true,
            lenient_extracted_calls: [],
            lenient_extraction_mode: "raw_json",
            exact_call_match: true,
            ast_diff: [],
          },
          outcome: "fixed",
        }),
      ],
    };
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const beforeAfterSection = container.querySelector<HTMLElement>(
      "section#before-after.chapter-section",
    )!;
    expect(beforeAfterSection).not.toBeNull();
    expect(
      within(beforeAfterSection).getByRole("heading", {
        level: 2,
        name: "Before vs. after fine-tuning.",
      }),
    ).toBeInTheDocument();

    const heroDemo = beforeAfterSection.querySelector<HTMLElement>(
      "#hero-interactive-demo",
    )!;
    expect(heroDemo).not.toBeNull();

    const tabs = within(heroDemo).getAllByRole("tab");
    expect(tabs).toHaveLength(4);
    expect(tabs[0]).toHaveTextContent("1. Fake Fields");
    expect(tabs[1]).toHaveTextContent("2. Chatty Text");
    expect(tabs[2]).toHaveTextContent("3. Parallel Calls");
    expect(tabs[3]).toHaveTextContent("4. Knowing When to Refuse");

    expect(tabs[0]).toHaveAttribute("aria-selected", "true");
    expect(heroDemo.textContent).toContain("SFO to NRT");

    fireEvent.click(tabs[1]);
    expect(tabs[1]).toHaveAttribute("aria-selected", "true");
    expect(heroDemo.textContent).toContain("NVDA");

    fireEvent.click(tabs[2]);
    expect(tabs[2]).toHaveAttribute("aria-selected", "true");
    expect(heroDemo.textContent).toContain("NVDA and AMD in parallel");

    fireEvent.click(tabs[3]);
    expect(tabs[3]).toHaveAttribute("aria-selected", "true");
    expect(heroDemo.textContent).toContain("haiku about autumn leaves");

    const inspectBtn = beforeAfterSection.querySelector<HTMLButtonElement>(
      "#hero-inspect-diff-btn",
    )!;
    expect(inspectBtn).not.toBeNull();
    expect(inspectBtn).toHaveTextContent(
      "Open this prompt in the 50-Prompt Explorer ↓",
    );
    fireEvent.click(inspectBtn);

    const forensicSection =
      container.querySelector<HTMLElement>("#forensic-50")!;
    expect(
      forensicSection.querySelector(
        '.sample-row-btn[data-sample-id="tf_test_047"][aria-current="true"]',
      ),
    ).not.toBeNull();

    // Clicking Welcome's jump prompts CTA selects preferred fixed sample tf_test_024
    const jumpPromptsBtn = container.querySelector<HTMLElement>(
      "#welcome-jump-prompts-btn",
    )!;
    fireEvent.click(jumpPromptsBtn);
    expect(
      forensicSection.querySelector(
        '.sample-row-btn[data-sample-id="tf_test_024"][aria-current="true"]',
      ),
    ).not.toBeNull();
  });

  it("renders Chapter 3 (#scoreboard.chapter-section) with 6 KPI cards, .kpi-meaning explanations, and LoRA trainable params 29,933,568", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const scoreboardSection = container.querySelector<HTMLElement>(
      "section#scoreboard.chapter-section",
    )!;
    expect(scoreboardSection).not.toBeNull();
    expect(
      within(scoreboardSection).getByRole("heading", {
        level: 2,
        name: "Overall scoreboard.",
      }),
    ).toBeInTheDocument();

    const kpiStrip = scoreboardSection.querySelector<HTMLElement>("#kpi-strip")!;
    expect(kpiStrip).not.toBeNull();

    const articles = within(kpiStrip).getAllByRole("article");
    expect(articles).toHaveLength(6);

    const expectedLabels = [
      "Strict Schema Validity",
      "Exact Call Match (AST)",
      "Argument Micro-F1",
      "Abstention Specificity",
      "p50 / p95 Latency",
      "Peak VRAM & LoRA Params",
    ];
    for (const label of expectedLabels) {
      expect(within(kpiStrip).getByText(label)).toBeInTheDocument();
    }

    expect(kpiStrip.querySelectorAll(".kpi-card .kpi-meaning")).toHaveLength(6);
    expect(
      within(kpiStrip).getByText(/29,933,568 params \(0\.96%\)/),
    ).toBeInTheDocument();
  });

  it("renders Chapter 4 (#forensic-50.chapter-section) in Clean Human View by default and expands technical AST & schemas on toggle", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const forensicSection = container.querySelector<HTMLElement>(
      "section#forensic-50.chapter-section",
    )!;
    expect(forensicSection).not.toBeNull();
    expect(
      within(forensicSection).getByRole("heading", {
        level: 2,
        name: "Compare all 50 test prompts.",
      }),
    ).toBeInTheDocument();

    const toggleTechBtn = forensicSection.querySelector<HTMLButtonElement>(
      "#toggle-tech-details-btn",
    )!;
    const techDrawer = forensicSection.querySelector<HTMLDivElement>(
      "#tech-details-drawer",
    )!;

    expect(toggleTechBtn).toHaveAttribute("aria-expanded", "false");
    expect(toggleTechBtn).toHaveTextContent(
      "Show Technical AST & API Schemas",
    );
    expect(techDrawer.hidden).toBe(true);
    expect(forensicSection.querySelectorAll("table.ast-table")).toHaveLength(0);
    expect(forensicSection.querySelectorAll(".diagnostic-pills")).toHaveLength(
      0,
    );

    fireEvent.click(toggleTechBtn);

    expect(toggleTechBtn).toHaveAttribute("aria-expanded", "true");
    expect(toggleTechBtn).toHaveTextContent(
      "Hide Technical AST & API Schemas",
    );
    expect(techDrawer.hidden).toBe(false);
    expect(
      forensicSection.querySelectorAll("table.ast-table").length,
    ).toBeGreaterThan(0);
    expect(forensicSection.querySelectorAll(".diagnostic-pills")).toHaveLength(
      2,
    );
  });

  it("renders Chapter 5 (#scenarios.chapter-section) with 'N/A (0 expected args)' for abstention when 'arg_micro_f1_pct' is selected", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const scenariosSection = container.querySelector<HTMLElement>(
      "section#scenarios.chapter-section",
    )!;
    expect(scenariosSection).not.toBeNull();
    expect(
      within(scenariosSection).getByRole("heading", {
        level: 2,
        name: "Accuracy by scenario.",
      }),
    ).toBeInTheDocument();

    const metricSelect = scenariosSection.querySelector<HTMLSelectElement>(
      "#slice-metric-select",
    )!;
    expect(metricSelect).not.toBeNull();

    fireEvent.change(metricSelect, {
      target: { value: "arg_micro_f1_pct" },
    });
    expect(metricSelect.value).toBe("arg_micro_f1_pct");

    const sliceTable = within(scenariosSection).getByRole("table", {
      name: "Per-Slice Metric Breakdown",
    });
    const rows = within(sliceTable).getAllByRole("row");
    const abstentionRow = rows.find((row) =>
      row.textContent?.includes("abstention"),
    );
    expect(abstentionRow).toBeDefined();

    const cells = within(abstentionRow!).getAllByRole("cell");
    expect(cells[1]).toHaveTextContent("N/A (0 expected args)");
    expect(cells[2]).toHaveTextContent("N/A (0 expected args)");
    expect(cells[3]).toHaveTextContent("N/A (0 expected args)");
    expect(abstentionRow!.textContent).not.toContain("0.0%");
    expect(abstentionRow!.textContent).not.toContain("NaN%");
  });

  it("renders Chapter 6 (#training.chapter-section) with h2 'Training curve.' and Cosine LR / Grad Norm overlay switch", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const trainingSection = container.querySelector<HTMLElement>(
      "section#training.chapter-section",
    )!;
    expect(trainingSection).not.toBeNull();
    expect(
      within(trainingSection).getByRole("heading", {
        level: 2,
        name: "Training curve.",
      }),
    ).toBeInTheDocument();

    const lrBtn = within(trainingSection).getByRole("button", {
      name: /Cosine LR/i,
    });
    const gradBtn = within(trainingSection).getByRole("button", {
      name: /Grad Norm/i,
    });

    expect(lrBtn).toHaveAttribute("aria-pressed", "true");
    expect(gradBtn).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(gradBtn);
    expect(gradBtn).toHaveAttribute("aria-pressed", "true");
    expect(lrBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("renders Chapter 7 (#try-it.chapter-section) with #try-open-drawer-btn, Colab & Hugging Face links, and #provenance-banner", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const trySection = container.querySelector<HTMLElement>(
      "section#try-it.chapter-section",
    )!;
    expect(trySection).not.toBeNull();
    expect(
      within(trySection).getByRole("heading", {
        level: 2,
        name: "Run it yourself or verify the dataset.",
      }),
    ).toBeInTheDocument();

    const tryOpenBtn = trySection.querySelector<HTMLButtonElement>(
      "#try-open-drawer-btn",
    )!;
    expect(tryOpenBtn).not.toBeNull();
    expect(tryOpenBtn).toHaveTextContent("Open Live GPU Tester");

    const colabLink = trySection.querySelector<HTMLAnchorElement>(
      'a[href*="colab.research.google.com"]',
    );
    expect(colabLink).not.toBeNull();

    const hfLink = trySection.querySelector<HTMLAnchorElement>(
      'a[href*="huggingface.co/nithishkumar2022020/qwen25-3b-toolforge-qlora"]',
    );
    expect(hfLink).not.toBeNull();

    const provenanceBanner =
      trySection.querySelector<HTMLElement>("#provenance-banner");
    expect(provenanceBanner).not.toBeNull();
    expect(
      provenanceBanner!.querySelector(".provenance-human-note"),
    ).not.toBeNull();

    const dialog =
      container.querySelector<HTMLDialogElement>("#live-gpu-drawer")!;
    expect(dialog.open).toBe(false);

    fireEvent.click(tryOpenBtn);
    expect(dialog.open).toBe(true);

    const closeAndBrowseBtn = container.querySelector<HTMLButtonElement>(
      "#close-and-browse-btn",
    )!;
    expect(closeAndBrowseBtn).not.toBeNull();
    fireEvent.click(closeAndBrowseBtn);
    expect(dialog.open).toBe(false);
  });

  it("renders Placeholder Telemetry warning banner and Colab notebook CTA inside Chapter 7 when is_placeholder is true", () => {
    const report = makeBenchmarkReportFixture(true);
    const metrics = makeTrainingMetricsFixture(true);

    render(<App initialReport={report} initialMetrics={metrics} />);

    const banner = screen.getByRole("region", {
      name: "Benchmark Provenance Status",
    });
    expect(banner).toHaveClass("is-placeholder");
    expect(
      within(banner).getByText("Placeholder Telemetry (Pre-GPU Staging)"),
    ).toBeInTheDocument();

    const colabCta = within(banner).getByRole("link", {
      name: /Run 1-Click Colab T4 Notebook to Populate Real GPU Weights/i,
    });
    expect(colabCta).toHaveAttribute(
      "href",
      expect.stringContaining("colab.research.google.com"),
    );
  });

  it("renders SHA-256 Verified T4 Run badge and copies 64-hex SHA-256 via #copy-sha-btn when is_placeholder is false", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const banner = screen.getByRole("region", {
      name: "Benchmark Provenance Status",
    });
    expect(banner).not.toHaveClass("is-placeholder");
    expect(
      within(banner).getByText("SHA-256 Verified T4 Run"),
    ).toBeInTheDocument();

    const copyBtn = container.querySelector<HTMLButtonElement>("#copy-sha-btn");
    expect(copyBtn).not.toBeNull();
    expect(copyBtn!.textContent).toContain("a1b2c3d4e5f6…def0");

    fireEvent.click(copyBtn!);

    expect(navigator.clipboard.writeText).toHaveBeenCalledTimes(1);
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith(TEST_SHA256);
    expect(copyBtn!.textContent).toContain("Copied 64-hex SHA-256!");
  });

  it("toggles data-theme, <meta name='theme-color'> (#0A0A0A / #F6F4EE), and localStorage 'toolforge-theme' when clicking #theme-toggle-btn", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const metaTheme = document.querySelector<HTMLMetaElement>(
      'meta[name="theme-color"]',
    );
    expect(metaTheme).not.toBeNull();
    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(metaTheme!.getAttribute("content")).toBe("#0A0A0A");
    expect(window.localStorage.getItem("toolforge-theme")).toBe("dark");

    const toggleBtn =
      container.querySelector<HTMLButtonElement>("#theme-toggle-btn");
    expect(toggleBtn).not.toBeNull();

    fireEvent.click(toggleBtn!);

    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
    expect(metaTheme!.getAttribute("content")).toBe("#F6F4EE");
    expect(window.localStorage.getItem("toolforge-theme")).toBe("light");

    fireEvent.click(toggleBtn!);

    expect(document.documentElement.getAttribute("data-theme")).toBe("dark");
    expect(metaTheme!.getAttribute("content")).toBe("#0A0A0A");
    expect(window.localStorage.getItem("toolforge-theme")).toBe("dark");
  });

  it("opens and closes the Live GPU Playground <dialog> via #open-live-drawer-btn and #close-drawer-btn", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const dialog =
      container.querySelector<HTMLDialogElement>("#live-gpu-drawer");
    const openBtn = container.querySelector<HTMLButtonElement>(
      "#open-live-drawer-btn",
    );
    const closeBtn =
      container.querySelector<HTMLButtonElement>("#close-drawer-btn");

    expect(dialog).not.toBeNull();
    expect(openBtn).not.toBeNull();
    expect(closeBtn).not.toBeNull();
    expect(dialog!.open).toBe(false);

    fireEvent.click(openBtn!);
    expect(dialog!.open).toBe(true);
    expect(container.querySelector(".garage-ticket")).not.toBeNull();

    fireEvent.click(closeBtn!);
    expect(dialog!.open).toBe(false);
  });

  it("loads the selected sample preset into LiveGpuPlaygroundDrawer when clicking 'Try in Live GPU'", () => {
    const report = makeBenchmarkReportFixture(false);
    const metrics = makeTrainingMetricsFixture(false);

    const { container } = render(
      <App initialReport={report} initialMetrics={metrics} />,
    );

    const tryLiveBtn = screen.getByRole("button", {
      name: /Try in Live GPU/i,
    });
    fireEvent.click(tryLiveBtn);

    const dialog =
      container.querySelector<HTMLDialogElement>("#live-gpu-drawer")!;
    expect(dialog.open).toBe(true);

    const presetSelect = container.querySelector<HTMLSelectElement>(
      "#live-preset-select",
    )!;
    const queryTextarea =
      container.querySelector<HTMLTextAreaElement>("#live-query-input")!;
    expect(presetSelect.value).toBe("tf_test_001");
    expect(queryTextarea.value).toBe(
      "Fetch Q3 quarterly revenue and EPS for NVDA.",
    );
  });

  it("renders WorkbenchLoadErrorCard mentioning `make sync-data` when initialReport is omitted and fetch returns HTTP 500", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("Internal Server Error", {
        status: 500,
        statusText: "Internal Server Error",
      }),
    );

    render(<App />);

    const alertCard = await screen.findByRole("alert");
    expect(
      within(alertCard).getByText("Benchmark Telemetry Load Failure"),
    ).toBeInTheDocument();
    expect(alertCard.textContent).toContain("HTTP 500");
    expect(alertCard.textContent).toContain("make sync-data");
    expect(fetchMock).toHaveBeenCalled();

    await waitFor(() => {
      expect(
        within(alertCard).getByRole("button", {
          name: /Retry Telemetry Fetch/i,
        }),
      ).toBeInTheDocument();
    });
  });

  it("recovers from runtime rendering errors via WorkbenchErrorBoundary", () => {
    const consoleSpy = vi
      .spyOn(console, "error")
      .mockImplementation(() => undefined);
    let shouldThrow = true;

    function FlakyChild() {
      if (shouldThrow) {
        throw new Error("Synthetic child component crash");
      }
      return <div data-testid="recovered-child">Recovered cleanly</div>;
    }

    render(
      <WorkbenchErrorBoundary>
        <FlakyChild />
      </WorkbenchErrorBoundary>,
    );

    const alertCard = screen.getByRole("alert");
    expect(
      within(alertCard).getByText("Benchmark Telemetry Load Failure"),
    ).toBeInTheDocument();
    expect(alertCard.textContent).toContain("Synthetic child component crash");

    shouldThrow = false;
    fireEvent.click(
      within(alertCard).getByRole("button", { name: /Retry Telemetry Fetch/i }),
    );

    expect(screen.getByTestId("recovered-child")).toHaveTextContent(
      "Recovered cleanly",
    );
    consoleSpy.mockRestore();
  });
});
