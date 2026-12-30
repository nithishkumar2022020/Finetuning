// 100% aligned with schemas/schemas.json (Draft 2020-12) & src/toolforge/serve.py

export type SliceName =
  | "single_tool"
  | "multi_tool_selection"
  | "parallel_calls"
  | "abstention";

export type OutcomeCategory =
  | "fixed"
  | "both_pass"
  | "both_fail"
  | "regressed";

export type SourceDatasetId =
  | "Team-ACE/ToolACE"
  | "glaiveai/glaive-function-calling-v2"
  | "MadeAgents/xlam-irrelevance-7.5k"
  | "NousResearch/hermes-function-calling-v1";

export type LenientExtractionMode =
  | "raw_json"
  | "markdown_fence"
  | "tool_call_xml"
  | "bracket_array"
  | "failed";

export type AstDiffStatus =
  | "match"
  | "missing_key"
  | "extra_key"
  | "value_mismatch"
  | "type_mismatch"
  | "wrong_tool"
  | "missing_call"
  | "extra_call";

export type DiagnosticFilter =
  | "all"
  | "fence_wrapped"
  | "xml_wrapped"
  | "schema_error"
  | "wrong_tool"
  | "type_or_val_mismatch"
  | "adversarial";

export type InspectorRenderMode = "ast" | "raw";

export type ThemeMode = "dark" | "light";

export type SliceMetricKey =
  | "exact_call_match_pct"
  | "schema_valid_pct"
  | "tool_selection_acc_pct"
  | "arg_micro_f1_pct";

export interface JsonSchemaParameterObject {
  type: "object";
  properties: Record<string, Record<string, unknown>>;
  required?: string[];
  additionalProperties?: boolean;
  [key: string]: unknown;
}

export interface ToolDefinition {
  name: string;
  description: string;
  parameters: JsonSchemaParameterObject;
}

export interface ToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

// ---------------- DatasetSample (data/processed/{train_2500,val_150,test_50}.jsonl) ----------------

export interface DatasetSample {
  id: string;
  slice: SliceName;
  source_dataset: SourceDatasetId;
  source_row_id: string;
  user_query: string;
  tools: ToolDefinition[];
  expected_calls: ToolCall[];
  template_fingerprint: string;
  sha256: string;
}

// ---------------- TrainingMetrics (artifacts/training_metrics.json) ----------------

export interface TrainStepLog {
  step: number;
  epoch: number;
  loss: number;
  grad_norm: number;
  lr: number;
}

export interface EvalStepLog {
  step: number;
  epoch: number;
  eval_loss: number;
}

export interface LoraConfigTelemetry {
  r: number;
  lora_alpha: number;
  lora_dropout: number;
  bias: "none" | "all" | "lora_only";
  target_modules: string[];
  trainable_params: number;
  total_params: number;
  trainable_pct: number;
}

export interface TrainingHyperparameters {
  per_device_train_batch_size: number;
  gradient_accumulation_steps: number;
  effective_batch_size: number;
  learning_rate: number;
  lr_scheduler_type: string;
  warmup_ratio: number;
  warmup_steps?: number;
  num_train_epochs: number;
  weight_decay: number;
  max_grad_norm?: number;
  optim: string;
  max_seq_length: number;
  completion_only_loss: boolean;
}

export interface TrainingDatasetStats {
  train_samples: number;
  val_samples: number;
  train_sha256: string;
  val_sha256: string;
}

export interface TrainingMetrics {
  is_placeholder: boolean;
  run_id: string;
  created_at: string;
  base_model: string;
  quantized_model_id: string;
  adapter_repo_id: string;
  seed: number;
  gpu_name: string;
  compute_dtype: "float16" | "bfloat16";
  wall_time_sec: number;
  peak_train_vram_mb: number;
  dataset_stats: TrainingDatasetStats;
  hyperparameters: TrainingHyperparameters;
  lora_config: LoraConfigTelemetry;
  train_steps: TrainStepLog[];
  eval_steps: EvalStepLog[];
}

// ---------------- BenchmarkReport (artifacts/benchmark_report.json) ----------------

export interface MetricAggregate {
  strict_json_valid_pct: number;
  schema_valid_pct: number;
  strict_exact_call_match_pct: number;
  lenient_parse_valid_pct: number;
  tool_selection_acc_pct: number;
  arg_micro_precision_pct: number;
  arg_micro_recall_pct: number;
  arg_micro_f1_pct: number;
  abstention_acc_pct: number;
  exact_call_match_pct: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  tokens_per_sec: number;
  peak_vram_mb: number;
}

export type MetricDeltaAggregate = MetricAggregate;

export interface SliceMetricAggregate {
  strict_json_valid_pct: number;
  schema_valid_pct: number;
  lenient_parse_valid_pct: number;
  tool_selection_acc_pct: number;
  /** Nullable ONLY on abstention slice when expected & predicted argument sets are both empty (0/0). */
  arg_micro_f1_pct: number | null;
  exact_call_match_pct: number;
  latency_p50_ms: number;
}

export type SliceMetricDeltaAggregate = SliceMetricAggregate;

export interface OutcomeTransitionCounts {
  fixed: number;
  both_pass: number;
  both_fail: number;
  regressed: number;
}

export interface SliceBreakdownEntry {
  sample_count: number;
  base: SliceMetricAggregate;
  finetuned: SliceMetricAggregate;
  deltas: SliceMetricDeltaAggregate;
  outcomes: OutcomeTransitionCounts;
}

export interface AstDiffEntry {
  call_index: number;
  tool_name: string;
  path: string;
  status: AstDiffStatus;
  expected: unknown;
  actual: unknown;
}

export interface ModelSampleOutput {
  raw_text: string;
  strict_json_valid: boolean;
  strict_schema_valid: boolean;
  lenient_extracted_calls: ToolCall[] | null;
  lenient_extraction_mode: LenientExtractionMode;
  schema_errors: string[];
  tool_selection_match: boolean;
  arg_tp: number;
  arg_fp: number;
  arg_fn: number;
  arg_f1_pct: number;
  exact_call_match: boolean;
  ast_diff: AstDiffEntry[];
  latency_ms: number;
  generated_tokens: number;
}

export interface SampleEvaluation {
  id: string;
  slice: SliceName;
  user_query: string;
  tools: ToolDefinition[];
  expected_calls: ToolCall[];
  base_output: ModelSampleOutput;
  finetuned_output: ModelSampleOutput;
  outcome: OutcomeCategory;
}

export interface BenchmarkMetadata {
  is_placeholder: boolean;
  report_version: "1.0.0";
  evaluated_at: string;
  base_model: string;
  quantized_model_id: string;
  adapter_repo: string;
  gpu_name: string;
  quantization: "nf4-4bit" | "fp16" | "bf16" | "mock-cpu";
  decoding: {
    do_sample: false;
    temperature: 0.0;
    max_new_tokens: number;
    warmup_samples: number;
  };
  sample_count: 50;
  test_set_sha256: string;
}

export interface BenchmarkReport {
  metadata: BenchmarkMetadata;
  summary: {
    base: MetricAggregate;
    finetuned: MetricAggregate;
    deltas: MetricDeltaAggregate;
    outcomes: OutcomeTransitionCounts;
  };
  by_slice: Record<SliceName, SliceBreakdownEntry>;
  samples: SampleEvaluation[];
}

// ---------------- Optional Live GPU Bridge Contracts (src/toolforge/serve.py) ----------------

export interface HealthResponse {
  status: "ok";
  base_model: string;
  quantized_model_id: string;
  adapter_repo_id: string;
  gpu_name: string;
  compute_dtype: "float16" | "bfloat16";
  vram_allocated_mb: number;
  vram_reserved_mb: number;
}

export interface CompareRequest {
  user_query: string;
  tools: ToolDefinition[];
  max_new_tokens?: number;
  expected_calls?: ToolCall[] | null;
}

export interface LiveModelOutput {
  raw_text: string;
  strict_json_valid: boolean;
  strict_schema_valid: boolean;
  lenient_extracted_calls: ToolCall[] | null;
  lenient_extraction_mode: LenientExtractionMode;
  schema_errors: string[];
  /** Ground-truth comparison fields are null when CompareRequest.expected_calls is null/omitted. */
  tool_selection_match: boolean | null;
  arg_f1_pct: number | null;
  exact_call_match: boolean | null;
  ast_diff: AstDiffEntry[] | null;
  latency_ms: number;
  generated_tokens: number;
}

export interface CompareResponse {
  request_id: string;
  gpu_name: string;
  decoding: {
    do_sample: false;
    temperature: 0.0;
    max_new_tokens: number;
  };
  base_output: LiveModelOutput;
  finetuned_output: LiveModelOutput;
  peak_vram_mb: number;
}
