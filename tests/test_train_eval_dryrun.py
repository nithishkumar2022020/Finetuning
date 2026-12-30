"""CPU dry-run tests for `train.py`, `eval/runner.py`, `publish.py`, and Colab notebook AST."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from toolforge import publish
from toolforge.eval import runner
from toolforge.train import (
    TelemetryCollectorCallback,
    _bind_hf_trainer_callback,
    _build_sft_config_kwargs,
    _build_sft_trainer_kwargs,
    compute_completion_only_labels,
    compute_qwen25_3b_lora_math,
    format_chatml_training_example,
)
from toolforge.train import main as train_main
from toolforge.train import run_dry_run_cpu as train_dry_run_cpu


@dataclass(frozen=True)
class _DummyState:
    global_step: int
    epoch: float


def test_train_dry_run_cpu_exact_lora_params_loss_masking_and_callback(
    schema_validator_factory: Any,
    tmp_path: Path,
) -> None:
    """Verify exact `29,933,568` LoRA params, `-100` prompt masking, and `TelemetryCollectorCallback`."""
    lora_math = compute_qwen25_3b_lora_math(r=16, lora_alpha=32, lora_dropout=0.0)
    assert lora_math["trainable_params"] == 29_933_568
    assert lora_math["frozen_base_params"] == 3_085_938_688
    assert lora_math["total_params"] == 3_115_872_256
    assert round(lora_math["trainable_pct"], 4) == 0.9607

    with pytest.raises(ValueError, match="LoRA rank r must be >= 1"):
        compute_qwen25_3b_lora_math(r=0)
    with pytest.raises(ValueError, match="lora_alpha must be >= 1"):
        compute_qwen25_3b_lora_math(r=16, lora_alpha=0)
    with pytest.raises(ValueError, match="lora_dropout"):
        compute_qwen25_3b_lora_math(r=16, lora_alpha=32, lora_dropout=1.5)

    # Completion-only -100 loss masking verification
    sample = {
        "user_query": "Check quarterly revenue for NVDA.",
        "tools": [
            {
                "name": "get_stock",
                "description": "Fetch stock metrics.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticker": {"type": "string"}},
                    "required": ["ticker"],
                    "additionalProperties": False,
                },
            }
        ],
        "expected_calls": [{"name": "get_stock", "arguments": {"ticker": "NVDA"}}],
    }
    formatted = format_chatml_training_example(sample, tokenizer=None)
    prompt_len = formatted["masked_prompt_tokens"]
    comp_len = formatted["active_completion_tokens"]
    assert prompt_len > 0 and comp_len > 0
    assert formatted["labels"][:prompt_len] == [-100] * prompt_len
    assert formatted["labels"][prompt_len:] == formatted["response_token_ids"]
    assert all(tok >= 0 for tok in formatted["labels"][prompt_len:])

    with pytest.raises(ValueError, match="non-empty"):
        compute_completion_only_labels([], [1])
    with pytest.raises(ValueError, match="strictly shorter"):
        compute_completion_only_labels([1, 2], [1, 2])
    with pytest.raises(ValueError, match="not found"):
        compute_completion_only_labels([10, 20, 30, 40], [99, 98])

    # TelemetryCollectorCallback: NaN/Inf grad_norm -> 0.0, NaN/Inf loss or eval_loss -> RuntimeError
    cb = TelemetryCollectorCallback()
    for hook_name in (
        "on_init_end",
        "on_train_begin",
        "on_train_end",
        "on_epoch_begin",
        "on_epoch_end",
        "on_step_begin",
        "on_pre_optimizer_step",
        "on_optimizer_step",
        "on_substep_end",
        "on_step_end",
        "on_evaluate",
        "on_save",
    ):
        getattr(cb, hook_name)(None, _DummyState(global_step=1, epoch=0.1), None)
    cb.on_predict(None, None, {}, _DummyState(global_step=1, epoch=0.1))
    cb.on_log(
        None,
        _DummyState(global_step=5, epoch=0.05),
        None,
        logs={"loss": 0.9123, "grad_norm": float("nan"), "learning_rate": 2e-4},
    )
    assert cb.train_steps[-1]["grad_norm"] == 0.0

    with pytest.raises(RuntimeError, match="Non-finite training telemetry"):
        cb.on_log(
            None,
            _DummyState(global_step=6, epoch=0.06),
            None,
            logs={"loss": float("nan"), "learning_rate": 2e-4},
        )
    with pytest.raises(RuntimeError, match="Non-finite validation eval_loss"):
        cb.on_log(
            None,
            _DummyState(global_step=10, epoch=0.10),
            None,
            logs={"eval_loss": float("inf")},
        )

    # Exercise TrainerCallback binder and version-adaptive SFTConfig / SFTTrainer kwargs builders
    class _BaseCB:
        pass

    bound = _bind_hf_trainer_callback(cb, _BaseCB)
    bound.on_log(None, _DummyState(global_step=12, epoch=0.12), None, logs={"eval_loss": 0.42})
    assert cb.eval_steps[-1]["eval_loss"] == 0.42

    class _FakeSFTConfig:
        def __init__(self, output_dir: str, max_length: int = 2048, completion_only_loss: bool = False, **kw: Any) -> None:
            _ = (output_dir, max_length, completion_only_loss, kw)

    class _FakeSFTTrainer:
        def __init__(self, model: Any, processing_class: Any = None, dataset_text_field: str | None = None, **kw: Any) -> None:
            _ = (model, processing_class, dataset_text_field, kw)

    cfg_kw = _build_sft_config_kwargs(
        _FakeSFTConfig,
        tmp_path,
        max_seq_length=2048,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        warmup_steps=16,
        num_train_epochs=1.0,
        max_steps=10,
        bf16_supported=False,
        seed=3407,
        use_completion_only_flag=True,
    )
    assert cfg_kw["max_length"] == 2048 and cfg_kw["completion_only_loss"] is True
    tr_kw = _build_sft_trainer_kwargs(
        _FakeSFTTrainer,
        model="m",
        tokenizer="tok",
        train_dataset=[],
        eval_dataset=[],
        sft_args="args",
        callbacks=[bound],
        dataset_text_field="text",
    )
    assert tr_kw["processing_class"] == "tok" and tr_kw["dataset_text_field"] == "text"

    # CLI --dry-run-cpu end-to-end
    metrics_file = tmp_path / "training_metrics.json"
    assert train_main(["--dry-run-cpu", "--metrics-out", str(metrics_file)]) == 0
    raw_metrics = json.loads(
        metrics_file.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)),
    )
    metrics_validator = schema_validator_factory("TrainingMetrics")
    metrics_validator.validate(raw_metrics)
    assert raw_metrics["lora_config"]["trainable_params"] == 29_933_568


def test_eval_runner_dry_run_cpu_schema_and_scaling_helpers(
    schema_validator_factory: Any,
    tmp_path: Path,
) -> None:
    """Verify `eval/runner.py --dry-run-cpu` produces a valid 50-sample `BenchmarkReport` with `allow_nan=False`."""
    report_out = tmp_path / "benchmark_report.json"
    exit_code = runner.main(["--dry-run-cpu", "--output", str(report_out)])
    assert exit_code == 0
    assert report_out.is_file()

    # Strict RFC 8259 reload rejecting NaN/Infinity
    parsed_report = json.loads(
        report_out.read_text(encoding="utf-8"),
        parse_constant=runner._reject_nonstandard_constants,
    )
    report_validator = schema_validator_factory("BenchmarkReport")
    report_validator.validate(parsed_report)
    assert parsed_report["metadata"]["sample_count"] == 50
    assert len(parsed_report["samples"]) == 50
    assert parsed_report["by_slice"]["abstention"]["base"]["arg_micro_f1_pct"] is None
    assert parsed_report["by_slice"]["abstention"]["finetuned"]["arg_micro_f1_pct"] is None

    # Test PEFT LoRA scaling zero/restore helpers for both dict and float scaling attributes
    class _DictScaledMod:
        def __init__(self) -> None:
            self.scaling = {"default": 2.0}

    class _FloatScaledMod:
        def __init__(self) -> None:
            self.scaling = 2.0

    class _FakeModel:
        def __init__(self) -> None:
            self.m1 = _DictScaledMod()
            self.m2 = _FloatScaledMod()

        def modules(self) -> list[Any]:
            return [self.m1, self.m2]

    fake_model = _FakeModel()
    saved = runner._temporarily_zero_lora_scaling(fake_model)
    assert fake_model.m1.scaling["default"] == 0.0
    assert fake_model.m2.scaling == 0.0
    runner._restore_lora_scaling(saved)
    assert fake_model.m1.scaling["default"] == 2.0
    assert fake_model.m2.scaling == 2.0


def test_publish_dry_run_safety_checks_and_mocked_hf_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `publish.py` Model Card YAML frontmatter, secret-leak guard, `--dry-run`, and mocked `HfApi`."""
    report = runner.run_dry_run_cpu()
    metrics = train_dry_run_cpu()["training_metrics"]

    card_with_data = publish.render_model_card(
        "nithishkumar2022020/qwen2.5-3b-toolforge-qlora",
        benchmark_report=report,
        training_metrics=metrics,
    )
    assert card_with_data.startswith("---\nlibrary_name: peft\n")
    assert "29,933,568" in card_with_data
    assert "N/A (0 expected args)" in card_with_data

    card_pending = publish.render_model_card(
        "nithishkumar2022020/qwen2.5-3b-toolforge-qlora",
        benchmark_report=None,
        training_metrics=None,
    )
    assert "Pending" in card_pending

    # Secret-leak & frontmatter safety checks
    with pytest.raises(ValueError, match="YAML frontmatter"):
        publish.verify_model_card_safety("# Missing frontmatter")

    leaked_tok = "hf_" + ("A" * 28)
    with pytest.raises(ValueError, match="token-like pattern"):
        publish.verify_model_card_safety(card_with_data + f"\n{leaked_tok}\n")

    custom_secret = "MyCustomActiveSecret12345"  # noqa: S105
    with pytest.raises(ValueError, match="active credential"):
        publish.verify_model_card_safety(
            card_with_data + f"\n{custom_secret}\n",
            active_credential=custom_secret,
        )

    # CLI --dry-run writes README.md and --card-out without requiring HF_TOKEN
    monkeypatch.delenv("HF_TOKEN", raising=False)
    export_dir = tmp_path / "lora_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    card_out = tmp_path / "card_preview.md"
    report_path = tmp_path / "report.json"
    metrics_path = tmp_path / "metrics.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    assert (
        publish.main(
            [
                "--dry-run",
                "--export-dir",
                str(export_dir),
                "--repo-id",
                "nithishkumar2022020/qwen2.5-3b-toolforge-qlora",
                "--benchmark-report",
                str(report_path),
                "--training-metrics",
                str(metrics_path),
                "--card-out",
                str(card_out),
            ]
        )
        == 0
    )
    assert (export_dir / "README.md").is_file()
    assert card_out.is_file()

    # Non-dry-run without token raises ValueError
    with pytest.raises(ValueError, match="Missing Hugging Face credential"):
        publish.publish_lora_adapter(
            export_dir=export_dir,
            repo_id="nithishkumar2022020/qwen2.5-3b-toolforge-qlora",
            hf_token=None,
            benchmark_report_path=report_path,
            training_metrics_path=metrics_path,
            dry_run=False,
        )

    # Mocked HfApi verifies create_repo + upload_folder with UPLOAD_IGNORE_PATTERNS
    mock_api_instance = MagicMock()
    mock_hf_cls = MagicMock(return_value=mock_api_instance)
    monkeypatch.setattr(publish, "HfApi", mock_hf_cls)

    hub_url = publish.publish_lora_adapter(
        export_dir=export_dir,
        repo_id="nithishkumar2022020/qwen2.5-3b-toolforge-qlora",
        hf_token="test_write_credential_987654",  # noqa: S106
        benchmark_report_path=report_path,
        training_metrics_path=metrics_path,
        dry_run=False,
    )
    assert hub_url == "https://huggingface.co/nithishkumar2022020/qwen2.5-3b-toolforge-qlora"
    mock_api_instance.create_repo.assert_called_once()
    mock_api_instance.upload_folder.assert_called_once()
    upload_kwargs = mock_api_instance.upload_folder.call_args.kwargs
    assert ".env*" in upload_kwargs["ignore_patterns"]

    with pytest.raises(ValueError, match="repo_id"):
        publish.publish_lora_adapter(export_dir=export_dir, repo_id="invalid_repo_id", dry_run=True)
    with pytest.raises(FileNotFoundError):
        publish.publish_lora_adapter(
            export_dir=tmp_path / "nonexistent_lora",
            repo_id="nithishkumar2022020/qwen2.5-3b-toolforge-qlora",
            hf_token="test_write_credential_987654",  # noqa: S106
            dry_run=False,
        )


def test_colab_notebook_has_all_12_code_cells_with_valid_python_ast(
    notebook_path: Path,
) -> None:
    """Parse all 12 code cells in `notebooks/qwen25_3b_qlora_toolforge.ipynb` via `ast.parse`."""
    assert notebook_path.is_file(), f"Missing notebook at {notebook_path}"
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4

    code_cells = [cell for cell in nb.get("cells", []) if cell.get("cell_type") == "code"]
    assert len(code_cells) == 12, f"Expected exactly 12 code cells, found {len(code_cells)}"

    for idx, cell in enumerate(code_cells, start=1):
        raw_source = cell.get("source", [])
        source_text = "".join(raw_source) if isinstance(raw_source, list) else str(raw_source)
        assert source_text.strip(), f"Code cell {idx} is empty"

        # Strip IPython `!` / `%` magic lines cleanly if ever present before `ast.parse`
        cleaned_lines = [
            "pass" if line.lstrip().startswith(("!", "%")) else line
            for line in source_text.splitlines()
        ]
        cleaned_source = "\n".join(cleaned_lines)
        tree = ast.parse(cleaned_source, filename=f"qwen25_3b_qlora_toolforge_cell_{idx}.py")
        assert isinstance(tree, ast.Module)

    cell_12_src = "".join(code_cells[-1]["source"])
    assert "START_LIVE_BRIDGE = False" in cell_12_src
