# Finetuning Qwen2-0.5B on Custom Datasets using Unsloth

This project provides a framework for efficiently finetuning the Qwen/Qwen2-0.5B language model on a custom dataset using the Unsloth library. Unsloth significantly speeds up training and reduces memory usage, particularly when combined with techniques like QLoRA (4-bit quantization + LoRA).

The provided Jupyter Notebook (`qwen-gemini (1).ipynb`) demonstrates finetuning on the `samsum` dataset as an example.

## Features

*   **Efficient Finetuning:** Leverages Unsloth for faster training and lower memory footprint compared to standard Hugging Face implementations.
*   **QLoRA Integration:** Easily enables 4-bit quantization and LoRA for training large models on consumer-grade GPUs.
*   **Qwen2-0.5B:** Uses the powerful and compact Qwen2-0.5B model as the base.
*   **Hugging Face Ecosystem:** Built upon `transformers`, `datasets`, and `accelerate`.
*   **Customizable:** Easily adapt the script to use different datasets and adjust training parameters.

## Prerequisites

*   **Python:** Python 3.9 or later.
*   **GPU:** An NVIDIA GPU with CUDA support (Compute Capability 7.0+ recommended for optimal performance with bitsandbytes/Unsloth). The notebook was tested on a Tesla T4.
*   **pip:** Python package installer.

## Setup & Installation

1.  **Clone or Download:** Get the Jupyter Notebook (`qwen-gemini (1).ipynb`).
2.  **Install Dependencies:** Open a terminal or use the first cell in the notebook to install the required libraries:
    ```bash
    pip install unsloth bitsandbytes transformers datasets accelerate py7zr
    ```
    *   **Note on Dependencies:** The installation process might show dependency conflicts (as seen in the notebook example with `fastai`, `pylibcugraph-cu12`, `torchaudio`). The notebook includes cells to uninstall conflicting versions if necessary. Run these if you encounter errors during setup or execution related to package versions.

## Usage Steps

The Jupyter Notebook guides you through the process. Here's a breakdown of the key steps:

1.  **Install Dependencies:** (As described in Setup & Installation)
2.  **Import Libraries:** Import necessary classes from `datasets`, `transformers`, and `unsloth`.
3.  **Define Model and Dataset:**
    *   Set the `model_id` variable to the Hugging Face Hub ID of the base model (e.g., `"Qwen/Qwen2-0.5B"`).
    *   Set the `dataset_name` variable to the Hugging Face Hub ID of the dataset you want to use (e.g., `"samsum"`).
4.  **Load Dataset:**
    *   Use `load_dataset(dataset_name)` to load your chosen dataset.
    *   **Important:** Some datasets require executing custom code. You might be prompted to trust remote code. Pass `trust_remote_code=True` to `load_dataset` if you trust the source and want to avoid the prompt. The `samsum` dataset requires `py7zr` which is installed during setup.
5.  **Load Model and Apply LoRA (via Unsloth):**
    *   Load the tokenizer using `AutoTokenizer.from_pretrained`.
    *   Load the base model using `FastLanguageModel.from_pretrained`. Key parameters:
        *   `model_name_or_path`: Your `model_id`.
        *   `max_seq_length`: Maximum sequence length the model should handle (e.g., 512). Adjust based on your data and GPU memory.
        *   `load_in_4bit`: Set to `True` to enable 4-bit quantization (QLoRA).
        *   `trust_remote_code`: Set to `True` for models like Qwen2.
    *   Apply LoRA configuration using `FastLanguageModel.get_peft_model`. Key parameters:
        *   `model`: The loaded model object.
        *   `r`: The rank of the LoRA matrices (e.g., 16).
        *   `lora_alpha`: Scaling factor for LoRA (e.g., 16).
        *   `target_modules`: List of module names within the model to apply LoRA to (e.g., `["q_proj", "v_proj", "k_proj", "o_proj", ...]`). Unsloth often helps identify these.
        *   `lora_dropout`: Dropout probability for LoRA layers (e.g., 0.05).
        *   `bias`: How to handle bias terms (e.g., `"none"`).
6.  **Preprocess Data:**
    *   Define a `preprocess_function` that takes examples from the dataset and tokenizes them using the loaded tokenizer.
    *   **Crucial:** Adapt this function based on your dataset's structure. The example uses the 'dialogue' column from `samsum`. If your dataset has a different text column (e.g., 'text', 'content'), modify the function accordingly.
    *   Ensure the function sets `max_length`, `truncation`, and padding strategy. For Causal LM finetuning, labels are typically set to be the same as `input_ids`.
    *   Apply the function to the dataset using `dataset.map(preprocess_function, batched=True)`.
7.  **Prepare Data Collator:**
    *   Initialize `DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)`. `mlm=False` is essential for causal language models like Qwen2.
8.  **Configure Training Arguments:**
    *   Set up `TrainingArguments`. Key parameters to customize:
        *   `output_dir`: Directory to save checkpoints and the final model.
        *   `per_device_train_batch_size`: Batch size per GPU. Adjust based on GPU memory (e.g., 1 or 2 for QLoRA on modest GPUs).
        *   `gradient_accumulation_steps`: Accumulate gradients over multiple steps to simulate a larger batch size (Effective batch size = `per_device_train_batch_size * gradient_accumulation_steps * num_gpus`).
        *   `learning_rate`: The learning rate for the optimizer (e.g., 5e-5, 2e-4).
        *   `num_train_epochs`: Number of times to iterate over the training dataset.
        *   `logging_steps`: How often to log training loss.
        *   `save_steps`: How often to save model checkpoints.
        *   `eval_steps`: How often to run evaluation (if `eval_dataset` is provided).
        *   `evaluation_strategy`: Set to `"steps"`, `"epoch"`, or `"no"`.
        *   `save_total_limit`: Maximum number of checkpoints to keep.
        *   `load_best_model_at_end`: If `True`, loads the best checkpoint (based on `metric_for_best_model`) after training.
        *   `metric_for_best_model`: Metric used to determine the best model (e.g., `"loss"`).
        *   `greater_is_better`: Set to `False` if a lower metric value is better (like loss).
        *   `report_to`: Logging destination (e.g., `"none"`, `"wandb"`, `"tensorboard"`).
9.  **Initialize Trainer:**
    *   Create a `Trainer` instance, passing the `model`, `tokenizer`, `args`, `train_dataset`, `eval_dataset` (optional), and `data_collator`.
10. **Start Training:**
    *   Run `trainer.train()`. Unsloth will patch the process for optimized performance. Monitor the training progress and evaluation loss (if enabled).
11. **Save Final Model:**
    *   After training, save the finetuned LoRA adapters and configuration using `trainer.save_model(output_dir)`.
    *   Save the tokenizer using `tokenizer.save_pretrained(output_dir)`.

## Output

The training process will create an `output_dir` (e.g., `./qwen2-0.5b-finetuned-conversation`) containing:

*   LoRA adapter weights (`adapter_model.safetensors`) and configuration (`adapter_config.json`).
*   Tokenizer files (`tokenizer.json`, `vocab.json`, `merges.txt`, etc.).
*   Training configuration and state files.
*   Checkpoints (if `save_steps` is configured).

You can load this finetuned model later using PEFT (Parameter-Efficient Fine-Tuning) methods, typically by loading the base model and then applying the saved LoRA adapters.

## Optional: Push to Hub

After training and saving, you can push your finetuned adapter model to the Hugging Face Hub:

1.  Log in using `huggingface-cli login`.
2.  Use `trainer.push_to_hub()` or manually upload the contents of your `output_dir` to a new Hub repository.

## Acknowledgments

*   **Unsloth:** For the high-performance training library. ([https://github.com/unslothai/unsloth](https://github.com/unslothai/unsloth))
*   **Hugging Face:** For the `transformers`, `datasets`, and `accelerate` libraries. ([https://huggingface.co/](https://huggingface.co/))
*   **Qwen Team:** For the Qwen2 models. ([https://huggingface.co/Qwen](https://huggingface.co/Qwen))