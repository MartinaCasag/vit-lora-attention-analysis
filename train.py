"""Training configuration and Trainer construction for ViT LoRA fine-tuning.

Provides builders for Hugging Face ``TrainingArguments`` and ``Trainer``,
pre-configured with AdamW, cosine LR schedule, and gradient clipping.
"""

from typing import Any, Callable

import numpy as np
from datasets import Dataset
from peft import PeftModel
from transformers import EarlyStoppingCallback, EvalPrediction, Trainer, TrainingArguments


def compute_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
    """Compute accuracy from logits and ground-truth labels.

    Parameters
    ----------
    eval_pred : EvalPrediction
        Named tuple with ``predictions`` (logits, shape [N, num_classes])
        and ``label_ids`` (shape [N]).

    Returns
    -------
    dict[str, float]
        Dictionary with a single ``"accuracy"`` key.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {"accuracy": float((predictions == labels).mean())}


def build_training_args(
    output_dir: str = "./vit-lora-finetune",
    batch_size: int = 4,
    num_epochs: int = 1,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.05,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    save_total_limit: int = 1,
    fp16: bool = True,
) -> TrainingArguments:
    """Build training arguments for the Hugging Face Trainer.

    Uses AdamW optimizer with cosine learning rate schedule. Gradient clipping
    (``max_grad_norm``) caps the global gradient norm to prevent exploding
    gradients during training.

    Parameters
    ----------
    output_dir : str
        Directory for checkpoints and logs.
    batch_size : int
        Per-device training and evaluation batch size.
    num_epochs : int
        Number of training epochs.
    learning_rate : float
        Peak learning rate for AdamW.
    weight_decay : float
        L2 regularization coefficient.
    warmup_ratio : float
        Fraction of total training steps used for linear warmup.
    max_grad_norm : float
        Maximum gradient norm for clipping.
    save_total_limit : int
        Maximum number of checkpoints to keep on disk.
    fp16 : bool
        Enable mixed-precision (fp16) training. Requires a CUDA GPU with
        tensor-core support (Turing or newer). Halves activation memory and
        typically gives 1.5-2x throughput on supported hardware.

    Returns
    -------
    TrainingArguments
        Configured training arguments.
    """
    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        num_train_epochs=num_epochs,
        save_strategy="epoch",
        logging_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=save_total_limit,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        max_grad_norm=max_grad_norm,
        remove_unused_columns=False,
        fp16=fp16,
    )


def build_trainer(
    model: PeftModel,
    train_dataset: Dataset,
    val_dataset: Dataset,
    collate_fn: Callable[[list[dict[str, Any]]], dict],
    training_args: TrainingArguments,
    early_stopping_patience: int = 3,
) -> Trainer:
    """Build a Hugging Face Trainer for LoRA fine-tuning.

    Parameters
    ----------
    model : PeftModel
        The ViT model with LoRA adapters applied.
    train_dataset : Dataset
        Training split with ``set_transform`` already applied.
    val_dataset : Dataset
        Validation split with ``set_transform`` already applied.
    collate_fn : callable
        Function to collate samples into batched tensors.
    training_args : TrainingArguments
        Training configuration.
    early_stopping_patience : int
        Number of epochs with no improvement in val loss before training is
        stopped. Requires ``num_train_epochs`` in ``training_args`` to be
        larger than this value to have any effect.

    Returns
    -------
    Trainer
        Ready-to-train Hugging Face Trainer instance.
    """
    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
    )
