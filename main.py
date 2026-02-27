"""ViT LoRA fine-tuning on CIFAR-10 with attention visualization.

Runs two independent training passes on the same data split:
  - Run A: standard augmentations (RandomResizedCrop + RandomHorizontalFlip)
  - Run B: enhanced augmentations (+ GridMask, FrequencyDropout, PatchShuffle)

After training, attention maps from both models are extracted on the same clean
test images and saved in a structured folder for side-by-side comparison.
"""

import os

from transformers import ViTImageProcessor

from attention import attention_flow, attention_rollout, extract_attentions
from data import (
    apply_transforms,
    build_augmentation_previews,
    build_enhanced_transforms,
    build_transforms,
    collate_fn,
    load_cifar10,
)
from model import load_vit_with_lora
from train import build_trainer, build_training_args
from visualization import (
    visualize_attention,
    visualize_attention_comparison,
    visualize_augmentation_preview,
)

_N_CLASSES = 10


def _run_training(model, train_dataset, val_dataset, output_dir, num_epochs, batch_size):
    """Build args + trainer, run training, return the fitted trainer."""
    args = build_training_args(output_dir=output_dir, num_epochs=num_epochs, batch_size=batch_size)
    trainer = build_trainer(model, train_dataset, val_dataset, collate_fn, args)
    trainer.train()
    return trainer


def _extract_maps(model, pixel_values, id2label):
    """Return (rollout, flow, predicted_label) for a single preprocessed sample."""
    attentions, pred_idx = extract_attentions(model, pixel_values, num_classes=_N_CLASSES)
    pred_label = id2label.get(pred_idx, f"class_{pred_idx}")
    rollout = attention_rollout(attentions, head_fusion="mean")
    flow = attention_flow(attentions, head_fusion="mean")
    return rollout, flow, pred_label


def main() -> None:
    """Run the full dual-training and attention comparison pipeline."""
    # ------------------------------------------------------------------
    # 1. Dataset
    # ------------------------------------------------------------------
    # n_train=2560 → train=2048 (8 batches), val=512 (2 batches); n_test=512 (2 batches)
    # at batch_size=256.  Ratio 4:1:1 matches CIFAR-10 with 0.2 val split.
    # For full dataset: load_cifar10(val_fraction=0.2, seed=42)
    datasets_dict, id2label, _ = load_cifar10(n_train=2560, n_test=512, val_fraction=0.2, seed=42)

    # Two independent copiesof the train split so each run gets its own
    # set_transform without interfering with the other.
    n_train = len(datasets_dict["train"])
    train_std = datasets_dict["train"].select(range(n_train))
    train_enh = datasets_dict["train"].select(range(n_train))
    val_dataset = datasets_dict["val"]
    test_dataset = datasets_dict["test"]

    # ------------------------------------------------------------------
    # 2. Transforms
    # ------------------------------------------------------------------
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    train_transforms_std, val_transforms = build_transforms(processor)
    train_transforms_enh, _ = build_enhanced_transforms(processor)

    # Capture raw PIL images before set_transform replaces __getitem__
    test_images_raw = [test_dataset[i]["img"] for i in range(len(test_dataset))]

    train_std.set_transform(apply_transforms(train_transforms_std))
    train_enh.set_transform(apply_transforms(train_transforms_enh))
    val_dataset.set_transform(apply_transforms(val_transforms))
    test_dataset.set_transform(apply_transforms(val_transforms))

    # ------------------------------------------------------------------
    # 2.5 Augmentation preview (saved before training starts)
    # ------------------------------------------------------------------
    os.makedirs("./attention_maps/augmentation_preview", exist_ok=True)
    previews = build_augmentation_previews(test_images_raw[0], processor)
    visualize_augmentation_preview(
        previews,
        save_path="./attention_maps/augmentation_preview/augmentation_preview.png",
    )

    # ------------------------------------------------------------------
    # 3a. Training run A — standard augmentations
    # ------------------------------------------------------------------
    print("\n=== Training Run A: Standard Augmentations ===")
    model_std = load_vit_with_lora()
    trainer_std = _run_training(
        model_std,
        train_std,
        val_dataset,
        output_dir="./vit-lora-std",
        num_epochs=50,
        batch_size=32,
    )
    metrics_std = trainer_std.evaluate(test_dataset, metric_key_prefix="test")
    print(f"[Standard] loss: {metrics_std['test_loss']:.4f} | accuracy: {metrics_std['test_accuracy']:.4f}")

    # ------------------------------------------------------------------
    # 3b. Training run B — enhanced augmentations
    # ------------------------------------------------------------------
    print("\n=== Training Run B: Enhanced Augmentations ===")
    model_enh = load_vit_with_lora()
    trainer_enh = _run_training(
        model_enh,
        train_enh,
        val_dataset,
        output_dir="./vit-lora-enhanced",
        num_epochs=50,
        batch_size=32,
    )
    metrics_enh = trainer_enh.evaluate(test_dataset, metric_key_prefix="test")
    print(f"[Enhanced] loss: {metrics_enh['test_loss']:.4f} | accuracy: {metrics_enh['test_accuracy']:.4f}")

    # Final side-by-side metric summary
    print("\n=== Test Set Comparison ===")
    print(
        f"  Standard augmentations — loss: {metrics_std['test_loss']:.4f} | accuracy: {metrics_std['test_accuracy']:.4f}"
    )
    print(
        f"  Enhanced augmentations — loss: {metrics_enh['test_loss']:.4f} | accuracy: {metrics_enh['test_accuracy']:.4f}"
    )

    # ------------------------------------------------------------------
    # 4. Attention visualization — same clean test image, both models
    # ------------------------------------------------------------------
    model_std.eval()
    model_enh.eval()
    device = next(model_std.parameters()).device

    out_dirs = {
        "std": "./attention_maps/standard_model",
        "enh": "./attention_maps/enhanced_model",
        "cmp": "./attention_maps/model_comparison",
    }
    for d in out_dirs.values():
        os.makedirs(d, exist_ok=True)

    n_viz = min(10, len(test_images_raw))
    for i in range(n_viz):
        raw_pil = test_images_raw[i]
        sample = test_dataset[i]
        true_label = id2label[sample["label"]]
        pixel_values = sample["pixel_values"].unsqueeze(0).to(device)

        # Both models see exactly the same clean test image
        std_rollout, std_flow, std_pred = _extract_maps(model_std, pixel_values, id2label)
        enh_rollout, enh_flow, enh_pred = _extract_maps(model_enh, pixel_values, id2label)

        fname = f"{i:02d}_{true_label}.png"

        visualize_attention(
            raw_pil,
            std_rollout,
            std_flow,
            std_pred,
            true_label,
            save_path=os.path.join(out_dirs["std"], fname),
        )
        visualize_attention(
            raw_pil,
            enh_rollout,
            enh_flow,
            enh_pred,
            true_label,
            save_path=os.path.join(out_dirs["enh"], fname),
        )
        visualize_attention_comparison(
            raw_pil,
            std_rollout,
            std_flow,
            raw_pil,
            enh_rollout,
            enh_flow,
            std_pred,
            enh_pred,
            true_label,
            save_path=os.path.join(out_dirs["cmp"], fname),
            row1_label="Standard Augmentation",
            row2_label="Enhanced Augmentation",
        )


if __name__ == "__main__":
    main()
