# ViT LoRA fine-tuning on CIFAR-10 with attention visualization

Parameter-efficient fine-tuning of Vision Transformer (ViT-Base/16) on CIFAR-10 using LoRA, with attention rollout and attention flow visualization. Runs two independent training passes — standard vs enhanced augmentations — and compares their attention patterns side-by-side.

## Method

### Model

- **Base model:** `google/vit-base-patch16-224` (ViT-Base with 16×16 patches, 224×224 input)
- **Adaptation:** LoRA (rank=16, alpha=16, dropout=0.1) applied to `query` and `value` projections in all 12 attention layers

### Dataset

- **Source:** CIFAR-10 (10 classes, 32×32 images)
- **Subset:** 2 560 training samples (2 048 train / 512 val) + 512 test samples
- **Standard augmentation:** `RandomResizedCrop(224)` + `RandomHorizontalFlip`
- **Enhanced augmentation:** Standard augmentations plus three novel ViT-targeted transforms (see below)
- **Evaluation:** `Resize(224)` + `CenterCrop(224)` (deterministic, shared by both runs)
- **Normalization:** ImageNet mean/std via `ViTImageProcessor`

### Novel Augmentations

Three augmentations designed to target ViT-specific inductive biases, inserted between `ToTensor` and `Normalize` in the enhanced training pipeline:

| Augmentation | Effect |
|---|---|
| **GridMask** | Zeros a periodic grid of small squares, testing reasoning under structured occlusion while preserving some signal from every spatial region |
| **FrequencyDropout** | Zeros random 2-D Fourier coefficients per channel, forcing the model to attend to structural/shape cues rather than texture statistics |
| **PatchShuffle** | Randomly permutes a fraction of 16×16 patches, encouraging reliance on cross-patch attention and positional encodings |

### Training

- **Dual runs:** Run A (standard augmentations) and Run B (enhanced augmentations) on the same data split
- **Optimizer:** AdamW (lr=1e-4, weight_decay=0.05)
- **Schedule:** Cosine decay with 10% warmup
- **Gradient clipping:** max norm 1.0
- **Batch size:** 32, 50 epochs
- **Mixed precision:** fp16 enabled
- **Early stopping:** patience 3 (epochs without val loss improvement)
- **Checkpoint selection:** best eval loss

### Attention Visualization

Two complementary methods to interpret which image patches the model attends to:

- **Attention Rollout** — recursively multiplies attention matrices across layers with residual connection modeling (50/50 blend with identity), then extracts CLS-to-patch attention
- **Attention Flow** — formulates attention propagation as a max-flow problem on a layered directed graph.

Visualizations are generated for up to 10 test images, producing per-model 3-panel figures and a 3×3 comparison grid for each sample. All attention maps are independently min-max normalized to [0, 1] for full colormap utilization. Comparison figures include a third row showing signed difference maps (enhanced − standard) with a diverging `RdBu` colormap (red = enhanced attends more, blue = standard attends more).

## Example: Attention Comparison

<p align="center">
  <img src="example_comparison.png" width="100%" alt="Standard vs Enhanced Augmentation attention comparison on a bird image">
</p>

The figure above compares how the two models attend to the same test image (true label: **bird**).

**How to read this figure:**

- **Rows 1–2** show the original image alongside attention rollout and attention flow overlays for each model. The `jet` colormap runs from blue (low attention) to red (high attention). Each map is independently normalized to [0, 1], so the full color range is used regardless of absolute attention magnitude.
- **Row 3** shows the signed difference (enhanced − standard). Red regions indicate where the enhanced model attends *more* than the standard model; blue regions indicate where it attends *less*. White means no difference.

**What the attention methods capture:**

- **Attention Rollout** approximates total information flow from each patch to the CLS token by recursively multiplying attention matrices across all 12 layers. It accounts for residual connections (50/50 blend with identity at each layer), producing a smooth, diffuse map that highlights broad regions of interest.
- **Attention Flow** solves a maximum-flow problem on a layered directed graph where edge capacities are attention weights. It captures the strongest information pathways rather than averages, often producing sharper, more localized activation patterns than rollout.

**Observations:**

Both models are fine-tuned on only 2 048 training samples with LoRA, so classification accuracy is still limited — predictions are sometimes incorrect. However, the attention maps reveal meaningful structural differences in *how* the models process images. The difference maps (row 3) show that the enhanced augmentations shift attention toward different spatial regions, even when both models arrive at the same (or different) predictions. This confirms that the novel augmentations (GridMask, FrequencyDropout, PatchShuffle) alter the learned attention distribution rather than just affecting output logits.

## Project Structure

| File | Description |
|------|-------------|
| `main.py` | Entry point: dual-training pipeline and attention comparison |
| `data.py` | CIFAR-10 loading, splits, standard/enhanced transforms, novel augmentation classes |
| `model.py` | ViT model loading with LoRA adapter configuration |
| `train.py` | Training arguments, Trainer construction, early stopping, accuracy metrics |
| `attention.py` | Attention rollout and attention flow (max-flow) computation |
| `visualization.py` | Per-model 3-panel, 3×3 comparison with difference maps, augmentation preview |

## Setup

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/)

```bash
uv sync
```

## Usage

```bash
uv run python main.py
```

**Outputs:**
- `./vit-lora-std/` — standard-augmentation training checkpoints and logs
- `./vit-lora-enhanced/` — enhanced-augmentation training checkpoints and logs
- `./attention_maps/standard_model/` — per-image 3-panel attention figures (standard model)
- `./attention_maps/enhanced_model/` — per-image 3-panel attention figures (enhanced model)
- `./attention_maps/model_comparison/` — 3×3 comparison figures with difference maps
- `./attention_maps/augmentation_preview/` — visual preview of each novel augmentation

## Development

```bash
uv run ruff format .         # Format code
uv run ruff check --fix .    # Lint with auto-fix
```

## Future Work

- Pretty-print dataset statistics and sample images per class
- Baseline linear probe (freeze all layers except classification head) for comparison
- CLI configuration for hyperparameters and visualization options

## References

- Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Hu, E. J., et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models." [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Abnar, S. & Zuidema, W. (2020). "Quantifying Attention Flow in Transformers." [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
