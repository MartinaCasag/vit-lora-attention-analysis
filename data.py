"""Dataset loading, preprocessing transforms, and collation for CIFAR-10.

Provides utilities to load a reduced subset of CIFAR-10, build torchvision
transform pipelines matching the ViT processor's normalization, and collate
samples into batched tensors for the Hugging Face Trainer.
"""

from typing import Any

import numpy as np
from PIL import Image
import torch
from datasets import Dataset, load_dataset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)
from transformers import ViTImageProcessor


def load_cifar10(
    n_train: int | None = None,
    n_test: int | None = None,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[dict[str, Dataset], dict[int, str], dict[str, int]]:
    """Load CIFAR-10 and return train/val/test splits with label mappings.

    When ``n_train`` or ``n_test`` is ``None`` the corresponding full split is
    used (50 000 training samples, 10 000 test samples). Passing an integer
    reduces the split to that many samples — useful for quick experiments.

    Parameters
    ----------
    n_train : int or None
        Number of training samples to keep, or ``None`` for the full train set.
    n_test : int or None
        Number of test samples to keep, or ``None`` for the full test set.
    val_fraction : float
        Fraction of the (possibly reduced) train set to hold out for validation.
    seed : int
        Random seed for shuffling before subset selection.

    Returns
    -------
    datasets_dict : dict[str, Dataset]
        Dictionary with keys ``"train"``, ``"val"``, ``"test"``.
    id2label : dict[int, str]
        Mapping from class index to human-readable label name.
    label2id : dict[str, int]
        Mapping from label name to class index.
    """
    dataset = load_dataset("cifar10")

    train_all = dataset["train"].shuffle(seed=seed)
    test_all = dataset["test"].shuffle(seed=seed)

    train_selected = train_all.select(range(n_train)) if n_train is not None else train_all
    test_selected = test_all.select(range(n_test)) if n_test is not None else test_all

    train_val = train_selected.train_test_split(test_size=val_fraction, seed=seed)

    datasets_dict = {
        "train": train_val["train"],
        "val": train_val["test"],
        "test": test_selected,
    }

    id2label = dict(enumerate(train_selected.features["label"].names))
    label2id = {label: idx for idx, label in id2label.items()}

    return datasets_dict, id2label, label2id


def build_transforms(processor: ViTImageProcessor) -> tuple[Compose, Compose]:
    """Build training and validation transform pipelines from a ViT processor.

    Training transforms include ``RandomResizedCrop`` and ``RandomHorizontalFlip``
    for data augmentation. Validation/test transforms use ``Resize`` + ``CenterCrop``
    for deterministic evaluation.

    Parameters
    ----------
    processor : ViTImageProcessor
        Pretrained processor whose ``image_mean``, ``image_std``, and ``size``
        determine the normalization and spatial resolution.

    Returns
    -------
    train_transforms : Compose
        Transform pipeline for training data.
    val_transforms : Compose
        Transform pipeline for validation and test data.
    """
    normalizer = Normalize(mean=processor.image_mean, std=processor.image_std)
    size = processor.size["height"]

    common = [ToTensor(), normalizer]
    train_transforms = Compose([RandomResizedCrop(size), RandomHorizontalFlip(), *common])
    val_transforms = Compose([Resize(size), CenterCrop(size), *common])

    return train_transforms, val_transforms


def apply_transforms(transforms: Compose) -> callable:
    """Create a transform function compatible with ``Dataset.set_transform``.

    Parameters
    ----------
    transforms : Compose
        A torchvision ``Compose`` pipeline to apply to each image.

    Returns
    -------
    callable
        A function that takes a batch dict and adds ``"pixel_values"``.
    """

    def fn(data: dict[str, Any]) -> dict[str, Any]:
        data["pixel_values"] = [transforms(image) for image in data["img"]]
        return data

    return fn


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate a list of samples into a batched dict for the Trainer.

    Parameters
    ----------
    batch : list[dict[str, Any]]
        List of samples, each with ``"pixel_values"`` (Tensor) and ``"label"`` (int).

    Returns
    -------
    dict[str, torch.Tensor]
        Batched ``"pixel_values"`` and ``"labels"`` tensors.
    """
    pixel_values = torch.stack([d["pixel_values"] for d in batch])
    labels = torch.tensor([d["label"] for d in batch])
    return {"pixel_values": pixel_values, "labels": labels}


# ---------------------------------------------------------------------------
# Novel augmentations
# ---------------------------------------------------------------------------


class PatchShuffle:
    """Randomly permutes a subset of 16×16 patches within the image tensor.

    Since ViT tokenises images as a fixed 14×14 grid of 16×16 patches, shuffling
    a fraction of them forces the model to rely on cross-patch attention and
    positional encodings rather than local texture continuity — directly targeting
    the inductive biases ViT is designed to develop.

    Applied **after** ``ToTensor`` and **before** ``Normalize``.

    Parameters
    ----------
    p : float
        Probability of applying the transform.
    shuffle_ratio : float
        Fraction of the 196 patches to randomly permute.
    """

    def __init__(self, p: float = 0.5, shuffle_ratio: float = 0.3) -> None:
        self.p = p
        self.shuffle_ratio = shuffle_ratio

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        _, H, W = tensor.shape
        ps = 16
        ph, pw = H // ps, W // ps
        num_patches = ph * pw
        num_shuffle = max(2, int(num_patches * self.shuffle_ratio))

        result = tensor.clone()
        positions = torch.randperm(num_patches)[:num_shuffle].tolist()
        perm_order = torch.randperm(len(positions)).tolist()
        new_sources = [positions[i] for i in perm_order]

        # Buffer source patches before writing to avoid overwrite conflicts
        buf = {}
        for k in positions:
            r, c = k // pw, k % pw
            buf[k] = result[:, r * ps : (r + 1) * ps, c * ps : (c + 1) * ps].clone()

        for dst, src in zip(positions, new_sources):
            r, c = dst // pw, dst % pw
            result[:, r * ps : (r + 1) * ps, c * ps : (c + 1) * ps] = buf[src]

        return result


class GridMask:
    """Zeros a regular grid of small squares tiled across the image tensor.

    Unlike ``RandomErasing`` (single contiguous rectangle), GridMask removes a
    periodic grid pattern so some signal from every spatial region always remains,
    while still heavily testing reasoning under structured occlusion.

    Applied **after** ``ToTensor`` and **before** ``Normalize``.

    Parameters
    ----------
    p : float
        Probability of applying the transform.
    d_range : tuple[int, int]
        Min/max grid tile side length in pixels.
    ratio : float
        Fraction of each tile area to mask out.
    """

    def __init__(self, p: float = 0.5, d_range: tuple[int, int] = (40, 96), ratio: float = 0.4) -> None:
        self.p = p
        self.d_range = d_range
        self.ratio = ratio

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        _, H, W = tensor.shape
        d = torch.randint(self.d_range[0], self.d_range[1] + 1, (1,)).item()
        mask_len = max(1, int(d * self.ratio))
        ox = torch.randint(0, d, (1,)).item()
        oy = torch.randint(0, d, (1,)).item()

        mask = torch.ones(H, W, dtype=tensor.dtype)
        x = ox - d
        while x < W:
            x1, x2 = max(x, 0), min(x + mask_len, W)
            y = oy - d
            while y < H:
                y1, y2 = max(y, 0), min(y + mask_len, H)
                mask[y1:y2, x1:x2] = 0.0
                y += d
            x += d

        return tensor * mask.unsqueeze(0)


class FrequencyDropout:
    """Randomly zeros coefficients in the 2-D Fourier spectrum per channel.

    Removing spectral components eliminates periodic texture patterns, forcing
    the model to attend to structural and shape cues rather than fine-grained
    texture statistics — a shortcut CNNs exploit but ViTs should overcome.
    The effect is strongest at the frequencies chosen; dropping uniformly over
    all frequencies preferentially impacts mid-frequency texture detail.

    Applied **after** ``ToTensor`` and **before** ``Normalize``. Output is
    clamped to [0, 1] to absorb Gibbs ringing from partial IFFT reconstruction.

    Parameters
    ----------
    p : float
        Probability of applying the transform.
    drop_ratio : float
        Fraction of all H×W frequency coefficients to zero per channel.
    """

    def __init__(self, p: float = 0.5, drop_ratio: float = 0.1) -> None:
        self.p = p
        self.drop_ratio = drop_ratio

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.p:
            return tensor
        C, H, W = tensor.shape
        n_drop = max(1, int(H * W * self.drop_ratio))
        result = tensor.clone()
        for c in range(C):
            freq = torch.fft.fft2(tensor[c])
            drop_idx = torch.randperm(H * W)[:n_drop]
            flat = freq.reshape(-1).clone()
            flat[drop_idx] = 0.0
            result[c] = torch.fft.ifft2(flat.reshape(H, W)).real
        return result.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Enhanced transform builders
# ---------------------------------------------------------------------------


def build_enhanced_transforms(processor: ViTImageProcessor) -> tuple[Compose, Compose]:
    """Build training and validation pipelines with ViT-targeted novel augmentations.

    Inserts :class:`GridMask`, :class:`FrequencyDropout`, and :class:`PatchShuffle`
    between ``ToTensor`` and ``Normalize`` in the training pipeline. The validation
    pipeline is identical to :func:`build_transforms` so evaluation metrics remain
    directly comparable.

    Parameters
    ----------
    processor : ViTImageProcessor
        Pretrained processor providing normalisation parameters and image size.

    Returns
    -------
    train_transforms : Compose
        Augmented training pipeline.
    val_transforms : Compose
        Standard deterministic validation / test pipeline.
    """
    normalizer = Normalize(mean=processor.image_mean, std=processor.image_std)
    size = processor.size["height"]

    novel_augs = [
        GridMask(p=0.2),
        FrequencyDropout(p=0.2, drop_ratio=0.1),
        PatchShuffle(p=0.2, shuffle_ratio=0.3),
    ]
    train_transforms = Compose([RandomResizedCrop(size), RandomHorizontalFlip(), ToTensor(), *novel_augs, normalizer])
    val_transforms = Compose([Resize(size), CenterCrop(size), ToTensor(), normalizer])
    return train_transforms, val_transforms


def build_augmentation_previews(raw_pil: Any, processor: ViTImageProcessor) -> dict[str, Any]:
    """Apply each novel augmentation independently to a PIL image for visual comparison.

    Each augmentation is applied at ``p=1.0`` to the same base image so its
    individual effect is isolated. A final ``"Combined"`` entry applies all three
    in sequence, matching the training pipeline order.

    Parameters
    ----------
    raw_pil : PIL.Image.Image
        Unaugmented source image (any size; resized to match the processor).
    processor : ViTImageProcessor
        Pretrained processor providing the target image size.

    Returns
    -------
    dict[str, PIL.Image.Image]
        Ordered mapping: Original → GridMask → FrequencyDropout →
        PatchShuffle → Combined.
    """

    size = processor.size["height"]
    to_tensor = Compose([Resize(size), CenterCrop(size), ToTensor()])

    def t2pil(t: torch.Tensor) -> Any:
        arr = (t.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    base = to_tensor(raw_pil)
    return {
        "Original": t2pil(base),
        "GridMask": t2pil(GridMask(p=1.0)(base.clone())),
        "FrequencyDropout": t2pil(FrequencyDropout(p=1.0)(base.clone())),
        "PatchShuffle": t2pil(PatchShuffle(p=1.0)(base.clone())),
        "Combined": t2pil(PatchShuffle(p=1.0)(FrequencyDropout(p=1.0)(GridMask(p=1.0)(base.clone())))),
    }
