"""Attention map visualization for Vision Transformers.

Creates attention overlay figures with per-map normalization and colorbars,
saved as high-resolution PNGs.
"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _normalize(m: np.ndarray) -> np.ndarray:
    """Min-max normalize an array to [0, 1]."""
    lo, hi = m.min(), m.max()
    if hi - lo < 1e-10:
        return np.zeros_like(m)
    return (m - lo) / (hi - lo)


def _upsample(m: np.ndarray, size: int = 224) -> np.ndarray:
    """Upsample a 14×14 map to size×size via bilinear interpolation."""
    return np.array(Image.fromarray(m.astype(np.float32)).resize((size, size), Image.BILINEAR))


def visualize_attention(
    original_image: Image.Image,
    rollout_map: np.ndarray,
    flow_map: np.ndarray,
    predicted_label: str,
    true_label: str,
    save_path: str,
    alpha: float = 0.5,
) -> None:
    """Create and save a 3-panel attention visualization.

    Panels show (left to right): the original image with true label,
    the attention rollout overlay, and the attention flow overlay.
    Both overlays display the predicted label. Maps are independently
    normalized to [0, 1] so that the full colormap range is used.

    Parameters
    ----------
    original_image : Image.Image
        Raw PIL image before preprocessing (any size).
    rollout_map : np.ndarray
        Attention rollout heatmap of shape ``(14, 14)``.
    flow_map : np.ndarray
        Attention flow heatmap of shape ``(14, 14)``.
    predicted_label : str
        Human-readable predicted class name.
    true_label : str
        Human-readable ground-truth class name.
    save_path : str
        File path for the output PNG.
    alpha : float
        Opacity of the attention overlay (0 = transparent, 1 = opaque).
    """
    original_resized = original_image.resize((224, 224), Image.BILINEAR)
    rollout_up = _upsample(_normalize(rollout_map))
    flow_up = _upsample(_normalize(flow_map))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_resized)
    axes[0].set_title(f"Original\nTrue: {true_label}")
    axes[0].axis("off")

    axes[1].imshow(original_resized)
    im1 = axes[1].imshow(rollout_up, cmap="jet", alpha=alpha, vmin=0, vmax=1)
    axes[1].set_title(f"Attention Rollout\nPredicted: {predicted_label}")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Attention")

    axes[2].imshow(original_resized)
    im2 = axes[2].imshow(flow_up, cmap="jet", alpha=alpha, vmin=0, vmax=1)
    axes[2].set_title(f"Attention Flow\nPredicted: {predicted_label}")
    axes[2].axis("off")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Flow")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Attention visualization saved to {save_path}")


def visualize_attention_comparison(
    row1_image: Image.Image,
    row1_rollout: np.ndarray,
    row1_flow: np.ndarray,
    row2_image: Image.Image,
    row2_rollout: np.ndarray,
    row2_flow: np.ndarray,
    row1_predicted: str,
    row2_predicted: str,
    true_label: str,
    save_path: str,
    row1_label: str = "Standard",
    row2_label: str = "Enhanced",
    alpha: float = 0.5,
) -> None:
    """Create and save a 3×3 comparison figure with a difference row.

    Row 1 and 2 show input images with their normalized rollout and flow
    overlays. Row 3 shows the signed difference (row2 − row1) for both
    rollout and flow using a diverging colormap (blue = row1 higher,
    red = row2 higher) with its own independent scale.

    Parameters
    ----------
    row1_image : Image.Image
        PIL image for the top row.
    row1_rollout : np.ndarray
        Attention rollout heatmap ``(14, 14)`` for the top row.
    row1_flow : np.ndarray
        Attention flow heatmap ``(14, 14)`` for the top row.
    row2_image : Image.Image
        PIL image for the bottom row.
    row2_rollout : np.ndarray
        Attention rollout heatmap ``(14, 14)`` for the bottom row.
    row2_flow : np.ndarray
        Attention flow heatmap ``(14, 14)`` for the bottom row.
    row1_predicted : str
        Predicted label shown in the top row titles.
    row2_predicted : str
        Predicted label shown in the bottom row titles.
    true_label : str
        Ground-truth class name shown in the figure title.
    save_path : str
        File path for the output PNG.
    row1_label : str
        Human-readable name for the top row (e.g. ``"Standard Augmentation"``).
    row2_label : str
        Human-readable name for the bottom row (e.g. ``"Enhanced Augmentation"``).
    alpha : float
        Opacity of the attention overlay (0 = transparent, 1 = opaque).
    """
    img1 = row1_image.resize((224, 224), Image.BILINEAR)
    img2 = row2_image.resize((224, 224), Image.BILINEAR)

    # Normalize each map independently to [0,1] for display
    r1_norm, r2_norm = _normalize(row1_rollout), _normalize(row2_rollout)
    f1_norm, f2_norm = _normalize(row1_flow), _normalize(row2_flow)

    fig, axes = plt.subplots(3, 3, figsize=(18, 15))

    # Row 1 & 2: model overlays with shared [0,1] scale
    rows = [
        (axes[0], img1, r1_norm, f1_norm, row1_predicted, row1_label),
        (axes[1], img2, r2_norm, f2_norm, row2_predicted, row2_label),
    ]
    for ax_row, img, rollout, flow, pred, row_label in rows:
        ax_row[0].imshow(img)
        ax_row[0].set_title(f"{row_label} Input\nTrue: {true_label}")
        ax_row[0].axis("off")

        ax_row[1].imshow(img)
        im_r = ax_row[1].imshow(_upsample(rollout), cmap="jet", alpha=alpha, vmin=0, vmax=1)
        ax_row[1].set_title(f"{row_label} Rollout\nPred: {pred}")
        ax_row[1].axis("off")
        fig.colorbar(im_r, ax=ax_row[1], fraction=0.046, pad=0.04, label="Attention")

        ax_row[2].imshow(img)
        im_f = ax_row[2].imshow(_upsample(flow), cmap="jet", alpha=alpha, vmin=0, vmax=1)
        ax_row[2].set_title(f"{row_label} Flow\nPred: {pred}")
        ax_row[2].axis("off")
        fig.colorbar(im_f, ax=ax_row[2], fraction=0.046, pad=0.04, label="Flow")

    # Row 3: signed difference maps (row2 - row1) with diverging colormap
    diff_rollout = _upsample(r2_norm - r1_norm)
    diff_flow = _upsample(f2_norm - f1_norm)
    r_lim = max(abs(diff_rollout.min()), abs(diff_rollout.max()), 1e-10)
    f_lim = max(abs(diff_flow.min()), abs(diff_flow.max()), 1e-10)

    axes[2][0].imshow(img1)
    axes[2][0].set_title("Reference Image")
    axes[2][0].axis("off")

    im_dr = axes[2][1].imshow(diff_rollout, cmap="RdBu_r", vmin=-r_lim, vmax=r_lim)
    axes[2][1].set_title("Δ Rollout")
    axes[2][1].axis("off")
    fig.colorbar(im_dr, ax=axes[2][1], fraction=0.046, pad=0.04, label="Δ Attention")

    im_df = axes[2][2].imshow(diff_flow, cmap="RdBu_r", vmin=-f_lim, vmax=f_lim)
    axes[2][2].set_title("Δ Flow")
    axes[2][2].axis("off")
    fig.colorbar(im_df, ax=axes[2][2], fraction=0.046, pad=0.04, label="Δ Flow")

    delta_note = f"Δ = {row2_label} − {row1_label} (red ↑ / blue ↓)"
    plt.suptitle(f"{row1_label} vs {row2_label} — True: {true_label}\n{delta_note}", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Comparison saved to {save_path}")


def visualize_augmentation_preview(previews: dict, save_path: str) -> None:
    """Save a 1×N figure showing the effect of each novel augmentation in isolation.

    Each panel displays one entry from ``previews`` with its name as the title,
    making it easy to inspect what each transform does to the same source image
    before the model ever sees training data.

    Parameters
    ----------
    previews : dict[str, PIL.Image.Image]
        Ordered mapping of augmentation name → PIL image. The first entry is
        expected to be the unaugmented original.
    save_path : str
        File path for the output PNG.
    """
    n = len(previews)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    for ax, (name, img) in zip(axes, previews.items()):
        ax.imshow(img)
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    plt.suptitle("Novel Augmentation Preview", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Augmentation preview saved to {save_path}")
