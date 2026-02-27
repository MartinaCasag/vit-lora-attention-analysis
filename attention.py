"""Attention analysis methods for Vision Transformers.

Implements two complementary approaches to visualize how a ViT model attends
to different image patches:

- **Attention Rollout** recursively multiplies attention matrices across layers,
  accounting for residual connections, to approximate the total attention flow
  from the CLS token to each input patch.

- **Attention Flow** formulates attention propagation as a maximum-flow problem
  on a layered graph and solves it with the Edmonds-Karp algorithm, following
  Abnar & Zuidema (2020), "Quantifying Attention Flow in Transformers."
"""

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from torch import nn


def extract_attentions(
    model: nn.Module,
    pixel_values: torch.Tensor,
    num_classes: int | None = None,
) -> tuple[tuple[torch.Tensor, ...], int]:
    """Extract attention maps and predicted class from a forward pass.

    Temporarily switches the model to eager attention (required for
    ``output_attentions=True``) and runs inference in no-grad mode.

    Parameters
    ----------
    model : nn.Module
        A ViT model (optionally wrapped with PEFT/LoRA).
    pixel_values : torch.Tensor
        Input tensor of shape ``(1, 3, 224, 224)``.
    num_classes : int or None
        If set, the predicted class is determined by taking argmax over only
        the first ``num_classes`` logits. Use this when the model head has more
        outputs than the fine-tuning task (e.g. 1000-class ImageNet head
        fine-tuned on 10-class CIFAR-10), so predictions are always mapped to
        a valid task class rather than an arbitrary ImageNet index.

    Returns
    -------
    attentions : tuple[torch.Tensor, ...]
        Tuple of 12 attention tensors, each of shape ``(1, 12, 197, 197)``.
    predicted_class : int
        Index of the predicted class from the logits.
    """
    model.eval()
    # Switch from SDPA to eager attention so output_attentions works
    base = model.base_model.model if hasattr(model, "base_model") else model
    original_impl = getattr(base.config, "_attn_implementation", None)
    base.config._attn_implementation = "eager"
    # Also update each ViT layer's self-attention module
    for layer in base.vit.encoder.layer:
        layer.attention.attention._attn_implementation = "eager"
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, output_attentions=True)
    # Restore original implementation
    if original_impl is not None:
        base.config._attn_implementation = original_impl
        for layer in base.vit.encoder.layer:
            layer.attention.attention._attn_implementation = original_impl
    attentions = outputs.attentions  # tuple of 12 tensors, each [1, 12, 197, 197]
    logits = outputs.logits
    predicted_class = (logits[:, :num_classes] if num_classes is not None else logits).argmax(-1).item()
    return attentions, predicted_class


def attention_rollout(
    attentions: tuple[torch.Tensor, ...],
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """Compute attention rollout across all transformer layers.

    Recursively multiplies layer attention matrices (with residual connection
    modeled as a 50/50 blend with the identity matrix) to compute the total
    attention from the CLS token to each spatial patch.

    Parameters
    ----------
    attentions : tuple[torch.Tensor, ...]
        Per-layer attention tensors of shape ``(1, num_heads, seq_len, seq_len)``.
    head_fusion : str
        How to fuse multi-head attention: ``"mean"``, ``"max"``, or ``"min"``.
    discard_ratio : float
        Fraction of lowest attention values to zero out before accumulation.
        Set to ``0.0`` to keep all values.

    Returns
    -------
    np.ndarray
        A ``(14, 14)`` array of CLS-to-patch attention values.
    """
    result = None
    for attn_raw in attentions:
        # attn_raw: [1, 12, 197, 197] -> [12, 197, 197]
        attn = attn_raw.squeeze(0)

        # Fuse heads
        if head_fusion == "mean":
            fused = attn.mean(dim=0)
        elif head_fusion == "max":
            fused = attn.max(dim=0).values
        elif head_fusion == "min":
            fused = attn.min(dim=0).values
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

        # Discard low-attention values
        if discard_ratio > 0:
            flat = fused.flatten()
            threshold = torch.quantile(flat, discard_ratio)
            fused = fused * (fused >= threshold).float()

        # Add identity for residual connection
        seq_len = fused.size(0)
        identity = torch.eye(seq_len, device=fused.device)
        fused = 0.5 * fused + 0.5 * identity

        # Row-normalize
        fused = fused / fused.sum(dim=-1, keepdim=True)

        # Accumulate
        if result is None:
            result = fused
        else:
            result = fused @ result

    # Extract CLS row (index 0), skip CLS-to-CLS (index 0), take patch tokens (1:)
    cls_attention = result[0, 1:]  # 196 values
    cls_attention = cls_attention.reshape(14, 14)
    return cls_attention.detach().cpu().numpy()


def attention_flow(attentions: tuple[torch.Tensor, ...], head_fusion: str = "mean") -> np.ndarray:
    """Compute attention flow using the max-flow algorithm.

    Constructs a layered directed graph where edge capacities are derived
    from the (fused and normalized) attention weights, then solves a
    maximum-flow problem from each input patch token to the output CLS
    token. Higher flow values indicate stronger information pathways.

    Parameters
    ----------
    attentions : tuple[torch.Tensor, ...]
        Per-layer attention tensors of shape ``(1, num_heads, seq_len, seq_len)``.
    head_fusion : str
        How to fuse multi-head attention: ``"mean"``, ``"max"``, or ``"min"``.

    Returns
    -------
    np.ndarray
        A ``(14, 14)`` array of max-flow values normalized to ``[0, 1]``.
    """
    num_layers = len(attentions)
    seq_len = attentions[0].size(-1)  # 197
    num_nodes = (num_layers + 1) * seq_len  # 13 * 197 = 2561

    # Precompute fused attention matrices
    fused_layers = []
    for attn_raw in attentions:
        attn = attn_raw.squeeze(0)
        if head_fusion == "mean":
            fused = attn.mean(dim=0)
        elif head_fusion == "max":
            fused = attn.max(dim=0).values
        elif head_fusion == "min":
            fused = attn.min(dim=0).values
        else:
            raise ValueError(f"Unknown head_fusion: {head_fusion}")

        identity = torch.eye(seq_len, device=fused.device)
        fused = 0.5 * fused + 0.5 * identity
        fused = fused / fused.sum(dim=-1, keepdim=True)
        fused_layers.append(fused.detach().cpu().numpy())

    # Build adjacency: edge from (layer, j) -> (layer+1, i) with capacity fused[i, j]
    rows, cols, data = [], [], []
    for layer_idx, fused in enumerate(fused_layers):
        for i in range(seq_len):
            for j in range(seq_len):
                capacity = fused[i, j]
                if capacity > 0:
                    src = layer_idx * seq_len + j
                    dst = (layer_idx + 1) * seq_len + i
                    rows.append(src)
                    cols.append(dst)
                    data.append(int(capacity * 10000))

    graph = csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))

    # Sink is output CLS token: node (num_layers, 0)
    sink = num_layers * seq_len + 0

    # Compute max-flow for each input patch token
    num_patches = seq_len - 1  # 196
    flow_values = np.zeros(num_patches)
    for patch_idx in range(num_patches):
        source = 0 * seq_len + (patch_idx + 1)  # input patch token at layer 0
        result = maximum_flow(graph, source, sink)
        flow_values[patch_idx] = result.flow_value

    # Normalize to [0, 1]
    if flow_values.max() > 0:
        flow_values = flow_values / flow_values.max()

    return flow_values.reshape(14, 14)
