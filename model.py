"""ViT model loading with LoRA adapter configuration.

Loads a pretrained ``ViTForImageClassification`` from Hugging Face and applies
Low-Rank Adaptation (LoRA) to the attention query and value projections,
enabling parameter-efficient fine-tuning.
"""

from peft import LoraConfig, PeftModel, get_peft_model
from transformers import ViTForImageClassification


def load_vit_with_lora(
    model_id: str = "google/vit-base-patch16-224",
    num_labels: int = 10,
    lora_r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
) -> PeftModel:
    """Load a pretrained ViT and apply LoRA adapters to attention projections.

    Parameters
    ----------
    model_id : str
        Hugging Face model identifier for the pretrained ViT.
    num_labels : int
        Number of output classes for the classification head.
    lora_r : int
        Rank of the LoRA decomposition.
    lora_alpha : int
        Scaling factor for LoRA updates.
    lora_dropout : float
        Dropout probability applied to LoRA layers.

    Returns
    -------
    PeftModel
        The ViT model wrapped with LoRA adapters. Only LoRA parameters
        and the classification head are trainable.
    """
    model = ViTForImageClassification.from_pretrained(model_id, num_labels=num_labels, ignore_mismatched_sizes=True)

    lora_config = LoraConfig(
        r=lora_r,
        target_modules=["query", "value"],
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model
