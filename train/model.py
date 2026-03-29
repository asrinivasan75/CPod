"""EfficientNet-B0 fine-tuned for wake/no_wake binary classification."""

import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def build_model(num_classes=2, freeze=True):
    """
    Build EfficientNet-B0 with pretrained ImageNet weights.
    Freezes all but the last 2 blocks + classifier head.
    """
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)

    if freeze:
        # Freeze everything first
        for param in model.parameters():
            param.requires_grad = False

        # Unfreeze last 2 blocks of the features (blocks are in model.features)
        # EfficientNet-B0 features has 9 sequential blocks (0-8)
        for block in model.features[-2:]:
            for param in block.parameters():
                param.requires_grad = True

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )

    return model


def get_param_groups(model, lr_head=1e-3, lr_backbone=1e-5):
    """Return parameter groups with differential learning rates."""
    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}

    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]

    return [
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ]
