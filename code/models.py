"""Model registry and classifier-head surgery.

Primary model for this report: regnet_x_1_6gf.
The X-variant is chosen over RegNet_Y on purpose: RegNet_Y adds
squeeze-and-excitation, which EfficientNet's MBConv blocks also use. Using
RegNet_X keeps the three architectures in the group report mechanistically
distinct (multi-branch / MBConv+SE / grouped-conv bottleneck).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision import models

import config


@dataclass(frozen=True)
class ModelSpec:
    builder: str        # torchvision factory function name
    weights_enum: str   # torchvision weights enum name
    preferred: str      # weights member to use for "default weights"
    head: str           # dotted path to the final Linear layer
    input_size: int = config.IMAGE_SIZE


REGISTRY: dict[str, ModelSpec] = {
    # --- primary choice -------------------------------------------------
    "regnet_x_1_6gf": ModelSpec("regnet_x_1_6gf", "RegNet_X_1_6GF_Weights",
                                "IMAGENET1K_V2", "fc"),
    # --- RegNet family, for the intra-family scaling study --------------
    "regnet_x_400mf": ModelSpec("regnet_x_400mf", "RegNet_X_400MF_Weights",
                                "IMAGENET1K_V2", "fc"),
    "regnet_x_800mf": ModelSpec("regnet_x_800mf", "RegNet_X_800MF_Weights",
                                "IMAGENET1K_V2", "fc"),
    "regnet_x_3_2gf": ModelSpec("regnet_x_3_2gf", "RegNet_X_3_2GF_Weights",
                                "IMAGENET1K_V2", "fc"),
    # --- attention-based alternative (one-line swap) --------------------
    "swin_t": ModelSpec("swin_t", "Swin_T_Weights", "IMAGENET1K_V1", "head"),
    "vit_b_16": ModelSpec("vit_b_16", "ViT_B_16_Weights", "IMAGENET1K_V1",
                          "heads.head"),
    # --- groupmates' models, so you can reproduce their rows if needed --
    "efficientnet_b0": ModelSpec("efficientnet_b0", "EfficientNet_B0_Weights",
                                 "IMAGENET1K_V1", "classifier.1"),
    "inception_v3": ModelSpec("inception_v3", "Inception_V3_Weights",
                              "IMAGENET1K_V1", "fc", input_size=299),
    "resnet50": ModelSpec("resnet50", "ResNet50_Weights", "IMAGENET1K_V2", "fc"),
}


def _get_module(root: nn.Module, path: str) -> nn.Module:
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _set_module(root: nn.Module, path: str, new: nn.Module) -> None:
    parts = path.split(".")
    parent = _get_module(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def build_model(
    name: str = "regnet_x_1_6gf",
    pretrained: bool = True,
    num_classes: int = config.NUM_CLASSES,
    dropout: float = 0.0,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Instantiate a model and retarget its classifier to `num_classes`.

    pretrained=True  -> ImageNet "default weights"  (part (b), arm 1)
    pretrained=False -> random initialisation       (part (b), arm 2)
    """
    if name not in REGISTRY:
        raise KeyError(f"Unknown model {name!r}. Known: {sorted(REGISTRY)}")
    spec = REGISTRY[name]

    weights = None
    if pretrained:
        enum = getattr(models, spec.weights_enum)
        weights = getattr(enum, spec.preferred, None) or enum.DEFAULT

    kwargs = {"weights": weights}
    if name == "inception_v3":
        # Inception's aux head must be built to match the checkpoint, then
        # disabled, or loading the pretrained weights fails.
        kwargs.update(aux_logits=True, init_weights=not pretrained)

    model = getattr(models, spec.builder)(**kwargs)

    if name == "inception_v3":
        model.aux_logits = False
        model.AuxLogits = None

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    old_head = _get_module(model, spec.head)
    if not isinstance(old_head, nn.Linear):
        raise TypeError(f"{name}: expected Linear at {spec.head!r}, got {type(old_head)}")

    new_head: nn.Module = nn.Linear(old_head.in_features, num_classes)
    if dropout > 0:
        new_head = nn.Sequential(nn.Dropout(p=dropout), new_head)
    _set_module(model, spec.head, new_head)

    return model


def input_size(name: str) -> int:
    return REGISTRY[name].input_size


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Weight regularisation, part (c).

    Decay is applied to weight matrices only. Biases and normalisation
    parameters are excluded, which is standard practice: shrinking them
    towards zero costs accuracy without meaningfully constraining capacity.
    """
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    # Quick smoke test: prints the table you need for report part (a).
    print(f"{'model':20s} {'total':>12s} {'trainable':>12s}  input")
    for name in ("regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf",
                 "regnet_x_3_2gf", "swin_t"):
        m = build_model(name, pretrained=False)
        tot, tr = count_parameters(m)
        print(f"{name:20s} {tot:12,d} {tr:12,d}  {input_size(name)}")
        del m
