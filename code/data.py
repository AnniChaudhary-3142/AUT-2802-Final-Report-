"""Dataset, augmentation pipeline and Cutout for Oxford-IIIT Pet.

Covers exam parts (c)(I) augmentation choice and (c)(II) Cutout.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

import config


# --------------------------------------------------------------- Cutout
class Cutout:
    """Cutout (DeVries & Taylor, 2017), arXiv:1708.04552.

    Zeroes `n_holes` square regions of side `length` in a NORMALISED tensor.
    Applying it after Normalize means the hole takes the dataset mean colour
    in original pixel space, which is the behaviour described in the paper.

    Hole centres are sampled uniformly over the image and then clipped, so
    holes near the border are partially outside the frame. That is deliberate
    in the original implementation: it makes the occluded area vary, rather
    than always removing exactly length^2 pixels.
    """

    def __init__(self, n_holes: int = 1, length: int = 56, p: float = 0.5):
        self.n_holes = n_holes
        self.length = length
        self.p = p

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.length <= 0 or torch.rand(1).item() > self.p:
            return img

        h, w = img.shape[1], img.shape[2]
        mask = np.ones((h, w), dtype=np.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1, y2 = np.clip([y - self.length // 2, y + self.length // 2], 0, h)
            x1, x2 = np.clip([x - self.length // 2, x + self.length // 2], 0, w)
            mask[y1:y2, x1:x2] = 0.0

        return img * torch.from_numpy(mask).expand_as(img)

    def __repr__(self) -> str:
        return f"Cutout(n_holes={self.n_holes}, length={self.length}, p={self.p})"


# ------------------------------------------------------- transform specs
@dataclass
class AugConfig:
    """Knobs for the augmentation pipeline (several are tuned in part (d))."""

    image_size: int = config.IMAGE_SIZE
    # Geometric
    random_resized_crop: bool = True
    crop_scale: tuple[float, float] = (0.70, 1.0)
    hflip_p: float = 0.5
    rotation_deg: float = 15.0
    # Photometric. NOTE: hue is deliberately near-zero - see README part (c)(I).
    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.15
    hue: float = 0.02
    # Occlusion
    cutout_holes: int = 1
    cutout_length: int = 56
    cutout_p: float = 0.5

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def build_train_transform(cfg: AugConfig) -> transforms.Compose:
    ops: list = []

    # Rotation goes FIRST, before the crop. Rotating an already-cropped 224px
    # tensor leaves black triangular corners, which are an artefact the model
    # can learn but which never occur at test time. Rotating the full-size PIL
    # image and cropping afterwards removes most of that fill.
    if cfg.rotation_deg > 0:
        ops.append(transforms.RandomRotation(cfg.rotation_deg, expand=False))

    if cfg.random_resized_crop:
        ops.append(
            transforms.RandomResizedCrop(
                cfg.image_size, scale=cfg.crop_scale, ratio=(0.80, 1.25)
            )
        )
    else:
        ops += [
            transforms.Resize(int(cfg.image_size * 1.14)),
            transforms.RandomCrop(cfg.image_size),
        ]

    if cfg.hflip_p > 0:
        ops.append(transforms.RandomHorizontalFlip(p=cfg.hflip_p))
    if any((cfg.brightness, cfg.contrast, cfg.saturation, cfg.hue)):
        ops.append(
            transforms.ColorJitter(
                brightness=cfg.brightness,
                contrast=cfg.contrast,
                saturation=cfg.saturation,
                hue=cfg.hue,
            )
        )

    ops += [
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ]

    # Cutout last: it operates on the normalised tensor.
    if cfg.cutout_length > 0 and cfg.cutout_p > 0:
        ops.append(Cutout(cfg.cutout_holes, cfg.cutout_length, cfg.cutout_p))

    return transforms.Compose(ops)


def build_eval_transform(image_size: int = config.IMAGE_SIZE) -> transforms.Compose:
    """Deterministic centre-crop pipeline, used for the held-out test set."""
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ]
    )


# ------------------------------------------------------------ dataloaders
class _TransformedSubset(torch.utils.data.Dataset):
    """Subset wrapper that applies its own transform.

    Needed because train and val come from the same `trainval` split but may
    use different pipelines. Holding one dataset object and re-assigning
    `.transform` would silently affect both.
    """

    def __init__(self, base: OxfordIIITPet, indices, transform):
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, target = self.base[self.indices[i]]   # base has transform=None
        return self.transform(img), target


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: list[str] = field(default_factory=list)


def build_dataloaders(
    aug: Optional[AugConfig] = None,
    batch_size: int = 32,
    augment_val: bool = True,
    download: bool = True,
    num_workers: Optional[int] = None,
    seed: int = config.SEED,
) -> DataBundle:
    """Build train/val/test loaders.

    `augment_val=True` follows the exam text, which asks for augmentation to be
    applied randomly on the TRAINING AND VALIDATION data. Be aware of the
    consequence and discuss it in the report: a stochastically augmented
    validation set makes val metrics noisier and systematically lower than
    clean-image accuracy, so early stopping and Ray Tune are selecting on a
    harder, higher-variance signal. The held-out TEST set is always
    deterministic, so reported final numbers remain comparable.
    """
    aug = aug or AugConfig()
    num_workers = config.safe_num_workers() if num_workers is None else num_workers
    root = str(config.DATA_ROOT)

    # transform=None: the Subset wrapper applies the transform instead.
    base_trainval = OxfordIIITPet(
        root=root, split="trainval", target_types="category",
        transform=None, download=download,
    )
    test_set = OxfordIIITPet(
        root=root, split="test", target_types="category",
        transform=build_eval_transform(aug.image_size), download=download,
    )

    # Deterministic, seed-controlled split of trainval -> train / val.
    n = len(base_trainval)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = int(round(n * config.VAL_FRACTION))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_tf = build_train_transform(aug)
    val_tf = train_tf if augment_val else build_eval_transform(aug.image_size)

    train_set = _TransformedSubset(base_trainval, train_idx, train_tf)
    val_set = _TransformedSubset(base_trainval, val_idx, val_tf)

    common = dict(
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return DataBundle(
        train=DataLoader(train_set, batch_size=batch_size, shuffle=True,
                         drop_last=True, **common),
        val=DataLoader(val_set, batch_size=batch_size, shuffle=False, **common),
        test=DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
        classes=list(base_trainval.classes),
    )


def raw_trainval(download: bool = True) -> OxfordIIITPet:
    """Un-transformed dataset, for the augmentation figures in part (c)(III)."""
    return OxfordIIITPet(
        root=str(config.DATA_ROOT), split="trainval", target_types="category",
        transform=None, download=download,
    )
