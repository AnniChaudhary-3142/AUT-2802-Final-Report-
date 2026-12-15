"""Part (c)(III): visual proof that the augmentations are applied correctly.

Produces two figures in results/figures/:
  aug_grid.png    one row per source image, columns = independent random draws
                  of the full pipeline (shows the transforms are STOCHASTIC)
  cutout_grid.png Cutout at several hole sizes, p=1.0 so a hole always appears
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config
import data as data_mod


def denormalize(t: torch.Tensor) -> np.ndarray:
    """Undo Normalize so the figure shows human-viewable pixels."""
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    return (t.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def figure_pipeline(n_images: int, n_draws: int, seed: int, out_name: str) -> None:
    ds = data_mod.raw_trainval()
    aug = data_mod.AugConfig()
    tf = data_mod.build_train_transform(aug)
    eval_tf = data_mod.build_eval_transform(aug.image_size)

    rng = np.random.default_rng(seed)
    picks = rng.choice(len(ds), size=n_images, replace=False)

    cols = n_draws + 1
    fig, axes = plt.subplots(n_images, cols, figsize=(1.7 * cols, 1.8 * n_images))
    axes = np.atleast_2d(axes)

    for r, idx in enumerate(picks):
        img, label = ds[int(idx)]
        name = ds.classes[label].replace("_", " ")

        axes[r, 0].imshow(denormalize(eval_tf(img)))
        axes[r, 0].set_ylabel(name, fontsize=7, rotation=0,
                              ha="right", va="center", labelpad=6)
        if r == 0:
            axes[r, 0].set_title("original\n(centre crop)", fontsize=8)

        for c in range(1, cols):
            torch.manual_seed(seed * 1000 + r * 50 + c)
            np.random.seed(seed * 1000 + r * 50 + c)
            axes[r, c].imshow(denormalize(tf(img)))
            if r == 0:
                axes[r, c].set_title(f"draw {c}", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)

    fig.suptitle(
        "Training augmentation pipeline: RandomResizedCrop + HFlip + Rotation "
        "+ ColorJitter + Cutout\n(each column is an independent random draw of "
        "the same source image)",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = config.FIGURES_DIR / out_name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def figure_cutout(lengths: list[int], seed: int, out_name: str) -> None:
    ds = data_mod.raw_trainval()
    aug = data_mod.AugConfig()
    base = data_mod.build_eval_transform(aug.image_size)

    rng = np.random.default_rng(seed + 7)
    picks = rng.choice(len(ds), size=3, replace=False)

    cols = len(lengths) + 1
    fig, axes = plt.subplots(3, cols, figsize=(1.7 * cols, 5.4))
    axes = np.atleast_2d(axes)

    for r, idx in enumerate(picks):
        img, label = ds[int(idx)]
        tensor = base(img)
        axes[r, 0].imshow(denormalize(tensor))
        axes[r, 0].set_ylabel(ds.classes[label].replace("_", " "), fontsize=7,
                              rotation=0, ha="right", va="center", labelpad=6)
        if r == 0:
            axes[r, 0].set_title("no Cutout", fontsize=8)

        for c, length in enumerate(lengths, start=1):
            np.random.seed(seed + r * 31 + c)
            torch.manual_seed(seed + r * 31 + c)
            cut = data_mod.Cutout(n_holes=1, length=length, p=1.0)
            axes[r, c].imshow(denormalize(cut(tensor.clone())))
            if r == 0:
                frac = (length ** 2) / (aug.image_size ** 2) * 100
                axes[r, c].set_title(f"{length}px\n(≤{frac:.0f}% area)", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)

    fig.suptitle(
        "Cutout (DeVries & Taylor, 2017) at increasing hole size, p = 1.0.\n"
        "Holes are grey because Cutout is applied after Normalize, so the "
        "masked region equals the dataset mean colour.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = config.FIGURES_DIR / out_name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Part (c)(III) augmentation figures")
    p.add_argument("--n-images", type=int, default=4)
    p.add_argument("--n-draws", type=int, default=5)
    p.add_argument("--cutout-lengths", type=int, nargs="*",
                   default=[28, 56, 96, 128])
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    figure_pipeline(args.n_images, args.n_draws, args.seed, "aug_grid.png")
    figure_cutout(args.cutout_lengths, args.seed, "cutout_grid.png")


if __name__ == "__main__":
    main()
