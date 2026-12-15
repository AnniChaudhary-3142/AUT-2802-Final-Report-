"""Report figures from the saved JSON results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

ARM_LABEL = {
    "default_weights": "ImageNet default weights",
    "random_weights": "Random init (same LR)",
    "random_weights_tuned_lr": "Random init (tuned LR)",
}


def _runs_of(entry: dict) -> list[dict]:
    """Per-seed runs for one arm/config, tolerating the old single-run schema."""
    return entry["runs"] if "runs" in entry else [entry]


def _mean_curve(runs: list[dict], key: str) -> list[float]:
    """Mean across seeds, truncated to the shortest run (early stopping differs)."""
    n = min(len(r["history"][key]) for r in runs)
    return [sum(r["history"][key][i] for r in runs) / len(runs) for i in range(n)]


def plot_part_b(json_path: Path) -> Path:
    payload = json.loads(Path(json_path).read_text())
    arms = payload["arms"]
    model = payload["model"]
    seeds = payload.get("seeds", [None])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    for i, (arm, entry) in enumerate(arms.items()):
        runs = _runs_of(entry)
        color = f"C{i}"
        label = ARM_LABEL.get(arm, arm)
        # individual seeds, thin
        for r in runs:
            ep = range(1, len(r["history"]["val_acc"]) + 1)
            ax1.plot(ep, [a * 100 for a in r["history"]["val_acc"]],
                     color=color, alpha=0.28, lw=1.0)
            ax2.plot(ep, r["history"]["val_loss"], color=color, alpha=0.28, lw=1.0)
        # mean across seeds, thick
        mv = _mean_curve(runs, "val_acc")
        ml = _mean_curve(runs, "val_loss")
        ax1.plot(range(1, len(mv) + 1), [a * 100 for a in mv],
                 color=color, lw=2.2, label=label)
        ax2.plot(range(1, len(ml) + 1), ml, color=color, lw=2.2, label=label)

    ax1.set_xlabel("epoch"); ax1.set_ylabel("validation accuracy (%)")
    ax1.set_title("Validation accuracy")
    ax1.legend(fontsize=8); ax1.grid(alpha=0.3)
    ax2.set_xlabel("epoch"); ax2.set_ylabel("validation loss")
    ax2.set_title("Validation loss")
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    n = len(seeds)
    fig.suptitle(f"Part (b) - {model}: default vs random initialisation\n"
                 f"thin = individual seeds ({n}), thick = mean", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out = config.FIGURES_DIR / f"part_b_{model}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_part_c(json_path: Path) -> Path:
    payload = json.loads(Path(json_path).read_text())
    res = payload["results"]
    model = payload["model"]
    names = list(res)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4))

    for i, name in enumerate(names):
        runs = _runs_of(res[name])
        mv = _mean_curve(runs, "val_acc")
        ax1.plot(range(1, len(mv) + 1), [a * 100 for a in mv],
                 color=f"C{i}", lw=1.8, label=name)
    ax1.set_xlabel("epoch"); ax1.set_ylabel("validation accuracy (%)")
    ax1.set_title("Validation accuracy (mean over seeds)")
    ax1.legend(fontsize=7); ax1.grid(alpha=0.3)

    # Test accuracy with seed error bars; the shaded band is the seed noise
    # floor, which is what makes "these configs are indistinguishable" a
    # measured claim rather than an assertion.
    means = [res[n].get("test_acc_mean", res[n].get("test_acc", 0)) * 100
             for n in names]
    sds = [res[n].get("test_acc_std", 0.0) * 100 for n in names]
    x = range(len(names))
    ax2.errorbar(list(x), means, yerr=sds, fmt="o", capsize=4, color="tab:blue",
                 markersize=6, lw=1.4)
    grand = sum(means) / len(means)
    pooled = (sum(s ** 2 for s in sds) / len(sds)) ** 0.5
    ax2.axhspan(grand - pooled, grand + pooled, color="grey", alpha=0.18,
                label=f"+-1 pooled seed sd ({pooled:.2f} pp)")
    ax2.axhline(grand, color="grey", ls="--", lw=1)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=7)
    ax2.set_ylabel("test accuracy (%)")
    ax2.set_title("Test accuracy +- seed sd")
    ax2.legend(fontsize=7); ax2.grid(alpha=0.3, axis="y")

    nseeds = len(payload.get("seeds", [None]))
    fig.suptitle(f"Part (c) - {model}: regularisation and augmentation "
                 f"ablation ({nseeds} seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = config.FIGURES_DIR / f"part_c_{model}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_part_d(csv_path: Path) -> Path:
    """Trial outcomes, coloured by optimiser.

    Colouring matters: the low-accuracy trials come from two *different*
    causes that overlap on a plain learning-rate axis - AdamW diverging at
    high LR, and any optimiser being starved at very low LR.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    cfg = {c.replace("config/", ""): c for c in df.columns if c.startswith("config/")}
    acc = df["val_acc"] * 100
    opt = df[cfg["optimizer"]]
    colors = {"sgd": "tab:blue", "adamw": "tab:red", "adam": "tab:green"}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))

    for o in sorted(opt.unique()):
        m = opt == o
        axes[0].scatter(df.loc[m, cfg["lr"]], acc[m], s=38, alpha=0.85,
                        color=colors.get(o, "grey"), label=o, edgecolor="white",
                        linewidth=0.5)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("learning rate")
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].set_title("Learning rate x optimiser")
    axes[0].legend(fontsize=8, title="optimiser", title_fontsize=8)
    axes[0].grid(alpha=0.3)

    for o in sorted(opt.unique()):
        m = opt == o
        axes[1].scatter(df.loc[m, cfg["weight_decay"]], acc[m], s=38, alpha=0.85,
                        color=colors.get(o, "grey"), label=o, edgecolor="white",
                        linewidth=0.5)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("weight decay")
    axes[1].set_title("Weight decay (no clear trend)")
    axes[1].grid(alpha=0.3)

    order = acc.sort_values(ascending=False).index
    axes[2].bar(range(len(order)), acc[order],
                color=[colors.get(o, "grey") for o in opt[order]])
    pruned = (df.loc[order, "epoch"] < df.loc[order, cfg["max_epochs"]]).values
    for i, pr in enumerate(pruned):
        if pr:
            axes[2].text(i, 1.5, "x", ha="center", fontsize=7, color="white")
    axes[2].set_xlabel("trial (ranked; x = pruned early by ASHA)")
    axes[2].set_title("Trial ranking")
    axes[2].grid(alpha=0.3, axis="y")

    fig.suptitle("Part (d) - Ray Tune (random search + ASHA): 20 trials",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = config.FIGURES_DIR / f"{Path(csv_path).stem}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Regenerate report figures")
    p.add_argument("path", type=Path, help="a results/*.json or *_trials.csv")
    args = p.parse_args()

    if args.path.suffix == ".csv":
        plot_part_d(args.path)
    else:
        part = json.loads(args.path.read_text()).get("part")
        {"b": plot_part_b, "c": plot_part_c}[part](args.path)
