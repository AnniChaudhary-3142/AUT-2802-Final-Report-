"""Part (d): Ray Tune sweep and retrain.

Run from this folder:
    python part_d_tuning.py --num-samples 20 --max-epochs 15
    python part_d_tuning.py --retrain-only

Writes into data/ and figures/, same as the notebook.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models as tvm, transforms
from torchvision.datasets import OxfordIIITPet

ROOT        = Path(__file__).resolve().parent
DATA_DIR    = ROOT / "data"
FIGURES_DIR = ROOT / "figures"
RAY_DIR     = DATA_DIR / "ray"
for d in (DATA_DIR, FIGURES_DIR, RAY_DIR):
    d.mkdir(parents=True, exist_ok=True)

MODEL         = "regnet_x_1_6gf"
NUM_CLASSES   = 37
IMAGE_SIZE    = 224
VAL_FRACTION  = 0.2
SEED          = 42
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def safe_num_workers(requested=4):
    # spawn re-imports __main__ off CUDA; 0 avoids the deadlock
    return requested if torch.cuda.is_available() else 0


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
    print(f"wrote {path}")


def agg(vals):
    m = sum(vals) / len(vals)
    return m, (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


# --------------------------------------------------------------------- data
class Cutout:
    def __init__(self, n_holes=1, length=56, p=0.5):
        self.n_holes, self.length, self.p = n_holes, length, p

    def __call__(self, img):
        if self.length <= 0 or torch.rand(1).item() > self.p:
            return img
        h, w = img.shape[1], img.shape[2]
        mask = np.ones((h, w), dtype=np.float32)
        for _ in range(self.n_holes):
            y, x = np.random.randint(h), np.random.randint(w)
            y1, y2 = np.clip([y - self.length // 2, y + self.length // 2], 0, h)
            x1, x2 = np.clip([x - self.length // 2, x + self.length // 2], 0, w)
            mask[y1:y2, x1:x2] = 0.0          # centres clipped at borders
        return img * torch.from_numpy(mask).expand_as(img)


@dataclass
class AugConfig:
    image_size: int = IMAGE_SIZE
    random_resized_crop: bool = True
    crop_scale: tuple = (0.70, 1.0)
    hflip_p: float = 0.5
    rotation_deg: float = 15.0
    brightness: float = 0.25
    contrast: float = 0.25
    saturation: float = 0.15
    hue: float = 0.02                         # near-zero: coat colour is label-relevant
    cutout_holes: int = 1
    cutout_length: int = 56
    cutout_p: float = 0.5


def build_train_transform(cfg):
    ops = []
    if cfg.rotation_deg > 0:                  # before the crop, else black corners
        ops.append(transforms.RandomRotation(cfg.rotation_deg, expand=False))
    if cfg.random_resized_crop:
        ops.append(transforms.RandomResizedCrop(cfg.image_size,
                                                scale=cfg.crop_scale, ratio=(0.80, 1.25)))
    else:
        ops += [transforms.Resize(int(cfg.image_size * 1.14)),
                transforms.RandomCrop(cfg.image_size)]
    if cfg.hflip_p > 0:
        ops.append(transforms.RandomHorizontalFlip(p=cfg.hflip_p))
    if any((cfg.brightness, cfg.contrast, cfg.saturation, cfg.hue)):
        ops.append(transforms.ColorJitter(cfg.brightness, cfg.contrast,
                                          cfg.saturation, cfg.hue))
    ops += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if cfg.cutout_length > 0 and cfg.cutout_p > 0:
        ops.append(Cutout(cfg.cutout_holes, cfg.cutout_length, cfg.cutout_p))
    return transforms.Compose(ops)


def build_eval_transform(image_size=IMAGE_SIZE):
    return transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TransformedSubset(torch.utils.data.Dataset):
    # train and val share one base split but need different pipelines
    def __init__(self, base, indices, transform):
        self.base, self.indices, self.transform = base, list(indices), transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, target = self.base[self.indices[i]]
        return self.transform(img), target


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: list = field(default_factory=list)


def build_dataloaders(aug=None, batch_size=32, augment_val=True, download=True,
                      num_workers=None, seed=SEED):
    aug = aug or AugConfig()
    num_workers = safe_num_workers() if num_workers is None else num_workers
    root = str(DATA_DIR)

    base = OxfordIIITPet(root=root, split="trainval", target_types="category",
                         transform=None, download=download)
    test_set = OxfordIIITPet(root=root, split="test", target_types="category",
                             transform=build_eval_transform(aug.image_size),
                             download=download)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(base), generator=g).tolist()
    n_val = int(round(len(base) * VAL_FRACTION))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    train_tf = build_train_transform(aug)
    val_tf = train_tf if augment_val else build_eval_transform(aug.image_size)

    common = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                  persistent_workers=num_workers > 0)
    return DataBundle(
        train=DataLoader(TransformedSubset(base, train_idx, train_tf),
                         batch_size=batch_size, shuffle=True, drop_last=True, **common),
        val=DataLoader(TransformedSubset(base, val_idx, val_tf),
                       batch_size=batch_size, shuffle=False, **common),
        test=DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
        classes=list(base.classes),
    )


# -------------------------------------------------------------------- model
HEADS = {"regnet_x_1_6gf": ("RegNet_X_1_6GF_Weights", "IMAGENET1K_V2", "fc", 224),
         "efficientnet_b0": ("EfficientNet_B0_Weights", "IMAGENET1K_V1", "classifier.1", 224),
         "inception_v3": ("Inception_V3_Weights", "IMAGENET1K_V1", "fc", 299)}


def input_size(name):
    return HEADS[name][3]


def build_model(name=MODEL, pretrained=True, num_classes=NUM_CLASSES, dropout=0.0):
    enum_name, preferred, head, _ = HEADS[name]
    weights = None
    if pretrained:
        enum = getattr(tvm, enum_name)
        weights = getattr(enum, preferred, None) or enum.DEFAULT

    kwargs = {"weights": weights}
    if name == "inception_v3":
        kwargs.update(aux_logits=True, init_weights=not pretrained)
    model = getattr(tvm, name)(**kwargs)
    if name == "inception_v3":
        model.aux_logits = False
        model.AuxLogits = None

    parts = head.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    old = parent[int(last)] if last.isdigit() else getattr(parent, last)
    new = nn.Linear(old.in_features, num_classes)
    if dropout > 0:
        new = nn.Sequential(nn.Dropout(p=dropout), new)
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)
    return model


def param_groups(model, weight_decay):
    # no decay on biases and norm parameters
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def build_optimizer(name, groups, lr, momentum=0.9):
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    raise ValueError(name)


# ----------------------------------------------------------------- training
# async copies race on MPS: images and labels decouple, accuracy -> chance
NON_BLOCKING = torch.cuda.is_available()


def to_device(t, device):
    return t.to(device, non_blocking=NON_BLOCKING)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = correct = seen = 0
    for images, targets in loader:
        images, targets = to_device(images, device), to_device(targets, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        bs = targets.size(0)
        loss_sum += loss.item() * bs
        correct += (outputs.argmax(1) == targets).sum().item()
        seen += bs
    return loss_sum / max(seen, 1), correct / max(seen, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = correct = seen = 0
    for images, targets in loader:
        images, targets = to_device(images, device), to_device(targets, device)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, targets)
        bs = targets.size(0)
        loss_sum += loss.item() * bs
        correct += (outputs.argmax(1) == targets).sum().item()
        seen += bs
    return loss_sum / max(seen, 1), correct / max(seen, 1)


class EarlyStopping:
    def __init__(self, patience=8, min_delta=1e-4, restore_best=True):
        self.patience, self.min_delta, self.restore_best = patience, min_delta, restore_best
        self.best, self.best_epoch, self.counter = None, -1, 0
        self.should_stop = False
        self._best_state = None

    def step(self, value, model, epoch):
        if self.best is None or value > self.best + self.min_delta:
            self.best, self.best_epoch, self.counter = value, epoch, 0
            if self.restore_best:
                self._best_state = {k: v.detach().cpu().clone()
                                    for k, v in model.state_dict().items()}
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def restore(self, model):
        if self.restore_best and self._best_state is not None:
            model.load_state_dict(self._best_state)


# --------------------------------------------------------------- ray tune
def trainable(hp):
    try:
        from ray.tune import report
    except ImportError:
        from ray.train import report

    set_seed(hp["seed"])
    device = get_device()
    aug = AugConfig(image_size=hp["image_size"],
                    crop_scale=(hp["crop_scale_min"], 1.0),
                    rotation_deg=hp["rotation_deg"],
                    brightness=hp["color_jitter"], contrast=hp["color_jitter"],
                    saturation=hp["color_jitter"] * 0.6, hue=0.02,
                    cutout_length=hp["cutout_length"], cutout_p=hp["cutout_p"])
    bundle = build_dataloaders(aug=aug, batch_size=hp["batch_size"],
                               augment_val=hp["augment_val"], download=False,
                               num_workers=hp["num_workers"], seed=hp["seed"])
    model = build_model(hp["model_name"], pretrained=True, dropout=hp["dropout"]).to(device)
    opt = build_optimizer(hp["optimizer"], param_groups(model, hp["weight_decay"]), hp["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=hp["max_epochs"])
    crit = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])

    best = 0.0
    for epoch in range(1, hp["max_epochs"] + 1):
        tl, ta = train_one_epoch(model, bundle.train, crit, opt, device)
        vl, va = evaluate(model, bundle.val, crit, device)
        sched.step()
        best = max(best, va)
        report({"val_acc": va, "val_loss": vl, "train_acc": ta,
                "train_loss": tl, "best_val_acc": best, "epoch": epoch})


def run_sweep(model_name, num_samples, max_epochs, grace_period, reduction_factor,
              cpus_per_trial, gpus_per_trial, augment_val, seed):
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler

    OxfordIIITPet(root=str(DATA_DIR), split="trainval", download=True)
    OxfordIIITPet(root=str(DATA_DIR), split="test", download=True)

    device = get_device()
    if device.type != "cuda":
        print(f"WARNING: running on {device.type}; the sweep will be slow.")

    space = {
        "model_name": model_name, "image_size": input_size(model_name),
        "max_epochs": max_epochs, "seed": seed, "augment_val": augment_val,
        "num_workers": safe_num_workers(2),
        "lr": tune.loguniform(1e-5, 1e-1),
        "weight_decay": tune.loguniform(1e-6, 1e-2),
        "optimizer": tune.choice(["sgd", "adamw"]),
        "batch_size": tune.choice([16, 32, 64]),
        "label_smoothing": tune.choice([0.0, 0.1]),
        "dropout": tune.choice([0.0, 0.2, 0.4]),
        "crop_scale_min": tune.choice([0.5, 0.7, 0.9]),
        "rotation_deg": tune.choice([0.0, 10.0, 20.0]),
        "color_jitter": tune.choice([0.0, 0.2, 0.4]),
        "cutout_length": tune.choice([0, 32, 56, 96]),
        "cutout_p": tune.choice([0.0, 0.5, 1.0]),
    }
    scheduler = ASHAScheduler(metric="val_acc", mode="max", max_t=max_epochs,
                              grace_period=grace_period,
                              reduction_factor=reduction_factor)
    RunConfig = getattr(tune, "RunConfig", None) or ray.train.RunConfig

    ray.init(ignore_reinit_error=True)
    tuner = tune.Tuner(
        tune.with_resources(trainable,
                            resources={"cpu": cpus_per_trial,
                                       "gpu": gpus_per_trial if device.type == "cuda" else 0}),
        param_space=space,
        tune_config=tune.TuneConfig(num_samples=num_samples, scheduler=scheduler),
        run_config=RunConfig(name=f"part_d_{model_name}", storage_path=str(RAY_DIR)),
    )
    results = tuner.fit()
    best = results.get_best_result(metric="val_acc", mode="max")

    csv = DATA_DIR / f"part_d_{model_name}_trials.csv"
    results.get_dataframe().to_csv(csv, index=False)
    print(f"wrote {csv}")
    save_json({"part": "d", "model": model_name, "best_config": best.config,
               "best_metrics": dict(best.metrics)},
              DATA_DIR / f"part_d_{model_name}_best.json")

    print("\nbest configuration")
    for k, v in sorted(best.config.items()):
        print(f"  {k:18s} {v}")
    print(f"  -> val_acc {best.metrics.get('val_acc', 0) * 100:.2f}%")
    return best


# ------------------------------------------------------------------ retrain
def retrain_best(model_name, epochs, patience, seeds):
    best = json.loads((DATA_DIR / f"part_d_{model_name}_best.json").read_text())["best_config"]
    device = get_device()
    runs = []

    for seed in seeds:
        set_seed(seed)
        print(f"\n=== retrain seed {seed} ===", flush=True)
        aug = AugConfig(image_size=best["image_size"],
                        crop_scale=(best["crop_scale_min"], 1.0),
                        rotation_deg=best["rotation_deg"],
                        brightness=best["color_jitter"], contrast=best["color_jitter"],
                        saturation=best["color_jitter"] * 0.6, hue=0.02,
                        cutout_length=best["cutout_length"], cutout_p=best["cutout_p"])
        bundle = build_dataloaders(aug=aug, batch_size=best["batch_size"],
                                   augment_val=best.get("augment_val", True), seed=seed)
        model = build_model(model_name, pretrained=True, dropout=best["dropout"]).to(device)
        opt = build_optimizer(best["optimizer"], param_groups(model, best["weight_decay"]),
                              best["lr"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=best["label_smoothing"])
        stopper = EarlyStopping(patience=patience)
        hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
                "epoch_time": []}
        t0 = time.time()
        epochs_run = 0

        for epoch in range(1, epochs + 1):
            te = time.time()
            tl, ta = train_one_epoch(model, bundle.train, crit, opt, device)
            vl, va = evaluate(model, bundle.val, crit, device)
            sched.step()
            for k, v in zip(hist, (tl, ta, vl, va, time.time() - te)):
                hist[k].append(v)
            epochs_run = epoch
            improved = stopper.step(va, model, epoch)
            print(f"  epoch {epoch:3d}/{epochs}  train {tl:.4f}/{ta*100:5.2f}%  "
                  f"val {vl:.4f}/{va*100:5.2f}%{' *' if improved else ''}", flush=True)
            if stopper.should_stop:
                break

        stopper.restore(model)
        test_loss, test_acc = evaluate(model, bundle.test, nn.CrossEntropyLoss(), device)
        print(f"  seed {seed}: best val {stopper.best*100:.2f}% | TEST {test_acc*100:.2f}%")
        runs.append({"seed": seed, "history": hist, "best_val_acc": stopper.best,
                     "best_epoch": stopper.best_epoch, "epochs_run": epochs_run,
                     "stopped_early": stopper.should_stop,
                     "total_seconds": time.time() - t0,
                     "test_loss": test_loss, "test_acc": test_acc})
        del model

    mean, sd = agg([r["test_acc"] for r in runs])
    print(f"\nTEST accuracy over {len(seeds)} seeds: {mean*100:.2f}% +- {sd*100:.2f}")
    save_json({"part": "d-final", "model": model_name, "best_config": best,
               "test_acc_mean": mean, "test_acc_std": sd, "runs": runs},
              DATA_DIR / f"part_d_{model_name}_final.json")


# ------------------------------------------------------------------- figure
def plot_trials(csv_path):
    df = pd.read_csv(csv_path)
    cfg = {c.replace("config/", ""): c for c in df.columns if c.startswith("config/")}
    acc, opt = df["val_acc"] * 100, df[cfg["optimizer"]]
    colors = {"sgd": "tab:blue", "adamw": "tab:red", "adam": "tab:green"}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))
    for key, ax, title in ((cfg["lr"], axes[0], "Learning rate x optimiser"),
                           (cfg["weight_decay"], axes[1], "Weight decay")):
        for o in sorted(opt.unique()):
            m = opt == o
            ax.scatter(df.loc[m, key], acc[m], s=38, alpha=.85, label=o,
                       color=colors.get(o, "grey"), edgecolor="white", linewidth=.5)
        ax.set_xscale("log"); ax.set_title(title); ax.grid(alpha=.3)
    axes[0].set_ylabel("validation accuracy (%)")
    axes[0].legend(fontsize=8, title="optimiser")

    order = acc.sort_values(ascending=False).index
    axes[2].bar(range(len(order)), acc[order],
                color=[colors.get(o, "grey") for o in opt[order]])
    axes[2].set_xlabel("trial (ranked)"); axes[2].set_title("Trial ranking")
    axes[2].grid(alpha=.3, axis="y")
    fig.suptitle("Part (d) - Ray Tune (random search + ASHA)")
    fig.tight_layout(rect=(0, 0, 1, .93))
    out = FIGURES_DIR / f"{Path(csv_path).stem}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description="Part (d): Ray Tune sweep and retrain")
    p.add_argument("--model", default=MODEL, choices=sorted(HEADS))
    p.add_argument("--num-samples", type=int, default=20)
    p.add_argument("--max-epochs", type=int, default=15)
    p.add_argument("--grace-period", type=int, default=3)
    p.add_argument("--reduction-factor", type=int, default=2)
    p.add_argument("--cpus-per-trial", type=float, default=8.0)
    p.add_argument("--gpus-per-trial", type=float, default=1.0)
    p.add_argument("--retrain-epochs", type=int, default=40)
    p.add_argument("--retrain-patience", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="*", default=[42, 43, 44])
    p.add_argument("--no-augment-val", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--retrain-only", action="store_true")
    p.add_argument("--sweep-only", action="store_true")
    args = p.parse_args()

    if not args.retrain_only:
        run_sweep(args.model, args.num_samples, args.max_epochs, args.grace_period,
                  args.reduction_factor, args.cpus_per_trial, args.gpus_per_trial,
                  not args.no_augment_val, args.seed)
        plot_trials(DATA_DIR / f"part_d_{args.model}_trials.csv")

    if not args.sweep_only:
        retrain_best(args.model, args.retrain_epochs, args.retrain_patience, args.seeds)


if __name__ == "__main__":
    # Ray pickles the trainable BY VALUE when it lives in __main__, which fails
    # on torch's lazy submodules (torch.backends, torch.classes). Re-entering as
    # an imported module gives every function a real module path, so cloudpickle
    # pickles them by reference and the workers just import this file.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import part_d_tuning
    part_d_tuning.main()
