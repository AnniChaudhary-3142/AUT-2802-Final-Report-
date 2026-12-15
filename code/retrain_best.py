"""Retrain with the best Ray Tune configuration and report TEST accuracy.

Part (d) asks which combination of hyperparameters is best. The sweep selects
on VALIDATION accuracy with a short epoch budget, so the winning trial's
number is optimistically biased (it is the max over many trials) and
under-trained. This script retrains that configuration to convergence with
early stopping and evaluates once on the held-out test set - that is the
number to quote as your final result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

import config
import data as data_mod
import engine
import models


def main() -> None:
    p = argparse.ArgumentParser(description="Retrain best config from part (d)")
    p.add_argument("--model", default="regnet_x_1_6gf", choices=sorted(models.REGISTRY))
    p.add_argument("--config", type=Path, default=None,
                   help="results/part_d_<model>_best.json")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="*", default=[42],
                   help="repeat over seeds to report mean +- std")
    args = p.parse_args()

    cfg_path = args.config or (config.RESULTS_DIR / f"part_d_{args.model}_best.json")
    if not cfg_path.exists():
        raise SystemExit(f"missing {cfg_path}; run tune_d.py first")
    best = json.loads(cfg_path.read_text())["best_config"]
    print(f"loaded best config from {cfg_path}")

    device = config.get_device()
    runs = []

    for seed in args.seeds:
        config.set_seed(seed)
        print(f"\n=== retrain seed {seed} ===", flush=True)

        aug = data_mod.AugConfig(
            image_size=best["image_size"],
            crop_scale=(best["crop_scale_min"], 1.0),
            rotation_deg=best["rotation_deg"],
            brightness=best["color_jitter"],
            contrast=best["color_jitter"],
            saturation=best["color_jitter"] * 0.6,
            hue=0.02,
            cutout_length=best["cutout_length"],
            cutout_p=best["cutout_p"],
        )
        bundle = data_mod.build_dataloaders(
            aug=aug, batch_size=best["batch_size"],
            augment_val=best.get("augment_val", True), seed=seed,
        )
        model = models.build_model(args.model, pretrained=True,
                                   dropout=best["dropout"])
        opt = engine.build_optimizer(
            best["optimizer"],
            models.param_groups(model, best["weight_decay"]),
            best["lr"],
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        res = engine.fit(
            model, bundle.train, bundle.val,
            device=device, epochs=args.epochs, optimizer=opt,
            criterion=nn.CrossEntropyLoss(
                label_smoothing=best["label_smoothing"]),
            scheduler=sched,
            early_stopping=engine.EarlyStopping(
                patience=args.patience, mode="max", restore_best=True),
        )
        tl, ta = engine.evaluate(model, bundle.test, nn.CrossEntropyLoss(), device)
        res.test_loss, res.test_acc = tl, ta
        print(f"  seed {seed}: best val {res.best_val_acc*100:.2f}% "
              f"| TEST {ta*100:.2f}%")
        runs.append({"seed": seed, **res.to_dict()})
        del model

    accs = [r["test_acc"] for r in runs]
    mean = sum(accs) / len(accs)
    std = (sum((a - mean) ** 2 for a in accs) / len(accs)) ** 0.5
    print(f"\nTEST accuracy over {len(accs)} seed(s): "
          f"{mean*100:.2f}% +- {std*100:.2f}")

    engine.save_json(
        {"part": "d-final", "model": args.model, "best_config": best,
         "args": vars(args), "test_acc_mean": mean, "test_acc_std": std,
         "runs": runs},
        config.RESULTS_DIR / f"part_d_{args.model}_final.json",
    )


if __name__ == "__main__":
    main()
