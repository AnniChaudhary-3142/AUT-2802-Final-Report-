"""Part (d): hyperparameter tuning with Ray Tune.

Method (this is the "briefly describe the method" answer):

  Search algorithm : random search over the space below. Random search is a
                     strong default for continuous spaces; Bergstra & Bengio
                     (2012) show it beats grid search at equal budget because
                     grid wastes trials on dimensions that do not matter.
                     Swap in Optuna/TPE with --search optuna for a
                     model-based (Bayesian) alternative and compare.
  Scheduler        : ASHA - Asynchronous Successive Halving (Li et al., 2018).
                     Trials report validation accuracy every epoch; ASHA kills
                     the bottom half at exponentially spaced rungs, so the
                     compute budget concentrates on promising configurations.
                     This is what makes a 20-30 trial sweep affordable.
  Selection metric : best validation accuracy (mode="max").

Run:
  python tune_d.py --model regnet_x_1_6gf --num-samples 20 --max-epochs 15
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn

import config
import data as data_mod
import engine
import models


def trainable(hp: dict) -> None:
    """One Ray Tune trial. Reports val accuracy each epoch so ASHA can prune."""
    # Tune's own reporter; ray.train.report is deprecated inside Tune functions.
    try:
        from ray.tune import report as _report
    except ImportError:
        from ray.train import report as _report

    config.set_seed(hp["seed"])
    device = config.get_device()

    aug = data_mod.AugConfig(
        image_size=hp["image_size"],
        crop_scale=(hp["crop_scale_min"], 1.0),
        rotation_deg=hp["rotation_deg"],
        brightness=hp["color_jitter"],
        contrast=hp["color_jitter"],
        saturation=hp["color_jitter"] * 0.6,
        hue=0.02,
        cutout_length=hp["cutout_length"],
        cutout_p=hp["cutout_p"],
    )
    bundle = data_mod.build_dataloaders(
        aug=aug,
        batch_size=hp["batch_size"],
        augment_val=hp["augment_val"],
        download=False,                     # pre-downloaded by the driver
        num_workers=hp["num_workers"],
        seed=hp["seed"],
    )

    model = models.build_model(
        hp["model_name"], pretrained=True, dropout=hp["dropout"]
    ).to(device)
    optimizer = engine.build_optimizer(
        hp["optimizer"], models.param_groups(model, hp["weight_decay"]), hp["lr"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=hp["max_epochs"]
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=hp["label_smoothing"])

    best = 0.0
    for epoch in range(1, hp["max_epochs"] + 1):
        tl, ta = engine.train_one_epoch(
            model, bundle.train, criterion, optimizer, device
        )
        vl, va = engine.evaluate(model, bundle.val, criterion, device)
        scheduler.step()
        best = max(best, va)
        # ASHA prunes based on this report.
        _report({
            "val_acc": va, "val_loss": vl,
            "train_acc": ta, "train_loss": tl,
            "best_val_acc": best, "epoch": epoch,
        })


def main() -> None:
    p = argparse.ArgumentParser(description="Part (d): Ray Tune sweep")
    p.add_argument("--model", default="regnet_x_1_6gf", choices=sorted(models.REGISTRY))
    p.add_argument("--num-samples", type=int, default=20, help="number of trials")
    p.add_argument("--max-epochs", type=int, default=15, help="epochs per trial")
    p.add_argument("--grace-period", type=int, default=3,
                   help="ASHA: epochs before a trial may be stopped")
    p.add_argument("--reduction-factor", type=int, default=2, help="ASHA eta")
    p.add_argument("--gpus-per-trial", type=float, default=1.0)
    p.add_argument("--cpus-per-trial", type=float, default=8.0,
                   help="higher value = fewer concurrent trials; MPS is one "
                        "device and thrashes if oversubscribed")
    p.add_argument("--search", default="random", choices=["random", "optuna"])
    p.add_argument("--no-augment-val", action="store_true")
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler

    # Download once here; workers then run with download=False.
    print("ensuring dataset is present ...")
    data_mod.raw_trainval(download=True)
    from torchvision.datasets import OxfordIIITPet
    OxfordIIITPet(root=str(config.DATA_ROOT), split="test", download=True)

    device = config.get_device()
    gpus = args.gpus_per_trial if device.type == "cuda" else 0
    if device.type != "cuda":
        print(f"WARNING: device is {device.type}. Ray Tune trials will run on "
              f"{device.type}; this sweep will be slow. Consider running part "
              f"(d) on a CUDA machine (Colab / cluster).")

    search_space = {
        # fixed
        "model_name": args.model,
        "image_size": models.input_size(args.model),
        "max_epochs": args.max_epochs,
        "seed": args.seed,
        "augment_val": not args.no_augment_val,
        "num_workers": config.safe_num_workers(2),
        # optimisation
        "lr": tune.loguniform(1e-5, 1e-1),
        "weight_decay": tune.loguniform(1e-6, 1e-2),
        "optimizer": tune.choice(["sgd", "adamw"]),
        "batch_size": tune.choice([16, 32, 64]),
        "label_smoothing": tune.choice([0.0, 0.1]),
        "dropout": tune.choice([0.0, 0.2, 0.4]),
        # augmentation strength
        "crop_scale_min": tune.choice([0.5, 0.7, 0.9]),
        "rotation_deg": tune.choice([0.0, 10.0, 20.0]),
        "color_jitter": tune.choice([0.0, 0.2, 0.4]),
        "cutout_length": tune.choice([0, 32, 56, 96]),
        "cutout_p": tune.choice([0.0, 0.5, 1.0]),
    }

    scheduler = ASHAScheduler(
        metric="val_acc", mode="max",
        max_t=args.max_epochs,
        grace_period=args.grace_period,
        reduction_factor=args.reduction_factor,
    )

    search_alg = None
    if args.search == "optuna":
        from ray.tune.search.optuna import OptunaSearch
        search_alg = OptunaSearch(metric="val_acc", mode="max")

    # RunConfig lives in ray.train on Ray <2.40 and ray.tune on newer builds.
    RunConfig = getattr(tune, "RunConfig", None) or ray.train.RunConfig

    ray.init(ignore_reinit_error=True)
    tuner = tune.Tuner(
        tune.with_resources(
            trainable, resources={"cpu": args.cpus_per_trial, "gpu": gpus}
        ),
        param_space=search_space,
        tune_config=tune.TuneConfig(
            num_samples=args.num_samples,
            scheduler=scheduler,
            search_alg=search_alg,
        ),
        run_config=RunConfig(
            name=f"part_d_{args.model}",
            storage_path=str(config.RAY_DIR),
        ),
    )
    results = tuner.fit()

    best = results.get_best_result(metric="val_acc", mode="max")
    print("\n--- best configuration (part (d)) ---")
    for k, v in sorted(best.config.items()):
        print(f"  {k:18s} {v}")
    print(f"  -> val_acc {best.metrics.get('val_acc', 0)*100:.2f}% "
          f"at epoch {best.metrics.get('epoch')}")

    # Full trial table -> CSV, which is what you put in the report.
    df = results.get_dataframe()
    csv = config.RESULTS_DIR / f"part_d_{args.model}_trials.csv"
    df.to_csv(csv, index=False)
    print(f"wrote {csv}  ({len(df)} trials)")

    engine.save_json(
        {"part": "d", "model": args.model, "args": vars(args),
         "best_config": best.config, "best_metrics": dict(best.metrics)},
        config.RESULTS_DIR / f"part_d_{args.model}_best.json",
    )

    print("\nNext: retrain with the best config and report TEST accuracy:")
    bc = best.config
    print(f"  python retrain_best.py --model {args.model} "
          f"--config results/part_d_{args.model}_best.json")
    print(f"  (lr={bc['lr']:.2e} wd={bc['weight_decay']:.2e} "
          f"opt={bc['optimizer']} bs={bc['batch_size']})")


if __name__ == "__main__":
    main()
