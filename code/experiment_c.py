"""Part (c): regularisation, early stopping, augmentation — as an ablation.

Each configuration adds one mechanism to the previous one, so the resulting
table attributes the change in accuracy to a single cause. That is what makes
part (c)(IV) ("discuss your results") answerable rather than hand-waving.

  baseline        no augmentation, no weight decay, no early stopping
  +wd             weight regularisation only
  +es             ... plus early stopping
  +geo            ... plus geometric augmentation (crop / flip / rotate)
  +color          ... plus photometric augmentation (colour jitter)
  +cutout         ... plus Cutout                        <- full recipe
  cutout_only     augmentation = Cutout alone, to isolate its contribution
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

import config
import data as data_mod
import engine
import models

NO_AUG = dict(
    random_resized_crop=False, crop_scale=(1.0, 1.0), hflip_p=0.0,
    rotation_deg=0.0, brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0,
    cutout_length=0, cutout_p=0.0,
)
GEO = dict(random_resized_crop=True, crop_scale=(0.70, 1.0), hflip_p=0.5,
           rotation_deg=15.0)
COLOR = dict(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02)
CUTOUT = dict(cutout_length=56, cutout_p=0.5, cutout_holes=1)


def _aug(image_size: int, **overrides) -> data_mod.AugConfig:
    kwargs = dict(NO_AUG)
    kwargs.update(overrides)
    return data_mod.AugConfig(image_size=image_size, **kwargs)


def build_configs(image_size: int) -> dict[str, dict]:
    return {
        "baseline":    dict(aug=_aug(image_size), wd=0.0,  early=False),
        "wd":          dict(aug=_aug(image_size), wd=1e-4, early=False),
        "wd_es":       dict(aug=_aug(image_size), wd=1e-4, early=True),
        "geo":         dict(aug=_aug(image_size, **GEO), wd=1e-4, early=True),
        "geo_color":   dict(aug=_aug(image_size, **GEO, **COLOR), wd=1e-4, early=True),
        "full_cutout": dict(aug=_aug(image_size, **GEO, **COLOR, **CUTOUT),
                            wd=1e-4, early=True),
        "cutout_only": dict(aug=_aug(image_size, **CUTOUT), wd=1e-4, early=True),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Part (c): regularisation ablation")
    p.add_argument("--model", default="regnet_x_1_6gf", choices=sorted(models.REGISTRY))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw", "adam"])
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--only", nargs="*", default=None,
                   help="run a subset, e.g. --only baseline full_cutout")
    p.add_argument("--no-augment-val", action="store_true")
    p.add_argument("--seeds", type=int, nargs="*", default=[config.SEED],
                   help="repeat every configuration over these seeds")
    args = p.parse_args()

    device = config.get_device()
    image_size = models.input_size(args.model)
    print(f"device: {device} | model: {args.model} | input: {image_size}")

    configs = build_configs(image_size)
    if args.only:
        missing = set(args.only) - set(configs)
        if missing:
            raise SystemExit(f"unknown config(s): {sorted(missing)}")
        configs = {k: configs[k] for k in args.only}

    # config -> list of per-seed FitResult
    runs: dict[str, list] = {name: [] for name in configs}

    for seed in args.seeds:
        for name, cfg in configs.items():
            config.set_seed(seed)
            print(f"\n=== part (c) :: {name} :: seed {seed} ===", flush=True)
            print(f"  weight_decay={cfg['wd']:g} early_stopping={cfg['early']}")

            bundle = data_mod.build_dataloaders(
                aug=cfg["aug"], batch_size=args.batch_size,
                augment_val=not args.no_augment_val, seed=seed,
            )
            model = models.build_model(args.model, pretrained=True)
            opt = engine.build_optimizer(
                args.optimizer, models.param_groups(model, cfg["wd"]), args.lr
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.epochs)
            stopper = (
                engine.EarlyStopping(patience=args.patience, mode="max",
                                     restore_best=True)
                if cfg["early"] else None
            )
            res = engine.fit(
                model, bundle.train, bundle.val,
                device=device, epochs=args.epochs, optimizer=opt,
                scheduler=sched, early_stopping=stopper,
            )
            tl, ta = engine.evaluate(model, bundle.test, nn.CrossEntropyLoss(),
                                     device)
            res.test_loss, res.test_acc = tl, ta
            print(f"  best val {res.best_val_acc*100:.2f}% | TEST {ta*100:.2f}%",
                  flush=True)
            runs[name].append(res)
            del model

    def _agg(vals):
        m = sum(vals) / len(vals)
        return m, (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5

    payload = {
        "part": "c",
        "model": args.model,
        "device": str(device),
        "seeds": args.seeds,
        "args": vars(args),
        "configs": {k: {"weight_decay": v["wd"], "early_stopping": v["early"],
                        "aug": v["aug"].as_dict()} for k, v in configs.items()},
        "results": {},
    }
    for name, rs in runs.items():
        tm, tsd = _agg([r.test_acc or 0.0 for r in rs])
        vm, vsd = _agg([r.best_val_acc for r in rs])
        payload["results"][name] = {
            "test_acc_mean": tm, "test_acc_std": tsd,
            "best_val_acc_mean": vm, "best_val_acc_std": vsd,
            "runs": [{"seed": sd_, **r.to_dict()}
                     for sd_, r in zip(args.seeds, rs)],
        }
    out = config.RESULTS_DIR / f"part_c_{args.model}.json"
    engine.save_json(payload, out)

    print("\n--- summary (table for report part (c)(IV)) ---")
    print(f"{'config':14s} {'val mean':>10s} {'test mean':>11s} {'test sd':>8s}"
          f"  per-seed test")
    for name, a in payload["results"].items():
        per = ", ".join(f"{r['test_acc']*100:.2f}" for r in a["runs"])
        print(f"{name:14s} {a['best_val_acc_mean']*100:9.2f}% "
              f"{a['test_acc_mean']*100:10.2f}% {a['test_acc_std']*100:7.2f}  {per}")
    print("\nNOTE: the train-val gap is NOT printed here. Early stopping ends")
    print("each run at a different epoch, so a final-epoch gap is not")
    print("comparable across configurations. Use analyse.py, which averages")
    print("over a window of epochs that every run reached.")

    try:
        import plots
        plots.plot_part_c(out)
    except Exception as exc:
        print(f"(skipped figure: {exc})")


if __name__ == "__main__":
    main()
