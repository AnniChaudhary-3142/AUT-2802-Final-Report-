"""Part (b): ImageNet default weights vs random initialisation.

Runs the same recipe twice, changing exactly one variable: the initial
weights. Writes results/part_b_<model>.json and a learning-curve figure.

Fairness note, worth a paragraph in the report: a randomly initialised
network needs a LARGER learning rate and MORE epochs than a fine-tuned one.
Giving both arms an identical budget is the cleanest single-variable
comparison but understates the random arm. --fair-random-lr re-runs the
random arm with its own learning rate so you can report both and show the
conclusion does not depend on that choice.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

import config
import data as data_mod
import engine
import models


def run_arm(
    *,
    model_name: str,
    pretrained: bool,
    bundle: data_mod.DataBundle,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str,
    patience: int,
    label_smoothing: float,
    seed: int,
) -> engine.FitResult:
    config.set_seed(seed)
    arm = "default-weights" if pretrained else "random-weights"
    print(f"\n=== {model_name} | {arm} | lr={lr:g} wd={weight_decay:g} "
          f"opt={optimizer_name} epochs={epochs} ===", flush=True)

    model = models.build_model(model_name, pretrained=pretrained)
    total, trainable = models.count_parameters(model)
    print(f"  parameters: {total:,} total / {trainable:,} trainable", flush=True)

    opt = engine.build_optimizer(
        optimizer_name, models.param_groups(model, weight_decay), lr
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    stopper = engine.EarlyStopping(patience=patience, mode="max", restore_best=True)

    result = engine.fit(
        model, bundle.train, bundle.val,
        device=device, epochs=epochs, optimizer=opt,
        criterion=nn.CrossEntropyLoss(label_smoothing=label_smoothing),
        scheduler=sched, early_stopping=stopper,
    )

    test_loss, test_acc = engine.evaluate(
        model, bundle.test, nn.CrossEntropyLoss(), device
    )
    result.test_loss, result.test_acc = test_loss, test_acc
    print(f"  best val {result.best_val_acc*100:.2f}% (epoch {result.best_epoch})"
          f" | TEST {test_acc*100:.2f}%", flush=True)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Part (b): default vs random weights")
    p.add_argument("--model", default="regnet_x_1_6gf", choices=sorted(models.REGISTRY))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--random-lr", type=float, default=1e-2,
                   help="LR for the extra --fair-random-lr arm")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw", "adam"])
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--no-augment-val", action="store_true",
                   help="disable augmentation on val (exam asks for it ON)")
    p.add_argument("--fair-random-lr", action="store_true",
                   help="add a third arm: random init with its own LR")
    p.add_argument("--seeds", type=int, nargs="*", default=[config.SEED],
                   help="repeat every arm over these seeds; reports mean +- sd")
    args = p.parse_args()

    device = config.get_device()
    print(f"device: {device}  seeds: {args.seeds}")

    aug = data_mod.AugConfig(image_size=models.input_size(args.model))

    arm_specs = [("default_weights", True, args.lr),
                 ("random_weights", False, args.lr)]
    if args.fair_random_lr:
        arm_specs.append(("random_weights_tuned_lr", False, args.random_lr))

    # arm -> list of per-seed FitResult
    runs: dict[str, list] = {name: [] for name, _, _ in arm_specs}

    for seed in args.seeds:
        # Rebuild the split per seed: seed-to-seed variance should include the
        # train/val partition, not just the weight init and batch order.
        bundle = data_mod.build_dataloaders(
            aug=aug, batch_size=args.batch_size,
            augment_val=not args.no_augment_val, seed=seed,
        )
        if seed == args.seeds[0]:
            print(f"train={len(bundle.train.dataset)} val={len(bundle.val.dataset)} "
                  f"test={len(bundle.test.dataset)} classes={len(bundle.classes)}")
        common = dict(
            model_name=args.model, bundle=bundle, device=device,
            epochs=args.epochs, weight_decay=args.weight_decay,
            optimizer_name=args.optimizer, patience=args.patience,
            label_smoothing=args.label_smoothing, seed=seed,
        )
        for name, pretrained, lr in arm_specs:
            print(f"\n########## seed {seed} ##########")
            runs[name].append(run_arm(pretrained=pretrained, lr=lr, **common))

    def _agg(vals: list[float]) -> tuple[float, float]:
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return m, sd

    payload = {
        "part": "b",
        "model": args.model,
        "device": str(device),
        "seeds": args.seeds,
        "args": vars(args),
        "augmentation": aug.as_dict(),
        "arms": {},
    }
    for name, rs in runs.items():
        tm, tsd = _agg([r.test_acc or 0.0 for r in rs])
        vm, vsd = _agg([r.best_val_acc for r in rs])
        payload["arms"][name] = {
            "test_acc_mean": tm, "test_acc_std": tsd,
            "best_val_acc_mean": vm, "best_val_acc_std": vsd,
            "runs": [{"seed": sd_, **r.to_dict()}
                     for sd_, r in zip(args.seeds, rs)],
        }
    out = config.RESULTS_DIR / f"part_b_{args.model}.json"
    engine.save_json(payload, out)

    print("\n--- summary (table for report part (b)) ---")
    print(f"{'arm':28s} {'val mean':>10s} {'test mean':>11s} {'test sd':>8s} "
          f"{'per-seed test':>28s}")
    for name, a in payload["arms"].items():
        per = ", ".join(f"{r['test_acc']*100:.2f}" for r in a["runs"])
        print(f"{name:28s} {a['best_val_acc_mean']*100:9.2f}% "
              f"{a['test_acc_mean']*100:10.2f}% {a['test_acc_std']*100:7.2f} "
              f"{per:>28s}")

    try:
        import plots
        plots.plot_part_b(out)
    except Exception as exc:          # plotting must never fail the experiment
        print(f"(skipped figure: {exc})")


if __name__ == "__main__":
    main()
