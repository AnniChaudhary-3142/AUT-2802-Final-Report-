"""Optional extra credit: capacity scaling inside the RegNet family.

Trains regnet_x_400mf / 800mf / 1_6gf / 3_2gf under an identical recipe to
show where added capacity stops paying off on a 3.7k-image training set.
Cheap - the two small models are nearly free - and it directly supports the
discussion in parts (c) and (d).
"""
from __future__ import annotations

import argparse

import torch
import torch.nn as nn

import config
import data as data_mod
import engine
import models


def main() -> None:
    p = argparse.ArgumentParser(description="RegNet capacity scaling study")
    p.add_argument("--variants", nargs="*",
                   default=["regnet_x_400mf", "regnet_x_800mf",
                            "regnet_x_1_6gf", "regnet_x_3_2gf"])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=config.SEED)
    args = p.parse_args()

    device = config.get_device()
    aug = data_mod.AugConfig()
    rows = []

    for name in args.variants:
        config.set_seed(args.seed)
        print(f"\n=== scaling :: {name} ===", flush=True)
        bundle = data_mod.build_dataloaders(
            aug=aug, batch_size=args.batch_size, seed=args.seed
        )
        model = models.build_model(name, pretrained=True)
        total, _ = models.count_parameters(model)
        opt = engine.build_optimizer(
            args.optimizer, models.param_groups(model, args.weight_decay), args.lr
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        res = engine.fit(
            model, bundle.train, bundle.val,
            device=device, epochs=args.epochs, optimizer=opt, scheduler=sched,
            early_stopping=engine.EarlyStopping(patience=args.patience, mode="max"),
        )
        tl, ta = engine.evaluate(model, bundle.test, nn.CrossEntropyLoss(), device)
        res.test_loss, res.test_acc = tl, ta
        gap = res.history.train_acc[-1] - res.history.val_acc[-1]
        rows.append({"model": name, "params": total,
                     "best_val": res.best_val_acc, "test": ta, "gap": gap,
                     "minutes": res.total_seconds / 60,
                     "result": res.to_dict()})
        print(f"  {name}: {total:,} params | TEST {ta*100:.2f}% | "
              f"gap {gap*100:+.2f} pts")
        del model

    engine.save_json({"part": "scaling", "args": vars(args), "rows": rows},
                     config.RESULTS_DIR / "scaling_study.json")

    print("\n--- RegNet capacity scaling (table for the report) ---")
    print(f"{'model':18s} {'params':>12s} {'best val':>9s} {'test':>8s} "
          f"{'gap':>8s} {'min':>6s}")
    for r in rows:
        print(f"{r['model']:18s} {r['params']:12,d} {r['best_val']*100:8.2f}% "
              f"{r['test']*100:7.2f}% {r['gap']*100:+7.2f} {r['minutes']:6.1f}")


if __name__ == "__main__":
    main()
