"""Training / evaluation loops, early stopping, history tracking."""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Asynchronous host->device copies are only safe when the source memory is
# page-locked and the device orders the copy against the compute stream, which
# in practice means CUDA. On MPS, `non_blocking=True` lets the kernel read the
# destination before the copy lands: images and labels silently decouple and
# accuracy collapses to near chance while the loss still looks plausible. The
# failure is nondeterministic, so it does not reproduce reliably. Keep every
# transfer blocking unless we are on CUDA.
_NON_BLOCKING = torch.cuda.is_available()


def _to_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.to(device, non_blocking=_NON_BLOCKING)


# ------------------------------------------------------- early stopping
class EarlyStopping:
    """Stop when the monitored metric has not improved for `patience` epochs.

    Part (c). `restore_best=True` rolls the model back to the best epoch's
    weights, so the reported result is the early-stopped model rather than
    the overfitted final one.
    """

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 1e-4,
        mode: str = "max",
        restore_best: bool = True,
    ):
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best
        self.best: Optional[float] = None
        self.best_epoch: int = -1
        self.counter: int = 0
        self.should_stop: bool = False
        self._best_state: Optional[dict] = None

    def _improved(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float, model: nn.Module, epoch: int) -> bool:
        """Returns True if this epoch was an improvement."""
        if self._improved(value):
            self.best, self.best_epoch, self.counter = value, epoch, 0
            if self.restore_best:
                self._best_state = copy.deepcopy(
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                )
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False

    def restore(self, model: nn.Module) -> None:
        if self.restore_best and self._best_state is not None:
            model.load_state_dict(self._best_state)


# ------------------------------------------------------------- one epoch
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
) -> tuple[float, float]:
    model.train()
    loss_sum, correct, seen = 0.0, 0, 0

    for images, targets in loader:
        images = _to_device(images, device)
        targets = _to_device(targets, device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        if isinstance(outputs, tuple):          # inception aux path, if enabled
            outputs = outputs[0]
        loss = criterion(outputs, targets)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = targets.size(0)
        loss_sum += loss.item() * bs
        correct += (outputs.argmax(1) == targets).sum().item()
        seen += bs

    return loss_sum / max(seen, 1), correct / max(seen, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, seen = 0.0, 0, 0

    for images, targets in loader:
        images = _to_device(images, device)
        targets = _to_device(targets, device)
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        loss = criterion(outputs, targets)

        bs = targets.size(0)
        loss_sum += loss.item() * bs
        correct += (outputs.argmax(1) == targets).sum().item()
        seen += bs

    return loss_sum / max(seen, 1), correct / max(seen, 1)


# ------------------------------------------------------------- full fit
@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)

    def append(self, tl, ta, vl, va, dt):
        self.train_loss.append(tl); self.train_acc.append(ta)
        self.val_loss.append(vl); self.val_acc.append(va)
        self.epoch_time.append(dt)


@dataclass
class FitResult:
    history: History
    best_val_acc: float
    best_epoch: int
    epochs_run: int
    stopped_early: bool
    total_seconds: float
    test_loss: Optional[float] = None
    test_acc: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["history"] = asdict(self.history)
        return d


def build_optimizer(
    name: str, groups: list[dict], lr: float, momentum: float = 0.9
) -> torch.optim.Optimizer:
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    raise ValueError(f"Unknown optimizer {name!r}")


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    device: torch.device,
    epochs: int = 30,
    optimizer: torch.optim.Optimizer,
    criterion: Optional[nn.Module] = None,
    scheduler: Optional[object] = None,
    early_stopping: Optional[EarlyStopping] = None,
    grad_clip: float = 0.0,
    on_epoch_end: Optional[Callable[[int, dict], None]] = None,
    verbose: bool = True,
) -> FitResult:
    criterion = criterion or nn.CrossEntropyLoss()
    model.to(device)
    history = History()
    t0 = time.time()
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        te = time.time()
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer,
                                 device, grad_clip)
        vl, va = evaluate(model, val_loader, criterion, device)
        dt = time.time() - te
        history.append(tl, ta, vl, va, dt)
        epochs_run = epoch

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va)
            else:
                scheduler.step()

        improved = True
        if early_stopping is not None:
            improved = early_stopping.step(va, model, epoch)

        if verbose:
            mark = " *" if improved else ""
            print(f"  epoch {epoch:3d}/{epochs}  "
                  f"train {tl:.4f}/{ta*100:5.2f}%  "
                  f"val {vl:.4f}/{va*100:5.2f}%  "
                  f"{dt:5.1f}s{mark}", flush=True)

        if on_epoch_end is not None:
            on_epoch_end(epoch, {"train_loss": tl, "train_acc": ta,
                                 "val_loss": vl, "val_acc": va})

        if early_stopping is not None and early_stopping.should_stop:
            if verbose:
                print(f"  early stop at epoch {epoch} "
                      f"(best epoch {early_stopping.best_epoch})", flush=True)
            break

    stopped_early = bool(early_stopping and early_stopping.should_stop)
    if early_stopping is not None:
        early_stopping.restore(model)
        best_val = float(early_stopping.best or 0.0)
        best_ep = early_stopping.best_epoch
    else:
        best_val = max(history.val_acc) if history.val_acc else 0.0
        best_ep = (history.val_acc.index(best_val) + 1) if history.val_acc else -1

    return FitResult(
        history=history,
        best_val_acc=best_val,
        best_epoch=best_ep,
        epochs_run=epochs_run,
        stopped_early=stopped_early,
        total_seconds=time.time() - t0,
    )


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    print(f"wrote {path}")
