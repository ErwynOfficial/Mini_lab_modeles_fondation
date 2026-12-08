"""Boucle d'entraînement générique (CNN, et plus tard DINOv2 + LoRA)."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .utils import Timer


def _run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader=None, epochs: int = 40, lr: float = 1e-3,
                weight_decay: float = 0.0, scheduler: str | None = None,
                patience: int | None = 5, monitor: str = "val_loss",
                device=None, verbose: bool = True, print_every: int = 5):
    """Entraîne `model` et garde les poids du meilleur epoch sur la validation.

    Réglages par défaut = ceux du BE : Adam (lr 1e-3, sans weight decay),
    EarlyStopping sur la perte de validation (patience 5, restore_best_weights).
    - scheduler : None (lr constant, comme le BE) ou "cosine" ;
    - patience  : None pour désactiver l'arrêt anticipé ;
    - monitor   : "val_loss" (BE) ou "val_acc".
    Sans validation : pas d'arrêt anticipé, on garde le dernier epoch.

    Renvoie (model, history) ; history contient les courbes et le temps total.
    """
    device = device or next(model.parameters()).device
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
             if scheduler == "cosine" else None)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_score, best_state, best_epoch, bad_epochs = None, None, epochs, 0

    with Timer() as t:
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
            if sched is not None:
                sched.step()
            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)

            if val_loader is not None:
                va_loss, va_acc = _run_epoch(model, val_loader, criterion, device)
                history["val_loss"].append(va_loss)
                history["val_acc"].append(va_acc)
                score = -va_loss if monitor == "val_loss" else va_acc
                if best_score is None or score > best_score:
                    best_score, best_epoch, bad_epochs = score, epoch, 0
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad_epochs += 1

            if verbose and (epoch % print_every == 0 or epoch in (1, epochs)):
                msg = f"Epoch {epoch:3d}/{epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f}"
                if val_loader is not None:
                    msg += f" | val loss {va_loss:.3f} acc {va_acc:.3f}"
                print(msg)

            if patience is not None and val_loader is not None and bad_epochs >= patience:
                if verbose:
                    print(f"Arrêt anticipé à l'epoch {epoch} (pas d'amélioration depuis {patience} epochs)")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history.update(train_time_s=t.seconds, best_epoch=best_epoch, epochs_run=epoch,
                   best_val_acc=history["val_acc"][best_epoch - 1] if val_loader is not None else None)
    if verbose:
        print(f"Entraînement : {t.seconds:.0f} s | meilleur epoch (val) : {best_epoch}")
    return model, history
