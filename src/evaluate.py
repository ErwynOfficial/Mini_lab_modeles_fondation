"""Évaluation commune à toutes les méthodes.

Toutes les méthodes (CNN, DINOv2, CLIP, ...) passent par `compute_metrics`,
pour que les chiffres du tableau final soient comparables.

Convention des résultats : chaque expérience écrit un fichier
RESULTS_DIR/<nom>.json via `save_results`. Le notebook de figures les relit
tous avec `load_all_results`.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import config
from .utils import Timer


@torch.no_grad()
def predict(model, loader, device=None):
    """Renvoie (y_true, y_pred) en numpy pour un modèle PyTorch."""
    device = device or next(model.parameters()).device
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True))
        y_pred.append(logits.argmax(1).cpu().numpy())
        y_true.append(np.asarray(y))
    return np.concatenate(y_true), np.concatenate(y_pred)


def compute_metrics(y_true, y_pred, class_names) -> dict:
    """Précision, F1 macro, matrice de confusion, précision par classe."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "per_class_accuracy": {c: float(a) for c, a in zip(class_names, per_class)},
        "class_names": list(class_names),
        "n_test": int(len(y_true)),
    }


def evaluate(model, loader, class_names, device=None) -> dict:
    """Évalue un modèle PyTorch sur un DataLoader (+ temps d'inférence)."""
    with Timer() as t:
        y_true, y_pred = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, class_names)
    metrics["inference_time_s"] = t.seconds
    return metrics


def print_metrics(metrics: dict, title: str = ""):
    if title:
        print(f"── {title} ──")
    print(f"Précision : {metrics['accuracy'] * 100:.2f} %   F1 macro : {metrics['f1_macro'] * 100:.2f} %")
    worst = sorted(metrics["per_class_accuracy"].items(), key=lambda kv: kv[1])[:3]
    print("Classes les moins bien reconnues :",
          ", ".join(f"{c} ({a * 100:.1f} %)" for c, a in worst))


def _to_jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Non sérialisable : {type(o)}")


def save_results(name: str, metrics: dict, method: str, results_dir=None, **extra) -> Path:
    """Écrit RESULTS_DIR/<name>.json.

    - name   : identifiant unique de l'expérience, ex. "cnn_full_seed0",
               "dinov2_linear_n10_seed0" ;
    - method : nom affiché dans le tableau, ex. "CNN (baseline)" ;
    - extra  : tout le reste utile (n_params, train_time_s, n_per_class, seed, ...).
    """
    results_dir = Path(results_dir or config.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    record = {"name": name, "method": method, "date": datetime.now().isoformat(timespec="seconds"),
              **extra, **metrics}
    path = results_dir / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=_to_jsonable),
                    encoding="utf-8")
    print(f"Résultats enregistrés : {path}")
    return path


def load_all_results(results_dir=None):
    """Relit tous les .json en un DataFrame (une ligne par expérience)."""
    import pandas as pd

    results_dir = Path(results_dir or config.RESULTS_DIR)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(results_dir.glob("*.json"))]
    return pd.DataFrame(rows)


def plot_confusion(cm, class_names, title: str = "", normalize: bool = True, ax=None):
    """Matrice de confusion (normalisée par ligne = rappel par classe)."""
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Vrai")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if (v >= 0.005) if normalize else (v > 0):  # n'affiche pas les « 0.00 »
                ax.text(j, i, f"{v:.2f}" if normalize else f"{int(v)}", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.5 * cm.max() else "black")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    ax.figure.tight_layout()
    return ax
