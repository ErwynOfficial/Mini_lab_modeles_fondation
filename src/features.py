"""Extraction d'embeddings (DINOv2, CLIP) et classifieur linéaire par-dessus.

Principe : le modèle de fondation est GELÉ. On calcule une fois pour toutes un
vecteur par image, on le sauvegarde en .npy sur le Drive, puis on entraîne une
régression logistique dessus (« linear probe »). Les expériences few-shot ne
nécessitent ensuite plus aucun passage dans le modèle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluate import compute_metrics
from .utils import Timer


# ---------------------------------------------------------------------------
# Chargement des modèles (Hugging Face transformers)
# ---------------------------------------------------------------------------
def load_dinov2(name: str = config.DINOV2_MODEL, device=None):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(name).eval()
    return model.to(device) if device else model


def load_clip(name: str = config.CLIP_MODEL, device=None):
    from transformers import CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(name).eval()
    tokenizer = CLIPTokenizer.from_pretrained(name)
    return (model.to(device) if device else model), tokenizer


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_embeddings(model, loader, kind: str, device=None):
    """Renvoie (X, y) : un embedding par image.

    - kind="dinov2" : token [CLS] après la dernière couche (pooler_output) ;
    - kind="clip"   : embedding image projeté (get_image_features).
    Le loader doit utiliser le prétraitement du même `kind` (src.data.get_loaders).
    """
    device = device or next(model.parameters()).device
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if kind == "dinov2":
            f = model(pixel_values=x).pooler_output
        elif kind == "clip":
            f = model.get_image_features(pixel_values=x)
            if not torch.is_tensor(f):  # selon la version de transformers
                f = f.pooler_output
        else:
            raise ValueError(kind)
        feats.append(f.float().cpu().numpy())
        labels.append(np.asarray(y))
    return np.concatenate(feats), np.concatenate(labels)


def save_embeddings(name: str, X, y, out_dir=None) -> Path:
    out_dir = Path(out_dir or config.EMBEDDINGS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.npz"
    np.savez_compressed(path, X=X, y=y)
    print(f"Embeddings enregistrés : {path}  ({X.shape})")
    return path


def load_embeddings(name: str, out_dir=None):
    data = np.load(Path(out_dir or config.EMBEDDINGS_DIR) / f"{name}.npz")
    return data["X"], data["y"]


# ---------------------------------------------------------------------------
# Linear probe
# ---------------------------------------------------------------------------
def linear_probe(X_train, y_train, X_test, y_test, class_names, C: float = 1.0,
                 max_iter: int = 2000):
    """Régression logistique sur embeddings standardisés.

    Renvoie (metrics, clf, scaler) ; metrics contient aussi train_time_s.
    """
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=C, max_iter=max_iter)
    with Timer() as t:
        clf.fit(scaler.transform(X_train), y_train)
    y_pred = clf.predict(scaler.transform(X_test))
    metrics = compute_metrics(y_test, y_pred, class_names)
    metrics["train_time_s"] = t.seconds
    metrics["n_params_trained"] = int(clf.coef_.size + clf.intercept_.size)
    return metrics, clf, scaler


# ---------------------------------------------------------------------------
# CLIP zero-shot
# ---------------------------------------------------------------------------
DEFAULT_TEMPLATES = (
    "a radar image of a {}.",
    "a SAR image of a {}.",
    "a synthetic aperture radar image of a {}.",
    "a grayscale radar image of a military {}.",
)


@torch.no_grad()
def clip_text_embeddings(model, tokenizer, class_descriptions, templates=DEFAULT_TEMPLATES,
                         device=None):
    """Un embedding texte par classe = moyenne des prompts (normalisés).

    class_descriptions : description en anglais de chaque classe, dans l'ordre
    des classes (ex. "T-72 tank", "BMP-2 infantry fighting vehicle", ...).
    """
    device = device or next(model.parameters()).device
    out = []
    for desc in class_descriptions:
        tokens = tokenizer([t.format(desc) for t in templates], padding=True, return_tensors="pt")
        f = model.get_text_features(**{k: v.to(device) for k, v in tokens.items()})
        if not torch.is_tensor(f):
            f = f.pooler_output
        f = torch.nn.functional.normalize(f.float(), dim=-1).mean(0)
        out.append(torch.nn.functional.normalize(f, dim=-1))
    return torch.stack(out).cpu().numpy()


def clip_zero_shot(X_image, text_emb, y_true, class_names):
    """Classe chaque image vers le texte le plus proche (similarité cosinus)."""
    X = X_image / np.linalg.norm(X_image, axis=1, keepdims=True)
    y_pred = (X @ text_emb.T).argmax(1)
    return compute_metrics(y_true, y_pred, class_names)
