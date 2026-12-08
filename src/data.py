"""Chargement et prétraitement des données MSTAR.

Protocole commun (à ne pas modifier sans prévenir l'autre membre du binôme) :
- entraînement : angle de dépression 17°, test : 15° (protocole SOC classique) ;
- une validation est prise dans l'entraînement (stratifiée, graine fixe), jamais
  dans le test ;
- les classes sont les noms des sous-dossiers, triés par ordre alphabétique.

Structures de dossiers reconnues automatiquement, par exemple :
    mstar/TRAIN/classe1/2S1(1).JPG    mstar/TEST/classe1/2S1_test(1).JPG   (notre BE)
    MSTAR/train/<classe>/*.png        MSTAR/test/<classe>/*.png
    MSTAR/17_DEG/<classe>/*.jpg       MSTAR/15_DEG/<classe>/*.jpg
    MSTAR/TRAIN/17_DEG/<classe>/...   MSTAR/TEST/15_DEG/<classe>/...
Sinon, passer train_dir= et test_dir= explicitement.

Prétraitement : TOUTES les images sont d'abord recadrées au centre en 128 x 128,
SANS redimensionnement. Dans MSTAR, la taille des images dépend de la classe
(128 à 193 px) : redimensionner changerait l'échelle de la cible selon la classe,
et le réseau pourrait reconnaître la classe à la taille de la cible (biais).
Le recadrage garde la même résolution physique pour toutes les classes ; la cible
étant centrée, on ne la coupe pas.

Puis, selon `kind` :
- "cnn"    : 1 canal, réduit à 64 px (comme le BE), normalisé autour de 0 ;
- "dinov2" : 3 canaux (gris dupliqué), agrandi à 224 px, normalisation ImageNet ;
- "clip"   : 3 canaux, agrandi à 224 px, normalisation CLIP ;
- "raw"    : tableau numpy uint8 128 x 128 (pour SAM et les visualisations) ;
- "cnn_resize" : protocole du BE (image entière redimensionnée en 64 x 64, sans
  recadrage), gardé uniquement pour mesurer le biais de taille.
"""
from __future__ import annotations

import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


# ---------------------------------------------------------------------------
# Repérage des dossiers
# ---------------------------------------------------------------------------
def _is_image(p: Path) -> bool:
    # ignore les fichiers cachés (dont les « ._xxx.JPG » créés par macOS dans les zip)
    return p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith(".")


def _natural_key(name: str):
    """Tri naturel : classe2 avant classe10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _has_images(d: Path) -> bool:
    return any(_is_image(p) for p in d.iterdir())


def _is_split_dir(d: Path) -> bool:
    """Un dossier de split contient >= 2 sous-dossiers de classe remplis d'images."""
    subdirs = [s for s in d.iterdir() if s.is_dir()]
    return sum(_has_images(s) for s in subdirs) >= 2


def find_split_dirs(root: Path | str | None = None) -> tuple[Path, Path]:
    """Trouve automatiquement les dossiers d'entraînement (17°) et de test (15°)."""
    root = Path(root or config.DATA_ROOT)
    if not root.exists():
        raise FileNotFoundError(f"Dossier introuvable : {root}")

    candidates = [d for d in [root, *root.rglob("*")]
                  if d.is_dir() and "__MACOSX" not in d.parts and _is_split_dir(d)]

    def rel(d):
        return "/".join(d.relative_to(root).parts).lower()

    train = [d for d in candidates if any(k in rel(d) for k in ("train", "17"))]
    test = [d for d in candidates if any(k in rel(d) for k in ("test", "15"))]
    # Un dossier ne peut pas être à la fois train et test
    train = [d for d in train if d not in test] or train

    if len(train) == 1 and len(test) == 1:
        return train[0], test[0]

    found = "\n".join(f"  - {d}" for d in candidates) or "  (aucun)"
    raise RuntimeError(
        "Impossible de repérer sans ambiguïté les dossiers train (17°) et test (15°).\n"
        f"Dossiers contenant des classes trouvés sous {root} :\n{found}\n"
        "→ Appeler get_datasets(..., train_dir=..., test_dir=...) explicitement."
    )


def list_samples(split_dir: Path, folders: list[str] | None = None):
    """Liste (chemin, étiquette) pour un dossier de split.

    `folders` : noms des sous-dossiers de classe, dans l'ordre des étiquettes
    (par défaut : ceux de `split_dir`, en tri naturel).
    """
    split_dir = Path(split_dir)
    found = sorted((d.name for d in split_dir.iterdir() if d.is_dir() and _has_images(d)),
                   key=_natural_key)
    folders = folders or found
    missing = set(folders) - set(found)
    if missing:
        print(f"⚠️ Classes absentes de {split_dir} : {sorted(missing)}")
    samples = []
    for label, cls in enumerate(folders):
        cls_dir = split_dir / cls
        if cls_dir.exists():
            files = sorted((p for p in cls_dir.iterdir() if _is_image(p)),
                           key=lambda p: _natural_key(p.name))
            samples += [(p, label) for p in files]
    return samples, folders


def vehicle_name(filename: str) -> str:
    """'2S1(82).JPG' → '2S1', 'ZSU_23_4_test(1).JPG' → 'ZSU_23_4'."""
    stem = Path(filename).stem
    stem = re.sub(r"\s*\(\d+\)$", "", stem)
    return re.sub(r"_(train|test)$", "", stem, flags=re.IGNORECASE)


def class_names(split_dir: Path, folders: list[str]) -> list[str]:
    """Nom du véhicule de chaque classe, lu dans le nom du premier fichier
    (les dossiers du BE s'appellent classe1, classe2, ...). Si les noms ne sont
    pas tous distincts, on garde les noms de dossiers."""
    names = []
    for f in folders:
        files = sorted((p for p in (Path(split_dir) / f).iterdir() if _is_image(p)),
                       key=lambda p: _natural_key(p.name))
        names.append(vehicle_name(files[0].name) if files else f)
    return names if len(set(names)) == len(names) else list(folders)


def copy_to_local(src: Path | str | None = None, dst: str = "/content/mstar_local") -> Path:
    """Copie (ou décompresse) les données du Drive vers le disque local de Colab.

    Lire des milliers de petites images directement sur le Drive est très lent :
    à faire une fois en début de session. `src` peut être un dossier ou un .zip ;
    par défaut, config.DATA_ZIP s'il existe, sinon config.DATA_ROOT.
    """
    if src is None:
        src = config.DATA_ZIP if Path(config.DATA_ZIP).exists() else config.DATA_ROOT
    src, dst = Path(src), Path(dst)
    if dst.exists():
        print(f"Données déjà présentes : {dst}")
    elif src.suffix.lower() == ".zip":
        print(f"Décompression {src} → {dst} ...")
        with zipfile.ZipFile(src) as z:
            z.extractall(dst)
    else:
        print(f"Copie {src} → {dst} ...")
        shutil.copytree(src, dst)
    return dst


# ---------------------------------------------------------------------------
# Transformations
# ---------------------------------------------------------------------------
def get_transform(kind: str = "cnn", train: bool = False, augment: bool = False):
    """Prétraitement d'une image PIL en niveaux de gris (voir l'en-tête du fichier).

    `augment` (entraînement seulement) : petites translations aléatoires de
    ±8 px. Pas de retournement vertical (respecte la géométrie de l'ombre radar).
    """
    crop = [T.CenterCrop(config.CROP_SIZE)]
    if train and augment:
        crop.append(T.RandomCrop(config.CROP_SIZE, padding=8, padding_mode="reflect"))

    if kind == "cnn":
        return T.Compose(crop + [
            T.Resize(config.CNN_IMG_SIZE, antialias=True),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,)),
        ])

    if kind in ("dinov2", "clip"):
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if kind == "dinov2" else (CLIP_MEAN, CLIP_STD)
        return T.Compose(crop + [
            T.Resize(config.FM_IMG_SIZE, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.Grayscale(num_output_channels=3),  # 1 canal → 3 canaux identiques
            T.ToTensor(),
            T.Normalize(mean, std),
        ])

    if kind == "raw":
        return T.Compose(crop + [lambda img: np.array(img, dtype=np.uint8)])

    if kind == "cnn_resize":  # protocole du BE, à ne PAS utiliser pour la comparaison principale
        return T.Compose([
            T.Resize((config.CNN_IMG_SIZE, config.CNN_IMG_SIZE), antialias=True),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,)),
        ])

    raise ValueError(f"kind inconnu : {kind!r} (cnn, dinov2, clip, raw, cnn_resize)")


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MSTARDataset(Dataset):
    """Images MSTAR en niveaux de gris. `cache=True` garde les images en RAM."""

    def __init__(self, samples, classes, transform=None, cache: bool = True):
        self.samples = list(samples)
        self.classes = classes
        self.transform = transform
        self.targets = np.array([y for _, y in self.samples])
        self._cache = [self._load(p) for p, _ in self.samples] if cache else None

    @staticmethod
    def _load(path):
        with Image.open(path) as img:
            return img.convert("L")

    def __len__(self):
        return len(self.samples)

    def get_image(self, i) -> Image.Image:
        return self._cache[i] if self._cache is not None else self._load(self.samples[i][0])

    def __getitem__(self, i):
        img = self.get_image(i)
        x = self.transform(img) if self.transform else img
        return x, int(self.targets[i])

    def subset(self, indices, transform=None):
        """Nouveau dataset restreint à `indices` (réutilise le cache)."""
        new = MSTARDataset.__new__(MSTARDataset)
        new.samples = [self.samples[i] for i in indices]
        new.classes = self.classes
        new.transform = transform if transform is not None else self.transform
        new.targets = self.targets[list(indices)]
        new._cache = [self._cache[i] for i in indices] if self._cache is not None else None
        return new


def few_shot_indices(targets, n_per_class: int, seed: int = config.SEED):
    """Indices de `n_per_class` exemples tirés au hasard dans chaque classe."""
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    idx = []
    for c in np.unique(targets):
        cls_idx = np.flatnonzero(targets == c)
        k = min(n_per_class, len(cls_idx))
        idx += rng.choice(cls_idx, size=k, replace=False).tolist()
    return sorted(idx)


def get_datasets(kind: str = "cnn", root=None, train_dir=None, test_dir=None,
                 val_fraction: float = 0.2, n_per_class: int | None = None,
                 seed: int = config.SEED, augment: bool = False, cache: bool = True):
    """Renvoie (train, val, test, classes).

    - `val_fraction` : part de l'entraînement mise de côté pour la validation
      (20 % stratifiés comme dans le BE ; 0 → val = None) ;
    - `n_per_class` : garde seulement n images par classe dans l'entraînement
      (expérience few-shot). La validation est tirée AVANT, donc identique
      quel que soit n.
    """
    if train_dir is None or test_dir is None:
        train_dir, test_dir = find_split_dirs(root)
    train_samples, folders = list_samples(train_dir)
    test_samples, _ = list_samples(test_dir, folders)
    classes = class_names(train_dir, folders)

    tf_train = get_transform(kind, train=True, augment=augment)
    tf_eval = get_transform(kind, train=False)
    full_train = MSTARDataset(train_samples, classes, tf_train, cache=cache)
    test = MSTARDataset(test_samples, classes, tf_eval, cache=cache)

    all_idx = np.arange(len(full_train))
    if val_fraction > 0:
        tr_idx, va_idx = train_test_split(all_idx, test_size=val_fraction,
                                          stratify=full_train.targets, random_state=seed)
        val = full_train.subset(sorted(va_idx), transform=tf_eval)
    else:
        tr_idx, val = all_idx, None

    tr_idx = np.sort(tr_idx)
    if n_per_class is not None:
        sub = few_shot_indices(full_train.targets[tr_idx], n_per_class, seed)
        tr_idx = tr_idx[sub]
    train = full_train.subset(tr_idx.tolist())
    return train, val, test, classes


def get_loaders(kind: str = "cnn", batch_size: int = 64, num_workers: int = 2, **kwargs):
    """Renvoie un dict {"train", "val", "test", "classes"} de DataLoaders.

    Les arguments supplémentaires sont passés à get_datasets.
    """
    train, val, test, classes = get_datasets(kind, **kwargs)
    pin = torch.cuda.is_available()

    def make(ds, shuffle):
        if ds is None:
            return None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=pin)

    return {"train": make(train, True), "val": make(val, False),
            "test": make(test, False), "classes": classes}


def describe(root=None, train_dir=None, test_dir=None):
    """Affiche la structure des données : classes, effectifs, tailles d'images."""
    if train_dir is None or test_dir is None:
        train_dir, test_dir = find_split_dirs(root)
    train_samples, folders = list_samples(train_dir)
    test_samples, _ = list_samples(test_dir, folders)
    classes = class_names(train_dir, folders)
    n_tr = Counter(y for _, y in train_samples)
    n_te = Counter(y for _, y in test_samples)

    sizes = {}
    for p, y in train_samples[:: max(1, len(train_samples) // 300)]:
        with Image.open(p) as img:
            sizes.setdefault(y, Counter())[f"{img.size[0]}x{img.size[1]}"] += 1

    print(f"Train : {train_dir}\nTest  : {test_dir}\n")
    print(f"{'Classe':<12}{'Dossier':<11}{'Train (17°)':>12}{'Test (15°)':>12}   Taille(s) des images")
    for i, (c, f) in enumerate(zip(classes, folders)):
        sz = ", ".join(sorted(sizes.get(i, {})))
        print(f"{c:<12}{f:<11}{n_tr[i]:>12}{n_te[i]:>12}   {sz}")
    print(f"{'TOTAL':<23}{len(train_samples):>12}{len(test_samples):>12}")
    return classes
