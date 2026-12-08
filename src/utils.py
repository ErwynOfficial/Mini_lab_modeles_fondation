"""Petits utilitaires : graine aléatoire, choix du device, chronomètre."""
import random
import time

import numpy as np
import torch


def set_seed(seed: int = 0):
    """Fixe toutes les graines pour des résultats reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU : {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ Pas de GPU : Exécution → Modifier le type d'exécution → GPU T4")
    return device


class Timer:
    """Chronomètre utilisable avec `with` :

        with Timer() as t:
            entrainement()
        print(t.seconds)
    """

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self._start
        return False
