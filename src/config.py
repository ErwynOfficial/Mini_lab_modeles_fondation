"""Chemins et réglages communs.

Tout ce qui est lourd (données, embeddings, masques, poids, résultats) vit sur le
Google Drive partagé, jamais dans le dépôt GitHub.

Sur Colab, le dossier partagé doit être accessible sous
/content/drive/MyDrive/projet-mstar (clic droit sur le dossier partagé →
« Organiser » → « Ajouter un raccourci » → « Mon Drive »).
Ailleurs, définir la variable d'environnement MSTAR_DRIVE_ROOT.
"""
import os
from pathlib import Path

DRIVE_ROOT = Path(os.environ.get("MSTAR_DRIVE_ROOT", "/content/drive/MyDrive/projet-mstar"))

# Données : soit le zip du BE (data/mstar.zip), soit un dossier déjà décompressé
DATA_ZIP = Path(os.environ.get("MSTAR_DATA_ZIP", DRIVE_ROOT / "data" / "mstar.zip"))
DATA_ROOT = Path(os.environ.get("MSTAR_DATA_ROOT", DRIVE_ROOT / "data" / "mstar"))
RESULTS_DIR = DRIVE_ROOT / "resultats"        # un .json par expérience
EMBEDDINGS_DIR = DRIVE_ROOT / "embeddings"    # .npy DINOv2 / CLIP
MASKS_DIR = DRIVE_ROOT / "masques_sam"        # masques SAM
WEIGHTS_DIR = DRIVE_ROOT / "poids"            # poids des modèles entraînés (démo)
FIGURES_DIR = DRIVE_ROOT / "figures"

SEED = 0

# Recadrage central commun à toutes les méthodes (plus petite image MSTAR : 128 px).
# Pas de redimensionnement avant : la taille des images dépend de la classe.
CROP_SIZE = 128
# Taille d'entrée du CNN après recadrage (64 px comme dans le BE)
CNN_IMG_SIZE = 64
# Taille d'entrée des modèles de fondation (ViT, patchs de 14 ou 32 px)
FM_IMG_SIZE = 224

# Noms des classes MSTAR → description en anglais (prompts CLIP zero-shot)
CLASS_DESCRIPTIONS = {
    "2S1": "2S1 self-propelled howitzer",
    "BMP2": "BMP-2 infantry fighting vehicle",
    "BRDM_2": "BRDM-2 armored reconnaissance vehicle",
    "BTR_60": "BTR-60 armored personnel carrier",
    "BTR60": "BTR-60 armored personnel carrier",
    "BTR70": "BTR-70 armored personnel carrier",
    "D7": "D7 bulldozer",
    "T62": "T-62 tank",
    "T72": "T-72 tank",
    "ZIL131": "ZIL-131 military truck",
    "ZSU_23_4": "ZSU-23-4 self-propelled anti-aircraft gun",
}

# Modèles Hugging Face utilisés
DINOV2_MODEL = "facebook/dinov2-small"
CLIP_MODEL = "openai/clip-vit-base-patch32"


def ensure_dirs():
    """Crée les dossiers de sortie sur le Drive s'ils n'existent pas."""
    for d in (RESULTS_DIR, EMBEDDINGS_DIR, MASKS_DIR, WEIGHTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
