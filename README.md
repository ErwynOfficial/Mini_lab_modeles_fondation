# Mini-lab : modèles de fondation en vision

**Projet Deep Learning (UE 5.1, SOIA) : les modèles de fondation se transfèrent-ils à l'imagerie radar ?**

On compare des modèles de fondation (**DINOv2**, **CLIP**, **SAM**) à un CNN entraîné depuis zéro pour classifier les cibles du jeu de données radar **MSTAR** (images SAR, 10 classes de véhicules). Un modèle de fondation est pré-entraîné sur beaucoup de données et peut être réutilisé pour plusieurs tâches, souvent avec peu ou pas d'entraînement supplémentaire.

Questions étudiées :

1. Les caractéristiques de DINOv2 et CLIP, apprises sur des photos, sont-elles utiles sur du radar ?
2. Avec peu d'images étiquetées (régime few-shot), font-elles mieux qu'un CNN ?
3. Les modèles regardent-ils la cible ou le fond ? (test de biais de fond avec les masques SAM)

## Organisation du dépôt

```
src/                      code commun, importé par tous les notebooks
├── config.py             chemins (Drive partagé), graine, tailles d'images, noms des modèles
├── data.py               chargement MSTAR, split 17°/15°, prétraitements, few-shot
├── evaluate.py           métriques communes, sauvegarde des résultats, matrice de confusion
├── models.py             CNN de référence (le CNN de notre BE, recodé en PyTorch)
├── train.py              boucle d'entraînement
├── features.py           embeddings DINOv2 / CLIP, linear probe, CLIP zero-shot
└── utils.py              graine, device, chronomètre
notebooks/
├── 01_baseline_cnn.ipynb        (A)
├── 02_dinov2.ipynb              (B)  à venir
├── 03_clip.ipynb                (A)  à venir
├── 04_fewshot.ipynb             (B)  à venir
├── 05_sam_biais_fond.ipynb      (A)  à venir
└── 06_figures.ipynb                  à venir
demo/                     application de démonstration (Gradio)
```

## Règles de travail à deux

- **Chacun ne modifie que ses propres notebooks.** Deux personnes qui modifient le même `.ipynb` provoquent des conflits Git illisibles.
- **`src/` est partagé** : on ne le modifie qu'après avoir prévenu l'autre. Tout le monde utilise le même prétraitement et les mêmes métriques (c'est ce qui rend la comparaison honnête).
- **Rien de lourd dans Git** : données, embeddings, masques, poids et résultats vont sur le Drive partagé (voir le `.gitignore`).
- Toujours faire `git pull` (la première cellule des notebooks le fait) avant de travailler.

## Mise en place sur Google Colab

1. **Drive partagé** : le dossier `projet-mstar` est partagé entre nous deux. Pour qu'il apparaisse au même chemin pour chacun : dans Google Drive, clic droit sur le dossier partagé → *Organiser* → *Ajouter un raccourci* → *Mon Drive*. Il est alors accessible sous `/content/drive/MyDrive/projet-mstar`.

   ```
   projet-mstar/
   ├── data/mstar.zip   données MSTAR (le zip du BE : mstar/TRAIN, mstar/TEST)
   ├── embeddings/      .npz DINOv2 / CLIP
   ├── masques_sam/
   ├── poids/           poids des modèles entraînés (pour la démo)
   ├── resultats/       un .json par expérience
   └── figures/
   ```

2. **GPU** : *Exécution → Modifier le type d'exécution → GPU T4*.
3. **Code** : la première cellule de chaque notebook monte le Drive, clone ou met à jour ce dépôt et l'ajoute au chemin Python. Si le dépôt est privé, créer un jeton GitHub (*Settings → Developer settings → Personal access tokens*, droit `repo`) et l'ajouter dans les **Secrets** de Colab (icône 🔑) sous le nom `GITHUB_TOKEN`.
4. **Enregistrer un notebook dans le dépôt** : *Fichier → Enregistrer une copie dans GitHub*, dans le dossier `notebooks/`.

Les données sont copiées du Drive vers le disque local de Colab au début de chaque session (`data.copy_to_local()`) : lire des milliers de petites images directement sur le Drive est très lent.

⚠️ Une session Colab se coupe après inactivité : tout ce qui doit être conservé (embeddings, masques, poids, résultats) est écrit sur le Drive.

### Données MSTAR

Déposer le **`mstar.zip` du BE** dans `projet-mstar/data/`. Il contient `mstar/TRAIN/classe1…classe10` (angle de dépression 17°, 2 740 images) et `mstar/TEST/classe1…classe10` (15°, 2 425 images). `data.copy_to_local()` le décompresse sur le disque de Colab ; les noms des véhicules (2S1, BMP2, …) sont lus dans les noms de fichiers. Un dossier déjà décompressé dans `projet-mstar/data/mstar/` fonctionne aussi, ainsi que d'autres structures courantes (`train/test`, `17_DEG/15_DEG`). Sinon, passer `train_dir=` et `test_dir=` à `data.get_datasets` / `data.get_loaders`. `data.describe()` affiche les effectifs et la taille des images par classe.

**Prétraitement commun : recadrage central 128 × 128, sans redimensionnement préalable.** La taille des images MSTAR dépend de la classe (128 à 193 px, voir le BE) : redimensionner l'image entière changerait l'échelle de la cible selon la classe, et un modèle pourrait reconnaître la classe à cette échelle. Le recadrage garde la même résolution pour toutes les classes. Ensuite : 64 px pour le CNN (comme le BE), 224 px pour DINOv2 et CLIP. Le notebook `01` mesure l'effet de ce biais en relançant le protocole du BE (`kind="cnn_resize"`).

### Baseline

Le CNN de notre BE (3 blocs Conv + ReLU + MaxPool, Dense 128, 1 142 666 paramètres), recodé à l'identique en PyTorch (`src/models.py`, classe `BECNN`), avec les mêmes réglages : Adam (lr = 1e-3), batch 32, arrêt anticipé sur la perte de validation (patience 5), validation 20 % stratifiée. Résultat du BE (avec redimensionnement) : 96,54 % sur le test.

## Utilisation du code commun

```python
from src import config, data
from src.evaluate import evaluate, print_metrics, save_results

DATA_LOCAL = data.copy_to_local()                             # décompresse mstar.zip sur Colab
loaders = data.get_loaders("cnn", root=DATA_LOCAL)            # ou "dinov2", "clip", "raw" (SAM)
loaders = data.get_loaders("cnn", root=DATA_LOCAL, n_per_class=10)   # few-shot

metrics = evaluate(model, loaders["test"], loaders["classes"])
save_results("cnn_baseline_n10_seed0", metrics, method="CNN (baseline)",
             n_per_class=10, seed=0, n_params_trained=..., train_time_s=...)
```

Pour les modèles de fondation (modèle gelé, linear probe) :

```python
from src import features as F

model = F.load_dinov2(device=device)
L = data.get_loaders("dinov2", root=DATA_LOCAL, val_fraction=0)
X_tr, y_tr = F.extract_embeddings(model, L["train"], "dinov2")
X_te, y_te = F.extract_embeddings(model, L["test"], "dinov2")
F.save_embeddings("dinov2_small_train", X_tr, y_tr)   # à calculer une seule fois
metrics, clf, scaler = F.linear_probe(X_tr, y_tr, X_te, y_te, L["classes"])
```

Les descriptions des classes pour les prompts CLIP sont dans `config.CLASS_DESCRIPTIONS`.

**Convention de nommage des résultats** : `<méthode>_<variante>_n<images par classe ou full>_seed<graine>`, par exemple `cnn_be_full_seed0` ou `dinov2_linear_n10_seed0`. Le notebook de figures relit tous les fichiers avec `load_all_results()`.

## Environnement local (optionnel, Windows / PowerShell)

Le travail se fait sur Colab, mais un environnement local reste possible (`.venv` créé avec Python 3.13.3) :

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Installer d'abord **PyTorch et TorchVision** en choisissant la configuration adaptée à la machine (CPU ou CUDA) sur [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), puis :

```powershell
python -m pip install -r requirements.txt
```

## Modèles et bibliothèques

| Modèle | Bibliothèque conseillée | Idée et usages |
| --- | --- | --- |
| **DINOv2** | `transformers` (Hugging Face) ou PyTorch Hub | Vision auto-supervisée : le modèle apprend des représentations visuelles à partir d'images sans étiquettes humaines. Utile pour extraire des caractéristiques, comparer des régions, faire de la recherche d'images ou initialiser une tâche. Modèle utilisé ici : `facebook/dinov2-small`. |
| **DINOv3** | `transformers` (version 4.56.0 ou ultérieure) ou dépôt PyTorch officiel | Nouvelle génération de DINO, conçue pour produire des caractéristiques visuelles riches, y compris au niveau des patches. Pratique pour similarité, localisation et transfert vers d'autres tâches. Les poids officiels peuvent nécessiter une demande d'accès et l'acceptation de conditions. |
| **SAM (SAM 1)** | Paquet officiel `segment-anything` de Meta, avec PyTorch | Segmentation guidée par des points ou une boîte : le modèle renvoie le masque de l'objet demandé; il peut aussi proposer des masques automatiquement. Il faut télécharger un checkpoint séparément. SAM 1 vise les images; **SAM 2** est une variante distincte qui prend aussi en charge la vidéo. |
| **CLIP** | `transformers` (Hugging Face) | Encode images et textes dans un espace commun pour comparer leur similarité. Permet notamment la classification « zéro-shot » à partir de descriptions textuelles et la recherche texte-image. Contrairement à DINO, son apprentissage repose sur des paires image-texte : il est donc plutôt faiblement supervisé que strictement auto-supervisé. Modèle utilisé ici : `openai/clip-vit-base-patch32`. |

Avec `transformers`, DINOv2, DINOv3 et CLIP se chargent généralement via `AutoImageProcessor` et `AutoModel` (ou `pipeline`). Pour SAM 1, récupérer le checkpoint correspondant à l'architecture choisie (ici `vit_b`) depuis le [dépôt officiel](https://github.com/facebookresearch/segment-anything#model-checkpoints), puis le charger avec `sam_model_registry` et `SamPredictor` (ou `SamAutomaticMaskGenerator`). Vérifier les licences et conditions d'utilisation des poids avant un usage autre qu'expérimental.

**À retenir :** DINO apprend des représentations, CLIP aligne images et langage, SAM produit des masques sur instruction. Ce sont des modèles de fondation, mais leur objectif et leur supervision diffèrent.

## Sources et code repris

| Source | Utilisation | Modifications |
| --- | --- | --- |
| [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) / [Hugging Face DINOv2](https://huggingface.co/docs/transformers/model_doc/dinov2) | Modèle pré-entraîné `dinov2-small` | Utilisé gelé, extraction du token [CLS] |
| [openai/CLIP](https://github.com/openai/CLIP), [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip) | Modèle `clip-vit-base-patch32` | Prompts adaptés au radar, linear probe |
| [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | SAM `vit_b` | Prompt point/boîte au centre des vignettes MSTAR |
| [huggingface/peft](https://github.com/huggingface/peft) | LoRA (bonus) | — |

Articles : SimCLR (Chen et al., 2020), CLIP (Radford et al., 2021), SAM (Kirillov et al., 2023), DINOv2 (Oquab et al., 2023), DINOv3 (Siméoni et al., 2025), LoRA (Hu et al., 2021).

**Usage de l'IA générative** : une partie du code commun (`src/`) et de l'organisation du dépôt a été écrite avec l'aide de Claude (Anthropic), puis relue et testée par le binôme. À mentionner dans la présentation, comme l'exigent les consignes.
