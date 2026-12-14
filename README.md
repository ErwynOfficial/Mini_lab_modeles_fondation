# Mini-lab : modèles de fondation en vision appliqués au radar (MSTAR)

**Projet Deep Learning (UE 5.1, SOIA, ENSTA) : les modèles de fondation se transfèrent-ils à l'imagerie radar ?**
Binôme : Mathis Aubert, Erwyn Richer.

On compare trois modèles de fondation (**DINOv2**, **CLIP**, **SAM**) à un CNN entraîné depuis zéro (celui de notre BE) pour classifier les cibles du jeu de données radar **MSTAR** : images SAR (radar à synthèse d'ouverture), 10 classes de véhicules militaires. Un modèle de fondation est pré-entraîné sur beaucoup de données et peut être réutilisé pour plusieurs tâches, souvent avec peu ou pas d'entraînement supplémentaire. Ici, DINOv2 et CLIP n'ont vu que des photos : MSTAR est hors de leur domaine.

Questions étudiées :

1. Les caractéristiques de DINOv2 et CLIP, apprises sur des photos, sont-elles utiles sur du radar ? (`02`, `03`)
2. Avec peu d'images étiquetées (régime few-shot), font-elles mieux qu'un CNN entraîné depuis zéro ? (`04`)
3. Les modèles regardent-ils la cible ou le fond ? Test avec les masques de SAM. (`05`)

## Résultats

Test : angle de dépression 15°, 2 425 images. Entraînement : 17°, 2 740 images. Une graine (0) sauf pour le few-shot (3 graines).

| Méthode | Précision | F1 macro | Paramètres entraînés | Notebook |
| --- | --- | --- | --- | --- |
| CNN du BE, recadrage central (protocole du projet) | **97,3 %** | 97,3 % | 1 142 666 | `01` |
| CNN du BE, redimensionnement (protocole du BE) | 97,8 % | 97,6 % | 1 142 666 | `01` |
| DINOv2-small gelé + régression logistique | 90,3 % | 89,5 % | 3 850 | `02` |
| DINOv2-small gelé + k-NN (k = 5) | 77,3 % | 77,1 % | 0 | `02` |
| CLIP ViT-B/32 gelé + régression logistique | 80,5 % | 80,5 % | 5 130 | `03` |
| CLIP ViT-B/32 gelé + k-NN (k = 5) | 59,6 % | 59,7 % | 0 | `03` |
| CLIP ViT-B/32 zero-shot (prompts textuels) | 11,7 % | 5,5 % | 0 | `03` |

- **Avec toutes les données, le CNN spécialisé gagne** (97 %), mais DINOv2 gelé atteint 90 % en n'entraînant que 3 850 paramètres, soit 300 fois moins. La classe la plus difficile est la même pour toutes les méthodes : le BMP2, confondu avec le T72 et le BTR70.
- **DINOv2 > CLIP** à protocole identique (+10 points), alors que CLIP est bien plus gros (151 M paramètres contre 22 M) : les représentations auto-supervisées de DINOv2 se transfèrent mieux au radar que celles de CLIP, alignées sur le langage.
- **CLIP zero-shot est au niveau du hasard** (10 %) et prédit presque tout en « T62 » : CLIP n'a jamais associé d'images radar à ces noms de véhicules (décalage de domaine). Les prompts « radar » ou « SAR » n'y changent rien.
- **Biais de taille** : dans MSTAR, la taille des images dépend de la classe (128 à 193 px). Redimensionner (protocole du BE) ou recadrer donne le même résultat à ±1 point près selon l'exécution : la taille des images n'aidait pas le CNN.

### Régime few-shot (`04`, moyenne sur 3 graines)

| Images étiquetées par classe | 1 | 5 | 10 | 25 | 50 | toutes |
| --- | --- | --- | --- | --- | --- | --- |
| CNN du BE | ≈ 14 % | ≈ 27 % | ≈ 30 % | ≈ 71 % | ≈ 88 % | 97,3 % |
| DINOv2 + linear probe | ≈ 32 % | ≈ 49 % | ≈ 64 % | ≈ 75 % | ≈ 82 % | 90,3 % |
| CLIP + linear probe | ≈ 27 % | ≈ 41 % | ≈ 51 % | ≈ 61 % | ≈ 68 % | 80,5 % |
| **Écart DINOv2 − CNN** | **+18,4** | **+21,6** | **+33,7** | **+4,3** | **−5,8** | **−7,0** |

Avec peu d'étiquettes (jusqu'à environ 25 images par classe), DINOv2 gelé domine largement le CNN, dont les résultats varient aussi beaucoup d'une graine à l'autre. Les courbes se croisent entre 25 et 50 images par classe : avec assez de données du domaine, le CNN spécialisé reprend l'avantage. En radar, où les étiquettes coûtent cher, c'est l'intérêt principal des modèles de fondation. Figures : `fewshot_accuracy.png`, `fewshot_f1_and_gap.png`.

Remarques de protocole : en few-shot, la régularisation du linear probe est fixée (C = 1), faute de données pour la régler ; le point « toutes » du CNN est entraîné sur 80 % de l'entraînement (≈ 219 images par classe), les 20 % restants servant à l'arrêt anticipé.

### SAM et biais de fond (`05`, 500 images de test, 50 par classe)

SAM (`vit_b`, un point au centre de la vignette) segmente la cible ; on évalue ensuite les modèles déjà entraînés sur trois versions de chaque image.

| Modèle | Original | Cible seule | Fond seul |
| --- | --- | --- | --- |
| CNN du BE | 98,0 % | 42,6 % | 29,8 % |
| DINOv2 + linear probe | 89,0 % | 13,2 % | 46,6 % |
| CLIP + linear probe | 81,6 % | 19,0 % | 32,0 % |

**À interpréter avec prudence.** Les résultats « fond seul » sont nettement au-dessus du hasard (10 %), mais ils ne prouvent pas à eux seuls que les modèles exploitent le fouillis du sol :

- SAM segmente l'écho brillant de la cible mais **pas son ombre radar**, qui reste dans l'image « fond seul » ; or l'ombre donne la silhouette du véhicule ;
- la zone effacée est remplie de pixels du fond tirés au hasard, de texture plus fine que le reste : **la forme de la cible reste visible** ;
- sur certaines images (ex. BMP2), le masque de SAM déborde largement sur le fond ;
- dans « cible seule », le fond est un gris uniforme qu'aucun modèle n'a vu à l'entraînement : la chute vient aussi de ce changement d'images.

Ces résultats montrent surtout **les limites de SAM sur le radar** : sans réglage, il ne sépare pas proprement cible, ombre et fond sous le bruit de *speckle*. Figures : `sam_masques_exemples.png`, `sam_biais_fond.png`.

## Organisation du dépôt

```
src/                      code commun, importé par tous les notebooks
├── config.py             chemins (Drive partagé), graine, tailles d'images, modèles, descriptions des classes
├── data.py               chargement MSTAR, split 17°/15°, prétraitements, tirages few-shot
├── evaluate.py           métriques communes, sauvegarde des résultats (.json), matrice de confusion
├── models.py             BECNN : le CNN de notre BE, recodé en PyTorch
├── train.py              boucle d'entraînement (Adam, arrêt anticipé)
├── features.py           embeddings DINOv2 / CLIP, linear probe, CLIP zero-shot
└── utils.py              graine, device, chronomètre
notebooks/
├── 01_baseline_cnn.ipynb        CNN du BE ; recadrage vs redimensionnement (biais de taille)
├── 02_dinov2.ipynb              DINOv2 gelé : linear probe, k-NN, t-SNE, erreurs, ACP des patchs
├── 03_clip.ipynb                CLIP : zero-shot (prompts photo / radar), linear probe, k-NN, t-SNE
├── 04_fewshot.ipynb             1 à 50 images par classe, 3 graines, CNN vs DINOv2 vs CLIP
└── 05_sam_biais_fond.ipynb      masques SAM, variantes cible seule / fond seul
demo/
├── app.py                       application Gradio
└── launch_demo_colab.ipynb      lance la démo sur Colab (lien public *.gradio.live)
```

Ordre d'exécution : `01` → `02` → `03` → `04` → `05` → démo. Chaque notebook sauvegarde sur le Drive ce dont les suivants ont besoin : poids et classifieurs (`poids/`), embeddings (`embeddings/`), masques SAM (`masques_sam/`). `04` peut extraire les embeddings CLIP lui-même s'ils manquent.

## Mise en place sur Google Colab

1. **Drive partagé** : le dossier `projet-mstar` doit être accessible sous `/content/drive/MyDrive/projet-mstar` (dans Google Drive : clic droit sur le dossier partagé → *Organiser* → *Ajouter un raccourci* → *Mon Drive*).

   ```
   projet-mstar/
   ├── data/mstar.zip   données MSTAR (mstar/TRAIN, mstar/TEST)
   ├── embeddings/      .npz DINOv2 / CLIP
   ├── masques_sam/     masques SAM du test
   ├── poids/           cnn_be.pt, dinov2_linear.joblib, clip_linear.joblib (pour la démo)
   ├── resultats/       un .json par expérience
   └── figures/         toutes les figures de la présentation
   ```

2. **GPU** : *Exécution → Modifier le type d'exécution → GPU T4*.
3. **Code** : la première cellule de chaque notebook monte le Drive, clone ou met à jour ce dépôt et l'ajoute au chemin Python. `segment-anything` et `gradio` sont installés automatiquement par `05` et par la démo ; le checkpoint SAM `vit_b` (~375 Mo) est téléchargé au premier lancement.

Les données sont décompressées du Drive vers le disque local de Colab au début de chaque session (`data.copy_to_local()`) : lire des milliers de petites images directement sur le Drive est très lent. Une session Colab se coupe après inactivité : tout ce qui doit être conservé est écrit sur le Drive.

### Données MSTAR

Le `mstar.zip` de notre BE contient `mstar/TRAIN/classe1…classe10` (angle de dépression 17°, 2 740 images) et `mstar/TEST/classe1…classe10` (15°, 2 425 images). Les noms des véhicules (2S1, BMP2, BRDM_2, BTR_60, BTR70, D7, T62, T72, ZIL131, ZSU_23_4) sont lus dans les noms de fichiers. D'autres structures courantes sont reconnues (`train/test`, `17_DEG/15_DEG`) ; sinon, passer `train_dir=` et `test_dir=` à `data.get_datasets`.

**Prétraitement commun : recadrage central 128 × 128, sans redimensionnement préalable.** La taille des images MSTAR dépend de la classe : redimensionner l'image entière changerait l'échelle de la cible selon la classe. Le recadrage garde la même résolution pour toutes les classes. Ensuite : 64 px pour le CNN (comme le BE), 224 px sur 3 canaux pour DINOv2 et CLIP, avec la normalisation propre à chaque modèle.

### Baseline

Le CNN de notre BE (3 blocs Conv + ReLU + MaxPool, Dense 128, 1 142 666 paramètres), recodé à l'identique en PyTorch (`src/models.py`, classe `BECNN`), avec les mêmes réglages : Adam (lr = 1e-3), batch 32, arrêt anticipé sur la perte de validation (patience 5), validation 20 % stratifiée. Résultat du BE en Keras : 96,54 %.

## Démo

Ouvrir `demo/launch_demo_colab.ipynb` sur Colab (GPU T4) et exécuter les cellules : la démo charge les modèles sauvegardés sur le Drive (30 à 45 s, aucun entraînement) et affiche un lien public `*.gradio.live`.

- **Onglet 1, jeu de test MSTAR** : choisir une classe et une image (ou une image au hasard) ; affiche les prédictions du CNN, de DINOv2, de CLIP (linear probe et zero-shot), le masque SAM, une carte des patchs DINOv2, et permet de tester les variantes « cible seule » et « fond seul ».
- **Onglet 2, test libre** : une photo quelconque (hors MSTAR), pour montrer que SAM et CLIP fonctionnent bien dans leur domaine d'origine, contrairement au radar.

## Utilisation du code commun

```python
from src import config, data
from src import features as F
from src.evaluate import evaluate, print_metrics, save_results

DATA_LOCAL = data.copy_to_local()                                    # décompresse mstar.zip sur Colab
loaders = data.get_loaders("cnn", root=DATA_LOCAL)                   # ou "dinov2", "clip", "raw" (SAM)
train, val, test, classes = data.get_datasets("cnn", root=DATA_LOCAL, n_per_class=10)  # few-shot

metrics = evaluate(model, loaders["test"], loaders["classes"])
save_results("cnn_be_n10_seed0", metrics, method="CNN du BE (baseline)", n_per_class=10, seed=0)

model = F.load_dinov2(device=device)
X_tr, y_tr = F.extract_embeddings(model, train_loader, "dinov2")    # loader non mélangé
metrics, clf, scaler = F.linear_probe(X_tr, y_tr, X_te, y_te, classes, C=1.0)
```

**Convention de nommage des résultats** : `<méthode>_<variante>_<n images par classe ou full>_seed<graine>`, par exemple `cnn_be_full_seed0`, `dinov2_linear_n10_seed2` ou `clip_linear_sam_fond_seul_seed0`. `load_all_results()` relit tous les fichiers en un tableau.

## Environnement local (optionnel, Windows / PowerShell)

Le travail se fait sur Colab, mais un environnement local reste possible (`.venv`, Python 3.13) : installer d'abord **PyTorch et TorchVision** depuis [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) (CPU ou CUDA), puis :

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Modèles utilisés

| Modèle | Bibliothèque | Idée | Usage dans le projet |
| --- | --- | --- | --- |
| **DINOv2** (`facebook/dinov2-small`, 22 M param.) | `transformers` | Vision auto-supervisée : le modèle apprend des représentations à partir d'images sans étiquettes (auto-distillation élève / professeur). | Extracteur gelé (token [CLS], 384 valeurs) + régression logistique ou k-NN ; ACP des patchs. |
| **CLIP** (`openai/clip-vit-base-patch32`, 151 M param.) | `transformers` | Encode images et textes dans un espace commun, appris sur 400 M de paires image-légende : apprentissage faiblement supervisé par le langage. | Zero-shot par prompts textuels ; encodeur d'images gelé + régression logistique ou k-NN. |
| **SAM** (`vit_b`) | `segment-anything` (Meta) | Segmentation guidée par des points ou une boîte : renvoie le masque de l'objet demandé. | Masque de la cible (point au centre), pour construire les variantes cible seule / fond seul. |

**À retenir :** DINO apprend des représentations, CLIP aligne images et langage, SAM produit des masques sur instruction. Ce sont des modèles de fondation, mais leur objectif et leur supervision diffèrent.

## Limites

- Une seule graine pour le tableau principal et le test SAM : des écarts de l'ordre du point ne sont pas significatifs.
- Modèles de fondation **gelés** : pas d'adaptation au domaine radar (l'adaptation par LoRA, prévue en bonus, n'a pas été faite).
- Le test de biais de fond dépend de la qualité des masques SAM, imparfaits sur le radar (voir plus haut).
- Protocole SOC classique (17° / 15°, mêmes véhicules) : l'écart entre entraînement et test est faible, ce qui favorise un CNN entraîné sur le domaine.

## Sources et code repris

| Source | Utilisation | Modifications |
| --- | --- | --- |
| [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), [Hugging Face DINOv2](https://huggingface.co/docs/transformers/model_doc/dinov2) | Modèle pré-entraîné `dinov2-small` | Utilisé gelé : token [CLS] (classification), tokens des patchs (ACP) |
| [openai/CLIP](https://github.com/openai/CLIP), [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip), [Hugging Face CLIP](https://huggingface.co/docs/transformers/model_doc/clip) | Modèle `clip-vit-base-patch32` | Prompts adaptés au radar, linear probe, k-NN |
| [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | SAM `vit_b` et son checkpoint | Point au centre des vignettes MSTAR, filtrage des masques d'aire aberrante |
| [Gradio](https://www.gradio.app/) | Interface de la démo | — |
| Notre BE MSTAR (Aubert, Richer) | Architecture et réglages du CNN de référence | Recodé de Keras en PyTorch ; recadrage au lieu du redimensionnement |

Articles : SimCLR (Chen et al., 2020), CLIP (Radford et al., 2021), SAM (Kirillov et al., 2023), DINOv2 (Oquab et al., 2023), DINOv3 (Siméoni et al., 2025), LoRA (Hu et al., 2021).

**Usage de l'IA générative** : une partie du code (`src/`, organisation du dépôt) et de la documentation a été écrite avec l'aide de Claude (Anthropic), puis relue, testée et complétée par le binôme. Mentionné dans la présentation, comme l'exigent les consignes.
