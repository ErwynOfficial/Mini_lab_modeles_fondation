# Mini-lab : modèles de fondation en vision

Ce projet sert à tester et comparer **DINOv2/DINOv3**, **SAM** et **CLIP** sur des images. Un modèle de fondation est pré-entraîné sur beaucoup de données et peut être réutilisé pour plusieurs tâches, souvent avec peu ou pas d'entraînement supplémentaire.

## Environnement (Windows / PowerShell)

L'environnement `.venv` a été créé avec Python 3.13.3. Pour l'activer :

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Installez d'abord **PyTorch et TorchVision** en choisissant la configuration adaptée à votre machine (CPU ou CUDA) sur [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Puis :

```powershell
python -m pip install transformers pillow
python -m pip install git+https://github.com/facebookresearch/segment-anything.git
```

`opencv-python`, `matplotlib` et `jupyter` sont utiles pour visualiser les images, masques et résultats dans des notebooks :

```powershell
python -m pip install opencv-python matplotlib jupyter
```

## Modèles et bibliothèques

| Modèle | Bibliothèque conseillée | Idée et usages |
|---|---|---|
| **DINOv2** | `transformers` (Hugging Face) ou PyTorch Hub | Vision auto-supervisée : le modèle apprend des représentations visuelles à partir d'images sans étiquettes humaines. Utile pour extraire des caractéristiques, comparer des régions, faire de la recherche d'images ou initialiser une tâche. Exemple de modèle HF : `facebook/dinov2-base`. |
| **DINOv3** | `transformers` (version 4.56.0 ou ultérieure) ou dépôt PyTorch officiel | Nouvelle génération de DINO, conçue pour produire des caractéristiques visuelles riches, y compris au niveau des patches. Pratique pour similarité, localisation et transfert vers d'autres tâches. Les poids officiels peuvent nécessiter une demande d'accès et l'acceptation de conditions. |
| **SAM (SAM 1)** | Paquet officiel `segment-anything` de Meta, avec PyTorch | Segmentation guidée par des points ou une boîte : le modèle renvoie le masque de l'objet demandé; il peut aussi proposer des masques automatiquement. Il faut télécharger un checkpoint séparément. SAM 1 vise les images; **SAM 2** est une variante distincte qui prend aussi en charge la vidéo. |
| **CLIP** | `transformers` (Hugging Face) | Encode images et textes dans un espace commun pour comparer leur similarité. Permet notamment la classification « zéro-shot » à partir de descriptions textuelles et la recherche texte-image. Contrairement à DINO, son apprentissage repose sur des paires image-texte : il est donc plutôt faiblement supervisé que strictement auto-supervisé. |

## Démarrage rapide

Avec `transformers`, DINOv2, DINOv3 et CLIP se chargent généralement via `AutoImageProcessor` et `AutoModel` (ou `pipeline`). Par exemple, un identifiant courant pour DINOv3 est `facebook/dinov3-convnext-tiny-pretrain-lvd1689m`; les poids peuvent être volumineux et l'accès dépend des conditions du modèle.

Pour SAM 1, récupérer le checkpoint correspondant à l'architecture choisie depuis le [dépôt officiel](https://github.com/facebookresearch/segment-anything#model-checkpoints), puis le charger avec `sam_model_registry` et `SamPredictor` (ou `SamAutomaticMaskGenerator`). Vérifier les licences et conditions d'utilisation des poids avant un usage autre qu'expérimental.

**À retenir :** DINO apprend des représentations, CLIP aligne images et langage, SAM produit des masques sur instruction. Ce sont des modèles de fondation, mais leur objectif et leur supervision diffèrent.
