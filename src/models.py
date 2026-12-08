"""Modèles de référence : CNN supervisés entraînés depuis zéro.

- BECNN     : le CNN de notre BE MSTAR (Keras), recodé à l'identique en PyTorch.
              C'est la baseline principale du projet.
- SimpleCNN : variante plus profonde (BatchNorm, pooling global), pour comparaison.
"""
import torch.nn as nn


class BECNN(nn.Module):
    """CNN du BE : 3 × [Conv 3x3 'same' + ReLU + MaxPool 2], Flatten, Dense 128, Dense n.

    Entrée (B, 1, 64, 64). Même nombre de paramètres que le modèle Keras du BE
    (1 142 666 pour 10 classes). Le softmax est dans la perte (CrossEntropyLoss).
    """

    def __init__(self, n_classes: int, in_channels: int = 1, img_size: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        side = img_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * side * side, 128), nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """4 blocs conv (doubles conv + BatchNorm), pooling global, couche linéaire.

    Entrée : (B, 1, H, W), H et W quelconques. Sortie : (B, n_classes) logits.
    """

    def __init__(self, n_classes: int, in_channels: int = 1,
                 widths=(32, 64, 128, 128), dropout: float = 0.3):
        super().__init__()
        layers, c = [], in_channels
        for w in widths:
            layers.append(conv_block(c, w))
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def count_parameters(model, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
