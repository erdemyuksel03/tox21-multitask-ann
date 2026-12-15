"""Model tanimlari: PyTorch MLP'ler ve klasik scikit-learn modelleri.

MLP-A (single-task) : her gorev icin ayri ag, (512, 128), ReLU, dropout 0.3,
                      1 sigmoid cikis, binary cross-entropy.
MLP-B (multi-task)  : ortak govde (1024, 512), ReLU, dropout 0.3, 12 sigmoid
                      cikis, maskeli BCE + gorev bazinda pozitif sinif agirligi.
MLP-C (opsiyonel)   : MLP-B + standardize RDKit tanimlayicilari (6 ek girdi).

Not: Aglarin son katmani logit uretir; sigmoid, kayip fonksiyonunun icinde
(BCEWithLogits) sayisal kararlilik icin uygulanir. Olasilik gerektiginde
`predict_proba` sigmoid'i acikca uygular.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


class MLP(nn.Module):
    """Tam bagli ag: girdi -> hidden katmanlar (ReLU + dropout) -> n_out logit."""

    def __init__(
        self,
        n_in: int,
        hidden: tuple[int, ...],
        n_out: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return torch.sigmoid(self.forward(x))


def build_single_task_mlp(n_in: int, dropout: float = 0.3, hidden=(512, 128)) -> MLP:
    return MLP(n_in, hidden, n_out=1, dropout=dropout)


def build_multi_task_mlp(
    n_in: int, n_tasks: int, dropout: float = 0.3, hidden=(1024, 512)
) -> MLP:
    return MLP(n_in, hidden, n_out=n_tasks, dropout=dropout)


# --- kayip fonksiyonlari ------------------------------------------------

def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eksik etiketleri maskeleyen BCE.

    logits/targets/mask: (batch, n_tasks). mask=0 olan girisler kayba katilmaz.
    pos_weight: (n_tasks,) gorev bazinda pozitif sinif agirligi.
    Normalizasyon maskedeki toplam gecerli etiket sayisina gore yapilir.
    """
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=pos_weight
    )
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom


def compute_pos_weights(y: np.ndarray, mask: np.ndarray, cap: float = 50.0) -> np.ndarray:
    """Gorev bazinda neg/pos orani (sadece train setinden hesaplanir).

    Tox21'de bazi gorevlerde pozitif orani %3'e kadar dusuyor; agirligi `cap`
    ile sinirlamak egitimi kararli tutar.
    """
    weights = np.ones(y.shape[1], dtype=np.float32)
    for j in range(y.shape[1]):
        m = mask[:, j] > 0
        pos = float((y[m, j] == 1).sum())
        neg = float((y[m, j] == 0).sum())
        if pos > 0:
            weights[j] = min(neg / pos, cap)
    return weights


# --- klasik modeller ----------------------------------------------------

def build_random_forest(seed: int, max_features="sqrt", n_estimators: int = 500):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )


def build_logistic_regression(seed: int, C: float = 1.0):
    return LogisticRegression(
        penalty="l2",
        C=C,
        class_weight="balanced",
        max_iter=2000,
        solver="liblinear",
        random_state=seed,
    )
