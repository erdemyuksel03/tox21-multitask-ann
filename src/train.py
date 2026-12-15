"""Egitim dongulerı: MLP-A / MLP-B / MLP-C ve klasik modeller.

Ortak ayarlar: Adam (lr 1e-3), batch 128, en fazla `max_epochs` epoch,
ortalama validation ROC-AUC'ye gore early stopping (patience ile).
Olceklendirme ve sinif agirliklari SADECE train bolumunden hesaplanir.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .models import (
    build_logistic_regression,
    build_multi_task_mlp,
    build_random_forest,
    build_single_task_mlp,
    compute_pos_weights,
    masked_bce_with_logits,
)


@dataclass
class MLPConfig:
    hidden: tuple[int, ...] = (1024, 512)
    dropout: float = 0.3
    lr: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 10
    weight_decay: float = 0.0
    use_pos_weight: bool = True
    pos_weight_cap: float = 50.0
    history: dict = field(default_factory=dict)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Tek sinif iceren durumlarda NaN doner (ortalamada atlanir)."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def mean_val_auc(y: np.ndarray, mask: np.ndarray, proba: np.ndarray) -> float:
    aucs = []
    for j in range(y.shape[1]):
        m = mask[:, j] > 0
        aucs.append(_safe_auc(y[m, j], proba[m, j]))
    aucs = [a for a in aucs if not np.isnan(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def train_multitask_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    m_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    m_valid: np.ndarray,
    X_eval_list: list[np.ndarray],
    cfg: MLPConfig,
    seed: int,
) -> tuple[list[np.ndarray], dict]:
    """MLP-B / MLP-C egitir. X_eval_list icindeki her matris icin olasilik doner."""
    set_seed(seed)
    n_tasks = y_train.shape[1]
    model = build_multi_task_mlp(
        X_train.shape[1], n_tasks, dropout=cfg.dropout, hidden=cfg.hidden
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    pos_weight = None
    if cfg.use_pos_weight:
        pos_weight = torch.tensor(
            compute_pos_weights(y_train, m_train, cap=cfg.pos_weight_cap)
        )

    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    mtr = torch.tensor(m_train, dtype=torch.float32)
    Xva = torch.tensor(X_valid, dtype=torch.float32)
    yva_t = torch.tensor(y_valid, dtype=torch.float32)
    mva_t = torch.tensor(m_valid, dtype=torch.float32)

    loader = DataLoader(
        TensorDataset(Xtr, ytr, mtr),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    history = {"train_loss": [], "valid_loss": [], "valid_auc": []}
    best_auc, best_state, best_epoch, bad = -np.inf, None, -1, 0

    for epoch in range(cfg.max_epochs):
        model.train()
        total, nb = 0.0, 0
        for xb, yb, mb in loader:
            opt.zero_grad()
            loss = masked_bce_with_logits(model(xb), yb, mb, pos_weight)
            loss.backward()
            opt.step()
            total += float(loss)
            nb += 1
        train_loss = total / max(nb, 1)

        model.eval()
        with torch.no_grad():
            logits_va = model(Xva)
            valid_loss = float(
                masked_bce_with_logits(logits_va, yva_t, mva_t, pos_weight)
            )
            proba_va = torch.sigmoid(logits_va).numpy()
        auc = mean_val_auc(y_valid, m_valid, proba_va)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)
        history["valid_auc"].append(auc)

        if auc > best_auc:
            best_auc, best_epoch, bad = auc, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_valid_auc"] = best_auc

    outputs = []
    for Xe in X_eval_list:
        with torch.no_grad():
            outputs.append(
                torch.sigmoid(model(torch.tensor(Xe, dtype=torch.float32))).numpy()
            )
    return outputs, history


def train_singletask_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    m_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    m_valid: np.ndarray,
    X_eval_list: list[np.ndarray],
    cfg: MLPConfig,
    seed: int,
) -> tuple[list[np.ndarray], dict]:
    """MLP-A: her gorev icin ayri ag; sadece o gorevde etiketli ornekler kullanilir."""
    n_tasks = y_train.shape[1]
    outs = [np.full((len(Xe), n_tasks), np.nan, dtype=np.float32) for Xe in X_eval_list]
    histories: dict = {}

    for j in range(n_tasks):
        set_seed(seed + 1000 * j)
        tr = m_train[:, j] > 0
        va = m_valid[:, j] > 0
        Xtr = torch.tensor(X_train[tr], dtype=torch.float32)
        ytr = torch.tensor(y_train[tr, j : j + 1], dtype=torch.float32)
        Xva = torch.tensor(X_valid[va], dtype=torch.float32)
        yva = torch.tensor(y_valid[va, j : j + 1], dtype=torch.float32)

        model = build_single_task_mlp(X_train.shape[1], dropout=cfg.dropout, hidden=cfg.hidden)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        pw = None
        if cfg.use_pos_weight:
            w = compute_pos_weights(
                y_train[tr][:, j : j + 1], m_train[tr][:, j : j + 1],
                cap=cfg.pos_weight_cap,
            )
            pw = torch.tensor(w)

        loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=cfg.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed + j),
        )
        hist = {"train_loss": [], "valid_loss": [], "valid_auc": []}
        best_auc, best_state, best_epoch, bad = -np.inf, None, -1, 0

        for epoch in range(cfg.max_epochs):
            model.train()
            total, nb = 0.0, 0
            for xb, yb in loader:
                opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(xb), yb, pos_weight=pw
                )
                loss.backward()
                opt.step()
                total += float(loss)
                nb += 1
            train_loss = total / max(nb, 1)

            model.eval()
            with torch.no_grad():
                logits_va = model(Xva)
                valid_loss = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        logits_va, yva, pos_weight=pw
                    )
                )
                p_va = torch.sigmoid(logits_va).numpy().ravel()
            auc = _safe_auc(y_valid[va, j], p_va)

            hist["train_loss"].append(train_loss)
            hist["valid_loss"].append(valid_loss)
            hist["valid_auc"].append(auc)

            score = -np.inf if np.isnan(auc) else auc
            if score > best_auc:
                best_auc, best_epoch, bad = score, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        hist["best_epoch"] = best_epoch
        hist["best_valid_auc"] = best_auc
        histories[j] = hist

        for k, Xe in enumerate(X_eval_list):
            with torch.no_grad():
                outs[k][:, j] = (
                    torch.sigmoid(model(torch.tensor(Xe, dtype=torch.float32)))
                    .numpy()
                    .ravel()
                )

    return outs, histories


def train_classical(
    kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    m_train: np.ndarray,
    X_eval_list: list[np.ndarray],
    seed: int,
    **kwargs,
) -> list[np.ndarray]:
    """Random Forest / Logistic Regression: her gorev icin ayri model."""
    n_tasks = y_train.shape[1]
    outs = [np.full((len(Xe), n_tasks), np.nan, dtype=np.float32) for Xe in X_eval_list]
    for j in range(n_tasks):
        tr = m_train[:, j] > 0
        Xtr, ytr = X_train[tr], y_train[tr, j]
        if len(np.unique(ytr)) < 2:
            continue
        if kind == "rf":
            clf = build_random_forest(seed, **kwargs)
        elif kind == "lr":
            clf = build_logistic_regression(seed, **kwargs)
        else:
            raise ValueError(kind)
        clf.fit(Xtr, ytr)
        for k, Xe in enumerate(X_eval_list):
            outs[k][:, j] = clf.predict_proba(Xe)[:, 1]
    return outs


def majority_baseline(
    y_train: np.ndarray, m_train: np.ndarray, X_eval_list: list[np.ndarray]
) -> list[np.ndarray]:
    """Cogunluk sinifi / sabit taban cizgi: her gorev icin train pozitif orani."""
    n_tasks = y_train.shape[1]
    rates = np.zeros(n_tasks, dtype=np.float32)
    for j in range(n_tasks):
        m = m_train[:, j] > 0
        rates[j] = float(y_train[m, j].mean()) if m.any() else 0.0
    return [np.tile(rates, (len(Xe), 1)) for Xe in X_eval_list]
