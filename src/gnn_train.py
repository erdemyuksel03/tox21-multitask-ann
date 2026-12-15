"""GNN egitim dongusu ve mevcut bolme dosyalarini okuyan yardimcilar.

Adil kiyas icin kritik: bolmeler YENIDEN URETILMEZ, splits/ altindaki mevcut
CSV dosyalarindan okunur. Boylece GNN, MLP'ler ve klasik modellerle tam olarak
ayni train/valid/test molekullerini gorur.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .models import compute_pos_weights, masked_bce_with_logits
from .gnn_model import build_gnn
from .train import mean_val_auc, set_seed


@dataclass
class GNNConfig:
    hidden: int = 128
    n_layers: int = 4
    dropout: float = 0.3
    lr: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 20
    weight_decay: float = 0.0
    pos_weight_cap: float = 10.0
    use_descriptors: bool = False


def load_existing_split(protocol: str, seed: int, n_expected: int,
                        split_dir: str = "splits") -> tuple[np.ndarray, ...]:
    """splits/split_<protocol>_seed<seed>.csv dosyasindan indeksleri okur.

    Dosyadaki satir sirasinin temiz veri setiyle ayni oldugu dogrulanir.
    """
    path = os.path.join(split_dir, f"split_{protocol}_seed{seed}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Bolme dosyasi yok: {path}. Once run_all.py calistirilmali."
        )
    df = pd.read_csv(path)
    if len(df) != n_expected:
        raise ValueError(
            f"{path}: {len(df)} satir, beklenen {n_expected}. "
            "Temiz veri seti ile bolme dosyasi uyusmuyor."
        )
    if not (df["index"].to_numpy() == np.arange(n_expected)).all():
        raise ValueError(f"{path}: 'index' sutunu 0..N-1 sirasinda degil.")
    s = df["split"].to_numpy()
    return (np.where(s == "train")[0], np.where(s == "valid")[0],
            np.where(s == "test")[0])


@torch.no_grad()
def _predict(model, loader) -> np.ndarray:
    model.eval()
    out = []
    for batch in loader:
        out.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.vstack(out)


def train_gnn(
    graphs: list,
    tr: np.ndarray,
    va: np.ndarray,
    eval_idx_list: list[np.ndarray],
    y: np.ndarray,
    mask: np.ndarray,
    cfg: GNNConfig,
    seed: int,
    verbose: bool = False,
) -> tuple[list[np.ndarray], dict]:
    """GNN'i egitir; eval_idx_list icindeki her indeks kumesi icin olasilik doner.

    Early stopping, MLP-B/C ile ayni olcute gore: ortalama validation ROC-AUC.
    """
    set_seed(seed)
    n_desc = int(graphs[0].desc.numel()) if cfg.use_descriptors else 0
    model = build_gnn(hidden=cfg.hidden, n_layers=cfg.n_layers,
                      dropout=cfg.dropout, n_descriptors=n_desc,
                      n_tasks=y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    pos_weight = torch.tensor(
        compute_pos_weights(y[tr], mask[tr], cap=cfg.pos_weight_cap)
    )

    train_graphs = [graphs[i] for i in tr]
    valid_graphs = [graphs[i] for i in va]
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_graphs, batch_size=cfg.batch_size,
                              shuffle=True, generator=g)
    valid_loader = DataLoader(valid_graphs, batch_size=256, shuffle=False)

    y_va, m_va = y[va], mask[va]
    history = {"train_loss": [], "valid_loss": [], "valid_auc": []}
    best_auc, best_state, best_epoch, bad = -np.inf, None, -1, 0

    for epoch in range(cfg.max_epochs):
        model.train()
        total, nb = 0.0, 0
        for batch in train_loader:
            opt.zero_grad()
            logits = model(batch)
            yb = batch.y.view(logits.shape)
            mb = batch.mask.view(logits.shape)
            loss = masked_bce_with_logits(logits, yb, mb, pos_weight)
            loss.backward()
            opt.step()
            total += float(loss)
            nb += 1
        train_loss = total / max(nb, 1)

        proba_va = _predict(model, valid_loader)
        with torch.no_grad():
            vl = masked_bce_with_logits(
                torch.tensor(np.log(np.clip(proba_va, 1e-7, 1 - 1e-7)
                                    / np.clip(1 - proba_va, 1e-7, 1))),
                torch.tensor(y_va), torch.tensor(m_va), pos_weight)
        auc = mean_val_auc(y_va, m_va, proba_va)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(float(vl))
        history["valid_auc"].append(auc)
        if verbose:
            print(f"    epoch {epoch+1:3d}  train {train_loss:.4f}  "
                  f"valid {float(vl):.4f}  AUC {auc:.4f}")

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
    history["n_parameters"] = model.n_parameters()

    outputs = []
    for idx in eval_idx_list:
        loader = DataLoader([graphs[i] for i in idx], batch_size=256, shuffle=False)
        outputs.append(_predict(model, loader))
    return outputs, history
