"""Hiperparametre ayari: SADECE validation seti (scaffold, seed 0).

Test seti bu betikte hic okunmaz. Secilen degerler ekrana basilir ve
results/tuning_*.csv dosyalarina yazilir; src/config.py elle guncellenir
(boylece secimin izlenebilir bir kaydi kalir).
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.features import descriptor_matrix, morgan_matrix
from src.splits import make_split
from src.train import (
    MLPConfig,
    mean_val_auc,
    train_classical,
    train_multitask_mlp,
    train_singletask_mlp,
)

os.makedirs("results", exist_ok=True)
SEED = C.FOCUS_SEED

df, _ = load_tox21()
X = morgan_matrix(df["canonical_smiles"].tolist()).astype(np.float32)
y, mask = label_matrix(df)
tr, va, te = make_split("scaffold", df, SEED)
Xtr, Xva = X[tr], X[va]
ytr, yva, mtr, mva = y[tr], y[va], mask[tr], mask[va]
print(f"train={len(tr)} valid={len(va)} (test kullanilmiyor)")


def log(rows, path, sort_key="valid_auc"):
    out = pd.DataFrame(rows).sort_values(sort_key, ascending=False)
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    return out


# --- MLP-B ---------------------------------------------------------------
print("\n=== MLP-B taramasi ===")
rows = []
for dropout, wd, cap in itertools.product([0.3, 0.5], [1e-3, 3e-3, 1e-2], [10.0, 50.0]):
    cfg = MLPConfig(hidden=(1024, 512), lr=C.LR, dropout=dropout, weight_decay=wd,
                    pos_weight_cap=cap, max_epochs=C.MAX_EPOCHS, patience=C.PATIENCE)
    t = time.time()
    _, h = train_multitask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [], cfg, SEED)
    rows.append({"dropout": dropout, "weight_decay": wd, "pos_weight_cap": cap,
                 "valid_auc": h["best_valid_auc"], "best_epoch": h["best_epoch"],
                 "sec": round(time.time() - t, 1)})
    print(f"  {rows[-1]}")
best_b = log(rows, "results/tuning_mlp_b.csv").iloc[0]

# --- MLP-A ---------------------------------------------------------------
print("\n=== MLP-A taramasi ===")
rows = []
for dropout, wd in itertools.product([0.3, 0.5], [1e-3, 3e-3, 1e-2]):
    cfg = MLPConfig(hidden=(512, 128), lr=C.LR, dropout=dropout, weight_decay=wd,
                    pos_weight_cap=50.0, max_epochs=150, patience=20)
    t = time.time()
    outs, _ = train_singletask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva], cfg, SEED)
    rows.append({"dropout": dropout, "weight_decay": wd,
                 "valid_auc": mean_val_auc(yva, mva, outs[0]),
                 "sec": round(time.time() - t, 1)})
    print(f"  {rows[-1]}")
best_a = log(rows, "results/tuning_mlp_a.csv").iloc[0]

# --- MLP-C (parmak izi + standardize tanimlayicilar) --------------------
print("\n=== MLP-C taramasi ===")
D = descriptor_matrix(df["canonical_smiles"].tolist())
mu, sd = D[tr].mean(0), D[tr].std(0) + 1e-8   # olcekleme sadece train'den
Dz = (D - mu) / sd
XD = np.hstack([X, Dz]).astype(np.float32)
XDtr, XDva = XD[tr], XD[va]
rows = []
for dropout, wd, cap in itertools.product([0.3, 0.5], [1e-3, 3e-3], [10.0, 50.0]):
    cfg = MLPConfig(hidden=(1024, 512), lr=C.LR, dropout=dropout, weight_decay=wd,
                    pos_weight_cap=cap, max_epochs=C.MAX_EPOCHS, patience=C.PATIENCE)
    t = time.time()
    _, h = train_multitask_mlp(XDtr, ytr, mtr, XDva, yva, mva, [], cfg, SEED)
    rows.append({"dropout": dropout, "weight_decay": wd, "pos_weight_cap": cap,
                 "valid_auc": h["best_valid_auc"], "best_epoch": h["best_epoch"],
                 "sec": round(time.time() - t, 1)})
    print(f"  {rows[-1]}")
best_c = log(rows, "results/tuning_mlp_c.csv").iloc[0]

# --- Random Forest -------------------------------------------------------
print("\n=== Random Forest taramasi (max_features) ===")
rows = []
for mf in ["sqrt", "log2", 0.1, 0.3]:
    t = time.time()
    outs = train_classical("rf", Xtr, ytr, mtr, [Xva], SEED, max_features=mf,
                           n_estimators=C.RF["n_estimators"])
    rows.append({"max_features": str(mf), "valid_auc": mean_val_auc(yva, mva, outs[0]),
                 "sec": round(time.time() - t, 1)})
    print(f"  {rows[-1]}")
best_rf = log(rows, "results/tuning_rf.csv").iloc[0]

# --- Logistic Regression -------------------------------------------------
print("\n=== Logistic Regression taramasi (C) ===")
rows = []
for c in [0.01, 0.1, 1.0, 10.0]:
    t = time.time()
    outs = train_classical("lr", Xtr, ytr, mtr, [Xva], SEED, C=c)
    rows.append({"C": c, "valid_auc": mean_val_auc(yva, mva, outs[0]),
                 "sec": round(time.time() - t, 1)})
    print(f"  {rows[-1]}")
best_lr = log(rows, "results/tuning_logreg.csv").iloc[0]

print("\n================ SECILEN DEGERLER (src/config.py'ye yaz) ================")
print(f"MLP_A  = dropout={best_a['dropout']}, weight_decay={best_a['weight_decay']:g}  "
      f"(val AUC {best_a['valid_auc']:.4f})")
print(f"MLP_B  = dropout={best_b['dropout']}, weight_decay={best_b['weight_decay']:g}, "
      f"pos_weight_cap={best_b['pos_weight_cap']:g}  (val AUC {best_b['valid_auc']:.4f})")
print(f"MLP_C  = dropout={best_c['dropout']}, weight_decay={best_c['weight_decay']:g}, "
      f"pos_weight_cap={best_c['pos_weight_cap']:g}  (val AUC {best_c['valid_auc']:.4f})")
print(f"RF     = max_features={best_rf['max_features']}  (val AUC {best_rf['valid_auc']:.4f})")
print(f"LOGREG = C={best_lr['C']}  (val AUC {best_lr['valid_auc']:.4f})")
