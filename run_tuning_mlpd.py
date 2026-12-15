"""MLP-D hiperparametre ayari: SADECE validation (scaffold protokolu, seed 0).

MLP-D = TEK-GOREVLI ag + 6 RDKit tanimlayicisi. Deney tasarimindaki bos hucre.
Test seti bu betikte HIC okunmaz.

Adalet notu: MLP-D, MLP-A ile ayni mimariyi (512,128) ve ayni egitim butcesini
kullanir; aranan tek sey duzenlileştirme (dropout, weight decay). Boylece
MLP-C − MLP-D farki "paylasim etkisi", MLP-D − MLP-A farki "tanimlayici etkisi"
olarak okunabilir; mimari fark karismaz.

Cikti: results/tuning_mlp_d.csv
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import label_matrix, load_tox21
from src.features import descriptor_matrix, morgan_matrix
from src.splits import make_split
from src.train import MLPConfig, mean_val_auc, train_singletask_mlp

os.makedirs("results", exist_ok=True)
SEED = C.FOCUS_SEED

df, _ = load_tox21()
smiles = df["canonical_smiles"].tolist()
X = morgan_matrix(smiles).astype(np.float32)
D_raw = descriptor_matrix(smiles)
y, mask = label_matrix(df)

tr, va, te = make_split("scaffold", df, SEED)
del te   # TEST SETI KULLANILMAZ
print(f"train={len(tr)} valid={len(va)} (test kullanilmiyor)")

# Olcekleme SADECE train'den
mu, sd = D_raw[tr].mean(0), D_raw[tr].std(0) + 1e-8
XD = np.hstack([X, (D_raw - mu) / sd]).astype(np.float32)
XDtr, XDva = XD[tr], XD[va]
ytr, yva, mtr, mva = y[tr], y[va], mask[tr], mask[va]
print(f"MLP-D girdi boyutu: {XD.shape[1]} (2048 parmak izi + 6 tanimlayici)")

rows = []
# MLP-A'nin tarandigi araligin aynisi (karsilastirilabilirlik icin), pos_weight_cap dahil
for dropout, wd, cap in itertools.product([0.3, 0.5], [3e-3, 1e-2, 3e-2], [50.0]):
    cfg = MLPConfig(
        hidden=(512, 128), lr=C.LR, dropout=dropout, weight_decay=wd,
        pos_weight_cap=cap, batch_size=C.BATCH_SIZE,
        max_epochs=C.SINGLETASK_MAX_EPOCHS, patience=C.SINGLETASK_PATIENCE,
    )
    t = time.time()
    outs, _ = train_singletask_mlp(XDtr, ytr, mtr, XDva, yva, mva, [XDva], cfg, SEED)
    auc = mean_val_auc(yva, mva, outs[0])
    rows.append({"dropout": dropout, "weight_decay": wd, "pos_weight_cap": cap,
                 "valid_auc": auc, "sec": round(time.time() - t, 1)})
    print(f"  dropout={dropout} wd={wd:g} cap={cap:g} -> valid ROC-AUC {auc:.4f} "
          f"({rows[-1]['sec']}s)")

out = pd.DataFrame(rows).sort_values("valid_auc", ascending=False)
out.to_csv("results/tuning_mlp_d.csv", index=False)
print("\n" + out.to_string(index=False))
best = out.iloc[0]
print("\n=== src/config.py'ye yazilacak ===")
print(f'MLP_D = {{"hidden": (512, 128), "dropout": {best["dropout"]}, '
      f'"weight_decay": {best["weight_decay"]:g}, '
      f'"pos_weight_cap": {best["pos_weight_cap"]:g}}}   # {best["valid_auc"]:.4f}')
