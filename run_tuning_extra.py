"""Ek tarama: ilk turda grid kenarinda kalan iki hiperparametre.

run_tuning.py'de MLP-A icin en iyi weight_decay=1e-2 (test edilen en buyuk deger)
ve Logistic Regression icin en iyi C=0.01 (test edilen en kucuk deger) cikti.
Kenarda kalan bir secim, aralik yetersiz olabilir demektir; bu betik araligi
genisletir. Yine SADECE validation seti kullanilir.

Sonuclar mevcut results/tuning_mlp_a.csv ve results/tuning_logreg.csv
dosyalarina eklenir.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import label_matrix, load_tox21
from src.features import morgan_matrix
from src.splits import make_split
from src.train import MLPConfig, mean_val_auc, train_classical, train_singletask_mlp

SEED = C.FOCUS_SEED
df, _ = load_tox21()
X = morgan_matrix(df["canonical_smiles"].tolist()).astype(np.float32)
y, mask = label_matrix(df)
tr, va, te = make_split("scaffold", df, SEED)
Xtr, Xva = X[tr], X[va]
ytr, yva, mtr, mva = y[tr], y[va], mask[tr], mask[va]
print(f"train={len(tr)} valid={len(va)} (test kullanilmiyor)")

print("\n=== MLP-A, genisletilmis weight decay ===")
rows = []
for dropout, wd in [(0.3, 3e-2), (0.3, 1e-1), (0.5, 3e-2)]:
    cfg = MLPConfig(hidden=(512, 128), lr=C.LR, dropout=dropout, weight_decay=wd,
                    pos_weight_cap=50.0, max_epochs=150, patience=20)
    t = time.time()
    outs, _ = train_singletask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva], cfg, SEED)
    rows.append({"dropout": dropout, "weight_decay": wd,
                 "valid_auc": mean_val_auc(yva, mva, outs[0]),
                 "sec": round(time.time() - t, 1)})
    print("  ", rows[-1])
old = pd.read_csv("results/tuning_mlp_a.csv")
out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values(
    "valid_auc", ascending=False)
out.to_csv("results/tuning_mlp_a.csv", index=False)
print(out.to_string(index=False))

print("\n=== Logistic Regression, genisletilmis C ===")
rows = []
for c in [1e-4, 1e-3, 3e-3]:
    t = time.time()
    outs = train_classical("lr", Xtr, ytr, mtr, [Xva], SEED, C=c)
    rows.append({"C": c, "valid_auc": mean_val_auc(yva, mva, outs[0]),
                 "sec": round(time.time() - t, 1)})
    print("  ", rows[-1])
old = pd.read_csv("results/tuning_logreg.csv")
out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values(
    "valid_auc", ascending=False)
out.to_csv("results/tuning_logreg.csv", index=False)
print(out.to_string(index=False))

print("\nGuncellenmis en iyiler:")
a = pd.read_csv("results/tuning_mlp_a.csv").iloc[0]
l = pd.read_csv("results/tuning_logreg.csv").iloc[0]
print(f"MLP_A  = dropout={a['dropout']}, weight_decay={a['weight_decay']:g} "
      f"(val AUC {a['valid_auc']:.4f})")
print(f"LOGREG = C={l['C']:g} (val AUC {l['valid_auc']:.4f})")
