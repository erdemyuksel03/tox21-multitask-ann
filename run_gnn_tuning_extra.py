"""Ek GNN taramasi: ilk turda mimari gridin kenarinda kaldi.

run_gnn_tuning.py Asama 1'de en iyi mimari hidden=128, n_layers=4 cikti — yani
taranan araligin HER IKI boyutta da en ust ucu. Kenarda kalan bir secim araligin
yetersiz oldugunu gosterebilir, bu yuzden daha buyuk/derin varyantlari deniyoruz.
Yine SADECE validation seti (scaffold, seed 0) kullanilir.

Sonuclar results/tuning_gnn.csv dosyasina eklenir.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import label_matrix, load_tox21
from src.graph_data import build_graphs
from src.gnn_train import GNNConfig, load_existing_split, train_gnn

SEED = C.FOCUS_SEED
df, _ = load_tox21()
y, mask = label_matrix(df)
tr, va, te = load_existing_split("scaffold", SEED, len(df))
print(f"train={len(tr)} valid={len(va)} (test kullanilmiyor)")
graphs = build_graphs(df["canonical_smiles"].tolist(), y, mask)

old = pd.read_csv("results/tuning_gnn.csv")
best_reg = old[old.stage.isin(["arch", "reg"])].sort_values(
    "valid_auc", ascending=False).iloc[0]
dropout = float(best_reg["dropout"])
wd = float(best_reg["weight_decay"])
print(f"Mevcut en iyi: hidden={int(best_reg['hidden'])} "
      f"layers={int(best_reg['n_layers'])} dropout={dropout} wd={wd:g} "
      f"val_auc={best_reg['valid_auc']:.4f}")
print(f"Genisletilmis mimariler dropout={dropout}, wd={wd:g} ile deneniyor.\n")

rows = []
for hidden, n_layers in [(256, 4), (128, 5), (256, 5), (192, 4)]:
    cfg = GNNConfig(hidden=hidden, n_layers=n_layers, dropout=dropout,
                    weight_decay=wd, lr=C.LR, max_epochs=C.GNN_MAX_EPOCHS,
                    patience=C.GNN_PATIENCE)
    t = time.time()
    _, h = train_gnn(graphs, tr, va, [], y, mask, cfg, SEED)
    rows.append({"stage": "arch_extra", "hidden": hidden, "n_layers": n_layers,
                 "dropout": dropout, "weight_decay": wd,
                 "pos_weight_cap": cfg.pos_weight_cap, "use_descriptors": False,
                 "valid_auc": h["best_valid_auc"], "best_epoch": h["best_epoch"],
                 "n_parameters": h["n_parameters"], "sec": round(time.time() - t, 1)})
    print(f"  hidden={hidden} layers={n_layers} -> val_auc={h['best_valid_auc']:.4f} "
          f"(epoch {h['best_epoch']}, {rows[-1]['n_parameters']:,} par., "
          f"{rows[-1]['sec']:.0f}s)")

out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values(
    "valid_auc", ascending=False)
out.to_csv("results/tuning_gnn.csv", index=False)
print("\n" + out.head(10).to_string(index=False))

plain = out[~out.use_descriptors.astype(bool)].iloc[0]
desc = out[out.use_descriptors.astype(bool)]
print("\n========== GUNCEL EN IYILER ==========")
print(f"GNN   = hidden={int(plain['hidden'])}, n_layers={int(plain['n_layers'])}, "
      f"dropout={plain['dropout']}, weight_decay={plain['weight_decay']:g} "
      f"(val AUC {plain['valid_auc']:.4f})")
if len(desc):
    d = desc.iloc[0]
    print(f"GNN_B = hidden={int(d['hidden'])}, n_layers={int(d['n_layers'])}, "
          f"dropout={d['dropout']}, weight_decay={d['weight_decay']:g} "
          f"(val AUC {d['valid_auc']:.4f})")
