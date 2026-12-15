"""GNN hiperparametre ayari — SADECE validation seti (scaffold, seed 0).

Test seti bu betikte hic okunmaz. Arama iki asamalidir (CPU butcesi icin):
  Asama 1: mimari (katman sayisi x gizli boyut), duzenlilestirme sabit
  Asama 2: en iyi mimari uzerinde dropout x weight decay
  Asama 3: GNN-B (tanimlayici ekli) icin kisa dogrulama

Cikti: results/tuning_gnn.csv
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import label_matrix, load_tox21
from src.features import descriptor_matrix
from src.graph_data import build_graphs
from src.gnn_train import GNNConfig, load_existing_split, train_gnn

os.makedirs("results", exist_ok=True)
SEED = C.FOCUS_SEED
MAX_EPOCHS, PATIENCE = 120, 20

df, _ = load_tox21()
y, mask = label_matrix(df)
tr, va, te = load_existing_split("scaffold", SEED, len(df))
print(f"train={len(tr)} valid={len(va)} (test kullanilmiyor)")

print("Grafikler kuruluyor...")
graphs = build_graphs(df["canonical_smiles"].tolist(), y, mask)

rows = []


def run(tag, **kw):
    cfg = GNNConfig(max_epochs=MAX_EPOCHS, patience=PATIENCE, lr=C.LR, **kw)
    t = time.time()
    _, h = train_gnn(graphs, tr, va, [], y, mask, cfg, SEED)
    rec = {"stage": tag, "hidden": cfg.hidden, "n_layers": cfg.n_layers,
           "dropout": cfg.dropout, "weight_decay": cfg.weight_decay,
           "pos_weight_cap": cfg.pos_weight_cap,
           "use_descriptors": cfg.use_descriptors,
           "valid_auc": h["best_valid_auc"], "best_epoch": h["best_epoch"],
           "n_parameters": h["n_parameters"], "sec": round(time.time() - t, 1)}
    rows.append(rec)
    print(f"  {tag}: hidden={cfg.hidden} layers={cfg.n_layers} "
          f"dropout={cfg.dropout} wd={cfg.weight_decay:g} "
          f"-> val_auc={h['best_valid_auc']:.4f} (epoch {h['best_epoch']}, "
          f"{rec['sec']:.0f}s)")
    return rec


print("\n=== Asama 1: mimari ===")
for n_layers, hidden in itertools.product([3, 4], [64, 128]):
    run("arch", hidden=hidden, n_layers=n_layers, dropout=0.3, weight_decay=1e-4)

best_arch = max([r for r in rows if r["stage"] == "arch"], key=lambda r: r["valid_auc"])
print(f"En iyi mimari: hidden={best_arch['hidden']} layers={best_arch['n_layers']}")

print("\n=== Asama 2: duzenlilestirme ===")
for dropout, wd in itertools.product([0.3, 0.5], [1e-5, 1e-4, 1e-3]):
    if dropout == 0.3 and wd == 1e-4:
        continue  # Asama 1'de zaten calisti
    run("reg", hidden=best_arch["hidden"], n_layers=best_arch["n_layers"],
        dropout=dropout, weight_decay=wd)

cand = [r for r in rows if r["stage"] in ("arch", "reg")]
best = max(cand, key=lambda r: r["valid_auc"])
print(f"\nEn iyi GNN: hidden={best['hidden']} layers={best['n_layers']} "
      f"dropout={best['dropout']} wd={best['weight_decay']:g} "
      f"val_auc={best['valid_auc']:.4f}")

print("\n=== Asama 3: GNN-B (tanimlayici ekli) ===")
D = descriptor_matrix(df["canonical_smiles"].tolist())
mu, sd = D[tr].mean(0), D[tr].std(0) + 1e-8   # olcekleme SADECE train'den
graphs_desc = build_graphs(df["canonical_smiles"].tolist(), y, mask,
                           descriptors=((D - mu) / sd).astype(np.float32))
_graphs_backup = graphs
graphs = graphs_desc
for wd in [best["weight_decay"], 1e-3]:
    for dropout in sorted({best["dropout"], 0.5}):
        run("gnn_b", hidden=best["hidden"], n_layers=best["n_layers"],
            dropout=dropout, weight_decay=wd, use_descriptors=True)
graphs = _graphs_backup

out = pd.DataFrame(rows).sort_values("valid_auc", ascending=False)
out.to_csv("results/tuning_gnn.csv", index=False)
print("\n" + out.to_string(index=False))

best_b = max([r for r in rows if r["stage"] == "gnn_b"], key=lambda r: r["valid_auc"])
print("\n========== SECILEN DEGERLER (src/config.py'ye yaz) ==========")
print(f"GNN   = hidden={best['hidden']}, n_layers={best['n_layers']}, "
      f"dropout={best['dropout']}, weight_decay={best['weight_decay']:g} "
      f"(val AUC {best['valid_auc']:.4f}, {best['n_parameters']:,} parametre)")
print(f"GNN_B = hidden={best_b['hidden']}, n_layers={best_b['n_layers']}, "
      f"dropout={best_b['dropout']}, weight_decay={best_b['weight_decay']:g} "
      f"(val AUC {best_b['valid_auc']:.4f}, {best_b['n_parameters']:,} parametre)")
