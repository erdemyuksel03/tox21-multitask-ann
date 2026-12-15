"""Tanimoto benzerlik bandi analizi — 5 seed uzerinde (tek seed gurultulu olabilir).

analyze_gnn.py bu analizi yalnizca seed 0 icin yapar. En zor bantta (<0.3) sadece
~150 molekul oldugundan tek seed sonucu gurultuludur; burada 5 seed'in tamami
calistirilip mean ± std verilir, boylece "GNN'in avantaji nerede?" sorusu
gurultuden ayirt edilebilir sekilde yanitlanir.

Cikti: results/gnn_similarity_bands_allseeds.csv
       figures/fig12_similarity_bands_allseeds.png
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config as C
from src.data import TASKS
from src.features import max_tanimoto_to_reference

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdbd6"
SERIES = {"RandomForest": "#1baf7a", "MLP-B": "#eb6834", "MLP-C": "#e87ba4",
          "GNN": "#008300", "GNN-B": "#6250d6"}
MODELS = ["RandomForest", "MLP-B", "MLP-C", "GNN", "GNN-B"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
os.makedirs("figures", exist_ok=True)

BINS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
LABELS = ["<0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", ">0.7"]

df = pd.read_csv("results/clean_dataset.csv")
smiles = df["canonical_smiles"].to_numpy()

rows = []
for seed in C.SEEDS:
    tag = f"scaffold_seed{seed}"
    z_old = np.load(f"results/predictions_{tag}.npz")
    z_gnn = np.load(f"results/gnn_predictions_{tag}.npz")
    tr_idx, te_idx = z_old["train_idx"], z_old["test_idx"]
    assert (te_idx == z_gnn["test_idx"]).all(), f"{tag}: test indeksleri farkli!"
    y_te, m_te = z_old["y_test"], z_old["mask_test"]

    print(f"seed {seed}: Tanimoto hesaplaniyor ({len(te_idx)}x{len(tr_idx)})...")
    sim = max_tanimoto_to_reference(smiles[te_idx].tolist(), smiles[tr_idx].tolist())
    bin_idx = np.digitize(sim, BINS[1:-1])

    for b, lab in enumerate(LABELS):
        sel = bin_idx == b
        if sel.sum() < 20:          # cok kucuk bantta AUC anlamsiz
            continue
        rec = {"seed": seed, "similarity_bin": lab, "n_molecules": int(sel.sum())}
        for m in MODELS:
            src = z_gnn if m.startswith("GNN") else z_old
            p = src[f"{m}_test"]
            aucs, w = [], []
            for j in range(len(TASKS)):
                s = sel & (m_te[:, j] > 0)
                yt = y_te[s, j]
                if len(np.unique(yt)) < 2:
                    continue
                aucs.append(roc_auc_score(yt, p[s, j]))
                w.append(s.sum())
            rec[m] = float(np.average(aucs, weights=w)) if aucs else np.nan
        rows.append(rec)

per_seed = pd.DataFrame(rows)
per_seed.to_csv("results/gnn_similarity_bands_allseeds.csv", index=False)

agg = per_seed.groupby("similarity_bin").agg(
    {**{m: ["mean", "std"] for m in MODELS}, "n_molecules": "mean"}
)
agg = agg.reindex([l for l in LABELS if l in agg.index])
print("\n=== BANT BAZINDA ROC-AUC (5 seed mean ± std) ===")
show = pd.DataFrame({
    "n_mol_ort": agg[("n_molecules", "mean")].round(0).astype(int),
    **{m: agg[(m, "mean")].round(3).astype(str) + " ± "
       + agg[(m, "std")].round(3).astype(str) for m in MODELS},
})
print(show.to_string())

# GNN'in avantaji nerede yogunlasiyor? Bant bazinda eslenmis farklar
print("\n=== Bant bazinda eslenmis fark (GNN-B − MLP-C), 5 seed ===")
diff_rows = []
for lab in agg.index:
    sub = per_seed[per_seed.similarity_bin == lab]
    for a, b in [("GNN-B", "MLP-C"), ("GNN", "MLP-C"), ("GNN-B", "RandomForest")]:
        d = (sub[a] - sub[b]).dropna()
        if len(d) < 3:
            continue
        diff_rows.append({
            "similarity_bin": lab, "karsilastirma": f"{a} − {b}",
            "mean_diff": round(d.mean(), 4), "std_diff": round(d.std(), 4),
            "ayni_yon": bool((d > 0).all() or (d < 0).all()),
            "anlamli": bool(abs(d.mean()) > d.std() and ((d > 0).all() or (d < 0).all())),
        })
dd = pd.DataFrame(diff_rows)
dd.to_csv("results/gnn_band_paired_diffs.csv", index=False)
print(dd.to_string(index=False))

# --- sekil ---
fig, ax = plt.subplots(figsize=(9, 4.4))
xs = np.arange(len(agg))
nm = len(MODELS)
w = 0.84 / nm
for i, m in enumerate(MODELS):
    pos = xs + (i - (nm - 1) / 2) * w
    ax.bar(pos, agg[(m, "mean")], w - 0.02, color=SERIES[m], label=m,
           yerr=agg[(m, "std")], error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.5))
    for x, v in zip(pos, agg[(m, "mean")]):
        ax.text(x, v + 0.008, f"{v:.2f}", ha="center", fontsize=5.5,
                color=INK, rotation=90)
ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
ax.set_xticks(xs)
ax.set_xticklabels([f"{l}\n(~{int(n)} mol.)" for l, n in
                    zip(agg.index, agg[("n_molecules", "mean")])], fontsize=8)
ax.set_xlabel("Train setine en yakin Tanimoto benzerligi")
ax.set_ylabel("Havuzlanmis ROC-AUC")
ax.set_ylim(0.4, 1.0)
ax.set_title("Yapisal yenilige gore ayrim gucu — 5 seed ortalamasi ± std\n"
             "(scaffold split)")
ax.legend(ncol=5, fontsize=7.5)
ax.grid(axis="x", visible=False)
fig.savefig("figures/fig12_similarity_bands_allseeds.png")
plt.close(fig)
print("\nyazildi: figures/fig12_similarity_bands_allseeds.png")
