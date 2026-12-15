"""Asama 2 (devami): Hata analizi.

1. Test molekullerinin train setine en yakin Tanimoto benzerligi ile tahmin
   hatasi arasindaki iliski (sekil + binlenmis tablo).
2. En guvenli sekilde yanlis siniflanan molekuller: RDKit ile cizim.

Cikti: figures/fig7_similarity_vs_error.png
       figures/fig8_misclassified_molecules.png
       results/similarity_vs_error.csv
       results/worst_errors.csv
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from sklearn.metrics import roc_auc_score

from src import config as C
from src.data import TASKS
from src.features import max_tanimoto_to_reference

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdbd6"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
os.makedirs("figures", exist_ok=True)

tag = f"{C.FOCUS_PROTOCOL}_seed{C.FOCUS_SEED}"
df = pd.read_csv("results/clean_dataset.csv")
npz = np.load(f"results/predictions_{tag}.npz", allow_pickle=True)
tr_idx, te_idx = npz["train_idx"], npz["test_idx"]
y_te, m_te = npz["y_test"], npz["mask_test"]

print(f"Tanimoto benzerlikleri hesaplaniyor ({len(te_idx)} test x {len(tr_idx)} train)...")
sim = max_tanimoto_to_reference(
    df["canonical_smiles"].iloc[te_idx].tolist(),
    df["canonical_smiles"].iloc[tr_idx].tolist(),
)

MODELS = ["MLP-A", "MLP-B", "RandomForest", "LogReg", "MLP-C"]
COLORS = {"MLP-A": "#2a78d6", "MLP-B": "#eb6834",
          "RandomForest": "#1baf7a", "LogReg": "#eda100", "MLP-C": "#e87ba4"}

# --- molekul basina ortalama absolut hata -------------------------------
err = {}
for m in MODELS:
    p = npz[f"{m}_test"]
    e = np.abs(p - y_te) * m_te
    err[m] = e.sum(1) / np.maximum(m_te.sum(1), 1)

# --- benzerlige gore binleme --------------------------------------------
bins = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
labels = ["<0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", ">0.7"]
bin_idx = np.digitize(sim, bins[1:-1])

def pooled_auc(sel: np.ndarray, model: str) -> float:
    """Bin icindeki molekuller uzerinde, gorevler havuzlanmis ROC-AUC.

    MAE kalibrasyondan etkilenir (sinif agirlikli modeller sistematik olarak
    yuksek olasilik uretir); bu yuzden ayrim gucunu ayrica olcuyoruz. Her gorev
    kendi icinde degerlendirilip etiketli ornek sayisina gore agirliklandirilir.
    """
    p = npz[f"{model}_test"]
    aucs, weights = [], []
    for j in range(len(TASKS)):
        m = sel & (m_te[:, j] > 0)
        yt = y_te[m, j]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, p[m, j]))
        weights.append(m.sum())
    if not aucs:
        return float("nan")
    return float(np.average(aucs, weights=weights))


rows = []
for b, lab in enumerate(labels):
    sel = bin_idx == b
    if not sel.any():
        continue
    row = {"similarity_bin": lab, "n_molecules": int(sel.sum()),
           "mean_max_tanimoto": float(sim[sel].mean())}
    for m in MODELS:
        row[f"mae_{m}"] = float(err[m][sel].mean())
    for m in MODELS:
        row[f"auc_{m}"] = pooled_auc(sel, m)
    rows.append(row)
bin_df = pd.DataFrame(rows)
bin_df.to_csv("results/similarity_vs_error.csv", index=False)
print(bin_df.to_string(index=False))

fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.0))
xs = np.arange(len(bin_df))
n_m = len(MODELS)
w = 0.82 / n_m

for i, m in enumerate(MODELS):
    pos = xs + (i - (n_m - 1) / 2) * w
    ax0.bar(pos, bin_df[f"auc_{m}"], w - 0.02, color=COLORS[m], label=m)
    for x, v in zip(pos, bin_df[f"auc_{m}"]):
        ax0.text(x, v + 0.006, f"{v:.2f}", ha="center", fontsize=5.5, color=INK,
                 rotation=90)
ax0.axhline(0.5, color=INK2, lw=0.8, ls="--")
ax0.set_xticks(xs)
ax0.set_xticklabels([f"{l}\n(n={n})" for l, n in
                     zip(bin_df["similarity_bin"], bin_df["n_molecules"])], fontsize=7.5)
ax0.set_xlabel("Train setine en yakin Tanimoto benzerligi")
ax0.set_ylabel("Havuzlanmis ROC-AUC")
ax0.set_ylim(0.4, 1.0)
ax0.set_title("Ayrim gucu, benzerlige gore")
ax0.legend(ncol=2, fontsize=7)
ax0.grid(axis="x", visible=False)

for i, m in enumerate(MODELS):
    pos = xs + (i - (n_m - 1) / 2) * w
    ax1.bar(pos, bin_df[f"mae_{m}"], w - 0.02, color=COLORS[m], label=m)
    for x, v in zip(pos, bin_df[f"mae_{m}"]):
        ax1.text(x, v + 0.004, f"{v:.2f}", ha="center", fontsize=5.5, color=INK,
                 rotation=90)
ax1.set_xticks(xs)
ax1.set_xticklabels([f"{l}\n(n={n})" for l, n in
                     zip(bin_df["similarity_bin"], bin_df["n_molecules"])], fontsize=7.5)
ax1.set_xlabel("Train setine en yakin Tanimoto benzerligi")
ax1.set_ylabel("Ortalama absolut hata")
ax1.set_title("Ortalama absolut hata (kalibrasyona duyarli)")
# Aciklama soldaki panelde; burada tekrarlamak barlarla cakisiyor
ax1.grid(axis="x", visible=False)

m0 = "MLP-C"
r = np.corrcoef(sim, err[m0])[0, 1]
ax2.scatter(sim, err[m0], s=9, alpha=0.35, color="#2a78d6",
            edgecolors="none")
z = np.polyfit(sim, err[m0], 1)
xx = np.linspace(sim.min(), sim.max(), 50)
ax2.plot(xx, np.polyval(z, xx), color="#eb6834", lw=2,
         label=f"dogrusal uyum (r = {r:.2f})")
ax2.set_xlabel("Train setine en yakin Tanimoto benzerligi")
ax2.set_ylabel(f"{m0} ortalama absolut hata")
ax2.set_title(f"{m0}: molekul bazinda hata vs benzerlik")
ax2.legend(fontsize=7.5)
fig.suptitle(f"Hata analizi — {C.FOCUS_PROTOCOL} split, seed {C.FOCUS_SEED}", fontsize=10)
fig.tight_layout()
fig.savefig("figures/fig7_similarity_vs_error.png")
plt.close(fig)
print("yazildi: figures/fig7_similarity_vs_error.png")

# --- en kotu hatalar: yuksek guvenle yanlis ----------------------------
task = C.FOCUS_TASKS[0]
j = TASKS.index(task)
sel = np.where(m_te[:, j] > 0)[0]
p = npz[f"{m0}_test"][sel, j]
yt = y_te[sel, j]
smi = df["canonical_smiles"].iloc[te_idx[sel]].to_numpy()
simsel = sim[sel]

worst = pd.DataFrame({
    "canonical_smiles": smi, "y_true": yt.astype(int), "p_pred": p,
    "max_tanimoto_to_train": simsel,
    "abs_error": np.abs(p - yt),
}).sort_values("abs_error", ascending=False)
worst["task"] = task
worst["model"] = m0
worst.head(50).to_csv("results/worst_errors.csv", index=False)

top = worst.head(8)
mols, legends = [], []
for _, row in top.iterrows():
    mol = Chem.MolFromSmiles(row["canonical_smiles"])
    if mol is None:
        continue
    mols.append(mol)
    kind = "yanlis negatif" if row["y_true"] == 1 else "yanlis pozitif"
    legends.append(f"{kind}\ngercek={int(row['y_true'])}  p={row['p_pred']:.2f}\n"
                   f"max Tanimoto={row['max_tanimoto_to_train']:.2f}")
img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 260),
                           legends=legends, returnPNG=False)
img.save("figures/fig8_misclassified_molecules.png", dpi=(300, 300))
print("yazildi: figures/fig8_misclassified_molecules.png")

fn = int(((worst["y_true"] == 1)).sum())
print(f"\n{task}: {len(worst)} etiketli test molekulu, {fn} pozitif.")
print("En kotu 8 hata results/worst_errors.csv (ilk 50) icinde.")
