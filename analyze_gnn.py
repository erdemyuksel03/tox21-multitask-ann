"""GNN sonuclarinin mevcut modellerle karsilastirmali analizi.

Mevcut results/ dosyalarini OKUR, uzerine yazmaz. Yeni ciktilar:
    results/combined_summary.csv        tum modeller, tum protokoller
    results/combined_per_task.csv       gorev bazinda, tum modeller
    results/gnn_paired_diffs.csv        eslenmis fark testleri
    results/gnn_similarity_bands.csv    Tanimoto bandi analizi (GNN dahil)
    results/model_cost.csv              parametre sayisi ve egitim suresi
    figures/fig9_per_task_with_gnn.png
    figures/fig10_similarity_bands_with_gnn.png
    figures/fig11_cost_vs_benefit.png
    reports/tables_gnn.md
"""
from __future__ import annotations

import json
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
# Kategorik slotlar, sabit sirada (paletin dokumante edilmis sirasi)
SERIES = {
    "MLP-A": "#2a78d6", "MLP-B": "#eb6834", "RandomForest": "#1baf7a",
    "LogReg": "#eda100", "MLP-C": "#e87ba4", "GNN": "#008300",
    "GNN-B": "#6250d6", "Majority": "#52514e",
}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
os.makedirs("figures", exist_ok=True)
os.makedirs("reports", exist_ok=True)   # taze klonda reports/ yoktur

# ----------------------------------------------------------------------
# 1. Sonuclari birlestir
# ----------------------------------------------------------------------
old = pd.read_csv("results/per_task_results.csv")
new = pd.read_csv("results/gnn_per_task_results.csv")
comb = pd.concat([old, new], ignore_index=True)
comb.to_csv("results/combined_per_task.csv", index=False)

per_seed = (
    comb.groupby(["protocol", "split", "model", "seed"])
    .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
         f1=("f1", "mean"), precision=("precision", "mean"),
         recall=("recall", "mean"))
    .reset_index()
)
summary = (
    per_seed.groupby(["protocol", "split", "model"])
    .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
         pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
         f1_mean=("f1", "mean"), f1_std=("f1", "std"), n_seeds=("seed", "count"))
    .reset_index()
)
summary.to_csv("results/combined_summary.csv", index=False)

ORDER = ["Majority", "LogReg", "RandomForest", "MLP-A", "MLP-B", "MLP-C", "GNN", "GNN-B"]
ORDER = [m for m in ORDER if m in summary["model"].unique()]

print("=== ANA TABLO (test) ===")
t = summary[summary.split == "test"].copy()
for c in ["roc_auc", "pr_auc", "f1"]:
    t[c] = t[f"{c}_mean"].round(3).astype(str) + " ± " + t[f"{c}_std"].round(3).astype(str)
main_tbl = t.pivot(index="model", columns="protocol",
                   values=["roc_auc", "pr_auc", "f1"]).reindex(ORDER)
main_tbl.to_csv("results/table_main_with_gnn.csv")
print(main_tbl.to_string())

# ----------------------------------------------------------------------
# 2. Eslenmis fark testleri (scaffold test)
# ----------------------------------------------------------------------
print("\n=== ESLENMIS FARK (scaffold test, seed bazinda) ===")
sc = per_seed[(per_seed.split == "test") & (per_seed.protocol == "scaffold")]
rows = []
for metric in ["roc_auc", "pr_auc"]:
    piv = sc.pivot(index="seed", columns="model", values=metric)
    for a, b in [("GNN", "MLP-C"), ("GNN", "MLP-B"), ("GNN", "RandomForest"),
                 ("GNN", "MLP-A"), ("GNN-B", "GNN"), ("GNN-B", "MLP-C"),
                 ("GNN-B", "RandomForest")]:
        if a not in piv or b not in piv:
            continue
        d = piv[a] - piv[b]
        rows.append({
            "metric": metric, "karsilastirma": f"{a} − {b}",
            "mean_diff": round(d.mean(), 4), "std_diff": round(d.std(), 4),
            "ayni_yon_5_seed": bool((d > 0).all() or (d < 0).all()),
            "anlamli": bool(abs(d.mean()) > d.std() and ((d > 0).all() or (d < 0).all())),
        })
diffs = pd.DataFrame(rows)
diffs.to_csv("results/gnn_paired_diffs.csv", index=False)
print(diffs.to_string(index=False))

# ----------------------------------------------------------------------
# 3. Maliyet tablosu
# ----------------------------------------------------------------------
print("\n=== MALIYET ===")
gh = json.load(open("results/gnn_histories.json"))
gr = json.load(open("results/gnn_runtime.json"))
rt = json.load(open("results/runtime.json"))
rt.pop("TOTAL_sec", None)
gr.pop("TOTAL_sec", None)


def mean_time(d, name):
    v = [s for k, s in d.items() if k.endswith(f"/{name}")]
    return float(np.mean(v)) if v else np.nan


PARAMS = {  # MLP parametre sayilari mimariden hesaplanir
    "MLP-A": 12 * (2048 * 512 + 512 + 512 * 128 + 128 + 128 + 1),
    "MLP-B": 2048 * 1024 + 1024 + 1024 * 512 + 512 + 512 * 12 + 12,
    "MLP-C": 2054 * 1024 + 1024 + 1024 * 512 + 512 + 512 * 12 + 12,
}
gnn_params = {n: gh[k]["n_parameters"] for k in gh for n in [k.split("/")[-1]]}
cost_rows = []
for m in ORDER:
    if m in ("Majority",):
        continue
    secs = mean_time(gr, m) if m.startswith("GNN") else mean_time(rt, m)
    cost_rows.append({
        "model": m,
        "n_parameters": PARAMS.get(m, gnn_params.get(m, np.nan)),
        "mean_fit_sec_per_run": round(secs, 1) if not np.isnan(secs) else np.nan,
        "scaffold_test_roc_auc": round(
            summary[(summary.split == "test") & (summary.protocol == "scaffold")
                    & (summary.model == m)]["roc_auc_mean"].iloc[0], 4),
    })
cost = pd.DataFrame(cost_rows)
cost.to_csv("results/model_cost.csv", index=False)
print(cost.to_string(index=False))

# ----------------------------------------------------------------------
# 4. Tanimoto bandi analizi — GNN dahil
# ----------------------------------------------------------------------
print("\n=== TANIMOTO BANDI (scaffold, seed 0) ===")
tag = f"{C.FOCUS_PROTOCOL}_seed{C.FOCUS_SEED}"
df_clean = pd.read_csv("results/clean_dataset.csv")
z_old = np.load(f"results/predictions_{tag}.npz")
z_gnn = np.load(f"results/gnn_predictions_{tag}.npz")
tr_idx, te_idx = z_old["train_idx"], z_old["test_idx"]
assert (te_idx == z_gnn["test_idx"]).all(), "GNN ve MLP test indeksleri farkli!"
y_te, m_te = z_old["y_test"], z_old["mask_test"]

sim = max_tanimoto_to_reference(
    df_clean["canonical_smiles"].iloc[te_idx].tolist(),
    df_clean["canonical_smiles"].iloc[tr_idx].tolist(),
)
bins = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
labels = ["<0.3", "0.3–0.4", "0.4–0.5", "0.5–0.6", "0.6–0.7", ">0.7"]
bin_idx = np.digitize(sim, bins[1:-1])

BAND_MODELS = ["RandomForest", "MLP-B", "MLP-C", "GNN", "GNN-B"]


def pooled_auc(sel, proba):
    aucs, w = [], []
    for j in range(len(TASKS)):
        s = sel & (m_te[:, j] > 0)
        yt = y_te[s, j]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, proba[s, j]))
        w.append(s.sum())
    return float(np.average(aucs, weights=w)) if aucs else np.nan


band_rows = []
for b, lab in enumerate(labels):
    sel = bin_idx == b
    if not sel.any():
        continue
    row = {"similarity_bin": lab, "n_molecules": int(sel.sum())}
    for m in BAND_MODELS:
        src = z_gnn if m.startswith("GNN") else z_old
        row[f"auc_{m}"] = pooled_auc(sel, src[f"{m}_test"])
    band_rows.append(row)
bands = pd.DataFrame(band_rows)
bands.to_csv("results/gnn_similarity_bands.csv", index=False)
print(bands.round(3).to_string(index=False))

# ----------------------------------------------------------------------
# Sekil 9: gorev bazinda bar (GNN dahil)
# ----------------------------------------------------------------------
BAR_MODELS = [m for m in ["MLP-A", "MLP-B", "RandomForest", "MLP-C", "GNN", "GNN-B"]
              if m in comb["model"].unique()]
sct = comb[(comb.split == "test") & (comb.protocol == "scaffold")
           & (comb.model.isin(BAR_MODELS))]
g = sct.groupby(["task", "model"])["roc_auc"].agg(["mean", "std"]).reset_index()

fig, ax = plt.subplots(figsize=(12.5, 4.3))
nm = len(BAR_MODELS)
w = 0.86 / nm
xs = np.arange(len(TASKS))
for i, m in enumerate(BAR_MODELS):
    d = g[g.model == m].set_index("task").reindex(TASKS)
    ax.bar(xs + (i - (nm - 1) / 2) * w, d["mean"], w - 0.02, color=SERIES[m],
           label=m, yerr=d["std"], error_kw=dict(ecolor=INK2, lw=0.5, capsize=1))
ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
ax.set_xticks(xs); ax.set_xticklabels(TASKS, rotation=35, ha="right")
ax.set_ylabel("Test ROC-AUC"); ax.set_ylim(0.4, 1.0)
ax.set_title("Gorev bazinda test ROC-AUC — scaffold split, GNN dahil (5 seed ± std)")
ax.legend(ncol=nm, loc="upper left", fontsize=8)
ax.grid(axis="x", visible=False)
fig.savefig("figures/fig9_per_task_with_gnn.png"); plt.close(fig)
print("\nyazildi: figures/fig9_per_task_with_gnn.png")

# ----------------------------------------------------------------------
# Sekil 10: benzerlik bantlari (GNN dahil)
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.3))
xs = np.arange(len(bands))
nm = len(BAND_MODELS)
w = 0.84 / nm
for i, m in enumerate(BAND_MODELS):
    pos = xs + (i - (nm - 1) / 2) * w
    ax.bar(pos, bands[f"auc_{m}"], w - 0.02, color=SERIES[m], label=m)
    for x, v in zip(pos, bands[f"auc_{m}"]):
        ax.text(x, v + 0.006, f"{v:.2f}", ha="center", fontsize=5.5,
                color=INK, rotation=90)
ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
ax.set_xticks(xs)
ax.set_xticklabels([f"{l}\n(n={n})" for l, n in
                    zip(bands["similarity_bin"], bands["n_molecules"])], fontsize=8)
ax.set_xlabel("Train setine en yakin Tanimoto benzerligi")
ax.set_ylabel("Havuzlanmis ROC-AUC")
ax.set_ylim(0.4, 1.0)
ax.set_title("Yapisal yenilige gore ayrim gucu — GNN dahil\n(scaffold split, seed 0)")
ax.legend(ncol=3, fontsize=7.5)
ax.grid(axis="x", visible=False)
fig.savefig("figures/fig10_similarity_bands_with_gnn.png"); plt.close(fig)
print("yazildi: figures/fig10_similarity_bands_with_gnn.png")

# ----------------------------------------------------------------------
# Sekil 11: maliyet vs kazanc
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.4))
c2 = cost.dropna(subset=["mean_fit_sec_per_run"])
for _, r in c2.iterrows():
    ax.scatter(r["mean_fit_sec_per_run"], r["scaffold_test_roc_auc"], s=90,
               color=SERIES.get(r["model"], INK2), edgecolors=SURFACE, lw=1.5,
               zorder=3)
    # RF/LogReg icin "parametre sayisi" karsilastirilabilir bir kavram degil
    lbl = r["model"] if np.isnan(r["n_parameters"]) else \
        f"{r['model']}\n{int(r['n_parameters']):,} par."
    # Sagdaki noktalarin etiketi sola yazilir, yoksa eksen disina tasar
    right = r["mean_fit_sec_per_run"] >= c2["mean_fit_sec_per_run"].max() * 0.8
    ax.annotate(lbl, (r["mean_fit_sec_per_run"], r["scaffold_test_roc_auc"]),
                textcoords="offset points", xytext=(-9 if right else 9, -4),
                ha="right" if right else "left", fontsize=7, color=INK2)
ax.set_xscale("log")
ax.set_xlabel("Ortalama egitim suresi (saniye, log) — calisma basina")
ax.set_ylabel("Scaffold test ROC-AUC")
ax.set_title("Maliyet ve kazanc: egitim suresi vs performans")
ax.set_xlim(c2["mean_fit_sec_per_run"].min() * 0.5,
            c2["mean_fit_sec_per_run"].max() * 3.0)
fig.savefig("figures/fig11_cost_vs_benefit.png"); plt.close(fig)
print("yazildi: figures/fig11_cost_vs_benefit.png")

# ----------------------------------------------------------------------
# Markdown tablolari
# ----------------------------------------------------------------------
with open("reports/tables_gnn.md", "w", encoding="utf-8") as f:
    f.write("# GNN dahil sonuc tablolari\n\n")
    f.write("(Tum degerler results/ altindaki CSV'lerden uretildi.)\n\n")
    f.write("## Tablo 1 — Ana karsilastirma (test, 5 seed mean ± std)\n\n")
    f.write(main_tbl.to_markdown() + "\n\n")
    f.write("## Tablo 2 — Eslenmis fark testleri (scaffold test)\n\n")
    f.write(diffs.to_markdown(index=False) + "\n\n")
    f.write("## Tablo 3 — Maliyet\n\n")
    f.write(cost.to_markdown(index=False) + "\n\n")
    f.write("## Tablo 4 — Tanimoto benzerlik bantlari\n\n")
    f.write(bands.round(3).to_markdown(index=False) + "\n")
print("yazildi: reports/tables_gnn.md")
