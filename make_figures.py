"""Asama 2: Analiz tablolari ve sekiller (figures/*.png, 300 dpi).

Girdi : results/ altindaki CSV/NPZ/JSON dosyalari (run_all.py uretir)
Cikti : figures/*.png ve results/table_*.csv + reports/tables.md

Renk: sabit siralı kategorik palet (slot 1-4), degerler dogrudan etiketlenir
(acik yuzeyde kontrast WARN'i olan slotlar icin gorunur etiket zorunlulugu).
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config as C
from src.data import TASKS

# --- stil ---------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dcdbd6"
# Kategorik slotlar, sabit sirada (asla donduruImez)
SERIES = {
    "MLP-A": "#2a78d6",
    "MLP-B": "#eb6834",
    "RandomForest": "#1baf7a",
    "LogReg": "#eda100",
    "MLP-C": "#e87ba4",
    "Majority": "#52514e",
}
# Sira paletin sabit slot sirasiyla ayni tutulur (bitisik cift gecerliligi icin)
MAIN_MODELS = ["MLP-A", "MLP-B", "RandomForest", "LogReg", "MLP-C"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

os.makedirs("figures", exist_ok=True)
os.makedirs("reports", exist_ok=True)   # taze klonda reports/ yoktur
res = pd.read_csv("results/per_task_results.csv")
summary = pd.read_csv("results/summary_by_model.csv")
stats = pd.read_csv("results/task_stats.csv")
test = res[res["split"] == "test"]


def save(fig, name):
    path = f"figures/{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("  yazildi:", path)


# ======================================================================
# Tablo 1: ana karsilastirma (model x protokol, mean +- std)
# ======================================================================
print("Tablolar...")
t1 = summary[summary["split"] == "test"].copy()
t1["ROC-AUC"] = t1.apply(lambda r: f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f}", axis=1)
t1["PR-AUC"] = t1.apply(lambda r: f"{r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f}", axis=1)
t1["F1"] = t1.apply(lambda r: f"{r['f1_mean']:.3f} ± {r['f1_std']:.3f}", axis=1)
table1 = t1.pivot(index="model", columns="protocol", values=["ROC-AUC", "PR-AUC", "F1"])
table1.to_csv("results/table_main_comparison.csv")

# Tablo 2: gorev bazinda ROC-AUC (scaffold test)
t2 = (
    test[test["protocol"] == "scaffold"]
    .groupby(["task", "model"])["roc_auc"]
    .agg(["mean", "std"])
    .reset_index()
)
t2["val"] = t2.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
table2 = t2.pivot(index="task", columns="model", values="val")
table2.to_csv("results/table_per_task_scaffold.csv")

with open("reports/tables.md", "w", encoding="utf-8") as f:
    f.write("# Sonuc tablolari\n\n(Tum degerler results/ altindaki CSV'lerden uretildi.)\n\n")
    f.write("## Tablo 1 — Ana karsilastirma (test seti, 5 seed mean ± std)\n\n")
    f.write(table1.to_markdown() + "\n\n")
    f.write("## Tablo 2 — Gorev bazinda ROC-AUC (scaffold split, test)\n\n")
    f.write(table2.to_markdown() + "\n")

# ======================================================================
# Sekil 1: gorev bazinda ROC-AUC bar grafigi (scaffold)
# ======================================================================
print("Sekiller...")
sc = (
    test[(test["protocol"] == "scaffold") & (test["model"].isin(MAIN_MODELS))]
    .groupby(["task", "model"])["roc_auc"].agg(["mean", "std"]).reset_index()
)
fig, ax = plt.subplots(figsize=(11.5, 4.2))
n_m = len(MAIN_MODELS)
w = 0.84 / n_m
xs = np.arange(len(TASKS))
for i, m in enumerate(MAIN_MODELS):
    d = sc[sc["model"] == m].set_index("task").reindex(TASKS)
    pos = xs + (i - (n_m - 1) / 2) * w
    ax.bar(pos, d["mean"], width=w - 0.025, color=SERIES[m], label=m,
           yerr=d["std"], error_kw=dict(ecolor=INK2, lw=0.6, capsize=1.2))
ax.axhline(0.5, color=INK2, lw=0.8, ls="--")
ax.text(len(TASKS) - 0.4, 0.505, "rastgele (0.5)", color=INK2, fontsize=7, ha="right")
ax.set_xticks(xs)
ax.set_xticklabels(TASKS, rotation=35, ha="right")
ax.set_ylabel("Test ROC-AUC")
ax.set_ylim(0.4, 1.0)
ax.set_title("Gorev bazinda test ROC-AUC — scaffold split (5 seed ortalamasi ± std)")
ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.0))
ax.grid(axis="x", visible=False)
save(fig, "fig1_per_task_roc_auc_scaffold")

# ======================================================================
# Sekil 2: random vs scaffold iyimserlik acigi
# ======================================================================
piv = (
    summary[summary["split"] == "test"]
    .pivot(index="model", columns="protocol", values="roc_auc_mean")
)
pstd = (
    summary[summary["split"] == "test"]
    .pivot(index="model", columns="protocol", values="roc_auc_std")
)
order = [m for m in ["Majority", "LogReg", "RandomForest", "MLP-A", "MLP-B", "MLP-C"]
         if m in piv.index]
gap = (piv.loc[order, "random"] - piv.loc[order, "scaffold"])
gstd = np.sqrt(pstd.loc[order, "random"] ** 2 + pstd.loc[order, "scaffold"] ** 2)

fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 3.8))
w = 0.36
xs = np.arange(len(order))
axa.bar(xs - w / 2, piv.loc[order, "scaffold"], w - 0.02, color="#2a78d6", label="scaffold")
axa.bar(xs + w / 2, piv.loc[order, "random"], w - 0.02, color="#eb6834", label="random")
for x, v in zip(xs - w / 2, piv.loc[order, "scaffold"]):
    axa.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=6.5, color=INK)
for x, v in zip(xs + w / 2, piv.loc[order, "random"]):
    axa.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=6.5, color=INK)
axa.set_xticks(xs); axa.set_xticklabels(order, rotation=25, ha="right")
axa.set_ylabel("Ortalama test ROC-AUC"); axa.set_ylim(0.45, 0.95)
axa.set_title("Protokole gore performans"); axa.legend(ncol=2)
axa.grid(axis="x", visible=False)

axb.bar(xs, gap, 0.55, color="#1baf7a", yerr=gstd,
        error_kw=dict(ecolor=INK2, lw=0.7, capsize=2))
for x, v in zip(xs, gap):
    axb.text(x, v + 0.004, f"{v:+.3f}", ha="center", fontsize=7, color=INK)
axb.axhline(0, color=INK2, lw=0.8)
axb.set_xticks(xs); axb.set_xticklabels(order, rotation=25, ha="right")
axb.set_ylabel("random − scaffold (ROC-AUC)")
axb.set_title("Iyimserlik acigi (hata cubugu: seed std'lerinin bilesimi)")
axb.grid(axis="x", visible=False)
save(fig, "fig2_optimism_gap")

# ======================================================================
# Sekil 3: multi-task kazanci vs pozitif ornek sayisi
# ======================================================================
sc_all = test[test["protocol"] == "scaffold"]
a = sc_all[sc_all["model"] == "MLP-A"].groupby("task")["roc_auc"].agg(["mean", "std"])
b = sc_all[sc_all["model"] == "MLP-B"].groupby("task")["roc_auc"].agg(["mean", "std"])
gain = (b["mean"] - a["mean"]).reindex(TASKS)
gain_std = np.sqrt(a["std"] ** 2 + b["std"] ** 2).reindex(TASKS)
npos = stats.set_index("task")["n_positive"].reindex(TASKS)

fig, ax = plt.subplots(figsize=(6.6, 4.4))
sig = np.abs(gain) > gain_std
ax.errorbar(npos[~sig], gain[~sig], yerr=gain_std[~sig], fmt="o", ms=7,
            color="#86b6ef", ecolor=GRID, mec=SURFACE, mew=1.5,
            lw=0, elinewidth=0.8, label="|kazanc| ≤ seed std (anlamli degil)")
ax.errorbar(npos[sig], gain[sig], yerr=gain_std[sig], fmt="o", ms=7,
            color="#2a78d6", ecolor=INK2, mec=SURFACE, mew=1.5,
            lw=0, elinewidth=0.8, label="|kazanc| > seed std")
ax.axhline(0, color=INK2, lw=0.9, ls="--")
# Etiketleri pozitif sayisina gore siralayip dort farkli konumda dondur:
# noktalar log eksende kumelendigi icin tek yonlu kaydirma cakisiyor.
_OFFSETS = [(7, 5, "left"), (-7, -12, "right"), (7, -12, "left"), (-7, 5, "right")]
for rank, t in enumerate(npos.sort_values().index):
    dx, dy, ha = _OFFSETS[rank % 4]
    ax.annotate(t, (npos[t], gain[t]), textcoords="offset points",
                xytext=(dx, dy), fontsize=6.5, color=INK2, ha=ha)
ax.set_xlim(npos.min() * 0.70, npos.max() * 1.50)
if npos.notna().all() and gain.notna().all():
    r = np.corrcoef(np.log10(npos.to_numpy(float)), gain.to_numpy(float))[0, 1]
    ax.set_title(f"Multi-task kazanci (MLP-B − MLP-A) vs pozitif sayisi\n"
                 f"scaffold split · Pearson r(log10 n_pos, kazanc) = {r:.2f}")
ax.set_xscale("log")
# Tick ayari set_xscale'den SONRA yapilmali; aksi halde log locator sifirlar
ax.set_xticks([200, 300, 400, 600, 900])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("Temiz veri setindeki pozitif ornek sayisi (gorev basina, log)")
ax.set_ylabel("Test ROC-AUC farki")
ax.legend(loc="best", fontsize=7.5)
save(fig, "fig3_multitask_gain_vs_positives")

# ======================================================================
# Sekil 4-5: ROC/PR egrileri ve confusion matrix (secili gorevler)
# ======================================================================
tag = f"{C.FOCUS_PROTOCOL}_seed{C.FOCUS_SEED}"
npz = np.load(f"results/predictions_{tag}.npz", allow_pickle=True)
y_te, m_te = npz["y_test"], npz["mask_test"]

focus = [t for t in C.FOCUS_TASKS if t in TASKS]
fig, axes = plt.subplots(2, len(focus), figsize=(5.0 * len(focus), 7.4))
axes = np.atleast_2d(axes)
for k, task in enumerate(focus):
    j = TASKS.index(task)
    sel = m_te[:, j] > 0
    yt = y_te[sel, j]
    for m in MAIN_MODELS:
        p = npz[f"{m}_test"][sel, j]
        fpr, tpr, _ = roc_curve(yt, p)
        axes[0, k].plot(fpr, tpr, color=SERIES[m], lw=2,
                        label=f"{m} (AUC {np.trapezoid(tpr, fpr):.3f})")
        pr, rc, _ = precision_recall_curve(yt, p)
        axes[1, k].plot(rc, pr, color=SERIES[m], lw=2, label=m)
    axes[0, k].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
    axes[0, k].set_title(f"{task} — ROC\n(n={int(sel.sum())}, pozitif={int(yt.sum())})")
    axes[0, k].set_xlabel("Yanlis pozitif orani"); axes[0, k].set_ylabel("Dogru pozitif orani")
    axes[0, k].legend(fontsize=7, loc="lower right")
    base = yt.mean()
    axes[1, k].axhline(base, color=INK2, lw=0.8, ls="--")
    axes[1, k].text(0.98, base + 0.02, f"taban {base:.3f}", fontsize=6.5,
                    color=INK2, ha="right")
    axes[1, k].set_title(f"{task} — Precision-Recall")
    axes[1, k].set_xlabel("Recall"); axes[1, k].set_ylabel("Precision")
    axes[1, k].legend(fontsize=7, loc="upper right")
fig.suptitle(f"Secili gorevler icin ROC ve PR egrileri ({C.FOCUS_PROTOCOL} split, seed {C.FOCUS_SEED})",
             fontsize=10)
fig.tight_layout()
save(fig, "fig4_roc_pr_curves")

fig, axes = plt.subplots(len(focus), len(MAIN_MODELS),
                         figsize=(2.3 * len(MAIN_MODELS), 2.5 * len(focus)))
axes = np.atleast_2d(axes)
for r_i, task in enumerate(focus):
    j = TASKS.index(task)
    sel = m_te[:, j] > 0
    yt = y_te[sel, j]
    for c_i, m in enumerate(MAIN_MODELS):
        thr = npz[f"{m}_thresholds"][j]
        pred = (npz[f"{m}_test"][sel, j] >= thr).astype(int)
        cm = np.array([[int(((yt == a) & (pred == b)).sum()) for b in (0, 1)] for a in (0, 1)])
        ax = axes[r_i, c_i]
        ax.imshow(cm / max(cm.sum(), 1), cmap="Blues", vmin=0, vmax=0.8)
        for a in range(2):
            for b in range(2):
                ax.text(b, a, str(cm[a, b]), ha="center", va="center", fontsize=9,
                        color=INK if cm[a, b] / max(cm.sum(), 1) < 0.4 else SURFACE)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["tahmin 0", "tahmin 1"], fontsize=7)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["gercek 0", "gercek 1"], fontsize=7)
        ax.set_title(f"{m}\n{task} (esik {thr:.2f})", fontsize=7.5)
        ax.grid(False)
fig.suptitle("Confusion matrix — esikler validation setinde F1'e gore secildi", fontsize=10)
fig.tight_layout()
save(fig, "fig5_confusion_matrices")

# ======================================================================
# Sekil 6: egitim/validation kayip egrileri
# ======================================================================
with open("results/histories.json") as f:
    hist = json.load(f)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
hb = hist.get(f"{tag}/MLP-B")
if hb:
    ep = np.arange(1, len(hb["train_loss"]) + 1)
    axes[0].plot(ep, hb["train_loss"], color="#2a78d6", lw=2, label="train")
    axes[0].plot(ep, hb["valid_loss"], color="#eb6834", lw=2, label="validation")
    axes[0].axvline(hb["best_epoch"] + 1, color=INK2, lw=0.9, ls="--")
    axes[0].text(hb["best_epoch"] + 1.5, max(hb["train_loss"]) * 0.9,
                 f"secilen epoch {hb['best_epoch']+1}", fontsize=7, color=INK2)
    axes[0].set_title("MLP-B maskeli BCE kaybi"); axes[0].legend()
    axes[1].plot(ep, hb["valid_auc"], color="#1baf7a", lw=2)
    axes[1].axvline(hb["best_epoch"] + 1, color=INK2, lw=0.9, ls="--")
    axes[1].set_title(f"MLP-B ortalama validation ROC-AUC\n(en iyi {hb['best_valid_auc']:.3f})")
    axes[1].set_ylabel("ROC-AUC")
ha = hist.get(f"{tag}/MLP-A", {})
ft = C.FOCUS_TASKS[0] if C.FOCUS_TASKS[0] in ha else (list(ha)[0] if ha else None)
if ft:
    h = ha[ft]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    axes[2].plot(ep, h["train_loss"], color="#2a78d6", lw=2, label="train")
    axes[2].plot(ep, h["valid_loss"], color="#eb6834", lw=2, label="validation")
    axes[2].axvline(h["best_epoch"] + 1, color=INK2, lw=0.9, ls="--")
    axes[2].set_title(f"MLP-A ({ft}) BCE kaybi"); axes[2].legend()
for ax in axes:
    ax.set_xlabel("Epoch")
axes[0].set_ylabel("Kayip")
fig.suptitle(f"Egitim egrileri — {C.FOCUS_PROTOCOL} split, seed {C.FOCUS_SEED}", fontsize=10)
fig.tight_layout()
save(fig, "fig6_training_curves")
print("Sekiller (1-6) tamam. Hata analizi: python error_analysis.py")
