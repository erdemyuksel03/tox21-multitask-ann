"""Gradyan artirma (boosting) sondaji -- YALNIZCA VALIDATION.

Soru: rastgele orman en iyi klasik modelse, gradyan artirma tanimlayici
temsilinde onu asar mi? Beklenti dusuk; null sonuc da gecerli sonuctur.

TEST KUMESINE DOKUNULMAZ. Model train bolumunde egitilir, YALNIZCA valid
bolumunde degerlendirilir. test_idx okunur ama hicbir tahmin uretilmez; boylece
ileride test uzerinde karar verilirse bu sondaj o karari kirletmez.

Kurulum:
  * temsil : desc_full (217 ham tanimlayici -> build_prepared ile 214 boyut;
             olcekleme/doldurma YALNIZCA train bolumunden, projenin kendi
             prepare_matrix kurallariyla)
  * bolme  : splits/split_scaffold_seed{0,1,2}.csv (kaydedilmis bolmeler)
  * tohum  : 0, 1, 2
  * modeller:
      RF-referans  : projenin kendi tarifi (n_estimators=500,
                     max_features=0.1, class_weight='balanced') -- ayni veri
                     uzerinde yeniden egitilir ki karsilastirma esli olsun
      HGB-varsayilan        : HistGradientBoostingClassifier() varsayilanlari
      HGB-dengeli           : class_weight='balanced'
      HGB-dengeli-yavas     : class_weight='balanced', learning_rate=0.05,
                              max_iter=500, max_leaf_nodes=15, l2=1.0
  * her tahlil icin ayri ikili model (train_classical ile ayni mantik:
    maskelenmis ornekler atilir)

Yeni paket kurulmaz; sklearn 1.7.2 yeterlidir.

Cikti:
  results/boosting_probe.csv
"""

import io
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data import TASKS, label_matrix, load_tox21   # noqa: E402
from src.features_extra import build_prepared          # noqa: E402
from src.gnn_train import load_existing_split          # noqa: E402

TOHUMLAR = [0, 1, 2]
PROTOKOL = "scaffold"
REP = "desc_full"


def modeller(tohum):
    return [
        ("RF-referans", lambda: RandomForestClassifier(
            n_estimators=500, max_features=0.1, class_weight="balanced",
            n_jobs=-1, random_state=tohum)),
        ("HGB-varsayilan", lambda: HistGradientBoostingClassifier(
            random_state=tohum)),
        ("HGB-dengeli", lambda: HistGradientBoostingClassifier(
            class_weight="balanced", random_state=tohum)),
        ("HGB-dengeli-yavas", lambda: HistGradientBoostingClassifier(
            class_weight="balanced", learning_rate=0.05, max_iter=500,
            max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=tohum)),
    ]


def main():
    df, _ = load_tox21()
    y, mask = label_matrix(df)
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    print("veri:", n, "molekul,", len(TASKS), "tahlil")

    satirlar = []
    for tohum in TOHUMLAR:
        tr, va, te = load_existing_split(PROTOKOL, tohum, n)
        print("\n== tohum %d: train=%d valid=%d (test=%d OKUNMADI) =="
              % (tohum, len(tr), len(va), len(te)))
        X = build_prepared(REP, smiles, tr)
        Xtr, Xva = X[tr], X[va]
        ytr, yva = y[tr], y[va]
        mtr, mva = mask[tr], mask[va]
        print("   temsil:", X.shape)

        for ad, yap in modeller(tohum):
            t0 = time.time()
            for j, task in enumerate(TASKS):
                s_tr = mtr[:, j] > 0
                s_va = mva[:, j] > 0
                a, b = ytr[s_tr, j], yva[s_va, j]
                if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
                    continue
                clf = yap()
                clf.fit(Xtr[s_tr], a)
                p = clf.predict_proba(Xva[s_va])[:, 1]
                satirlar.append(dict(
                    model=ad, temsil=REP, protokol=PROTOKOL, bolum="valid",
                    tohum=tohum, task=task, n_valid=int(s_va.sum()),
                    n_pozitif=int(b.sum()),
                    roc_auc=float(roc_auc_score(b, p)),
                    pr_auc=float(average_precision_score(b, p)),
                ))
            print("   %-20s %.1f s" % (ad, time.time() - t0))

    out = pd.DataFrame(satirlar)
    out.to_csv("results/boosting_probe.csv", index=False)
    print("\n[yazildi] boosting_probe.csv satir =", len(out))

    ps = out.groupby(["model", "tohum"])[["roc_auc", "pr_auc"]].mean().reset_index()
    oz = ps.groupby("model").agg(
        n_tohum=("tohum", "nunique"),
        roc_auc=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
        pr_auc=("pr_auc", "mean"), pr_std=("pr_auc", "std")).sort_values("roc_auc", ascending=False)
    print("\n=== Valid, 12 tahlil makro-ortalamasi, 3 tohum ===")
    print(oz.to_string())

    print("\n=== RF-referans'a gore eslesmis fark (tohum duzeyinde) ===")
    piv = ps.pivot(index="tohum", columns="model", values="roc_auc")
    pivp = ps.pivot(index="tohum", columns="model", values="pr_auc")
    for m in piv.columns:
        if m == "RF-referans":
            continue
        dr = piv[m] - piv["RF-referans"]
        dp = pivp[m] - pivp["RF-referans"]
        print("  %-20s dROC = %+.4f +- %.4f   dPR = %+.4f +- %.4f"
              % (m, dr.mean(), dr.std(ddof=1), dp.mean(), dp.std(ddof=1)))

    # Kaydedilmis RF valid sonuclariyla capraz denetim
    ff = pd.read_csv("results/feature_full_per_task.csv")
    ref = ff[(ff.representation == REP) & (ff.model == "RF")
             & (ff.protocol == PROTOKOL) & (ff.split == "valid")
             & (ff.seed.isin(TOHUMLAR))]
    print("\n=== Capraz denetim: kaydedilmis RF valid (feature_full_per_task.csv) ===")
    print("  kaydedilmis ROC = %.4f   bu kosudaki RF-referans = %.4f"
          % (ref.groupby("seed")["roc_auc"].mean().mean(),
             piv["RF-referans"].mean()))
    print("  kaydedilmis PR  = %.4f   bu kosudaki RF-referans = %.4f"
          % (ref.groupby("seed")["pr_auc"].mean().mean(),
             pivp["RF-referans"].mean()))

    print("\n=== Tahlil basina, en iyi HGB vs RF-referans (valid ROC) ===")
    eniyi = oz.index[0] if oz.index[0] != "RF-referans" else oz.index[1]
    pt = out.groupby(["model", "task"])["roc_auc"].mean().unstack(0)
    print(pt[["RF-referans", eniyi]].assign(fark=lambda d: d[eniyi] - d["RF-referans"]).to_string())


if __name__ == "__main__":
    main()
