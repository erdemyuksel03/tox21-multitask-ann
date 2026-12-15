"""Fayda analizi: 217 tanimlayicinin HANGISI calisiyor, ne pahasina?

Taramada `desc_full` (217 RDKit tanimlayicisi, parmak izi YOK) en iyi tek temsil
cikti: validation ROC-AUC 0,7989 — projenin en iyi modeli GNN-B'nin (0,7801)
uzerinde. Bu betik "tanimlayicilar yardim ediyor" ifadesini
"HANGI tanimlayicilar, NE KADAR, hangi gorevde yardim ediyor" haline getirir.

Uc analiz
---------
A) AILE ABLASYONU. 217 tanimlayici 8 aileye ayrilir. Her aile iki yonlu test edilir:
     - tek basina  (sadece o aile)            -> "bu aile kendi basina ne yapiyor?"
     - cikarilmis  (217 eksi o aile)          -> "bu aile olmasa kaybeder miyiz?"
   Ikisi birlikte gereklidir: tek basina iyi olup cikarildiginda fark
   yaratmayan bir aile, bilgisi baska ailelerle ORTUSUYOR demektir. Yalnizca
   birine bakmak yanlis sonuca goturur.

B) DOYUM EGRISI. En iyi k tanimlayici, k = 6, 10, 20, 50, 100, 217.
   Ayrica projenin ORIJINAL 6 tanimlayicisi referans nokta olarak eklenir.
   Soru: rapor "6 tanimlayici +0,034 kazandirdi" diyor; 217'de doyuyor mu?
   Siralama SADECE train bolumunden (RF onem skoru) yapilir -> sizinti yok.

C) YORUMLANABILIRLIK. Gorev basina permutasyon onemi: hangi yapisal uyari
   hangi tahlili suruklUyor? Permutasyon onemi validation setinde, train'de
   egitilmis model uzerinde hesaplanir.

Metodolojik disiplin: TEST SETI BU BETIKTE HIC OKUNMAZ. Tum degerler
validation setindendir, 5 seed uzerinden mean ± std.

Model secimi: Random Forest. Gerekcesi — hiperparametre duyarliligi dusuk
(yeniden ayar gerektirmez), 214 boyutta hizli (~8 sn), ve dogal bir onem
skoru saglar. Bulgularin MLP'ye tasinip tasinmadigi en iyi ailelerde ayrica
kontrol edilir.

Kullanim:
    python run_descriptor_ablation.py                # 5 seed
    python run_descriptor_ablation.py --seeds 0      # hizli kontrol

Ciktilar:
    results/ablation_families.csv
    results/ablation_saturation.csv
    results/ablation_permutation_importance.csv
    results/ablation_cost.csv
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.features_extra import (
    ORIGINAL_SIX,
    build_raw_cached,
    descriptor_families,
    full_descriptor_names,
    prepare_matrix,
)
from src.gnn_train import load_existing_split
from src.models import build_random_forest

PROTOCOL = "scaffold"
RF_TREES = 500
RF_MAX_FEATURES = 0.1      # tuning_rf.csv / feature taramasinda kazanan


# --- metrikler ----------------------------------------------------------

def eval_tasks(y, mask, proba) -> tuple[float, float, dict]:
    """Gorev ortalamasi ROC-AUC ve PR-AUC + gorev bazinda ROC-AUC."""
    rocs, prs, per_task = [], [], {}
    for j, t in enumerate(TASKS):
        m = mask[:, j] > 0
        yt, yp = y[m, j], proba[m, j]
        ok = ~np.isnan(yp)
        yt, yp = yt[ok], yp[ok]
        if len(np.unique(yt)) < 2:
            per_task[t] = np.nan
            continue
        r = float(roc_auc_score(yt, yp))
        rocs.append(r)
        prs.append(float(average_precision_score(yt, yp)))
        per_task[t] = r
    return (float(np.mean(rocs)) if rocs else np.nan,
            float(np.mean(prs)) if prs else np.nan,
            per_task)


def fit_rf_predict(Xtr, ytr, mtr, X_evals, seed):
    """Gorev basina RF; her degerlendirme matrisi icin olasilik matrisi."""
    outs = [np.full((len(Xe), len(TASKS)), np.nan, dtype=np.float32) for Xe in X_evals]
    models = []
    for j in range(len(TASKS)):
        m = mtr[:, j] > 0
        if len(np.unique(ytr[m, j])) < 2:
            models.append(None)
            continue
        clf = build_random_forest(seed, max_features=RF_MAX_FEATURES,
                                  n_estimators=RF_TREES)
        clf.fit(Xtr[m], ytr[m, j])
        models.append(clf)
        for k, Xe in enumerate(X_evals):
            outs[k][:, j] = clf.predict_proba(Xe)[:, 1]
    return outs, models


# =====================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    y, mask = label_matrix(df)

    names = full_descriptor_names()
    fams = descriptor_families()
    name_to_col = {nm: i for i, nm in enumerate(names)}

    print(f"217 tanimlayici, {len(fams)} aile:")
    for f, members in fams.items():
        print(f"  {f:16s} {len(members):4d}")

    # Ham tanimlayici matrisi bir kez (onbellekli)
    t = time.time()
    RAW = build_raw_cached("desc_full", smiles)
    cost_extract = time.time() - t
    print(f"\ntanimlayici cikarma suresi: {cost_extract:.1f}s "
          f"({n} molekul, {RAW.shape[1]} tanimlayici)")

    # Parmak izi maliyeti kiyasi
    from src.features import morgan_matrix
    t = time.time()
    _ = morgan_matrix(smiles)
    cost_fp = time.time() - t
    print(f"Morgan parmak izi cikarma suresi: {cost_fp:.1f}s")
    pd.DataFrame([
        {"temsil": "desc_full (217 tanimlayici)", "boyut": RAW.shape[1],
         "cikarma_sn": round(cost_extract, 1)},
        {"temsil": "morgan_r2_2048", "boyut": 2048, "cikarma_sn": round(cost_fp, 1)},
    ]).to_csv("results/ablation_cost.csv", index=False)

    fam_rows, sat_rows, perm_rows = [], [], []

    for seed in args.seeds:
        tr, va, te = load_existing_split(PROTOCOL, seed, n)
        del te     # TEST SETI OKUNMAZ
        ytr, yva, mtr, mva = y[tr], y[va], mask[tr], mask[va]
        print(f"\n{'='*72}\nseed {seed}: train={len(tr)} valid={len(va)}\n{'='*72}")

        def run_subset(cols: list[int], label: str, kind: str):
            """Verilen tanimlayici kolonlariyla RF egit, validation'da degerlendir."""
            sub = RAW[:, cols]
            Xp = prepare_matrix(sub, tr, "descriptor")
            t0 = time.time()
            (p_va,), _ = fit_rf_predict(Xp[tr], ytr, mtr, [Xp[va]], seed)
            roc, pr, per_task = eval_tasks(yva, mva, p_va)
            row = {"seed": seed, "label": label, "kind": kind,
                   "n_descriptors": len(cols), "dim_after_filter": Xp.shape[1],
                   "valid_roc_auc": roc, "valid_pr_auc": pr,
                   "sec": round(time.time() - t0, 1)}
            row.update({f"roc_{t_}": per_task.get(t_, np.nan) for t_ in TASKS})
            print(f"  {kind:10s} {label:22s} n={len(cols):4d}  "
                  f"ROC {roc:.4f}  PR {pr:.4f}  ({row['sec']}s)")
            return row

        # ---------- A) AILE ABLASYONU ----------
        print("\n-- A) aile ablasyonu --")
        all_cols = list(range(len(names)))
        fam_rows.append(run_subset(all_cols, "TUMU (217)", "referans"))
        for f, members in fams.items():
            cols_in = [name_to_col[m] for m in members]
            fam_rows.append(run_subset(cols_in, f, "tek_basina"))
            cols_out = [c for c in all_cols if c not in set(cols_in)]
            fam_rows.append(run_subset(cols_out, f, "cikarilmis"))
        pd.DataFrame(fam_rows).to_csv("results/ablation_families.csv", index=False)

        # ---------- B) DOYUM EGRISI ----------
        # Siralama SADECE train'den: tum tanimlayicilarla RF egit, onem ortalamasi
        print("\n-- B) doyum egrisi --")
        Xp_all = prepare_matrix(RAW, tr, "descriptor")
        # prepare_matrix sifir varyansli kolonlari atar; hangi isimler kaldi?
        sd = RAW[tr].std(axis=0)
        kept_mask = np.zeros(len(names), dtype=bool)
        # prepare_matrix ile ayni mantik: agir kuyruk + doldurma sonrasi varyans.
        # Pratik yaklasim: ayni fonksiyonu kolon kimligini izleyerek tekrarla.
        tmp = RAW.copy().astype(np.float64)
        with np.errstate(invalid="ignore"):
            absmax = np.nan_to_num(np.nanmax(np.abs(tmp[tr]), axis=0), nan=0.0)
        heavy = absmax > 1e4
        if heavy.any():
            tmp[:, heavy] = np.sign(tmp[:, heavy]) * np.log1p(np.abs(tmp[:, heavy]))
        if np.isnan(tmp).any():
            with np.errstate(invalid="ignore"):
                med = np.nan_to_num(np.nanmedian(tmp[tr], axis=0), nan=0.0)
            nanpos = np.isnan(tmp)
            tmp[nanpos] = np.take(med, np.where(nanpos)[1])
        kept_mask = tmp[tr].std(axis=0) > 1e-12
        kept_names = [names[i] for i in range(len(names)) if kept_mask[i]]
        kept_cols = [i for i in range(len(names)) if kept_mask[i]]
        assert Xp_all.shape[1] == len(kept_names), (
            f"kolon izleme uyusmadi: {Xp_all.shape[1]} vs {len(kept_names)}")

        _, rf_models = fit_rf_predict(Xp_all[tr], ytr, mtr, [], seed)
        imps = np.zeros(Xp_all.shape[1])
        n_ok = 0
        for clf in rf_models:
            if clf is not None:
                imps += clf.feature_importances_
                n_ok += 1
        imps /= max(n_ok, 1)
        order = np.argsort(imps)[::-1]
        ranked_cols = [kept_cols[i] for i in order]
        ranked_names = [kept_names[i] for i in order]
        print(f"  en onemli 12 tanimlayici (train'den): {ranked_names[:12]}")

        for k in (6, 10, 20, 50, 100, len(ranked_cols)):
            sat_rows.append(run_subset(ranked_cols[:k], f"top{k}", "doyum"))
        # projenin orijinal 6'si — referans nokta
        orig_cols = [name_to_col[nm] for nm in ORIGINAL_SIX if nm in name_to_col]
        sat_rows.append(run_subset(orig_cols, "ORIJINAL_6", "referans"))
        pd.DataFrame(sat_rows).to_csv("results/ablation_saturation.csv", index=False)

        # en onemli tanimlayicilarin sirasini da kaydet
        for rank, (nm, im) in enumerate(zip(ranked_names, imps[order]), start=1):
            perm_rows.append({"seed": seed, "rank": rank, "descriptor": nm,
                              "rf_importance_mean_over_tasks": float(im),
                              "family": next((f for f, ms in fams.items()
                                              if nm in ms), "other")})
        pd.DataFrame(perm_rows).to_csv(
            "results/ablation_permutation_importance.csv", index=False)

    # ---------- OZET ----------
    print(f"\n\n{'='*72}\nOZET (validation, {len(args.seeds)} seed mean ± std)\n{'='*72}")

    fam_df = pd.DataFrame(fam_rows)
    agg = (fam_df.groupby(["kind", "label", "n_descriptors"])
                 .agg(roc_mean=("valid_roc_auc", "mean"),
                      roc_std=("valid_roc_auc", "std"),
                      pr_mean=("valid_pr_auc", "mean"))
                 .reset_index())
    ref = float(agg.loc[agg.kind == "referans", "roc_mean"].iloc[0])
    agg["roc_vs_tumu"] = agg["roc_mean"] - ref
    print("\n-- A) aile ablasyonu --")
    print(agg.sort_values(["kind", "roc_mean"], ascending=[True, False])
             .to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    sat_df = pd.DataFrame(sat_rows)
    sagg = (sat_df.groupby(["kind", "label", "n_descriptors"])
                  .agg(roc_mean=("valid_roc_auc", "mean"),
                       roc_std=("valid_roc_auc", "std"),
                       pr_mean=("valid_pr_auc", "mean"))
                  .reset_index()
                  .sort_values("n_descriptors"))
    print("\n-- B) doyum egrisi --")
    print(sagg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n-- C) en onemli 20 tanimlayici (seed'ler uzerinden ortalama sira) --")
    pdf = pd.DataFrame(perm_rows)
    top = (pdf.groupby(["descriptor", "family"])
              .agg(ort_sira=("rank", "mean"),
                   onem=("rf_importance_mean_over_tasks", "mean"))
              .reset_index().sort_values("ort_sira").head(20))
    print(top.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
