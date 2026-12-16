"""Tarama/onceliklendirme metrikleri: zenginlestirme faktoru ve butce egrisi.

Rapor modeli bir "tarama araci" olarak savunuyor ama hicbir yerde taramaya ozgu
bir metrikle olcmuyor. Bu betik mevcut .npz tahminlerinden -- yeniden egitim
YAPMADAN -- sunlari hesaplar:

  * precision@top-k ve enrichment factor (EF), k = %1, %5, %10, %20
  * recall@butce egrisi (butce = test kumesinin taranan yuzdesi)
  * "ulasilabilir maksimumun yuzde kaci" normalizasyonu
      ulasilabilir maks precision@k = min(1, n_poz / K)
      ulasilabilir maks recall@k     = min(1, K / n_poz)
  * hem tahlil basina hem 12 tahlil ortalamasi

Karsilastirilan iki sistem:
  * RF/morgan+desc  -- en iyi tek model, 10 tohum (tohum 0-4 feature_full,
    tohum 5-9 seeds10_feature dosyalarindan)
  * ens-rank        -- 6 taban modelin sira ortalamasi, 5 tohum (GNN 5 tohum
    oldugu icin topluluk 5 tohumla sinirli). Taban modeller run_ensemble.py
    icindeki BASE listesiyle aynidir.

Satir hizalamasi: random protokolunde .npz satir sirasi dosyadan dosyaya
degisir (run_ensemble.py satir 63-102). Topluluk kurulurken her dosyanin
satirlari argsort(test_idx) ile kanonik siraya dizilir; tek model icin dosyanin
kendi y_test/mask_test'i zaten kendi sirasiyla hizali oldugundan gerek yoktur.

Ciktilar:
  results/screening_enrichment.csv     tahlil basina ve ortalama EF tablosu
  results/screening_budget_curve.csv   recall@butce egrisi
"""

import io
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "results"
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]

# run_ensemble.py BASE listesinin aynisi
BASE = [
    ("RF/morgan+desc", "feature_full_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz", "RF"),
    ("RF/atompair-say", "feature_full_predictions_atompair_2048_count_{p}_seed{s}.npz", "RF"),
    ("RF/desc_full", "feature_full_predictions_desc_full_{p}_seed{s}.npz", "RF"),
    ("MLP-B/morgan+desc", "feature_full_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz", "MLP-B"),
    ("GNN-B", "gnn_predictions_{p}_seed{s}.npz", "GNN-B"),
    ("LogReg/morgan", "predictions_{p}_seed{s}.npz", "LogReg"),
]

KS = [0.01, 0.05, 0.10, 0.20]
BUTCELER = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.75, 1.00]


def rankn(v):
    """[0,1] araligina sira-normalizasyonu (run_ensemble.py ile ayni)."""
    ok = ~np.isnan(v)
    out = np.full_like(v, np.nan, dtype=float)
    if ok.sum() < 2:
        return out
    r = stats.rankdata(v[ok])
    out[ok] = (r - 0.5) / len(r)
    return out


def tek_model_tahmin(protokol, tohum):
    """RF/morgan+desc icin (skor, y, mask). 10 tohum."""
    if tohum <= 4:
        p = "%s/feature_full_predictions_morgan_r2_2048_plus_desc_full_%s_seed%d.npz" % (RES, protokol, tohum)
    else:
        p = "%s/seeds10_feature_predictions_morgan_r2_2048_plus_desc_full_%s_seed%d.npz" % (RES, protokol, tohum)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    if "RF_test" not in d.files:
        return None
    return d["RF_test"], d["y_test"], d["mask_test"]


def topluluk_tahmin(protokol, tohum):
    """ens-rank: 6 taban modelin sira ortalamasi. (skor, y, mask)."""
    P, ref = [], None
    y = m = None
    for _, tmpl, key in BASE:
        p = "%s/%s" % (RES, tmpl.format(p=protokol, s=tohum))
        if not os.path.exists(p):
            return None
        d = np.load(p)
        if "%s_test" % key not in d.files:
            return None
        t = d["test_idx"]
        if ref is None:
            ref = np.sort(t)
        elif not np.array_equal(np.sort(t), ref):
            raise AssertionError("test KUMESI farkli: %s" % p)
        o = np.argsort(t)
        P.append(d["%s_test" % key][o])
        if y is None:
            y, m = d["y_test"][o], d["mask_test"][o]
    R = np.stack([np.column_stack([rankn(p[:, j].astype(float))
                                   for j in range(p.shape[1])]) for p in P])
    return np.nanmean(R, axis=0), y, m


def tarama_metrikleri(skor, yv):
    """Tek tahlil, tek tohum icin EF ve butce egrisi satirlarini dondurur."""
    n = len(yv)
    npoz = int(yv.sum())
    taban = npoz / n
    sira = np.argsort(-skor, kind="mergesort")
    ys = yv[sira]
    kum = np.cumsum(ys)

    ef_satir = {}
    for k in KS:
        K = max(1, int(round(k * n)))
        tp = float(kum[K - 1])
        prec = tp / K
        rec = tp / npoz
        maks_prec = min(1.0, npoz / K)
        maks_rec = min(1.0, K / npoz)
        ef_satir[k] = dict(K=K, precision=prec, ef=prec / taban if taban > 0 else np.nan,
                           recall=rec, maks_precision=maks_prec,
                           precision_maks_yuzdesi=prec / maks_prec if maks_prec > 0 else np.nan,
                           maks_recall=maks_rec,
                           recall_maks_yuzdesi=rec / maks_rec if maks_rec > 0 else np.nan)
    bt_satir = {}
    for b in BUTCELER:
        K = max(1, int(round(b * n)))
        tp = float(kum[K - 1])
        maks_rec = min(1.0, K / npoz)
        bt_satir[b] = dict(K=K, recall=tp / npoz,
                           recall_maks_yuzdesi=(tp / npoz) / maks_rec if maks_rec > 0 else np.nan,
                           precision=tp / K)
    return taban, npoz, n, ef_satir, bt_satir


def main():
    sistemler = [("RF/morgan+desc", tek_model_tahmin, list(range(10))),
                 ("ens-rank (6 model)", topluluk_tahmin, list(range(5)))]
    ef_rows, bt_rows = [], []

    for ad, fn, tohumlar in sistemler:
        for protokol in ["scaffold", "random"]:
            for tohum in tohumlar:
                r = fn(protokol, tohum)
                if r is None:
                    print("  ! atlandi: %s %s tohum%d" % (ad, protokol, tohum))
                    continue
                skor, y, mask = r
                for j, t in enumerate(TASKS):
                    sel = mask[:, j] > 0.5
                    yv = y[sel, j].astype(int)
                    sv = np.asarray(skor[sel, j], dtype=float)
                    if len(np.unique(yv)) < 2:
                        continue
                    taban, npoz, n, efs, bts = tarama_metrikleri(sv, yv)
                    for k, v in efs.items():
                        ef_rows.append(dict(sistem=ad, protokol=protokol, tohum=tohum,
                                            task=t, n_test=n, n_pozitif=npoz,
                                            taban_oran=taban, k_yuzde=k, **v))
                    for b, v in bts.items():
                        bt_rows.append(dict(sistem=ad, protokol=protokol, tohum=tohum,
                                            task=t, n_test=n, n_pozitif=npoz,
                                            taban_oran=taban, butce_yuzde=b, **v))

    ef = pd.DataFrame(ef_rows)
    bt = pd.DataFrame(bt_rows)

    # --- Tahlil basina (tohumlar uzerinde ortalama) ---
    ef_g = (ef.groupby(["sistem", "protokol", "k_yuzde", "task"])
            .agg(n_tohum=("tohum", "nunique"), taban_oran=("taban_oran", "mean"),
                 n_pozitif=("n_pozitif", "mean"),
                 precision=("precision", "mean"), precision_std=("precision", "std"),
                 ef=("ef", "mean"), ef_std=("ef", "std"),
                 recall=("recall", "mean"),
                 precision_maks_yuzdesi=("precision_maks_yuzdesi", "mean"),
                 recall_maks_yuzdesi=("recall_maks_yuzdesi", "mean"))
            .reset_index())
    ef_g["kapsam"] = "tahlil"
    # --- 12 tahlil ortalamasi: once tohum icinde makro-ortalama, sonra tohumlar ---
    per_seed = (ef.groupby(["sistem", "protokol", "k_yuzde", "tohum"])
                [["precision", "ef", "recall", "precision_maks_yuzdesi",
                  "recall_maks_yuzdesi", "taban_oran", "n_pozitif"]].mean().reset_index())
    ort = (per_seed.groupby(["sistem", "protokol", "k_yuzde"])
           .agg(n_tohum=("tohum", "nunique"), taban_oran=("taban_oran", "mean"),
                n_pozitif=("n_pozitif", "mean"),
                precision=("precision", "mean"), precision_std=("precision", "std"),
                ef=("ef", "mean"), ef_std=("ef", "std"),
                recall=("recall", "mean"),
                precision_maks_yuzdesi=("precision_maks_yuzdesi", "mean"),
                recall_maks_yuzdesi=("recall_maks_yuzdesi", "mean"))
           .reset_index())
    ort["task"] = "ORTALAMA-12"
    ort["kapsam"] = "ortalama"
    out = pd.concat([ef_g, ort], ignore_index=True)
    out.to_csv("%s/screening_enrichment.csv" % RES, index=False)

    bt_g = (bt.groupby(["sistem", "protokol", "butce_yuzde", "task"])
            .agg(n_tohum=("tohum", "nunique"), recall=("recall", "mean"),
                 recall_std=("recall", "std"), precision=("precision", "mean"),
                 recall_maks_yuzdesi=("recall_maks_yuzdesi", "mean"))
            .reset_index())
    bt_g["kapsam"] = "tahlil"
    bps = (bt.groupby(["sistem", "protokol", "butce_yuzde", "tohum"])
           [["recall", "precision", "recall_maks_yuzdesi"]].mean().reset_index())
    bort = (bps.groupby(["sistem", "protokol", "butce_yuzde"])
            .agg(n_tohum=("tohum", "nunique"), recall=("recall", "mean"),
                 recall_std=("recall", "std"), precision=("precision", "mean"),
                 recall_maks_yuzdesi=("recall_maks_yuzdesi", "mean"))
            .reset_index())
    bort["task"] = "ORTALAMA-12"
    bort["kapsam"] = "ortalama"
    bout = pd.concat([bt_g, bort], ignore_index=True)
    bout.to_csv("%s/screening_budget_curve.csv" % RES, index=False)

    print("[yazildi] screening_enrichment.csv   satir =", len(out))
    print("[yazildi] screening_budget_curve.csv satir =", len(bout))

    print("\n=== 12 tahlil ortalamasi, iskelet protokolu ===")
    m = ort[ort["protokol"] == "scaffold"]
    print(m[["sistem", "k_yuzde", "n_tohum", "taban_oran", "precision", "ef",
             "ef_std", "recall", "precision_maks_yuzdesi"]].to_string(index=False))
    print("\n=== 12 tahlil ortalamasi, rastgele protokolu ===")
    m = ort[ort["protokol"] == "random"]
    print(m[["sistem", "k_yuzde", "n_tohum", "precision", "ef", "ef_std",
             "recall", "precision_maks_yuzdesi"]].to_string(index=False))
    print("\n=== Butce egrisi, iskelet, 12 tahlil ortalamasi ===")
    print(bort[bort["protokol"] == "scaffold"][
        ["sistem", "butce_yuzde", "recall", "recall_std", "recall_maks_yuzdesi"]
    ].to_string(index=False))
    print("\n=== Tahlil basina EF@%10, iskelet, RF/morgan+desc ===")
    m = ef_g[(ef_g["sistem"] == "RF/morgan+desc") & (ef_g["protokol"] == "scaffold")
             & (ef_g["k_yuzde"] == 0.10)]
    print(m[["task", "taban_oran", "precision", "ef", "ef_std",
             "precision_maks_yuzdesi"]].sort_values("ef", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
