"""Halkasiz (acyclic) molekullerin iskelet protokolundeki yapisal kisitinin
ayristirilmasi.

Sorun: clean_dataset.csv icinde `scaffold` sutunu bos olan 1.695 molekul
(%22,4) Murcko iskeleti uretmedigi icin her tohumda EGITIM kumesine gidiyor.
Dogrulandi (bu betikte de yeniden denetlenir): iskelet protokolunde valid ve
test kumelerinde halkasiz molekul sayisi TAM SIFIR, egitimde 1.695'in tamami.
Rastgele protokolde ise halkasiz molekuller her bolume dagiliyor (~%22).

Bu yapisal kisitin etkisi, mevcut tahminlerden olculebildigi kadariyla iki
parcaya ayristirilir:

  A) Ortu degiskeni kaymasi (covariate shift): iskelet protokolunde egitim ve
     test kumelerinin tanimlayici dagilimlari ne kadar ayrisiyor ve bunun ne
     kadari halkasiz blokun egitimde olmasindan geliyor? Her tanimlayici icin
     standartlastirilmis ortalama fark (Cohen d) hesaplanir; once tam egitim
     kumesiyle, sonra halkasiz molekuller egitimden CIKARILARAK. Ikisinin farki
     halkasiz blokun kaymaya katkisidir.

  B) Halkasiz molekullerin tahmin edilebilirligi: iskelet test kumesinde hic
     halkasiz molekul olmadigi icin bu DOGRUDAN olculemez. Bunun yerine
     RASTGELE protokolde (halkasiz molekuller teste de dusuyor) halkasiz ve
     halkali test molekulleri ayri ayri degerlendirilir. Boylece "halkasiz
     molekuller daha mi kolay/zor?" sorusu yanitlanir; iskelet protokolunde bu
     alt kume degerlendirmeden tamamen DISLANDIGI icin bildirilen iskelet
     skorlari bu alt kumeyi temsil etmez.

SINIR: iskelet protokolunde halkasiz molekuller icin test tahmini hic
uretilmedigi icin "iskelet altinda halkasiz basarisi" YENIDEN EGITIM OLMADAN
olculemez. Bu betik o sayiyi uretmez; ayristirma A + B ile sinirlidir.

Model: RF / morgan_r2_2048+desc_full (en iyi tek model), 10 tohum.

Girdiler:
  results/clean_dataset.csv
  results/{feature_full,seeds10_feature}_predictions_morgan_r2_2048_plus_desc_full_*.npz
  src/features_extra.py  (full_descriptor_matrix -- yalnizca okunur, calistirilir)

Cikti:
  results/acyclic_decomposition.csv
"""

import io
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.features_extra import full_descriptor_matrix, full_descriptor_names  # noqa: E402

RES = "results"
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]


def yol(protokol, tohum):
    if tohum <= 4:
        return "%s/feature_full_predictions_morgan_r2_2048_plus_desc_full_%s_seed%d.npz" % (RES, protokol, tohum)
    return "%s/seeds10_feature_predictions_morgan_r2_2048_plus_desc_full_%s_seed%d.npz" % (RES, protokol, tohum)


def cohen_d(a, b):
    """Standartlastirilmis ortalama fark; birlesik std sifirsa nan."""
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    va, vb = a.var(ddof=1), b.var(ddof=1)
    s = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    if not np.isfinite(s) or s == 0:
        return np.nan
    return float((a.mean() - b.mean()) / s)


def main():
    df = pd.read_csv("%s/clean_dataset.csv" % RES)
    halkasiz = df["scaffold"].isna().values
    n_hal = int(halkasiz.sum())
    print("Halkasiz molekul sayisi: %d / %d (%.1f%%)"
          % (n_hal, len(df), 100 * n_hal / len(df)))

    Y = df[TASKS].values.astype(float)
    M = (~np.isnan(Y)).astype(float)
    Yf = np.nan_to_num(Y, nan=0.0)

    satirlar = []

    # --- Denetim: bolumlerde halkasiz dagilimi ---
    for protokol in ["scaffold", "random"]:
        for tohum in range(10):
            p = yol(protokol, tohum)
            if not os.path.exists(p):
                continue
            d = np.load(p)
            for nm, etiket in [("train_idx", "egitim"), ("valid_idx", "valid"),
                               ("test_idx", "test")]:
                i = d[nm]
                satirlar.append(dict(
                    metrik_grubu="bolum_dagilimi", protokol=protokol, tohum=tohum,
                    bolum=etiket, task="", n=len(i),
                    n_halkasiz=int(halkasiz[i].sum()),
                    halkasiz_oran=float(halkasiz[i].mean()), deger=float(halkasiz[i].mean()),
                ))

    # --- Pozitiflerin ne kadari halkasiz? ---
    for j, t in enumerate(TASKS):
        et = M[:, j] > 0.5
        poz = et & (Yf[:, j] > 0.5)
        satirlar.append(dict(
            metrik_grubu="pozitif_halkasiz_payi", protokol="", tohum=-1,
            bolum="tum_veri", task=t, n=int(poz.sum()),
            n_halkasiz=int((poz & halkasiz).sum()),
            halkasiz_oran=float(halkasiz[poz].mean()),
            deger=float(halkasiz[poz].mean()),
        ))

    # --- A) Tanimlayici dagilim kaymasi (iskelet protokolu) ---
    print("Tanimlayicilar hesaplaniyor (7.551 molekul, ~2-3 dk)...")
    X = full_descriptor_matrix(df["canonical_smiles"].tolist())
    adlar = full_descriptor_names()
    X = np.asarray(X, dtype=float)
    print("  tanimlayici matrisi:", X.shape)

    for tohum in range(10):
        p = yol("scaffold", tohum)
        if not os.path.exists(p):
            continue
        d = np.load(p)
        tr, te = d["train_idx"], d["test_idx"]
        tr_halkali = tr[~halkasiz[tr]]
        d_tam, d_halkali = [], []
        for k in range(X.shape[1]):
            a, b = X[tr, k], X[te, k]
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                continue
            dt = cohen_d(a, b)
            dh = cohen_d(X[tr_halkali, k], b)
            if np.isfinite(dt) and np.isfinite(dh):
                d_tam.append(dt)
                d_halkali.append(dh)
                satirlar.append(dict(
                    metrik_grubu="tanimlayici_kaymasi", protokol="scaffold",
                    tohum=tohum, bolum=adlar[k], task="",
                    n=len(tr), n_halkasiz=int(halkasiz[tr].sum()),
                    halkasiz_oran=np.nan, deger=abs(dt),
                    d_egitim_tam=dt, d_egitim_halkasizsiz=dh,
                    halkasiz_katkisi=abs(dt) - abs(dh),
                ))
        satirlar.append(dict(
            metrik_grubu="tanimlayici_kaymasi_ozet", protokol="scaffold",
            tohum=tohum, bolum="ORTALAMA_|d|", task="", n=len(adlar),
            n_halkasiz=int(halkasiz[tr].sum()), halkasiz_oran=np.nan,
            deger=float(np.mean(np.abs(d_tam))),
            d_egitim_tam=float(np.mean(np.abs(d_tam))),
            d_egitim_halkasizsiz=float(np.mean(np.abs(d_halkali))),
            halkasiz_katkisi=float(np.mean(np.abs(d_tam)) - np.mean(np.abs(d_halkali))),
        ))

    # --- B) Rastgele protokolde halkasiz vs halkali test basarisi ---
    for tohum in range(10):
        p = yol("random", tohum)
        if not os.path.exists(p):
            continue
        d = np.load(p)
        te = d["test_idx"]
        skor, y, mask = d["RF_test"], d["y_test"], d["mask_test"]
        hal_te = halkasiz[te]
        for j, t in enumerate(TASKS):
            sel = mask[:, j] > 0.5
            for alt, ad in [(hal_te, "halkasiz"), (~hal_te, "halkali")]:
                s = sel & alt
                yv = y[s, j].astype(int)
                sv = np.asarray(skor[s, j], dtype=float)
                if len(np.unique(yv)) < 2:
                    continue
                satirlar.append(dict(
                    metrik_grubu="rastgele_alt_kume_basarisi", protokol="random",
                    tohum=tohum, bolum=ad, task=t, n=int(s.sum()),
                    n_halkasiz=int(s.sum()) if ad == "halkasiz" else 0,
                    halkasiz_oran=np.nan, deger=float(roc_auc_score(yv, sv)),
                    roc_auc=float(roc_auc_score(yv, sv)),
                    pr_auc=float(average_precision_score(yv, sv)),
                    pozitif_oran=float(yv.mean()), n_pozitif=int(yv.sum()),
                ))

    out = pd.DataFrame(satirlar)
    out.to_csv("%s/acyclic_decomposition.csv" % RES, index=False)
    print("[yazildi] acyclic_decomposition.csv satir =", len(out))

    # --- Ozetler ---
    print("\n=== Bolum dagilimi (tohumlar uzerinde ortalama) ===")
    bd = out[out["metrik_grubu"] == "bolum_dagilimi"]
    print(bd.groupby(["protokol", "bolum"]).agg(
        n_tohum=("tohum", "nunique"), n_ort=("n", "mean"),
        halkasiz_ort=("n_halkasiz", "mean"),
        halkasiz_oran=("halkasiz_oran", "mean")).to_string())

    print("\n=== A) Tanimlayici kaymasi, iskelet (tohum ortalamasi) ===")
    oz = out[out["metrik_grubu"] == "tanimlayici_kaymasi_ozet"]
    print("Ortalama |Cohen d| (egitim TAM vs test)          : %.4f"
          % oz["d_egitim_tam"].mean())
    print("Ortalama |Cohen d| (egitim HALKASIZ CIKARILMIS)  : %.4f"
          % oz["d_egitim_halkasizsiz"].mean())
    print("Halkasiz blokun kaymaya katkisi                  : %.4f (%.1f%%)"
          % (oz["halkasiz_katkisi"].mean(),
             100 * oz["halkasiz_katkisi"].mean() / oz["d_egitim_tam"].mean()))
    tk = out[out["metrik_grubu"] == "tanimlayici_kaymasi"]
    en = (tk.groupby("bolum")[["d_egitim_tam", "d_egitim_halkasizsiz",
                               "halkasiz_katkisi"]].mean()
          .reindex(tk.groupby("bolum")["deger"].mean().sort_values(ascending=False).index))
    print("\nEn cok kayan 12 tanimlayici (|d| buyukten kucuge):")
    print(en.head(12).to_string())

    print("\n=== B) Rastgele protokol: halkasiz vs halkali test basarisi ===")
    rb = out[out["metrik_grubu"] == "rastgele_alt_kume_basarisi"]
    ps = rb.groupby(["bolum", "tohum"])[["roc_auc", "pr_auc", "pozitif_oran", "n"]].mean().reset_index()
    print(ps.groupby("bolum").agg(
        n_tohum=("tohum", "nunique"), n_molekul=("n", "mean"),
        roc_auc=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
        pr_auc=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
        pozitif_oran=("pozitif_oran", "mean")).to_string())
    # tohum duzeyinde eslesmis fark
    piv = ps.pivot(index="tohum", columns="bolum", values="roc_auc").dropna()
    if len(piv) > 1:
        fark = piv["halkasiz"] - piv["halkali"]
        from scipy import stats as st
        tt = st.ttest_rel(piv["halkasiz"], piv["halkali"])
        print("\nEslesmis fark (halkasiz - halkali) ROC: %+.4f +- %.4f, "
              "t=%.3f p=%.4f, n_tohum=%d"
              % (fark.mean(), fark.std(ddof=1), tt.statistic, tt.pvalue, len(piv)))

    print("\n=== Pozitiflerin halkasiz payi (tahlil basina) ===")
    pp = out[out["metrik_grubu"] == "pozitif_halkasiz_payi"]
    print(pp[["task", "n", "n_halkasiz", "halkasiz_oran"]].to_string(index=False))


if __name__ == "__main__":
    main()
