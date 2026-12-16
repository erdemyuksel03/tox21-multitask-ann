"""Olasilik kalibrasyonu: Brier, ECE, Platt ve isotonic yeniden olcekleme.

Rapor olasilik ciktilarini yorumluyor ama hicbir yerde kalibre olup olmadigini
olcmuyor. Bu betik mevcut .npz tahminlerinden -- yeniden egitim YAPMADAN --
sunlari hesaplar:

  * Brier skoru ve ECE (10 esit SAYILI kutu, yani esit frekansli kutular),
    tahlil basina ve 12 tahlil ortalamasi
  * ortalama tahmin edilen olasilik ile gercek pozitif oraninin karsilastirmasi
    (sistematik asiri/eksik guven)
  * Platt olceklemesi: PARAMETRELER YALNIZCA VALIDATION bolumunde ogrenilir,
    sonra teste uygulanir. Platt monoton artan bir donusumdur; bu yuzden
    ROC-AUC ve PR-AUC'nin DEGISMEDIGI sayiyla dogrulanir (delta ~ 1e-12).
    Degisiyorsa hesapta hata vardir.
  * Isotonic regresyon: validation'da ogrenilir, teste tasinir. Isotonic yalnizca
    azalmayan bir donusumdur, yani esitleme (tie) yaratabilir; bu yuzden
    siralamayi KISMEN bozar ve ROC/PR'i DUSUREBILIR. Zarar verip vermedigi
    olculur.

Modeller: RF/morgan+desc (10 tohum), MLP-B/morgan+desc (10 tohum),
GNN-B (5 tohum). Her ikisi de iskelet ve rastgele protokolde.

Ciktilar:
  results/calibration_metrics.csv
"""

import io
import os
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "results"
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
N_KUTU = 10
EPS = 1e-6

# (etiket, npz anahtari, tohum0-4 kalibi, tohum5-9 kalibi veya None)
MODELLER = [
    ("RF/morgan+desc", "RF",
     "feature_full_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz",
     "seeds10_feature_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz"),
    ("MLP-B/morgan+desc", "MLP-B",
     "feature_full_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz",
     "seeds10_feature_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz"),
    ("GNN-B", "GNN-B", "gnn_predictions_{p}_seed{s}.npz", None),
]


def ece_esit_sayili(y, p, n_kutu=N_KUTU):
    """Esit SAYILI (equal-count / quantile) kutularla beklenen kalibrasyon hatasi."""
    n = len(y)
    sira = np.argsort(p, kind="mergesort")
    ys, ps = y[sira], p[sira]
    kenar = np.linspace(0, n, n_kutu + 1).astype(int)
    ece = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        if b <= a:
            continue
        ece += (b - a) / n * abs(ps[a:b].mean() - ys[a:b].mean())
    return float(ece)


def kuresel_etiketler():
    """clean_dataset.csv'den (y, mask); GNN dosyalarinda y_valid eksik oldugu
    icin valid_idx ile geri kurmakta kullanilir. Satir sirasi .npz indeks
    dizileriyle birebir hizalidir (y_test uzerinde dogrulanir)."""
    df = pd.read_csv("%s/clean_dataset.csv" % RES)
    Y = df[TASKS].values.astype(float)
    return np.nan_to_num(Y, nan=0.0), (~np.isnan(Y)).astype(float)


YGLOB, MGLOB = kuresel_etiketler()


def main():
    satirlar = []
    for ad, anahtar, t04, t59 in MODELLER:
        tohumlar = range(10) if t59 else range(5)
        for protokol in ["scaffold", "random"]:
            for tohum in tohumlar:
                tmpl = t04 if tohum <= 4 else t59
                p = "%s/%s" % (RES, tmpl.format(p=protokol, s=tohum))
                if not os.path.exists(p):
                    print("  ! dosya yok:", p)
                    continue
                d = np.load(p)
                if "%s_test" % anahtar not in d.files:
                    print("  ! anahtar yok: %s %s" % (anahtar, p))
                    continue
                s_va = np.asarray(d["%s_valid" % anahtar], dtype=float)
                s_te = np.asarray(d["%s_test" % anahtar], dtype=float)
                if "y_valid" in d.files:
                    y_va, m_va = d["y_valid"], d["mask_valid"]
                else:
                    # GNN dosyalarinda y_valid yok; clean_dataset.csv'den
                    # valid_idx ile geri kurulur. Bu kurulumun dogrulugu
                    # y_test/mask_test uzerinde ayrica dogrulanir (asagida).
                    vi = d["valid_idx"]
                    y_va, m_va = YGLOB[vi], MGLOB[vi]
                    assert np.array_equal(YGLOB[d["test_idx"]], d["y_test"].astype(float)), \
                        "clean_dataset.csv indeksi npz ile hizali degil: %s" % p
                    assert np.array_equal(MGLOB[d["test_idx"]], d["mask_test"].astype(float)), \
                        "clean_dataset.csv maskesi npz ile hizali degil: %s" % p
                y_te, m_te = d["y_test"], d["mask_test"]
                for j, t in enumerate(TASKS):
                    va = m_va[:, j] > 0.5
                    te = m_te[:, j] > 0.5
                    yv, pv = y_va[va, j].astype(int), s_va[va, j]
                    yt, pt = y_te[te, j].astype(int), s_te[te, j]
                    if len(np.unique(yv)) < 2 or len(np.unique(yt)) < 2:
                        continue
                    roc0 = roc_auc_score(yt, pt)
                    pr0 = average_precision_score(yt, pt)

                    # --- Platt: validation'da ogren, teste uygula ---
                    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
                    lr.fit(pv.reshape(-1, 1), yv)
                    pt_platt = lr.predict_proba(pt.reshape(-1, 1))[:, 1]
                    egim = float(lr.coef_[0, 0])
                    roc_p = roc_auc_score(yt, pt_platt)
                    pr_p = average_precision_score(yt, pt_platt)

                    # --- Isotonic: validation'da ogren, teste tasi ---
                    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                    iso.fit(pv, yv)
                    pt_iso = np.clip(iso.predict(pt), EPS, 1 - EPS)
                    roc_i = roc_auc_score(yt, pt_iso)
                    pr_i = average_precision_score(yt, pt_iso)

                    satirlar.append(dict(
                        model=ad, protokol=protokol, tohum=tohum, task=t,
                        n_test=int(te.sum()), n_pozitif=int(yt.sum()),
                        gercek_pozitif_oran=float(yt.mean()),
                        ort_tahmin_ham=float(pt.mean()),
                        ort_tahmin_platt=float(pt_platt.mean()),
                        ort_tahmin_iso=float(pt_iso.mean()),
                        brier_ham=brier_score_loss(yt, np.clip(pt, 0, 1)),
                        brier_platt=brier_score_loss(yt, pt_platt),
                        brier_iso=brier_score_loss(yt, pt_iso),
                        ece_ham=ece_esit_sayili(yt, pt),
                        ece_platt=ece_esit_sayili(yt, pt_platt),
                        ece_iso=ece_esit_sayili(yt, pt_iso),
                        roc_ham=roc0, roc_platt=roc_p, roc_iso=roc_i,
                        pr_ham=pr0, pr_platt=pr_p, pr_iso=pr_i,
                        d_roc_platt=roc_p - roc0, d_pr_platt=pr_p - pr0,
                        d_roc_iso=roc_i - roc0, d_pr_iso=pr_i - pr0,
                        platt_egim=egim, platt_monoton_artan=bool(egim > 0),
                        iso_tekil_deger=int(len(np.unique(pt_iso))),
                    ))

    df = pd.DataFrame(satirlar)
    say = ["gercek_pozitif_oran", "ort_tahmin_ham", "ort_tahmin_platt",
           "ort_tahmin_iso", "brier_ham", "brier_platt", "brier_iso",
           "ece_ham", "ece_platt", "ece_iso", "roc_ham", "roc_platt", "roc_iso",
           "pr_ham", "pr_platt", "pr_iso", "d_roc_platt", "d_pr_platt",
           "d_roc_iso", "d_pr_iso", "iso_tekil_deger"]
    per_task = (df.groupby(["model", "protokol", "task"])[say].mean().reset_index())
    per_task["n_tohum"] = df.groupby(["model", "protokol", "task"])["tohum"].nunique().values
    per_task["kapsam"] = "tahlil"
    ps = df.groupby(["model", "protokol", "tohum"])[say].mean().reset_index()
    ort = ps.groupby(["model", "protokol"])[say].mean().reset_index()
    ort["n_tohum"] = ps.groupby(["model", "protokol"])["tohum"].nunique().values
    ort["task"] = "ORTALAMA-12"
    ort["kapsam"] = "ortalama"
    out = pd.concat([per_task, ort], ignore_index=True)
    out.to_csv("%s/calibration_metrics.csv" % RES, index=False)
    print("[yazildi] calibration_metrics.csv satir =", len(out))

    # --- Monotonluk denetimi: Platt ROC/PR'i DEGISTIRMEMELI ---
    mx_roc = df["d_roc_platt"].abs().max()
    mx_pr = df["d_pr_platt"].abs().max()
    print("\n=== DENETIM: Platt monoton mu? ===")
    print("Tum Platt egimleri pozitif mi? ", bool(df["platt_monoton_artan"].all()),
          " (en kucuk egim = %.4g)" % df["platt_egim"].min())
    print("maks |ROC degisimi| = %.3e" % mx_roc)
    print("maks |PR  degisimi| = %.3e" % mx_pr)
    print("Sonuc:", "GECTI - siralama degismiyor" if max(mx_roc, mx_pr) < 1e-9
          else "DIKKAT - siralama degisti, incelenmeli")
    kotu = df[df["d_roc_platt"].abs() > 1e-9]
    if len(kotu):
        print(kotu[["model", "protokol", "tohum", "task", "platt_egim",
                    "d_roc_platt", "d_pr_platt"]].to_string(index=False))

    print("\n=== 12 tahlil ortalamasi ===")
    print(ort[["model", "protokol", "n_tohum", "gercek_pozitif_oran",
               "ort_tahmin_ham", "brier_ham", "brier_platt", "brier_iso",
               "ece_ham", "ece_platt", "ece_iso"]].to_string(index=False))
    print("\n=== Isotonic'in siralamaya zarari (ortalama delta) ===")
    print(ort[["model", "protokol", "roc_ham", "roc_iso", "d_roc_iso",
               "pr_ham", "pr_iso", "d_pr_iso", "iso_tekil_deger"]].to_string(index=False))
    print("\n=== Tahlil basina, RF/morgan+desc, iskelet ===")
    m = per_task[(per_task["model"] == "RF/morgan+desc") & (per_task["protokol"] == "scaffold")]
    print(m[["task", "gercek_pozitif_oran", "ort_tahmin_ham", "brier_ham",
             "ece_ham", "ece_platt", "ece_iso"]].to_string(index=False))


if __name__ == "__main__":
    main()
