"""Tahlil basina paylasim kazanci (cok-gorevli eksi tek-gorevli) ve pozitif
sayisiyla iliskisi.

Ne uretir:
  results/sharing_gain_per_task.csv  -- her (temsil, model cifti, protokol,
      metrik, tohum kumesi, ortalama alma sirasi) kombinasyonu icin 12 tahlilin
      kazanci, std, ayni yondeki tohum sayisi ve kombinasyonun Spearman rho/p
      degerleri.
  results/sharing_gain_rho_summary.csv -- her kombinasyon icin tek satirlik
      rho/p ozeti ve makaledeki Sekil 3 ile karsilastirma.

Girdiler (hepsi results/ altinda, yalnizca okunur):
  feature_full_per_task.csv      tohum 0-4, MLP-A/MLP-B/RF, 4 temsil
  seeds10_per_task.csv           tohum 5-9, tum modeller
  per_task_results.csv           tohum 0-4, MLP-A/MLP-B/MLP-C/LogReg/RF
  extra_per_task_results.csv     tohum 0-4, MLP-A-eq/MLP-D
  combined_per_task.csv          tohum 0-4, GNN dahil birlesik dosya
  task_stats.csv                 tahlil basina pozitif sayisi

Not: per_task_results.csv ve extra_per_task_results.csv dosyalarinda temsil
sutunu yoktur; README.md (satir 226-229) uyarinca MLP-A/MLP-B/MLP-A-eq/LogReg/
RandomForest -> Morgan-2048, MLP-C/MLP-D -> Morgan+6tanim olarak etiketlenir.
Bu etiketleme seeds10_per_task.csv'deki model-temsil eslesmesiyle uyumludur.
"""

import io
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "results"
TEK_GOREVLI = ["MLP-A", "MLP-A-eq", "MLP-D"]
COK_GOREVLI = ["MLP-B", "MLP-C"]

# per_task_results.csv / extra_per_task_results.csv icin temsil etiketi
REP_MAP = {
    "MLP-A": "Morgan-2048",
    "MLP-B": "Morgan-2048",
    "MLP-A-eq": "Morgan-2048",
    "LogReg": "Morgan-2048",
    "RandomForest": "Morgan-2048",
    "MLP-C": "Morgan+6tanim",
    "MLP-D": "Morgan+6tanim",
}

# Makaledeki Sekil 3'un 12 noktasi (tahlil, pozitif sayisi, kazanc)
SEKIL3 = {
    "NR-PPAR-gamma": (179, 0.0441),
    "NR-AR-LBD": (233, 0.0269),
    "SR-ATAD5": (260, 0.0033),
    "NR-Aromatase": (279, 0.0110),
    "NR-AR": (299, 0.0308),
    "NR-ER-LBD": (339, 0.0074),
    "SR-HSE": (359, -0.0139),
    "SR-p53": (414, 0.0167),
    "NR-AhR": (750, -0.0113),
    "NR-ER": (763, -0.0137),
    "SR-MMP": (889, -0.0051),
    "SR-ARE": (904, 0.0018),
}
SEKIL3_RHO = -0.685
# Spearman rho = 1 - 6S/(n(n^2-1)); n=12 -> S = 286*(1-rho).
# rho = -0.685 <-> S = 482 (tam sayi). Bu yuzden sira orutusunu S ile araniyoruz.
SEKIL3_S = 482


def _oku(ad, rep_map=None):
    d = pd.read_csv("%s/%s.csv" % (RES, ad))
    if "representation" not in d.columns:
        d = d.copy()
        d["representation"] = d["model"].map(rep_map)
    d["kaynak"] = ad
    return d[["task", "roc_auc", "pr_auc", "representation", "model",
              "protocol", "seed", "split", "kaynak"]]


def uzun_tablo():
    """Tum per-task dosyalarini tek uzun tabloda birlestirir (yalnizca test)."""
    parcalar = [
        _oku("feature_full_per_task"),
        _oku("seeds10_per_task"),
        _oku("per_task_results", REP_MAP),
        _oku("extra_per_task_results", REP_MAP),
        _oku("combined_per_task", REP_MAP),
    ]
    d = pd.concat(parcalar, ignore_index=True)
    d = d[d["split"] == "test"].copy()
    # RF iki adla geciyor; paylasim kazancinda kullanilmiyor ama tekillestirelim
    d["model"] = d["model"].replace({"RF": "RF", "RandomForest": "RandomForest"})
    # combined_per_task, per_task_results'in kopyasini icerir -> yinelenenleri at
    d = d.drop_duplicates(subset=["task", "representation", "model", "protocol",
                                  "seed", "split"], keep="first")
    return d


def tohum_kumeleri():
    return {
        "s0-9": list(range(10)),
        "s0-4": list(range(5)),
        "s5-9": list(range(5, 10)),
    }


def kazanc_hesapla(d, rep, cok, tek, protokol, metrik, tohumlar, sira):
    """Bir kombinasyon icin tahlil basina kazanci dondurur.

    sira = 'tohum_basina_fark' : her tohumda fark alinir, sonra ortalanir
    sira = 'ortalama_farki'    : once tohum ortalamasi, sonra fark
    Dengeli tasarimda ikisi ayni cikar; dengesizse farklidir.
    """
    alt = d[(d["representation"] == rep) & (d["protocol"] == protokol)
            & (d["seed"].isin(tohumlar))]
    a = alt[alt["model"] == cok].set_index(["task", "seed"])[metrik]
    b = alt[alt["model"] == tek].set_index(["task", "seed"])[metrik]
    ortak = a.index.intersection(b.index)
    if len(ortak) == 0:
        return None
    a, b = a.loc[ortak], b.loc[ortak]
    fark = (a - b).rename("fark").reset_index()
    n_tohum = fark["seed"].nunique()
    if fark["task"].nunique() != 12:
        return None
    g = fark.groupby("task")["fark"]
    out = pd.DataFrame({
        "kazanc_tohum_basina": g.mean(),
        "std": g.std(ddof=1),
        "n_tohum": g.size(),
        "n_pozitif_yonde": g.apply(lambda s: int((s > 0).sum())),
    })
    if sira == "ortalama_farki":
        ma = a.groupby("task").mean()
        mb = b.groupby("task").mean()
        out["kazanc"] = ma - mb
    else:
        out["kazanc"] = out["kazanc_tohum_basina"]
    out = out.drop(columns=["kazanc_tohum_basina"])
    out["toplam_tohum"] = n_tohum
    return out.reset_index()


def main():
    d = uzun_tablo()
    ts = pd.read_csv("%s/task_stats.csv" % RES).set_index("task")
    poz = ts["n_positive"]
    poz_sira = stats.rankdata(poz.reindex(sorted(poz.index)).values)

    # Sekil 3'un pozitif sayilari task_stats ile tutuyor mu?
    for t, (p, _) in SEKIL3.items():
        assert int(poz[t]) == p, (t, p, poz[t])
    print("[ok] Sekil 3'teki 12 pozitif sayisi task_stats.csv ile birebir ayni.")

    ciftler = [(c, t) for c in COK_GOREVLI for t in TEK_GOREVLI]
    satirlar, ozet = [], []
    for rep in sorted(d["representation"].dropna().unique()):
        for cok, tek in ciftler:
            for protokol in ["scaffold", "random"]:
                for metrik in ["roc_auc", "pr_auc"]:
                    for kume_ad, tohumlar in tohum_kumeleri().items():
                        for sira in ["tohum_basina_fark", "ortalama_farki"]:
                            r = kazanc_hesapla(d, rep, cok, tek, protokol,
                                               metrik, tohumlar, sira)
                            if r is None:
                                continue
                            r = r.sort_values("task").reset_index(drop=True)
                            r["n_pozitif"] = r["task"].map(poz).astype(int)
                            rho, p = stats.spearmanr(r["n_pozitif"], r["kazanc"])
                            kaz_sira = stats.rankdata(r["kazanc"].values)
                            S = int(round(((poz_sira - kaz_sira) ** 2).sum()))
                            r.insert(0, "temsil", rep)
                            r.insert(1, "model_cifti", "%s - %s" % (cok, tek))
                            r.insert(2, "protokol", protokol)
                            r.insert(3, "metrik", metrik)
                            r.insert(4, "tohum_kumesi", kume_ad)
                            r.insert(5, "ortalama_sirasi", sira)
                            r["spearman_rho"] = rho
                            r["spearman_p"] = p
                            satirlar.append(r)
                            # Sekil 3 ile sayisal yakinlik
                            sapma = max(abs(r.set_index("task")["kazanc"][t]
                                            - SEKIL3[t][1]) for t in SEKIL3)
                            ozet.append({
                                "temsil": rep,
                                "model_cifti": "%s - %s" % (cok, tek),
                                "protokol": protokol,
                                "metrik": metrik,
                                "tohum_kumesi": kume_ad,
                                "ortalama_sirasi": sira,
                                "toplam_tohum": int(r["toplam_tohum"].iloc[0]),
                                "spearman_rho": rho,
                                "spearman_p": p,
                                "sira_S": S,
                                "sira_sekil3_ile_ayni": bool(S == SEKIL3_S),
                                "maks_mutlak_sapma": sapma,
                                "ortalama_kazanc": r["kazanc"].mean(),
                            })

    tum = pd.concat(satirlar, ignore_index=True)
    kol = ["temsil", "model_cifti", "protokol", "metrik", "tohum_kumesi",
           "ortalama_sirasi", "toplam_tohum", "task", "n_pozitif", "kazanc",
           "std", "n_tohum", "n_pozitif_yonde", "spearman_rho", "spearman_p"]
    tum[kol].to_csv("%s/sharing_gain_per_task.csv" % RES, index=False)
    oz = pd.DataFrame(ozet).sort_values("maks_mutlak_sapma")
    oz.to_csv("%s/sharing_gain_rho_summary.csv" % RES, index=False)
    print("[yazildi] sharing_gain_per_task.csv  satir =", len(tum))
    print("[yazildi] sharing_gain_rho_summary.csv  satir =", len(oz))

    print("\n=== Sekil 3'e sayisal olarak en yakin 10 kombinasyon ===")
    print(oz.head(10).to_string(index=False))

    print("\n=== Sira orutusu Sekil 3 ile AYNI olanlar (S = 482, rho = -0.685) ===")
    esl = oz[oz["sira_sekil3_ile_ayni"]]
    if len(esl) == 0:
        print("BULUNAMADI: hicbir kombinasyon Sekil 3'un sira orutusunu vermiyor.")
    else:
        print(esl.to_string(index=False))

    print("\n=== Bilinen uc aday ===")
    for ad, filt in [
        ("Parmak izi kolu, MLP-B - MLP-A-eq, 10 tohum",
         dict(temsil="Morgan-2048", model_cifti="MLP-B - MLP-A-eq",
              tohum_kumesi="s0-9")),
        ("desc_full kolu, MLP-B - MLP-A, 10 tohum",
         dict(temsil="desc_full", model_cifti="MLP-B - MLP-A",
              tohum_kumesi="s0-9")),
        ("morgan+desc kolu, MLP-B - MLP-A, 10 tohum",
         dict(temsil="morgan_r2_2048+desc_full", model_cifti="MLP-B - MLP-A",
              tohum_kumesi="s0-9")),
    ]:
        m = oz.copy()
        for k, v in filt.items():
            m = m[m[k] == v]
        m = m[(m["protocol"] if "protocol" in m else m["protokol"]) == "scaffold"]
        m = m[m["metrik"] == "roc_auc"]
        print("\n--", ad)
        print(m[["ortalama_sirasi", "toplam_tohum", "spearman_rho",
                 "spearman_p", "sira_S", "maks_mutlak_sapma"]].to_string(index=False))

    print("\n=== rho degeri -0.685'e en yakin 10 kombinasyon ===")
    oz2 = oz.copy()
    oz2["rho_sapma"] = (oz2["spearman_rho"] - SEKIL3_RHO).abs()
    print(oz2.sort_values("rho_sapma").head(10)[
        ["temsil", "model_cifti", "protokol", "metrik", "tohum_kumesi",
         "ortalama_sirasi", "spearman_rho", "spearman_p", "sira_S"]
    ].to_string(index=False))

    # En yakin kombinasyonun 12 noktasini Sekil 3 ile yan yana bas
    en = oz.iloc[0]
    sec = tum[(tum["temsil"] == en["temsil"])
              & (tum["model_cifti"] == en["model_cifti"])
              & (tum["protokol"] == en["protokol"])
              & (tum["metrik"] == en["metrik"])
              & (tum["tohum_kumesi"] == en["tohum_kumesi"])
              & (tum["ortalama_sirasi"] == en["ortalama_sirasi"])]
    print("\n=== En yakin kombinasyonun 12 noktasi vs Sekil 3 ===")
    print(en[["temsil", "model_cifti", "protokol", "metrik", "tohum_kumesi",
              "ortalama_sirasi"]].to_string())
    k = sec.set_index("task")["kazanc"]
    for t, (p, g) in sorted(SEKIL3.items(), key=lambda x: x[1][0]):
        print("  %-14s poz=%3d  sekil3=%+.4f  hesap=%+.4f  fark=%+.4f"
              % (t, p, g, k[t], k[t] - g))


if __name__ == "__main__":
    main()
