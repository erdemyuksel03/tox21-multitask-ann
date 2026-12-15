"""Tohum 0-4 (ilk kosular) ile tohum 5-9 (run_more_seeds.py) sonuclarini
birlestirir ve TUM esli testleri n=10 ile yeniden hesaplar.

Egitim YOK: yalnizca var olan results/*.csv dosyalarini okur.

NEDEN BIRLESTIRME BETIGI GEREKIYOR
----------------------------------
Ilk 5 tohum uc ayri betikten cikti (run_all.py, run_extra_models.py,
run_feature_full.py) ve her biri model adlarini kendi yerel semasiyla yazdi.
run_more_seeds.py ise hepsini tek bir (representation, model) semasinda
yazdi. Birlestirme, eski adlari yeni semaya cevirmekten ibarettir.

KRITIK: EGITIM BUTCESI ESLESMESI
--------------------------------
run_all.py:121 orijinal MLP-A'yi 150 epoch / patience 20 ile egitti; diger
tum MLP'ler 200/25 kullandi. run_more_seeds.py tek-gorevli kollari
C.SINGLETASK_MAX_EPOCHS=200 / PATIENCE=25 ile egitti. Bu yuzden orijinal
"MLP-A" satirlarinin tohum 5-9'da KARSILIGI YOKTUR ve birlestirmeye
ALINMAZ. Onun yerine run_extra_models.py'nin esit butceli "MLP-A-eq"
kolu kullanilir. Butce etkisinin kendisi daha once olculdu (+0.0003 ROC,
p=0.73), yani bu dislama sonuclari degistirmiyor; sadece karsilastirmayi
durust tutuyor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

OUT = "results"
METRICS = ["roc_auc", "pr_auc"]

# (kaynak dosya, kaynak model adi) -> (representation, model)
# Soldaki ad eski betiklerin yerel semasi, sagdaki birlesik sema.
RENAME = {
    ("per_seed_means", "MLP-B"):        ("Morgan-2048", "MLP-B"),
    ("per_seed_means", "MLP-C"):        ("Morgan+6tanim", "MLP-C"),
    ("per_seed_means", "RandomForest"): ("Morgan-2048", "RandomForest"),
    ("per_seed_means", "LogReg"):       ("Morgan-2048", "LogReg"),
    ("extra_per_seed_means", "MLP-A-eq"): ("Morgan-2048", "MLP-A-eq"),
    ("extra_per_seed_means", "MLP-D"):    ("Morgan+6tanim", "MLP-D"),
}
# per_seed_means icindeki "MLP-A" (150/20) ve "Majority" bilerek atlanir:
# ilkinin butcesi eslesmiyor, ikincisinin tohum 5-9'da karsiligi yok.
SKIP = {("per_seed_means", "MLP-A"), ("per_seed_means", "Majority")}

# feature_full: representation zaten dogru, model adlari da ayni.
# Yalnizca tohum 5-9'da da kosulan iki temsil alinir; atompair aileleri
# n=5'te kalir (bilerek: ana karsilastirmaya girmiyorlar).
FEATURE_REPS = ["desc_full", "morgan_r2_2048+desc_full"]


def load_seed_means() -> pd.DataFrame:
    parts = []

    for fname in ("per_seed_means", "extra_per_seed_means"):
        d = pd.read_csv(f"{OUT}/{fname}.csv")
        for src_model, grp in d.groupby("model"):
            key = (fname, src_model)
            if key in SKIP:
                continue
            if key not in RENAME:
                raise KeyError(f"{key} icin yeniden adlandirma kurali yok")
            rep, model = RENAME[key]
            g = grp.copy()
            g["representation"] = rep
            g["model"] = model
            parts.append(g[["representation", "model", "protocol", "split",
                            "seed"] + METRICS + ["f1"]])

    ff = pd.read_csv(f"{OUT}/feature_full_per_seed_means.csv")
    ff = ff[ff["representation"].isin(FEATURE_REPS)]
    parts.append(ff[["representation", "model", "protocol", "split",
                     "seed"] + METRICS + ["f1"]])

    new = pd.read_csv(f"{OUT}/seeds10_per_seed_means.csv")
    parts.append(new[["representation", "model", "protocol", "split",
                      "seed"] + METRICS + ["f1"]])

    out = pd.concat(parts, ignore_index=True)
    dup = out.duplicated(["representation", "model", "protocol", "split", "seed"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} yinelenen satir var:\n"
                         f"{out[dup].to_string()}")
    return out


def load_per_task() -> pd.DataFrame:
    parts = []
    cols = ["task", "n_pos", "representation", "model", "protocol", "split",
            "seed"] + METRICS

    for fname in ("per_task_results", "extra_per_task_results"):
        d = pd.read_csv(f"{OUT}/{fname}.csv")
        src = "per_seed_means" if fname == "per_task_results" else "extra_per_seed_means"
        for src_model, grp in d.groupby("model"):
            key = (src, src_model)
            if key in SKIP:
                continue
            rep, model = RENAME[key]
            g = grp.copy()
            g["representation"] = rep
            g["model"] = model
            parts.append(g[cols])

    ff = pd.read_csv(f"{OUT}/feature_full_per_task.csv")
    parts.append(ff[ff["representation"].isin(FEATURE_REPS)][cols])
    parts.append(pd.read_csv(f"{OUT}/seeds10_per_task.csv")[cols])
    return pd.concat(parts, ignore_index=True)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni duzeltmesi; monoton (kumulatif maksimum) uygulanir."""
    p = np.asarray(p, dtype=float)
    k = len(p)
    order = np.argsort(p)
    adj = np.empty(k)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (k - i) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def paired(a: pd.Series, b: pd.Series, level: str) -> dict:
    """Esli test. a ve b ayni anahtarla hizalanmis olmali."""
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).dropna().values
    n = len(d)
    if n < 2:
        return {"duzey": level, "n": n, "mean": np.nan, "std": np.nan,
                "kazanan": "-", "ci_lo": np.nan, "ci_hi": np.nan,
                "d_z": np.nan, "p_t": np.nan, "p_wilcoxon": np.nan}
    m, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    if sd == 0:
        t_p = 1.0
    else:
        t_p = float(stats.ttest_rel(a.loc[common], b.loc[common],
                                    nan_policy="omit").pvalue)
    try:
        w_p = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        w_p = np.nan
    return {"duzey": level, "n": n, "mean": m, "std": sd,
            "kazanan": f"{int((d > 0).sum())}/{n}",
            "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se,
            "d_z": m / sd if sd > 0 else np.nan,
            "p_t": t_p, "p_wilcoxon": w_p}


# (aile, etiket, (rep_a, model_a), (rep_b, model_b))
CONTRASTS = [
    ("A. PAYLASIM ETKISI (esit butce)",
     "parmak izi: MLP-B - MLP-A-eq",
     ("Morgan-2048", "MLP-B"), ("Morgan-2048", "MLP-A-eq")),
    ("A. PAYLASIM ETKISI (esit butce)",
     "parmak izi+6 tanim.: MLP-C - MLP-D",
     ("Morgan+6tanim", "MLP-C"), ("Morgan+6tanim", "MLP-D")),
    ("A. PAYLASIM ETKISI (esit butce)",
     "214 tanimlayici: MLP-B - MLP-A",
     ("desc_full", "MLP-B"), ("desc_full", "MLP-A")),
    ("A. PAYLASIM ETKISI (esit butce)",
     "parmak izi+214 tanim.: MLP-B - MLP-A",
     ("morgan_r2_2048+desc_full", "MLP-B"), ("morgan_r2_2048+desc_full", "MLP-A")),

    ("B. 6 TANIMLAYICI EKLEMENIN ETKISI",
     "cok-gorevli: MLP-C - MLP-B",
     ("Morgan+6tanim", "MLP-C"), ("Morgan-2048", "MLP-B")),
    ("B. 6 TANIMLAYICI EKLEMENIN ETKISI",
     "tek-gorevli: MLP-D - MLP-A-eq",
     ("Morgan+6tanim", "MLP-D"), ("Morgan-2048", "MLP-A-eq")),

    ("C. TEMSIL: 214 TANIMLAYICI vs PARMAK IZI",
     "cok-gorevli MLP: desc_full - morgan",
     ("desc_full", "MLP-B"), ("Morgan-2048", "MLP-B")),
    ("C. TEMSIL: 214 TANIMLAYICI vs PARMAK IZI",
     "tek-gorevli MLP: desc_full - morgan",
     ("desc_full", "MLP-A"), ("Morgan-2048", "MLP-A-eq")),
    ("C. TEMSIL: 214 TANIMLAYICI vs PARMAK IZI",
     "RF: desc_full - morgan",
     ("desc_full", "RF"), ("Morgan-2048", "RandomForest")),

    ("D. PARMAK IZI TANIMLAYICIYA EKLENINCE",
     "cok-gorevli MLP: morgan+desc - desc_full",
     ("morgan_r2_2048+desc_full", "MLP-B"), ("desc_full", "MLP-B")),
    ("D. PARMAK IZI TANIMLAYICIYA EKLENINCE",
     "tek-gorevli MLP: morgan+desc - desc_full",
     ("morgan_r2_2048+desc_full", "MLP-A"), ("desc_full", "MLP-A")),
    ("D. PARMAK IZI TANIMLAYICIYA EKLENINCE",
     "RF: morgan+desc - desc_full",
     ("morgan_r2_2048+desc_full", "RF"), ("desc_full", "RF")),

    ("E. ANN vs KLASIK",
     "parmak izi: MLP-B - RandomForest",
     ("Morgan-2048", "MLP-B"), ("Morgan-2048", "RandomForest")),
    ("E. ANN vs KLASIK",
     "parmak izi+6: MLP-C - RandomForest(morgan)",
     ("Morgan+6tanim", "MLP-C"), ("Morgan-2048", "RandomForest")),
    ("E. ANN vs KLASIK",
     "214 tanimlayici: MLP-B - RF",
     ("desc_full", "MLP-B"), ("desc_full", "RF")),
    ("E. ANN vs KLASIK",
     "parmak izi+214: MLP-B - RF",
     ("morgan_r2_2048+desc_full", "MLP-B"), ("morgan_r2_2048+desc_full", "RF")),
    ("E. ANN vs KLASIK",
     "parmak izi: RandomForest - LogReg",
     ("Morgan-2048", "RandomForest"), ("Morgan-2048", "LogReg")),
]


def series_by_seed(df: pd.DataFrame, key: tuple[str, str],
                   protocol: str, metric: str) -> pd.Series:
    rep, model = key
    s = df[(df["representation"] == rep) & (df["model"] == model)
           & (df["protocol"] == protocol) & (df["split"] == "test")]
    if s.empty:
        raise KeyError(f"{key} / {protocol} icin satir yok")
    return s.set_index("seed")[metric].sort_index()


def series_by_task(df: pd.DataFrame, key: tuple[str, str],
                   protocol: str, metric: str) -> pd.Series:
    """Gorev duzeyi: once her gorev icin 10 tohumun ortalamasi alinir."""
    rep, model = key
    s = df[(df["representation"] == rep) & (df["model"] == model)
           & (df["protocol"] == protocol) & (df["split"] == "test")]
    return s.groupby("task")[metric].mean().sort_index()


def main() -> None:
    sm = load_seed_means()
    pt = load_per_task()

    sm.to_csv(f"{OUT}/seeds10_merged_per_seed_means.csv", index=False)

    # --- tohum sayisi denetimi -------------------------------------------
    cnt = (sm[sm["split"] == "test"]
           .groupby(["representation", "model", "protocol"])["seed"]
           .nunique().reset_index(name="n_seeds"))
    print("=" * 86)
    print("TOHUM SAYISI DENETIMI (test)")
    print("=" * 86)
    print(cnt.to_string(index=False))
    eksik = cnt[cnt["n_seeds"] != 10]
    if len(eksik):
        print("\nUYARI: 10 tohumu olmayan hucreler:")
        print(eksik.to_string(index=False))

    # --- ozet -------------------------------------------------------------
    rows = []
    for (rep, model, proto, split), g in sm.groupby(
            ["representation", "model", "protocol", "split"]):
        r = {"representation": rep, "model": model, "protocol": proto,
             "split": split, "n_seeds": g["seed"].nunique()}
        for m in METRICS + ["f1"]:
            v = g[m].values
            n = len(v)
            sd = v.std(ddof=1) if n > 1 else np.nan
            tcrit = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
            r[f"{m}_mean"] = v.mean()
            r[f"{m}_std"] = sd
            r[f"{m}_ci_lo"] = v.mean() - tcrit * sd / np.sqrt(n) if n > 1 else np.nan
            r[f"{m}_ci_hi"] = v.mean() + tcrit * sd / np.sqrt(n) if n > 1 else np.nan
        rows.append(r)
    summary = pd.DataFrame(rows).sort_values(
        ["protocol", "split", "roc_auc_mean"], ascending=[True, True, False])
    summary.to_csv(f"{OUT}/seeds10_merged_summary.csv", index=False)

    print("\n" + "=" * 86)
    print("OZET -- test, 10 tohum (mean +- std, %95 GA)")
    print("=" * 86)
    for proto in ("scaffold", "random"):
        print(f"\n--- {proto} ---")
        t = summary[(summary["protocol"] == proto) & (summary["split"] == "test")]
        for _, r in t.iterrows():
            print(f"  {r['representation']:26s} {r['model']:13s} "
                  f"ROC {r['roc_auc_mean']:.4f} +- {r['roc_auc_std']:.4f} "
                  f"[{r['roc_auc_ci_lo']:.4f}, {r['roc_auc_ci_hi']:.4f}]   "
                  f"PR {r['pr_auc_mean']:.4f} +- {r['pr_auc_std']:.4f}  "
                  f"(n={int(r['n_seeds'])})")

    # --- esli testler ----------------------------------------------------
    trows = []
    for fam, label, ka, kb in CONTRASTS:
        for proto in ("scaffold", "random"):
            for met in METRICS:
                base = {"aile": fam, "karsilastirma": label,
                        "protocol": proto, "metrik": met}
                a = series_by_seed(sm, ka, proto, met)
                b = series_by_seed(sm, kb, proto, met)
                trows.append({**base, **paired(a, b, "tohum")})
                a2 = series_by_task(pt, ka, proto, met)
                b2 = series_by_task(pt, kb, proto, met)
                trows.append({**base, **paired(a2, b2, "gorev")})
    tests = pd.DataFrame(trows)

    # Holm her (aile, protokol, metrik, duzey) icinde ayri uygulanir:
    # aileler farkli sorulari yanitliyor, ortak bir hipotez kumesi degil.
    tests["p_holm"] = np.nan
    for _, idx in tests.groupby(["aile", "protocol", "metrik", "duzey"]).groups.items():
        tests.loc[idx, "p_holm"] = holm(tests.loc[idx, "p_t"].values)
    tests["anlamli"] = np.where(tests["p_holm"] < 0.05, "EVET", "-")
    # Proje onerisindeki kural: Holm-anlamli VE tum tohumlarda ayni yon.
    tests["proposal_kurali"] = np.where(
        (tests["p_holm"] < 0.05)
        & (tests["kazanan"].str.split("/").str[0]
           == tests["kazanan"].str.split("/").str[1]),
        "anlamli", "anlamsiz")
    tests.to_csv(f"{OUT}/seeds10_merged_paired_tests.csv", index=False)

    print("\n" + "=" * 86)
    print("ESLI TESTLER -- 10 tohum (duzey=tohum) ve 12 gorev (duzey=gorev)")
    print("=" * 86)
    for fam in tests["aile"].unique():
        print(f"\n### {fam}")
        for proto in ("scaffold", "random"):
            for met in METRICS:
                t = tests[(tests["aile"] == fam) & (tests["protocol"] == proto)
                          & (tests["metrik"] == met)]
                if t.empty:
                    continue
                print(f"  [{proto} / {met}]")
                for _, r in t.iterrows():
                    print(f"    {r['duzey']:6s} n={int(r['n']):2d} "
                          f"{r['karsilastirma']:42s} "
                          f"{r['mean']:+.4f}  {r['kazanan']:6s} "
                          f"GA[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] "
                          f"d_z={r['d_z']:+.2f} p={r['p_t']:.4f} "
                          f"p_Holm={r['p_holm']:.4f} {r['anlamli']}")

    # --- n=5 ile n=10 karsilastirmasi -------------------------------------
    print("\n" + "=" * 86)
    print("ILK 5 TOHUM vs SON 5 TOHUM vs HEPSI (test ROC-AUC)")
    print("Amac: yeni tohumlarin eskilerle tutarli olup olmadigini gormek.")
    print("=" * 86)
    t = sm[sm["split"] == "test"].copy()
    t["blok"] = np.where(t["seed"] < 5, "tohum0-4", "tohum5-9")
    piv = (t.pivot_table(index=["representation", "model", "protocol"],
                         columns="blok", values="roc_auc", aggfunc="mean")
           .reset_index())
    allm = (t.groupby(["representation", "model", "protocol"])["roc_auc"]
            .mean().reset_index(name="hepsi"))
    piv = piv.merge(allm, on=["representation", "model", "protocol"])
    piv["fark"] = piv["tohum5-9"] - piv["tohum0-4"]
    print(piv.to_string(index=False,
                        float_format=lambda x: f"{x:.4f}"))
    print(f"\n  |fark| ortalamasi: {piv['fark'].abs().mean():.4f}   "
          f"maks: {piv['fark'].abs().max():.4f}")
    # Iki blok arasinda sistematik kayma var mi? (eslesmiş t-testi)
    tt = stats.ttest_rel(piv["tohum5-9"], piv["tohum0-4"])
    print(f"  Blok farki icin esli t-testi: mean={piv['fark'].mean():+.4f} "
          f"p={tt.pvalue:.4f}  -> "
          f"{'SISTEMATIK KAYMA VAR' if tt.pvalue < 0.05 else 'sistematik kayma yok'}")

    print("\nYazildi: seeds10_merged_per_seed_means.csv, seeds10_merged_summary.csv, "
          "seeds10_merged_paired_tests.csv")


if __name__ == "__main__":
    main()
