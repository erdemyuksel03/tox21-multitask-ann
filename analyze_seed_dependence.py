# -*- coding: utf-8 -*-
"""Tohum bagimsizligi, stereoizomer tekillestirme ve Nadeau-Bengio duzeltmesi.

Bu betik YENIDEN EGITIM YAPMAZ. Yalnizca kaydedilmis bolmeleri (splits/),
temizlenmis veriyi ve mevcut eslesmis test sonuclarini okur.

Uc sey olcer:

1. TOHUM ORTUSMESI. Eslesmis t-testi, tohumlarin bagimsiz tekrarlar oldugunu
   varsayar. Tekrarli train/test ornekleme yapildiginda bu DOGRU DEGILDIR:
   tohumlarin test kumeleri molekul paylasir. Ortusme ne kadar buyukse varyans
   tahmini o kadar kucuk, p degerleri o kadar iyimser olur.

2. STEREOIZOMER TEKILLESTIRME. Tekillestirme kirality TASIYAN kanonik SMILES
   uzerinden yapilir. Bu yuzden yalnizca stereokimyada ayrisan molekuller ayri
   kayitlar olarak kalir ve random bolmede farkli bolumlere dusebilir. Iskelet
   bolmesi bundan etkilenmez, cunku Murcko iskeletleri kiraliteyi yoksayar.

3. NADEAU-BENGIO DUZELTMESI. Ortalamanin varyansini s^2/n yerine
   s^2 * (1/n + n_test/n_train) ile tahmin eder (Nadeau & Bengio 2003).
   Yalnizca duzey == "tohum" satirlarina uygulanir; duzey == "gorev"
   satirlarinda tekrar birimi tahlildir, tohum degil.

   UYARI: Nadeau-Bengio, bolmelerin RASTGELE yeniden ornekledigini varsayar,
   yani beklenen ortusme n_test/N kadardir. Asagidaki olcum, iskelet
   protokolunde gercek ortusmenin bundan cok daha yuksek oldugunu gosterir;
   yani duzeltme iskelet kolu icin HALA iyimserdir. Alt sinir olarak okuyun.

Cikti:
    results/seed_overlap.csv
    results/stereo_audit.csv
    results/seeds10_nadeau_bengio.csv
    reports/seed_dependence.md
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(ROOT, "splits")
RESULTS = os.path.join(ROOT, "results")
REPORTS = os.path.join(ROOT, "reports")
os.makedirs(REPORTS, exist_ok=True)     # taze klonda reports/ yoktur

PROTOCOLS = ["scaffold", "random"]
SPLIT_COL_CANDIDATES = ("split", "fold", "set")


# --------------------------------------------------------------------------
def _read_split(protocol: str, seed: int) -> pd.Series | None:
    path = os.path.join(SPLITS, f"split_{protocol}_seed{seed}.csv")
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    col = next(c for c in d.columns if c.lower() in SPLIT_COL_CANDIDATES)
    return d[col].astype(str).str.lower()


def measure_overlap() -> pd.DataFrame:
    """Tohum ciftleri arasinda paylasilan test molekulu orani."""
    rows = []
    for proto in PROTOCOLS:
        test_sets, n_total = {}, None
        for seed in range(10):
            s = _read_split(proto, seed)
            if s is None:
                continue
            n_total = len(s)
            test_sets[seed] = set(np.flatnonzero((s == "test").to_numpy()))
        if len(test_sets) < 2:
            continue
        seeds = sorted(test_sets)
        n_test = len(test_sets[seeds[0]])
        ratios = []
        for a, b in itertools.combinations(seeds, 2):
            inter = len(test_sets[a] & test_sets[b])
            ratios.append(inter / n_test)
            rows.append({"protocol": proto, "seed_a": a, "seed_b": b,
                         "kesisim": inter, "oran": inter / n_test})
        # rastgele yeniden ornekleme olsaydi beklenen ortusme: n_test / N
        beklenen = n_test / n_total
        print(f"  {proto:9s} n_test={n_test:4d}  cift={len(ratios):3d}  "
              f"olculen ort={np.mean(ratios):.3f}  beklenen(rastgele)={beklenen:.3f}"
              f"  -> {np.mean(ratios) / beklenen:.1f}x")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def audit_stereo() -> pd.DataFrame:
    """Stereokimya cikarilinca kac molekul cakisiyor, bolmelere nasil dagiliyor."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    clean = pd.read_csv(os.path.join(RESULTS, "clean_dataset.csv"))
    smi_col = next(c for c in clean.columns if "smiles" in c.lower())

    flat = []
    for smi in clean[smi_col]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            flat.append(None)
            continue
        Chem.RemoveStereochemistry(mol)
        flat.append(Chem.MolToSmiles(mol))
    clean["_flat"] = flat

    n_mol = len(clean)
    n_flat = clean["_flat"].nunique()
    print(f"  molekul={n_mol}  stereosuz benzersiz yapi={n_flat}  "
          f"stereo-ikiz={n_mol - n_flat}")

    rows = []
    for proto in PROTOCOLS:
        s = _read_split(proto, 0)
        if s is None:
            continue
        tmp = clean.assign(_split=s.to_numpy())
        per_group = tmp.groupby("_flat")["_split"]
        spanning = per_group.nunique()
        n_spanning = int((spanning > 1).sum())
        n_mol_spanning = int(tmp["_flat"].isin(spanning[spanning > 1].index).sum())
        train_test = int(per_group.apply(
            lambda v: ("train" in set(v)) and ("test" in set(v))).sum())
        rows.append({"protocol": proto, "seed": 0,
                     "molekul": n_mol, "stereosuz_yapi": n_flat,
                     "stereo_ikiz": n_mol - n_flat,
                     "birden_fazla_bolmeye_yayilan_yapi": n_spanning,
                     "bu_yapilardaki_molekul": n_mol_spanning,
                     "train_ve_test_te_birden": train_test})
        print(f"  {proto:9s} yayilan yapi={n_spanning:3d} "
              f"({n_mol_spanning} molekul)  train&test={train_test}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    k = len(p)
    order = np.argsort(p)
    adj = np.empty(k)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (k - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def nadeau_bengio(n_train: int, n_test: int) -> pd.DataFrame:
    src = os.path.join(RESULTS, "seeds10_merged_paired_tests.csv")
    d = pd.read_csv(src)
    seed_level = d["duzey"] == "tohum"
    ratio = n_test / n_train

    out = d.copy()
    out["p_t_nb"] = np.nan
    out["se_carpani"] = np.nan

    for i in d.index[seed_level]:
        n = int(d.at[i, "n"])
        s = float(d.at[i, "std"])
        m = float(d.at[i, "mean"])
        se_plain = s / np.sqrt(n)
        se_nb = s * np.sqrt(1.0 / n + ratio)
        if se_nb <= 0:
            continue
        t_nb = m / se_nb
        out.at[i, "p_t_nb"] = 2 * stats.t.sf(abs(t_nb), df=n - 1)
        out.at[i, "se_carpani"] = se_nb / se_plain

    # Holm, orijinaliyle AYNI gruplama icinde yeniden uygulanir
    out["p_holm_nb"] = np.nan
    for _, g in out[seed_level].groupby(["aile", "protocol", "metrik", "duzey"]):
        out.loc[g.index, "p_holm_nb"] = holm(g["p_t_nb"].to_numpy())

    sig_old = seed_level & (out["p_holm"] < 0.05)
    sig_new = seed_level & (out["p_holm_nb"] < 0.05)
    print(f"  SE carpani = {out.loc[seed_level, 'se_carpani'].iloc[0]:.4f}")
    print(f"  Holm sonrasi anlamli: {int(sig_old.sum())} -> {int(sig_new.sum())}")
    out["nb_dusen"] = sig_old & ~sig_new
    return out


# --------------------------------------------------------------------------
def main() -> None:
    print("1) Tohum ortusmesi")
    overlap = measure_overlap()
    overlap.to_csv(os.path.join(RESULTS, "seed_overlap.csv"),
                   index=False, encoding="utf-8")

    print("\n2) Stereoizomer denetimi")
    stereo = audit_stereo()
    stereo.to_csv(os.path.join(RESULTS, "stereo_audit.csv"),
                  index=False, encoding="utf-8")

    print("\n3) Nadeau-Bengio duzeltmesi")
    leak = pd.read_csv(os.path.join(RESULTS, "seeds10_leakage.csv"))
    sc = leak[leak.protocol == "scaffold"].iloc[0]
    nb = nadeau_bengio(int(sc.n_train), int(sc.n_test))
    nb.to_csv(os.path.join(RESULTS, "seeds10_nadeau_bengio.csv"),
              index=False, encoding="utf-8")

    # --- kisa markdown ozeti ---
    dusen = nb[nb["nb_dusen"]]
    kalan = nb[(nb["duzey"] == "tohum") & (nb["p_holm_nb"] < 0.05)]
    cols = ["aile", "karsilastirma", "protocol", "metrik", "mean",
            "kazanan", "p_holm", "p_holm_nb"]
    lines = [
        "# Tohum bagimliligi ve Nadeau-Bengio duzeltmesi", "",
        "Uretildi: `analyze_seed_dependence.py`. Yeniden egitim icermez.", "",
        "## 1. Tohumlar bagimsiz degil", "",
        overlap.groupby("protocol")["oran"]
               .agg(["count", "mean", "min", "max"]).round(4).to_markdown(), "",
        "## 2. Stereoizomer tekillestirme", "",
        stereo.to_markdown(index=False), "",
        "## 3. Duzeltmeden sonra anlamliligini yitiren sonuclar", "",
        dusen[cols].round(4).to_markdown(index=False), "",
        f"Tohum duzeyinde Holm sonrasi anlamli sonuc sayisi "
        f"{int(((nb.duzey=='tohum') & (nb.p_holm<0.05)).sum())} -> {len(kalan)}.", "",
    ]
    with open(os.path.join(REPORTS, "seed_dependence.md"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    print("\nYazildi:")
    for p in ["results/seed_overlap.csv", "results/stereo_audit.csv",
              "results/seeds10_nadeau_bengio.csv", "reports/seed_dependence.md"]:
        print("  ", p)


if __name__ == "__main__":
    main()
