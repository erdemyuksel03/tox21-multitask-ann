"""Kuyruk B — gorev gruplamasi: paylasim 12 gorev yerine ALT GRUPLARDA ise yarar mi?

Hipotez (raporun Tartisma bolumunden): 12 gorevin tamamini tek bir govdeye baglamak
birbiriyle yarisan gradyanlar uretiyor. Tox21'in tahlilleri iki mekanizma grubuna
ayrilir -- nukleer reseptor (NR, 7 tahlil) ve stres yaniti (SR, 5 tahlil). Grup ICI
paylasim, grup ARASI paylasimdan verimli olabilir.

Kritik kontrol: MLP-G-rand
--------------------------
Gruplama yardim ederse, bunun nedeni gruplarin KIMYASAL olarak anlamli olmasi mi,
yoksa sadece her govdenin daha AZ gorev tasimasi mi? Bunu ayirmak icin ayni
7+5 bolunmesi RASTGELE de yapilir. Rastgele gruplama da ayni kadar yardim ediyorsa,
kazanc "ilgili gorevler" degil yalnizca "daha az gorev" demektir. Bu kontrol
olmadan sonuc yorumlanamaz.

Protokol: hiperparametreler MLP-B'den DEGISTIRILMEDEN alinir (ayri ayar yapilmaz;
bu, gruplu degiskene karsi muhafazakar bir secimdir ve sinirlama olarak yazilir).
Bolmeler splits/ altindaki MEVCUT dosyalardan okunur -> mevcut tum modellerle
seed bazinda eslestirilebilir.

Ciktilar:
    results/groups_per_task.csv
    results/groups_per_seed_means.csv
    results/groups_summary.csv
    results/groups_paired_tests.csv
    results/groups_predictions_<rep>_<variant>_<protocol>_seed<seed>.npz
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.evaluate import evaluate_split, pick_thresholds
from src.features import morgan_matrix
from src.features_extra import build_prepared
from src.gnn_train import load_existing_split
from src.train import MLPConfig, train_multitask_mlp

NR = [t for t in TASKS if t.startswith("NR-")]
SR = [t for t in TASKS if t.startswith("SR-")]
REPS = ["morgan", "desc_full"]
VARIANTS = ["nrsr", "rand"]


def group_indices(variant: str, seed: int) -> list[list[int]]:
    """Gorev indekslerini iki gruba ayir."""
    if variant == "nrsr":
        return [[TASKS.index(t) for t in NR], [TASKS.index(t) for t in SR]]
    # rastgele: ayni boyutlarda (7 + 5) ama iceriği karisik
    rng = np.random.default_rng(90_000 + seed)
    perm = rng.permutation(len(TASKS))
    return [sorted(perm[:len(NR)].tolist()), sorted(perm[len(NR):].tolist())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--protocols", nargs="*", default=C.PROTOCOLS)
    ap.add_argument("--reps", nargs="*", default=REPS)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    t_start = time.time()
    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    y, mask = label_matrix(df)
    print(f"NR grubu ({len(NR)}): {', '.join(NR)}")
    print(f"SR grubu ({len(SR)}): {', '.join(SR)}")

    X_morgan = morgan_matrix(smiles).astype(np.float32)
    rows, runtime, grouplog = [], {}, []

    for rep in args.reps:
        for protocol in args.protocols:
            for seed in args.seeds:
                tr, va, te = load_existing_split(protocol, seed, n)
                X = X_morgan if rep == "morgan" else build_prepared(rep, smiles, tr)
                ytr, yva, yte = y[tr], y[va], y[te]
                mtr, mva, mte = mask[tr], mask[va], mask[te]
                Xtr, Xva, Xte = X[tr], X[va], X[te]

                for variant in VARIANTS:
                    tag = f"{rep}|{variant}|{protocol}_seed{seed}"
                    groups = group_indices(variant, seed)
                    grouplog.append({"rep": rep, "variant": variant,
                                     "protocol": protocol, "seed": seed,
                                     "grup_1": ",".join(TASKS[i] for i in groups[0]),
                                     "grup_2": ",".join(TASKS[i] for i in groups[1])})
                    # 12 kolonlu tahmin matrisi, grup grup doldurulur
                    p_va = np.full((len(va), len(TASKS)), np.nan)
                    p_te = np.full((len(te), len(TASKS)), np.nan)
                    t0 = time.time()
                    for gi, cols in enumerate(groups):
                        cfg = MLPConfig(
                            hidden=tuple(C.MLP_B["hidden"]),
                            dropout=C.MLP_B["dropout"],
                            weight_decay=C.MLP_B["weight_decay"],
                            pos_weight_cap=C.MLP_B["pos_weight_cap"],
                            lr=C.LR, batch_size=C.BATCH_SIZE,
                            max_epochs=C.MAX_EPOCHS, patience=C.PATIENCE)
                        outs, _ = train_multitask_mlp(
                            Xtr, ytr[:, cols], mtr[:, cols],
                            Xva, yva[:, cols], mva[:, cols],
                            [Xva, Xte], cfg, seed)
                        p_va[:, cols] = outs[0]
                        p_te[:, cols] = outs[1]
                    runtime[tag] = round(time.time() - t0, 1)

                    thr = pick_thresholds(yva, mva, p_va, TASKS)
                    for split_name, (yy, mm, pp) in {
                        "valid": (yva, mva, p_va), "test": (yte, mte, p_te),
                    }.items():
                        tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                        tab["representation"] = rep
                        tab["variant"] = variant
                        tab["model"] = f"MLP-G-{variant}"
                        tab["protocol"] = protocol
                        tab["seed"] = seed
                        tab["split"] = split_name
                        rows.append(tab)

                    np.savez_compressed(
                        f"results/groups_predictions_{rep}_{variant}"
                        f"_{protocol}_seed{seed}.npz",
                        p_valid=p_va, p_test=p_te, y_valid=yva, y_test=yte,
                        mask_valid=mva, mask_test=mte,
                        valid_idx=va, test_idx=te, train_idx=tr,
                        thresholds=np.array([thr[t_] for t_ in TASKS]))

                    mr = float(np.nanmean(rows[-1]["roc_auc"]))
                    mp = float(np.nanmean(rows[-1]["pr_auc"]))
                    print(f"  {tag:44s} {runtime[tag]:6.1f}s  "
                          f"test ROC {mr:.4f}  PR {mp:.4f}")
                    pd.concat(rows, ignore_index=True).to_csv(
                        "results/groups_per_task.csv", index=False)

    res = pd.concat(rows, ignore_index=True)
    res.to_csv("results/groups_per_task.csv", index=False)
    pd.DataFrame(grouplog).to_csv("results/groups_assignments.csv", index=False)

    per_seed = (res.groupby(["representation", "model", "protocol", "split", "seed"])
                  .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
                       f1=("f1", "mean")).reset_index())
    per_seed.to_csv("results/groups_per_seed_means.csv", index=False)
    summary = (per_seed.groupby(["representation", "model", "protocol", "split"])
                 .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
                      pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                      f1_mean=("f1", "mean"), n_seeds=("seed", "count")).reset_index())
    summary.to_csv("results/groups_summary.csv", index=False)
    with open("results/groups_runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    # ---------------- eslesmis testler ----------------
    def holm(p):
        p = np.asarray(p, float); o = np.argsort(p); m = len(p)
        adj = np.empty(m); run = 0.0
        for i, ix in enumerate(o):
            run = max(run, (m - i) * p[ix]); adj[ix] = min(run, 1.0)
        return adj

    def paired(a, b):
        idx = sorted(set(a.index) & set(b.index))
        # Kismi kosularda (orn. --seeds 0) referans tarafi bos olabilir; o zaman
        # test yapilamaz. Cokmek yerine bos satir dondur.
        if len(idx) < 2:
            return {"n": len(idx), "mean": np.nan, "std": np.nan, "kazanan": "-",
                    "ci_lo": np.nan, "ci_hi": np.nan, "d_z": np.nan, "p_t": np.nan}
        av, bv = a.loc[idx].values, b.loc[idx].values
        d = av - bv; nn = len(d); sd = d.std(ddof=1)
        se = sd / np.sqrt(nn); tc = stats.t.ppf(0.975, nn - 1)
        return {"n": nn, "mean": d.mean(), "std": sd,
                "kazanan": f"{int((d > 0).sum())}/{nn}",
                "ci_lo": d.mean() - tc * se, "ci_hi": d.mean() + tc * se,
                "d_z": d.mean() / sd if sd > 0 else np.nan,
                "p_t": stats.ttest_rel(av, bv).pvalue}

    base = pd.read_csv("results/per_seed_means.csv")           # MLP-B, MLP-A (morgan)
    extra = pd.read_csv("results/extra_per_seed_means.csv")     # MLP-A-eq
    feat = pd.read_csv("results/feature_full_per_seed_means.csv")  # desc_full MLP-A/B

    trows = []
    for protocol in args.protocols:
        g = per_seed[(per_seed.protocol == protocol) & (per_seed.split == "test")]
        b = base[(base.protocol == protocol) & (base.split == "test")]
        e = extra[(extra.protocol == protocol) & (extra.split == "test")]
        f = feat[(feat.protocol == protocol) & (feat.split == "test")]

        for met in ("roc_auc", "pr_auc"):
            def gv(rep, model):
                s = g[(g.representation == rep) & (g.model == model)]
                return s.set_index("seed")[met]
            # --- Morgan temsili ---
            refs_m = {
                "MLP-B (12 gorev ortak)": b[b.model == "MLP-B"].set_index("seed")[met],
                "MLP-A-eq (gorev basina ayri)": e[e.model == "MLP-A-eq"].set_index("seed")[met],
            }
            for variant in VARIANTS:
                for rname, rv in refs_m.items():
                    trows.append({**paired(gv("morgan", f"MLP-G-{variant}"), rv),
                                  "protocol": protocol, "metrik": met,
                                  "temsil": "Morgan-2048",
                                  "karsilastirma": f"MLP-G-{variant} - {rname}"})
            # gruplama vs rastgele gruplama -- ASIL KONTROL
            trows.append({**paired(gv("morgan", "MLP-G-nrsr"), gv("morgan", "MLP-G-rand")),
                          "protocol": protocol, "metrik": met,
                          "temsil": "Morgan-2048",
                          "karsilastirma": "MLP-G-nrsr - MLP-G-rand  (KONTROL)"})
            # --- desc_full temsili ---
            refs_d = {
                "MLP-B (12 gorev ortak)": f[(f.representation == "desc_full") &
                                            (f.model == "MLP-B")].set_index("seed")[met],
                "MLP-A (gorev basina ayri)": f[(f.representation == "desc_full") &
                                               (f.model == "MLP-A")].set_index("seed")[met],
            }
            for variant in VARIANTS:
                for rname, rv in refs_d.items():
                    trows.append({**paired(gv("desc_full", f"MLP-G-{variant}"), rv),
                                  "protocol": protocol, "metrik": met,
                                  "temsil": "217 tanimlayici",
                                  "karsilastirma": f"MLP-G-{variant} - {rname}"})
            trows.append({**paired(gv("desc_full", "MLP-G-nrsr"), gv("desc_full", "MLP-G-rand")),
                          "protocol": protocol, "metrik": met,
                          "temsil": "217 tanimlayici",
                          "karsilastirma": "MLP-G-nrsr - MLP-G-rand  (KONTROL)"})

    t = pd.DataFrame(trows)
    t = t[t["p_t"].notna()].reset_index(drop=True)
    t["p_holm"] = np.nan
    for (p_, m_, r_), grp in t.groupby(["protocol", "metrik", "temsil"]):
        t.loc[grp.index, "p_holm"] = holm(grp["p_t"].values)
    t["anlamli"] = np.where(t.p_holm < 0.05, "EVET", "-")
    cols = ["protocol", "temsil", "metrik", "karsilastirma", "n", "mean", "std",
            "kazanan", "ci_lo", "ci_hi", "d_z", "p_t", "p_holm", "anlamli"]
    t = t[cols]
    t.to_csv("results/groups_paired_tests.csv", index=False)

    print("\n" + "=" * 110)
    print("OZET (test)")
    print("=" * 110)
    print(summary[summary.split == "test"].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    for protocol in args.protocols:
        print("\n" + "=" * 118)
        print(f"ESLESMIS TESTLER -- {protocol}")
        print("=" * 118)
        print(t[t.protocol == protocol].drop(columns=["protocol"]).to_string(
            index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\nToplam sure: {(time.time()-t_start)/60:.1f} dk")
    print("TAMAMLANDI.")


if __name__ == "__main__":
    main()
