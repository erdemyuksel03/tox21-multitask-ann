"""Asama B-2 — kazanan temsillerin tam deneyi: 4 temsil x 2 protokol x 5 seed x 3 model.

Mevcut sonuclari BOZMAZ: yalnizca results/feature_full_* dosyalarina yazar.
Bolmeler splits/ altindaki MEVCUT dosyalardan okunur, boylece bu kosunun
sonuclari projenin diger tum modelleriyle SEED BAZINDA ESLESTIRILEBILIR.

Hiperparametreler results/feature_selected_configs.json dosyasindan okunur
(run_feature_tuning.py tarafindan, SADECE validation ile secilmistir).

Her temsil icin uc model:
  MLP-A : tek-gorevli  -> "yeni temsille de paylasim ise yaramiyor mu?"
  MLP-B : cok-gorevli  -> ana sinir agi
  RF    : klasik taban cizgisi -> "bulgu modele ozgu mu, temsile mi ait?"

Kullanim:
    python run_feature_full.py                        # tam
    python run_feature_full.py --seeds 0              # hizli kontrol
    python run_feature_full.py --representations desc_full

Ciktilar:
    results/feature_full_per_task.csv
    results/feature_full_per_seed_means.csv
    results/feature_full_summary.csv
    results/feature_full_predictions_<rep>_<protocol>_seed<seed>.npz
    results/feature_full_runtime.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.evaluate import evaluate_split, pick_thresholds
from src.features_extra import build_prepared
from src.gnn_train import load_existing_split
from src.train import MLPConfig, train_classical, train_multitask_mlp, train_singletask_mlp

CONFIG_JSON = "results/feature_selected_configs.json"


def safe_name(rep: str) -> str:
    """Dosya adinda kullanilabilir hale getir ('a+b' -> 'a_plus_b')."""
    return re.sub(r"[^0-9A-Za-z_.-]", "_", rep.replace("+", "_plus_"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--protocols", nargs="*", default=C.PROTOCOLS)
    ap.add_argument("--representations", nargs="*", default=None)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    if not os.path.exists(CONFIG_JSON):
        raise FileNotFoundError(
            f"{CONFIG_JSON} yok. Once `python run_feature_tuning.py` calistirilmali."
        )
    with open(CONFIG_JSON) as f:
        selected = json.load(f)

    reps = args.representations or list(selected.keys())
    missing = [r for r in reps if r not in selected]
    if missing:
        raise KeyError(f"{CONFIG_JSON} icinde yok: {missing}")

    t_start = time.time()
    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    y, mask = label_matrix(df)

    all_rows, runtime = [], {}

    for rep in reps:
        spec_all = selected[rep]
        print(f"\n{'#'*72}\n# {rep}  (boyut {spec_all['dim']})\n{'#'*72}")

        for protocol in args.protocols:
            for seed in args.seeds:
                tag = f"{rep}|{protocol}_seed{seed}"
                print(f"\n===== {tag} =====")
                tr, va, te = load_existing_split(protocol, seed, n)

                # Olcekleme/doldurma bu bolmenin train bolumunden yapilir
                t_prep = time.time()
                X = build_prepared(rep, smiles, tr)
                print(f"  temsil hazirlandi: {X.shape[1]} boyut "
                      f"({time.time()-t_prep:.1f}s)")

                ytr, yva, yte = y[tr], y[va], y[te]
                mtr, mva, mte = mask[tr], mask[va], mask[te]
                Xtr, Xva, Xte = X[tr], X[va], X[te]

                npz = {}
                for model in ("MLP-B", "MLP-A", "RF"):
                    spec = spec_all[model]
                    t = time.time()

                    if model == "RF":
                        outs = train_classical(
                            "rf", Xtr, ytr, mtr, [Xva, Xte], seed,
                            max_features=spec["max_features"],
                            n_estimators=spec["n_estimators"],
                        )
                    else:
                        cfg = MLPConfig(
                            hidden=tuple(spec["hidden"]), dropout=spec["dropout"],
                            weight_decay=spec["weight_decay"],
                            pos_weight_cap=spec["pos_weight_cap"],
                            lr=C.LR, batch_size=C.BATCH_SIZE,
                            max_epochs=(C.MAX_EPOCHS if model == "MLP-B"
                                        else C.SINGLETASK_MAX_EPOCHS),
                            patience=(C.PATIENCE if model == "MLP-B"
                                      else C.SINGLETASK_PATIENCE),
                        )
                        trainer = (train_multitask_mlp if model == "MLP-B"
                                   else train_singletask_mlp)
                        outs, _ = trainer(Xtr, ytr, mtr, Xva, yva, mva,
                                          [Xva, Xte], cfg, seed)

                    p_va, p_te = outs
                    runtime[tag + "/" + model] = round(time.time() - t, 1)

                    thr = pick_thresholds(yva, mva, p_va, TASKS)
                    for split_name, (yy, mm, pp) in {
                        "valid": (yva, mva, p_va), "test": (yte, mte, p_te),
                    }.items():
                        tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                        tab["representation"] = rep
                        tab["dim"] = int(X.shape[1])
                        tab["model"] = model
                        tab["protocol"] = protocol
                        tab["seed"] = seed
                        tab["split"] = split_name
                        all_rows.append(tab)

                    npz[f"{model}_valid"] = p_va
                    npz[f"{model}_test"] = p_te
                    npz[f"{model}_thresholds"] = np.array([thr[t_] for t_ in TASKS])

                    mean_auc = float(np.nanmean(all_rows[-1]["roc_auc"]))
                    print(f"  {model:6s}: {runtime[tag+'/'+model]:7.1f}s  "
                          f"test ortalama ROC-AUC {mean_auc:.4f}")

                npz.update(y_test=yte, mask_test=mte, y_valid=yva, mask_valid=mva,
                           test_idx=te, valid_idx=va, train_idx=tr)
                np.savez_compressed(
                    f"results/feature_full_predictions_{safe_name(rep)}"
                    f"_{protocol}_seed{seed}.npz", **npz)

                # Her bolmeden sonra ara kayit (uzun kosu, yarida kesilme riski)
                pd.concat(all_rows, ignore_index=True).to_csv(
                    "results/feature_full_per_task.csv", index=False)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv("results/feature_full_per_task.csv", index=False)

    # DIKKAT: `dim` gruplama anahtari OLAMAZ. prepare_matrix sifir varyansli
    # kolonlari yalnizca TRAIN bolumune bakarak atar (dogru davranis, sizinti yok),
    # ama hangi bit hic gorunmedigi bolmeye bagli. Bu yuzden atompair gibi seyrek
    # temsillerde dim seedler arasinda degisir (orn. 2001..2021). dim anahtarda
    # olursa 5 seed 5 ayri satira bolunur ve std hesaplanamaz. dim'i olculen bir
    # buyukluk olarak tasiyoruz.
    per_seed = (res.groupby(["representation", "protocol", "split", "model", "seed"])
                   .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
                        f1=("f1", "mean"), dim=("dim", "first"))
                   .reset_index())
    per_seed.to_csv("results/feature_full_per_seed_means.csv", index=False)

    summary = (per_seed.groupby(["representation", "protocol", "split", "model"])
                       .agg(dim_min=("dim", "min"), dim_max=("dim", "max"),
                            roc_auc_mean=("roc_auc", "mean"),
                            roc_auc_std=("roc_auc", "std"),
                            pr_auc_mean=("pr_auc", "mean"),
                            pr_auc_std=("pr_auc", "std"),
                            f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                            n_seeds=("seed", "count"))
                       .reset_index())
    summary.to_csv("results/feature_full_summary.csv", index=False)

    runtime["TOTAL_sec"] = round(time.time() - t_start, 1)
    with open("results/feature_full_runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    print("\n=== TAM DENEY OZETI (scaffold, test) ===")
    show = summary[(summary["split"] == "test") & (summary["protocol"] == "scaffold")]
    print(show.to_string(index=False))
    print(f"\nToplam sure: {runtime['TOTAL_sec']/60:.1f} dk")


if __name__ == "__main__":
    main()
