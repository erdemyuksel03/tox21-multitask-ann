"""Ek modeller: MLP-D (faktoriyel bos hucre) + MLP-A-eq (esitlenmis butce).

Mevcut sonuclari BOZMAZ: yalnizca results/extra_* dosyalarina yazar.
Bolmeler splits/ altindaki MEVCUT dosyalardan okunur — yeniden uretilmez, boylece
eslenmis karsilastirmalar gecerli kalir.

Neden bu iki model
------------------
MLP-D : tek-gorevli + tanimlayici. Deney tasarimini 2x2 tamamlar:

              parmak izi      parmak izi + tanimlayici
  tek-gorev   MLP-A           MLP-D
  cok-gorev   MLP-B           MLP-C

  Boylece "paylasim yardim ediyor mu?" sorusu TEK temsil yerine IKI temsilde
  sorulur: (MLP-B − MLP-A) ve (MLP-C − MLP-D).

MLP-A-eq : MLP-A'nin esitlenmis egitim butcesiyle (200 epoch / patience 25)
  tekrari. Onceki kurulumda MLP-A 150/20, MLP-B 200/25 kullaniyordu; yani
  projenin ANA karsilastirmasinda hipotezin test edildigi taraf elle verilmis
  daha kucuk bir butceye sahipti. Bu kosu o asimetriyi giderir ve "null sonuc
  butce yuzunden miydi?" sorusunu yanitlar.

Kullanim:
    python run_extra_models.py                # 2 protokol x 5 seed
    python run_extra_models.py --seeds 0      # hizli kontrol

Ciktilar:
    results/extra_per_task_results.csv
    results/extra_per_seed_means.csv
    results/extra_summary.csv
    results/extra_predictions_<protocol>_seed<seed>.npz
    results/extra_histories.json
    results/extra_runtime.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.evaluate import evaluate_split, pick_thresholds
from src.features import descriptor_matrix, morgan_matrix
from src.gnn_train import load_existing_split
from src.train import MLPConfig, train_singletask_mlp


def n_params(hidden: tuple[int, ...], n_in: int, n_out: int, n_nets: int) -> int:
    """Tek-gorevli ailede toplam parametre (n_nets ayri ag)."""
    total, prev = 0, n_in
    for h in hidden:
        total += prev * h + h
        prev = h
    total += prev * n_out + n_out
    return total * n_nets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--protocols", nargs="*", default=C.PROTOCOLS)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    t_start = time.time()
    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    y, mask = label_matrix(df)

    print("Ozellikler hesaplaniyor...")
    X = morgan_matrix(smiles).astype(np.float32)
    D_raw = descriptor_matrix(smiles)

    all_rows, histories, runtime = [], {}, {}

    for protocol in args.protocols:
        for seed in args.seeds:
            tag = f"{protocol}_seed{seed}"
            print(f"\n===== {tag} =====")
            tr, va, te = load_existing_split(protocol, seed, n)

            # Tanimlayici olcekleme SADECE train bolumunden
            mu, sd = D_raw[tr].mean(0), D_raw[tr].std(0) + 1e-8
            XD = np.hstack([X, (D_raw - mu) / sd]).astype(np.float32)

            ytr, yva, yte = y[tr], y[va], y[te]
            mtr, mva, mte = mask[tr], mask[va], mask[te]

            variants = {
                # tek-gorevli + tanimlayici (yeni hucre)
                "MLP-D": (XD, C.MLP_D),
                # tek-gorevli, parmak izi, ESITLENMIS butce
                "MLP-A-eq": (X, C.MLP_A),
            }

            npz = {}
            for name, (Xfull, spec) in variants.items():
                cfg = MLPConfig(
                    hidden=tuple(spec["hidden"]), dropout=spec["dropout"],
                    weight_decay=spec["weight_decay"],
                    pos_weight_cap=spec["pos_weight_cap"],
                    lr=C.LR, batch_size=C.BATCH_SIZE,
                    max_epochs=C.SINGLETASK_MAX_EPOCHS,
                    patience=C.SINGLETASK_PATIENCE,
                )
                t = time.time()
                outs, hist = train_singletask_mlp(
                    Xfull[tr], ytr, mtr, Xfull[va], yva, mva,
                    [Xfull[va], Xfull[te]], cfg, seed,
                )
                p_va, p_te = outs
                runtime[f"{tag}/{name}"] = round(time.time() - t, 1)
                histories[f"{tag}/{name}"] = {
                    TASKS[j]: h for j, h in hist.items()
                }
                epochs = [h["best_epoch"] + 1 for h in hist.values()]
                print(f"  {name}: {runtime[f'{tag}/{name}']}s, girdi {Xfull.shape[1]}, "
                      f"best_epoch ort {np.mean(epochs):.1f} (min {min(epochs)}, "
                      f"max {max(epochs)}), "
                      f"{n_params(tuple(spec['hidden']), Xfull.shape[1], 1, len(TASKS)):,} parametre")

                thr = pick_thresholds(yva, mva, p_va, TASKS)
                for split_name, (yy, mm, pp) in {
                    "valid": (yva, mva, p_va),
                    "test": (yte, mte, p_te),
                }.items():
                    tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                    tab["model"] = name
                    tab["protocol"] = protocol
                    tab["seed"] = seed
                    tab["split"] = split_name
                    all_rows.append(tab)

                npz[f"{name}_valid"] = p_va
                npz[f"{name}_test"] = p_te
                npz[f"{name}_thresholds"] = np.array([thr[t_] for t_ in TASKS])

            npz.update(y_test=yte, mask_test=mte, y_valid=yva, mask_valid=mva,
                       test_idx=te, valid_idx=va, train_idx=tr)
            np.savez_compressed(f"results/extra_predictions_{tag}.npz", **npz)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv("results/extra_per_task_results.csv", index=False)

    per_seed = (
        res.groupby(["protocol", "split", "model", "seed"])
        .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
             f1=("f1", "mean"), precision=("precision", "mean"),
             recall=("recall", "mean"))
        .reset_index()
    )
    per_seed.to_csv("results/extra_per_seed_means.csv", index=False)

    summary = (
        per_seed.groupby(["protocol", "split", "model"])
        .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
             pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
             f1_mean=("f1", "mean"), f1_std=("f1", "std"),
             n_seeds=("seed", "count"))
        .reset_index()
    )
    summary.to_csv("results/extra_summary.csv", index=False)

    with open("results/extra_histories.json", "w") as f:
        json.dump(histories, f)
    runtime["TOTAL_sec"] = round(time.time() - t_start, 1)
    with open("results/extra_runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    print("\n=== EK MODEL TEST OZETI ===")
    print(summary[summary["split"] == "test"].to_string(index=False))
    print(f"\nToplam sure: {runtime['TOTAL_sec']/60:.1f} dk")


if __name__ == "__main__":
    main()
