"""Asama 1: Tum deneyler (6 model x 2 protokol x 5 seed), tek komut.

Kullanim:
    python run_all.py              # tum deneyler
    python run_all.py --seeds 0    # hizli kontrol

Ciktilar:
    splits/split_<protocol>_seed<seed>.csv   bolme dosyalari
    results/per_task_results.csv             gorev x model x protokol x seed metrikleri
    results/summary_by_model.csv             ortalama +- std ozet
    results/predictions_<protocol>_seed<seed>.npz  test/valid olasiliklari (sekiller icin)
    results/histories.json                   MLP egitim egrileri
    results/runtime.json                     sure kayitlari
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import TASKS, label_matrix, load_tox21, task_stats
from src.evaluate import evaluate_split, pick_thresholds
from src.features import descriptor_matrix, morgan_matrix
from src.splits import check_leakage, make_split, save_split
from src.train import (
    MLPConfig,
    majority_baseline,
    train_classical,
    train_multitask_mlp,
    train_singletask_mlp,
)

MODELS = ["Majority", "LogReg", "RandomForest", "MLP-A", "MLP-B", "MLP-C"]


def mlp_config(spec: dict, max_epochs: int, patience: int) -> MLPConfig:
    return MLPConfig(
        hidden=tuple(spec["hidden"]),
        dropout=spec["dropout"],
        weight_decay=spec["weight_decay"],
        pos_weight_cap=spec["pos_weight_cap"],
        lr=C.LR,
        batch_size=C.BATCH_SIZE,
        max_epochs=max_epochs,
        patience=patience,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--protocols", nargs="*", default=C.PROTOCOLS)
    args = ap.parse_args()

    for d in ["results", "splits", "reports", "figures"]:
        os.makedirs(d, exist_ok=True)

    t_start = time.time()
    print("Veri yukleniyor...")
    df, clean = load_tox21()
    print(json.dumps(clean.to_dict(), indent=2))
    task_stats(df).to_csv("results/task_stats.csv", index=False)
    df[["canonical_smiles", "scaffold"] + TASKS].to_csv(
        "results/clean_dataset.csv", index=False
    )

    X = morgan_matrix(df["canonical_smiles"].tolist()).astype(np.float32)
    D_raw = descriptor_matrix(df["canonical_smiles"].tolist())
    y, mask = label_matrix(df)

    all_rows, leak_rows, histories, runtime = [], [], {}, {}

    for protocol in args.protocols:
        for seed in args.seeds:
            tag = f"{protocol}_seed{seed}"
            print(f"\n===== {tag} =====")
            tr, va, te = make_split(protocol, df, seed)
            save_split(df, (tr, va, te), protocol, seed, "splits")
            info = check_leakage(df, (tr, va, te))
            info.update(protocol=protocol, seed=seed)
            leak_rows.append(info)

            Xtr, Xva, Xte = X[tr], X[va], X[te]
            ytr, yva, yte = y[tr], y[va], y[te]
            mtr, mva, mte = mask[tr], mask[va], mask[te]

            # Tanimlayici olcekleme SADECE train'den
            mu, sd = D_raw[tr].mean(0), D_raw[tr].std(0) + 1e-8
            XD = np.hstack([X, (D_raw - mu) / sd]).astype(np.float32)
            XDtr, XDva, XDte = XD[tr], XD[va], XD[te]

            preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            def timed(name, fn):
                t = time.time()
                out = fn()
                runtime[f"{tag}/{name}"] = round(time.time() - t, 1)
                print(f"  {name}: {runtime[f'{tag}/{name}']}s")
                return out

            preds["Majority"] = timed(
                "Majority", lambda: majority_baseline(ytr, mtr, [Xva, Xte])
            )
            preds["LogReg"] = timed(
                "LogReg",
                lambda: train_classical("lr", Xtr, ytr, mtr, [Xva, Xte], seed, **C.LOGREG),
            )
            preds["RandomForest"] = timed(
                "RandomForest",
                lambda: train_classical("rf", Xtr, ytr, mtr, [Xva, Xte], seed, **C.RF),
            )

            def run_a():
                outs, hist = train_singletask_mlp(
                    Xtr, ytr, mtr, Xva, yva, mva, [Xva, Xte],
                    # Tek-gorevli kol, cok-gorevli kolla AYNI egitim butcesini alir.
                    # Onceden burada elle yazilmis 150/20 vardi; bu, projenin ana
                    # karsilastirmasinda hipotezin test edildigi tarafi dezavantajli
                    # birakiyordu. Bkz. src/config.py:53-58.
                    mlp_config(C.MLP_A, C.SINGLETASK_MAX_EPOCHS, C.SINGLETASK_PATIENCE),
                    seed,
                )
                histories[f"{tag}/MLP-A"] = {
                    TASKS[j]: {k: v for k, v in h.items()} for j, h in hist.items()
                }
                return outs

            preds["MLP-A"] = timed("MLP-A", run_a)

            def run_b():
                outs, hist = train_multitask_mlp(
                    Xtr, ytr, mtr, Xva, yva, mva, [Xva, Xte],
                    mlp_config(C.MLP_B, C.MAX_EPOCHS, C.PATIENCE), seed,
                )
                histories[f"{tag}/MLP-B"] = hist
                return outs

            preds["MLP-B"] = timed("MLP-B", run_b)

            def run_c():
                outs, hist = train_multitask_mlp(
                    XDtr, ytr, mtr, XDva, yva, mva, [XDva, XDte],
                    mlp_config(C.MLP_C, C.MAX_EPOCHS, C.PATIENCE), seed,
                )
                histories[f"{tag}/MLP-C"] = hist
                return outs

            preds["MLP-C"] = timed("MLP-C", run_c)

            # --- degerlendirme: esik validation'dan, sonra teste uygulanir ---
            npz = {}
            for model, (p_va, p_te) in preds.items():
                thr = pick_thresholds(yva, mva, p_va, TASKS)
                for split_name, (yy, mm, pp) in {
                    "valid": (yva, mva, p_va),
                    "test": (yte, mte, p_te),
                }.items():
                    tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                    tab["model"] = model
                    tab["protocol"] = protocol
                    tab["seed"] = seed
                    tab["split"] = split_name
                    all_rows.append(tab)
                npz[f"{model}_valid"] = p_va
                npz[f"{model}_test"] = p_te
                npz[f"{model}_thresholds"] = np.array([thr[t] for t in TASKS])

            npz.update(
                y_test=yte, mask_test=mte, y_valid=yva, mask_valid=mva,
                test_idx=te, valid_idx=va, train_idx=tr,
            )
            np.savez_compressed(f"results/predictions_{tag}.npz", **npz)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv("results/per_task_results.csv", index=False)
    pd.DataFrame(leak_rows).to_csv("results/leakage_checks.csv", index=False)

    # Once seed icinde gorevler uzerinden ortalama, sonra seed'ler arasi mean/std
    per_seed = (
        res.groupby(["protocol", "split", "model", "seed"])
        .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
             f1=("f1", "mean"), precision=("precision", "mean"),
             recall=("recall", "mean"))
        .reset_index()
    )
    per_seed.to_csv("results/per_seed_means.csv", index=False)
    summary = (
        per_seed.groupby(["protocol", "split", "model"])
        .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
             pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
             f1_mean=("f1", "mean"), f1_std=("f1", "std"),
             n_seeds=("seed", "count"))
        .reset_index()
    )
    summary.to_csv("results/summary_by_model.csv", index=False)

    with open("results/histories.json", "w") as f:
        json.dump(histories, f)
    runtime["TOTAL_sec"] = round(time.time() - t_start, 1)
    with open("results/runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    print("\n=== TEST OZETI (gorev ortalamasi, seed'ler arasi mean +- std) ===")
    show = summary[summary["split"] == "test"]
    print(show.to_string(index=False))
    print(f"\nToplam sure: {runtime['TOTAL_sec']/60:.1f} dk")


if __name__ == "__main__":
    main()
