"""Asama 0: Fizibilite kontrolu (1 seed, hizli deneme).

Ciktilar:
  reports/feasibility.md
  results/feasibility_*.csv
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from src.data import TASKS, label_matrix, load_tox21, task_stats
from src.evaluate import evaluate_split, pick_thresholds, summarize
from src.features import morgan_matrix
from src.splits import check_leakage, make_split, save_split
from src.train import (
    MLPConfig,
    majority_baseline,
    train_classical,
    train_multitask_mlp,
    train_singletask_mlp,
)

SEED = 0
os.makedirs("reports", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("splits", exist_ok=True)

t0 = time.time()
print("[1/5] Veri yukleniyor ve temizleniyor...")
df, clean_report = load_tox21()
print(json.dumps(clean_report.to_dict(), indent=2))

stats = task_stats(df)
stats.to_csv("results/feasibility_task_stats.csv", index=False)
print(stats.to_string(index=False))

print("[2/5] Parmak izleri hesaplaniyor...")
X = morgan_matrix(df["canonical_smiles"].tolist()).astype(np.float32)
y, mask = label_matrix(df)
print("X:", X.shape, "y:", y.shape, "etiketli hucre orani:", round(float(mask.mean()), 4))

print("[3/5] Bolmeler ve sizinti kontrolu...")
leak_rows = []
splits = {}
for protocol in ["scaffold", "random"]:
    sp = make_split(protocol, df, SEED)
    splits[protocol] = sp
    save_split(df, sp, protocol, SEED, "splits")
    info = check_leakage(df, sp)
    info["protocol"] = protocol
    leak_rows.append(info)
    print(protocol, json.dumps(info))
leak_df = pd.DataFrame(leak_rows)
leak_df.to_csv("results/feasibility_leakage.csv", index=False)

print("[4/5] Hizli model denemesi (1 seed)...")
cfg_mt = MLPConfig(hidden=(1024, 512), max_epochs=60, patience=8)
cfg_st = MLPConfig(hidden=(512, 128), max_epochs=60, patience=8)

all_rows = []
timings = {}
for protocol, (tr, va, te) in splits.items():
    Xtr, Xva, Xte = X[tr], X[va], X[te]
    ytr, yva, yte = y[tr], y[va], y[te]
    mtr, mva, mte = mask[tr], mask[va], mask[te]

    runs: dict[str, list[np.ndarray]] = {}
    ts = time.time()
    runs["Majority"] = majority_baseline(ytr, mtr, [Xva, Xte])
    timings[f"{protocol}/Majority"] = time.time() - ts

    ts = time.time()
    runs["LogReg"] = train_classical("lr", Xtr, ytr, mtr, [Xva, Xte], SEED)
    timings[f"{protocol}/LogReg"] = time.time() - ts
    print(f"  {protocol} LogReg bitti ({timings[f'{protocol}/LogReg']:.0f}s)")

    ts = time.time()
    runs["RandomForest"] = train_classical("rf", Xtr, ytr, mtr, [Xva, Xte], SEED)
    timings[f"{protocol}/RandomForest"] = time.time() - ts
    print(f"  {protocol} RF bitti ({timings[f'{protocol}/RandomForest']:.0f}s)")

    ts = time.time()
    outs, _ = train_singletask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva, Xte], cfg_st, SEED)
    runs["MLP-A"] = outs
    timings[f"{protocol}/MLP-A"] = time.time() - ts
    print(f"  {protocol} MLP-A bitti ({timings[f'{protocol}/MLP-A']:.0f}s)")

    ts = time.time()
    outs, hist = train_multitask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva, Xte], cfg_mt, SEED)
    runs["MLP-B"] = outs
    timings[f"{protocol}/MLP-B"] = time.time() - ts
    print(f"  {protocol} MLP-B bitti ({timings[f'{protocol}/MLP-B']:.0f}s), "
          f"best_epoch={hist['best_epoch']}, val_auc={hist['best_valid_auc']:.4f}")

    for model, (p_va, p_te) in runs.items():
        thr = pick_thresholds(yva, mva, p_va, TASKS)
        for split_name, (yy, mm, pp) in {
            "valid": (yva, mva, p_va),
            "test": (yte, mte, p_te),
        }.items():
            tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
            tab["model"] = model
            tab["protocol"] = protocol
            tab["split"] = split_name
            tab["seed"] = SEED
            all_rows.append(tab)

res = pd.concat(all_rows, ignore_index=True)
res.to_csv("results/feasibility_per_task.csv", index=False)

summary = (
    res[res["split"] == "test"]
    .groupby(["protocol", "model"])
    .agg(mean_roc_auc=("roc_auc", "mean"), mean_pr_auc=("pr_auc", "mean"),
         mean_f1=("f1", "mean"), n_tasks=("roc_auc", "count"))
    .reset_index()
)
summary.to_csv("results/feasibility_summary.csv", index=False)
print("\n=== TEST OZETI ===")
print(summary.to_string(index=False))

pd.Series(timings).to_csv("results/feasibility_timings.csv")
elapsed = time.time() - t0
print(f"\nToplam sure: {elapsed/60:.1f} dk")

with open("results/feasibility_meta.json", "w") as f:
    json.dump(
        {"clean_report": clean_report.to_dict(), "elapsed_sec": elapsed,
         "timings": timings, "seed": SEED},
        f, indent=2,
    )
print("[5/5] Bitti. results/feasibility_*.csv yazildi.")
