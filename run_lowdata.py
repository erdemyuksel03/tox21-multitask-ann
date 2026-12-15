"""Veri kitligi deneyi: cok-gorevli kazanc, egitim verisi azaldikca artiyor mu?

Hocanin geri bildirimi (F3):
  "Since the dataset is relatively small and contains 12 prediction tasks,
   examine whether multi-task learning benefits assays with fewer labeled or
   active compounds."

Mevcut kanit zayifti: 12 gorev uzerinde kazanc ile pozitif sayisi arasinda
r = -0.62 korelasyon. 12 noktali bir korelasyon zayif kanittir ve yalnizca
"gorevler arasi" eksende bakar.

Bu betik HIPOTEZI DOGRUDAN TEST EDER: egitim setini kucultursek (veri kitligini
yapay olarak artirirsak), cok-gorevli kazanc BUYUMELI. Mekanizma su: paylasilan
govde, bir gorevin az olan etiketini diger 11 gorevin etiketleriyle
destekler; veri bollastikca bu desteğe ihtiyac azalir.

Tasarim
-------
- Protokol: scaffold (ana protokol), 5 seed
- Egitim orani: %12,5 / %25 / %50 / %100  (SADECE train kucultulur)
- Validation ve test bolumleri DEGISMEZ -> egriler ayni test seti uzerinde
- MLP-A (tek-gorev) ve MLP-B (cok-gorev) AYNI alt orneklem uzerinde egitilir
  (ayni (seed, oran) icin ayni molekuller) -> eslenmis karsilastirma gecerli
- Her iki model de ayni egitim butcesini kullanir

Kullanim:
    python run_lowdata.py                 # 5 seed x 4 oran
    python run_lowdata.py --seeds 0       # hizli kontrol

Ciktilar:
    results/lowdata_per_task.csv      gorev x model x oran x seed metrikleri
    results/lowdata_summary.csv       oran x model ozet
    results/lowdata_gain.csv          oran basina cok-gorevli kazanc
    results/lowdata_runtime.json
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
from src.features import morgan_matrix
from src.gnn_train import load_existing_split
from src.train import MLPConfig, train_multitask_mlp, train_singletask_mlp

FRACTIONS = [0.125, 0.25, 0.5, 1.0]
PROTOCOL = "scaffold"


def subsample_train(train_idx: np.ndarray, frac: float, seed: int, frac_i: int) -> np.ndarray:
    """Train bolumunden molekul duzeyinde deterministik alt orneklem.

    Ayni (seed, frac) icin HER ZAMAN ayni molekulleri dondurur; boylece MLP-A ve
    MLP-B birebir ayni veriyi gorur ve fark yalnizca mimariden gelir.
    """
    if frac >= 1.0:
        return train_idx
    rng = np.random.default_rng(10_000 * seed + frac_i)
    k = int(round(frac * len(train_idx)))
    pick = rng.choice(len(train_idx), size=k, replace=False)
    return np.sort(train_idx[pick])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    t_start = time.time()
    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    y, mask = label_matrix(df)
    X = morgan_matrix(smiles).astype(np.float32)

    all_rows, runtime, budget_rows = [], {}, []

    for seed in args.seeds:
        tr_full, va, te = load_existing_split(PROTOCOL, seed, n)
        yva, yte, mva, mte = y[va], y[te], mask[va], mask[te]

        for frac_i, frac in enumerate(FRACTIONS):
            tr = subsample_train(tr_full, frac, seed, frac_i)
            tag = f"seed{seed}_frac{frac:g}"
            print(f"\n===== {tag}: train={len(tr)} "
                  f"(tam {len(tr_full)}), valid={len(va)}, test={len(te)} =====")

            ytr, mtr = y[tr], mask[tr]
            # Bu alt orneklemde gorev basina gercekte kac pozitif kaldi?
            pos_counts = {t: int(((mtr[:, j] > 0) & (ytr[:, j] == 1)).sum())
                          for j, t in enumerate(TASKS)}
            lab_counts = {t: int((mtr[:, j] > 0).sum())
                          for j, t in enumerate(TASKS)}
            for t in TASKS:
                budget_rows.append({
                    "seed": seed, "frac": frac, "n_train": len(tr), "task": t,
                    "train_n_labeled": lab_counts[t], "train_n_pos": pos_counts[t],
                })
            print("  train pozitif (min/ort/max): "
                  f"{min(pos_counts.values())} / "
                  f"{np.mean(list(pos_counts.values())):.0f} / "
                  f"{max(pos_counts.values())}")

            for name in ("MLP-A", "MLP-B"):
                spec = C.MLP_A if name == "MLP-A" else C.MLP_B
                cfg = MLPConfig(
                    hidden=tuple(spec["hidden"]), dropout=spec["dropout"],
                    weight_decay=spec["weight_decay"],
                    pos_weight_cap=spec["pos_weight_cap"],
                    lr=C.LR, batch_size=C.BATCH_SIZE,
                    max_epochs=C.SINGLETASK_MAX_EPOCHS,
                    patience=C.SINGLETASK_PATIENCE,
                )
                t = time.time()
                if name == "MLP-A":
                    outs, _ = train_singletask_mlp(
                        X[tr], ytr, mtr, X[va], yva, mva, [X[va], X[te]], cfg, seed)
                else:
                    outs, _ = train_multitask_mlp(
                        X[tr], ytr, mtr, X[va], yva, mva, [X[va], X[te]], cfg, seed)
                p_va, p_te = outs
                runtime[f"{tag}/{name}"] = round(time.time() - t, 1)

                thr = pick_thresholds(yva, mva, p_va, TASKS)
                for split_name, (yy, mm, pp) in {
                    "valid": (yva, mva, p_va), "test": (yte, mte, p_te),
                }.items():
                    tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                    tab["model"] = name
                    tab["frac"] = frac
                    tab["n_train"] = len(tr)
                    tab["seed"] = seed
                    tab["split"] = split_name
                    all_rows.append(tab)

                mean_auc = np.nanmean(
                    all_rows[-1][all_rows[-1]["model"] == name]["roc_auc"])
                print(f"  {name}: {runtime[f'{tag}/{name}']}s, "
                      f"test ortalama ROC-AUC {mean_auc:.4f}")

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv("results/lowdata_per_task.csv", index=False)
    pd.DataFrame(budget_rows).to_csv("results/lowdata_task_budget.csv", index=False)

    # --- ozet: oran x model ---
    test = res[res["split"] == "test"]
    per_seed = (test.groupby(["frac", "n_train", "model", "seed"])
                    .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"))
                    .reset_index())
    summary = (per_seed.groupby(["frac", "n_train", "model"])
                       .agg(roc_auc_mean=("roc_auc", "mean"),
                            roc_auc_std=("roc_auc", "std"),
                            pr_auc_mean=("pr_auc", "mean"),
                            pr_auc_std=("pr_auc", "std"),
                            n_seeds=("seed", "count"))
                       .reset_index())
    summary.to_csv("results/lowdata_summary.csv", index=False)

    # --- cok-gorevli kazanc: oran basina eslenmis fark ---
    gain_rows = []
    for metric in ("roc_auc", "pr_auc"):
        w = per_seed.pivot_table(index=["frac", "n_train", "seed"],
                                 columns="model", values=metric).reset_index()
        if "MLP-A" not in w or "MLP-B" not in w:
            continue
        w["gain"] = w["MLP-B"] - w["MLP-A"]
        g = (w.groupby(["frac", "n_train"])["gain"]
              .agg(["mean", "std", "count"]).reset_index())
        g["metric"] = metric
        gain_rows.append(g)
    gain = pd.concat(gain_rows, ignore_index=True)
    gain.to_csv("results/lowdata_gain.csv", index=False)

    runtime["TOTAL_sec"] = round(time.time() - t_start, 1)
    with open("results/lowdata_runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    print("\n=== OZET (test, gorev ortalamasi) ===")
    print(summary.to_string(index=False))
    print("\n=== COK-GOREVLI KAZANC (MLP-B - MLP-A), oran basina ===")
    print(gain.to_string(index=False))
    print(f"\nToplam sure: {runtime['TOTAL_sec']/60:.1f} dk")


if __name__ == "__main__":
    main()
