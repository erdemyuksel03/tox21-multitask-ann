"""GNN tam deneyleri: 2 varyant x 2 protokol x 5 seed.

Mevcut sonuclari BOZMAZ: yalnizca results/gnn_* dosyalarina yazar.
Bolmeler splits/ altindaki MEVCUT dosyalardan okunur — yeniden uretilmez.

Kullanim:
    python run_gnn.py                # tum deneyler
    python run_gnn.py --seeds 0      # hizli kontrol

Ciktilar:
    results/gnn_per_task_results.csv
    results/gnn_per_seed_means.csv
    results/gnn_summary.csv
    results/gnn_predictions_<protocol>_seed<seed>.npz
    results/gnn_histories.json
    results/gnn_runtime.json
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
from src.features import descriptor_matrix
from src.graph_data import build_graphs, graph_stats
from src.gnn_train import GNNConfig, load_existing_split, train_gnn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--protocols", nargs="*", default=C.PROTOCOLS)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    t_start = time.time()
    df, _ = load_tox21()
    y, mask = label_matrix(df)
    n = len(df)

    print("Grafikler kuruluyor...")
    graphs_plain = build_graphs(df["canonical_smiles"].tolist(), y, mask)
    stats = graph_stats(graphs_plain)
    print(json.dumps(stats, indent=2))
    with open("results/gnn_graph_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    D_raw = descriptor_matrix(df["canonical_smiles"].tolist())

    all_rows, histories, runtime = [], {}, {}

    for protocol in args.protocols:
        for seed in args.seeds:
            tag = f"{protocol}_seed{seed}"
            print(f"\n===== {tag} =====")
            tr, va, te = load_existing_split(protocol, seed, n)

            # Tanimlayici olcekleme SADECE train bolumunden
            mu, sd = D_raw[tr].mean(0), D_raw[tr].std(0) + 1e-8
            graphs_desc = build_graphs(
                df["canonical_smiles"].tolist(), y, mask,
                descriptors=((D_raw - mu) / sd).astype(np.float32),
            )

            variants = {
                "GNN": (graphs_plain, GNNConfig(**C.GNN, lr=C.LR,
                                                batch_size=C.BATCH_SIZE,
                                                max_epochs=C.GNN_MAX_EPOCHS,
                                                patience=C.GNN_PATIENCE)),
                "GNN-B": (graphs_desc, GNNConfig(**C.GNN_B, lr=C.LR,
                                                 batch_size=C.BATCH_SIZE,
                                                 max_epochs=C.GNN_MAX_EPOCHS,
                                                 patience=C.GNN_PATIENCE,
                                                 use_descriptors=True)),
            }

            npz = {}
            for name, (graphs, cfg) in variants.items():
                t = time.time()
                (p_va, p_te), hist = train_gnn(
                    graphs, tr, va, [va, te], y, mask, cfg, seed
                )
                runtime[f"{tag}/{name}"] = round(time.time() - t, 1)
                histories[f"{tag}/{name}"] = hist
                print(f"  {name}: {runtime[f'{tag}/{name}']}s, "
                      f"epoch {hist['best_epoch']+1}, "
                      f"val AUC {hist['best_valid_auc']:.4f}, "
                      f"{hist['n_parameters']:,} parametre")

                thr = pick_thresholds(y[va], mask[va], p_va, TASKS)
                for split_name, (idx, pp) in {
                    "valid": (va, p_va), "test": (te, p_te)
                }.items():
                    tab = evaluate_split(y[idx], mask[idx], pp, TASKS, thresholds=thr)
                    tab["model"] = name
                    tab["protocol"] = protocol
                    tab["seed"] = seed
                    tab["split"] = split_name
                    all_rows.append(tab)

                npz[f"{name}_valid"] = p_va
                npz[f"{name}_test"] = p_te
                npz[f"{name}_thresholds"] = np.array([thr[t_] for t_ in TASKS])

            npz.update(y_test=y[te], mask_test=mask[te], test_idx=te,
                       valid_idx=va, train_idx=tr)
            np.savez_compressed(f"results/gnn_predictions_{tag}.npz", **npz)

    res = pd.concat(all_rows, ignore_index=True)
    res.to_csv("results/gnn_per_task_results.csv", index=False)

    per_seed = (
        res.groupby(["protocol", "split", "model", "seed"])
        .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
             f1=("f1", "mean"), precision=("precision", "mean"),
             recall=("recall", "mean"))
        .reset_index()
    )
    per_seed.to_csv("results/gnn_per_seed_means.csv", index=False)
    summary = (
        per_seed.groupby(["protocol", "split", "model"])
        .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
             pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
             f1_mean=("f1", "mean"), f1_std=("f1", "std"),
             n_seeds=("seed", "count"))
        .reset_index()
    )
    summary.to_csv("results/gnn_summary.csv", index=False)

    with open("results/gnn_histories.json", "w") as f:
        json.dump(histories, f)
    runtime["TOTAL_sec"] = round(time.time() - t_start, 1)
    with open("results/gnn_runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    print("\n=== GNN TEST OZETI ===")
    print(summary[summary["split"] == "test"].to_string(index=False))
    print(f"\nToplam sure: {runtime['TOTAL_sec']/60:.1f} dk")


if __name__ == "__main__":
    main()
