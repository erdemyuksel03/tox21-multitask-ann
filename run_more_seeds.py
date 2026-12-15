"""Kuyruk C — tohum sayisini 5'ten 10'a cikar.

Neden: raporun EN BUYUK sinirlamasi tohum sayisidir. Bes tohumla eslesmis
t testinin gucu dusuktur; 0,01 mertebesindeki gercek etkiler saptanamaz.
On tohum, guven araliklarini yaklasik 1,4 kat daraltir ve "paylasim yardim
etmiyor" sonucunu belirgin olarak daha savunulabilir kilar.

Yeni bilgi uretmez; var olani saglamlastirir. Bu nedenle yalnizca ANA
karsilastirmalarda kullanilan modeller kosulur:
  Morgan ailesi : MLP-A-eq, MLP-B, MLP-C, MLP-D, RandomForest, LogReg
  En iyi iki temsil : MLP-A, MLP-B, RF  (desc_full ve morgan+desc_full)
  GNN            : --gnn verilirse (en yavas; en sona birakildi)

MEVCUT SONUCLARI BOZMAZ. Yeni tohumlar (5-9) ayri dosyalara yazilir; birlestirme
analiz asamasinda yapilir. Mevcut 0-4 tohumlu dosyalara dokunulmaz.
Bolme dosyalari splits/ altina eklenir (ayni isimlendirme kurali).

Ciktilar:
    splits/split_<protocol>_seed<5..9>.csv
    results/seeds10_leakage.csv
    results/seeds10_per_task.csv
    results/seeds10_predictions_<protocol>_seed<seed>.npz
    results/seeds10_feature_predictions_<rep>_<protocol>_seed<seed>.npz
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
from src.features_extra import build_prepared
from src.splits import check_leakage, make_split, save_split
from src.train import (MLPConfig, train_classical, train_multitask_mlp,
                       train_singletask_mlp)

NEW_SEEDS = [5, 6, 7, 8, 9]
FEATURE_REPS = ["desc_full", "morgan_r2_2048+desc_full"]
CONFIG_JSON = "results/feature_selected_configs.json"


def mlp_cfg(spec: dict, single: bool) -> MLPConfig:
    return MLPConfig(
        hidden=tuple(spec["hidden"]), dropout=spec["dropout"],
        weight_decay=spec["weight_decay"], pos_weight_cap=spec["pos_weight_cap"],
        lr=C.LR, batch_size=C.BATCH_SIZE,
        max_epochs=C.SINGLETASK_MAX_EPOCHS if single else C.MAX_EPOCHS,
        patience=C.SINGLETASK_PATIENCE if single else C.PATIENCE)


def safe(rep: str) -> str:
    return rep.replace("+", "_plus_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=NEW_SEEDS)
    ap.add_argument("--protocols", nargs="*", default=C.PROTOCOLS)
    ap.add_argument("--gnn", action="store_true", help="GNN'leri de kosar (yavas)")
    ap.add_argument("--skip-morgan", action="store_true")
    ap.add_argument("--skip-features", action="store_true")
    args = ap.parse_args()
    for d in ("results", "splits"):
        os.makedirs(d, exist_ok=True)

    t_start = time.time()
    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    n = len(df)
    y, mask = label_matrix(df)
    print(f"{n} molekul, {len(TASKS)} gorev")

    print("Morgan parmak izi ve 6 tanimlayici hesaplaniyor...")
    X_m = morgan_matrix(smiles).astype(np.float32)
    D_raw = descriptor_matrix(smiles)

    selected = {}
    if os.path.exists(CONFIG_JSON):
        with open(CONFIG_JSON) as f:
            selected = json.load(f)

    rows, leak_rows, runtime = [], [], {}

    def flush():
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(
                "results/seeds10_per_task.csv", index=False)

    # ---------------- 1. bolmeleri uret + sizinti denetimi ----------------
    splits_cache = {}
    for protocol in args.protocols:
        for seed in args.seeds:
            sp = make_split(protocol, df, seed)
            path = save_split(df, sp, protocol, seed, "splits")
            lk = check_leakage(df, sp)
            lk.update(protocol=protocol, seed=seed)
            leak_rows.append(lk)
            splits_cache[(protocol, seed)] = sp
            print(f"  {os.path.basename(path)}: train={len(sp[0])} "
                  f"valid={len(sp[1])} test={len(sp[2])}  "
                  f"smiles_ortusme={lk.get('smiles_overlap_train_test')} "
                  f"iskelet_ortusme={lk.get('scaffold_overlap_train_test')}")
    pd.DataFrame(leak_rows).to_csv("results/seeds10_leakage.csv", index=False)

    # ---------------- 2. Morgan ailesi ----------------
    if not args.skip_morgan:
        for protocol in args.protocols:
            for seed in args.seeds:
                tr, va, te = splits_cache[(protocol, seed)]
                ytr, yva, yte = y[tr], y[va], y[te]
                mtr, mva, mte = mask[tr], mask[va], mask[te]
                # 6 tanimlayici olcekleme SADECE train'den
                mu, sd = D_raw[tr].mean(0), D_raw[tr].std(0) + 1e-8
                X_md = np.hstack([X_m, (D_raw - mu) / sd]).astype(np.float32)

                print(f"\n===== Morgan ailesi | {protocol} seed{seed} =====")
                preds = {}
                jobs = [
                    ("MLP-A-eq", X_m, C.MLP_A, "single"),
                    ("MLP-B", X_m, C.MLP_B, "multi"),
                    ("MLP-C", X_md, C.MLP_C, "multi"),
                    ("MLP-D", X_md, C.MLP_D, "single"),
                ]
                for name, Xf, spec, kind in jobs:
                    t0 = time.time()
                    trainer = (train_singletask_mlp if kind == "single"
                               else train_multitask_mlp)
                    outs, _ = trainer(Xf[tr], ytr, mtr, Xf[va], yva, mva,
                                      [Xf[va], Xf[te]], mlp_cfg(spec, kind == "single"),
                                      seed)
                    preds[name] = outs
                    runtime[f"{protocol}_seed{seed}/{name}"] = round(time.time() - t0, 1)
                    print(f"  {name:10s} {time.time()-t0:7.1f}s")

                t0 = time.time()
                preds["RandomForest"] = train_classical(
                    "rf", X_m[tr], ytr, mtr, [X_m[va], X_m[te]], seed,
                    n_estimators=C.RF["n_estimators"],
                    max_features=C.RF["max_features"])
                print(f"  {'RF':10s} {time.time()-t0:7.1f}s")
                t0 = time.time()
                # DIKKAT: train_classical "lr" bekler, "logreg" degil.
                preds["LogReg"] = train_classical(
                    "lr", X_m[tr], ytr, mtr, [X_m[va], X_m[te]], seed, C=C.LOGREG["C"])
                print(f"  {'LogReg':10s} {time.time()-t0:7.1f}s")

                npz = {}
                for name, (p_va, p_te) in preds.items():
                    thr = pick_thresholds(yva, mva, p_va, TASKS)
                    for sn, (yy, mm, pp) in {"valid": (yva, mva, p_va),
                                             "test": (yte, mte, p_te)}.items():
                        tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                        tab["model"] = name
                        tab["representation"] = "Morgan+6tanim" if name in ("MLP-C", "MLP-D") else "Morgan-2048"
                        tab["protocol"] = protocol
                        tab["seed"] = seed
                        tab["split"] = sn
                        rows.append(tab)
                    npz[f"{name}_valid"] = p_va
                    npz[f"{name}_test"] = p_te
                    npz[f"{name}_thresholds"] = np.array([thr[t_] for t_ in TASKS])
                    print(f"    {name:12s} test ROC "
                          f"{float(np.nanmean(rows[-1]['roc_auc'])):.4f}")
                npz.update(y_valid=yva, y_test=yte, mask_valid=mva, mask_test=mte,
                           train_idx=tr, valid_idx=va, test_idx=te)
                np.savez_compressed(
                    f"results/seeds10_predictions_{protocol}_seed{seed}.npz", **npz)
                flush()

    # ---------------- 3. en iyi iki temsil ----------------
    if not args.skip_features:
        if not selected:
            print(f"\n! {CONFIG_JSON} yok, temsil asamasi atlandi")
        else:
            for rep in FEATURE_REPS:
                if rep not in selected:
                    print(f"! {rep} secim dosyasinda yok, atlandi")
                    continue
                spec_all = selected[rep]
                for protocol in args.protocols:
                    for seed in args.seeds:
                        tr, va, te = splits_cache[(protocol, seed)]
                        X = build_prepared(rep, smiles, tr)
                        ytr, yva, yte = y[tr], y[va], y[te]
                        mtr, mva, mte = mask[tr], mask[va], mask[te]
                        print(f"\n===== {rep} ({X.shape[1]}) | {protocol} seed{seed} =====")
                        npz = {}
                        for model in ("MLP-B", "MLP-A", "RF"):
                            spec = spec_all[model]
                            t0 = time.time()
                            if model == "RF":
                                outs = train_classical(
                                    "rf", X[tr], ytr, mtr, [X[va], X[te]], seed,
                                    max_features=spec["max_features"],
                                    n_estimators=spec["n_estimators"])
                            else:
                                trainer = (train_multitask_mlp if model == "MLP-B"
                                           else train_singletask_mlp)
                                outs, _ = trainer(
                                    X[tr], ytr, mtr, X[va], yva, mva,
                                    [X[va], X[te]],
                                    mlp_cfg(spec, model == "MLP-A"), seed)
                            p_va, p_te = outs
                            runtime[f"{rep}|{protocol}_seed{seed}/{model}"] = \
                                round(time.time() - t0, 1)
                            thr = pick_thresholds(yva, mva, p_va, TASKS)
                            for sn, (yy, mm, pp) in {
                                "valid": (yva, mva, p_va),
                                "test": (yte, mte, p_te)}.items():
                                tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                                tab["model"] = model
                                tab["representation"] = rep
                                tab["dim"] = int(X.shape[1])
                                tab["protocol"] = protocol
                                tab["seed"] = seed
                                tab["split"] = sn
                                rows.append(tab)
                            npz[f"{model}_valid"] = p_va
                            npz[f"{model}_test"] = p_te
                            npz[f"{model}_thresholds"] = np.array(
                                [thr[t_] for t_ in TASKS])
                            print(f"  {model:6s} {time.time()-t0:7.1f}s  test ROC "
                                  f"{float(np.nanmean(rows[-1]['roc_auc'])):.4f}")
                        npz.update(y_valid=yva, y_test=yte, mask_valid=mva,
                                   mask_test=mte, train_idx=tr, valid_idx=va,
                                   test_idx=te)
                        np.savez_compressed(
                            f"results/seeds10_feature_predictions_{safe(rep)}"
                            f"_{protocol}_seed{seed}.npz", **npz)
                        flush()

    # ---------------- 4. GNN (istege bagli) ----------------
    if args.gnn:
        print("\n===== GNN asamasi =====")
        try:
            from src.gnn_train import train_gnn_for_split
            print("  (src.gnn_train.train_gnn_for_split kullanilacak)")
        except ImportError as e:
            print(f"  ! GNN atlandi: {e}")
        else:
            print("  ! GNN icin ayri bir surucu gerekiyor; run_gnn.py --seeds 5 6 7 8 9")
            print("    komutu ile ayrica kosulmali (bu betik onu cagirmaz).")

    flush()
    with open("results/seeds10_runtime.json", "w") as f:
        json.dump(runtime, f, indent=2)

    if not rows:
        print("\nHic model kosulmadi (yalnizca bolmeler uretildi).")
        print(f"Toplam sure: {(time.time()-t_start)/60:.1f} dk")
        return

    res = pd.concat(rows, ignore_index=True)
    per_seed = (res.groupby(["representation", "model", "protocol", "split", "seed"])
                  .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
                       f1=("f1", "mean")).reset_index())
    per_seed.to_csv("results/seeds10_per_seed_means.csv", index=False)
    summary = (per_seed.groupby(["representation", "model", "protocol", "split"])
                 .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
                      pr_auc_mean=("pr_auc", "mean"), n_seeds=("seed", "count"))
                 .reset_index())
    summary.to_csv("results/seeds10_summary.csv", index=False)

    print("\n" + "=" * 100)
    print("YENI TOHUMLAR (5-9) OZETI -- test")
    print("=" * 100)
    print(summary[summary.split == "test"].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nToplam sure: {(time.time()-t_start)/60:.1f} dk")
    print("TAMAMLANDI. Birlestirme icin: python analyze_seeds10.py")


if __name__ == "__main__":
    main()
