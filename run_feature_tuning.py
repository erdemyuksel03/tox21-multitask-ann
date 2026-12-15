"""Asama B-1 — kazanan temsiller icin hiperparametre ayari. SADECE validation.

Neden gerekli: MLP hiperparametreleri (dropout, weight decay) Morgan-2048 icin
secilmisti. Yeni temsillerin boyutu cok farkli (desc_full 214, morgan+desc_full
2262); ilk katman tamamen degisiyor, dolayisiyla uygun duzenlileştirme de
degisiyor. Yeniden ayarlamadan karsilastirmak, yeni temsile haksizlik eder
(ya da haksiz avantaj verir).

Protokol: scaffold, seed 0, SADECE validation. Test seti bu betikte HIC okunmaz.

CPU butcesi gerekcesi (raporda sinirlama olarak yazilacak):
  - MLP-B: dropout {0.3, 0.5} x wd {1e-3, 3e-3, 1e-2}          -> 6 konfig
  - MLP-A: dropout 0.5 sabit, wd {3e-3, 1e-2, 3e-2}            -> 3 konfig
    (MLP-A tek koşuda 12 ayri ag egittigi icin ~4 kat pahali; gridi daralttik.
     dropout 0.5 secildi cunku Morgan taramasinda her iki MLP icin de 0.5
     kazanmisti.)
  - RF: max_features {sqrt, 0.1}, 500 agac                     -> 2 konfig
  - pos_weight_cap projedeki degerlerde sabit: MLP-B 10, MLP-A 50.

Ciktilar:
    results/feature_tuning.csv               tum tarama kaydi (izlenebilirlik)
    results/feature_selected_configs.json    run_feature_full.py'nin okudugu secimler
"""
from __future__ import annotations

import itertools
import json
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import label_matrix, load_tox21
from src.features_extra import build_prepared
from src.splits import make_split
from src.train import MLPConfig, mean_val_auc, train_classical, train_multitask_mlp, train_singletask_mlp

# Taramadan (results/feature_screen.csv) cikan 4 aday
REPRESENTATIONS = [
    "desc_full",                     # surpriz kazanan: parmak izi YOK
    "morgan_r2_2048+desc_full",      # en iyi genel skor (MLP-C'nin duzgun hali)
    "atompair_2048_count",           # en iyi PR-AUC (parmak izi ailesi icinde)
    "atompair_2048",                 # topoloji iddiasinin saf testi
]

OUT_CSV = "results/feature_tuning.csv"
OUT_JSON = "results/feature_selected_configs.json"
SEED = C.FOCUS_SEED
RF_TREES = 500


def mean_val_pr_auc(y, mask, proba) -> float:
    from sklearn.metrics import average_precision_score
    vals = []
    for j in range(y.shape[1]):
        m = mask[:, j] > 0
        yt, yp = y[m, j], proba[m, j]
        ok = ~np.isnan(yp)
        yt, yp = yt[ok], yp[ok]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(float(average_precision_score(yt, yp)))
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    os.makedirs("results", exist_ok=True)

    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    y, mask = label_matrix(df)
    tr, va, te = make_split("scaffold", df, SEED)
    del te   # TEST SETI KULLANILMAZ
    print(f"train={len(tr)}  valid={len(va)}  (test okunmuyor)")

    ytr, yva, mtr, mva = y[tr], y[va], mask[tr], mask[va]

    rows: list[dict] = []
    selected: dict[str, dict] = {}

    for rep in REPRESENTATIONS:
        t0 = time.time()
        print(f"\n{'='*70}\n{rep}\n{'='*70}")
        X = build_prepared(rep, smiles, tr)
        Xtr, Xva = X[tr], X[va]
        print(f"  boyut: {X.shape[1]}  ({time.time()-t0:.0f}s hazirlandi)")

        def log(model, cfg_dict, proba, sec):
            r = {"representation": rep, "dim": int(X.shape[1]), "model": model,
                 "config": json.dumps(cfg_dict, sort_keys=True),
                 "valid_roc_auc": mean_val_auc(yva, mva, proba),
                 "valid_pr_auc": mean_val_pr_auc(yva, mva, proba),
                 "sec": round(sec, 1)}
            rows.append(r)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(f"    {model:7s} {str(cfg_dict):52s} "
                  f"ROC {r['valid_roc_auc']:.4f}  PR {r['valid_pr_auc']:.4f}  "
                  f"({r['sec']}s)")
            return r

        # ---------- MLP-B (cok-gorevli) ----------
        print("  -- MLP-B --")
        best_b, best_b_auc = None, -np.inf
        for dropout, wd in itertools.product([0.3, 0.5], [1e-3, 3e-3, 1e-2]):
            spec = {"hidden": [1024, 512], "dropout": dropout,
                    "weight_decay": wd, "pos_weight_cap": 10.0}
            cfg = MLPConfig(hidden=(1024, 512), dropout=dropout, weight_decay=wd,
                            pos_weight_cap=10.0, lr=C.LR, batch_size=C.BATCH_SIZE,
                            max_epochs=C.MAX_EPOCHS, patience=C.PATIENCE)
            t = time.time()
            outs, _ = train_multitask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva], cfg, SEED)
            r = log("MLP-B", spec, outs[0], time.time() - t)
            if r["valid_roc_auc"] > best_b_auc:
                best_b_auc, best_b = r["valid_roc_auc"], spec

        # ---------- MLP-A (tek-gorevli, daraltilmis grid) ----------
        print("  -- MLP-A --")
        best_a, best_a_auc = None, -np.inf
        for wd in [3e-3, 1e-2, 3e-2]:
            spec = {"hidden": [512, 128], "dropout": 0.5,
                    "weight_decay": wd, "pos_weight_cap": 50.0}
            cfg = MLPConfig(hidden=(512, 128), dropout=0.5, weight_decay=wd,
                            pos_weight_cap=50.0, lr=C.LR, batch_size=C.BATCH_SIZE,
                            max_epochs=C.SINGLETASK_MAX_EPOCHS,
                            patience=C.SINGLETASK_PATIENCE)
            t = time.time()
            outs, _ = train_singletask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva], cfg, SEED)
            r = log("MLP-A", spec, outs[0], time.time() - t)
            if r["valid_roc_auc"] > best_a_auc:
                best_a_auc, best_a = r["valid_roc_auc"], spec

        # ---------- Random Forest ----------
        print("  -- RF --")
        best_rf, best_rf_auc = None, -np.inf
        for mf in ["sqrt", 0.1]:
            spec = {"n_estimators": RF_TREES, "max_features": mf}
            t = time.time()
            outs = train_classical("rf", Xtr, ytr, mtr, [Xva], SEED,
                                   max_features=mf, n_estimators=RF_TREES)
            r = log("RF", spec, outs[0], time.time() - t)
            if r["valid_roc_auc"] > best_rf_auc:
                best_rf_auc, best_rf = r["valid_roc_auc"], spec

        selected[rep] = {
            "dim": int(X.shape[1]),
            "MLP-B": best_b, "MLP-B_valid_auc": best_b_auc,
            "MLP-A": best_a, "MLP-A_valid_auc": best_a_auc,
            "RF": best_rf, "RF_valid_auc": best_rf_auc,
        }
        print(f"  SECILEN -> MLP-B {best_b} ({best_b_auc:.4f})")
        print(f"             MLP-A {best_a} ({best_a_auc:.4f})")
        print(f"             RF    {best_rf} ({best_rf_auc:.4f})")
        print(f"  temsil toplam suresi: {time.time()-t0:.0f}s")

    with open(OUT_JSON, "w") as f:
        json.dump(selected, f, indent=2)

    print(f"\n{len(rows)} konfigurasyon -> {OUT_CSV}")
    print(f"secimler -> {OUT_JSON}")
    print("\n=== SECILEN DEGERLER OZETI ===")
    for rep, s in selected.items():
        print(f"\n{rep}  (boyut {s['dim']})")
        for m in ("MLP-B", "MLP-A", "RF"):
            print(f"  {m:7s} {s[m]}  val ROC-AUC {s[f'{m}_valid_auc']:.4f}")


if __name__ == "__main__":
    main()
