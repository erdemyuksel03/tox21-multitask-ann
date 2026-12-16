"""Tahlil basina (3) taban orana gore normalize edilmis kazanc ve
(4) molekul duzeyinde bootstrap guven araliklari.

Model: RF / morgan_r2_2048+desc_full, iskelet protokolu, 10 tohum
(tohum 0-4 feature_full_predictions_*, tohum 5-9 seeds10_feature_predictions_*).

(3) Taban orana gore normalize tahlil tablosu
    lift_kuresel = PR-AUC / (veri kumesinin genelindeki pozitif oran)
                   (task_stats.csv, 'rastgele siralamanin kac kati')
    lift_test    = PR-AUC / (o tohumun test kumesindeki pozitif oran)
    Ham PR-AUC tahlilleri taban oranlarina gore haksiz siralar; bu tablo
    siralamanin tersine donup donmedigini gosterir.

(4) Bootstrap guven araliklari
    Her tohumda test kumesinin etiketli molekulleri 200 kez yerine koyarak
    yeniden orneklenir (molekul duzeyinde, yani bir molekul secildiginde o
    tahlildeki etiketi ve tahmini birlikte gelir). Her yeniden ornekte ROC-AUC
    ve PR-AUC yeniden hesaplanir. Tohumlar BIRLESTIRILIR: 10 tohum x 200
    ornek = 2000 degerin %2,5 ve %97,5 yuzdelikleri bildirilir. Boylece GA hem
    ornekleme hem tohum degiskenligini icerir. Tek sinifli yeniden ornekler
    atilir (nan).

Girdiler: results/*_predictions_morgan_r2_2048_plus_desc_full_scaffold_seed*.npz,
          results/task_stats.csv

Ciktilar:
  results/pertask_lift.csv
  results/pertask_bootstrap_ci.csv
"""

import io
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "results"
TASKS = ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
         "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"]
N_BOOT = 200
PROTOKOL = "scaffold"


def yol(tohum):
    if tohum <= 4:
        return "%s/feature_full_predictions_morgan_r2_2048_plus_desc_full_%s_seed%d.npz" % (RES, PROTOKOL, tohum)
    return "%s/seeds10_feature_predictions_morgan_r2_2048_plus_desc_full_%s_seed%d.npz" % (RES, PROTOKOL, tohum)


def main():
    ts = pd.read_csv("%s/task_stats.csv" % RES).set_index("task")
    lift_rows, boot_rows = [], []
    ham = {t: [] for t in TASKS}      # tohum basina (roc, pr, taban)

    for tohum in range(10):
        p = yol(tohum)
        if not os.path.exists(p):
            print("  ! dosya yok:", p)
            continue
        d = np.load(p)
        skor, y, mask = d["RF_test"], d["y_test"], d["mask_test"]
        rng = np.random.default_rng(12345 + tohum)
        for j, t in enumerate(TASKS):
            sel = mask[:, j] > 0.5
            yv = y[sel, j].astype(int)
            sv = np.asarray(skor[sel, j], dtype=float)
            if len(np.unique(yv)) < 2:
                continue
            n = len(yv)
            roc = roc_auc_score(yv, sv)
            pr = average_precision_score(yv, sv)
            taban_test = yv.mean()
            ham[t].append((tohum, roc, pr, taban_test, n, int(yv.sum())))
            # bootstrap
            for b in range(N_BOOT):
                idx = rng.integers(0, n, n)
                yb, sb = yv[idx], sv[idx]
                if len(np.unique(yb)) < 2:
                    boot_rows.append((t, tohum, np.nan, np.nan))
                    continue
                boot_rows.append((t, tohum, roc_auc_score(yb, sb),
                                  average_precision_score(yb, sb)))

    # --- (3) lift tablosu ---
    for t in TASKS:
        if not ham[t]:
            continue
        a = np.array([[r[1], r[2], r[3]] for r in ham[t]])
        taban_kuresel = float(ts.loc[t, "positive_rate"])
        lift_rows.append(dict(
            task=t, model="RF/morgan+desc", protokol=PROTOKOL,
            n_tohum=len(ham[t]),
            n_pozitif_veri=int(ts.loc[t, "n_positive"]),
            taban_oran_kuresel=taban_kuresel,
            taban_oran_test=float(a[:, 2].mean()),
            roc_auc=float(a[:, 0].mean()), roc_auc_std=float(a[:, 0].std(ddof=1)),
            pr_auc=float(a[:, 1].mean()), pr_auc_std=float(a[:, 1].std(ddof=1)),
            lift_kuresel=float(a[:, 1].mean()) / taban_kuresel,
            lift_test=float((a[:, 1] / a[:, 2]).mean()),
            lift_test_std=float((a[:, 1] / a[:, 2]).std(ddof=1)),
        ))
    lift = pd.DataFrame(lift_rows)
    lift["pr_auc_sirasi"] = lift["pr_auc"].rank(ascending=False).astype(int)
    lift["lift_sirasi"] = lift["lift_kuresel"].rank(ascending=False).astype(int)
    lift["sira_degisimi"] = lift["pr_auc_sirasi"] - lift["lift_sirasi"]
    lift = lift.sort_values("lift_kuresel", ascending=False)
    lift.to_csv("%s/pertask_lift.csv" % RES, index=False)

    # --- (4) bootstrap GA ---
    bt = pd.DataFrame(boot_rows, columns=["task", "tohum", "roc_auc", "pr_auc"])
    ci_rows = []
    for t in TASKS:
        s = bt[bt["task"] == t]
        if len(s) == 0:
            continue
        r = s["roc_auc"].dropna().values
        pq = s["pr_auc"].dropna().values
        obs = np.array([[x[1], x[2]] for x in ham[t]])
        ci_rows.append(dict(
            task=t, model="RF/morgan+desc", protokol=PROTOKOL,
            n_tohum=s["tohum"].nunique(), n_boot_tohum_basina=N_BOOT,
            n_boot_toplam=len(r),
            roc_auc_gozlenen=float(obs[:, 0].mean()),
            roc_auc_boot_ort=float(r.mean()),
            roc_auc_ga_alt=float(np.percentile(r, 2.5)),
            roc_auc_ga_ust=float(np.percentile(r, 97.5)),
            pr_auc_gozlenen=float(obs[:, 1].mean()),
            pr_auc_boot_ort=float(pq.mean()),
            pr_auc_ga_alt=float(np.percentile(pq, 2.5)),
            pr_auc_ga_ust=float(np.percentile(pq, 97.5)),
        ))
    ci = pd.DataFrame(ci_rows)
    ci["roc_ga_genislik"] = ci["roc_auc_ga_ust"] - ci["roc_auc_ga_alt"]
    ci["pr_ga_genislik"] = ci["pr_auc_ga_ust"] - ci["pr_auc_ga_alt"]
    ci["roc_ga_0.5_ustunde"] = ci["roc_auc_ga_alt"] > 0.5
    ci = ci.sort_values("task")
    ci.to_csv("%s/pertask_bootstrap_ci.csv" % RES, index=False)

    print("[yazildi] pertask_lift.csv          satir =", len(lift))
    print("[yazildi] pertask_bootstrap_ci.csv  satir =", len(ci))
    print("\n=== (3) Taban orana gore normalize tablo (lift'e gore sirali) ===")
    print(lift[["task", "n_pozitif_veri", "taban_oran_kuresel", "pr_auc",
                "pr_auc_std", "lift_kuresel", "pr_auc_sirasi", "lift_sirasi",
                "sira_degisimi"]].to_string(index=False))
    print("\n=== (4) Bootstrap %95 GA (10 tohum x 200 = 2000 ornek) ===")
    print(ci[["task", "roc_auc_gozlenen", "roc_auc_ga_alt", "roc_auc_ga_ust",
              "pr_auc_gozlenen", "pr_auc_ga_alt", "pr_auc_ga_ust",
              "pr_ga_genislik"]].to_string(index=False))
    print("\nTum tahlillerde ROC GA alt siniri 0,5 ustunde mi? ",
          bool(ci["roc_ga_0.5_ustunde"].all()))


if __name__ == "__main__":
    main()
