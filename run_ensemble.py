"""Kuyruk A — topluluk / istiflenmiş birleştirme.

Soru: RF, GNN ve MLP farkli protokollerde farkli gucler gosteriyor. Hatalari
ilişkisiz mi? Oyleyse birlestirmek mevcut en iyiyi asar mi?

Yeni EGITIM YAPMAZ. Mevcut .npz tahmin dosyalarini okur, bu yuzden dakikalar
surer ve hicbir mevcut sonucu bozmaz.

Dusuncenin can alici noktasi: tum birlestiriciler YALNIZCA geçerleme kümesinden
ogrenilir. Istiflenmis birlestiricinin geçerleme skoru, geçerleme uzerinde
5-kat capraz dogrulama ile DURUST hesaplanir; aksi halde kendi egitim verisinde
olculmus olur ve secim yanlı cikar. Test kumesi yalnizca son raporlamada okunur.

Ciktilar:
    results/ensemble_correlation.csv     taban ogrenicilerin hata iliskisi
    results/ensemble_per_task.csv        tum birlestiriciler, tahlil basina
    results/ensemble_summary.csv         ozet
    results/ensemble_paired_tests.csv    en iyi tek modele karsi eslesmis test
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.evaluate import evaluate_split, pick_thresholds

# (etiket, dosya kalibi, npz anahtari)
BASE = [
    ("RF/morgan+desc", "feature_full_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz", "RF"),
    ("RF/atompair-say", "feature_full_predictions_atompair_2048_count_{p}_seed{s}.npz", "RF"),
    ("RF/desc_full", "feature_full_predictions_desc_full_{p}_seed{s}.npz", "RF"),
    ("MLP-B/morgan+desc", "feature_full_predictions_morgan_r2_2048_plus_desc_full_{p}_seed{s}.npz", "MLP-B"),
    ("GNN-B", "gnn_predictions_{p}_seed{s}.npz", "GNN-B"),
    ("LogReg/morgan", "predictions_{p}_seed{s}.npz", "LogReg"),
]
EPS = 1e-6


def rankn(v: np.ndarray) -> np.ndarray:
    """[0,1] araligina sira-normalizasyonu. Kalibrasyon farklarina duyarsiz."""
    ok = ~np.isnan(v)
    out = np.full_like(v, np.nan, dtype=float)
    if ok.sum() < 2:
        return out
    r = stats.rankdata(v[ok])
    out[ok] = (r - 0.5) / len(r)
    return out


def safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, EPS, 1 - EPS))


def load_bundle(protocol: str, seed: int, y: np.ndarray, mask: np.ndarray):
    """Bir (protokol, seed) icin tum taban ogrenicilerin tahminlerini topla.

    DIKKAT -- satir hizalamasi
    --------------------------
    Tahmin dosyalari ayni molekul KUMESINI icerir ama ayni SIRADA icermez.
    `random_split` indeksleri karisik (permutasyon) sirasinda dondurur ve
    run_all.py o sirayi kaydetmistir; `load_existing_split` ise bolme CSV'sini
    okudugu icin sirali indeks dondurur. Her modelin kendi degerlendirmesi kendi
    sirasiyla hizali oldugu icin bildirilen metrikler dogrudur, ancak tahminleri
    UST USTE koyarken satir i iki dosyada farkli molekule denk gelir.

    Bu nedenle burada once kumelerin ayni oldugu dogrulanir, sonra her dosyanin
    satirlari KANONIK SIRAYA (indekse gore artan) yeniden dizilir. Bu adim
    atlanirsa topluluk, farkli molekullerin tahminlerini toplar ve sonuc
    anlamsiz olur.
    """
    P_va, P_te, used = {}, {}, []
    ref_va = ref_te = None
    for label, tmpl, key in BASE:
        path = "results/" + tmpl.format(p=protocol, s=seed)
        if not os.path.exists(path):
            print(f"    ! atlandi (dosya yok): {label}")
            continue
        d = np.load(path)
        if f"{key}_valid" not in d.files:
            print(f"    ! atlandi (anahtar yok): {label}")
            continue
        v, t = d["valid_idx"], d["test_idx"]
        if ref_va is None:
            ref_va, ref_te = np.sort(v), np.sort(t)
        else:
            # Kumeler ayni olmali; sira farki tolere edilir ve duzeltilir.
            assert np.array_equal(np.sort(v), ref_va), f"{label}: valid KUMESI farkli!"
            assert np.array_equal(np.sort(t), ref_te), f"{label}: test KUMESI farkli!"
        ov, ot = np.argsort(v), np.argsort(t)
        P_va[label] = d[f"{key}_valid"][ov]
        P_te[label] = d[f"{key}_test"][ot]
        used.append(label)
    return P_va, P_te, used, ref_va, ref_te


def task_scores(yt, pt):
    """Tek gorev icin (roc, pr); tek sinif varsa nan."""
    if len(np.unique(yt)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(yt, pt)), float(average_precision_score(yt, pt))


def main() -> None:
    os.makedirs("results", exist_ok=True)
    df, _ = load_tox21()
    y, mask = label_matrix(df)

    corr_rows, task_rows = [], []

    for protocol in C.PROTOCOLS:
        for seed in C.SEEDS:
            print(f"\n===== {protocol} seed{seed} =====")
            P_va, P_te, used, va, te = load_bundle(protocol, seed, y, mask)
            if len(used) < 2:
                print("  yeterli taban ogrenici yok, atlandi")
                continue
            yva, mva = y[va], mask[va]
            yte, mte = y[te], mask[te]
            print(f"  {len(used)} taban ogrenici: {', '.join(used)}")

            # ---------- 1. hata iliskisi (TEST uzerinde, yalnizca betimleyici) ----------
            for j, task in enumerate(TASKS):
                m = mte[:, j] > 0
                if m.sum() < 10 or len(np.unique(yte[m, j])) < 2:
                    continue
                yt = yte[m, j]
                for a in range(len(used)):
                    for b in range(a + 1, len(used)):
                        pa, pb = P_te[used[a]][m, j], P_te[used[b]][m, j]
                        ok = ~(np.isnan(pa) | np.isnan(pb))
                        if ok.sum() < 10:
                            continue
                        # tahmin korelasyonu (sira bazinda; olcek farklarina duyarsiz)
                        rho = stats.spearmanr(pa[ok], pb[ok]).statistic
                        # hata korelasyonu: |y - p| artiklari uzerinde
                        ea = np.abs(yt[ok] - pa[ok])
                        eb = np.abs(yt[ok] - pb[ok])
                        rho_e = stats.spearmanr(ea, eb).statistic
                        corr_rows.append({
                            "protocol": protocol, "seed": seed, "task": task,
                            "model_a": used[a], "model_b": used[b],
                            "pred_spearman": rho, "error_spearman": rho_e})

            # ---------- 2. birlestiriciler ----------
            n_va, n_te = len(va), len(te)
            K = len(used)
            combos: dict[str, tuple[np.ndarray, np.ndarray]] = {}

            # (a) olasilik ortalamasi
            combos["ens-mean"] = (
                np.nanmean([P_va[u] for u in used], axis=0),
                np.nanmean([P_te[u] for u in used], axis=0))

            # (b) logit ortalamasi
            combos["ens-logit"] = (
                expit(np.nanmean([safe_logit(P_va[u]) for u in used], axis=0)),
                expit(np.nanmean([safe_logit(P_te[u]) for u in used], axis=0)))

            # (c) sira ortalamasi -- gorev basina
            rv = np.full((n_va, len(TASKS)), np.nan)
            rt = np.full((n_te, len(TASKS)), np.nan)
            for j in range(len(TASKS)):
                rv[:, j] = np.nanmean([rankn(P_va[u][:, j]) for u in used], axis=0)
                rt[:, j] = np.nanmean([rankn(P_te[u][:, j]) for u in used], axis=0)
            combos["ens-rank"] = (rv, rt)

            # (d) istifleme: gorev basina lojistik regresyon, SADECE gecerleme
            #     Gecerleme skoru 5-kat CV ile DURUST; test tahmini tam gecerlemeyle.
            sv = np.full((n_va, len(TASKS)), np.nan)   # CV dışı (out-of-fold) tahmin
            st = np.full((n_te, len(TASKS)), np.nan)
            for j in range(len(TASKS)):
                m = mva[:, j] > 0
                Xv = np.column_stack([safe_logit(P_va[u][m, j]) for u in used])
                yv = yva[m, j]
                if len(np.unique(yv)) < 2 or int(yv.sum()) < 10:
                    # istifleme icin cok az pozitif -> ortalamaya geri dus
                    sv[m, j] = np.nanmean([P_va[u][m, j] for u in used], axis=0)
                    st[:, j] = np.nanmean([P_te[u][:, j] for u in used], axis=0)
                    continue
                n_splits = min(5, int(yv.sum()))
                oof = np.full(len(yv), np.nan)
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                for tr_i, te_i in skf.split(Xv, yv):
                    lr = LogisticRegression(max_iter=2000, C=1.0,
                                            class_weight="balanced")
                    lr.fit(Xv[tr_i], yv[tr_i])
                    oof[te_i] = lr.predict_proba(Xv[te_i])[:, 1]
                sv[m, j] = oof
                lr = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
                lr.fit(Xv, yv)
                Xt = np.column_stack([safe_logit(P_te[u][:, j]) for u in used])
                st[:, j] = lr.predict_proba(Xt)[:, 1]
            combos["ens-stack"] = (sv, st)

            # ---------- 3. degerlendir ----------
            everything = {u: (P_va[u], P_te[u]) for u in used}
            everything.update(combos)
            for name, (pv, pt) in everything.items():
                thr = pick_thresholds(yva, mva, pv, TASKS)
                for split_name, (yy, mm, pp) in {
                    "valid": (yva, mva, pv), "test": (yte, mte, pt),
                }.items():
                    tab = evaluate_split(yy, mm, pp, TASKS, thresholds=thr)
                    tab["model"] = name
                    tab["kind"] = "topluluk" if name.startswith("ens-") else "taban"
                    tab["protocol"] = protocol
                    tab["seed"] = seed
                    tab["split"] = split_name
                    tab["n_base"] = K
                    task_rows.append(tab)
                mr = float(np.nanmean(task_rows[-1]["roc_auc"]))
                mp = float(np.nanmean(task_rows[-1]["pr_auc"]))
                flag = "  <-- topluluk" if name.startswith("ens-") else ""
                print(f"    {name:20s} test ROC {mr:.4f}  PR {mp:.4f}{flag}")

            pd.concat(task_rows, ignore_index=True).to_csv(
                "results/ensemble_per_task.csv", index=False)

    res = pd.concat(task_rows, ignore_index=True)
    res.to_csv("results/ensemble_per_task.csv", index=False)
    pd.DataFrame(corr_rows).to_csv("results/ensemble_correlation.csv", index=False)

    per_seed = (res.groupby(["protocol", "split", "kind", "model", "seed"])
                  .agg(roc_auc=("roc_auc", "mean"), pr_auc=("pr_auc", "mean"),
                       f1=("f1", "mean")).reset_index())
    summary = (per_seed.groupby(["protocol", "split", "kind", "model"])
                 .agg(roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
                      pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
                      f1_mean=("f1", "mean"), n_seeds=("seed", "count")).reset_index())
    summary.to_csv("results/ensemble_summary.csv", index=False)

    # ---------- 4. eslesmis testler: topluluk vs en iyi tek model ----------
    def holm(p):
        p = np.asarray(p, float); o = np.argsort(p); m = len(p)
        adj = np.empty(m); run = 0.0
        for i, ix in enumerate(o):
            run = max(run, (m - i) * p[ix]); adj[ix] = min(run, 1.0)
        return adj

    rows = []
    for protocol in per_seed["protocol"].unique():
        te = per_seed[(per_seed.protocol == protocol) & (per_seed.split == "test")]
        va = per_seed[(per_seed.protocol == protocol) & (per_seed.split == "valid")]
        # IKI referans kullanilir, cunku tek bir "en iyi tek model" tanimi yanli:
        #
        # (1) gecerleme ile secilen: MLP'ler erken durdurmayi GECERLEME ROC-AUC'suna
        #     gore yaptigi icin gecerleme skoru onlar lehine iyimser yanlidir;
        #     rastgele ormanda boyle bir secim yoktur. Dolayisiyla bu secim
        #     sinir aglarini kayirir.
        # (2) RF/morgan+desc: projenin ANA deneyinde (bu topluluk calismasindan
        #     bagimsiz olarak) en iyi bulunan model. Test ile secilmedigi icin
        #     dairesel degildir.
        base_rank = (va[va.kind == "taban"].groupby("model")["roc_auc"].mean()
                       .sort_values(ascending=False))
        refs = {f"{base_rank.index[0]} (gecerleme ile secilen)": base_rank.index[0]}
        if "RF/morgan+desc" in set(te["model"]):
            refs["RF/morgan+desc (ana deneyin en iyisi)"] = "RF/morgan+desc"
        for ref_label, ref_model in refs.items():
            bv = te[te.model == ref_model].set_index("seed")
            for met in ("roc_auc", "pr_auc"):
                for name in sorted(te[te.kind == "topluluk"]["model"].unique()):
                    ev = te[te.model == name].set_index("seed")
                    idx = sorted(set(ev.index) & set(bv.index))
                    a = ev.loc[idx, met].values
                    b = bv.loc[idx, met].values
                    d = a - b
                    sd = d.std(ddof=1); n = len(d)
                    se = sd / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
                    rows.append({"protocol": protocol, "metrik": met,
                                 "referans": ref_label,
                                 "karsilastirma": f"{name} - {ref_model}",
                                 "n": n, "mean": d.mean(), "std": sd,
                                 "kazanan": f"{int((d > 0).sum())}/{n}",
                                 "ci_lo": d.mean() - tc * se,
                                 "ci_hi": d.mean() + tc * se,
                                 "d_z": d.mean() / sd if sd > 0 else np.nan,
                                 "p_t": stats.ttest_rel(a, b).pvalue})
    t = pd.DataFrame(rows)
    t["p_holm"] = np.nan
    for (p_, m_, r_), g in t.groupby(["protocol", "metrik", "referans"]):
        t.loc[g.index, "p_holm"] = holm(g["p_t"].values)
    t["anlamli"] = np.where(t.p_holm < 0.05, "EVET", "-")
    t.to_csv("results/ensemble_paired_tests.csv", index=False)

    print("\n" + "=" * 104)
    print("OZET (test)")
    print("=" * 104)
    print(summary[summary.split == "test"].sort_values(
        ["protocol", "roc_auc_mean"], ascending=[True, False]).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n" + "=" * 104)
    print("TOPLULUK vs EN IYI TEK MODEL (eslesmis, gecerleme ile secilmis taban)")
    print("=" * 104)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    cr = pd.DataFrame(corr_rows)
    if len(cr):
        print("\n--- Hata iliskisi: en az iliskili cift (dusuk = birlestirmeye uygun) ---")
        g = (cr.groupby(["model_a", "model_b"])
               .agg(pred_rho=("pred_spearman", "mean"),
                    err_rho=("error_spearman", "mean")).reset_index()
               .sort_values("err_rho"))
        print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
