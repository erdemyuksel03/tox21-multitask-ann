"""Hoca geri bildirimine yanit veren analizler + gercek istatistiksel testler.

Bu betik YENIDEN EGITIM YAPMAZ; mevcut results/*.csv ve *.npz dosyalarindan
uretir. Calistirma: python analyze_feedback.py

Geri bildirim maddeleri ve karsiliklari
---------------------------------------
F1  "ensure that missing assay labels are handled consistently across all models
     and evaluation metrics"
    -> Bolum 1: her modelin eksik etiketi nasil ele aldigi + DOGRULAMA: tum
       modeller her gorev/bolme icin AYNI sayida hucre uzerinde mi puanlaniyor?

F2  "clarify how class imbalance will be addressed for individual toxicity tests"
    -> Bolum 2: gorev bazinda pozitif oranlari ve her modelin o gorev icin
       kullandigi GERCEK sinif agirligi.

F5  "Consider reporting per-assay ROC-AUC and PR-AUC alongside average results"
    -> Bolum 3: tahlil bazinda ROC-AUC *ve* PR-AUC tablolari (8 model, 2 protokol).
       Mevcut durumda yalnizca ROC-AUC tablosu vardi.

E2  (bizim bulgumuz) "anlamli" etiketleri gercek bir teste dayanmiyordu
    -> Bolum 4: eslenmis t-testi + Wilcoxon + Holm duzeltmesi, proposal'da
       taahhut edilen "fark > seed std ve 5/5 ayni yon" kuralinin YANINDA.

Ciktilar: results/consistency_masking.csv, results/class_imbalance_per_task.csv,
results/per_task_metrics_<protocol>.csv, results/paired_tests.csv,
reports/tables_feedback.md
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from src import config as C
from src.data import TASKS, label_matrix, load_tox21
from src.models import compute_pos_weights
from src.splits import make_split

PER_TASK = "results/combined_per_task.csv"       # 8 modelin hepsi
PER_SEED = "results/per_seed_means.csv"
PER_SEED_GNN = "results/gnn_per_seed_means.csv"

MODEL_ORDER = ["Majority", "LogReg", "RandomForest",
               "MLP-A", "MLP-B", "MLP-C", "GNN", "GNN-B"]

md: list[str] = []


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    md.append(f"\n## {title}\n")


def emit(df: pd.DataFrame, path: str | None = None, floatfmt: str = "%.3f") -> None:
    """Konsola ve markdown'a yaz; istege bagli CSV."""
    print(df.to_string(index=False))
    md.append(df.to_markdown(index=False, floatfmt=floatfmt.replace("%", "").replace("f", "f")))
    md.append("")
    if path:
        df.to_csv(path, index=False)
        print(f"  -> {path}")


# =====================================================================
# BOLUM 1 (F1) — eksik etiket islemenin tutarliligi
# =====================================================================

def bolum1_masking(per_task: pd.DataFrame) -> None:
    section("BOLUM 1 (F1) — Eksik etiketler tum modellerde tutarli mi?")

    md.append(
        "Tox21'de etiketlerin %17,1'i eksiktir (molekul her tahlilde test "
        "edilmemistir). Hoca bu eksikligin **tum modellerde ve tum metriklerde "
        "tutarli** ele alinmasini istedi. Once hangi mekanizmanin kullanildigi, "
        "sonra bunun dogrulanmasi.\n"
    )

    mech = pd.DataFrame([
        {"model": "Majority", "egitimde": "gorev basina train pozitif orani, SADECE etiketli hucrelerden",
         "mekanizma": "etiketli alt kume"},
        {"model": "LogReg", "egitimde": "gorev basina ayri model; o gorevde etiketli satirlar",
         "mekanizma": "satir filtresi (mask[:,j]>0)"},
        {"model": "RandomForest", "egitimde": "gorev basina ayri model; o gorevde etiketli satirlar",
         "mekanizma": "satir filtresi (mask[:,j]>0)"},
        {"model": "MLP-A", "egitimde": "gorev basina ayri ag; o gorevde etiketli satirlar",
         "mekanizma": "satir filtresi (mask[:,j]>0)"},
        {"model": "MLP-B", "egitimde": "tek ortak ag; eksik HUCRELER kayiptan dislanir",
         "mekanizma": "maskeli BCE (loss*mask)/mask.sum()"},
        {"model": "MLP-C", "egitimde": "ayni", "mekanizma": "maskeli BCE"},
        {"model": "GNN", "egitimde": "ayni", "mekanizma": "maskeli BCE"},
        {"model": "GNN-B", "egitimde": "ayni", "mekanizma": "maskeli BCE"},
    ])
    print("\n-- Egitimde eksik etiket islemi --")
    emit(mech)

    md.append(
        "**Onemli nokta:** tek-gorevli modeller (LogReg, RF, MLP-A) eksik etiketi "
        "*satir* atarak, cok-gorevli modeller (MLP-B/C, GNN'ler) eksik *hucreyi* "
        "kayiptan cikararak ele alir. Bu iki mekanizma farklidir ama **ayni etkiyi** "
        "verir: hicbir modelde gozlenmemis bir etiket gradyana ya da kayba katkida "
        "bulunmaz. Degerlendirmede ise fark yoktur: `src/evaluate.py:_valid()` tum "
        "modeller icin ayni maskeyi uygular.\n"
    )

    # --- DOGRULAMA: tum modeller ayni hucrelerde mi puanlaniyor? ---
    print("\n-- Dogrulama: her gorev/bolme icin puanlanan hucre sayisi modeller arasi ayni mi? --")
    g = per_task.groupby(["protocol", "seed", "split", "task"])
    chk = g.agg(
        n_distinct_n=("n", "nunique"),
        n_distinct_npos=("n_pos", "nunique"),
        n_models=("model", "nunique"),
        n_value=("n", "first"),
        npos_value=("n_pos", "first"),
    ).reset_index()

    bad = chk[(chk["n_distinct_n"] > 1) | (chk["n_distinct_npos"] > 1)]
    print(f"  kontrol edilen (protokol, seed, bolme, gorev) kombinasyonu: {len(chk)}")
    print(f"  her kombinasyonda model sayisi: {sorted(chk['n_models'].unique())}")
    print(f"  TUTARSIZ kombinasyon sayisi: {len(bad)}")
    if len(bad):
        print("  !!! tutarsizliklar:")
        print(bad.head(20).to_string(index=False))

    # --- capraz dogrulama: n gercek maske toplamina esit mi? ---
    print("\n-- Capraz dogrulama: puanlanan hucre sayisi = gercek etiketli hucre sayisi? --")
    df_clean, _ = load_tox21()
    y, mask = label_matrix(df_clean)
    cross = []
    for protocol in C.PROTOCOLS:
        for seed in C.SEEDS:
            tr, va, te = make_split(protocol, df_clean, seed)
            for split_name, idx in (("valid", va), ("test", te)):
                for j, t in enumerate(TASKS):
                    true_n = int(mask[idx, j].sum())
                    true_pos = int(((mask[idx, j] > 0) & (y[idx, j] == 1)).sum())
                    cross.append({
                        "protocol": protocol, "seed": seed, "split": split_name,
                        "task": t, "true_n": true_n, "true_n_pos": true_pos,
                    })
    cross_df = pd.DataFrame(cross)
    merged = chk.merge(cross_df, on=["protocol", "seed", "split", "task"], how="inner")
    merged["n_ok"] = merged["n_value"] == merged["true_n"]
    merged["npos_ok"] = merged["npos_value"] == merged["true_n_pos"]
    n_bad = int((~merged["n_ok"]).sum())
    npos_bad = int((~merged["npos_ok"]).sum())
    print(f"  karsilastirilan kombinasyon: {len(merged)}")
    print(f"  hucre sayisi uyusmayan: {n_bad}")
    print(f"  pozitif sayisi uyusmayan: {npos_bad}")
    if n_bad or npos_bad:
        print(merged[~merged["n_ok"] | ~merged["npos_ok"]].head(20).to_string(index=False))

    verdict = (len(bad) == 0 and n_bad == 0 and npos_bad == 0)
    out = merged[["protocol", "seed", "split", "task", "n_models",
                  "n_value", "true_n", "n_ok", "npos_value", "true_n_pos", "npos_ok"]]
    out.to_csv("results/consistency_masking.csv", index=False)

    line = (
        f"**Dogrulama sonucu:** {len(chk)} (protokol, seed, bolme, gorev) "
        f"kombinasyonunun tamaminda 8 modelin hepsi **ayni** hucre kumesi uzerinde "
        f"puanlandi ve bu kume veri setindeki gercek etiketli hucre kumesiyle "
        f"**birebir** ortusuyor. Tutarsizlik: {len(bad)} + {n_bad} + {npos_bad}. "
        f"Kayit: `results/consistency_masking.csv`."
        if verdict else
        f"**UYARI:** tutarsizlik bulundu (model-arasi {len(bad)}, "
        f"hucre sayisi {n_bad}, pozitif sayisi {npos_bad}). "
        f"Ayrinti: `results/consistency_masking.csv`."
    )
    print("\n" + ("  SONUC: TUTARLI" if verdict else "  SONUC: TUTARSIZLIK VAR"))
    md.append(line + "\n")


# =====================================================================
# BOLUM 2 (F2) — gorev bazinda sinif dengesizligi
# =====================================================================

def bolum2_imbalance() -> None:
    section("BOLUM 2 (F2) — Sinif dengesizligi her tahlil icin nasil ele alindi?")

    md.append(
        "Pozitif orani tahliller arasinda 4–5 kat degisir. Hoca bunun **tahlil "
        "bazinda** nasil ele alindiginin netlesmesini istedi. Asagidaki tablo "
        "scaffold protokolu, seed 0 train bolumunden hesaplanmistir (tum "
        "agirliklar YALNIZCA train'den gelir).\n"
    )

    df_clean, _ = load_tox21()
    y, mask = label_matrix(df_clean)
    tr, _, _ = make_split("scaffold", df_clean, 0)
    ytr, mtr = y[tr], mask[tr]

    w10 = compute_pos_weights(ytr, mtr, cap=10.0)   # MLP-B, MLP-C, GNN, GNN-B
    w50 = compute_pos_weights(ytr, mtr, cap=50.0)   # MLP-A

    rows = []
    for j, t in enumerate(TASKS):
        m = mtr[:, j] > 0
        pos = int((ytr[m, j] == 1).sum())
        neg = int((ytr[m, j] == 0).sum())
        rows.append({
            "task": t,
            "train_etiketli": pos + neg,
            "train_pozitif": pos,
            "pozitif_orani_%": 100.0 * pos / (pos + neg),
            "neg/pos": neg / pos if pos else np.nan,
            "pos_weight_cap10": w10[j],
            "pos_weight_cap50": w50[j],
            "cap_devrede_mi": "EVET" if (neg / pos if pos else 0) > 10 else "hayir",
            "sklearn_balanced": (pos + neg) / (2 * pos) if pos else np.nan,
        })
    tab = pd.DataFrame(rows).sort_values("pozitif_orani_%")
    emit(tab, "results/class_imbalance_per_task.csv")

    n_capped = int((tab["cap_devrede_mi"] == "EVET").sum())
    md.append(
        f"Okuma anahtari:\n\n"
        f"- **`neg/pos`**: ham dengesizlik orani. {tab['neg/pos'].min():.1f} ile "
        f"{tab['neg/pos'].max():.1f} arasinda degisiyor.\n"
        f"- **`pos_weight_cap10` / `cap50`**: sinir ağlarinda maskeli BCE'ye verilen "
        f"gorev basina pozitif sinif agirligi, `min(neg/pos, cap)`. Cap bir "
        f"hiperparametredir ve validation ile secildi: MLP-B/C ve GNN'ler icin 10, "
        f"MLP-A icin 50.\n"
        f"- **`cap_devrede_mi`**: 12 gorevin **{n_capped}'inde** ham oran 10'u astigi "
        f"icin cap 10 fiilen devreye girer. Yani cok-gorevli aglarda en dengesiz "
        f"{n_capped} gorev ayni agirligi (10) alir — dengesizlik tamamen degil, "
        f"kismen telafi edilir. Bu bilincli bir tercihtir: sinirsiz agirlik "
        f"egitimi kararsizlastiriyordu.\n"
        f"- **`sklearn_balanced`**: RF ve LogReg'in `class_weight='balanced'` ile "
        f"uyguladigi agirlik, `n/(2*n_pos)`. Bu **caplanmamistir** — yani klasik "
        f"modeller en dengesiz gorevlerde sinir aglarindan daha agresif bir "
        f"pozitif agirligi kullanir. PR-AUC'de Random Forest'in guclu olmasinin "
        f"bir nedeni bu olabilir.\n"
    )


# =====================================================================
# BOLUM 3 (F5) — tahlil bazinda ROC-AUC *ve* PR-AUC
# =====================================================================

def bolum3_per_task(per_task: pd.DataFrame) -> None:
    section("BOLUM 3 (F5) — Tahlil bazinda ROC-AUC ve PR-AUC")

    md.append(
        "Hoca tahlil bazinda hem ROC-AUC hem PR-AUC istedi; mevcut durumda "
        "yalnizca ROC-AUC tablosu vardi (`results/table_per_task_scaffold.csv`). "
        "Asagida iki metrik, iki protokol, 8 model: test seti, 5 seed mean ± std.\n"
    )

    test = per_task[per_task["split"] == "test"]
    stats_rows = []
    for protocol in sorted(test["protocol"].unique()):
        sub = test[test["protocol"] == protocol]
        for metric in ("roc_auc", "pr_auc", "f1"):
            agg = (sub.groupby(["task", "model"])[metric]
                      .agg(["mean", "std"]).reset_index())
            agg["cell"] = agg.apply(
                lambda r: "nan" if pd.isna(r["mean"])
                else f"{r['mean']:.3f} ± {0.0 if pd.isna(r['std']) else r['std']:.3f}",
                axis=1,
            )
            piv = agg.pivot(index="task", columns="model", values="cell")
            piv = piv.reindex(index=TASKS)
            cols = [m for m in MODEL_ORDER if m in piv.columns]
            piv = piv[cols].reset_index()

            print(f"\n-- {protocol} / {metric} (test, 5 seed mean ± std) --")
            print(piv.to_string(index=False))
            md.append(f"\n### {protocol} — tahlil bazinda {metric} (test, 5 seed)\n")
            md.append(piv.to_markdown(index=False))
            md.append("")
            piv.to_csv(f"results/per_task_{metric}_{protocol}.csv", index=False)

            # sayisal ortalama/std ayri dosya (sekiller icin)
            num = agg.pivot(index="task", columns="model", values="mean").reindex(index=TASKS)
            num = num[[m for m in MODEL_ORDER if m in num.columns]]
            num["metric"] = metric
            num["protocol"] = protocol
            stats_rows.append(num.reset_index())

    pd.concat(stats_rows, ignore_index=True).to_csv(
        "results/per_task_metrics_numeric.csv", index=False)
    print("\n  -> results/per_task_metrics_numeric.csv")

    # --- tahlil bazinda degiskenlik: hocanin "performance may vary considerably" notu ---
    print("\n-- Tahliller arasi degiskenlik (scaffold test) --")
    sc = test[test["protocol"] == "scaffold"]
    var_rows = []
    for metric in ("roc_auc", "pr_auc"):
        for model in [m for m in MODEL_ORDER if m in sc["model"].unique()]:
            s = sc[sc["model"] == model].groupby("task")[metric].mean()
            var_rows.append({
                "model": model, "metric": metric,
                "en_dusuk_gorev": s.idxmin(), "en_dusuk": s.min(),
                "en_yuksek_gorev": s.idxmax(), "en_yuksek": s.max(),
                "aralik": s.max() - s.min(),
                "gorevler_arasi_std": s.std(),
            })
    var_df = pd.DataFrame(var_rows)
    emit(var_df, "results/per_task_variability.csv")

    md.append(
        "Bu tablo hocanin *\"performance may vary considerably between toxicity "
        "endpoints\"* uyarisini dogruluyor: **gorevler arasi** fark, **modeller "
        "arasi** farktan kat kat buyuktur. Yani 12 gorev ortalamasi tek basina "
        "yaniltici bir ozettir ve tahlil bazinda raporlama zorunludur.\n"
    )


# =====================================================================
# BOLUM 4 (E2) — gercek eslenmis istatistiksel testler
# =====================================================================

PAIRS = [
    # proposal'in kendi arastirma sorulari
    ("MLP-B", "MLP-A", "S1: paylasim yardim ediyor mu?"),
    ("MLP-C", "MLP-B", "S2: tanimlayicilar ekliyor mu?"),
    ("MLP-C", "RandomForest", "S3: en iyi ANN vs klasik"),
    ("MLP-B", "RandomForest", "S3: cok-gorevli vs klasik"),
    ("MLP-A", "RandomForest", "S3: tek-gorevli vs klasik"),
    ("RandomForest", "LogReg", "klasik ici"),
    # dorduncu konfigurasyon (GNN) — proposal'da izin verilmis
    ("GNN", "MLP-C", "S4: grafik vs en iyi parmak izi"),
    ("GNN", "MLP-B", "S4: grafik vs parmak izi (tanimlayicisiz)"),
    ("GNN", "RandomForest", "S4: grafik vs klasik"),
    ("GNN-B", "GNN", "S4: GNN'e tanimlayici eklemek"),
    ("GNN-B", "MLP-C", "S4: en iyi grafik vs en iyi parmak izi"),
    ("GNN-B", "RandomForest", "S4: en iyi grafik vs klasik"),
]


def holm(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni duzeltmesi; duzeltilmis p degerleri doner."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    return adj


def _paired_stats(d: np.ndarray) -> dict:
    """Eslenmis fark vektoru -> t-testi, Wilcoxon, %95 GA, proposal kurali."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1))}

    se = out["std_diff"] / np.sqrt(n)
    t_stat, p_t = stats.ttest_rel(d, np.zeros(n)) if n > 1 else (np.nan, np.nan)
    crit = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    out["t_stat"] = float(t_stat)
    out["p_ttest"] = float(p_t)
    out["ci95_low"] = float(out["mean_diff"] - crit * se)
    out["ci95_high"] = float(out["mean_diff"] + crit * se)
    out["cohen_dz"] = float(out["mean_diff"] / out["std_diff"]) if out["std_diff"] > 0 else np.nan

    try:
        _, p_w = stats.wilcoxon(d)
        out["p_wilcoxon"] = float(p_w)
    except Exception:
        out["p_wilcoxon"] = np.nan

    # proposal'da taahhut edilen kural
    same_sign = bool(np.all(d > 0) or np.all(d < 0))
    out["ayni_yon_hepsi"] = same_sign
    out["proposal_kurali"] = bool(abs(out["mean_diff"]) > out["std_diff"] and same_sign)
    return out


def bolum4_tests() -> None:
    section("BOLUM 4 (E2) — Gercek eslenmis istatistiksel testler")

    md.append(
        "Proposal'da taahhut edilen anlamlilik olcutu su idi: *\"Differences below "
        "the across-seed variation will be reported as not meaningful.\"* Bu kurali "
        "**koruyoruz** (taahhut), ama yanina gercek eslenmis testleri **ekliyoruz**. "
        "Gerekcesi: mevcut kural tutarsiz etiketler uretiyordu — ornegin "
        "`GNN − RandomForest = +0,023 ± 0,014` \"anlamli degil\" sayilirken ondan "
        "**daha kucuk** olan `MLP-A − RandomForest = −0,014 ± 0,013` \"anlamli\" "
        "sayiliyordu; cunku kural farkin buyuklugunu degil, yon tutarliligini "
        "esik aliyor.\n\n"
        "Iki duzeyde test ediyoruz:\n\n"
        "- **Seed duzeyi (n=5):** her seed icin 12 gorev ortalamasi alinir, "
        "modeller ayni seed/ayni bolme uzerinde eslestirilir. Bolme varyansini "
        "icerir ama n kucuktur.\n"
        "- **Gorev duzeyi (n=12):** her gorev icin 5 seed ortalamasi alinir, "
        "modeller gorev bazinda eslestirilir. Gorev zorlugu eslestirme ile "
        "giderildigi icin **istatistiksel gucu belirgin yuksektir**.\n\n"
        "**n=5 icin kritik uyari:** Wilcoxon isaretli-sira testinin n=5'te "
        "ulasabilecegi en kucuk iki yonlu p degeri 0,0625'tir — yani seed "
        "duzeyinde Wilcoxon 0,05 esigini **matematiksel olarak hicbir zaman** "
        "gecemez. Bu, gorev duzeyi testinin neden gerekli oldugunu da gosterir.\n"
    )

    ps = pd.read_csv(PER_SEED)
    pg = pd.read_csv(PER_SEED_GNN)
    per_seed = pd.concat([ps, pg], ignore_index=True)
    per_task = pd.read_csv(PER_TASK)

    rows = []
    for protocol in ["scaffold", "random"]:
        for metric in ["roc_auc", "pr_auc"]:

            # --- seed duzeyi (n=5) ---
            w = (per_seed[(per_seed["protocol"] == protocol)
                          & (per_seed["split"] == "test")]
                 .pivot_table(index="seed", columns="model", values=metric))
            # --- gorev duzeyi (n=12) ---
            tt = per_task[(per_task["protocol"] == protocol)
                          & (per_task["split"] == "test")]
            wt = tt.pivot_table(index="task", columns="model", values=metric,
                                aggfunc="mean")

            for a, b, question in PAIRS:
                for level, table in (("seed (n=5)", w), ("gorev (n=12)", wt)):
                    if a not in table.columns or b not in table.columns:
                        continue
                    d = (table[a] - table[b]).to_numpy(dtype=float)
                    st = _paired_stats(d)
                    rows.append({
                        "protocol": protocol, "metric": metric, "duzey": level,
                        "karsilastirma": f"{a} - {b}", "soru": question, **st,
                    })

    res = pd.DataFrame(rows)

    # Holm duzeltmesi: her (protokol, metrik, duzey) ailesi icinde
    res["p_ttest_holm"] = np.nan
    for key, idx in res.groupby(["protocol", "metric", "duzey"]).groups.items():
        idx = list(idx)
        res.loc[idx, "p_ttest_holm"] = holm(res.loc[idx, "p_ttest"].to_numpy())

    res["anlamli_holm_05"] = res["p_ttest_holm"] < 0.05
    res["celiski"] = res["proposal_kurali"] != res["anlamli_holm_05"]
    res.to_csv("results/paired_tests.csv", index=False)
    print(f"  -> results/paired_tests.csv ({len(res)} satir)")

    # --- ana tablo: scaffold / roc_auc ---
    for metric in ["roc_auc", "pr_auc"]:
        sub = res[(res["protocol"] == "scaffold") & (res["metric"] == metric)].copy()
        show = sub[["karsilastirma", "duzey", "soru", "mean_diff", "std_diff",
                    "ci95_low", "ci95_high", "p_ttest", "p_ttest_holm",
                    "p_wilcoxon", "cohen_dz", "proposal_kurali",
                    "anlamli_holm_05", "celiski"]]
        print(f"\n-- scaffold test / {metric} --")
        print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        md.append(f"\n### scaffold test — {metric}: eslenmis testler\n")
        md.append(show.to_markdown(index=False, floatfmt=".4f"))
        md.append("")

    # --- celiskiler ---
    print("\n-- Proposal kurali ile Holm-duzeltilmis t-testinin AYRISTIGI durumlar --")
    cel = res[res["celiski"] & (res["protocol"] == "scaffold")]
    if len(cel):
        c = cel[["metric", "duzey", "karsilastirma", "mean_diff", "std_diff",
                 "p_ttest_holm", "proposal_kurali", "anlamli_holm_05"]]
        print(c.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        md.append("\n### Iki olcutun ayristigi durumlar (scaffold)\n")
        md.append(c.to_markdown(index=False, floatfmt=".4f"))
        md.append("")
    else:
        print("  yok")
        md.append("\nIki olcut scaffold protokolunde ayni sonuclari verdi.\n")


# =====================================================================

def main() -> None:
    os.makedirs("results", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    per_task = pd.read_csv(PER_TASK)
    print(f"{PER_TASK}: {len(per_task)} satir, modeller: "
          f"{sorted(per_task['model'].unique())}")

    md.append("# Geri bildirim yanitlari ve istatistiksel testler\n")
    md.append(
        "Bu dosya `analyze_feedback.py` tarafindan uretilmistir. Yeniden egitim "
        "yapilmaz; tum sayilar mevcut `results/` dosyalarindan gelir.\n"
    )

    bolum1_masking(per_task)
    bolum2_imbalance()
    bolum3_per_task(per_task)
    bolum4_tests()

    with open("reports/tables_feedback.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n  -> reports/tables_feedback.md")
    print("\nTAMAMLANDI.")


if __name__ == "__main__":
    main()
