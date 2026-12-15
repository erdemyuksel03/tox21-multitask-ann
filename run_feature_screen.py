"""Asama A — temsil taramasi: SADECE validation seti (scaffold protokolu, seed 0).

Amac: hangi moleküler temsil daha iyi genelliyor? Bu betik TEST SETINI HIC OKUMAZ.
Kazanan temsiller daha sonra `run_feature_full.py` ile 2 protokol x 5 seed
calistirilir.

Proposal'daki izin: "More properties may be added if validation shows they help."
Bu betik tam olarak o "validation shows" adimidir.

Raporun test edilen uc mekanizma iddiasi (bkz. src/features_extra.py):
  (1) parmak izi global bilgi tasimaz   -> desc_full, *_desc kombinasyonlari
  (2) Morgan topolojiyi kaybeder        -> atompair_*, torsion_*
  (3) alt-yapi kimligi yeni scaffold'da ise yaramaz -> fcfp_r2_2048

Cikti: results/feature_screen.csv (her satir bir temsil x model x konfigurasyon).
Betik satir satir yazar, yani yarida kesilse de sonuclar korunur.
"""
from __future__ import annotations

import itertools
import os
import time

import numpy as np
import pandas as pd

from src import config as C
from src.data import label_matrix, load_tox21
from src.features_extra import build_representation, prepare_matrix, registry
from src.splits import make_split
from src.train import MLPConfig, mean_val_auc, train_classical, train_multitask_mlp

OUT = "results/feature_screen.csv"
SEED = C.FOCUS_SEED          # 0
PROTOCOL = "scaffold"

# Tarama butcesi: tam deneyde 500 agac kullanilir, taramada 200 yeterli
# (siralama icin; mutlak deger icin degil).
RF_TREES_SCREEN = 200

# Tek tek temsiller + kombinasyonlar.
# Kombinasyon: birden fazla temsil hazirlanip yan yana eklenir.
SINGLE = [
    "morgan_r1_2048", "morgan_r2_2048", "morgan_r3_2048",
    "morgan_r2_1024", "morgan_r2_4096",
    "morgan_r2_2048_count",
    "fcfp_r2_2048",
    "atompair_2048", "atompair_2048_count",
    "torsion_2048", "rdkitfp_2048",
    "maccs_167", "avalon_1024",
    "desc_full",
]
COMBOS = {
    # MLP-C'nin buyuk kardesi: mevcut temel + 6 yerine 217 tanimlayici
    "morgan_r2_2048+desc_full": ["morgan_r2_2048", "desc_full"],
    # Iddia (2)'nin dogrudan testi: Morgan'a kayip topolojiyi geri ekle
    "morgan_r2_2048+atompair_2048": ["morgan_r2_2048", "atompair_2048"],
    # Iddia (3)'un testi: alt-yapi kimligi + farmakofor soyutlamasi birlikte
    "morgan_r2_2048+fcfp_r2_2048": ["morgan_r2_2048", "fcfp_r2_2048"],
}


def mean_val_pr_auc(y, mask, proba) -> float:
    """Gorev ortalamasi PR-AUC (tek sinifli gorevler atlanir)."""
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

    print("Veri yukleniyor...")
    df, _ = load_tox21()
    smiles = df["canonical_smiles"].tolist()
    y, mask = label_matrix(df)

    tr, va, te = make_split(PROTOCOL, df, SEED)
    del te   # TEST SETI BU BETIKTE KULLANILMAZ
    print(f"train={len(tr)}  valid={len(va)}  (test okunmuyor)")

    ytr, yva = y[tr], y[va]
    mtr, mva = mask[tr], mask[va]

    reg = registry()
    plan = [(n, [n]) for n in SINGLE] + list(COMBOS.items())

    rows: list[dict] = []

    def flush():
        pd.DataFrame(rows).to_csv(OUT, index=False)

    for rep_name, parts in plan:
        t0 = time.time()
        print(f"\n===== {rep_name} =====")
        try:
            blocks = []
            for p in parts:
                meta, _ = reg[p]
                raw = build_representation(p, smiles)
                blocks.append(prepare_matrix(raw, tr, meta.kind))
            X = np.hstack(blocks).astype(np.float32) if len(blocks) > 1 else blocks[0]
        except Exception as e:
            print(f"  TEMSIL URETILEMEDI: {type(e).__name__}: {e}")
            continue

        dim = X.shape[1]
        kinds = "+".join(reg[p][0].kind for p in parts)
        note = " + ".join(reg[p][0].note for p in parts)
        print(f"  boyut={dim}  tur={kinds}  ({time.time()-t0:.1f}s hazirlandi)")

        Xtr, Xva = X[tr], X[va]

        def record(model, cfg_str, proba_va, sec):
            r = {
                "representation": rep_name, "dim": dim, "kind": kinds,
                "model": model, "config": cfg_str,
                "valid_roc_auc": mean_val_auc(yva, mva, proba_va),
                "valid_pr_auc": mean_val_pr_auc(yva, mva, proba_va),
                "sec": round(sec, 1), "note": note,
            }
            rows.append(r)
            print(f"    {model:10s} {cfg_str:22s} "
                  f"ROC-AUC={r['valid_roc_auc']:.4f}  PR-AUC={r['valid_pr_auc']:.4f}  "
                  f"({r['sec']}s)")
            flush()

        # --- Logistic Regression (hizli, olcege duyarli) ---
        for c in [0.003, 0.01, 0.03, 0.1]:
            t = time.time()
            try:
                outs = train_classical("lr", Xtr, ytr, mtr, [Xva], SEED, C=c)
                record("LogReg", f"C={c}", outs[0], time.time() - t)
            except Exception as e:
                print(f"    LogReg C={c} HATA: {type(e).__name__}: {e}")

        # --- Random Forest (temsil kalitesinin en saglam olcutu) ---
        for mf in ["sqrt", 0.1]:
            t = time.time()
            try:
                outs = train_classical("rf", Xtr, ytr, mtr, [Xva], SEED,
                                       max_features=mf, n_estimators=RF_TREES_SCREEN)
                record("RF", f"max_features={mf}", outs[0], time.time() - t)
            except Exception as e:
                print(f"    RF mf={mf} HATA: {type(e).__name__}: {e}")

        # --- MLP-B (asil ilgilendigimiz mimari) ---
        # UYARI: hiperparametreler Morgan-2048 icin secildi, her temsil icin
        # yeniden ayarlanmadi. Bu yuzden MLP sonuclari SIRALAMA icin gostergedir;
        # kazananlar Asama B'de yeniden ayarlanacaktir.
        t = time.time()
        try:
            cfg = MLPConfig(
                hidden=tuple(C.MLP_B["hidden"]), dropout=C.MLP_B["dropout"],
                weight_decay=C.MLP_B["weight_decay"],
                pos_weight_cap=C.MLP_B["pos_weight_cap"],
                lr=C.LR, batch_size=C.BATCH_SIZE,
                max_epochs=C.MAX_EPOCHS, patience=C.PATIENCE,
            )
            outs, h = train_multitask_mlp(Xtr, ytr, mtr, Xva, yva, mva, [Xva], cfg, SEED)
            record("MLP-B", "MLP_B varsayilan", outs[0], time.time() - t)
        except Exception as e:
            print(f"    MLP-B HATA: {type(e).__name__}: {e}")

        print(f"  toplam {time.time()-t0:.0f}s")

    flush()
    res = pd.DataFrame(rows)
    print(f"\n{len(res)} satir -> {OUT}")

    print("\n=== Temsil basina EN IYI validation ROC-AUC (model/konfig uzerinden) ===")
    best = (res.sort_values("valid_roc_auc", ascending=False)
               .groupby("representation", as_index=False).first()
               .sort_values("valid_roc_auc", ascending=False))
    print(best[["representation", "dim", "model", "config",
                "valid_roc_auc", "valid_pr_auc"]].to_string(index=False))

    print("\n=== Model ailesi basina en iyi temsil ===")
    for m in res["model"].unique():
        sub = res[res["model"] == m].sort_values("valid_roc_auc", ascending=False).head(5)
        print(f"\n-- {m} --")
        print(sub[["representation", "dim", "config",
                   "valid_roc_auc", "valid_pr_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
