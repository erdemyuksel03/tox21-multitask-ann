"""Gorev 8 (kendi sectigim ek analiz): Sekil 3'teki rho = -0,685 iddiasinin
saglamligi.

NEDEN BU SECILDI: Gorev 1'de Sekil 3'un birebir yeniden uretilebildigi
gosterildi, ama bu yalnizca "sayi dogru hesaplanmis" demektir -- "bulgu saglam"
demek degildir. rho, n = 12 noktayla hesaplanmis tek bir korelasyondur ve
hocanin F3 geri bildiriminin TEK dayanagidir. Uc ayri kirilganlik mevcut
ciktilardan, yeniden egitim olmadan olculebilir:

  1. TEK NOKTA KIRILGANLIGI (jackknife): 12 tahlilden biri cikarildiginda rho ne
     oluyor? Tek bir tahlil sonucu tasiyorsa iddia zayiftir.
  2. TOHUM DEGISKENLIGI (bootstrap): kazanclar 10 tohumun ortalamasidir. Tohumlar
     yerine koyarak yeniden orneklenirse rho'nun dagilimi ne? %95 GA 0'i
     iceriyorsa "anlamli" nitelemesi tohum gurultusune dayaniyor demektir.
  3. KARISTIRICI (partial Spearman): pozitif SAYISI, etiketli ornek sayisi
     (n_labeled) ve eksik etiket orani ile iliskilidir. "Paylasim kazanci az
     pozitifli tahlillere gider" iddiasi, aslinda "az ETIKETLI tahlillere gider"
     iddiasinin kilik degistirmis hali olabilir. n_labeled kontrol edilerek
     kismi Spearman korelasyonu hesaplanir.

Kombinasyon (Gorev 1'de dogrulanan, makaledeki Sekil 3'u uretenin aynisi):
  temsil Morgan-2048, MLP-B - MLP-A-eq, iskelet protokolu, ROC-AUC, tohum 0-9.

Girdiler: results/per_task_results.csv (tohum 0-4 MLP-B),
          results/extra_per_task_results.csv (tohum 0-4 MLP-A-eq),
          results/seeds10_per_task.csv (tohum 5-9, her ikisi),
          results/task_stats.csv

Cikti: results/rho_robustness.csv
"""

import io
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

RES = "results"
N_BOOT = 10000


def kazanc_matrisi():
    """(tahlil x tohum) ROC kazanc matrisi: MLP-B - MLP-A-eq, iskelet."""
    p = pd.read_csv("%s/per_task_results.csv" % RES)
    e = pd.read_csv("%s/extra_per_task_results.csv" % RES)
    s = pd.read_csv("%s/seeds10_per_task.csv" % RES)

    def al(d, model, rep=None):
        x = d[(d.model == model) & (d.protocol == "scaffold") & (d.split == "test")]
        if rep is not None:
            x = x[x.representation == rep]
        return x[["task", "seed", "roc_auc"]]

    b = pd.concat([al(p, "MLP-B"), al(s, "MLP-B", "Morgan-2048")])
    a = pd.concat([al(e, "MLP-A-eq"), al(s, "MLP-A-eq", "Morgan-2048")])
    m = b.merge(a, on=["task", "seed"], suffixes=("_b", "_a"))
    m["kazanc"] = m.roc_auc_b - m.roc_auc_a
    K = m.pivot(index="task", columns="seed", values="kazanc").sort_index()
    assert K.shape == (12, 10), K.shape
    return K


def kismi_spearman(x, y, z):
    """z kontrol edilerek x-y kismi Spearman korelasyonu (sira artiklari uzerinden)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    def artik(t):
        A = np.column_stack([np.ones_like(rz), rz])
        beta, *_ = np.linalg.lstsq(A, t, rcond=None)
        return t - A @ beta
    ex, ey = artik(rx), artik(ry)
    r = float(np.corrcoef(ex, ey)[0, 1])
    n, k = len(x), 1
    dof = n - 2 - k
    t = r * np.sqrt(dof / max(1e-12, 1 - r ** 2))
    return r, float(2 * stats.t.sf(abs(t), dof))


def main():
    K = kazanc_matrisi()
    ts = pd.read_csv("%s/task_stats.csv" % RES).set_index("task").reindex(K.index)
    poz = ts["n_positive"].values.astype(float)
    nlab = ts["n_labeled"].values.astype(float)
    eksik = ts["missing_rate"].values.astype(float)
    oran = ts["positive_rate"].values.astype(float)
    g = K.mean(axis=1).values

    satirlar = []
    rho0, p0 = stats.spearmanr(poz, g)
    print("Temel: rho = %.6f, p = %.6f (n=12, 10 tohum ortalamasi)" % (rho0, p0))
    satirlar.append(dict(analiz="temel", ayrinti="tum 12 tahlil, 10 tohum",
                         rho=rho0, p=p0, n=12))

    # --- 1. Jackknife: her seferinde bir tahlil cikar ---
    print("\n=== 1. Jackknife (bir tahlil disarida) ===")
    jk = []
    for i, t in enumerate(K.index):
        sel = np.ones(12, bool); sel[i] = False
        r, pv = stats.spearmanr(poz[sel], g[sel])
        jk.append(r)
        print("  %-14s cikarilinca: rho = %+.4f  p = %.4f%s"
              % (t, r, pv, "   <-- p > 0,05!" if pv > 0.05 else ""))
        satirlar.append(dict(analiz="jackknife", ayrinti="%s cikarildi" % t,
                             rho=r, p=pv, n=11))
    jk = np.array(jk)
    print("  jackknife rho araligi: [%.4f, %.4f]" % (jk.min(), jk.max()))

    # --- 2. Tohum bootstrap'i ---
    print("\n=== 2. Tohum bootstrap'i (%d yineleme, 10 tohum yerine koyarak) ==="
          % N_BOOT)
    rng = np.random.default_rng(2026)
    A = K.values
    rhos = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = rng.integers(0, A.shape[1], A.shape[1])
        rhos[b] = stats.spearmanr(poz, A[:, idx].mean(axis=1)).statistic
    lo, hi = np.percentile(rhos, [2.5, 97.5])
    print("  rho ortalama = %.4f, %%95 GA = [%.4f, %.4f]" % (rhos.mean(), lo, hi))
    print("  rho >= 0 olan yineleme orani = %.4f" % (rhos >= 0).mean())
    print("  rho <= -0,5 olan yineleme orani = %.4f" % (rhos <= -0.5).mean())
    satirlar.append(dict(analiz="tohum_bootstrap",
                         ayrinti="%d yineleme; GA [%.4f, %.4f]; P(rho>=0)=%.4f"
                                 % (N_BOOT, lo, hi, (rhos >= 0).mean()),
                         rho=float(rhos.mean()), p=np.nan, n=12))

    # --- 3. Karistiricilar ---
    print("\n=== 3. Karistirici kontrolu ===")
    for ad, z in [("n_labeled", nlab), ("missing_rate", eksik),
                  ("positive_rate", oran)]:
        rz, pz = stats.spearmanr(poz, z)
        print("  pozitif sayisi <-> %-14s : rho = %+.4f (p = %.4f)" % (ad, rz, pz))
        satirlar.append(dict(analiz="karistirici_iliskisi",
                             ayrinti="n_positive vs %s" % ad, rho=rz, p=pz, n=12))
    for ad, z in [("n_labeled", nlab), ("missing_rate", eksik)]:
        r, pv = kismi_spearman(poz, g, z)
        print("  KISMI rho (pozitif sayisi | %s kontrol) = %+.4f  p = %.4f%s"
              % (ad, r, pv, "   <-- p > 0,05!" if pv > 0.05 else ""))
        satirlar.append(dict(analiz="kismi_spearman",
                             ayrinti="%s kontrol edildi" % ad, rho=r, p=pv, n=12))
    # Alternatif aciklayici: pozitif ORANI mi daha iyi aciklıyor?
    for ad, z in [("positive_rate", oran), ("n_labeled", nlab),
                  ("missing_rate", eksik)]:
        r, pv = stats.spearmanr(z, g)
        print("  kazanc <-> %-14s : rho = %+.4f (p = %.4f)" % (ad, r, pv))
        satirlar.append(dict(analiz="alternatif_aciklayici",
                             ayrinti="kazanc vs %s" % ad, rho=r, p=pv, n=12))

    out = pd.DataFrame(satirlar)
    out.to_csv("%s/rho_robustness.csv" % RES, index=False)
    print("\n[yazildi] rho_robustness.csv satir =", len(out))


if __name__ == "__main__":
    main()
