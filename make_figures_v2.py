# -*- coding: utf-8 -*-
"""Guncel (10 tohumlu) sonuclardan sekil uretir -> "guncel resimler/" klasoru.

Mevcut make_figures.py'a DOKUNMAZ ve figures/ klasorunu DEGISTIRMEZ. Eski
sekiller 5 tohumlu, yalnizca Morgan'li turdan uretilmisti ve guncel manset
sonucu yansitmiyordu; bu betik ayni isi 10 tohumlu sonuclar ve gecelik
olcumler uzerinden yapar.

Girdiler (hepsi results/ altinda, yeniden egitim gerektirmez):
    seeds10_merged_summary.csv     ana karsilastirma, iyimserlik acigi, 2x2
    sharing_gain_per_task.csv      paylasim kazanci vs pozitif sayisi (rho)
    pertask_bootstrap_ci.csv       tahlil basina ROC/PR + guven araliklari
    pertask_lift.csv               taban orana gore normalize basari
    screening_enrichment.csv       zenginlestirme faktoru
    screening_budget_curve.csv     butce egrisi
    calibration_metrics.csv        kalibrasyon
    similarity_vs_error.csv        uygulanabilirlik alani
    model_cost.csv                 maliyet-fayda

Cikti: "guncel resimler/*.png", 200 dpi.

Renk paleti: Okabe-Ito -- renk korlugune karsi dogrulanmis standart referans.
Sari (#F0E442) beyaz zeminde okunmadigi icin kullanilmaz.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

R = "results/"
OUT = "guncel resimler"
os.makedirs(OUT, exist_ok=True)

# Okabe-Ito (sari haric)
C = {"siyah": "#000000", "turuncu": "#E69F00", "gokmavi": "#56B4E9",
     "yesil": "#009E73", "mavi": "#0072B2", "kirmizi": "#D55E00",
     "mor": "#CC79A7"}
GRI = "#9a9a9a"
INK = "#1a1a1a"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 9.5, "axes.labelsize": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "semibold", "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
})


def tidy(ax, xgrid=True, ygrid=False):
    ax.set_axisbelow(True)
    ax.xaxis.grid(xgrid); ax.yaxis.grid(ygrid)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p); plt.close(fig)
    print(f"  yazildi: {p}")


ETIKET = {
    ("Morgan-2048", "LogReg"): "Lojistik regresyon · Morgan",
    ("Morgan-2048", "RandomForest"): "Rastgele orman · Morgan",
    ("Morgan-2048", "MLP-A-eq"): "MLP-A tek-görevli · Morgan",
    ("Morgan-2048", "MLP-B"): "MLP-B çok-görevli · Morgan",
    ("Morgan+6tanim", "MLP-D"): "MLP-D tek-görevli · Morgan+6",
    ("Morgan+6tanim", "MLP-C"): "MLP-C çok-görevli · Morgan+6",
    ("desc_full", "MLP-A"): "MLP-A tek-görevli · 217 tanım.",
    ("desc_full", "MLP-B"): "MLP-B çok-görevli · 217 tanım.",
    ("desc_full", "RF"): "Rastgele orman · 217 tanım.",
    ("morgan_r2_2048+desc_full", "MLP-A"): "MLP-A tek-görevli · Morgan+217",
    ("morgan_r2_2048+desc_full", "MLP-B"): "MLP-B çok-görevli · Morgan+217",
    ("morgan_r2_2048+desc_full", "RF"): "Rastgele orman · Morgan+217",
}


def ana_karsilastirma():
    s = pd.read_csv(R + "seeds10_merged_summary.csv")
    s = s[s.split == "test"].copy()
    s["etiket"] = [ETIKET.get((r.representation, r.model), f"{r.model} · {r.representation}")
                   for r in s.itertuples()]
    sc = s[s.protocol == "scaffold"].sort_values("roc_auc_mean")
    rn = s[s.protocol == "random"].set_index("etiket")

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2), sharey=True)
    y = np.arange(len(sc))
    for ax, (mcol, scol, lo, hi, isim) in zip(axes, [
            ("roc_auc_mean", "roc_auc_std", "roc_auc_ci_lo", "roc_auc_ci_hi", "ROC-AUC"),
            ("pr_auc_mean", "pr_auc_std", "pr_auc_ci_lo", "pr_auc_ci_hi", "PR-AUC")]):
        rv = rn.loc[sc.etiket, mcol].to_numpy()
        ax.hlines(y, sc[mcol], rv, color="#dddddd", lw=1.6, zorder=1)
        ax.errorbar(sc[mcol], y, xerr=[sc[mcol]-sc[lo], sc[hi]-sc[mcol]],
                    fmt="o", ms=5.5, color=C["mavi"], ecolor=C["mavi"],
                    elinewidth=1.1, capsize=2.5, zorder=3, label="İskelet bölmesi")
        ax.plot(rv, y, "o", ms=5.5, mfc="white", mec=C["turuncu"], mew=1.5,
                zorder=3, label="Rastgele bölme")
        ax.set_xlabel(isim); ax.set_title(isim, loc="left")
        tidy(ax)
    axes[0].set_yticks(y); axes[0].set_yticklabels(sc.etiket)
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, loc="upper right", bbox_to_anchor=(0.995, 1.015), ncol=2)
    for ax in axes:
        for yy in y:
            ax.axhline(yy, color="#f3f3f3", lw=0.6, zorder=0)
    fig.suptitle("Test başarısı — 10 tohum, ortalama ± %95 güven aralığı",
                 x=0.012, ha="left", fontsize=11.5, fontweight="semibold")
    fig.text(0.012, -0.04, "Gri çizgi iki protokol arasındaki farkı (iyimserlik açığını) "
             "gösterir.  Kaynak: results/seeds10_merged_summary.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s01_ana_karsilastirma.png")


def paylasim_kazanci():
    g = pd.read_csv(R + "sharing_gain_per_task.csv")
    sel = g[(g.temsil == "Morgan-2048") & (g.model_cifti == "MLP-B - MLP-A-eq") &
            (g.protokol == "scaffold") & (g.metrik == "roc_auc") &
            (g.tohum_kumesi == "s0-9") & (g.ortalama_sirasi == "tohum_basina_fark")].copy()
    assert len(sel) == 12, len(sel)
    rho = sel.spearman_rho.iloc[0]; p = sel.spearman_p.iloc[0]
    sel = sel.sort_values("n_pozitif")

    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    ax.axhline(0, color=GRI, lw=1, zorder=1)
    renk = [C["yesil"] if v > 0 else C["kirmizi"] for v in sel.kazanc]
    ax.errorbar(sel.n_pozitif, sel.kazanc, yerr=sel["std"]/np.sqrt(sel.n_tohum),
                fmt="none", ecolor="#cccccc", elinewidth=1.1, capsize=2.5, zorder=2)
    ax.scatter(sel.n_pozitif, sel.kazanc, s=52, c=renk, zorder=3,
               edgecolor="white", linewidth=0.8)
    # Etiketler noktalarinin hemen ustunde/altinda durur. Yalnizca BIRBIRINE cok
    # yakin nokta ciftlerinde (hem x hem y) etiket yatay kaydirilir; dikey
    # kaydirma etiketi noktasindan koparip hangi noktaya ait oldugunu belirsiz
    # kilacagi icin kullanilmaz.
    yerlesik = []
    for r in sel.itertuples():
        cakisma = any(abs(r.n_pozitif - px) < 60 and abs(r.kazanc - py) < 0.006
                      for px, py in yerlesik)
        # Cakisma varsa etiketi SOLA kaydir: sagda baska noktalar oldugu icin
        # saga kaydirmak etiketi komsu noktanin uzerine goturuyordu.
        dx, ha = (-46, "right") if cakisma else (0, "center")
        dy = 11 if r.kazanc >= 0 else -16
        # Kaydirilan etiket noktasindan uzaklastigi icin ince bir baglanti
        # cizgisi cizilir; boylece hangi noktaya ait oldugu belirsiz kalmaz.
        ok = dict(arrowstyle="-", color="#bbbbbb", lw=0.8,
                  shrinkA=2, shrinkB=4) if cakisma else None
        ax.annotate(r.task, (r.n_pozitif, r.kazanc), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va="center" if cakisma else "baseline",
                    fontsize=7.4, color="#555555", arrowprops=ok)
        yerlesik.append((r.n_pozitif, r.kazanc))
    ax.set_xlabel("Tahlildeki pozitif (aktif) bileşik sayısı")
    ax.set_ylabel("Paylaşım kazancı  (MLP-B − MLP-A-eq, ROC-AUC)")
    ax.set_title("Görev paylaşımı veri fakiri tahlillere yarıyor, zenginlere zarar veriyor",
                 loc="left")
    rho_s = f"{rho:.3f}".replace("-", "\u2212").replace(".", ",")
    p_s = f"{p:.3f}".replace(".", ",")
    ax.annotate(f"Spearman ρ = {rho_s}  (p = {p_s})", xy=(0.97, 0.94),
                xycoords="axes fraction", ha="right", fontsize=9.5,
                fontweight="semibold", color=INK)
    ax.set_xlim(100, 1000); ax.set_xticks(range(100, 1001, 100))
    tidy(ax, ygrid=True)
    fig.text(0.012, -0.05, "Morgan-2048 kolu · MLP-B − MLP-A-eq · iskelet protokolü · "
             "10 tohum.  Yeşil = paylaşım yardım etti, kırmızı = zarar verdi.\n"
             "Kaynak: results/sharing_gain_per_task.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s02_paylasim_kazanci_vs_pozitif.png")


def faktoriyel():
    s = pd.read_csv(R + "seeds10_merged_summary.csv")
    s = s[s.split == "test"]
    hucre = {
        ("tek", "Morgan-2048"): ("Morgan-2048", "MLP-A-eq"),
        ("cok", "Morgan-2048"): ("Morgan-2048", "MLP-B"),
        ("tek", "Morgan+6tanim"): ("Morgan+6tanim", "MLP-D"),
        ("cok", "Morgan+6tanim"): ("Morgan+6tanim", "MLP-C"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.8))
    fig.subplots_adjust(wspace=0.42, top=0.74, bottom=0.20)
    for ax, proto, isim in zip(axes, ["scaffold", "random"],
                               ["İskelet bölmesi", "Rastgele bölme"]):
        M = np.zeros((2, 2))
        for i, pay in enumerate(["tek", "cok"]):
            for j, rep in enumerate(["Morgan-2048", "Morgan+6tanim"]):
                rr, mm = hucre[(pay, rep)]
                row = s[(s.protocol == proto) & (s.representation == rr) & (s.model == mm)]
                M[i, j] = float(row.roc_auc_mean.iloc[0])
        ax.imshow(M, cmap="Blues", vmin=0.69, vmax=0.88, aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i,j]:.3f}".replace(".", ","), ha="center", va="center",
                        fontsize=15, fontweight="semibold",
                        color="white" if M[i, j] > 0.805 else INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Parmak izi", "Parmak izi\n+ 6 tanımlayıcı"], fontsize=9)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Tek-görevli", "Çok-görevli"], fontsize=9)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
        pay_e = M[1].mean() - M[0].mean()        # satirlar arasi: paylasim
        tan_e = M[:, 1].mean() - M[:, 0].mean()  # sutunlar arasi: tanimlayici
        ax.set_title(f"{isim}\n"
                     f"paylaşım etkisi {pay_e:+.4f}".replace(".", ",") +
                     "   ·   " + f"tanımlayıcı etkisi {tan_e:+.4f}".replace(".", ","),
                     loc="left", fontsize=10, linespacing=1.7)
    fig.suptitle("2×2 tasarım: görev paylaşımı × girdi temsili (test ROC-AUC, 10 tohum)",
                 x=0.012, y=0.985, ha="left", fontsize=11.5, fontweight="semibold")
    fig.text(0.012, 0.015, "Satırlar arası fark paylaşımın, sütunlar arası fark "
             "tanımlayıcı eklemenin etkisidir. Tanımlayıcı etkisi her iki protokolde de "
             "paylaşım etkisinden büyüktür.\nKaynak: results/seeds10_merged_summary.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s03_2x2_faktoriyel.png")


def tahlil_basina():
    ci = pd.read_csv(R + "pertask_bootstrap_ci.csv").sort_values("roc_auc_gozlenen")
    y = np.arange(len(ci))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0), sharey=True)
    for ax, (obs, lo, hi, isim, taban) in zip(axes, [
            ("roc_auc_gozlenen", "roc_auc_ga_alt", "roc_auc_ga_ust", "ROC-AUC", 0.5),
            ("pr_auc_gozlenen", "pr_auc_ga_alt", "pr_auc_ga_ust", "PR-AUC", None)]):
        ax.errorbar(ci[obs], y, xerr=[ci[obs]-ci[lo], ci[hi]-ci[obs]], fmt="o", ms=5.5,
                    color=C["mavi"], ecolor="#b9d4e8", elinewidth=2.4, capsize=0, zorder=3)
        if taban is not None:
            ax.axvline(taban, color=C["kirmizi"], lw=1.1, ls="--", zorder=2)
            ax.annotate("rastgele tahmin", xy=(taban, 0.99),
                        xycoords=("data", "axes fraction"),
                        xytext=(4, 0), textcoords="offset points",
                        fontsize=8, color=C["kirmizi"], ha="left", va="top")
        ax.set_xlabel(isim); ax.set_title(isim, loc="left"); tidy(ax)
    axes[0].set_yticks(y); axes[0].set_yticklabels(ci.task)
    fig.suptitle("Tahlil başına başarı ve %95 bootstrap güven aralığı",
                 x=0.012, ha="left", fontsize=11.5, fontweight="semibold")
    fig.text(0.012, -0.045, "Rastgele orman · Morgan+217 tanımlayıcı · iskelet bölmesi · "
             "10 tohum.  PR-AUC aralıkları seyrek tahlillerde çok geniştir: tek bir sayı "
             "gibi karşılaştırılamaz.\nKaynak: results/pertask_bootstrap_ci.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s04_tahlil_basina_guven_araligi.png")


def lift_siralamasi():
    l = pd.read_csv(R + "pertask_lift.csv")
    l = l.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    l["sira_pr"] = np.arange(1, len(l)+1)
    l["sira_lift"] = l.lift_kuresel.rank(ascending=False).astype(int)

    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for r in l.itertuples():
        degisim = r.sira_lift - r.sira_pr
        renk = C["kirmizi"] if degisim > 2 else (C["yesil"] if degisim < -2 else GRI)
        ax.plot([0, 1], [r.sira_pr, r.sira_lift], "-", color=renk, lw=1.8, alpha=.85, zorder=2)
        ax.plot(0, r.sira_pr, "o", ms=6, color=renk, zorder=3)
        ax.plot(1, r.sira_lift, "o", ms=6, color=renk, zorder=3)
        ax.annotate(f"{r.task}  ", (0, r.sira_pr), ha="right", va="center", fontsize=7.8)
        ax.annotate(f"  {r.task}", (1, r.sira_lift), ha="left", va="center", fontsize=7.8)
    ax.set_xlim(-0.52, 1.52); ax.set_ylim(len(l)+0.6, 0.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Ham PR-AUC\nsıralaması", "Taban orana göre\nnormalize sıralama"])
    ax.set_ylabel("Sıra (1 = en iyi)")
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_title("Taban oranı hesaba katınca tahlil sıralaması tersine dönüyor", loc="left")
    tidy(ax, xgrid=False, ygrid=True)
    fig.text(0.012, -0.06, "Normalize ölçüt: PR-AUC ÷ pozitif oranı — rastgele "
             "sıralamanın kaç katı.  Kırmızı = düşen, yeşil = yükselen.\n"
             "Bol pozitifli tahliller (SR-MMP, SR-ARE) ham PR-AUC'de öne çıkar; "
             "kazanç olarak bakıldığında sona düşerler.  Kaynak: results/pertask_lift.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s05_taban_oran_normalize_siralama.png")


def tarama():
    e = pd.read_csv(R + "screening_enrichment.csv")
    b = pd.read_csv(R + "screening_budget_curve.csv")
    eg = e[(e.kapsam != "tahlil") & (e.protokol == "scaffold")]
    bg = b[(b.kapsam != "tahlil") & (b.protokol == "scaffold")]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    ax = axes[0]
    for i, (sis, sub) in enumerate(bg.groupby("sistem")):
        sub = sub.sort_values("butce_yuzde")
        renk = [C["mavi"], C["turuncu"]][i % 2]
        ax.plot(sub.butce_yuzde*100, sub.recall*100, "-o", ms=5, lw=2,
                color=renk, label=sis)
    ax.plot([0, 100], [0, 100], ls=":", color=GRI, lw=1.2, label="rastgele tarama")
    ax.set_xlabel("Taranan kütüphane yüzdesi"); ax.set_ylabel("Bulunan gerçek pozitif (%)")
    ax.set_title("Bütçe eğrisi", loc="left"); ax.legend(loc="upper left"); tidy(ax, ygrid=True)

    ax = axes[1]
    w = 0.38
    sistemler = sorted(eg.sistem.unique())
    ks = sorted(eg.k_yuzde.unique())
    x = np.arange(len(ks))
    for i, sis in enumerate(sistemler):
        v = [float(eg[(eg.sistem == sis) & (eg.k_yuzde == k)].ef.iloc[0]) for k in ks]
        ax.bar(x + (i-0.5)*w, v, w*0.92, color=[C["mavi"], C["turuncu"]][i % 2],
               label=sis, zorder=3)
        for xi, vi in zip(x + (i-0.5)*w, v):
            ax.annotate(f"{vi:.1f}".replace(".", ","), (xi, vi), ha="center",
                        va="bottom", fontsize=7.6, color="#444444")
    ax.axhline(1, color=C["kirmizi"], lw=1.1, ls="--", zorder=2)
    ax.annotate("rastgele tarama = 1", xy=(0.02, 1.25), xycoords=("axes fraction", "data"),
                fontsize=7.8, color=C["kirmizi"], ha="left")
    ax.set_xticks(x); ax.set_xticklabels([f"%{int(k*100)}" for k in ks])
    ax.set_xlabel("Test bütçesi (en yüksek skorlu yüzde)")
    ax.set_ylabel("Zenginleştirme faktörü")
    ax.set_title("Zenginleştirme faktörü", loc="left"); ax.legend(); tidy(ax, ygrid=True)

    fig.suptitle("Model bir önceliklendirme aracı olarak ne kadar işe yarıyor?",
                 x=0.012, ha="left", fontsize=11.5, fontweight="semibold")
    fig.text(0.012, -0.07, "İskelet bölmesi — yani eğitimde hiç görülmemiş çekirdek "
             "yapılar.  En üst %1'de kesinlik %77, rastgeleye göre 10,8 kat.\n"
             "Dar bütçede tek model, geniş bütçede topluluk öndedir.  "
             "Kaynak: results/screening_enrichment.csv, screening_budget_curve.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s06_tarama_zenginlestirme.png")


def kalibrasyon():
    c = pd.read_csv(R + "calibration_metrics.csv")
    c = c[(c.kapsam == "tahlil") & (c.protokol == "scaffold")]
    g = c.groupby("model").agg(gercek=("gercek_pozitif_oran", "mean"),
                               ham=("ort_tahmin_ham", "mean"),
                               platt=("ort_tahmin_platt", "mean"),
                               ece_ham=("ece_ham", "mean"),
                               ece_platt=("ece_platt", "mean")).reset_index()
    g = g.sort_values("ece_ham")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))

    ax = axes[0]
    y = np.arange(len(g)); w = 0.40
    ax.barh(y + w/2, g.ham, w, color=C["kirmizi"], label="ham tahmin", zorder=3)
    ax.barh(y - w/2, g.platt, w, color=C["mavi"], label="Platt sonrası", zorder=3)
    ax.axvline(g.gercek.iloc[0], color=INK, lw=1.4, ls="--", zorder=4)
    ax.annotate(f"gerçek pozitif oran  %{g.gercek.iloc[0]*100:.1f}".replace(".", ","),
                xy=(g.gercek.iloc[0], 0.985), xycoords=("data", "axes fraction"),
                xytext=(5, 0), textcoords="offset points",
                fontsize=8.2, ha="left", va="top", fontweight="semibold")
    ax.set_yticks(y); ax.set_yticklabels(g.model)
    ax.set_xlabel("Ortalama tahmin edilen olasılık")
    ax.set_title("Sinir ağları aşırı güvenli", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.02))
    ax.set_ylim(-0.6, len(g)-0.2); tidy(ax)

    ax = axes[1]
    ax.barh(y + w/2, g.ece_ham, w, color=C["kirmizi"], label="ham", zorder=3)
    ax.barh(y - w/2, g.ece_platt, w, color=C["mavi"], label="Platt sonrası", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlabel("ECE (beklenen kalibrasyon hatası)")
    ax.set_title("Platt ölçeklemesi hatayı kapatıyor", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.02))
    ax.set_ylim(-0.6, len(g)-0.2); tidy(ax)

    fig.suptitle("Olasılık kalibrasyonu — iskelet bölmesi, 12 tahlil ortalaması",
                 x=0.012, ha="left", fontsize=11.5, fontweight="semibold")
    fig.text(0.012, -0.08, "Çok-görevli MLP ortalama 0,31 olasılık tahmin ediyor; gerçek "
             "oran 0,10. Bu doğrudan pos_weight teriminin sonucudur. Rastgele orman "
             "neredeyse kusursuz kalibredir.\nPlatt ölçeklemesi monoton olduğu için "
             "ROC-AUC ve PR-AUC'yi tam olarak değiştirmez (ölçüldü: Δ = 0,000). "
             "Kaynak: results/calibration_metrics.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s07_kalibrasyon.png")


def uygulanabilirlik():
    s = pd.read_csv(R + "similarity_vs_error.csv")
    modeller = [("auc_RandomForest", "Rastgele orman", C["mavi"]),
                ("auc_MLP-C", "MLP-C çok-görevli", C["turuncu"]),
                ("auc_MLP-B", "MLP-B çok-görevli", C["yesil"]),
                ("auc_LogReg", "Lojistik regresyon", C["mor"])]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    x = np.arange(len(s))
    for col, isim, renk in modeller:
        if col in s.columns:
            ax.plot(x, s[col], "-o", ms=5, lw=1.9, color=renk, label=isim)
    ax.axhline(0.5, color=C["kirmizi"], lw=1.1, ls="--")
    ax.annotate("rastgele tahmin", xy=(len(s)-1.1, 0.515), fontsize=7.8, color=C["kirmizi"])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={int(n)})" for b, n in zip(s.similarity_bin, s.n_molecules)])
    ax.set_xlabel("Eğitim kümesine en yüksek Tanimoto benzerliği")
    ax.set_ylabel("Test ROC-AUC")
    ax.set_title("Uygulanabilirlik alanı: başarı, eğitim verisine benzerlikle yükseliyor",
                 loc="left")
    ax.legend(loc="lower right", ncol=2); tidy(ax, ygrid=True)
    fig.text(0.012, -0.07, "İskelet test kümesinin yaklaşık yarısı 0,4'ün altındaki "
             "bantlarda yer alır; orada model rastgeleye yakındır.\n"
             "Kaynak: results/similarity_vs_error.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s08_uygulanabilirlik_alani.png")


def maliyet():
    m = pd.read_csv(R + "model_cost.csv")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for r in m.itertuples():
        renk = C["mavi"] if "MLP" in r.model else (C["yesil"] if "GNN" in r.model else C["turuncu"])
        ax.scatter(r.mean_fit_sec_per_run, r.scaffold_test_roc_auc, s=70, color=renk,
                   zorder=3, edgecolor="white", linewidth=0.9)
        ax.annotate(f" {r.model}", (r.mean_fit_sec_per_run, r.scaffold_test_roc_auc),
                    fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xlabel("Koşu başına eğitim süresi (saniye, log ölçek)")
    ax.set_ylabel("İskelet test ROC-AUC")
    ax.set_title("Maliyet ve fayda", loc="left")
    tidy(ax, ygrid=True)
    fig.text(0.012, -0.07, "Lojistik regresyon 0,6 saniyede 0,731 alır; GNN-B 130 "
             "saniyede 0,780. Topluluk ise ek eğitim maliyeti olmadan 0,806'ya çıkar.\n"
             "Kaynak: results/model_cost.csv",
             fontsize=8, color="#666666", ha="left")
    save(fig, "s09_maliyet_fayda.png")


if __name__ == "__main__":
    print(f'Cikti klasoru: "{OUT}/"')
    for fn in (ana_karsilastirma, paylasim_kazanci, faktoriyel, tahlil_basina,
               lift_siralamasi, tarama, kalibrasyon, uygulanabilirlik, maliyet):
        try:
            fn()
        except Exception as e:
            print(f"  HATA {fn.__name__}: {type(e).__name__}: {e}")
    print("bitti.")
