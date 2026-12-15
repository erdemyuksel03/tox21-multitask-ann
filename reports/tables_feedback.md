# Geri bildirim yanitlari ve istatistiksel testler

Bu dosya `analyze_feedback.py` tarafindan uretilmistir. Yeniden egitim yapilmaz; tum sayilar mevcut `results/` dosyalarindan gelir.


## BOLUM 1 (F1) — Eksik etiketler tum modellerde tutarli mi?

Tox21'de etiketlerin %17,1'i eksiktir (molekul her tahlilde test edilmemistir). Hoca bu eksikligin **tum modellerde ve tum metriklerde tutarli** ele alinmasini istedi. Once hangi mekanizmanin kullanildigi, sonra bunun dogrulanmasi.

| model        | egitimde                                                      | mekanizma                          |
|:-------------|:--------------------------------------------------------------|:-----------------------------------|
| Majority     | gorev basina train pozitif orani, SADECE etiketli hucrelerden | etiketli alt kume                  |
| LogReg       | gorev basina ayri model; o gorevde etiketli satirlar          | satir filtresi (mask[:,j]>0)       |
| RandomForest | gorev basina ayri model; o gorevde etiketli satirlar          | satir filtresi (mask[:,j]>0)       |
| MLP-A        | gorev basina ayri ag; o gorevde etiketli satirlar             | satir filtresi (mask[:,j]>0)       |
| MLP-B        | tek ortak ag; eksik HUCRELER kayiptan dislanir                | maskeli BCE (loss*mask)/mask.sum() |
| MLP-C        | ayni                                                          | maskeli BCE                        |
| GNN          | ayni                                                          | maskeli BCE                        |
| GNN-B        | ayni                                                          | maskeli BCE                        |

**Onemli nokta:** tek-gorevli modeller (LogReg, RF, MLP-A) eksik etiketi *satir* atarak, cok-gorevli modeller (MLP-B/C, GNN'ler) eksik *hucreyi* kayiptan cikararak ele alir. Bu iki mekanizma farklidir ama **ayni etkiyi** verir: hicbir modelde gozlenmemis bir etiket gradyana ya da kayba katkida bulunmaz. Degerlendirmede ise fark yoktur: `src/evaluate.py:_valid()` tum modeller icin ayni maskeyi uygular.

**Dogrulama sonucu:** 240 (protokol, seed, bolme, gorev) kombinasyonunun tamaminda 8 modelin hepsi **ayni** hucre kumesi uzerinde puanlandi ve bu kume veri setindeki gercek etiketli hucre kumesiyle **birebir** ortusuyor. Tutarsizlik: 0 + 0 + 0. Kayit: `results/consistency_masking.csv`.


## BOLUM 2 (F2) — Sinif dengesizligi her tahlil icin nasil ele alindi?

Pozitif orani tahliller arasinda 4–5 kat degisir. Hoca bunun **tahlil bazinda** nasil ele alindiginin netlesmesini istedi. Asagidaki tablo scaffold protokolu, seed 0 train bolumunden hesaplanmistir (tum agirliklar YALNIZCA train'den gelir).

| task          |   train_etiketli |   train_pozitif |   pozitif_orani_% |   neg/pos |   pos_weight_cap10 |   pos_weight_cap50 | cap_devrede_mi   |   sklearn_balanced |
|:--------------|-----------------:|----------------:|------------------:|----------:|-------------------:|-------------------:|:-----------------|-------------------:|
| NR-PPAR-gamma |             5105 |             125 |             2.449 |    39.840 |             10.000 |             39.840 | EVET             |             20.420 |
| SR-ATAD5      |             5527 |             193 |             3.492 |    27.637 |             10.000 |             27.637 | EVET             |             14.319 |
| NR-AR-LBD     |             5304 |             189 |             3.563 |    27.063 |             10.000 |             27.063 | EVET             |             14.032 |
| NR-Aromatase  |             4593 |             193 |             4.202 |    22.798 |             10.000 |             22.798 | EVET             |             11.899 |
| NR-AR         |             5616 |             241 |             4.291 |    22.303 |             10.000 |             22.303 | EVET             |             11.651 |
| SR-p53        |             5308 |             274 |             5.162 |    18.372 |             10.000 |             18.372 | EVET             |              9.686 |
| SR-HSE        |             5138 |             272 |             5.294 |    17.890 |             10.000 |             17.890 | EVET             |              9.445 |
| NR-ER-LBD     |             5437 |             288 |             5.297 |    17.878 |             10.000 |             17.878 | EVET             |              9.439 |
| NR-AhR        |             5112 |             574 |            11.228 |     7.906 |              7.906 |              7.906 | hayir            |              4.453 |
| NR-ER         |             4902 |             618 |            12.607 |     6.932 |              6.932 |              6.932 | hayir            |              3.966 |
| SR-ARE        |             4707 |             680 |            14.447 |     5.922 |              5.922 |              5.922 | hayir            |              3.461 |
| SR-MMP        |             4605 |             685 |            14.875 |     5.723 |              5.723 |              5.723 | hayir            |              3.361 |

Okuma anahtari:

- **`neg/pos`**: ham dengesizlik orani. 5.7 ile 39.8 arasinda degisiyor.
- **`pos_weight_cap10` / `cap50`**: sinir ağlarinda maskeli BCE'ye verilen gorev basina pozitif sinif agirligi, `min(neg/pos, cap)`. Cap bir hiperparametredir ve validation ile secildi: MLP-B/C ve GNN'ler icin 10, MLP-A icin 50.
- **`cap_devrede_mi`**: 12 gorevin **8'inde** ham oran 10'u astigi icin cap 10 fiilen devreye girer. Yani cok-gorevli aglarda en dengesiz 8 gorev ayni agirligi (10) alir — dengesizlik tamamen degil, kismen telafi edilir. Bu bilincli bir tercihtir: sinirsiz agirlik egitimi kararsizlastiriyordu.
- **`sklearn_balanced`**: RF ve LogReg'in `class_weight='balanced'` ile uyguladigi agirlik, `n/(2*n_pos)`. Bu **caplanmamistir** — yani klasik modeller en dengesiz gorevlerde sinir aglarindan daha agresif bir pozitif agirligi kullanir. PR-AUC'de Random Forest'in guclu olmasinin bir nedeni bu olabilir.


## BOLUM 3 (F5) — Tahlil bazinda ROC-AUC ve PR-AUC

Hoca tahlil bazinda hem ROC-AUC hem PR-AUC istedi; mevcut durumda yalnizca ROC-AUC tablosu vardi (`results/table_per_task_scaffold.csv`). Asagida iki metrik, iki protokol, 8 model: test seti, 5 seed mean ± std.


### random — tahlil bazinda roc_auc (test, 5 seed)

| task          | Majority      | LogReg        | RandomForest   | MLP-A         | MLP-B         | MLP-C         | GNN           | GNN-B         |
|:--------------|:--------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| NR-AR         | 0.500 ± 0.000 | 0.745 ± 0.094 | 0.774 ± 0.066  | 0.749 ± 0.053 | 0.762 ± 0.096 | 0.779 ± 0.082 | 0.803 ± 0.070 | 0.805 ± 0.077 |
| NR-AR-LBD     | 0.500 ± 0.000 | 0.845 ± 0.067 | 0.860 ± 0.044  | 0.841 ± 0.065 | 0.862 ± 0.060 | 0.890 ± 0.049 | 0.886 ± 0.032 | 0.886 ± 0.027 |
| NR-AhR        | 0.500 ± 0.000 | 0.874 ± 0.011 | 0.894 ± 0.015  | 0.882 ± 0.012 | 0.877 ± 0.006 | 0.885 ± 0.005 | 0.891 ± 0.023 | 0.893 ± 0.017 |
| NR-Aromatase  | 0.500 ± 0.000 | 0.804 ± 0.009 | 0.790 ± 0.042  | 0.785 ± 0.016 | 0.820 ± 0.038 | 0.848 ± 0.021 | 0.848 ± 0.037 | 0.850 ± 0.032 |
| NR-ER         | 0.500 ± 0.000 | 0.711 ± 0.035 | 0.710 ± 0.029  | 0.698 ± 0.029 | 0.709 ± 0.029 | 0.730 ± 0.031 | 0.699 ± 0.037 | 0.718 ± 0.029 |
| NR-ER-LBD     | 0.500 ± 0.000 | 0.772 ± 0.061 | 0.801 ± 0.042  | 0.765 ± 0.064 | 0.797 ± 0.047 | 0.831 ± 0.037 | 0.841 ± 0.024 | 0.840 ± 0.037 |
| NR-PPAR-gamma | 0.500 ± 0.000 | 0.804 ± 0.073 | 0.854 ± 0.034  | 0.777 ± 0.067 | 0.800 ± 0.063 | 0.824 ± 0.057 | 0.862 ± 0.049 | 0.853 ± 0.054 |
| SR-ARE        | 0.500 ± 0.000 | 0.765 ± 0.037 | 0.802 ± 0.037  | 0.807 ± 0.021 | 0.797 ± 0.039 | 0.824 ± 0.032 | 0.824 ± 0.018 | 0.814 ± 0.013 |
| SR-ATAD5      | 0.500 ± 0.000 | 0.836 ± 0.064 | 0.863 ± 0.036  | 0.842 ± 0.071 | 0.849 ± 0.029 | 0.871 ± 0.020 | 0.880 ± 0.030 | 0.871 ± 0.044 |
| SR-HSE        | 0.500 ± 0.000 | 0.785 ± 0.046 | 0.780 ± 0.054  | 0.775 ± 0.057 | 0.799 ± 0.049 | 0.813 ± 0.043 | 0.830 ± 0.003 | 0.811 ± 0.010 |
| SR-MMP        | 0.500 ± 0.000 | 0.852 ± 0.023 | 0.881 ± 0.009  | 0.882 ± 0.016 | 0.875 ± 0.018 | 0.900 ± 0.011 | 0.897 ± 0.008 | 0.894 ± 0.006 |
| SR-p53        | 0.500 ± 0.000 | 0.801 ± 0.040 | 0.840 ± 0.038  | 0.782 ± 0.041 | 0.833 ± 0.046 | 0.863 ± 0.046 | 0.867 ± 0.030 | 0.870 ± 0.017 |


### random — tahlil bazinda pr_auc (test, 5 seed)

| task          | Majority      | LogReg        | RandomForest   | MLP-A         | MLP-B         | MLP-C         | GNN           | GNN-B         |
|:--------------|:--------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| NR-AR         | 0.041 ± 0.007 | 0.539 ± 0.106 | 0.545 ± 0.087  | 0.535 ± 0.109 | 0.538 ± 0.113 | 0.513 ± 0.095 | 0.564 ± 0.115 | 0.534 ± 0.085 |
| NR-AR-LBD     | 0.037 ± 0.008 | 0.583 ± 0.104 | 0.638 ± 0.062  | 0.613 ± 0.091 | 0.585 ± 0.080 | 0.591 ± 0.073 | 0.540 ± 0.108 | 0.551 ± 0.096 |
| NR-AhR        | 0.132 ± 0.013 | 0.581 ± 0.030 | 0.646 ± 0.025  | 0.608 ± 0.035 | 0.588 ± 0.048 | 0.616 ± 0.042 | 0.625 ± 0.045 | 0.625 ± 0.050 |
| NR-Aromatase  | 0.052 ± 0.007 | 0.307 ± 0.058 | 0.375 ± 0.156  | 0.314 ± 0.030 | 0.284 ± 0.102 | 0.310 ± 0.085 | 0.371 ± 0.066 | 0.307 ± 0.113 |
| NR-ER         | 0.129 ± 0.006 | 0.413 ± 0.033 | 0.404 ± 0.052  | 0.397 ± 0.035 | 0.394 ± 0.029 | 0.416 ± 0.032 | 0.445 ± 0.066 | 0.410 ± 0.040 |
| NR-ER-LBD     | 0.049 ± 0.004 | 0.415 ± 0.101 | 0.448 ± 0.123  | 0.409 ± 0.111 | 0.420 ± 0.056 | 0.442 ± 0.071 | 0.456 ± 0.117 | 0.413 ± 0.085 |
| NR-PPAR-gamma | 0.029 ± 0.004 | 0.302 ± 0.153 | 0.363 ± 0.121  | 0.308 ± 0.176 | 0.214 ± 0.053 | 0.241 ± 0.058 | 0.320 ± 0.121 | 0.276 ± 0.101 |
| SR-ARE        | 0.159 ± 0.008 | 0.396 ± 0.068 | 0.493 ± 0.039  | 0.483 ± 0.060 | 0.463 ± 0.049 | 0.507 ± 0.071 | 0.505 ± 0.049 | 0.460 ± 0.033 |
| SR-ATAD5      | 0.037 ± 0.003 | 0.266 ± 0.098 | 0.357 ± 0.093  | 0.343 ± 0.072 | 0.276 ± 0.047 | 0.327 ± 0.065 | 0.271 ± 0.085 | 0.234 ± 0.058 |
| SR-HSE        | 0.056 ± 0.004 | 0.274 ± 0.113 | 0.292 ± 0.097  | 0.269 ± 0.086 | 0.308 ± 0.075 | 0.328 ± 0.069 | 0.339 ± 0.050 | 0.316 ± 0.054 |
| SR-MMP        | 0.168 ± 0.013 | 0.608 ± 0.033 | 0.668 ± 0.025  | 0.678 ± 0.016 | 0.604 ± 0.042 | 0.634 ± 0.041 | 0.677 ± 0.037 | 0.639 ± 0.034 |
| SR-p53        | 0.069 ± 0.012 | 0.303 ± 0.064 | 0.412 ± 0.041  | 0.303 ± 0.082 | 0.357 ± 0.053 | 0.397 ± 0.063 | 0.339 ± 0.049 | 0.368 ± 0.067 |


### random — tahlil bazinda f1 (test, 5 seed)

| task          | Majority      | LogReg        | RandomForest   | MLP-A         | MLP-B         | MLP-C         | GNN           | GNN-B         |
|:--------------|:--------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| NR-AR         | 0.032 ± 0.044 | 0.608 ± 0.107 | 0.596 ± 0.112  | 0.589 ± 0.093 | 0.586 ± 0.097 | 0.585 ± 0.074 | 0.576 ± 0.096 | 0.562 ± 0.099 |
| NR-AR-LBD     | 0.057 ± 0.035 | 0.546 ± 0.120 | 0.550 ± 0.211  | 0.623 ± 0.072 | 0.599 ± 0.089 | 0.591 ± 0.111 | 0.561 ± 0.111 | 0.545 ± 0.068 |
| NR-AhR        | 0.089 ± 0.123 | 0.518 ± 0.063 | 0.606 ± 0.025  | 0.556 ± 0.027 | 0.557 ± 0.038 | 0.559 ± 0.039 | 0.597 ± 0.018 | 0.565 ± 0.045 |
| NR-Aromatase  | 0.036 ± 0.049 | 0.287 ± 0.066 | 0.310 ± 0.122  | 0.337 ± 0.084 | 0.304 ± 0.059 | 0.346 ± 0.065 | 0.372 ± 0.047 | 0.332 ± 0.090 |
| NR-ER         | 0.180 ± 0.101 | 0.402 ± 0.026 | 0.393 ± 0.034  | 0.387 ± 0.032 | 0.389 ± 0.044 | 0.413 ± 0.040 | 0.445 ± 0.049 | 0.404 ± 0.033 |
| NR-ER-LBD     | 0.057 ± 0.053 | 0.436 ± 0.095 | 0.471 ± 0.102  | 0.460 ± 0.115 | 0.429 ± 0.062 | 0.422 ± 0.081 | 0.449 ± 0.058 | 0.401 ± 0.050 |
| NR-PPAR-gamma | 0.021 ± 0.029 | 0.295 ± 0.098 | 0.407 ± 0.114  | 0.331 ± 0.179 | 0.184 ± 0.090 | 0.262 ± 0.078 | 0.364 ± 0.045 | 0.319 ± 0.116 |
| SR-ARE        | 0.216 ± 0.121 | 0.423 ± 0.038 | 0.483 ± 0.058  | 0.501 ± 0.034 | 0.498 ± 0.043 | 0.525 ± 0.048 | 0.521 ± 0.039 | 0.487 ± 0.028 |
| SR-ATAD5      | 0.043 ± 0.040 | 0.324 ± 0.107 | 0.362 ± 0.097  | 0.332 ± 0.073 | 0.282 ± 0.037 | 0.297 ± 0.037 | 0.295 ± 0.066 | 0.273 ± 0.024 |
| SR-HSE        | 0.022 ± 0.049 | 0.293 ± 0.062 | 0.368 ± 0.093  | 0.314 ± 0.064 | 0.364 ± 0.081 | 0.364 ± 0.044 | 0.373 ± 0.060 | 0.352 ± 0.058 |
| SR-MMP        | 0.179 ± 0.164 | 0.554 ± 0.022 | 0.608 ± 0.046  | 0.614 ± 0.025 | 0.584 ± 0.037 | 0.619 ± 0.031 | 0.610 ± 0.047 | 0.610 ± 0.035 |
| SR-p53        | 0.051 ± 0.069 | 0.310 ± 0.060 | 0.397 ± 0.054  | 0.310 ± 0.049 | 0.401 ± 0.053 | 0.412 ± 0.063 | 0.385 ± 0.070 | 0.393 ± 0.030 |


### scaffold — tahlil bazinda roc_auc (test, 5 seed)

| task          | Majority      | LogReg        | RandomForest   | MLP-A         | MLP-B         | MLP-C         | GNN           | GNN-B         |
|:--------------|:--------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| NR-AR         | 0.500 ± 0.000 | 0.755 ± 0.054 | 0.750 ± 0.040  | 0.767 ± 0.046 | 0.778 ± 0.027 | 0.798 ± 0.032 | 0.784 ± 0.059 | 0.807 ± 0.046 |
| NR-AR-LBD     | 0.500 ± 0.000 | 0.814 ± 0.059 | 0.771 ± 0.021  | 0.789 ± 0.060 | 0.796 ± 0.012 | 0.830 ± 0.030 | 0.782 ± 0.049 | 0.856 ± 0.029 |
| NR-AhR        | 0.500 ± 0.000 | 0.794 ± 0.020 | 0.800 ± 0.011  | 0.791 ± 0.025 | 0.781 ± 0.013 | 0.806 ± 0.018 | 0.813 ± 0.015 | 0.812 ± 0.014 |
| NR-Aromatase  | 0.500 ± 0.000 | 0.712 ± 0.021 | 0.699 ± 0.040  | 0.692 ± 0.022 | 0.712 ± 0.026 | 0.729 ± 0.031 | 0.736 ± 0.032 | 0.763 ± 0.022 |
| NR-ER         | 0.500 ± 0.000 | 0.667 ± 0.028 | 0.646 ± 0.007  | 0.653 ± 0.024 | 0.635 ± 0.026 | 0.686 ± 0.027 | 0.677 ± 0.021 | 0.708 ± 0.015 |
| NR-ER-LBD     | 0.500 ± 0.000 | 0.718 ± 0.039 | 0.701 ± 0.021  | 0.692 ± 0.046 | 0.689 ± 0.023 | 0.745 ± 0.052 | 0.744 ± 0.048 | 0.787 ± 0.019 |
| NR-PPAR-gamma | 0.500 ± 0.000 | 0.711 ± 0.062 | 0.786 ± 0.033  | 0.677 ± 0.063 | 0.746 ± 0.026 | 0.788 ± 0.040 | 0.807 ± 0.052 | 0.808 ± 0.058 |
| SR-ARE        | 0.500 ± 0.000 | 0.679 ± 0.027 | 0.702 ± 0.034  | 0.705 ± 0.032 | 0.698 ± 0.041 | 0.729 ± 0.034 | 0.726 ± 0.030 | 0.749 ± 0.032 |
| SR-ATAD5      | 0.500 ± 0.000 | 0.708 ± 0.036 | 0.741 ± 0.023  | 0.709 ± 0.042 | 0.710 ± 0.046 | 0.725 ± 0.039 | 0.722 ± 0.047 | 0.722 ± 0.038 |
| SR-HSE        | 0.500 ± 0.000 | 0.714 ± 0.042 | 0.699 ± 0.040  | 0.715 ± 0.029 | 0.688 ± 0.048 | 0.738 ± 0.047 | 0.749 ± 0.043 | 0.764 ± 0.046 |
| SR-MMP        | 0.500 ± 0.000 | 0.782 ± 0.021 | 0.796 ± 0.022  | 0.787 ± 0.018 | 0.780 ± 0.018 | 0.823 ± 0.017 | 0.811 ± 0.014 | 0.835 ± 0.007 |
| SR-p53        | 0.500 ± 0.000 | 0.712 ± 0.038 | 0.732 ± 0.034  | 0.675 ± 0.027 | 0.703 ± 0.027 | 0.727 ± 0.034 | 0.756 ± 0.022 | 0.750 ± 0.024 |


### scaffold — tahlil bazinda pr_auc (test, 5 seed)

| task          | Majority      | LogReg        | RandomForest   | MLP-A         | MLP-B         | MLP-C         | GNN           | GNN-B         |
|:--------------|:--------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| NR-AR         | 0.044 ± 0.004 | 0.503 ± 0.052 | 0.510 ± 0.065  | 0.496 ± 0.062 | 0.501 ± 0.053 | 0.436 ± 0.103 | 0.508 ± 0.066 | 0.430 ± 0.109 |
| NR-AR-LBD     | 0.040 ± 0.006 | 0.379 ± 0.060 | 0.410 ± 0.059  | 0.373 ± 0.058 | 0.392 ± 0.024 | 0.367 ± 0.088 | 0.422 ± 0.078 | 0.339 ± 0.083 |
| NR-AhR        | 0.145 ± 0.012 | 0.427 ± 0.034 | 0.462 ± 0.057  | 0.420 ± 0.045 | 0.395 ± 0.019 | 0.419 ± 0.046 | 0.480 ± 0.049 | 0.467 ± 0.045 |
| NR-Aromatase  | 0.090 ± 0.012 | 0.312 ± 0.033 | 0.369 ± 0.048  | 0.307 ± 0.032 | 0.255 ± 0.040 | 0.225 ± 0.032 | 0.353 ± 0.041 | 0.257 ± 0.041 |
| NR-ER         | 0.131 ± 0.013 | 0.329 ± 0.033 | 0.322 ± 0.030  | 0.321 ± 0.041 | 0.298 ± 0.029 | 0.299 ± 0.030 | 0.336 ± 0.049 | 0.307 ± 0.056 |
| NR-ER-LBD     | 0.046 ± 0.004 | 0.257 ± 0.057 | 0.317 ± 0.051  | 0.238 ± 0.068 | 0.226 ± 0.074 | 0.209 ± 0.082 | 0.242 ± 0.043 | 0.241 ± 0.070 |
| NR-PPAR-gamma | 0.048 ± 0.008 | 0.204 ± 0.031 | 0.211 ± 0.035  | 0.189 ± 0.051 | 0.183 ± 0.026 | 0.181 ± 0.027 | 0.251 ± 0.092 | 0.224 ± 0.081 |
| SR-ARE        | 0.253 ± 0.029 | 0.422 ± 0.025 | 0.465 ± 0.022  | 0.463 ± 0.029 | 0.437 ± 0.017 | 0.475 ± 0.016 | 0.466 ± 0.022 | 0.486 ± 0.027 |
| SR-ATAD5      | 0.049 ± 0.007 | 0.156 ± 0.054 | 0.143 ± 0.050  | 0.148 ± 0.036 | 0.132 ± 0.044 | 0.139 ± 0.043 | 0.211 ± 0.073 | 0.159 ± 0.074 |
| SR-HSE        | 0.073 ± 0.008 | 0.251 ± 0.029 | 0.255 ± 0.044  | 0.239 ± 0.038 | 0.202 ± 0.044 | 0.221 ± 0.040 | 0.274 ± 0.062 | 0.262 ± 0.042 |
| SR-MMP        | 0.202 ± 0.007 | 0.483 ± 0.036 | 0.542 ± 0.034  | 0.511 ± 0.038 | 0.453 ± 0.028 | 0.484 ± 0.032 | 0.523 ± 0.032 | 0.514 ± 0.037 |
| SR-p53        | 0.117 ± 0.002 | 0.256 ± 0.055 | 0.299 ± 0.055  | 0.243 ± 0.047 | 0.296 ± 0.054 | 0.299 ± 0.054 | 0.303 ± 0.049 | 0.282 ± 0.035 |


### scaffold — tahlil bazinda f1 (test, 5 seed)

| task          | Majority      | LogReg        | RandomForest   | MLP-A         | MLP-B         | MLP-C         | GNN           | GNN-B         |
|:--------------|:--------------|:--------------|:---------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| NR-AR         | 0.084 ± 0.006 | 0.552 ± 0.066 | 0.530 ± 0.081  | 0.542 ± 0.070 | 0.574 ± 0.048 | 0.562 ± 0.071 | 0.522 ± 0.061 | 0.512 ± 0.128 |
| NR-AR-LBD     | 0.034 ± 0.047 | 0.465 ± 0.045 | 0.412 ± 0.082  | 0.473 ± 0.020 | 0.445 ± 0.059 | 0.427 ± 0.096 | 0.439 ± 0.042 | 0.406 ± 0.075 |
| NR-AhR        | 0.099 ± 0.137 | 0.437 ± 0.020 | 0.429 ± 0.039  | 0.439 ± 0.025 | 0.420 ± 0.036 | 0.470 ± 0.043 | 0.474 ± 0.052 | 0.442 ± 0.041 |
| NR-Aromatase  | 0.091 ± 0.083 | 0.303 ± 0.006 | 0.329 ± 0.064  | 0.278 ± 0.054 | 0.266 ± 0.050 | 0.292 ± 0.033 | 0.349 ± 0.063 | 0.332 ± 0.024 |
| NR-ER         | 0.142 ± 0.130 | 0.301 ± 0.062 | 0.302 ± 0.040  | 0.326 ± 0.033 | 0.273 ± 0.025 | 0.312 ± 0.034 | 0.307 ± 0.051 | 0.354 ± 0.026 |
| NR-ER-LBD     | 0.052 ± 0.048 | 0.298 ± 0.045 | 0.319 ± 0.044  | 0.229 ± 0.073 | 0.229 ± 0.068 | 0.247 ± 0.082 | 0.272 ± 0.056 | 0.309 ± 0.069 |
| NR-PPAR-gamma | 0.000 ± 0.000 | 0.311 ± 0.042 | 0.243 ± 0.062  | 0.253 ± 0.061 | 0.259 ± 0.033 | 0.256 ± 0.053 | 0.305 ± 0.057 | 0.270 ± 0.078 |
| SR-ARE        | 0.239 ± 0.221 | 0.449 ± 0.017 | 0.468 ± 0.020  | 0.476 ± 0.021 | 0.439 ± 0.011 | 0.468 ± 0.013 | 0.503 ± 0.025 | 0.506 ± 0.014 |
| SR-ATAD5      | 0.055 ± 0.051 | 0.195 ± 0.053 | 0.174 ± 0.037  | 0.175 ± 0.045 | 0.171 ± 0.068 | 0.170 ± 0.043 | 0.224 ± 0.067 | 0.211 ± 0.081 |
| SR-HSE        | 0.109 ± 0.063 | 0.273 ± 0.044 | 0.254 ± 0.023  | 0.266 ± 0.023 | 0.239 ± 0.075 | 0.264 ± 0.033 | 0.294 ± 0.052 | 0.308 ± 0.022 |
| SR-MMP        | 0.203 ± 0.185 | 0.508 ± 0.033 | 0.548 ± 0.022  | 0.502 ± 0.024 | 0.505 ± 0.027 | 0.556 ± 0.019 | 0.555 ± 0.046 | 0.575 ± 0.024 |
| SR-p53        | 0.125 ± 0.115 | 0.289 ± 0.047 | 0.321 ± 0.037  | 0.291 ± 0.041 | 0.312 ± 0.037 | 0.325 ± 0.028 | 0.327 ± 0.047 | 0.334 ± 0.040 |

| model        | metric   | en_dusuk_gorev   |   en_dusuk | en_yuksek_gorev   |   en_yuksek |   aralik |   gorevler_arasi_std |
|:-------------|:---------|:-----------------|-----------:|:------------------|------------:|---------:|---------------------:|
| Majority     | roc_auc  | NR-AR            |      0.500 | NR-AR             |       0.500 |    0.000 |                0.000 |
| LogReg       | roc_auc  | NR-ER            |      0.667 | NR-AR-LBD         |       0.814 |    0.147 |                0.046 |
| RandomForest | roc_auc  | NR-ER            |      0.646 | NR-AhR            |       0.800 |    0.154 |                0.048 |
| MLP-A        | roc_auc  | NR-ER            |      0.653 | NR-AhR            |       0.791 |    0.137 |                0.049 |
| MLP-B        | roc_auc  | NR-ER            |      0.635 | NR-AR-LBD         |       0.796 |    0.161 |                0.049 |
| MLP-C        | roc_auc  | NR-ER            |      0.686 | NR-AR-LBD         |       0.830 |    0.144 |                0.046 |
| GNN          | roc_auc  | NR-ER            |      0.677 | NR-AhR            |       0.813 |    0.136 |                0.042 |
| GNN-B        | roc_auc  | NR-ER            |      0.708 | NR-AR-LBD         |       0.856 |    0.149 |                0.045 |
| Majority     | pr_auc   | NR-AR-LBD        |      0.040 | SR-ARE            |       0.253 |    0.213 |                0.069 |
| LogReg       | pr_auc   | SR-ATAD5         |      0.156 | NR-AR             |       0.503 |    0.347 |                0.112 |
| RandomForest | pr_auc   | SR-ATAD5         |      0.143 | SR-MMP            |       0.542 |    0.399 |                0.123 |
| MLP-A        | pr_auc   | SR-ATAD5         |      0.148 | SR-MMP            |       0.511 |    0.362 |                0.123 |
| MLP-B        | pr_auc   | SR-ATAD5         |      0.132 | NR-AR             |       0.501 |    0.369 |                0.119 |
| MLP-C        | pr_auc   | SR-ATAD5         |      0.139 | SR-MMP            |       0.484 |    0.344 |                0.121 |
| GNN          | pr_auc   | SR-ATAD5         |      0.211 | SR-MMP            |       0.523 |    0.312 |                0.112 |
| GNN-B        | pr_auc   | SR-ATAD5         |      0.159 | SR-MMP            |       0.514 |    0.355 |                0.116 |

Bu tablo hocanin *"performance may vary considerably between toxicity endpoints"* uyarisini dogruluyor: **gorevler arasi** fark, **modeller arasi** farktan kat kat buyuktur. Yani 12 gorev ortalamasi tek basina yaniltici bir ozettir ve tahlil bazinda raporlama zorunludur.


## BOLUM 4 (E2) — Gercek eslenmis istatistiksel testler

Proposal'da taahhut edilen anlamlilik olcutu su idi: *"Differences below the across-seed variation will be reported as not meaningful."* Bu kurali **koruyoruz** (taahhut), ama yanina gercek eslenmis testleri **ekliyoruz**. Gerekcesi: mevcut kural tutarsiz etiketler uretiyordu — ornegin `GNN − RandomForest = +0,023 ± 0,014` "anlamli degil" sayilirken ondan **daha kucuk** olan `MLP-A − RandomForest = −0,014 ± 0,013` "anlamli" sayiliyordu; cunku kural farkin buyuklugunu degil, yon tutarliligini esik aliyor.

Iki duzeyde test ediyoruz:

- **Seed duzeyi (n=5):** her seed icin 12 gorev ortalamasi alinir, modeller ayni seed/ayni bolme uzerinde eslestirilir. Bolme varyansini icerir ama n kucuktur.
- **Gorev duzeyi (n=12):** her gorev icin 5 seed ortalamasi alinir, modeller gorev bazinda eslestirilir. Gorev zorlugu eslestirme ile giderildigi icin **istatistiksel gucu belirgin yuksektir**.

**n=5 icin kritik uyari:** Wilcoxon isaretli-sira testinin n=5'te ulasabilecegi en kucuk iki yonlu p degeri 0,0625'tir — yani seed duzeyinde Wilcoxon 0,05 esigini **matematiksel olarak hicbir zaman** gecemez. Bu, gorev duzeyi testinin neden gerekli oldugunu da gosterir.


### scaffold test — roc_auc: eslenmis testler

| karsilastirma         | duzey        | soru                                      |   mean_diff |   std_diff |   ci95_low |   ci95_high |   p_ttest |   p_ttest_holm |   p_wilcoxon |   cohen_dz | proposal_kurali   | anlamli_holm_05   | celiski   |
|:----------------------|:-------------|:------------------------------------------|------------:|-----------:|-----------:|------------:|----------:|---------------:|-------------:|-----------:|:------------------|:------------------|:----------|
| MLP-B - MLP-A         | seed (n=5)   | S1: paylasim yardim ediyor mu?            |      0.0052 |     0.0186 |    -0.0179 |      0.0284 |    0.5642 |         1.0000 |       0.6250 |     0.2807 | False             | False             | False     |
| MLP-B - MLP-A         | gorev (n=12) | S1: paylasim yardim ediyor mu?            |      0.0052 |     0.0255 |    -0.0109 |      0.0214 |    0.4913 |         1.0000 |       0.7910 |     0.2055 | False             | False             | False     |
| MLP-C - MLP-B         | seed (n=5)   | S2: tanimlayicilar ekliyor mu?            |      0.0341 |     0.0083 |     0.0239 |      0.0444 |    0.0008 |         0.0084 |       0.0625 |     4.1280 | True              | True              | False     |
| MLP-C - MLP-B         | gorev (n=12) | S2: tanimlayicilar ekliyor mu?            |      0.0341 |     0.0142 |     0.0251 |      0.0432 |    0.0000 |         0.0001 |       0.0005 |     2.4052 | True              | True              | False     |
| MLP-C - RandomForest  | seed (n=5)   | S3: en iyi ANN vs klasik                  |      0.0250 |     0.0179 |     0.0028 |      0.0473 |    0.0352 |         0.2467 |       0.0625 |     1.3991 | True              | False             | True      |
| MLP-C - RandomForest  | gorev (n=12) | S3: en iyi ANN vs klasik                  |      0.0250 |     0.0231 |     0.0104 |      0.0397 |    0.0032 |         0.0221 |       0.0068 |     1.0849 | False             | True              | True      |
| MLP-B - RandomForest  | seed (n=5)   | S3: cok-gorevli vs klasik                 |     -0.0091 |     0.0127 |    -0.0249 |      0.0066 |    0.1838 |         0.7350 |       0.1875 |    -0.7178 | False             | False             | False     |
| MLP-B - RandomForest  | gorev (n=12) | S3: cok-gorevli vs klasik                 |     -0.0091 |     0.0212 |    -0.0226 |      0.0044 |    0.1655 |         0.8274 |       0.2036 |    -0.4288 | False             | False             | False     |
| MLP-A - RandomForest  | seed (n=5)   | S3: tek-gorevli vs klasik                 |     -0.0143 |     0.0134 |    -0.0310 |      0.0023 |    0.0755 |         0.3777 |       0.0625 |    -1.0668 | True              | False             | True      |
| MLP-A - RandomForest  | gorev (n=12) | S3: tek-gorevli vs klasik                 |     -0.0143 |     0.0367 |    -0.0377 |      0.0090 |    0.2037 |         0.8274 |       0.4238 |    -0.3901 | False             | False             | False     |
| RandomForest - LogReg | seed (n=5)   | klasik ici                                |      0.0049 |     0.0135 |    -0.0118 |      0.0217 |    0.4599 |         1.0000 |       0.8125 |     0.3653 | False             | False             | False     |
| RandomForest - LogReg | gorev (n=12) | klasik ici                                |      0.0049 |     0.0310 |    -0.0148 |      0.0246 |    0.5922 |         1.0000 |       0.7334 |     0.1593 | False             | False             | False     |
| GNN - MLP-C           | seed (n=5)   | S4: grafik vs en iyi parmak izi           |     -0.0016 |     0.0220 |    -0.0289 |      0.0257 |    0.8788 |         1.0000 |       1.0000 |    -0.0727 | False             | False             | False     |
| GNN - MLP-C           | gorev (n=12) | S4: grafik vs en iyi parmak izi           |     -0.0016 |     0.0192 |    -0.0138 |      0.0106 |    0.7783 |         1.0000 |       0.9097 |    -0.0833 | False             | False             | False     |
| GNN - MLP-B           | seed (n=5)   | S4: grafik vs parmak izi (tanimlayicisiz) |      0.0325 |     0.0183 |     0.0099 |      0.0552 |    0.0164 |         0.1474 |       0.0625 |     1.7808 | True              | False             | True      |
| GNN - MLP-B           | gorev (n=12) | S4: grafik vs parmak izi (tanimlayicisiz) |      0.0325 |     0.0234 |     0.0177 |      0.0474 |    0.0005 |         0.0048 |       0.0024 |     1.3937 | False             | True              | True      |
| GNN - RandomForest    | seed (n=5)   | S4: grafik vs klasik                      |      0.0234 |     0.0144 |     0.0056 |      0.0413 |    0.0219 |         0.1752 |       0.1250 |     1.6295 | False             | False             | False     |
| GNN - RandomForest    | gorev (n=12) | S4: grafik vs klasik                      |      0.0234 |     0.0181 |     0.0119 |      0.0350 |    0.0009 |         0.0074 |       0.0034 |     1.2941 | False             | True              | True      |
| GNN-B - GNN           | seed (n=5)   | S4: GNN'e tanimlayici eklemek             |      0.0212 |     0.0085 |     0.0106 |      0.0317 |    0.0051 |         0.0509 |       0.0625 |     2.4905 | True              | False             | True      |
| GNN-B - GNN           | gorev (n=12) | S4: GNN'e tanimlayici eklemek             |      0.0212 |     0.0223 |     0.0070 |      0.0353 |    0.0071 |         0.0429 |       0.0093 |     0.9510 | False             | True              | True      |
| GNN-B - MLP-C         | seed (n=5)   | S4: en iyi grafik vs en iyi parmak izi    |      0.0196 |     0.0147 |     0.0014 |      0.0378 |    0.0406 |         0.2467 |       0.0625 |     1.3340 | True              | False             | True      |
| GNN-B - MLP-C         | gorev (n=12) | S4: en iyi grafik vs en iyi parmak izi    |      0.0196 |     0.0124 |     0.0117 |      0.0275 |    0.0002 |         0.0022 |       0.0010 |     1.5753 | False             | True              | True      |
| GNN-B - RandomForest  | seed (n=5)   | S4: en iyi grafik vs klasik               |      0.0446 |     0.0097 |     0.0326 |      0.0566 |    0.0005 |         0.0060 |       0.0625 |     4.6033 | True              | True              | False     |
| GNN-B - RandomForest  | gorev (n=12) | S4: en iyi grafik vs klasik               |      0.0446 |     0.0315 |     0.0246 |      0.0646 |    0.0005 |         0.0047 |       0.0024 |     1.4156 | False             | True              | True      |


### scaffold test — pr_auc: eslenmis testler

| karsilastirma         | duzey        | soru                                      |   mean_diff |   std_diff |   ci95_low |   ci95_high |   p_ttest |   p_ttest_holm |   p_wilcoxon |   cohen_dz | proposal_kurali   | anlamli_holm_05   | celiski   |
|:----------------------|:-------------|:------------------------------------------|------------:|-----------:|-----------:|------------:|----------:|---------------:|-------------:|-----------:|:------------------|:------------------|:----------|
| MLP-B - MLP-A         | seed (n=5)   | S1: paylasim yardim ediyor mu?            |     -0.0150 |     0.0182 |    -0.0375 |      0.0076 |    0.1397 |         0.4706 |       0.1875 |    -0.8227 | False             | False             | False     |
| MLP-B - MLP-A         | gorev (n=12) | S1: paylasim yardim ediyor mu?            |     -0.0150 |     0.0303 |    -0.0342 |      0.0043 |    0.1152 |         0.3456 |       0.0923 |    -0.4938 | False             | False             | False     |
| MLP-C - MLP-B         | seed (n=5)   | S2: tanimlayicilar ekliyor mu?            |     -0.0013 |     0.0294 |    -0.0377 |      0.0352 |    0.9280 |         1.0000 |       0.8125 |    -0.0430 | False             | False             | False     |
| MLP-C - MLP-B         | gorev (n=12) | S2: tanimlayicilar ekliyor mu?            |     -0.0013 |     0.0291 |    -0.0197 |      0.0172 |    0.8832 |         1.0000 |       0.8501 |    -0.0434 | False             | False             | False     |
| MLP-C - RandomForest  | seed (n=5)   | S3: en iyi ANN vs klasik                  |     -0.0459 |     0.0228 |    -0.0742 |     -0.0176 |    0.0108 |         0.0973 |       0.0625 |    -2.0131 | True              | False             | True      |
| MLP-C - RandomForest  | gorev (n=12) | S3: en iyi ANN vs klasik                  |     -0.0459 |     0.0450 |    -0.0745 |     -0.0173 |    0.0047 |         0.0356 |       0.0024 |    -1.0185 | False             | True              | True      |
| MLP-B - RandomForest  | seed (n=5)   | S3: cok-gorevli vs klasik                 |     -0.0446 |     0.0180 |    -0.0669 |     -0.0223 |    0.0051 |         0.0566 |       0.0625 |    -2.4840 | True              | False             | True      |
| MLP-B - RandomForest  | gorev (n=12) | S3: cok-gorevli vs klasik                 |     -0.0446 |     0.0372 |    -0.0682 |     -0.0210 |    0.0016 |         0.0160 |       0.0005 |    -1.1997 | True              | True              | False     |
| MLP-A - RandomForest  | seed (n=5)   | S3: tek-gorevli vs klasik                 |     -0.0296 |     0.0084 |    -0.0401 |     -0.0192 |    0.0014 |         0.0168 |       0.0625 |    -3.5239 | True              | True              | False     |
| MLP-A - RandomForest  | gorev (n=12) | S3: tek-gorevli vs klasik                 |     -0.0296 |     0.0263 |    -0.0463 |     -0.0130 |    0.0024 |         0.0219 |       0.0024 |    -1.1284 | False             | True              | True      |
| RandomForest - LogReg | seed (n=5)   | klasik ici                                |      0.0271 |     0.0111 |     0.0133 |      0.0408 |    0.0054 |         0.0566 |       0.0625 |     2.4470 | True              | False             | True      |
| RandomForest - LogReg | gorev (n=12) | klasik ici                                |      0.0271 |     0.0263 |     0.0103 |      0.0438 |    0.0044 |         0.0356 |       0.0122 |     1.0286 | False             | True              | True      |
| GNN - MLP-C           | seed (n=5)   | S4: grafik vs en iyi parmak izi           |      0.0512 |     0.0322 |     0.0113 |      0.0912 |    0.0236 |         0.1688 |       0.0625 |     1.5911 | True              | False             | True      |
| GNN - MLP-C           | gorev (n=12) | S4: grafik vs en iyi parmak izi           |      0.0512 |     0.0353 |     0.0288 |      0.0737 |    0.0004 |         0.0042 |       0.0015 |     1.4520 | False             | True              | True      |
| GNN - MLP-B           | seed (n=5)   | S4: grafik vs parmak izi (tanimlayicisiz) |      0.0500 |     0.0303 |     0.0123 |      0.0876 |    0.0211 |         0.1688 |       0.0625 |     1.6482 | True              | False             | True      |
| GNN - MLP-B           | gorev (n=12) | S4: grafik vs parmak izi (tanimlayicisiz) |      0.0500 |     0.0321 |     0.0296 |      0.0704 |    0.0002 |         0.0026 |       0.0005 |     1.5586 | True              | True              | False     |
| GNN - RandomForest    | seed (n=5)   | S4: grafik vs klasik                      |      0.0054 |     0.0167 |    -0.0153 |      0.0261 |    0.5102 |         1.0000 |       0.6250 |     0.3229 | False             | False             | False     |
| GNN - RandomForest    | gorev (n=12) | S4: grafik vs klasik                      |      0.0054 |     0.0344 |    -0.0164 |      0.0272 |    0.5983 |         1.0000 |       0.4238 |     0.1566 | False             | False             | False     |
| GNN-B - GNN           | seed (n=5)   | S4: GNN'e tanimlayici eklemek             |     -0.0334 |     0.0317 |    -0.0728 |      0.0060 |    0.0784 |         0.4706 |       0.1875 |    -1.0513 | False             | False             | False     |
| GNN-B - GNN           | gorev (n=12) | S4: GNN'e tanimlayici eklemek             |     -0.0334 |     0.0359 |    -0.0562 |     -0.0106 |    0.0082 |         0.0490 |       0.0049 |    -0.9294 | False             | True              | True      |
| GNN-B - MLP-C         | seed (n=5)   | S4: en iyi grafik vs en iyi parmak izi    |      0.0179 |     0.0174 |    -0.0037 |      0.0394 |    0.0825 |         0.4706 |       0.1250 |     1.0307 | False             | False             | False     |
| GNN-B - MLP-C         | gorev (n=12) | S4: en iyi grafik vs en iyi parmak izi    |      0.0179 |     0.0248 |     0.0021 |      0.0337 |    0.0298 |         0.1492 |       0.0269 |     0.7199 | False             | False             | False     |
| GNN-B - RandomForest  | seed (n=5)   | S4: en iyi grafik vs klasik               |     -0.0280 |     0.0306 |    -0.0660 |      0.0100 |    0.1102 |         0.4706 |       0.1875 |    -0.9149 | False             | False             | False     |
| GNN-B - RandomForest  | gorev (n=12) | S4: en iyi grafik vs klasik               |     -0.0280 |     0.0451 |    -0.0566 |      0.0007 |    0.0548 |         0.2191 |       0.1099 |    -0.6203 | False             | False             | False     |


### Iki olcutun ayristigi durumlar (scaffold)

| metric   | duzey        | karsilastirma         |   mean_diff |   std_diff |   p_ttest_holm | proposal_kurali   | anlamli_holm_05   |
|:---------|:-------------|:----------------------|------------:|-----------:|---------------:|:------------------|:------------------|
| roc_auc  | seed (n=5)   | MLP-C - RandomForest  |      0.0250 |     0.0179 |         0.2467 | True              | False             |
| roc_auc  | gorev (n=12) | MLP-C - RandomForest  |      0.0250 |     0.0231 |         0.0221 | False             | True              |
| roc_auc  | seed (n=5)   | MLP-A - RandomForest  |     -0.0143 |     0.0134 |         0.3777 | True              | False             |
| roc_auc  | seed (n=5)   | GNN - MLP-B           |      0.0325 |     0.0183 |         0.1474 | True              | False             |
| roc_auc  | gorev (n=12) | GNN - MLP-B           |      0.0325 |     0.0234 |         0.0048 | False             | True              |
| roc_auc  | gorev (n=12) | GNN - RandomForest    |      0.0234 |     0.0181 |         0.0074 | False             | True              |
| roc_auc  | seed (n=5)   | GNN-B - GNN           |      0.0212 |     0.0085 |         0.0509 | True              | False             |
| roc_auc  | gorev (n=12) | GNN-B - GNN           |      0.0212 |     0.0223 |         0.0429 | False             | True              |
| roc_auc  | seed (n=5)   | GNN-B - MLP-C         |      0.0196 |     0.0147 |         0.2467 | True              | False             |
| roc_auc  | gorev (n=12) | GNN-B - MLP-C         |      0.0196 |     0.0124 |         0.0022 | False             | True              |
| roc_auc  | gorev (n=12) | GNN-B - RandomForest  |      0.0446 |     0.0315 |         0.0047 | False             | True              |
| pr_auc   | seed (n=5)   | MLP-C - RandomForest  |     -0.0459 |     0.0228 |         0.0973 | True              | False             |
| pr_auc   | gorev (n=12) | MLP-C - RandomForest  |     -0.0459 |     0.0450 |         0.0356 | False             | True              |
| pr_auc   | seed (n=5)   | MLP-B - RandomForest  |     -0.0446 |     0.0180 |         0.0566 | True              | False             |
| pr_auc   | gorev (n=12) | MLP-A - RandomForest  |     -0.0296 |     0.0263 |         0.0219 | False             | True              |
| pr_auc   | seed (n=5)   | RandomForest - LogReg |      0.0271 |     0.0111 |         0.0566 | True              | False             |
| pr_auc   | gorev (n=12) | RandomForest - LogReg |      0.0271 |     0.0263 |         0.0356 | False             | True              |
| pr_auc   | seed (n=5)   | GNN - MLP-C           |      0.0512 |     0.0322 |         0.1688 | True              | False             |
| pr_auc   | gorev (n=12) | GNN - MLP-C           |      0.0512 |     0.0353 |         0.0042 | False             | True              |
| pr_auc   | seed (n=5)   | GNN - MLP-B           |      0.0500 |     0.0303 |         0.1688 | True              | False             |
| pr_auc   | gorev (n=12) | GNN-B - GNN           |     -0.0334 |     0.0359 |         0.0490 | False             | True              |
