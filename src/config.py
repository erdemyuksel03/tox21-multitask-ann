"""Merkezi deney yapilandirmasi.

MLP ve klasik model hiperparametreleri `run_tuning.py` tarafindan SADECE
validation seti (scaffold protokolu, seed 0) kullanilarak secilmistir; secilen
degerler buraya yazilir ve `run_all.py` bunlari kullanir. Test seti yalnizca
final degerlendirmede kullanilir.
"""
from __future__ import annotations

SEEDS = [0, 1, 2, 3, 4]
PROTOCOLS = ["scaffold", "random"]

FP_BITS = 2048
FP_RADIUS = 2

# --- MLP ortak egitim ayarlari ------------------------------------------
LR = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 200
PATIENCE = 25

# --- run_tuning.py + run_tuning_extra.py tarafindan secilen degerler ----
# Secim kayitlari: results/tuning_mlp_a.csv, tuning_mlp_b.csv, tuning_mlp_c.csv,
# tuning_rf.csv, tuning_logreg.csv (hepsi scaffold protokolu, seed 0, SADECE
# validation ROC-AUC). Parantez icindeki degerler secilen validation AUC'leri.
MLP_A = {"hidden": (512, 128), "dropout": 0.5, "weight_decay": 3e-2,    # 0.7497
         "pos_weight_cap": 50.0}
MLP_B = {"hidden": (1024, 512), "dropout": 0.5, "weight_decay": 3e-3,   # 0.7467
         "pos_weight_cap": 10.0}
MLP_C = {"hidden": (1024, 512), "dropout": 0.5, "weight_decay": 3e-3,   # 0.7851
         "pos_weight_cap": 10.0}

# MLP-D: TEK-GOREVLI + tanimlayici. Deney tasarimindaki bos hucreyi doldurur:
#
#                 parmak izi      parmak izi + tanimlayici
#   tek-gorev     MLP-A           MLP-D   <-- eksikti
#   cok-gorev     MLP-B           MLP-C
#
# Neden gerekli: "MLP-C - MLP-B = +0.034" tanimlayici etkisini YALNIZCA cok-gorevli
# kolda olcer. MLP-D olmadan (a) tanimlayici etkisi ile paylasim etkisinin
# ETKILESIMI ayirt edilemez, (b) projenin ana sorusu (paylasim yardim ediyor mu?)
# tek bir temsilde test edilmis olur. MLP-D ile soru iki temsilde sorulur:
#   MLP-B - MLP-A  (parmak izi ustunde paylasim etkisi)
#   MLP-C - MLP-D  (tanimlayici varken paylasim etkisi)
# Secim kaydi: results/tuning_mlp_d.csv (scaffold, seed 0, SADECE validation).
# Grid: dropout {0.3, 0.5} x weight_decay {3e-3, 1e-2, 3e-2}, cap 50 sabit.
# Secilen degerler MLP-A ile AYNI cikti (dropout 0.5, wd 3e-2) -- yani tanimlayici
# eklenmesi tek-gorevli kolda uygun duzenlileştirmeyi degistirmiyor. Ikinci sira
# (wd 1e-2) yalnizca 0.0003 geride, yani wd secimi bu aralikta duyarsiz.
MLP_D = {"hidden": (512, 128), "dropout": 0.5, "weight_decay": 3e-2,    # 0.7856
         "pos_weight_cap": 50.0}

# MLP-A ve MLP-B'nin egitim butcesi esitlendi. Onceki durumda MLP-A 150 epoch /
# patience 20, MLP-B 200 / 25 kullaniyordu; yani projenin ANA karsilastirmasinda
# hipotezin test edildigi taraf elle verilmis daha kucuk bir butceye sahipti.
# Artik tek-gorevli modeller de MAX_EPOCHS/PATIENCE kullanir.
SINGLETASK_MAX_EPOCHS = MAX_EPOCHS
SINGLETASK_PATIENCE = PATIENCE

RF = {"n_estimators": 500, "max_features": 0.1}                          # 0.7455
LOGREG = {"C": 0.01}                                                     # 0.7359

# --- GNN (run_gnn_tuning.py tarafindan secilir; kayit: results/tuning_gnn.csv) ---
# GNN egitimi MLP'lerden yavas oldugu icin kendi epoch/patience butcesi var.
GNN_MAX_EPOCHS = 120
GNN_PATIENCE = 20

# Secim kaydi: results/tuning_gnn.csv (scaffold, seed 0, SADECE validation).
# Mimari optimumu araligin ICINDE: hidden 64/192/256 ve 5 katman daha kotu.
GNN = {"hidden": 128, "n_layers": 4, "dropout": 0.3, "weight_decay": 1e-4}    # 0.7941
GNN_B = {"hidden": 128, "n_layers": 4, "dropout": 0.3, "weight_decay": 1e-3}  # 0.7981

# Hata analizi ve egri grafikleri icin referans kosullar
FOCUS_PROTOCOL = "scaffold"
FOCUS_SEED = 0
# Sekillerde ayrintili incelenecek gorevler (biri yuksek, biri dusuk pozitif sayili)
FOCUS_TASKS = ["SR-MMP", "NR-PPAR-gamma"]
