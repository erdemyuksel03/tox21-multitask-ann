# Tox21 üzerinde Çok-Görevli Sinir Ağlarıyla Kimyasal Toksisite Tahmini

**Single-Task vs. Multi-Task Learning under Scaffold-Based Evaluation**

Ankara Üniversitesi — COM4573 Yapay Sinir Ağları — Dönem Projesi

> **Önemli sınır.** Bu modeller **laboratuvar tahlili sonuçlarını** tahmin eder.
> Pozitif bir tahmin, bir bileşiğin insanda ya da çevrede zararlı olduğunu
> göstermez; negatif bir tahmin ise güvenlik kanıtı değildir. Çıktılar, deneysel
> test için **önceliklendirme** amacıyla okunmalıdır.

---

## İçindekiler

- [Problem](#problem)
- [Ana bulgular](#ana-bulgular)
- [Veri](#veri)
- [Kurulum](#kurulum)
- [Çalıştırma sırası](#çalıştırma-sırası)
- [Klasör yapısı](#klasör-yapısı)
- [Modeller](#modeller)
- [Değerlendirme protokolü](#değerlendirme-protokolü)
- [Tekrarlanabilirlik](#tekrarlanabilirlik)
- [Bilinen sınırlamalar](#bilinen-sınırlamalar)
- [İleriye dönük iyileştirmeler](#ileriye-dönük-iyileştirmeler)
- [Referanslar](#referanslar)

---

## Problem

Tox21 veri setindeki moleküllerin (SMILES gösterimi) **12 ayrı toksisite
tahlilindeki** sonucunu tahmin etmek. Etiketlerin bir kısmı eksik ve her tahlil
ağır biçimde dengesiz. Bu, **12 görevli, eksik etiketli, dengesiz bir
çok-etiketli ikili sınıflandırma** problemidir.

Ana soru: **Görevler arasında ağırlık paylaşan çok-görevli bir ağ, her göreve
ayrı ağ eğitmekten daha iyi midir — ve bu kazanç kimyasal olarak gerçekçi
(scaffold tabanlı) bir değerlendirme altında da geçerli midir?**

## Ana bulgular

Aşağıdaki değerler **iskelet (scaffold) bölmesinde, test setinde, 10 tohumun
ortalaması ± standart sapma** olarak ROC-AUC'dir. Tüm sayılar
`results/seeds10_merged_summary.csv` dosyasından üretilmiştir.

| Model | Temsil | ROC-AUC | PR-AUC |
|---|---|---|---|
| Lojistik regresyon | Morgan-2048 | 0,728 ± 0,017 | 0,333 ± 0,016 |
| Rastgele orman | Morgan-2048 | 0,735 ± 0,008 | 0,365 ± 0,020 |
| MLP-A-eq (tek-görevli) | Morgan-2048 | 0,719 ± 0,016 | 0,332 ± 0,019 |
| MLP-B (çok-görevli) | Morgan-2048 | 0,727 ± 0,013 | 0,313 ± 0,018 |
| MLP-B (çok-görevli) | Morgan + 217 tanım. | 0,773 ± 0,012 | 0,358 ± 0,028 |
| **Rastgele orman** | **Morgan + 217 tanım.** | **0,785 ± 0,014** | **0,419 ± 0,032** |
| GNN-B (GIN + tanımlayıcı) | moleküler grafik | 0,780 ± 0,013 | 0,331 |
| **Topluluk** (6 model, sıra ort.) | — | **0,806 ± 0,019** | **0,433** |

Üç sonuç:

1. **Paylaşımın faydası koşulludur, koşul da bölme protokolüdür.** Rastgele
   bölmede görev paylaşımı dört temsilin dördünde de ROC-AUC'yi artırır
   (+0,013…+0,018). İskelet bölmesinde bu kazanç **kaybolur**. Yani cevap "evet"
   ya da "hayır" değil, "neye genellediğine bağlı"dır.
2. **Temsil seçimi, model seçiminden daha önemlidir.** 217 RDKit tanımlayıcısı,
   2048 bitlik Morgan parmak izini **on kat daha az özellikle** (217'ye karşı
   2048) ve iskelet bölmesinde +0,042…+0,045 ROC-AUC farkla geçer; on tohumun
   onunda ve her model ailesinde. Bu, projede ölçülen en büyük tek kazançtır.
   Karşılaştırma için: aynı bölmede paylaşım etkisi +0,006 dolayındadır ve
   anlamlı değildir.
3. **En iyi tek model bir sinir ağı değildir.** Rastgele orman, ROC-AUC'de
   çok-görevli ağla fiilen eşittir ama PR-AUC'de onu dört karşılaştırmanın
   dördünde de, on tohumun onunda da geçer. Bu bir sinir ağı dersi projesi için
   rahatsız edici ama dürüst bir sonuçtur ve raporda nedeni tartışılmıştır.

Ayrıca: **iyimserlik açığı 0,071** — rastgele bölme, gerçek genelleme başarısını
yaklaşık onda bir abartmaktadır.

> **Dürüstlük notu.** Bu çalışmanın ilk turu 5 tohumluydu. On tohuma çıkarıldığında
> **iki sonucun yönü değişti** ve bir iddia geri çekildi. Bunlar sessizce
> güncellenmemiş, raporda düzeltme olarak işaretlenmiştir. Ayrıca tohumların
> bağımsız olmadığı sonradan ölçülmüş ve eşli testler buna göre düzeltilmiştir
> (bkz. [Bilinen sınırlamalar](#bilinen-sınırlamalar)).

Tam rapor: **[`reports/paper/index.html`](reports/paper/index.html)** — tarayıcıda
açılır, sunucu gerekmez, dışarıdan hiçbir kaynak çekmez.

## Veri

- **Kaynak:** <https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz>
  (MoleculeNet / DeepChem dağıtımı; orijinal veri: Tox21 Data Challenge 2014, NIH/NCATS)
- **Dosya:** `data/tox21.csv.gz` — **depoya dahil değildir**, aşağıdaki komutla indirilir
- 7.831 molekül, 12 tahlil sütunu + `smiles` + `mol_id`
- Temizlik sonrası **7.551 molekül**, 2.269 Bemis–Murcko iskeleti, etiketli hücre
  oranı %82,9 (yani etiketlerin %17,1'i eksik)
- Tekilleştirme: 212 yinelenen satır birleştirildi; en az bir tahlilde çelişen
  60 molekül tamamen atıldı. **Tüm temizlik, bölme çizilmeden önce yapılır.**

```bash
mkdir -p data
curl -L -o data/tox21.csv.gz https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz
```

## Kurulum

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/mac: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11/3.12 ile test edildi. **GPU gerekmez**; tüm deneyler CPU'da çalışır.
PyTorch'un CPU tekerleği için:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

## Çalıştırma sırası

Betikler **birbirine bağımlıdır**; sıra önemlidir. Süreler 16 çekirdek CPU
içindir ve `results/*runtime*.json` dosyalarına kaydedilmiştir. Tamamı yaklaşık
**12 saat** CPU zamanıdır.

### Aşama 0 — fizibilite

```bash
python run_feasibility.py                 # ~3 dk
```

### Aşama 1 — hiperparametre ayarı (YALNIZCA validation seti okunur)

```bash
python run_tuning.py                      # ~35 dk
python run_tuning_extra.py                # ~6 dk   grid kenarındaki seçimleri genişletir
python run_tuning_mlpd.py                 # ~8 dk   MLP-D (tek-görevli + tanımlayıcı)
```

Seçilen değerler `src/config.py` içine yazılır. Her değerin yanında, onu seçen
validation AUC'si yorum olarak kayıtlıdır.

### Aşama 2 — ana deneyler

```bash
python run_all.py                         # ~97 dk  6 model x 2 protokol x 5 tohum
python run_more_seeds.py                  # ~104 dk tohum 5-9 + MLP-A-eq
python run_extra_models.py                # ~86 dk  MLP-A-eq, MLP-D
```

### Aşama 3 — öznitelik ve temsil çalışması

```bash
python run_feature_screen.py              # ~25 dk  7 parmak izi türü taraması
python run_feature_tuning.py              # ~40 dk  seçilen temsiller için ayar
python run_feature_full.py                # ~227 dk 4 temsil x 2 protokol x 5 tohum
python run_descriptor_ablation.py         # ~55 dk  217 tanımlayıcı, 8 aile
```

### Aşama 4 — ek deneyler

```bash
python run_lowdata.py                     # ~49 dk  %12,5-100 veri eğrileri
python run_task_groups.py                 # ~39 dk  NR/SR gruplaması + rastgele kontrol
python run_ensemble.py                    # ~4 dk   6 taban model, 4 birleştirici
```

### Aşama 5 — GNN eklentisi (PyTorch Geometric gerektirir)

```bash
python run_gnn_tuning.py                  # ~30 dk  YALNIZCA validation
python run_gnn_tuning_extra.py            # ~15 dk  mimari aralığı genişletme
python run_gnn.py                         # ~92 dk  MEVCUT bölmeleri kullanır
```

### Aşama 6 — çözümleme, tablolar ve şekiller

```bash
python analyze_seeds10.py                 # ~1 dk   5+5 tohumu birleştirir, eşli testler
python analyze_seed_dependence.py         # ~1 dk   tohum örtüşmesi + Nadeau-Bengio
python analyze_feedback.py                # ~2 dk   hocanın F1-F6 maddelerinin kanıtları
python make_figures.py                    # ~1 dk   tablolar + şekil 1-6
python error_analysis.py                  # ~2 dk   şekil 7-8, Tanimoto bantları
python analyze_gnn.py                     # ~3 dk   şekil 9-11
python analyze_bands_multiseed.py         # ~2 dk   şekil 12
```

> **Not.** `make_figures.py`, `error_analysis.py`, `analyze_gnn.py` ve
> `analyze_bands_multiseed.py` hâlâ **5 tohumlu, Morgan-only** turdan üretim
> yapar. `figures/` altındaki 12 PNG bu nedenle güncel manşet sonucu
> **yansıtmaz**; güncel raporun şekilleri HTML'in içinde SVG olarak çizilir.
> Bkz. [İleriye dönük iyileştirmeler](#ileriye-dönük-iyileştirmeler).

Hızlı kontrol için çoğu betik `--seeds 0` kabul eder.

## Klasör yapısı

```
.
├── data/                             ham veri (indirilir, depoya dahil değil)
├── src/
│   ├── data.py                       yükleme + RDKit ön işleme + tekilleştirme + iskelet
│   ├── features.py                   Morgan parmak izi, 6 tanımlayıcı, Tanimoto
│   ├── features_extra.py             7 parmak izi türü, 217 tanımlayıcı, prepare_matrix
│   ├── splits.py                     scaffold & random bölme, sızıntı denetimi
│   ├── models.py                     MLP mimarileri, maskeli BCE, pos_weight, RF/LogReg
│   ├── train.py                      eğitim döngüleri, early stopping
│   ├── evaluate.py                   ROC-AUC, PR-AUC, eşik seçimi, F1/P/R
│   ├── graph_data.py                 SMILES → moleküler grafik
│   ├── gnn_model.py                  GIN mimarisi (GINEConv + mean&max pooling)
│   ├── gnn_train.py                  GNN eğitimi + KAYITLI bölmeleri okuma
│   └── config.py                     tohumlar, protokoller, seçilmiş hiperparametreler
├── run_feasibility.py                Aşama 0
├── run_tuning*.py                    Aşama 1 — validation-only ayar (3 betik)
├── run_all.py                        Aşama 2 — ana deneyler
├── run_more_seeds.py                 Aşama 2 — tohum 5-9
├── run_extra_models.py               Aşama 2 — MLP-A-eq, MLP-D
├── run_feature_*.py                  Aşama 3 — öznitelik çalışması (3 betik)
├── run_descriptor_ablation.py        Aşama 3 — 217 tanımlayıcı, 8 aile
├── run_lowdata.py                    Aşama 4 — veri azaltma eğrileri
├── run_task_groups.py                Aşama 4 — görev gruplaması + rastgele kontrol
├── run_ensemble.py                   Aşama 4 — topluluk
├── run_gnn*.py                       Aşama 5 — GNN (3 betik)
├── analyze_seeds10.py                Aşama 6 — 10 tohum birleştirme + eşli testler
├── analyze_seed_dependence.py        Aşama 6 — tohum örtüşmesi, stereo, Nadeau-Bengio
├── analyze_feedback.py               Aşama 6 — F1-F6 kanıt tabloları
├── analyze_gnn.py                    Aşama 6 — GNN birleşik çözümleme
├── analyze_bands_multiseed.py        Aşama 6 — benzerlik bantları
├── make_figures.py                   Aşama 6 — tablolar + şekil 1-6
├── error_analysis.py                 Aşama 6 — hata çözümlemesi
├── notebooks/
│   └── tox21_multitask.ipynb         adım adım gösterim (Colab uyumlu)
├── splits/                           kaydedilmiş bölme dosyaları (10 tohum x 2 protokol)
├── results/
│   ├── README.md                     ★ hangi dosya hangi tura ait — ÖNCE BUNU OKUYUN
│   └── ...                           tüm metrikler (CSV/JSON/NPZ)
├── figures/                          PNG, 300 dpi  (ESKİ TUR — yukarıdaki nota bakın)
├── reports/
│   ├── paper/index.html              ★ GÜNCEL RAPOR
│   ├── seed_dependence.md            tohum bağımlılığı özeti
│   ├── feasibility.md                Aşama 0 raporu
│   ├── tables_feedback.md            F1-F6 kanıt tabloları
│   ├── tables_gnn.md                 GNN tabloları
│   ├── report_draft.md               ⚠️ GEÇERSİZ — eski tur, kayıt olarak bırakıldı
│   └── tables.md                     ⚠️ GEÇERSİZ — eski tur
└── requirements.txt
```

### Depoya dahil edilmeyenler

| Ne | Neden |
|---|---|
| `data/tox21.csv.gz` | Yeniden dağıtmak yerine kaynağından indirilir (komut yukarıda) |
| `results/*.npz` | Ham tahmin matrisleri, toplam ~30 MB; betikler yeniden üretir |
| `.venv/` | Ortam `requirements.txt` ile kurulur |

Raporlardaki **her sayı**, depoda bulunan CSV/JSON dosyalarından üretilebilir.

> ⚠️ `results/` klasöründe üç ayrı küme bir arada durur: güncel 10 tohumlu
> manşet sonuçlar, hâlâ geçerli 5 tohumlu yan deneyler, ve yerini yenisine
> bırakmış eski tur. Dosya adlarından ayırt edilmeleri zordur — bir sayıyı
> kontrol etmeden önce **[`results/README.md`](results/README.md)** dosyasına
> bakın. Eski tur, raporda belgelenen düzeltmelerin kanıt kaydı olduğu için
> silinmemiştir.

## Modeller

| Model | Tür | Mimari / ayar |
|---|---|---|
| Majority | taban çizgi | görev başına train pozitif oranı (sabit tahmin) |
| Logistic Regression | klasik | L2, `class_weight='balanced'`, görev başına ayrı |
| Random Forest | klasik | 500 ağaç, `max_features=0.1`, `class_weight='balanced'`, görev başına ayrı |
| MLP-A | ANN, tek-görev | 2048 → 512 → 128 → 1, ReLU, dropout, sigmoid, BCE — 12 ayrı ağ |
| MLP-B | ANN, çok-görev | 2048 → 1024 → 512 → 12, ReLU, dropout, maskeli BCE + pozitif sınıf ağırlıkları |
| MLP-C | ANN, çok-görev | MLP-B + 6 standardize RDKit tanımlayıcısı |
| MLP-D | ANN, tek-görev | MLP-A + 6 tanımlayıcı — 2×2 tasarımın dördüncü hücresi |
| GNN | ANN, çok-görev, grafik | 4 katmanlı GIN (hidden 128) + mean&max pooling → 12 sigmoid |
| GNN-B | ANN, çok-görev, grafik | GNN + 6 tanımlayıcı (pooling sonrası) |

**MLP-A/B/C/D**, görev paylaşımı ile girdi temsilini ayıran bir **2×2 faktöriyel
tasarım** oluşturur. Dördüncü hücre (MLP-D) olmadan iki etkinin birbiriyle
etkileşip etkileşmediği sorulamaz.

Ortak eğitim: Adam (lr 1e-3), batch 128, en fazla **200 epoch**, ortalama
validation ROC-AUC'ye göre early stopping (**patience 25**). **Tek-görevli ve
çok-görevli kollar aynı eğitim bütçesini alır** (`src/config.py`:
`SINGLETASK_MAX_EPOCHS`, `SINGLETASK_PATIENCE`).

### Eksik etiketler ve dengesizlik

Maskeli BCE:

```
L = Σ (M ⊙ BCE(ŷ, y)) / Σ M
```

Eksik etiketler maskeyle **tam olarak sıfır gradyan** alır; payda, gözlenen
etiket sayısıdır (`batch × 12` değil). Dengesizlik için görev başına
`pos_weight = min(neg/pos, 10)`; bu tavan **12 tahlilin 8'inde devrededir**
(`results/class_imbalance_per_task.csv`).

## Değerlendirme protokolü

- **Ana protokol:** Bemis–Murcko **scaffold split** 80/10/10 — bir iskeletin tüm
  molekülleri aynı bölümde kalır, test iskeletleri train'de hiç görülmez.
- **İkincil protokol:** **random split** 80/10/10 — iyimserlik açığını ölçmek için.
- Her ikisi **10 tohum** (0–9) ile tekrarlanır.
- Hiperparametreler **yalnızca validation** ile seçilir; test seti **sadece final
  değerlendirmede** okunur.
- Ölçekleme, imputasyon, sıfır-varyans filtresi ve sınıf ağırlıkları **yalnızca
  train bölümünden** hesaplanır. Karar eşiği **validation'da** seçilip teste
  **değiştirilmeden** uygulanır.
- Metrikler: görev bazında ve ortalama **ROC-AUC** (ana), **PR-AUC**; validation'da
  F1'i maksimize eden eşikte F1/precision/recall.
- Karşılaştırmalar **eşli** yapılır (aynı bölmeler), iki düzeyde: tohum düzeyi
  (n=10) ve görev düzeyi (n=12). Holm–Bonferroni aile içinde uygulanır.

Eşli tasarımın nedeni ölçülmüştür: bölme zorluğunun tohumlar arası yayılımı
(0,041–0,045 ROC-AUC) karşılaştırılan model farklarından (0,005–0,030)
**büyüktür**. Bağımsız ortalamalar karşılaştırılsaydı sinyal gürültüde kaybolurdu.

## Tekrarlanabilirlik

- Sabit tohumlar: `src/config.py` → `SEEDS`
- Tüm bölmeler `splits/split_<protokol>_seed<tohum>.csv` olarak kayıtlı; her
  betik bunları **yeniden üretmez, okur**
- Kütüphane sürümleri `requirements.txt` içinde sabitlenmiştir
- Sızıntı denetimi her tohum için otomatik: iskelet protokolünde **0 ortak SMILES
  ve 0 ortak iskelet** (`results/seeds10_leakage.csv`)
- Maskeleme tutarlılığı iddia edilmekle kalmaz, **ölçülür**: 240 model × protokol
  × tohum × tahlil kombinasyonunun tamamında metriğin kullandığı örnek sayısı
  maskeyle birebir uyuşur (`results/consistency_masking.csv`)

## Bilinen sınırlamalar

Tam liste raporun X. bölümündedir. Öne çıkanlar:

1. **İlişkili tohumlar.** Eşli testler tohumları bağımsız sayar; bu yanlıştır.
   Ölçüldüğünde iskelet bölmesinde tohum çiftleri test moleküllerinin **%44'ünü**
   paylaşır (rastgele yeniden örneklemenin beklediği %10'un **4,4 katı**); random
   bölmede ise %9,9 ile beklentiye tam oturur. Nadeau–Bengio düzeltmesi
   uygulandığında (standart hatalar ×1,50) tohum düzeyinde anlamlı bulunan **45
   sonuçtan 35'i ayakta kalır, 10'u işaret düzeyine iner**. Üç ana sonuç korunur.
   Düzeltme `analyze_seed_dependence.py` ile üretilir ve iskelet kolu için **hâlâ
   iyimserdir**; alt sınır olarak okunmalıdır.
2. **Stereokimyaya duyarlı tekilleştirme.** 7.551 molekül, stereokimya
   çıkarıldığında 7.426 düz yapıya iner (**125 stereo-ikiz**). Random bölmede 23
   düz yapı hem train'de hem test'te görünür (test setinin ~%3'ü). İskelet
   bölmesi temizdir (0 çakışma). Tautomer standardizasyonu yapılmamıştır.
3. **İskelet bölmesinin yapısı.** Halka içermeyen 1.695 molekül (%22) tek bir
   grup oluşturur ve bölmede bütün olarak hareket eder. Bu etkinin ayrıştırılması
   yapılmamıştır.
4. **Asimetrik tohum sayısı.** Manşet kollar 10 tohumdur; GNN, ablasyon, veri
   azaltma, gruplama ve topluluk kolları **5 tohumda** kalmıştır.
5. **Topluluğun kapsamı.** Taban model kümesi elde bulunanlarla sınırlıdır ve
   kendisi bir arama sonucu değildir; birleştirici için tek bir aile denenmiştir.
6. **Tek veri kümesi.** Tüm bulgular Tox21 üzerindedir; ToxCast, ClinTox, SIDER'a
   aktarılabilirlik test edilmemiştir.

## İleriye dönük iyileştirmeler

Önem sırasına göre. İlk grup **yeniden eğitim gerektirmez**.

### Mevcut çıktılar üzerinde yapılabilecekler

- [ ] **Zenginleştirme faktörü / precision@top-k.** Rapor modeli bir
      *önceliklendirme aracı* olarak savunuyor ama onu hiçbir yerde böyle
      ölçmüyor. "50 bileşik test edecek bütçem var, ne kazanırım?" sorusunun şu
      an sayısal bir cevabı yok. `results/*.npz` üzerinden hesaplanabilir.
- [ ] **Şekillerin 10 tohumlu veriden yeniden üretilmesi.** `figures/` altındaki
      12 PNG hâlâ 5 tohumlu, Morgan-only turdan geliyor ve güncel manşet sonucu
      göstermiyor.
- [ ] **Halkasız molekül ayrıştırması.** İskelet test kümesinde halkasız molekül
      bulunmamasının etkisi, mevcut tahminler üzerinde ölçülebilir.
- [ ] **Olasılık kalibrasyonu** (Platt / isotonic) ve kalibrasyon eğrileri.
- [ ] **Uygulanabilirlik alanı eşikleri** — Tanimoto benzerlik bantları zaten
      hesaplanmış durumda, bunlar bir güven eşiğine çevrilebilir.
- [ ] **Notebook çıktılarının kaydedilmesi.** `notebooks/tox21_multitask.ipynb`
      şu anda çıktısız; okuyucunun her şeyi çalıştırması gerekiyor. Ayrıca hâlâ
      5 tohumlu `summary_by_model.csv` dosyasını okuyor.

### Yeniden eğitim gerektirenler

- [ ] **Focal loss ya da doğrudan PR-AUC vekil amacı.** Raporun kendi
      çözümlemesine göre rastgele ormanın PR-AUC üstünlüğünün en olası nedeni,
      `pos_weight` tavanının 12 tahlilin 8'inde devrede olmasıdır. Bu, projenin
      **en net açık kapısıdır**.
- [ ] **GNN, ablasyon, gruplama ve topluluk kollarının 10 tohuma çıkarılması** —
      manşet kollarla eşit kanıt ağırlığı için.
- [ ] **Halkasız molekülleri dağıtan bir iskelet bölme çeşidi** (sınırlama 3'ün
      doğrudan testi).
- [ ] **Kendi kendine denetimli ön eğitim** (büyük etiketsiz molekül kümelerinde).
- [ ] **Başka veri kümelerine aktarım** — ToxCast, ClinTox, SIDER.

## Referanslar

1. Wu, Z. ve diğerleri (2018). *MoleculeNet: A Benchmark for Molecular Machine
   Learning.* Chemical Science, 9(2), 513–530.
2. Mayr, A., Klambauer, G., Unterthiner, T., Hochreiter, S. (2016). *DeepTox:
   Toxicity Prediction using Deep Learning.* Frontiers in Environmental Science, 3, 80.
3. Tox21 Data Challenge 2014, NIH/NCATS. <https://tripod.nih.gov/tox21/challenge/>
4. Bemis, G. W., Murcko, M. A. (1996). *The Properties of Known Drugs. 1. Molecular
   Frameworks.* Journal of Medicinal Chemistry, 39(15), 2887–2893.
5. Rogers, D., Hahn, M. (2010). *Extended-Connectivity Fingerprints.* Journal of
   Chemical Information and Modeling, 50(5), 742–754.
6. Nadeau, C., Bengio, Y. (2003). *Inference for the Generalization Error.*
   Machine Learning, 52(3), 239–281.
7. Hu, W. ve diğerleri (2020). *Open Graph Benchmark: Datasets for Machine
   Learning on Graphs.* NeurIPS 33.
8. Xu, K., Hu, W., Leskovec, J., Jegelka, S. (2019). *How Powerful are Graph
   Neural Networks?* ICLR.
9. RDKit: Open-source cheminformatics. <https://www.rdkit.org>
10. Pedregosa, F. ve diğerleri (2011). *Scikit-learn: Machine Learning in Python.*
    JMLR, 12, 2825–2830.
11. Paszke, A. ve diğerleri (2019). *PyTorch: An Imperative Style, High-Performance
    Deep Learning Library.* NeurIPS 32.
12. Harris, C. R. ve diğerleri (2020). *Array Programming with NumPy.* Nature, 585, 357–362.

---

## Lisans ve kullanım

Depodaki **kod** [MIT lisansı](LICENSE) ile paylaşılmıştır; ders projesi
kapsamında eğitim amaçlıdır.

Lisans **yalnızca koda** uygulanır. **Tox21 veri kümesi** NIH/NCATS tarafından
kamuya açık olarak dağıtılmaktadır, kendi koşulları geçerlidir ve bu depoda
**yeniden dağıtılmamaktadır** — indirme komutu için [Veri](#veri) bölümüne bakın.
Kaynak: <https://tripod.nih.gov/tox21/challenge/>
