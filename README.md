# Tox21 Multi-Task Toxicity Prediction

Tox21 veri kümesindeki 12 hücresel toksisite tahlilinin sonucunu moleküler
yapıdan tahmin eden çok-görevli sinir ağları; **iskelet (scaffold) tabanlı
değerlendirme** altında tek-görevli ve çok-görevli öğrenmenin karşılaştırması.

Ankara Üniversitesi — COM4573 Yapay Sinir Ağları — Dönem Projesi

> **Kapsam uyarısı.** Modeller **laboratuvar tahlili sonuçlarını** tahmin eder.
> Pozitif bir tahmin, bileşiğin insanda veya çevrede zararlı olduğunu göstermez;
> negatif bir tahmin güvenlik kanıtı değildir. Çıktılar yalnızca deneysel test
> için **önceliklendirme** amacıyla kullanılabilir.

---

## İçindekiler

- [Problem](#problem)
- [Sonuçlar](#sonuçlar)
- [Şekiller](#şekiller)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Depo yapısı](#depo-yapısı)
- [Yöntem](#yöntem)
- [Tekrarlanabilirlik](#tekrarlanabilirlik)
- [Ek çözümlemeler](#ek-çözümlemeler)
- [Sınırlamalar](#sınırlamalar)
- [Yol haritası](#yol-haritası)
- [Referanslar](#referanslar)
- [Lisans](#lisans)

## Problem

Tox21, 7.551 küçük molekül üzerinde ölçülmüş 12 ayrı toksisite tahlilini içerir.
Etiketlerin %17,1'i eksiktir ve pozitif sınıf oranı tahlile göre %2,9 ile %16,1
arasında değişir. Görev, molekülün SMILES gösteriminden 12 tahlil sonucunu da
tahmin etmektir: **12 görevli, eksik etiketli, dengesiz çok-etiketli ikili
sınıflandırma.**

Araştırma sorusu: **Görevler arasında ağırlık paylaşan çok-görevli bir ağ, her
göreve ayrı ağ eğitmekten daha iyi midir — ve bu kazanç kimyasal olarak gerçekçi
bir değerlendirme altında da geçerli midir?**

## Sonuçlar

İskelet bölmesinde, test setinde, ortalama ± standart sapma. **† işaretli iki
satır beş tohumdur**, diğerleri on tohum.

Kaynak: [`results/seeds10_merged_summary.csv`](results/seeds10_merged_summary.csv);
† satırlar [`results/gnn_summary.csv`](results/gnn_summary.csv) ve
[`results/ensemble_summary.csv`](results/ensemble_summary.csv)

| Model | Temsil | ROC-AUC | PR-AUC |
|---|---|---|---|
| Lojistik regresyon | Morgan-2048 | 0,728 ± 0,017 | 0,333 ± 0,016 |
| Rastgele orman | Morgan-2048 | 0,735 ± 0,008 | 0,365 ± 0,020 |
| MLP-A-eq (tek-görevli) | Morgan-2048 | 0,719 ± 0,016 | 0,332 ± 0,019 |
| MLP-B (çok-görevli) | Morgan-2048 | 0,727 ± 0,013 | 0,313 ± 0,018 |
| MLP-B (çok-görevli) | Morgan + 217 tanımlayıcı | 0,773 ± 0,012 | 0,358 ± 0,028 |
| **Rastgele orman** | **Morgan + 217 tanımlayıcı** | **0,785 ± 0,014** | **0,419 ± 0,032** |
| GNN-B (GIN + tanımlayıcı) † | moleküler grafik | 0,780 ± 0,013 | 0,331 ± 0,045 |
| **Topluluk** (6 model, sıra ort.) † | — | **0,806 ± 0,019** | **0,433 ± 0,033** |

![Test başarısı — 10 tohum](guncel%20resimler/s01_ana_karsilastirma.png)

*Mavi noktalar iskelet bölmesini, turuncu halkalar rastgele bölmeyi gösterir;
aradaki gri çizgi iyimserlik açığıdır. Tüm şekiller için aşağıdaki
[Şekiller](#şekiller) bölümüne bakın.*

**Bulgular**

1. **Paylaşımın faydası koşulludur; koşul bölme protokolüdür.** Rastgele bölmede
   görev paylaşımı dört temsilin dördünde de ROC-AUC'yi artırır
   (+0,013…+0,018). İskelet bölmesinde bu kazanç kaybolur (+0,006, anlamsız).
2. **Temsil seçimi model seçiminden daha etkilidir.** 217 RDKit tanımlayıcısı,
   2048 bitlik Morgan parmak izini **on kat daha az özellikle** ve +0,042…+0,045
   ROC-AUC farkla geçer; on tohumun onunda ve her model ailesinde.
3. **En iyi tek model bir sinir ağı değildir.** Rastgele orman ROC-AUC'de
   çok-görevli ağla fiilen eşittir, PR-AUC'de ise dört karşılaştırmanın dördünde
   de onu geçer.
4. **Paylaşım kazancı tahlilin pozitif örnek sayısıyla ters orantılıdır**
   (Spearman ρ = −0,685, p = 0,014): az aktifli tahlillere yardım eder, çok
   aktifli olanlara zarar verir. Ortalama bu iki etkiyi gizler.
5. **Paylaşımın yapısı önemsizdir.** Görevleri kimyasal mekanizmaya (NR/SR) göre
   gruplamak, aynı boyutta rastgele gruplamaktan ayırt edilemez.

**İyimserlik açığı 0,071:** aynı model rastgele bölmede 0,856 alır. Rastgele
bölme, gerçek genelleme başarısını yaklaşık onda bir abartmaktadır.

## Şekiller

`make_figures_v2.py` tarafından 10 tohumlu sonuçlardan üretilir; hepsi
[`guncel resimler/`](guncel%20resimler/) altındadır. Yeniden eğitim gerektirmez.

| Şekil | Ne gösterir |
|---|---|
| [`s01`](guncel%20resimler/s01_ana_karsilastirma.png) | Ana karşılaştırma: 12 model × 2 protokol, ROC ve PR-AUC, %95 güven aralığı |
| [`s02`](guncel%20resimler/s02_paylasim_kazanci_vs_pozitif.png) | Paylaşım kazancı, tahlildeki pozitif sayısına karşı (ρ = −0,685) |
| [`s03`](guncel%20resimler/s03_2x2_faktoriyel.png) | 2×2 tasarım: paylaşım × temsil, ana etkileriyle |
| [`s04`](guncel%20resimler/s04_tahlil_basina_guven_araligi.png) | Tahlil başına ROC/PR-AUC ve bootstrap güven aralıkları |
| [`s05`](guncel%20resimler/s05_taban_oran_normalize_siralama.png) | Taban orana göre normalize edilince tahlil sıralamasının tersine dönüşü |
| [`s06`](guncel%20resimler/s06_tarama_zenginlestirme.png) | Tarama bütçesi eğrisi ve zenginleştirme faktörü |
| [`s07`](guncel%20resimler/s07_kalibrasyon.png) | Olasılık kalibrasyonu; Platt öncesi ve sonrası |
| [`s08`](guncel%20resimler/s08_uygulanabilirlik_alani.png) | Başarının eğitim kümesine Tanimoto benzerliğiyle değişimi |
| [`s09`](guncel%20resimler/s09_maliyet_fayda.png) | Eğitim süresine karşı başarı |

> `figures/` klasöründeki 12 PNG **eski tura** (5 tohum, yalnızca Morgan) aittir,
> güncel manşet sonucu yansıtmaz ve depoya dahil değildir.

## Kurulum

```bash
git clone https://github.com/erdemyuksel03/tox21-multitask-ann.git
cd tox21-multitask-ann

python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/mac: source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11/3.12 ile test edildi. **GPU gerekmez.** PyTorch'un CPU tekerleği için:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Veri

Ham veri depoda **dağıtılmaz**, kaynağından indirilir:

```bash
mkdir -p data
curl -L -o data/tox21.csv.gz https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz
```

Kaynak: MoleculeNet / DeepChem dağıtımı, orijinali Tox21 Data Challenge 2014
(NIH/NCATS). Temizlik sonrası 7.551 molekül ve 2.269 Bemis–Murcko iskeleti kalır.

## Kullanım

Betikler birbirine bağımlıdır; **sıra önemlidir** — aşağıdaki sıra, her betiğin
girdisinin kendisinden önce üretilmesini sağlar.

Süreler 16 çekirdek CPU'da ölçülmüştür ve `results/*runtime*.json` dosyalarından
okunur. Ölçülen toplam **≈ 7 saat**; buna hiperparametre ayarı dahil değildir
(ayar betikleri süre kaydı tutmaz, kabaca +1,5 saat).

24 betiğin 8'i `--seeds` argümanı kabul eder: `run_all`, `run_more_seeds`,
`run_extra_models`, `run_feature_full`, `run_descriptor_ablation`, `run_gnn`,
`run_lowdata`, `run_task_groups`. Diğerlerinde argüman yoktur.

> ⚠️ `run_more_seeds.py --seeds 0` **kullanmayın**: tohum 0'ı `seeds10_*`
> dosyalarına yazar, `analyze_seeds10.py` de onu `per_seed_means.csv` ile
> birleştirir ve aynı tohum iki kez sayılır.

```bash
# 0 — fizibilite
python run_feasibility.py                   #   3 dk

# 1 — hiperparametre ayari (YALNIZCA validation okunur)
python run_tuning.py                        #  ~35 dk  (sure kaydi yok)
python run_tuning_extra.py                  #   ~6 dk
python run_tuning_mlpd.py                   #   ~8 dk

# 2 — ana deneyler
python run_all.py                           #  49 dk
python run_extra_models.py                  #  43 dk   MLP-A-eq, MLP-D

# 3 — oznitelik ve temsil calismasi
#     (run_more_seeds.py, feature_selected_configs.json'a ihtiyac duydugu icin
#      run_feature_tuning.py'den SONRA gelmelidir)
python run_feature_screen.py                #  ~25 dk  (sure kaydi yok)
python run_feature_tuning.py                #  ~40 dk
python run_more_seeds.py                    # 104 dk   tohum 5-9
python run_feature_full.py                  # 116 dk
python run_descriptor_ablation.py           #  ~55 dk  (sure kaydi yok)

# 4 — GNN eklentisi (torch_geometric gerekir)
#     run_ensemble.py GNN tahminlerini taban model olarak kullandigi icin
#     GNN bu asamada, topluluktan ONCE calisir
python run_gnn_tuning.py                    #  ~30 dk  (sure kaydi yok)
python run_gnn_tuning_extra.py              #  ~15 dk
python run_gnn.py                           #  47 dk

# 5 — ek deneyler
python run_lowdata.py                       #  26 dk
python run_task_groups.py                   #  39 dk
python run_ensemble.py                      #   4 dk   6 taban model (GNN dahil)

# 6 — cozumleme ve sekiller
#     analyze_gnn.py, combined_per_task.csv'yi uretir; analyze_feedback.py onu
#     okudugu icin analyze_gnn.py ONCE calismalidir
python analyze_seeds10.py                   #   1 dk   10 tohum birlestirme + esli testler
python analyze_seed_dependence.py           #   1 dk   tohum ortusmesi + Nadeau-Bengio
python make_figures.py                      #   1 dk   -> figures/
python error_analysis.py                    #   2 dk   -> figures/
python analyze_gnn.py                       #   3 dk   -> figures/
python analyze_bands_multiseed.py           #   2 dk   -> figures/
python analyze_feedback.py                  #   2 dk   (analyze_gnn.py'den sonra)

# 7 — ek cozumlemeler (hepsi mevcut ciktilardan, yeniden egitim YOK)
python analyze_sharing_gain.py              #   1 dk   paylasim kazanci + Spearman rho
python analyze_screening.py                 #   2 dk   zenginlestirme faktoru, butce egrisi
python analyze_pertask_uncertainty.py       #   3 dk   tahlil basina bootstrap GA + lift
python analyze_calibration.py               #   2 dk   Brier, ECE, Platt/isotonic
python analyze_acyclic.py                   #   2 dk   halkasiz molekul ayristirmasi
python analyze_rho_robustness.py            #   1 dk   jackknife + bootstrap + kismi korelasyon
python probe_boosting.py                    #   2 dk   HistGradientBoosting sondaji (YALNIZCA validation)
python make_figures_v2.py                   #   1 dk   -> "guncel resimler/"
```

> `make_figures_v2.py`, 10 tohumlu sonuclardan ve yukaridaki ek cozumlemelerden
> dokuz sekil uretir ve bunlari **`guncel resimler/`** klasorune yazar.
> `make_figures.py` ve `figures/` eski turdan kalmadir, oldugu gibi birakilmistir.

Ayar betikleri seçtikleri değerleri ekrana basar; bu değerler `src/config.py`
içine yazılır ve her birinin yanında onu seçen validation AUC'si kayıtlıdır.

## Depo yapısı

```
.
├── src/                              kutuphane kodu
│   ├── data.py                       yukleme, RDKit on isleme, tekillestirme, iskelet
│   ├── features.py                   Morgan parmak izi, 6 tanimlayici, Tanimoto
│   ├── features_extra.py             7 parmak izi turu, 217 tanimlayici, prepare_matrix
│   ├── splits.py                     scaffold & random bolme, sizinti denetimi
│   ├── models.py                     MLP mimarileri, maskeli BCE, pos_weight, RF/LogReg
│   ├── train.py                      egitim donguleri, early stopping
│   ├── evaluate.py                   ROC-AUC, PR-AUC, esik secimi, F1/P/R
│   ├── graph_data.py                 SMILES -> molekuler grafik
│   ├── gnn_model.py                  GIN (GINEConv + mean&max pooling)
│   ├── gnn_train.py                  GNN egitimi + kayitli bolmeleri okuma
│   └── config.py                     tohumlar, protokoller, secilmis hiperparametreler
├── run_*.py                          deney betikleri (asama 0-5)
├── analyze_*.py                      cozumleme betikleri (asama 6)
├── make_figures.py, error_analysis.py
├── notebooks/tox21_multitask.ipynb   adim adim gosterim (Colab uyumlu)
├── splits/                           kaydedilmis bolmeler (10 tohum x 2 protokol)
├── results/                          tum metrikler -- bkz. results/README.md
├── data/                             ham veri (indirilir, depoya dahil degil)
├── requirements.txt
└── LICENSE
```

**Depoya dahil edilmeyenler**

| Ne | Neden |
|---|---|
| `data/tox21.csv.gz` | Yeniden dağıtılmaz; kaynağından indirilir (komut yukarıda) |
| `figures/` | Eski turdan kalma; `make_figures.py` tarafından üretilir. Güncel şekiller `guncel resimler/` altındadır ve depoya dahildir |
| `reports/` | Yazılı rapor depo kapsamı dışındadır |
| `.venv/` | `requirements.txt` ile kurulur |

`results/` klasöründe hangi dosyanın hangi deneye ait olduğu için:
**[`results/README.md`](results/README.md)**

## Yöntem

### Modeller

| Model | Tür | Mimari / ayar |
|---|---|---|
| Majority | taban çizgi | görev başına train pozitif oranı |
| Logistic Regression | klasik | L2, `class_weight='balanced'`, görev başına ayrı |
| Random Forest | klasik | 500 ağaç, `max_features=0.1`, `class_weight='balanced'` |
| MLP-A | ANN, tek-görev | 2048 → 512 → 128 → 1 — 12 ayrı ağ |
| MLP-B | ANN, çok-görev | 2048 → 1024 → 512 → 12, maskeli BCE + pozitif sınıf ağırlığı |
| MLP-C | ANN, çok-görev | MLP-B + 6 standardize RDKit tanımlayıcısı |
| MLP-D | ANN, tek-görev | MLP-A + 6 tanımlayıcı |
| GNN / GNN-B | ANN, çok-görev, grafik | 4 katmanlı GIN (hidden 128) + mean&max pooling |

MLP-A/B/C/D, görev paylaşımı ile girdi temsilini ayıran bir **2×2 faktöriyel
tasarım** oluşturur.

Ortak eğitim: Adam (lr 1e-3), batch 128, en fazla 200 epoch, ortalama validation
ROC-AUC'ye göre early stopping (patience 25). Tek-görevli ve çok-görevli kollar
aynı eğitim bütçesini alır (`src/config.py`: `SINGLETASK_MAX_EPOCHS`,
`SINGLETASK_PATIENCE`).

### Eksik etiketler ve dengesizlik

Maskeli BCE:

```
L = Σ (M ⊙ BCE(ŷ, y)) / Σ M
```

Eksik etiketler maske ile **tam olarak sıfır gradyan** alır; payda, gözlenen
etiket sayısıdır (`batch × 12` değil). Dengesizlik için görev başına
`pos_weight = min(neg/pos, cap)` kullanılır. **Tavan kola göre değişir:**
çok-görevli MLP-B ve MLP-C için `cap = 10`, tek-görevli MLP-A ve MLP-D için
`cap = 50`. Veride en büyük `neg/pos` 39,84 olduğundan tavan çok-görevli kolda
12 tahlilin 8'inde devreye girer, tek-görevli kolda ise **hiç girmez**
([`results/class_imbalance_per_task.csv`](results/class_imbalance_per_task.csv),
`src/config.py`).

### Değerlendirme protokolü

- **Ana protokol:** Bemis–Murcko iskelet bölmesi 80/10/10 — bir iskeletin tüm
  molekülleri aynı bölümde kalır, test iskeletleri eğitimde hiç görülmez.
- **İkincil protokol:** rastgele bölme 80/10/10 — iyimserlik açığını ölçmek için.
- Her ikisi **10 tohum** (0–9) ile tekrarlanır.
- Hiperparametreler **yalnızca validation** ile seçilir; test seti **sadece final
  değerlendirmede** okunur.
- Ölçekleme, imputasyon, sıfır-varyans filtresi ve sınıf ağırlıkları **yalnızca
  eğitim bölümünden** hesaplanır. Karar eşiği **validation'da** seçilip teste
  **değiştirilmeden** uygulanır.
- Metrikler: görev bazında ve ortalama **ROC-AUC** (ana), **PR-AUC**; ayrıca
  validation'da F1'i maksimize eden eşikte F1/precision/recall.
- Karşılaştırmalar **eşli** yapılır (aynı bölmeler), iki düzeyde: tohum düzeyi
  (n=10) ve görev düzeyi (n=12). Holm–Bonferroni aile içinde uygulanır.

Eşli tasarımın gerekçesi ölçülmüştür: bölme zorluğunun tohumlar arası yayılımı
(0,041–0,045 ROC-AUC), karşılaştırılan model farklarından (0,005–0,030)
büyüktür.

## Tekrarlanabilirlik

- Sabit tohumlar: ana deneyler `src/config.py` → `SEEDS = [0,1,2,3,4]`, ek beş
  tohum `run_more_seeds.py` → `NEW_SEEDS = [5,...,9]`. 10 tohumlu sonuçlar
  ikisinin `analyze_seeds10.py` ile birleştirilmesiyle elde edilir.
- Bölmeler tohum verildiğinde **belirlenimcidir**. `run_all.py`,
  `run_more_seeds.py` ve `run_feasibility.py` bölmeleri yeniden üretir ve
  `splits/` altına **yazar**; GNN, öznitelik, veri azaltma, gruplama ve ablasyon
  kolları ise `load_existing_split` ile kaydedilmiş CSV'leri **okur**, böylece
  tam olarak aynı molekülleri görürler
- Kütüphane sürümleri `requirements.txt` içinde sabitlenmiştir
- Sızıntı denetimi her tohum için otomatiktir: iskelet protokolünde **0 ortak
  SMILES ve 0 ortak iskelet**
  ([`results/seeds10_leakage.csv`](results/seeds10_leakage.csv))
- Maskeleme tutarlılığı ölçülmüştür: 240 protokol × tohum × bölüm × tahlil
  hücresinin tamamında, metriğin kullandığı örnek sayısı maskeyle birebir uyuşur
  ([`results/consistency_masking.csv`](results/consistency_masking.csv))

## Sınırlamalar

1. **İlişkili tohumlar.** Tekrarlanan bölmelerin test kümeleri molekül paylaşır:
   iskelet protokolünde tohum çiftleri test moleküllerinin %44'ünü paylaşır
   (rastgele yeniden örneklemenin beklediği %10'un 4,4 katı), rastgele
   protokolde %9,9. Eşli testler bu nedenle Nadeau–Bengio varyans düzeltmesiyle
   birlikte raporlanır (`analyze_seed_dependence.py`); düzeltme iskelet kolu için
   bir alt sınırdır.
2. **Tekilleştirme stereokimyaya duyarlıdır.** Kayıtlar kiralite taşıyan kanonik
   SMILES üzerinden birleştirilir; 7.551 molekül, stereokimya çıkarıldığında
   7.426 düz yapıya iner. Rastgele bölmede 23 düz yapı hem eğitimde hem testte
   görünür. İskelet bölmesi etkilenmez (0 çakışma). Tautomer standardizasyonu
   yapılmamıştır.
3. **İskelet bölmesinin yapısı.** Halka içermeyen 1.695 molekül (%22,4) tek bir
   grup oluşturur ve bölmede bütün olarak eğitim kümesine gider; iskelet test
   kümesinde **hiç halkasız molekül bulunmaz**. Bu etki ölçülmüştür
   (`analyze_acyclic.py`) ve sonuç beklenenin tersidir: halkasız moleküller
   **daha zordur** (rastgele protokolde 0,757'ye karşı 0,855 ROC-AUC, eşli,
   *p* = 0,0036). Dolayısıyla iskelet test kümesi en zor %22'yi dışarıda bırakır
   ve iskelet skoru bu ölçüde **iyimser taraflıdır** — "iskelet bölmesi kötümser
   protokoldür" okumasının tersi yönde. Uyarı: bu alt kümenin pozitif oranı da
   düşüktür (%3,4'e karşı %9,4), yani zorluk ile seyreklik iç içedir. Halkasız
   moleküllerin *iskelet protokolü altındaki* başarısı ölçülememiştir; o tahminler
   hiç üretilmemiştir.
4. **Asimetrik tohum sayısı.** Ana karşılaştırmalar 10 tohumdur; GNN, tanımlayıcı
   ablasyonu, veri azaltma, görev gruplaması ve topluluk kolları 5 tohumdur.
5. **Topluluğun kapsamı.** Taban model kümesi bir arama sonucu değildir ve
   birleştirici için tek bir aile denenmiştir.
6. **Tek veri kümesi.** Tüm bulgular Tox21 üzerindedir; ToxCast, ClinTox veya
   SIDER'a aktarılabilirlik test edilmemiştir.

## Ek çözümlemeler

Aşağıdakiler ana deneylerden sonra, **yeniden eğitim yapılmadan**, kaydedilmiş
tahminler üzerinden hesaplanmıştır.

| Çözümleme | Sonuç | Dosya |
|---|---|---|
| **Tarama başarısı** | En üst %1'de kesinlik %77, rastgeleye göre **10,8 kat** zenginleştirme (iskelet bölmesi). Dar bütçede tek model, geniş bütçede topluluk öndedir | `screening_enrichment.csv`, `screening_budget_curve.csv` |
| **Kalibrasyon** | Sinir ağları aşırı güvenli: çok-görevli MLP ortalama 0,31 olasılık verir, gerçek oran 0,10. Rastgele orman neredeyse kusursuz. Platt düzeltir (ECE 0,21→0,03) ve ROC/PR'ı **tam olarak değiştirmez** (Δ = 0,000). Isotonic zarar verir | `calibration_metrics.csv` |
| **Taban orana göre başarı** | Ham PR-AUC yanıltıcıdır: normalize edilince tahlil sıralaması tersine döner (SR-MMP 1.→10., NR-PPAR-gamma 11.→3.) | `pertask_lift.csv` |
| **Tahlil başına belirsizlik** | Bootstrap %95 GA'ları; PR-AUC aralıkları seyrek tahlillerde çok geniştir | `pertask_bootstrap_ci.csv` |
| **Halkasız moleküller** | Daha zordurlar (0,757'ye karşı 0,855, *p* = 0,0036) ve iskelet test kümesinde hiç yoktur; bkz. sınırlama 3 | `acyclic_decomposition.csv` |
| **ρ sağlamlığı** | ρ = −0,685; 12 jackknife'ın 11'inde *p* < 0,05, bootstrap GA [−0,797; −0,287] sıfırı içermez, `n_labeled` kontrol edilince kısmi ρ = −0,640 | `rho_robustness.csv` |
| **Gradient boosting** | `HistGradientBoostingClassifier`, yalnızca validation, 3 tohum: üç varyant da rastgele ormanın altında (ΔROC −0,016…−0,021). Null sonuç | `boosting_probe.csv` |

## Yol haritası

Yeniden eğitim gerektirmeyenler:

- [ ] `make_figures.py`'ın 10 tohumlu veriye taşınması. Güncel şekiller
      `make_figures_v2.py` ile üretiliyor; eski betik hâlâ 5 tohumlu turdan
      çizdiği için `figures/` klasörü geride kalmış durumda
- [ ] Notebook çıktılarının kaydedilmesi (`notebooks/tox21_multitask.ipynb`
      şu anda çıktısızdır ve eski tek-görevli bütçeyi gösterir)
- [ ] Uygulanabilirlik alanı eşikleri — Tanimoto bantları hesaplıdır
      (`similarity_vs_error.csv`), bir güven eşiğine çevrilmesi kalmıştır

Yeniden eğitim gerektirenler:

- [ ] **Focal loss veya PR-AUC vekil amacı** — sinir ağlarının PR-AUC açığını
      kapatmaya yönelik. **Not:** bu açığın `pos_weight` tavanından kaynaklandığı
      hipotezi veriyle test edilmiş ve **desteklenmemiştir**: tavanın devrede
      olduğu 8 tahlilde RF−MLP-B PR-AUC farkı 0,059, devrede olmadığı 4 tahlilde
      0,063'tür. Dolayısıyla bu madde, nedeni bilinen bir sorunun çözümü değil,
      açık uçlu bir denemedir
- [ ] Yardımcı kolların 10 tohuma çıkarılması (sınırlama 4)
- [ ] Halkasız molekülleri dağıtan bir iskelet bölme çeşidi (sınırlama 3)
- [ ] Kendi kendine denetimli ön eğitim; ToxCast/ClinTox/SIDER'a aktarım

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
7. Hu, W. ve diğerleri (2020). *Open Graph Benchmark.* NeurIPS 33.
8. Xu, K., Hu, W., Leskovec, J., Jegelka, S. (2019). *How Powerful are Graph
   Neural Networks?* ICLR.
9. RDKit: Open-source cheminformatics. <https://www.rdkit.org>
10. Pedregosa, F. ve diğerleri (2011). *Scikit-learn.* JMLR, 12, 2825–2830.
11. Paszke, A. ve diğerleri (2019). *PyTorch.* NeurIPS 32.
12. Harris, C. R. ve diğerleri (2020). *Array Programming with NumPy.* Nature, 585, 357–362.

## Lisans

Kod [MIT lisansı](LICENSE) ile paylaşılmıştır.

Lisans yalnızca koda uygulanır. **Tox21 veri kümesi** NIH/NCATS tarafından
kamuya açık olarak dağıtılmaktadır, kendi koşulları geçerlidir ve bu depoda
yeniden dağıtılmamaktadır.
