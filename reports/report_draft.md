# Tox21 Üzerinde Çok-Görevli Sinir Ağlarıyla Kimyasal Toksisite Tahmini

**Single-Task vs. Multi-Task Learning under Scaffold-Based Evaluation**

Ankara Üniversitesi — COM4573 Yapay Sinir Ağları — Dönem Projesi Raporu (taslak)

---

> # ⚠️ BU BELGE GEÇERSİZDİR — ESKİ TURA AİTTİR
>
> **Güncel rapor: [`reports/paper/index.html`](paper/index.html)** (tarayıcıda açılır).
>
> Bu taslak **5 tohumlu, yalnızca Morgan parmak izli, 6 modelli** eski tura aittir.
> Güncel çalışma 10 tohum, 4 temsil ve 12 model kolu içerir. Aradaki farklar
> yalnızca sayısal değil: **iki sonucun yönü değişmiştir** ve bu taslaktaki
> bazı cümleler artık savunulamaz. Örneğin bu belgenin "metrik çelişkisi
> çözülmemiştir" ifadesi güncel raporda çözülmüştür.
>
> Taslak, çalışmanın nasıl ilerlediğinin kaydı olarak bırakılmıştır.
> **Sonuç olarak alıntılanmamalıdır.**

---

> Aşağıdaki (eski) rapordaki her sayı `results/` altındaki CSV/JSON dosyalarından üretilmiştir.
> Üretim komutları: `run_feasibility.py` → `run_tuning.py` → `run_tuning_extra.py` →
> `run_all.py` → `make_figures.py` → `error_analysis.py`.
> Toplam hesaplama süresi: **49,5 dakika** (ana deneyler) + ~40 dk hiperparametre
> ayarı, 16 çekirdek CPU, GPU kullanılmadı (`results/runtime.json`).

---

## 1. Problem Tanımı

Kimyasal bileşiklerin toksisitesini deneysel olarak ölçmek pahalı ve yavaştır.
Tox21 girişimi (NIH/NCATS), ~8.000 bileşiği 12 farklı biyolojik tahlilde test
ederek bu alanda açık bir kıyaslama veri seti oluşturmuştur. Amacımız, bir
molekülün yalnızca **yapısından** (SMILES gösterimi) yola çıkarak bu 12
tahlilin her birinde aktif (toksik, 1) olup olmayacağını (0) tahmin etmektir.

Bu problem yapay sinir ağları için uygundur çünkü:

- **Girdi yüksek boyutlu ve seyrektir** (2048-bit ikili parmak izi), doğrusal
  olmayan alt-yapı kombinasyonları önemlidir.
- **12 görev ilişkilidir** — aynı moleküler özellikler birden fazla tahlilde
  toksisiteye yol açabilir. Bu, ağırlık paylaşan **çok-görevli öğrenme** için
  doğal bir zemindir ve projenin ana araştırma sorusudur.
- **Etiketler eksiktir** (%17,1): her molekül her tahlilde test edilmemiştir.
  Bu, kayıp fonksiyonunda maskeleme gerektirir — klasik modellerin doğal olarak
  ele alamadığı, ağların ise kolayca ele aldığı bir durum.

**Araştırma soruları:**

1. Ağırlık paylaşan çok-görevli bir ağ (MLP-B), her göreve ayrı ağ eğitmekten
   (MLP-A) daha iyi midir?
2. Bu modeller, aynı girdi ve aynı bölme ile klasik ML modellerini (Random
   Forest, Logistic Regression) geçer mi?
3. Sonuçlar, kimyasal olarak gerçekçi **scaffold tabanlı** bir değerlendirme
   altında da geçerli midir — yoksa rastgele bölmenin yarattığı iyimserlik mi?

---

## 2. Veri ve Ön İşleme

### 2.1 Veri kaynağı

- **Dosya:** `data/tox21.csv.gz`, 7.831 satır, 12 tahlil sütunu + `smiles` + `mol_id`
- **Kaynak:** <https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz>
  (MoleculeNet / DeepChem dağıtımı; orijinal veri Tox21 Data Challenge 2014, NIH/NCATS)
- **Girdi:** SMILES dizisi → 2048-bit Morgan parmak izi (radius 2, ECFP4 muadili)
- **Hedef:** 12 ikili etiket (0/1), bir kısmı eksik (NaN)

### 2.2 Temizlik adımları (`src/data.py`)

RDKit ile sırayla:

1. SMILES parse et, geçersizleri at
2. En büyük fragmanı tut (tuz ve karşı-iyonları ayıkla)
3. Formal yükleri nötrle (standart SMARTS desen seti)
4. Kanonik SMILES üret
5. Tekrarları birleştir; **bir görevde çelişkili etiketi olan tekrarları tamamen at**
6. Bemis–Murcko scaffold hesapla

| Adım | Sayı |
|---|---|
| Ham satır | 7.831 |
| Parse edilemeyen SMILES (atıldı) | 8 |
| Standardizasyon sonrası | 7.823 |
| Birleştirilen tekrar satırı | 212 |
| Çelişkili etiket nedeniyle atılan molekül | 60 |
| **Temiz veri seti** | **7.551 molekül** |
| Benzersiz Bemis–Murcko scaffold | 2.269 |
| Halkasız molekül (boş scaffold) | 1.695 |
| Etiketli hücre oranı | %82,9 |

Kaynak: `results/feasibility_meta.json`, `results/clean_dataset.csv`

### 2.3 Sınıf dengesizliği

Pozitif oranı görevler arasında **%2,9 (NR-PPAR-gamma) ile %16,1 (SR-ARE)**
arasında değişir (`results/task_stats.csv`). Bu nedenle:

- Ana metrik ROC-AUC'nin yanında **PR-AUC** de raporlanır,
- Sinir ağlarında görev bazında **pozitif sınıf ağırlığı** kullanılır
  (yalnızca train bölümünden hesaplanır, üst sınır bir hiperparametredir),
- Klasik modellerde `class_weight='balanced'` kullanılır.

### 2.4 Sızıntı önleme

Kanonik SMILES tekrarları temizlik aşamasında kaldırıldığı için **hiçbir
protokolde molekül düzeyinde sızıntı yoktur**. 10 çalıştırmanın tamamında
train∩test ortak kanonik SMILES sayısı **0**'dır (`results/leakage_checks.csv`).
Ölçekleme istatistikleri (MLP-C tanımlayıcıları) ve sınıf ağırlıkları yalnızca
train bölümünden hesaplanır.

---

## 3. Modeller ve Eğitim Ayarları

Altı model, **aynı bölmeler ve aynı girdiler** üzerinde karşılaştırılmıştır.

| Model | Tür | Mimari | Çıkış | Kayıp |
|---|---|---|---|---|
| Majority | taban çizgi | — | train pozitif oranı (sabit) | — |
| Logistic Regression | klasik | doğrusal, L2 | sigmoid | log-loss |
| Random Forest | klasik | 500 ağaç | oy oranı | Gini |
| **MLP-A** | ANN, tek-görev | 2048 → 512 → 128 → **1** (görev başına ayrı ağ) | sigmoid | BCE |
| **MLP-B** | ANN, çok-görev | 2048 → 1024 → 512 → **12** (ortak gövde) | 12 × sigmoid | **maskeli** BCE + pozitif ağırlık |
| **MLP-C** | ANN, çok-görev | MLP-B + 6 standardize RDKit tanımlayıcısı (girdi 2054) | 12 × sigmoid | aynı |
| **GNN** | ANN, çok-görev, **grafik** | 4 katmanlı GIN (hidden 128) + mean&max pooling → 12 | 12 × sigmoid | aynı |
| **GNN-B** | ANN, çok-görev, grafik | GNN + 6 standardize RDKit tanımlayıcısı (pooling sonrası) | 12 × sigmoid | aynı |

**Aktivasyon:** gizli katmanlarda ReLU, çıkışta sigmoid. Sayısal kararlılık için
sigmoid kayıp fonksiyonunun içinde uygulanır (`BCEWithLogitsLoss`).

**MLP-C tanımlayıcıları:** MolWt, MolLogP, TPSA, RingCount, NumHDonors,
NumHAcceptors — train ortalaması/standart sapması ile z-skorlanır.

**Maskeli kayıp (projenin teknik çekirdeği):** Eksik etiketler kayba hiç
katılmaz; gradyan yalnızca gözlenmiş etiketlerden akar. Normalizasyon maskedeki
geçerli etiket sayısına göre yapılır (`src/models.py: masked_bce_with_logits`).

**Ortak eğitim ayarları:** Adam (lr 1e-3), batch 128, en fazla 200 epoch,
**ortalama validation ROC-AUC**'ye göre early stopping (patience 25). Early
stopping kararının 12 görevin ortalaması üzerinden verilmesi, az pozitifli
görevlerin gürültüsünü seyreltir. (GNN'ler daha yavaş eğitildiği için kendi
bütçelerini kullanır: en fazla 120 epoch, patience 20.)

### 3.1 Graph Neural Network: farklı olan nedir?

MLP-A/B/C ile GNN arasındaki fark **mimari değil, temsildir.** Görev kurulumu
(ortak gövde + 12 sigmoid çıkış), kayıp (maskeli BCE + pozitif sınıf ağırlığı),
optimizasyon ve early stopping ölçütü birebir aynı tutulmuştur; böylece ölçülen
fark yalnızca **molekülün nasıl temsil edildiğinden** gelir.

**Parmak izi temsilinin kaybettiği bilgi.** Morgan parmak izi, molekülün her
atomu çevresinde yarıçap 2'ye kadar olan alt-yapıları toplar, bunları hash'leyip
2048-bitlik sabit bir vektörde işaretler. Bu işlem geri döndürülemez: hangi
alt-yapının nerede olduğu, alt-yapıların birbirine nasıl bağlandığı ve 2
bağdan uzak etkileşimler kaybolur. Ayrıca farklı alt-yapılar aynı bite
düşebilir (hash çakışması).

**Grafik temsili.** GNN'de molekül doğrudan bir grafiktir: düğüm = atom,
kenar = bağ. Kullanılan özellikler:

- *Atom (42 boyut):* atom numarası, derece, formal yük, hibritleşme, bağlı
  hidrojen sayısı, aromatiklik, halkada olup olmama
- *Bağ (7 boyut):* bağ tipi (tek/çift/üçlü/aromatik), konjugasyon, halkada olma

Model her katmanda her atomun komşularından mesaj toplar; 4 katman sonunda her
atom 4 bağ uzaklığındaki çevresini "görmüş" olur. Sonra `global mean pooling` ve
`global max pooling` birleştirilerek molekül düzeyinde temsil elde edilir
(ortalama genel eğilimi, maksimum ise "şu alt-yapı bu molekülde var mı"
bilgisini taşır). **Temsil elle tasarlanmaz, öğrenilir.**

**Neden GIN, GCN değil?** Xu ve ark. (2019), mesajları **toplayarak** (sum)
biriktiren GIN'in Weisfeiler–Lehman grafik izomorfizm testi kadar ayırt edici
olduğunu; **ortalama alan** (mean) GCN'in ise bazı farklı yapıları ayırt
edemediğini gösterir. Örneğin bir atomun 2 mi 4 mü aynı tip komşusu olduğu
bilgisi GCN'de kaybolur. Toksisitede belirleyici olan tam da alt-yapı
kimliğidir ("structural alert": nitro grubu, kondanse aromatik halkalar,
epoksit vb.) — yani Morgan parmak izinin kodladığı bilgi türü. GCN seçmek,
yerini almaya çalıştığımız temsile karşı kıyası baştan dezavantajlı
başlatırdı. Bağ özelliklerini kullanabilmek için GIN'in kenar özellikli
varyantı GINEConv kullanılmıştır (Hu ve ark., 2020).

Her katman: `GINEConv → BatchNorm → ReLU → Dropout`. BatchNorm, molekül
boyutları çok değiştiği için (ortalama 18, en fazla 132 atom) eğitimi
kararlı tutar.

**Parametre sayısı bakımından GNN çok daha küçüktür:** 343K, MLP-B'nin 2,63
milyonuna ve MLP-A'nın (12 ayrı ağ toplamı) 13,4 milyonuna karşı. Bu, §3.3'te
anlatılan aşırı öğrenme sorununun GNN'de neden çok daha hafif olduğunu da
açıklar: seçilen weight decay 1e-4'tür, MLP-B'nin 3e-3'ünün otuzda biri.

### 3.2 Hiperparametre seçimi

Hiperparametreler **yalnızca validation setiyle** (scaffold protokolü, seed 0)
seçilmiştir; test seti ayar sürecinde hiç okunmamıştır. Tüm tarama kayıtları
`results/tuning_*.csv` dosyalarındadır.

| Model | Taranan aralık | Seçilen | Validation ROC-AUC |
|---|---|---|---|
| MLP-A | dropout {0,3; 0,5} × wd {1e-3 … 1e-1} | dropout 0,5; wd 3e-2 | 0,750 |
| MLP-B | dropout {0,3; 0,5} × wd {1e-3 … 1e-2} × pos_weight_cap {10; 50} | dropout 0,5; wd 3e-3; cap 10 | 0,747 |
| MLP-C | aynı | dropout 0,5; wd 3e-3; cap 10 | **0,785** |
| Random Forest | max_features {sqrt, log2, 0,1; 0,3} | 0,1 | 0,746 |
| Logistic Regression | C {1e-4 … 10} | 0,01 | 0,736 |
| GNN | katman {3,4,5} × hidden {64 … 256} × dropout {0,3; 0,5} × wd {1e-5 … 1e-3} | 4 katman, hidden 128, dropout 0,3, wd 1e-4 | **0,794** |
| GNN-B | aynı mimari × dropout {0,3; 0,5} × wd {1e-4; 1e-3} | 4 katman, hidden 128, dropout 0,3, wd 1e-3 | **0,798** |

GNN araması iki aşamalı yapılmıştır (CPU bütçesi): önce mimari, sonra sabit
mimari üzerinde düzenlileştirme (`results/tuning_gnn.csv`).

**Metodolojik not:** İlk turda MLP-A'nın en iyi weight decay'i (1e-2) ve
LogReg'in en iyi C'si (0,01) taranan aralığın **kenarında** kaldı. Kenarda kalan
bir optimum, aralığın yetersiz olabileceği anlamına gelir; bu yüzden
`run_tuning_extra.py` ile aralık genişletildi. MLP-A için wd 3e-2 daha iyi
çıktı (0,743 → 0,750), 1e-1 ise daha kötü; LogReg için C 0,01 en iyi kaldı.
Böylece her iki optimum da artık aralığın **içindedir**.

Aynı durum GNN'de de yaşandı: ilk turda en iyi mimari hem genişlik hem derinlik
boyutunda gridin üst ucundaydı (hidden 128, 4 katman).
`run_gnn_tuning_extra.py` ile hidden 192/256 ve 5 katman denendi; **hepsi daha
kötü** çıktı (0,774–0,784 vs 0,794), yani 128×4 gerçek bir iç optimumdur.
Daha büyük modellerin kötüleşmesi, 6.040 molekülle eğitimde kapasite artışının
aşırı öğrenmeye dönüştüğünü gösterir.

### 3.3 Aşama 0'da tespit edilen ve düzeltilen sorun

İlk denemede MLP'ler klasik modellerin belirgin altında kaldı (MLP-A 0,649;
MLP-B 0,672 vs RF 0,737). Teşhis: **ağır aşırı öğrenme**. MLP-B'de train kaybı
1,16 → 0,05'e düşerken validation kaybı 1,40 → 10,0'a çıkıyor, validation
ROC-AUC epoch 0'da zirve yapıyordu — yani early stopping ilk epoch'u seçiyordu.
6.040 örnekle ~2,6 milyon parametreli bir ağ için beklenen bir durumdur.

Çözüm, validation seti üzerinde **weight decay (L2)** eklemek oldu. Ayar
sonrası scaffold test ROC-AUC: MLP-A 0,649 → **0,721**, MLP-B 0,672 → **0,726**.
Bu, "ANN kötü çalışıyor" sonucunun aslında bir **düzenlileştirme eksikliği**
olduğunu gösterir ve raporun en önemli metodolojik dersidir.

---

## 4. Deney Tasarımı

### 4.1 Bölme stratejileri

- **Ana protokol — scaffold split (80/10/10):** Bemis–Murcko iskeletine göre
  gruplama. Bir scaffold'un tüm molekülleri aynı bölümde kalır; test
  scaffold'ları eğitimde hiç görülmez. Bu, "yeni bir kimyasal seriye genelleme"
  senaryosunu taklit eder. Scaffold split'i DeepChem kullanmadan, RDKit ile
  kendimiz yazdık (`src/splits.py`).
- **İkincil protokol — random split (80/10/10):** molekül düzeyinde rastgele.
  Yalnızca iyimserlik açığını ölçmek için.

Her ikisi de **5 seed** (0–4) ile tekrarlanmış, sonuçlar mean ± std verilmiştir.
Tüm bölmeler `splits/split_<protokol>_seed<seed>.csv` olarak kaydedilmiştir.

### 4.2 Sızıntı doğrulaması (`results/leakage_checks.csv`)

| Protokol | train∩test ortak SMILES | train∩test ortak scaffold |
|---|---|---|
| scaffold (5 seed) | 0 | **0** |
| random (5 seed) | 0 | 165 – 193 |

Scaffold split gerçekten scaffold'ları ayırmaktadır.

### 4.3 Metrikler

- **ROC-AUC** (ana metrik) ve **PR-AUC**, görev bazında ve 12 görev ortalaması
- **F1 / precision / recall**: eşik **yalnızca validation** setinde F1'i
  maksimize edecek şekilde seçilir, değiştirilmeden teste uygulanır
- Seçili görevler için ROC/PR eğrileri ve confusion matrix

### 4.4 Anlamlılık ölçütü

Seed'ler arası std'den küçük farklar **anlamlı sayılmamıştır.** Model çiftleri
için seed bazında **eşlenmiş fark** hesaplanmış, hem ortalama farkın std'yi
aşması hem de farkın 5 seed'in tamamında aynı yönde olması aranmıştır.

---

## 5. Sonuçlar

### 5.1 Ana karşılaştırma tablosu

Test seti, 12 görev ortalaması, 5 seed mean ± std
(`results/summary_by_model.csv`, `results/table_main_comparison.csv`):

| Model | ROC-AUC (scaffold) | ROC-AUC (random) | PR-AUC (scaffold) | PR-AUC (random) |
|---|---|---|---|---|
| Majority | 0,500 ± 0,000 | 0,500 ± 0,000 | 0,103 ± 0,006 | 0,080 ± 0,002 |
| Logistic Regression | 0,730 ± 0,024 | 0,800 ± 0,023 | 0,332 ± 0,016 | 0,415 ± 0,031 |
| Random Forest | 0,735 ± 0,011 | 0,821 ± 0,011 | 0,359 ± 0,025 | **0,470 ± 0,031** |
| MLP-A (tek-görev) | 0,721 ± 0,023 | 0,799 ± 0,016 | 0,329 ± 0,022 | 0,438 ± 0,033 |
| MLP-B (çok-görev) | 0,726 ± 0,014 | 0,815 ± 0,016 | 0,314 ± 0,012 | 0,419 ± 0,016 |
| MLP-C (çok-görev + tanımlayıcı) | 0,760 ± 0,022 | 0,838 ± 0,018 | 0,313 ± 0,033 | 0,443 ± 0,020 |
| **GNN (grafik)** | 0,759 ± 0,017 | **0,844 ± 0,016** | **0,364 ± 0,032** | 0,454 ± 0,047 |
| **GNN-B (grafik + tanımlayıcı)** | **0,780 ± 0,013** | 0,842 ± 0,013 | 0,331 ± 0,045 | 0,428 ± 0,034 |

Kaynak: `results/combined_summary.csv`, `results/table_main_with_gnn.csv`.
Şekiller: `figures/fig1_per_task_roc_auc_scaffold.png` (görev bazında, GNN'siz),
`figures/fig9_per_task_with_gnn.png` (görev bazında, GNN dahil),
`figures/fig2_optimism_gap.png` (protokol karşılaştırması).

### 5.2 Model çiftleri — eşlenmiş fark (scaffold test ROC-AUC)

| Karşılaştırma | Ortalama fark | std | 5 seed'de aynı yön | **Anlamlı?** |
|---|---|---|---|---|
| MLP-B − MLP-A | +0,005 | 0,019 | Hayır | **Hayır** |
| MLP-C − MLP-B | +0,034 | 0,008 | Evet | **Evet** |
| MLP-C − Random Forest | +0,025 | 0,018 | Evet | **Evet** |
| MLP-B − Random Forest | −0,009 | 0,013 | Hayır | **Hayır** |
| MLP-A − Random Forest | −0,014 | 0,013 | Evet | **Evet (RF lehine)** |
| Random Forest − LogReg | +0,005 | 0,014 | Hayır | **Hayır** |

GNN karşılaştırmaları (`results/gnn_paired_diffs.csv`):

| Karşılaştırma | Metrik | Ortalama fark | std | 5 seed'de aynı yön | **Anlamlı?** |
|---|---|---|---|---|---|
| GNN − MLP-C | ROC-AUC | −0,002 | 0,022 | Hayır | **Hayır** |
| GNN − MLP-B | ROC-AUC | +0,033 | 0,018 | Evet | **Evet** |
| GNN − Random Forest | ROC-AUC | +0,023 | 0,014 | Hayır | **Hayır** |
| GNN-B − GNN | ROC-AUC | +0,021 | 0,009 | Evet | **Evet** |
| GNN-B − MLP-C | ROC-AUC | +0,020 | 0,015 | Evet | **Evet** |
| GNN-B − Random Forest | ROC-AUC | +0,045 | 0,010 | Evet | **Evet** |
| GNN − MLP-C | PR-AUC | **+0,051** | 0,032 | Evet | **Evet** |
| GNN − MLP-B | PR-AUC | +0,050 | 0,030 | Evet | **Evet** |
| GNN − Random Forest | PR-AUC | +0,005 | 0,017 | Hayır | **Hayır** |
| GNN-B − Random Forest | PR-AUC | −0,028 | 0,031 | Hayır | **Hayır** |

### 5.3 Araştırma sorularının yanıtları

**Soru 1 — Çok-görevli öğrenme tek-görevliyi geçer mi? HAYIR (anlamlı değil).**
MLP-B, MLP-A'dan yalnızca **+0,005 ± 0,019** ROC-AUC iyidir; fark seed'ler arası
std'den küçüktür ve 5 seed'in tamamında aynı yönde değildir. **Bu projenin ana
hipotezi doğrulanmamıştır.** Yalnız bir pozitif işaret vardır: çok-görevli
kazanç, görevin pozitif örnek sayısıyla **negatif korelasyonludur**
(Pearson r(log₁₀ n_pozitif, kazanç) = **−0,616**). En az pozitife sahip görev
olan NR-PPAR-gamma'da (179 pozitif) kazanç +0,070 ± 0,068 ile 12 görev içinde
**anlamlı olan tek görevdir**. Yani çok-görevli öğrenme, veri kıtlığı çeken
görevlere yardım etme eğilimindedir, ama bu eğilim 12 görevin yalnızca 1'inde
istatistiksel olarak ayırt edilebilir düzeydedir.
(`figures/fig3_multitask_gain_vs_positives.png`)

**Soru 2 — Sinir ağları klasik modelleri geçer mi? KISMEN.**
- MLP-A, Random Forest'tan **anlamlı şekilde kötüdür** (−0,0155 ± 0,0096,
  10 seed'in 10'unda aynı yönde, p = 0,0007).
- MLP-B ile Random Forest arasında anlamlı fark **yoktur** (−0,0073 ± 0,0129,
  2/10 seed, p = 0,108).
- MLP-C, Random Forest'ı **anlamlı şekilde geçer** (+0,0253 ± 0,0175, 9/10 seed,
  p = 0,0013) ve 12 görevin **10'unda** en iyi modeldir.

> **Düzeltme notu (10 seed).** Bu üç satır ilk olarak 5 seed ile yazılmıştı ve o
> hâliyle ilk madde savunulamazdı: 5 seed'de MLP-A − Random Forest farkı Holm
> düzeltmesi sonrası anlamlı değildi (p_Holm = 0,378), dolayısıyla "anlamlı şekilde
> kötüdür" ifadesi eldeki kanıtın ötesine geçiyordu. Seed sayısı 10'a çıkarıldığında
> fark anlamlı çıkmıştır; yani sonuç doğruymuş ama 5 seed onu göstermeye yetmiyordu.
> Yukarıdaki sayılar `results/seeds10_merged_paired_tests.csv` dosyasındandır.

Yani ağların klasik modelleri geçmesi mimariden değil, **girdi zenginleşmesinden**
gelmektedir: ortak gövdeye 6 fizikokimyasal tanımlayıcı eklemek, çok-görevli
öğrenmenin kendisinden çok daha büyük bir kazanç sağlamıştır
(+0,034 vs +0,005).

**Önemli çekince — ROC-AUC ve PR-AUC aynı şeyi söylemiyor.** MLP-C ROC-AUC'de
0,760 ile öndedir ama **PR-AUC'de 0,313 ile en kötü güçlü modeldir**;
PR-AUC'de Random Forest açık ara önde gider (0,359). Dengesiz veride PR-AUC
pozitif sınıfın tahmin kalitesine daha duyarlı olduğundan, **"MLP-C en iyi
modeldir" demek metriğe bağlıdır.** Pozitif bileşikleri önceliklendirmek
(tarama senaryosu) amaçlanıyorsa parmak izi modelleri arasında Random Forest
hâlâ tercih edilmelidir. Bu çelişkiyi raporda gizlemiyoruz — ve aşağıda
görüleceği gibi, çelişkiyi çözen model GNN olmuştur.

**Soru 3 — Scaffold değerlendirme ne kadar fark yaratıyor? ÇOK.**
Tüm modellerde random split, scaffold split'ten anlamlı şekilde iyimserdir
(10 seed, `results/seeds10_merged_summary.csv`):

| Model | scaffold | random | açık | Anlamlı? |
|---|---|---|---|---|
| Logistic Regression | 0,728 | 0,801 | +0,073 | Evet |
| Random Forest | 0,735 | 0,825 | +0,091 | Evet |
| MLP-A-eq | 0,719 | 0,805 | +0,085 | Evet |
| MLP-B | 0,727 | 0,822 | +0,095 | Evet |
| MLP-C | 0,760 | 0,843 | +0,083 | Evet |

**Rastgele bölme, gerçek genelleme performansını 0,07–0,10 ROC-AUC
abartmaktadır.** Bu, modeller arasındaki tüm anlamlı farklardan (en büyüğü
0,045) birkaç kat büyüktür. **Değerlendirme protokolü seçimi, model seçiminden
daha önemlidir** — bu projenin en güçlü pratik sonucudur.

**Soru 4 — Molekülü doğrudan grafik olarak işlemek, parmak izi temsilini geçer
mi? KISMEN — ve en net kazanç ROC-AUC'de değil, PR-AUC'dedir.**

Üç ayrı bulgu, üçü de farklı yönde:

1. **Saf GNN, en iyi parmak izi modelini ROC-AUC'de geçemez.** GNN − MLP-C =
   **−0,002 ± 0,022**; fark seed gürültüsünün çok altında ve yönü seed'ler
   arasında değişiyor. **Anlamlı değil.** GNN − Random Forest = +0,023 ± 0,014
   de 5 seed'in tamamında aynı yönde olmadığı için anlamlı sayılmamıştır.
   Yani "grafiği doğrudan işlemek" tek başına ROC-AUC'de bir sıçrama
   getirmemiştir.

2. **Buna karşılık GNN, PR-AUC'de parmak izi tabanlı sinir ağlarını açıkça
   geçer:** GNN − MLP-C = **+0,051 ± 0,032** (5/5 seed), GNN − MLP-B =
   +0,050 ± 0,030 (5/5 seed). GNN'in PR-AUC'si 0,364 ile **tüm modeller
   arasında en yüksektir** (Random Forest 0,359'un hemen üstünde, ama aradaki
   fark +0,005 ± 0,017 ile anlamlı değildir). **GNN, §5.3'te tarif edilen
   metrik çelişkisini çözen tek modeldir:** ROC-AUC'de MLP-C ile başa baş,
   PR-AUC'de Random Forest ile başa baş. Diğer modellerin her biri bu iki
   metrikten birinde belirgin şekilde geri kalıyordu.

3. **En iyi genel ROC-AUC, GNN'e tanımlayıcı eklenerek elde edilmiştir.**
   GNN-B = **0,780 ± 0,013**, projenin en yüksek scaffold ROC-AUC'si. GNN-B,
   GNN'den (+0,021 ± 0,009), MLP-C'den (+0,020 ± 0,015) ve Random Forest'tan
   (+0,045 ± 0,010) **anlamlı şekilde iyidir** — üçünde de 5/5 seed aynı yönde.
   Ancak GNN-B'nin PR-AUC'si 0,331'e **düşer**; yani tanımlayıcı eklemek
   GNN'de de MLP'deki aynı takası yapar: ROC-AUC kazanır, PR-AUC kaybeder.

**Dikkat çekici bir asimetri:** 6 fizikokimyasal tanımlayıcı eklemek MLP'de
+0,034 ROC-AUC kazandırmıştı (MLP-C − MLP-B); GNN'de ise kazanç +0,021'e
düşüyor ve validation setinde fark neredeyse kayboluyor (0,794 → 0,798).
Bu beklenen bir sonuçtur: GNN zaten molekülün tamamını gördüğü için molekül
ağırlığı, halka sayısı gibi global büyüklükleri kendisi türetebilir; parmak
izi ise bu bilgiyi hiç taşımaz, dolayısıyla elle eklenince büyük fark yaratır.
**Yani tanımlayıcıların MLP'deki büyük katkısı, aslında parmak izi temsilinin
bir eksiğini kapatmaktı.**

### 5.4 Aşırı öğrenme kontrolü

Validation ve test ROC-AUC'leri arasındaki fark (scaffold):
LogReg −0,003, RF +0,003, MLP-C +0,008, MLP-B +0,017, MLP-A +0,019.
Farklar küçüktür; model seçimi sürecinin test setini kirletmediğini gösterir.
Eğitim eğrileri `figures/fig6_training_curves.png`: MLP-B'de train kaybı
düşerken validation kaybı yavaşça yükselir, early stopping epoch 22'yi seçer.
MLP-A ise çoğu görevde çok erken (1–5 epoch) durur — tek görevin az sayıdaki
pozitifi, ağın hızla ezberlemesine yol açar.

---

## 6. Hata Analizi

### 6.1 Yapısal yenilik, performansı doğrudan belirliyor

Her test molekülü için train setindeki en yakın komşuya Tanimoto benzerliği
hesaplandı ve moleküller benzerlik bantlarına ayrıldı. Her bantta görevler
havuzlanarak ROC-AUC hesaplandı (`results/similarity_vs_error.csv`,
`figures/fig7_similarity_vs_error.png`):

| En yakın Tanimoto | n molekül | MLP-C | Random Forest | MLP-B |
|---|---|---|---|---|
| < 0,3 | 154 | **0,717** | 0,601 | 0,647 |
| 0,3 – 0,4 | 208 | 0,676 | 0,672 | 0,674 |
| 0,4 – 0,5 | 158 | 0,760 | 0,746 | 0,720 |
| 0,5 – 0,6 | 111 | 0,799 | 0,816 | 0,769 |
| 0,6 – 0,7 | 76 | 0,825 | 0,786 | 0,793 |
| > 0,7 | 49 | 0,891 | **0,909** | 0,894 |

İki net bulgu:

1. **Performans, eğitim verisine yapısal benzerlikle neredeyse tekdüze artar**
   (0,60–0,72 → 0,89–0,91). Bu, scaffold-random iyimserlik açığının
   **mekanizmasını** açıklar: rastgele bölme test setine yüksek benzerlikli
   moleküller koyar, scaffold bölme koymaz.
2. **MLP-C'nin üstünlüğü en zor bantta yoğunlaşmıştır** (<0,3 benzerlik:
   0,717 vs RF 0,601, +0,12). Parmak izi bitleri yapısal olarak yeni
   moleküllerde işe yaramazken, molekül ağırlığı/LogP/TPSA gibi **global
   fizikokimyasal özellikler transfer olmaya devam eder.** En yakın komşunun
   zaten benzer olduğu bantlarda (>0,5) Random Forest'ın basit benzerlik
   mantığı yeterlidir ve MLP-C'nin avantajı kaybolur.

**Metodolojik uyarı:** Ortalama absolut hata (MAE) ile bakıldığında bu ilişki
**hiç görünmüyordu** (molekül bazında r = −0,00; şekil 7, sağ panel). Çünkü MAE
ayrım gücünü değil **kalibrasyonu** ölçer: pozitif sınıf ağırlığı kullanan
modeller sistematik olarak yüksek olasılık üretir. Bu yüzden ayrım gücünü ayrıca
ölçtük. Yalnızca MAE'ye bakılsaydı yanlış bir sonuca varılırdı.

### 6.1.1 GNN'in avantajı nerede yoğunlaşıyor? (MLP-C'den farklı bir yerde)

Aynı analiz GNN için de yapıldı, bu kez **5 seed üzerinde**
(`results/gnn_similarity_bands_allseeds.csv`,
`figures/fig12_similarity_bands_allseeds.png`):

| En yakın Tanimoto | ~n | Random Forest | MLP-C | GNN | GNN-B |
|---|---|---|---|---|---|
| < 0,3 | 155 | 0,600 ± 0,019 | **0,693 ± 0,030** | 0,640 ± 0,045 | 0,687 ± 0,025 |
| 0,3 – 0,4 | 209 | 0,692 ± 0,016 | 0,720 ± 0,029 | 0,734 ± 0,013 | **0,762 ± 0,025** |
| 0,4 – 0,5 | 157 | 0,720 ± 0,027 | 0,761 ± 0,048 | 0,785 ± 0,040 | **0,797 ± 0,043** |
| 0,5 – 0,6 | 115 | 0,799 ± 0,024 | 0,808 ± 0,008 | 0,821 ± 0,014 | **0,833 ± 0,014** |
| 0,6 – 0,7 | 70 | **0,846 ± 0,037** | 0,839 ± 0,017 | 0,815 ± 0,028 | 0,831 ± 0,039 |
| > 0,7 | 48 | 0,868 ± 0,039 | **0,894 ± 0,033** | 0,832 ± 0,056 | 0,825 ± 0,053 |

Bant bazında eşlenmiş farklar (`results/gnn_band_paired_diffs.csv`) net bir
örüntü gösteriyor:

- **Orta benzerlik bantlarında GNN-B, MLP-C'yi anlamlı şekilde geçer:**
  0,3–0,4 bandında +0,042 ± 0,020 (5/5 seed), 0,4–0,5 bandında +0,036 ± 0,024
  (5/5 seed).
- **En zor bantta (<0,3) fark yoktur:** GNN-B − MLP-C = −0,005 ± 0,035,
  anlamlı değil. İkisi de ~0,69 ile Random Forest'ın 0,60'ının belirgin
  üstündedir (GNN-B − RF = +0,087 ± 0,015, 5/5 seed).
- **En benzer bantta (>0,7) GNN-B, MLP-C'den anlamlı şekilde KÖTÜDÜR:**
  −0,069 ± 0,036 (5/5 seed); Random Forest'tan da kötüdür (−0,043 ± 0,020).

**Yorum:** MLP-C'nin üstünlüğü yapısal olarak *yeni* moleküllerde yoğunlaşıyordu
(§6.1). GNN'de durum farklıdır: kazanç **orta benzerlik bölgesinde**dir ve
eğitim verisine çok benzeyen moleküllerde GNN aslında geri kalır. Mantıklı bir
açıklaması var: test molekülü eğitimdeki bir moleküle %70'ten fazla benziyorsa,
problem fiilen bir "en yakın komşu" problemine dönüşür ve parmak izi
benzerliği bu işi doğrudan yapar; öğrenilmiş bir temsilin burada ekleyeceği bir
şey yoktur, üstelik 48 molekülde ezberleme riski taşır.

**Dürüstlük notu:** Bu analizin ilk sürümünü tek seed (seed 0) ile yapmıştık ve
GNN'in en zor bantta 0,570 ile Random Forest'ın bile altında kaldığı sonucunu
vermişti. 5 seed'e genişletince bu değer 0,640 ± 0,045'e yerleşti — yani ilk
sonuç **gürültüydü**. En zor bantta yalnızca ~155 molekül bulunduğundan tek
seed sonuçları bu analizde güvenilir değildir; raporda yalnızca 5 seed'li
değerler kullanılmıştır.

### 6.1.2 Maliyet: kazanç buna değer mi?

`results/model_cost.csv`, `figures/fig11_cost_vs_benefit.png`:

| Model | Parametre | Ort. eğitim süresi (çalışma başına) | Scaffold test ROC-AUC |
|---|---|---|---|
| Logistic Regression | — | **0,6 sn** | 0,730 |
| Random Forest | — | 90 sn | 0,735 |
| MLP-A | 13.378.572 | 116 sn | 0,721 |
| MLP-B | 2.629.132 | 43 sn | 0,726 |
| MLP-C | 2.635.276 | **37 sn** | 0,760 |
| GNN | **343.184** | 142 sn | 0,759 |
| GNN-B | **344.720** | 130 sn | 0,780 |

GNN, MLP-B'den **8 kat**, MLP-A'dan **39 kat** daha az parametreyle çalışır —
ama eğitimi MLP-C'den **~3,5 kat yavaştır** (grafik üzerinde mesaj geçirme,
yoğun matris çarpımından daha az verimli paralelleşir).

**Değer mi?** Koşullu:
- **ROC-AUC hedefse evet, ama mütevazı:** GNN-B, MLP-C'ye göre +0,020 ROC-AUC
  için ~3,5 kat eğitim süresi ve bir ek bağımlılık (PyTorch Geometric) ister.
  Fark anlamlıdır ama küçüktür.
- **PR-AUC hedefse (tarama senaryosu) saf GNN mantıklıdır:** MLP-C'ye göre
  +0,051 PR-AUC kazandırır ve bu, projedeki en büyük PR-AUC iyileşmesidir.
- **Hızlı bir taban çizgisi isteniyorsa hayır:** Logistic Regression 0,6
  saniyede 0,730'a ulaşıyor — GNN-B'nin 130 saniyesinin yanında, 0,050
  ROC-AUC'lik farkın bedeli 200 kat hesaplama süresidir.

### 6.2 Başarısızlık örnekleri

SR-MMP görevinde MLP-C'nin en güvenli şekilde yanıldığı moleküller incelendi
(`results/worst_errors.csv`, `figures/fig8_misclassified_molecules.png`).
En kötü 50 hatanın **40'ı yanlış pozitif**, 10'u yanlış negatiftir; en kötü 8'in
tamamı yanlış pozitiftir. Üç belirgin hata örüntüsü:

1. **Siklodekstrinler** (en kötü 3 hata, p = 1,00, gerçek = 0): büyük şeker
   makrosiklleri. Parmak izi, tekrar eden glikoz alt-yapılarıyla dolar; model
   bu yoğun bit örüntüsünü toksisite sinyali sanır. Oysa siklodekstrinler
   farmasötik yardımcı madde olarak kullanılan, biyolojik olarak inert
   bileşiklerdir.
2. **Polisiklik aromatikler** (ör. perilen, p = 0,99, gerçek = 0): kondanse
   aromatik halkalar eğitim verisinde güçlü bir toksisite uyarısıdır
   ("structural alert"), ancak bu belirli bileşik SR-MMP tahlilinde inaktiftir.
   Model, alt-yapı varlığını mekanizmayla karıştırır.
3. **Naftilamin türevleri** (p = 0,97–0,98, gerçek = 0): benzer bir uyarı-tabanlı
   yanılgı.

Yanlış pozitiflerin baskın olması **beklenen ve açıklanabilir** bir sonuçtur:
pozitif sınıf ağırlığı (cap 10) modeli kasıtlı olarak pozitif tahmine
yönlendirir ve F1-optimal eşik validation setinde düşük seçilir. Bu, tarama
senaryosunda istenen davranıştır (yanlış negatif, yanlış pozitiften pahalıdır),
ama raporlanan precision değerlerinin düşüklüğünü açıklar.

Confusion matrisler: `figures/fig5_confusion_matrices.png`;
ROC/PR eğrileri: `figures/fig4_roc_pr_curves.png`.

---

## 7. Sınırlamalar

1. **Çok-görevli kazanç bu kurulumda gösterilememiştir.** MLP-B ≈ MLP-A. Bunun
   mimariden mi, veri ölçeğinden mi (7.551 molekül, derin öğrenme için küçüktür),
   yoksa hiperparametre bütçesinden mi kaynaklandığını ayırt edemiyoruz.
   DeepTox (Mayr ve ark., 2016) çok daha geniş tanımlayıcı kümesi ve çok daha
   büyük hiperparametre araması ile çok-görevli kazanç bildirmiştir.
2. **Metrik çelişkisi çözülmemiştir.** MLP-C ROC-AUC'de, Random Forest
   PR-AUC'de kazanır. Hangisinin "daha iyi" olduğu kullanım senaryosuna bağlıdır.
3. **Az pozitifli görevlerde belirsizlik yüksektir.** Scaffold test setinde
   pozitif sayısı 24 (NR-AR-LBD) ile 116 (SR-ARE) arasındadır; az pozitifli
   görevlerde seed'ler arası std 0,06'ya kadar çıkar.
4. **Scaffold split'in yapısal bir özelliği:** büyük scaffold aileleri (en
   büyüğü 1.695 molekülle halkasız grup) %80 kotasını doldurduğundan, test seti
   neredeyse tamamen **tekil** scaffold'lardan oluşur. Bu, protokolü
   literatürdeki uygulamayla tutarlı ama özellikle zorlu kılar.
5. **Hiperparametre araması küçüktür** (CPU bütçesi gereği) ve yalnızca seed 0 /
   scaffold protokolü üzerinde yapılmıştır; random protokolü için ayrı ayar
   yapılmamıştır.
6. **Tek bir parmak izi türü** (Morgan r=2, 2048 bit) denenmiştir; bit sayısı ve
   yarıçap taranmamıştır.
7. **Model kalibrasyonu değerlendirilmemiştir.** Sınıf ağırlıkları olasılıkları
   bozmaktadır; olasılık yorumu gerekiyorsa kalibrasyon (ör. Platt scaling)
   gerekir.
8. **GNN araması iki aşamalı ve dardır.** Mimari ile düzenlileştirme ayrı ayrı
   arandı (CPU bütçesi); birlikte aranmadığı için etkileşimler kaçırılmış
   olabilir. Öğrenme oranı GNN için ayrıca taranmamış, MLP'lerle aynı (1e-3)
   bırakılmıştır.
9. **Yalnızca tek bir GNN ailesi denenmiştir** (GIN/GINEConv). GCN, GAT,
   AttentiveFP, D-MPNN gibi alternatifler ve özellikle **ön eğitim**
   (Hu ve ark., 2020) kapsam dışıdır. Literatürdeki en güçlü GNN sonuçları
   genellikle büyük moleküler veri kümelerinde ön eğitimden gelir; burada
   model sıfırdan 6.040 molekülle eğitilmiştir.
10. **GNN'in validation–test açığı diğer modellerden büyüktür.** GNN scaffold
    validation'da 0,794, testte 0,759 (açık 0,035); MLP-C'de bu açık 0,008'dir.
    Model seçimi tek bir bölme (seed 0) üzerinde yapıldığından, GNN'in
    hiperparametre seçimi validation setine bir miktar fazla uyarlanmış
    olabilir.
11. **Atom/bağ özellik kümesi elle seçilmiştir** ve stereokimya (R/S, E/Z)
    ile 3B konformasyon bilgisi içermez; bu bilgiler bazı reseptör
    etkileşimleri için belirleyici olabilir.

---

## 8. Sonuç

Tox21 veri setinde 12 toksisite tahlili için, aynı bölmeler ve aynı girdilerle
**sekiz model** karşılaştırdık: üç parmak izi tabanlı sinir ağı, iki grafik
sinir ağı, iki klasik model ve bir taban çizgisi. Dürüst özet:

1. **Çok-görevli öğrenmenin tek-görevli öğrenmeye üstünlüğü gösterilememiştir**
   (+0,005 ± 0,019 ROC-AUC, anlamlı değil). Kazanç yalnızca en az veriye sahip
   görevde (NR-PPAR-gamma) anlamlıdır ve kazanç ile pozitif örnek sayısı
   arasında beklenen yönde bir korelasyon (r = −0,62) vardır.
2. **En iyi ROC-AUC, grafik sinir ağına fizikokimyasal tanımlayıcı eklenerek
   elde edilmiştir** (GNN-B, **0,780 ± 0,013**). GNN-B, MLP-C'den
   (+0,020 ± 0,015) ve Random Forest'tan (+0,045 ± 0,010) anlamlı şekilde
   iyidir; her iki karşılaştırmada da 5 seed'in tamamı aynı yöndedir.
3. **Ancak "grafik temsili parmak izini geçer" demek fazla iddialı olur.**
   Saf GNN, en iyi parmak izi modeli MLP-C ile ROC-AUC'de **başa baştır**
   (−0,002 ± 0,022, anlamlı değil). GNN'in asıl üstünlüğü PR-AUC'dedir:
   MLP-C'ye göre +0,051 ± 0,032 (5/5 seed) ile **tüm modeller arasında en
   yüksek PR-AUC**'ye (0,364) ulaşır. GNN, ROC-AUC ve PR-AUC'de aynı anda
   üst sırada olan **tek modeldir** — diğerlerinin her biri bu iki metrikten
   birinde geri kalıyordu.
4. **Tanımlayıcıların katkısı, temsile bağlıdır.** Aynı 6 tanımlayıcı MLP'ye
   +0,034, GNN'e yalnızca +0,021 ROC-AUC katar. Çünkü GNN molekülün tamamını
   gördüğü için global büyüklükleri zaten türetebilir; parmak izi ise bu
   bilgiyi hiç taşımaz. **MLP-C'deki büyük kazanç, aslında parmak izi
   temsilinin bir eksiğinin kapatılmasıydı.**
5. **GNN'in avantajı, MLP-C'ninkinden farklı bir yerdedir.** MLP-C yapısal
   olarak *yeni* moleküllerde öne çıkarken, GNN-B'nin kazancı **orta benzerlik
   bölgesinde** yoğunlaşır (Tanimoto 0,3–0,5: +0,04) ve eğitim verisine çok
   benzeyen moleküllerde (>0,7) GNN-B, MLP-C'den anlamlı şekilde **geri
   kalır** (−0,069 ± 0,036). Çok benzer moleküllerde problem bir "en yakın
   komşu" problemine dönüşür ve parmak izi benzerliği bu işi doğrudan yapar.
6. **Düzenlileştirme belirleyicidir.** Weight decay olmadan MLP'ler klasik
   modellerin çok altında kalıyordu (0,649 → 0,721); "ANN bu problemde
   çalışmıyor" sonucu aslında bir ayar hatasıydı. GNN'de bu baskı çok daha
   hafiftir (343K vs 2,6M parametre) ve seçilen weight decay otuzda birdir.
7. **Değerlendirme protokolü, model seçiminden hâlâ daha önemlidir.** Rastgele
   bölme performansı 0,07–0,09 ROC-AUC abartmaktadır — sekiz model arasındaki
   en büyük anlamlı farkın (GNN-B − RF, 0,045) iki katı.
8. **Performans, eğitim verisine yapısal benzerlikle belirlenir** (ROC-AUC
   ~0,60–0,69 → ~0,83–0,89). Bu ilişki, test edilen tüm model aileleri için
   geçerlidir ve iyimserlik açığının mekanizmasını açıklar.

**Kazanç maliyete değer mi?** Koşullu. GNN-B, 8 kat daha az parametreyle en
yüksek ROC-AUC'yi verir ama eğitimi MLP-C'den ~3,5 kat uzun sürer ve ek bir
bağımlılık (PyTorch Geometric) getirir. +0,020 ROC-AUC için bu bedel ödenebilir
ama çarpıcı değildir. Buna karşılık, pozitif bileşikleri önceliklendirmenin
amaç olduğu bir tarama senaryosunda saf GNN'in +0,051 PR-AUC kazancı daha
anlamlıdır.

Pratik öneri: Tox21 benzeri bir problemde (a) önce düzgün bir scaffold tabanlı
değerlendirme kurmak, (b) güçlü bir Random Forest/Logistic Regression taban
çizgisi tutmak, (c) girdi temsilini zenginleştirmek — ve ancak bundan sonra
grafik sinir ağlarına geçmek daha yüksek getirilidir. Bu veri ölçeğinde
(7.551 molekül) GNN'in getirisi gerçek ama mütevazıdır; literatürde bildirilen
büyük GNN kazançları tipik olarak **ön eğitimden** gelmektedir ve bu çalışmanın
kapsamı dışındadır.

---

## 9. Referanslar

1. Wu, Z., Ramsundar, B., Feinberg, E. N., Gomes, J., Geniesse, C., Pappu, A. S.,
   Leswing, K., Pande, V. (2018). *MoleculeNet: A Benchmark for Molecular Machine
   Learning.* Chemical Science, 9(2), 513–530.
2. Mayr, A., Klambauer, G., Unterthiner, T., Hochreiter, S. (2016). *DeepTox:
   Toxicity Prediction using Deep Learning.* Frontiers in Environmental Science, 3, 80.
3. Tox21 Data Challenge 2014, NIH/NCATS. <https://tripod.nih.gov/tox21/challenge/>
4. Bemis, G. W., Murcko, M. A. (1996). *The Properties of Known Drugs. 1.
   Molecular Frameworks.* Journal of Medicinal Chemistry, 39(15), 2887–2893.
5. Rogers, D., Hahn, M. (2010). *Extended-Connectivity Fingerprints.* Journal of
   Chemical Information and Modeling, 50(5), 742–754.
6. Xu, K., Hu, W., Leskovec, J., Jegelka, S. (2019). *How Powerful are Graph
   Neural Networks?* ICLR 2019. (GIN mimarisi)
7. Hu, W., Liu, B., Gomes, J., Zitnik, M., Liang, P., Pande, V., Leskovec, J.
   (2020). *Strategies for Pre-training Graph Neural Networks.* ICLR 2020.
   (GINEConv — kenar özellikli GIN; Tox21 üzerinde GNN kıyasları)
8. Kipf, T. N., Welling, M. (2017). *Semi-Supervised Classification with Graph
   Convolutional Networks.* ICLR 2017. (GCN — karşılaştırma için)
9. Fey, M., Lenssen, J. E. (2019). *Fast Graph Representation Learning with
   PyTorch Geometric.* ICLR 2019 Workshop. (sürüm 2.8.1)
10. RDKit: Open-source cheminformatics. <https://www.rdkit.org> (sürüm 2026.9.1)
11. Pedregosa, F. ve ark. (2011). *Scikit-learn: Machine Learning in Python.*
    JMLR, 12, 2825–2830. (sürüm 1.7.2)
12. Paszke, A. ve ark. (2019). *PyTorch: An Imperative Style, High-Performance
    Deep Learning Library.* NeurIPS 32. (sürüm 2.7.1)
13. McKinney, W. (2010). *Data Structures for Statistical Computing in Python.*
    SciPy Proceedings. (pandas 2.3.1)
14. Harris, C. R. ve ark. (2020). *Array Programming with NumPy.* Nature, 585,
    357–362. (sürüm 2.4.4)
15. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment.* Computing in
    Science & Engineering, 9(3), 90–95. (sürüm 3.10.3)
