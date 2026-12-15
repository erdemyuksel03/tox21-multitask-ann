# Aşama 0 — Fizibilite Raporu

**Proje:** Multi-Task Neural Networks for Chemical Toxicity Prediction on Tox21
**Tarih:** 2026-10-18
**Çalıştırma:** `python run_feasibility.py` (1 seed, seed=0), toplam süre **2.9 dakika** (16 çekirdek CPU, GPU yok)

Bu rapordaki tüm sayılar `results/feasibility_*.csv` ve `results/feasibility_meta.json`
dosyalarından gelmektedir.

---

## 1. Veri yapısı ve temizlik

Veri kaynağı: `data/tox21.csv.gz` (MoleculeNet / DeepChem dağıtımı, 7.831 satır).
Dosya yerel olarak mevcuttu; indirme gerekmedi. Sentetik veri üretilmedi.

| Adım | Sayı |
|---|---|
| Ham satır | 7.831 |
| RDKit ile parse edilemeyen SMILES (atıldı) | 8 |
| Standardizasyon sonrası | 7.823 |
| Kanonik SMILES tekrarı olup birleştirilen fazla satır | 212 |
| Çelişkili etiketli tekrar (tamamen atıldı) | 60 molekül |
| **Temiz veri setindeki molekül** | **7.551** |
| Benzersiz Bemis–Murcko scaffold | 2.269 |
| Halkasız molekül (boş scaffold) | 1.695 |

Ön işleme adımları: SMILES parse → en büyük fragman (tuz/karşı-iyon ayıklama) →
yük nötrleme → kanonik SMILES → tekrar birleştirme/çelişki atma → 2048-bit Morgan
parmak izi (radius 2) → Bemis–Murcko scaffold.

Etiket matrisi 7.551 × 12. Etiketli hücre oranı **%82,9**; yani etiketlerin %17,1'i
eksik ve maskeleme zorunlu.

### Görev başına etiket dağılımı

| Görev | Etiketli | Pozitif | Pozitif oranı | Eksik oranı |
|---|---|---|---|---|
| NR-AR | 6.992 | 299 | 4,3% | 7,4% |
| NR-AR-LBD | 6.508 | 233 | 3,6% | 13,8% |
| NR-AhR | 6.302 | 750 | 11,9% | 16,5% |
| NR-Aromatase | 5.580 | 279 | 5,0% | 26,1% |
| NR-ER | 5.972 | 763 | 12,8% | 20,9% |
| NR-ER-LBD | 6.706 | 339 | 5,1% | 11,2% |
| NR-PPAR-gamma | 6.217 | 179 | 2,9% | 17,7% |
| SR-ARE | 5.625 | 904 | 16,1% | 25,5% |
| SR-ATAD5 | 6.812 | 260 | 3,8% | 9,8% |
| SR-HSE | 6.238 | 359 | 5,8% | 17,4% |
| SR-MMP | 5.600 | 889 | 15,9% | 25,8% |
| SR-p53 | 6.530 | 414 | 6,3% | 13,5% |

Veri **güçlü şekilde dengesiz**: pozitif oranı %2,9 ile %16,1 arasında. Bu nedenle
ana metrik olarak ROC-AUC yanında PR-AUC da raporlanacak ve sınıf ağırlıkları
kullanılacaktır.

---

## 2. Sızıntı kontrolü

`results/feasibility_leakage.csv`:

| Protokol | train / valid / test | Aynı kanonik SMILES (train∩test) | Aynı scaffold (train∩test) |
|---|---|---|---|
| scaffold | 6.040 / 755 / 756 | **0** | **0** |
| random | 6.041 / 755 / 755 | **0** | 165 |

- Kanonik SMILES tekrarları temizlik aşamasında kaldırıldığı için **hiçbir protokolde
  molekül düzeyinde sızıntı yok.**
- Scaffold split gerçekten scaffold'ları ayırıyor: train, validation ve test arasında
  **sıfır** scaffold ortüşmesi var.
- Random split'te train ve test 165 scaffold paylaşıyor. Bu beklenen ve istenen
  durumdur; iki protokol arasındaki fark "iyimserlik açığını" ölçmemizi sağlayacak.

### Dikkat edilmesi gereken bir yapısal özellik

Scaffold split'te train 758, test 756 benzersiz scaffold içeriyor — yani **test
setindeki her molekül kendi başına bir scaffold ailesi**, train ise birkaç büyük
aile (en büyüğü 1.695 molekülle halkasız grup) tarafından domine ediliyor. Bu,
scaffold split'in doğal sonucudur (büyük gruplar %80 kotasını doldurur) ama şu
anlama gelir: scaffold protokolü, "eğitimde hiç benzeri görülmemiş tekil
iskeletler" üzerinde test etmektedir. Bu zorlu ama kimyasal olarak gerçekçi bir
senaryodur; raporda açıkça belirtilecektir.

---

## 3. Hızlı model denemesi (1 seed, **ayarlanmamış** hiperparametreler)

Test seti ortalama metrikleri (12 görev ortalaması), `results/feasibility_summary.csv`:

| Protokol | Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|---|
| scaffold | Majority (taban) | 0,500 | 0,104 | 0,064 |
| scaffold | Logistic Regression | 0,698 | 0,306 | 0,336 |
| scaffold | **Random Forest** | **0,737** | **0,376** | **0,372** |
| scaffold | MLP-A (single-task) | 0,649 | 0,312 | 0,322 |
| scaffold | MLP-B (multi-task) | 0,672 | 0,295 | 0,315 |
| random | Majority (taban) | 0,500 | 0,078 | 0,091 |
| random | Logistic Regression | 0,795 | 0,425 | 0,427 |
| random | **Random Forest** | **0,837** | **0,515** | **0,489** |
| random | MLP-A (single-task) | 0,766 | 0,416 | 0,440 |
| random | MLP-B (multi-task) | 0,811 | 0,470 | 0,457 |

Süreler (scaffold): LogReg 1 sn, RF 30 sn, MLP-A 39 sn, MLP-B 6 sn.

---

## 4. Değerlendirme

### Proje uygulanabilir mi? **Evet.**

- Tüm modeller majority tabanından **belirgin şekilde** iyi: scaffold split'te
  ROC-AUC 0,65–0,74 vs 0,50. Bu rastgele tahminin çok üzerinde ve literatürle
  tutarlı (MoleculeNet'te Tox21 scaffold split RF/MLP ROC-AUC'leri ~0,70–0,80
  bandındadır).
- Veri miktarı ve etiket yoğunluğu yeterli; hiçbir görev kullanılamayacak kadar
  seyrek değil.
- Sızıntı yok, scaffold ayrımı doğru çalışıyor.
- CPU'da süre son derece makul (fizibilite turu 3 dakika).

### Tespit edilen iki gerçek sorun (çözümü Aşama 1'e taşındı)

**(a) MLP'ler bu ilk ayarlarla klasik modellerin altında kaldı.** Teşhis ettim:
ağlar aşırı öğreniyor. MLP-B'de train kaybı 1,16 → 0,05'e düşerken validation
kaybı 1,40 → 10,0'a çıkıyor ve validation ROC-AUC **epoch 0'da** zirve yapıp
sonra düşüyor; yani early stopping ilk epoch'u seçiyor. 6.040 örnekle 2048→1024→512
mimarisi (~2,6 milyon parametre) için beklenen bir durum.

Validation seti üzerinde (test setine dokunmadan) yaptığım küçük taramada
**weight decay (L2) eklemenin belirleyici olduğunu** gördüm: weight_decay 1e-5 →
1e-3 geçişi MLP-B'nin validation ROC-AUC'sini 0,710 → 0,740'a çıkardı ve seçilen
epoch 0'dan 46'ya taşındı (yani ağ artık gerçekten öğreniyor). Ayrıca
`pos_weight`'in sınırsız bırakılması AUC'yi düşürüyor, bu yüzden pozitif ağırlık
üst sınırını da ayarlanabilir bir hiperparametre yaptım. Tam tarama
`run_tuning.py` ile Aşama 1'de yapılıyor; seçilen değerler `src/config.py`'ye
yazılacak ve `results/tuning_*.csv` dosyalarında izlenebilir kalacak.

**Dürüst beklenti:** Random Forest'ın 2048-bit parmak izlerinde güçlü bir rakip
olduğu iyi bilinen bir olgudur. Ayarlamadan sonra MLP'lerin RF'ye yaklaşması
muhtemel, ancak **MLP'lerin RF'yi scaffold split'te geçeceği garanti değildir.**
Sonuç ne olursa olsun olduğu gibi raporlanacaktır; projenin bilimsel katkısı
"MLP kazandı" demek değil, aynı bölme ve aynı girdilerle tek-görev/çok-görev/klasik
karşılaştırmasını ve scaffold-random iyimserlik açığını dürüstçe ölçmektir.

**(b) Düşük pozitif sayısı olan görevler var ama hiçbiri 20'nin altında değil.**
Scaffold test setindeki pozitif sayıları: en az **25** (NR-AR-LBD), en fazla 112
(SR-ARE). Soruda sorulan "< 20 pozitif" eşiğinin altında **test** görevi yok.
Ancak **validation** setinde NR-AR-LBD 19 ve NR-ER-LBD 21 pozitife düşüyor; early
stopping ve F1 eşiği bu görevler için gürültülü olacaktır.

**Önerim (uyguluyorum):** Hiçbir görevi atmıyorum, ama
1. Early stopping kararını **tek bir görevin değil, 12 görevin ortalama validation
   ROC-AUC'sinin** üzerinden veriyorum (MLP-B/C için zaten böyle) — bu, az pozitifli
   görevlerin gürültüsünü seyreltir.
2. 5 seed ile tekrarlayıp **görev bazında seed'ler arası std** raporluyorum; iki
   model arasındaki fark std'den küçükse açıkça **"anlamlı değil"** diyeceğim.
3. Az pozitifli görevlerde ROC-AUC yanıltıcı olabileceği için **PR-AUC**'yi eşit
   ağırlıkta raporluyorum.
4. Eşik tabanlı metrikler (F1/precision/recall) için eşik **yalnızca validation**
   setinde seçiliyor ve değiştirilmeden teste uygulanıyor.

---

## 5. Karar

**Ciddi bir sorun yok → Aşama 1'e geçiliyor.** Alternatif veri setine (ToxCast,
ClinTox) geçmeye gerek yoktur.

Aşama 1'de yapılacaklar: `run_tuning.py` ile validation-only hiperparametre ayarı,
ardından `run_all.py` ile 6 model × 2 protokol × 5 seed tam deney seti.
