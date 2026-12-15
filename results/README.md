# `results/` — hangi dosya hangi tura ait?

Bu klasörde **üç ayrı küme** var ve dosya adlarından ayırt edilmeleri zor.
Bir sayıyı kontrol etmeden önce buraya bakın.

> **Kısa kural:** Raporun manşet sayıları için **yalnızca** `seeds10_merged_*`
> dosyalarını kullanın. `summary_by_model.csv` gibi adı "özet" olan dosyalar
> **eski tura** aittir.

---

## 1. Güncel — 10 tohum (manşet sonuçlar)

Raporun ana karşılaştırma tablosu, güven aralıkları ve eşli testleri bunlardan gelir.

| Dosya | İçerik |
|---|---|
| `seeds10_merged_summary.csv` | **Ana özet tablo.** Model × temsil × protokol, 10 tohum ortalaması ± std ve %95 GA |
| `seeds10_merged_per_seed_means.csv` | Her tohum için ham ortalamalar (eşli testlerin girdisi) |
| `seeds10_merged_paired_tests.csv` | Eşli t-testi, Wilcoxon, Holm düzeltmesi, Cohen d_z |
| `seeds10_nadeau_bengio.csv` | Yukarıdakinin **ilişkili tohum düzeltmesi** uygulanmış hâli |
| `seed_overlap.csv` | Tohum çiftleri arasında paylaşılan test molekülü oranı |
| `stereo_audit.csv` | Stereoizomer tekilleştirme denetimi |
| `seeds10_leakage.csv` | Tohum 5–9 için sızıntı denetimi |

Üretenler: `analyze_seeds10.py`, `analyze_seed_dependence.py`

## 2. Hâlâ geçerli yan deneyler — 5 tohum

Bunlar 10 tohuma **çıkarılmadı**, ama yerlerini alan bir dosya da yok; raporda
5 tohumlu olarak bildirilirler. Kanıt ağırlıkları manşet kollardan düşüktür.

| Dosya ailesi | Deney |
|---|---|
| `ensemble_*` | Topluluk: 6 taban model, 4 birleştirici, hata ilişkileri |
| `groups_*` | Görev gruplaması (NR/SR) + rastgele gruplama kontrolü |
| `lowdata_*` | %12,5–100 veri azaltma eğrileri |
| `ablation_*` | 217 tanımlayıcı, 8 aile, permütasyon önemi |
| `gnn_*` | Grafik sinir ağı (GIN) sonuçları ve benzerlik bantları |
| `feature_full_*`, `feature_screen.csv`, `feature_tuning.csv` | 7 parmak izi türü ve temsil taraması |
| `feasibility_*` | Aşama 0 fizibilite (tek tohum) |
| `consistency_masking.csv` | Maskeleme tutarlılığı denetimi (240 hücre × 8 model) |
| `tuning_*.csv` | Hiperparametre taramaları (**yalnızca validation**) |
| `class_imbalance_per_task.csv`, `task_stats.csv` | Veri kümesi istatistikleri (tohumdan bağımsız) |
| `clean_dataset.csv` | Temizlenmiş veri (7.551 molekül, iskelet sütunu dahil) |
| `model_cost.csv`, `*runtime*.json` | Parametre sayısı ve ölçülen süreler |

## 3. ⚠️ Eski tur — 5 tohum, yerine yenisi geçti

Bu dosyalar `seeds10_merged_*` tarafından **geçersiz kılınmıştır**. Silinmediler,
çünkü raporda belgelenen iki düzeltmenin ve bir geri çekmenin kanıt kaydıdırlar:
5 tohumla varılan sonuçların neden değiştiğini bu dosyalardan doğrulayabilirsiniz.

| Dosya | Yerine bakılacak |
|---|---|
| `summary_by_model.csv` | `seeds10_merged_summary.csv` |
| `per_seed_means.csv` | `seeds10_merged_per_seed_means.csv` |
| `paired_tests.csv` | `seeds10_merged_paired_tests.csv` |
| `per_task_results.csv`, `combined_per_task.csv` | `seeds10_merged_*` |
| `combined_summary.csv`, `extra_summary.csv` | `seeds10_merged_summary.csv` |
| `table_main_comparison.csv`, `table_main_with_gnn.csv` | `seeds10_merged_summary.csv` |
| `per_task_roc_auc_*.csv`, `per_task_pr_auc_*.csv`, `per_task_f1_*.csv` | `seeds10_merged_*` |
| `leakage_checks.csv` | `seeds10_leakage.csv` (tohum 0–4 için hâlâ geçerli) |
| `seeds10_summary.csv`, `seeds10_per_task.csv`, `seeds10_per_seed_means.csv` | Bunlar **yalnızca tohum 5–9**'dur; tek başına kullanmayın, `seeds10_merged_*` ikisini birleştirir |

> `figures/` klasöründeki 12 PNG de bu eski turdan üretilmiştir ve raporun güncel
> manşet sonucunu göstermez. Güncel raporun şekilleri `reports/paper/index.html`
> içinde SVG olarak çizilir.

## 4. Tahmin dosyaları (`*.npz`)

140 dosya, ~24 MB. Her biri bir (deney, protokol, tohum) üçlüsü için ham tahmin
olasılıklarını, gerçek etiketleri ve maskeyi tutar. Bunlar sayesinde **yeniden
eğitim yapmadan** yeni bir metrik hesaplayabilirsiniz — örneğin zenginleştirme
faktörü veya kalibrasyon eğrisi.

Satır sırası uyarısı: `random` protokolünde bölme indeksleri karıştırılmış
sırada üretilir, kaydedilmiş bölme dosyalarından okunduğunda ise sıralıdır. Aynı
molekül kümesi, farklı satır sırası. Birden fazla dosyayı birleştirmeden önce
`run_ensemble.py` içindeki hizalama mantığına bakın (satır 63–102).
