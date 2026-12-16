# `results/` — dosya indeksi

Bu klasördeki her dosya bir betik tarafından üretilir. Aşağıda deney bazında
gruplanmıştır.

> **Ana karşılaştırma tablosu, güven aralıkları ve eşli testler için
> `seeds10_merged_*` dosyalarını kullanın.** Bunlar 10 tohumun tamamını kapsar.

---

## Ana karşılaştırma — 10 tohum

Üreten: `analyze_seeds10.py` (girdi: `per_seed_means.csv`,
`extra_per_seed_means.csv`, `feature_full_per_seed_means.csv`,
`seeds10_per_seed_means.csv`)

| Dosya | İçerik |
|---|---|
| `seeds10_merged_summary.csv` | Model × temsil × protokol; 10 tohum ortalaması ± std ve %95 GA |
| `seeds10_merged_per_seed_means.csv` | Tohum başına ortalamalar (eşli testlerin girdisi) |
| `seeds10_merged_paired_tests.csv` | Eşli t-testi, Wilcoxon, Holm düzeltmesi, Cohen d_z |
| `seeds10_nadeau_bengio.csv` | Aynı testlerin ilişkili tohum düzeltmeli hâli |
| `seed_overlap.csv` | Tohum çiftleri arasında paylaşılan test molekülü oranı |
| `stereo_audit.csv` | Stereoizomer tekilleştirme denetimi |

## Ana deneyler — tohum 0–4 ve 5–9

Üreten: `run_all.py`, `run_more_seeds.py`, `run_extra_models.py`, `make_figures.py`

`per_seed_means.csv`, `per_task_results.csv`, `summary_by_model.csv`,
`paired_tests.csv`, `combined_summary.csv`, `combined_per_task.csv`,
`extra_*.csv`, `seeds10_per_seed_means.csv`, `seeds10_per_task.csv`,
`seeds10_summary.csv`, `per_task_{roc_auc,pr_auc,f1}_{random,scaffold}.csv`,
`per_task_metrics_numeric.csv`, `per_task_variability.csv`,
`table_main_comparison.csv`, `table_main_with_gnn.csv`,
`table_per_task_scaffold.csv`, `histories.json`, `extra_histories.json`,
`runtime.json`, `seeds10_runtime.json`, `extra_runtime.json`

> `per_seed_means.csv`, `extra_per_seed_means.csv` ve `seeds10_per_seed_means.csv`
> yalnızca çıktı değil, `analyze_seeds10.py`'ın **girdisidir**; silinirse 10
> tohumlu birleştirme çalışmaz.

## Öznitelik ve temsil çalışması — 5 tohum

Üreten: `run_feature_screen.py`, `run_feature_tuning.py`, `run_feature_full.py`,
`run_descriptor_ablation.py`

`feature_screen.csv`, `feature_tuning.csv`, `feature_selected_configs.json`,
`feature_full_summary.csv`, `feature_full_per_seed_means.csv`,
`feature_full_per_task.csv`, `feature_paired_tests.csv`,
`feature_full_runtime.json`, `ablation_families.csv`,
`ablation_family_tests.csv`, `ablation_permutation_importance.csv`,
`ablation_saturation.csv`, `ablation_cost.csv`, `factorial_paired_tests.csv`

## Grafik sinir ağı — 5 tohum

Üreten: `run_gnn_tuning.py`, `run_gnn.py`, `analyze_gnn.py`,
`analyze_bands_multiseed.py`

`gnn_summary.csv`, `gnn_per_seed_means.csv`, `gnn_per_task_results.csv`,
`gnn_paired_diffs.csv`, `gnn_band_paired_diffs.csv`,
`gnn_similarity_bands.csv`, `gnn_similarity_bands_allseeds.csv`,
`gnn_graph_stats.json`, `gnn_histories.json`, `gnn_runtime.json`, `tuning_gnn.csv`

## Ek deneyler — 5 tohum

| Deney | Dosyalar | Üreten |
|---|---|---|
| Veri azaltma (%12,5–100) | `lowdata_*.csv`, `lowdata_runtime.json` | `run_lowdata.py` |
| Görev gruplaması + rastgele kontrol | `groups_*.csv`, `groups_runtime.json` | `run_task_groups.py` |
| Topluluk (6 taban, 4 birleştirici) | `ensemble_*.csv` | `run_ensemble.py` |
| Hata çözümlemesi | `worst_errors.csv`, `similarity_vs_error.csv` | `error_analysis.py` |

## Veri kümesi ve denetimler

| Dosya | İçerik |
|---|---|
| `clean_dataset.csv` | Temizlenmiş veri — 7.551 molekül, iskelet sütunu dahil |
| `task_stats.csv` | Tahlil başına etiket/pozitif sayısı ve eksik oranı |
| `class_imbalance_per_task.csv` | Tahlil başına `pos_weight` ve tavanın devrede olup olmadığı |
| `seeds10_leakage.csv`, `leakage_checks.csv` | Bölme sızıntı denetimi (ortak SMILES / ortak iskelet) |
| `consistency_masking.csv` | Maskeleme tutarlılığı: 240 hücre × 8 model |
| `model_cost.csv` | Parametre sayısı ve koşu başına ölçülen süre |
| `tuning_*.csv` | Hiperparametre taramaları — **yalnızca validation** |
| `feasibility_*.csv`, `feasibility_meta.json` | Aşama 0 fizibilite (tek tohum) |

## Ek çözümlemeler — yeniden eğitim yok

Üreten: `analyze_sharing_gain.py`, `analyze_screening.py`,
`analyze_pertask_uncertainty.py`, `analyze_calibration.py`, `analyze_acyclic.py`,
`analyze_rho_robustness.py`, `probe_boosting.py`

| Dosya | İçerik |
|---|---|
| `sharing_gain_per_task.csv` | Tahlil başına paylaşım kazancı; her temsil ve model çifti için ayrı |
| `sharing_gain_rho_summary.csv` | Aynısının Spearman ρ özeti — 144 kombinasyon. **Şekil 3'ün kaynağı ilk satırdadır** |
| `screening_enrichment.csv` | precision@top-k, enrichment factor, maksimumun yüzdesi |
| `screening_budget_curve.csv` | Bütçeye karşı bulunan pozitif oranı |
| `pertask_lift.csv` | PR-AUC ÷ pozitif oranı — taban orana göre normalize başarı |
| `pertask_bootstrap_ci.csv` | Tahlil başına ROC/PR için %95 bootstrap güven aralığı |
| `calibration_metrics.csv` | Brier, ECE, Platt ve isotonic sonrası değerler |
| `acyclic_decomposition.csv` | Halkasız moleküllerin bölme dağılımı, başarısı ve tanımlayıcı kayması |
| `rho_robustness.csv` | ρ için jackknife, bootstrap, kısmi korelasyon |
| `boosting_probe.csv` | HistGradientBoosting vs rastgele orman — **yalnızca validation** |

## Tahmin dosyaları (`*.npz`)

140 dosya, ~24 MB. Her biri bir (deney, protokol, tohum) üçlüsü için ham tahmin
olasılıklarını, gerçek etiketleri ve maskeyi tutar. Bunlar sayesinde **yeniden
eğitim yapmadan** yeni bir metrik hesaplanabilir — örneğin zenginleştirme faktörü
veya kalibrasyon eğrisi.

**Satır sırası uyarısı.** `random` protokolünde bölme indeksleri karıştırılmış
sırada üretilir; kaydedilmiş bölme dosyalarından okunduğunda ise sıralıdır. Aynı
molekül kümesi, farklı satır sırası. Birden fazla dosyayı birleştirmeden önce
`run_ensemble.py` içindeki hizalama mantığına bakın (satır 63–102).
