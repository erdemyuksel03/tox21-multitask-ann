# Tohum bagimliligi ve Nadeau-Bengio duzeltmesi

Uretildi: `analyze_seed_dependence.py`. Yeniden egitim icermez.

## 1. Tohumlar bagimsiz degil

| protocol   |   count |   mean |    min |    max |
|:-----------|--------:|-------:|-------:|-------:|
| random     |      45 | 0.0992 | 0.0821 | 0.1179 |
| scaffold   |      45 | 0.4403 | 0.4127 | 0.4683 |

## 2. Stereoizomer tekillestirme

| protocol   |   seed |   molekul |   stereosuz_yapi |   stereo_ikiz |   birden_fazla_bolmeye_yayilan_yapi |   bu_yapilardaki_molekul |   train_ve_test_te_birden |
|:-----------|-------:|----------:|-----------------:|--------------:|------------------------------------:|-------------------------:|--------------------------:|
| scaffold   |      0 |      7551 |             7426 |           125 |                                   0 |                        0 |                         0 |
| random     |      0 |      7551 |             7426 |           125 |                                  49 |                      109 |                        23 |

## 3. Duzeltmeden sonra anlamliligini yitiren sonuclar

| aile                                  | karsilastirma                              | protocol   | metrik   |    mean | kazanan   |   p_holm |   p_holm_nb |
|:--------------------------------------|:-------------------------------------------|:-----------|:---------|--------:|:----------|---------:|------------:|
| A. PAYLASIM ETKISI (esit butce)       | parmak izi: MLP-B - MLP-A-eq               | scaffold   | pr_auc   | -0.0194 | 1/10      |   0.0127 |      0.1048 |
| A. PAYLASIM ETKISI (esit butce)       | 214 tanimlayici: MLP-B - MLP-A             | scaffold   | pr_auc   |  0.0129 | 9/10      |   0.0127 |      0.1048 |
| A. PAYLASIM ETKISI (esit butce)       | 214 tanimlayici: MLP-B - MLP-A             | random     | pr_auc   |  0.0242 | 9/10      |   0.0069 |      0.0669 |
| A. PAYLASIM ETKISI (esit butce)       | parmak izi+214 tanim.: MLP-B - MLP-A       | random     | pr_auc   |  0.0191 | 9/10      |   0.0101 |      0.0819 |
| D. PARMAK IZI TANIMLAYICIYA EKLENINCE | cok-gorevli MLP: morgan+desc - desc_full   | random     | roc_auc  |  0.0046 | 8/10      |   0.0175 |      0.1212 |
| D. PARMAK IZI TANIMLAYICIYA EKLENINCE | tek-gorevli MLP: morgan+desc - desc_full   | random     | roc_auc  |  0.0054 | 7/10      |   0.0255 |      0.1379 |
| D. PARMAK IZI TANIMLAYICIYA EKLENINCE | RF: morgan+desc - desc_full                | scaffold   | roc_auc  |  0.0055 | 9/10      |   0.0131 |      0.0987 |
| D. PARMAK IZI TANIMLAYICIYA EKLENINCE | RF: morgan+desc - desc_full                | random     | roc_auc  |  0.0027 | 8/10      |   0.0346 |      0.1379 |
| E. ANN vs KLASIK                      | parmak izi+6: MLP-C - RandomForest(morgan) | scaffold   | roc_auc  |  0.0253 | 9/10      |   0.0067 |      0.0692 |
| E. ANN vs KLASIK                      | parmak izi+214: MLP-B - RF                 | scaffold   | roc_auc  | -0.0119 | 1/10      |   0.0235 |      0.162  |

Tohum duzeyinde Holm sonrasi anlamli sonuc sayisi 45 -> 35.
