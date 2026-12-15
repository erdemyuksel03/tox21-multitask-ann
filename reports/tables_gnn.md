# GNN dahil sonuc tablolari

(Tum degerler results/ altindaki CSV'lerden uretildi.)

## Tablo 1 — Ana karsilastirma (test, 5 seed mean ± std)

| model        | ('roc_auc', 'random')   | ('roc_auc', 'scaffold')   | ('pr_auc', 'random')   | ('pr_auc', 'scaffold')   | ('f1', 'random')   | ('f1', 'scaffold')   |
|:-------------|:------------------------|:--------------------------|:-----------------------|:-------------------------|:-------------------|:---------------------|
| Majority     | 0.5 ± 0.0               | 0.5 ± 0.0                 | 0.08 ± 0.002           | 0.103 ± 0.006            | 0.082 ± 0.016      | 0.103 ± 0.047        |
| LogReg       | 0.8 ± 0.023             | 0.73 ± 0.024              | 0.415 ± 0.031          | 0.332 ± 0.016            | 0.416 ± 0.034      | 0.365 ± 0.01         |
| RandomForest | 0.821 ± 0.011           | 0.735 ± 0.011             | 0.47 ± 0.031           | 0.359 ± 0.025            | 0.463 ± 0.038      | 0.361 ± 0.024        |
| MLP-A        | 0.799 ± 0.016           | 0.721 ± 0.023             | 0.438 ± 0.033          | 0.329 ± 0.022            | 0.446 ± 0.033      | 0.354 ± 0.017        |
| MLP-B        | 0.815 ± 0.016           | 0.726 ± 0.014             | 0.419 ± 0.016          | 0.314 ± 0.012            | 0.431 ± 0.016      | 0.344 ± 0.011        |
| MLP-C        | 0.838 ± 0.018           | 0.76 ± 0.022              | 0.443 ± 0.02           | 0.313 ± 0.033            | 0.45 ± 0.015       | 0.362 ± 0.018        |
| GNN          | 0.844 ± 0.016           | 0.759 ± 0.017             | 0.454 ± 0.047          | 0.364 ± 0.032            | 0.462 ± 0.02       | 0.381 ± 0.021        |
| GNN-B        | 0.842 ± 0.013           | 0.78 ± 0.013              | 0.428 ± 0.034          | 0.331 ± 0.045            | 0.437 ± 0.019      | 0.38 ± 0.03          |

## Tablo 2 — Eslenmis fark testleri (scaffold test)

| metric   | karsilastirma        |   mean_diff |   std_diff | ayni_yon_5_seed   | anlamli   |
|:---------|:---------------------|------------:|-----------:|:------------------|:----------|
| roc_auc  | GNN − MLP-C          |     -0.0016 |     0.022  | False             | False     |
| roc_auc  | GNN − MLP-B          |      0.0325 |     0.0183 | True              | True      |
| roc_auc  | GNN − RandomForest   |      0.0234 |     0.0144 | False             | False     |
| roc_auc  | GNN − MLP-A          |      0.0378 |     0.0195 | True              | True      |
| roc_auc  | GNN-B − GNN          |      0.0212 |     0.0085 | True              | True      |
| roc_auc  | GNN-B − MLP-C        |      0.0196 |     0.0147 | True              | True      |
| roc_auc  | GNN-B − RandomForest |      0.0446 |     0.0097 | True              | True      |
| pr_auc   | GNN − MLP-C          |      0.0512 |     0.0322 | True              | True      |
| pr_auc   | GNN − MLP-B          |      0.05   |     0.0303 | True              | True      |
| pr_auc   | GNN − RandomForest   |      0.0054 |     0.0167 | False             | False     |
| pr_auc   | GNN − MLP-A          |      0.035  |     0.0176 | True              | True      |
| pr_auc   | GNN-B − GNN          |     -0.0334 |     0.0317 | False             | False     |
| pr_auc   | GNN-B − MLP-C        |      0.0179 |     0.0174 | False             | False     |
| pr_auc   | GNN-B − RandomForest |     -0.028  |     0.0306 | False             | False     |

## Tablo 3 — Maliyet

| model        |     n_parameters |   mean_fit_sec_per_run |   scaffold_test_roc_auc |
|:-------------|-----------------:|-----------------------:|------------------------:|
| LogReg       |    nan           |                    0.6 |                  0.7305 |
| RandomForest |    nan           |                   89.6 |                  0.7354 |
| MLP-A        |      1.33786e+07 |                  115.5 |                  0.7211 |
| MLP-B        |      2.62913e+06 |                   42.6 |                  0.7263 |
| MLP-C        |      2.63528e+06 |                   36.8 |                  0.7605 |
| GNN          | 343184           |                  142.3 |                  0.7589 |
| GNN-B        | 344720           |                  130.3 |                  0.78   |

## Tablo 4 — Tanimoto benzerlik bantlari

| similarity_bin   |   n_molecules |   auc_RandomForest |   auc_MLP-B |   auc_MLP-C |   auc_GNN |   auc_GNN-B |
|:-----------------|--------------:|-------------------:|------------:|------------:|----------:|------------:|
| <0.3             |           154 |              0.601 |       0.647 |       0.717 |     0.57  |       0.689 |
| 0.3–0.4          |           208 |              0.672 |       0.674 |       0.676 |     0.711 |       0.722 |
| 0.4–0.5          |           158 |              0.746 |       0.72  |       0.76  |     0.752 |       0.761 |
| 0.5–0.6          |           111 |              0.816 |       0.769 |       0.799 |     0.832 |       0.842 |
| 0.6–0.7          |            76 |              0.786 |       0.793 |       0.825 |     0.785 |       0.794 |
| >0.7             |            49 |              0.909 |       0.894 |       0.891 |     0.859 |       0.857 |
