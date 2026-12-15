"""Metrikler: gorev bazinda ROC-AUC, PR-AUC ve validation'da secilen esikte F1/P/R.

Esik secimi SADECE validation setinde yapilir (F1 maksimize edilir), sonra ayni
esik test setine uygulanir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _valid(y: np.ndarray, mask: np.ndarray, proba: np.ndarray, j: int):
    m = mask[:, j] > 0
    yt, yp = y[m, j], proba[m, j]
    ok = ~np.isnan(yp)
    return yt[ok], yp[ok]


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Validation setinde F1'i maksimize eden esik (aday esikler: tahmin degerleri)."""
    if len(np.unique(y_true)) < 2 or len(y_score) == 0:
        return 0.5
    cands = np.unique(np.round(y_score, 4))
    if len(cands) > 200:
        cands = np.quantile(y_score, np.linspace(0.01, 0.99, 200))
    best_t, best_f1 = 0.5, -1.0
    for t in cands:
        f1 = f1_score(y_true, (y_score >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate_split(
    y: np.ndarray,
    mask: np.ndarray,
    proba: np.ndarray,
    task_names: list[str],
    thresholds: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Gorev bazinda metrik tablosu dondurur.

    thresholds verilirse (validation'dan) F1/precision/recall o esikle hesaplanir.
    """
    rows = []
    for j, name in enumerate(task_names):
        yt, yp = _valid(y, mask, proba, j)
        row = {"task": name, "n": len(yt), "n_pos": int((yt == 1).sum())}
        if len(np.unique(yt)) < 2 or len(yt) == 0:
            row.update(
                roc_auc=np.nan, pr_auc=np.nan, f1=np.nan,
                precision=np.nan, recall=np.nan, threshold=np.nan,
            )
            rows.append(row)
            continue
        row["roc_auc"] = float(roc_auc_score(yt, yp))
        row["pr_auc"] = float(average_precision_score(yt, yp))
        t = thresholds.get(name, 0.5) if thresholds else best_f1_threshold(yt, yp)
        pred = (yp >= t).astype(int)
        row["threshold"] = t
        row["f1"] = float(f1_score(yt, pred, zero_division=0))
        row["precision"] = float(precision_score(yt, pred, zero_division=0))
        row["recall"] = float(recall_score(yt, pred, zero_division=0))
        rows.append(row)
    return pd.DataFrame(rows)


def pick_thresholds(
    y_valid: np.ndarray, m_valid: np.ndarray, proba_valid: np.ndarray, task_names
) -> dict[str, float]:
    out = {}
    for j, name in enumerate(task_names):
        yt, yp = _valid(y_valid, m_valid, proba_valid, j)
        out[name] = best_f1_threshold(yt, yp)
    return out


def confusion_for_task(
    y: np.ndarray, mask: np.ndarray, proba: np.ndarray, j: int, threshold: float
) -> np.ndarray:
    yt, yp = _valid(y, mask, proba, j)
    if len(yt) == 0:
        return np.zeros((2, 2), dtype=int)
    return confusion_matrix(yt, (yp >= threshold).astype(int), labels=[0, 1])


def summarize(df: pd.DataFrame) -> dict:
    """Gorevler uzerinden ortalama (NaN gorevler atlanir)."""
    return {
        "mean_roc_auc": float(np.nanmean(df["roc_auc"])),
        "mean_pr_auc": float(np.nanmean(df["pr_auc"])),
        "mean_f1": float(np.nanmean(df["f1"])),
        "n_tasks_scored": int(df["roc_auc"].notna().sum()),
    }
