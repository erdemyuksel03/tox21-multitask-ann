"""Train/validation/test bolme stratejileri: scaffold split ve random split.

Scaffold split: Bemis-Murcko scaffold'lara gore gruplama. Bir scaffold'un tum
molekulleri ayni bolumde kalir, boylece test scaffold'lari train'de gorulmez.
MoleculeNet'teki deterministik (en buyuk gruplar once) varyantin yerine, seed'e
bagli karistirmali ("random scaffold split") varyanti kullaniyoruz; boylece 5
seed ile tekrarlanip varyans olculebilir. Her iki durumda da scaffold ayrimi
korunur.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

SplitIdx = tuple[np.ndarray, np.ndarray, np.ndarray]


def random_split(
    n: int, seed: int, frac_train: float = 0.8, frac_valid: float = 0.1
) -> SplitIdx:
    """Molekul duzeyinde rastgele 80/10/10 bolme."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(round(frac_train * n))
    n_valid = int(round(frac_valid * n))
    return idx[:n_train], idx[n_train : n_train + n_valid], idx[n_train + n_valid :]


def scaffold_split(
    scaffolds, seed: int, frac_train: float = 0.8, frac_valid: float = 0.1
) -> SplitIdx:
    """Scaffold gruplarini karistirip hedef oranlara gore bolumlere doldurur.

    Gruplar bolunmez; bir grup bir bolume tamamen gider. Buyuk gruplar once
    yerlestirilir ki hedef oranlardan sapma kucuk kalsin, ardindan kalanlar
    seed'e bagli rastgele sirada dagitilir.
    """
    scaffolds = np.asarray(scaffolds, dtype=object)
    n = len(scaffolds)
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scaffolds):
        groups.setdefault(s, []).append(i)

    rng = np.random.default_rng(seed)
    keys = list(groups.keys())
    rng.shuffle(keys)
    # Buyukten kucuge sirala; esitlikleri karistirilmis sira bozar (seed etkisi).
    keys.sort(key=lambda k: len(groups[k]), reverse=True)

    n_train_target = frac_train * n
    n_valid_target = frac_valid * n
    train, valid, test = [], [], []
    for k in keys:
        g = groups[k]
        if len(train) + len(g) <= n_train_target:
            train.extend(g)
        elif len(valid) + len(g) <= n_valid_target:
            valid.extend(g)
        else:
            test.extend(g)

    return (
        np.array(sorted(train), dtype=int),
        np.array(sorted(valid), dtype=int),
        np.array(sorted(test), dtype=int),
    )


def make_split(protocol: str, df: pd.DataFrame, seed: int) -> SplitIdx:
    if protocol == "scaffold":
        return scaffold_split(df["scaffold"].to_numpy(), seed=seed)
    if protocol == "random":
        return random_split(len(df), seed=seed)
    raise ValueError(f"Bilinmeyen protokol: {protocol}")


def save_split(
    df: pd.DataFrame, split: SplitIdx, protocol: str, seed: int, out_dir: str
) -> str:
    """Bolmeyi CSV olarak kaydeder (tekrarlanabilirlik icin)."""
    os.makedirs(out_dir, exist_ok=True)
    train, valid, test = split
    assign = np.empty(len(df), dtype=object)
    assign[train] = "train"
    assign[valid] = "valid"
    assign[test] = "test"
    out = pd.DataFrame(
        {
            "index": np.arange(len(df)),
            "canonical_smiles": df["canonical_smiles"].to_numpy(),
            "scaffold": df["scaffold"].to_numpy(),
            "split": assign,
        }
    )
    path = os.path.join(out_dir, f"split_{protocol}_seed{seed}.csv")
    out.to_csv(path, index=False)
    return path


def check_leakage(df: pd.DataFrame, split: SplitIdx) -> dict:
    """Sizinti kontrolu: kanonik SMILES ve scaffold ortusmesi."""
    train, valid, test = split
    smi = df["canonical_smiles"].to_numpy()
    sca = df["scaffold"].to_numpy()
    tr_s, va_s, te_s = set(smi[train]), set(smi[valid]), set(smi[test])
    tr_sc, va_sc, te_sc = set(sca[train]), set(sca[valid]), set(sca[test])
    return {
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "smiles_overlap_train_test": len(tr_s & te_s),
        "smiles_overlap_train_valid": len(tr_s & va_s),
        "smiles_overlap_valid_test": len(va_s & te_s),
        "scaffold_overlap_train_test": len(tr_sc & te_sc),
        "scaffold_overlap_train_valid": len(tr_sc & va_sc),
        "scaffold_overlap_valid_test": len(va_sc & te_sc),
        "n_scaffolds_train": len(tr_sc),
        "n_scaffolds_test": len(te_sc),
    }
