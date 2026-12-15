"""Tox21 veri yukleme ve RDKit tabanli on isleme.

Adimlar:
  1. SMILES parse et, gecersizleri at.
  2. En buyuk fragmani tut (tuz/karsi-iyon ayikla).
  3. Yukleri notrle (basit notralizasyon reaksiyonlari).
  4. Kanonik SMILES uret, tekrarlari ayikla; celiskili etiketli tekrarlari at.
  5. Bemis-Murcko scaffold hesapla.

Cikti: temiz DataFrame (canonical_smiles, scaffold, 12 etiket sutunu).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

TASKS = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD",
    "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]

DATA_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/tox21.csv.gz"
DEFAULT_RAW = os.path.join("data", "tox21.csv.gz")


# --- yuk notralizasyonu -------------------------------------------------
# (desen, yerine) ciftleri; Hann/RDKit Cookbook'taki standart notralizasyon seti.
_NEUTRALIZE_PATTERNS = [
    ("[n+;H]", "n"),
    ("[N+;!H0]", "N"),
    ("[$([O-]);!$([O-][#7])]", "O"),
    ("[S-;X1]", "S"),
    ("[$([N-;X2]S(=O)=O)]", "N"),
    ("[$([N-;X2][C,N]=C)]", "N"),
    ("[n-]", "[nH]"),
    ("[$([S-]=O)]", "S"),
    ("[$([N-]C=O)]", "N"),
]
_NEUTRALIZE_RXN = [
    (Chem.MolFromSmarts(patt), Chem.MolFromSmiles(repl, sanitize=False))
    for patt, repl in _NEUTRALIZE_PATTERNS
]


def neutralize_charges(mol: Chem.Mol) -> Chem.Mol:
    """Basit desen degistirme ile formal yukleri notrler."""
    for patt, repl in _NEUTRALIZE_RXN:
        while mol.HasSubstructMatch(patt):
            replaced = Chem.ReplaceSubstructs(mol, patt, repl, replaceAll=True)
            if not replaced:
                break
            mol = replaced[0]
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                return mol
    return mol


def largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Birden fazla baglanmamis parca varsa en cok agir atomluyu dondurur."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) == 1:
        return mol
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


def standardize_smiles(smiles: str) -> str | None:
    """SMILES -> temizlenmis kanonik SMILES; basarisizsa None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = largest_fragment(mol)
        Chem.SanitizeMol(mol)
        mol = neutralize_charges(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    if mol.GetNumHeavyAtoms() == 0:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold SMILES. Halkasiz molekuller icin bos string doner."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            smiles=smiles, includeChirality=include_chirality
        )
    except Exception:
        return ""


@dataclass
class CleaningReport:
    n_raw: int
    n_invalid_smiles: int
    n_after_standardize: int
    n_duplicate_rows_merged: int
    n_conflicting_dropped: int
    n_final: int
    n_scaffolds: int
    n_empty_scaffold: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def load_raw(path: str = DEFAULT_RAW) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Tox21 dosyasi bulunamadi: {path}\nIndirme adresi: {DATA_URL}"
        )
    return pd.read_csv(path)


def load_tox21(path: str = DEFAULT_RAW) -> tuple[pd.DataFrame, CleaningReport]:
    """Ham Tox21 CSV'sini okur, temizler, scaffold ekler."""
    raw = load_raw(path)
    missing = [t for t in TASKS if t not in raw.columns]
    if missing:
        raise ValueError(f"Beklenen etiket sutunlari eksik: {missing}")

    n_raw = len(raw)
    raw = raw.copy()
    raw["canonical_smiles"] = [standardize_smiles(s) for s in raw["smiles"]]
    n_invalid = int(raw["canonical_smiles"].isna().sum())
    clean = raw.dropna(subset=["canonical_smiles"]).reset_index(drop=True)
    n_after_std = len(clean)

    # --- tekrarlari birlestir / celiskili olanlari at --------------------
    # Ayni kanonik SMILES'e sahip satirlar: her gorev icin etiket kumesine bak.
    # Tek deger -> onu kullan; iki farkli deger -> celiski, molekulu tamamen at.
    keep_rows = []
    conflicting = 0
    duplicates_merged = 0
    for smi, grp in clean.groupby("canonical_smiles", sort=False):
        if len(grp) == 1:
            row = grp.iloc[0]
            keep_rows.append(
                {
                    "canonical_smiles": smi,
                    "mol_id": row["mol_id"],
                    **{t: row[t] for t in TASKS},
                }
            )
            continue
        duplicates_merged += len(grp) - 1
        merged: dict[str, float] = {}
        conflict = False
        for t in TASKS:
            vals = set(grp[t].dropna().unique().tolist())
            if len(vals) > 1:
                conflict = True
                break
            merged[t] = vals.pop() if vals else np.nan
        if conflict:
            conflicting += 1
            continue
        keep_rows.append(
            {
                "canonical_smiles": smi,
                "mol_id": grp.iloc[0]["mol_id"],
                **merged,
            }
        )

    df = pd.DataFrame(keep_rows)
    # Hicbir gorevde etiketi olmayan molekul isimize yaramaz.
    df = df[df[TASKS].notna().any(axis=1)].reset_index(drop=True)

    df["scaffold"] = [murcko_scaffold(s) for s in df["canonical_smiles"]]
    n_empty = int((df["scaffold"] == "").sum())

    report = CleaningReport(
        n_raw=n_raw,
        n_invalid_smiles=n_invalid,
        n_after_standardize=n_after_std,
        n_duplicate_rows_merged=duplicates_merged,
        n_conflicting_dropped=conflicting,
        n_final=len(df),
        n_scaffolds=int(df["scaffold"].nunique()),
        n_empty_scaffold=n_empty,
    )
    return df, report


def label_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(y, mask) dondurur. mask=1 -> etiket var. Eksik etiketler y'de 0 yazilir."""
    y_raw = df[TASKS].to_numpy(dtype=float)
    mask = (~np.isnan(y_raw)).astype(np.float32)
    y = np.nan_to_num(y_raw, nan=0.0).astype(np.float32)
    return y, mask


def task_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Gorev basina etiketli ornek sayisi, pozitif sayisi ve orani."""
    rows = []
    for t in TASKS:
        col = df[t]
        labeled = int(col.notna().sum())
        pos = int((col == 1).sum())
        rows.append(
            {
                "task": t,
                "n_labeled": labeled,
                "n_positive": pos,
                "n_negative": labeled - pos,
                "positive_rate": pos / labeled if labeled else np.nan,
                "missing_rate": 1 - labeled / len(df),
            }
        )
    return pd.DataFrame(rows)
