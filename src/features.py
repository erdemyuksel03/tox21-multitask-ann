"""Molekuler ozellikler: 2048-bit Morgan parmak izi (radius 2) + RDKit tanimlayicilari."""
from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

FP_BITS = 2048
FP_RADIUS = 2

DESCRIPTOR_NAMES = ["MolWt", "MolLogP", "TPSA", "RingCount", "NumHDonors", "NumHAcceptors"]

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


def morgan_fingerprint(smiles: str) -> np.ndarray:
    """Tek molekul icin 2048-bit Morgan parmak izi (uint8 0/1 vektor)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Gecersiz SMILES: {smiles}")
    fp = _GEN.GetFingerprint(mol)
    arr = np.zeros((FP_BITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def morgan_matrix(smiles_list) -> np.ndarray:
    """N x 2048 uint8 parmak izi matrisi."""
    out = np.zeros((len(smiles_list), FP_BITS), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        out[i] = morgan_fingerprint(smi)
    return out


def rdkit_bitvects(smiles_list):
    """Tanimoto hesaplari icin RDKit ExplicitBitVect listesi."""
    vects = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        vects.append(_GEN.GetFingerprint(mol))
    return vects


def descriptor_matrix(smiles_list) -> np.ndarray:
    """N x 6 standart RDKit tanimlayici matrisi (MLP-C icin)."""
    out = np.zeros((len(smiles_list), len(DESCRIPTOR_NAMES)), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Gecersiz SMILES: {smi}")
        out[i] = [
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            rdMolDescriptors.CalcTPSA(mol),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
        ]
    return out


def max_tanimoto_to_reference(query_smiles, reference_smiles) -> np.ndarray:
    """Her sorgu molekulu icin referans kumesine en yakin Tanimoto benzerligi.

    Hata analizinde test molekullerinin train setine yakinligini olcmek icin.
    """
    q = rdkit_bitvects(query_smiles)
    ref = rdkit_bitvects(reference_smiles)
    out = np.zeros(len(q), dtype=np.float32)
    for i, fp in enumerate(q):
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref)
        out[i] = max(sims) if sims else 0.0
    return out
