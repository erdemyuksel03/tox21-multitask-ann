"""SMILES -> molekuler grafik donusumu (GNN girdisi).

Parmak izi temsilinden farki: Morgan parmak izi, molekulu sabit uzunlukta bir
"alt-yapi var/yok" vektorune sikistirir ve bu sirada topolojiyi kaybeder. Burada
molekul dogrudan bir grafik olarak verilir: dugum = atom, kenar = bag. Model,
komsulardan mesaj toplayarak temsili KENDISI ogrenir.

Dugum (atom) ozellikleri — one-hot + sayisal, toplam 1 + 6 + 5 + 5 + 5 + 1 = ...
  atom numarasi (one-hot, yaygin elementler + diger)
  derece (0-5+), formal yuk (-2..+2), hibritlesme (SP, SP2, SP3, SP3D, SP3D2)
  bagli hidrojen sayisi (0-4+), aromatiklik (0/1), halkada mi (0/1)

Kenar (bag) ozellikleri:
  bag tipi (tek, cift, uclu, aromatik), konjugasyon (0/1), halkada mi (0/1)
"""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

# Tox21'de gorulen yaygin elementler; listede olmayanlar "diger" kovasina duser
ATOM_LIST = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53]
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
NUM_HS = [0, 1, 2, 3, 4]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

ATOM_DIM = (len(ATOM_LIST) + 1) + (len(DEGREES) + 1) + (len(CHARGES) + 1) \
    + (len(HYBRIDIZATIONS) + 1) + (len(NUM_HS) + 1) + 2
BOND_DIM = (len(BOND_TYPES) + 1) + 2


def _one_hot(value, allowed: list) -> list[float]:
    """Son kova 'listede yok' icindir; boylece bilinmeyen deger bilgi kaybetmez."""
    vec = [0.0] * (len(allowed) + 1)
    try:
        vec[allowed.index(value)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetAtomicNum(), ATOM_LIST)
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), CHARGES)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES)
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]
    )


def smiles_to_graph(smiles: str, index: int) -> Data:
    """Tek molekul -> PyG Data nesnesi.

    Baglar yonsuzdur; her bag iki yonlu kenar olarak eklenir. Bagsiz (tek atomlu)
    molekuller icin bos kenar tensorleri uretilir — GIN bunlarla sorunsuz calisir,
    dugum yalnizca kendi self-loop'undan (eps terimi) bilgi alir.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Gecersiz SMILES: {smiles}")

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    src, dst, eattr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        eattr += [f, f]

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(eattr, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_DIM), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                idx=torch.tensor([index], dtype=torch.long))


def build_graphs(smiles_list, y: np.ndarray, mask: np.ndarray,
                 descriptors: np.ndarray | None = None) -> list[Data]:
    """Tum veri seti icin grafik listesi; etiket ve maske her grafige iliştirilir.

    descriptors verilirse (GNN-B icin) her grafige `desc` alani olarak eklenir.
    Olcekleme bu fonksiyonun DISINDA, sadece train bolumunden yapilmalidir.
    """
    graphs = []
    for i, smi in enumerate(smiles_list):
        g = smiles_to_graph(smi, i)
        g.y = torch.tensor(y[i], dtype=torch.float).view(1, -1)
        g.mask = torch.tensor(mask[i], dtype=torch.float).view(1, -1)
        if descriptors is not None:
            g.desc = torch.tensor(descriptors[i], dtype=torch.float).view(1, -1)
        graphs.append(g)
    return graphs


def graph_stats(graphs: list[Data]) -> dict:
    n_atoms = np.array([g.num_nodes for g in graphs])
    n_edges = np.array([g.num_edges for g in graphs])
    return {
        "n_molecules": len(graphs),
        "atom_feature_dim": ATOM_DIM,
        "bond_feature_dim": BOND_DIM,
        "mean_atoms": float(n_atoms.mean()),
        "max_atoms": int(n_atoms.max()),
        "mean_bonds_directed": float(n_edges.mean()),
        "n_single_atom_molecules": int((n_edges == 0).sum()),
    }
