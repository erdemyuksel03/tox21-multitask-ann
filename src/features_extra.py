"""Genisletilmis molekuler temsiller: alternatif parmak izleri ve tam tanimlayici seti.

Neden: `src/features.py` tek bir temsil kullanir (Morgan r=2, 2048 bit, ikili) ve
6 tanimlayici. Rapor iki mekanizma iddiasinda bulunuyor:

  (1) "Parmak izi molekulun GLOBAL ozelliklerini tasimaz; 6 tanimlayici bu eksigi
      kapatir."  -> test: 6 yerine ~210 RDKit tanimlayicisi. Kazanc buyurse iddia
      dogrulanir, doymussa 6 tanimlayici zaten yeterliydi.

  (2) "Morgan hash'lerken TOPOLOJIYI kaybeder; GNN'in orta benzerlik bandindaki
      ustunlugu buradan gelir."  -> test: atom-pair ve topological-torsion parmak
      izleri atomlar arasi topolojik MESAFEYI kodlar. GNN boslugunu kapatirlarsa
      iddia dogrulanir.

  (3) "Alt-yapi KIMLIGI yapisal olarak yeni molekullerde ise yaramaz." -> test:
      FCFP (feature-Morgan) atom kimligi yerine farmakofor tipi (donor/akseptor/
      aromatik/halojen...) kullanir; <0.3 Tanimoto bandinda daha iyi olmali.

Tum temsiller RDKit icindedir; YENI BAGIMLILIK YOKTUR (requirements.txt degismez).

Onemli: her temsil icin olcekleme/varyans filtresi SADECE train bolumunden
hesaplanmalidir. Bu modul ham matrisi uretir; olcekleme cagiran tarafta yapilir
(`prepare_matrix` yardimci fonksiyonu bunu dogru sekilde yapar).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")


# --- parmak izi ureticileri ---------------------------------------------
# Hepsi ayni arayuzu sunar: generator.GetFingerprint(mol) -> ExplicitBitVect
# ve generator.GetCountFingerprintAsNumPy(mol) -> sayim vektoru.

def _morgan(radius: int, n_bits: int, features: bool = False):
    kw = {}
    if features:
        # Atom kimligi yerine farmakofor invaryantlari (FCFP muadili)
        kw["atomInvariantsGenerator"] = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, **kw)


def _bits_to_array(fp, n_bits: int) -> np.ndarray:
    arr = np.zeros((n_bits,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


# --- tek molekul ciktilari ----------------------------------------------

def _fp_binary(gen, mol, n_bits: int) -> np.ndarray:
    return _bits_to_array(gen.GetFingerprint(mol), n_bits)


def _fp_count(gen, mol, n_bits: int) -> np.ndarray:
    """Sayim tabanli parmak izi: alt-yapinin KAC KEZ gectigi.

    Ikili parmak izi 'var/yok' der. Siklodekstrin gibi tekrar eden alt-yapili
    molekullerde (raporun en buyuk hata ornegi) bu ayrim onemli olabilir.
    """
    try:
        v = gen.GetCountFingerprintAsNumPy(mol)
        return np.asarray(v, dtype=np.float32)
    except Exception:
        # Eski RDKit yedegi
        sparse = gen.GetCountFingerprint(mol)
        out = np.zeros((n_bits,), dtype=np.float32)
        for idx, cnt in sparse.GetNonzeroElements().items():
            out[idx % n_bits] = float(cnt)
        return out


def _maccs(mol) -> np.ndarray:
    return _bits_to_array(MACCSkeys.GenMACCSKeys(mol), 167)


def _avalon(mol, n_bits: int = 1024) -> np.ndarray:
    return _bits_to_array(pyAvalonTools.GetAvalonFP(mol, nBits=n_bits), n_bits)


# --- tam RDKit tanimlayici seti -----------------------------------------

_DESC_NAMES: list[str] | None = None


def full_descriptor_names() -> list[str]:
    """RDKit'in sagladigi tum tanimlayici adlari (~210)."""
    global _DESC_NAMES
    if _DESC_NAMES is None:
        probe = Chem.MolFromSmiles("CCO")
        _DESC_NAMES = sorted(Descriptors.CalcMolDescriptors(probe).keys())
    return _DESC_NAMES


def full_descriptor_matrix(smiles_list) -> np.ndarray:
    """N x ~217 tam RDKit tanimlayici matrisi.

    Bazi tanimlayicilar sorunlu deger uretir ve bu SESSIZCE egitimi bozar:
      - BCUT2D_* ve *PartialCharge aileleri (12 tanimlayici) bazi molekullerde
        Gasteiger yukleri hesaplanamadigi icin NaN/inf dondurur
      - Ipc kombinatoryal buyudugu icin 1e41 mertebesine cikar

    Sonlu olmayan degerler burada NaN olarak BIRAKILIR (0 YAPILMAZ): "bilinmiyor"u
    "sifir" gibi davranmak yanlis olur, cunku 0 bu tanimlayicilarin olcek
    araliginda anlamli bir degerdir. Doldurma (train medyani), olcekleme ve agir
    kuyruk donusumu `prepare_matrix` icinde, SADECE train bolumunden yapilir.
    """
    names = full_descriptor_names()
    out = np.zeros((len(smiles_list), len(names)), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Gecersiz SMILES: {smi}")
        d = Descriptors.CalcMolDescriptors(mol)
        out[i] = [d.get(n, np.nan) for n in names]
    out[~np.isfinite(out)] = np.nan
    return out


# --- tanimlayici aileleri (ablasyon analizi icin) -----------------------
# 217 RDKit tanimlayicisi anlamli gruplara ayrilir. Amac: "tanimlayicilar
# yardim ediyor" ifadesini "HANGI tanimlayicilar yardim ediyor" haline getirmek.
#
# En buyuk aile `fr_*` (85 kalem): molekuldeki fonksiyonel gruplarin sayimlari
# (fr_nitro, fr_epoxide, fr_aniline, fr_azo, fr_halogen...). Bunlar
# toksikolojide onlarca yildir kullanilan klasik "yapisal uyari" (structural
# alert) listesidir ve projenin hata analizinde ADI GECEN ama modele hic
# verilmemis bilgidir.
_FAMILY_PATTERNS: list[tuple[str, str]] = [
    ("alerts",         r"^fr_"),
    ("surface_vsa",    r"^(PEOE_VSA|SMR_VSA|SlogP_VSA|EState_VSA|VSA_EState)"),
    ("charge",         r"(PartialCharge|^BCUT2D_)"),
    ("topological",    r"^(Chi|Kappa|BalabanJ|BertzCT|HallKierAlpha|Ipc|AvgIpc|Phi)"),
    ("estate",         r"EStateIndex"),
    ("lipophilicity",  r"^(MolLogP|MolMR|TPSA|qed|LabuteASA)$"),
    ("constitutional", r"^(MolWt|ExactMolWt|HeavyAtomMolWt|HeavyAtomCount|"
                       r"NumValenceElectrons|NumRadicalElectrons|NumH|Num[AHRS]|"
                       r"Ring|FractionCSP3|NOCount|NHOHCount|SPS|MaxAbsE|MinAbsE)"),
]

# Projenin ORIJINAL 6 tanimlayicisi — doyum egrisinde referans nokta olarak
# kullanilir (src/features.py: DESCRIPTOR_NAMES ile ayni kavramlar).
ORIGINAL_SIX = ["MolWt", "MolLogP", "TPSA", "RingCount", "NumHDonors", "NumHAcceptors"]


def descriptor_families() -> dict[str, list[str]]:
    """Tanimlayici adi -> aile eslemesi. Hicbir desene uymayanlar 'other'a duser."""
    names = full_descriptor_names()
    out: dict[str, list[str]] = {fam: [] for fam, _ in _FAMILY_PATTERNS}
    out["other"] = []
    assigned: set[str] = set()
    for fam, patt in _FAMILY_PATTERNS:
        rx = re.compile(patt)
        for n in names:
            if n not in assigned and rx.search(n):
                out[fam].append(n)
                assigned.add(n)
    out["other"] = [n for n in names if n not in assigned]
    return {k: v for k, v in out.items() if v}


def descriptor_health(X_raw: np.ndarray) -> "list[dict]":
    """Tanimlayici bazinda veri kalitesi raporu (raporda tablolamak icin)."""
    names = full_descriptor_names()
    rows = []
    for j, n in enumerate(names):
        col = X_raw[:, j]
        finite = np.isfinite(col)
        rows.append({
            "descriptor": n,
            "nan_rate": float(1.0 - finite.mean()),
            "max_abs": float(np.abs(col[finite]).max()) if finite.any() else np.nan,
        })
    return rows


# --- temsil kayit defteri -----------------------------------------------

@dataclass(frozen=True)
class Representation:
    name: str
    kind: str          # "fp_binary" | "fp_count" | "special" | "descriptor"
    dim: int
    note: str          # raporda kullanilacak tek satirlik aciklama


def _make_registry() -> dict[str, tuple[Representation, object]]:
    """Ad -> (meta, uretici fonksiyon) eslemesi. Uretici: smiles_list -> N x d matris."""
    reg: dict[str, tuple[Representation, object]] = {}

    def add(meta: Representation, fn):
        reg[meta.name] = (meta, fn)

    def binary_builder(gen, n_bits):
        def build(smiles_list):
            out = np.zeros((len(smiles_list), n_bits), dtype=np.uint8)
            for i, smi in enumerate(smiles_list):
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f"Gecersiz SMILES: {smi}")
                out[i] = _fp_binary(gen, mol, n_bits)
            return out
        return build

    def count_builder(gen, n_bits):
        def build(smiles_list):
            out = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
            for i, smi in enumerate(smiles_list):
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f"Gecersiz SMILES: {smi}")
                out[i] = _fp_count(gen, mol, n_bits)
            return out
        return build

    # --- Morgan yaricap taramasi (bit sayisi sabit 2048) ---
    for r in (1, 2, 3):
        add(
            Representation(
                f"morgan_r{r}_2048", "fp_binary", 2048,
                f"Morgan yaricap {r}, 2048 bit, ikili"
                + (" (MEVCUT TEMEL)" if r == 2 else ""),
            ),
            binary_builder(_morgan(r, 2048), 2048),
        )

    # --- Morgan bit sayisi taramasi (yaricap sabit 2) ---
    for nb in (1024, 4096):
        add(
            Representation(
                f"morgan_r2_{nb}", "fp_binary", nb,
                f"Morgan yaricap 2, {nb} bit, ikili (hash cakismasi etkisi)",
            ),
            binary_builder(_morgan(2, nb), nb),
        )

    # --- sayim tabanli Morgan ---
    add(
        Representation(
            "morgan_r2_2048_count", "fp_count", 2048,
            "Morgan r2 2048, SAYIM: alt-yapi kac kez geciyor (var/yok degil)",
        ),
        count_builder(_morgan(2, 2048), 2048),
    )

    # --- FCFP: farmakofor invaryantlari ---
    add(
        Representation(
            "fcfp_r2_2048", "fp_binary", 2048,
            "Feature-Morgan (FCFP) r2 2048: atom kimligi yerine farmakofor tipi",
        ),
        binary_builder(_morgan(2, 2048, features=True), 2048),
    )

    # --- atom-pair: TOPOLOJIK MESAFE kodlar ---
    add(
        Representation(
            "atompair_2048", "fp_binary", 2048,
            "Atom-pair: atom cifti + aralarindaki topolojik mesafe (kayip topoloji testi)",
        ),
        binary_builder(rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), 2048),
    )
    add(
        Representation(
            "atompair_2048_count", "fp_count", 2048,
            "Atom-pair, sayim tabanli",
        ),
        count_builder(rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048), 2048),
    )

    # --- topological torsion: 4-atom dizileri ---
    add(
        Representation(
            "torsion_2048", "fp_binary", 2048,
            "Topological torsion: 4 atomluk yollar (yerel bukulme/dizilim)",
        ),
        binary_builder(
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048), 2048
        ),
    )

    # --- RDKit yol tabanli parmak izi ---
    add(
        Representation(
            "rdkitfp_2048", "fp_binary", 2048,
            "RDKit yol tabanli parmak izi (alternatif hash semasi)",
        ),
        binary_builder(rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048), 2048),
    )

    # --- MACCS: 167 tanimli yapisal anahtar ---
    add(
        Representation(
            "maccs_167", "special", 167,
            "MACCS: 167 elle tanimlanmis yapisal anahtar (yorumlanabilir, kucuk)",
        ),
        lambda smiles_list: np.stack(
            [_maccs(Chem.MolFromSmiles(s)) for s in smiles_list]
        ).astype(np.uint8),
    )

    # --- Avalon ---
    add(
        Representation(
            "avalon_1024", "special", 1024,
            "Avalon parmak izi 1024 bit (bagimsiz kiyas)",
        ),
        lambda smiles_list: np.stack(
            [_avalon(Chem.MolFromSmiles(s)) for s in smiles_list]
        ).astype(np.uint8),
    )

    # --- tam tanimlayici seti (parmak izi YOK, sadece global ozellikler) ---
    n_desc = len(full_descriptor_names())
    add(
        Representation(
            "desc_full", "descriptor", n_desc,
            f"Tam RDKit tanimlayici seti ({n_desc} adet), parmak izi yok",
        ),
        full_descriptor_matrix,
    )

    return reg


_REGISTRY: dict[str, tuple[Representation, object]] | None = None


def registry() -> dict[str, tuple[Representation, object]]:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _make_registry()
    return _REGISTRY


def list_representations() -> list[Representation]:
    return [meta for meta, _ in registry().values()]


def build_representation(name: str, smiles_list) -> np.ndarray:
    """Ad ile ham temsil matrisi uretir (olceklenmemis)."""
    if name not in registry():
        raise KeyError(f"Bilinmeyen temsil: {name}. Mevcut: {sorted(registry())}")
    meta, fn = registry()[name]
    X = np.asarray(fn(list(smiles_list)))
    if X.shape[1] != meta.dim:
        raise AssertionError(
            f"{name}: beklenen boyut {meta.dim}, uretilen {X.shape[1]}"
        )
    return X


# --- kombinasyon destegi + ham matris onbellegi --------------------------
COMBO_SEP = "+"

_RAW_CACHE: dict[str, np.ndarray] = {}


def build_raw_cached(name: str, smiles_list) -> np.ndarray:
    """Ham temsili bir kez uretip saklar.

    Gerekcesi: `desc_full` 7.551 molekul icin ~140 saniye suruyor. Tam deneyde
    ayni temsil 10 kez (2 protokol x 5 seed) hazirlanacagi icin onbellek
    olmadan yalnizca ozellik hesabi ~25 dakika bosa giderdi. Hazirlama
    (olcekleme/doldurma) train bolumune bagli oldugu icin onbelleklenmez;
    yalnizca HAM matris saklanir.
    """
    if name not in _RAW_CACHE:
        _RAW_CACHE[name] = build_representation(name, smiles_list)
    return _RAW_CACHE[name]


def build_prepared(name: str, smiles_list, train_idx: np.ndarray) -> np.ndarray:
    """Temsil adi -> modele hazir matris. 'a+b' sozdizimi kombinasyon demektir.

    Olcekleme/doldurma her cagrida YENIDEN, verilen train_idx'ten yapilir;
    boylece her bolme icin istatistikler dogru bolumden gelir.
    """
    reg = registry()
    blocks = []
    for part in name.split(COMBO_SEP):
        if part not in reg:
            raise KeyError(f"Bilinmeyen temsil parcasi: {part} (tam ad: {name})")
        meta, _ = reg[part]
        raw = build_raw_cached(part, smiles_list)
        blocks.append(prepare_matrix(raw, train_idx, meta.kind))
    if len(blocks) == 1:
        return blocks[0]
    return np.hstack(blocks).astype(np.float32)


# --- train-only olcekleme ve varyans filtresi ---------------------------

HEAVY_TAIL_THRESHOLD = 1e4


def prepare_matrix(
    X_raw: np.ndarray,
    train_idx: np.ndarray,
    kind: str,
    clip: float = 10.0,
) -> np.ndarray:
    """Ham temsili modele verilebilir hale getirir. TUM istatistikler SADECE train'den.

    Sira (tanimlayicilar icin):
      1. Agir kuyruk donusumu. Train'de max|x| > 1e4 olan kolonlara isaretli log
         (sign(x)*log1p(|x|)) uygulanir. Gerekcesi: Ipc 1e41'e cikiyor; tek bir uc
         deger z-skorunu domine edip kolondaki diger tum bilgiyi ~0'a cokertir.
         Esik train'den belirlenir, boylece test bilgisi sizmaz.
      2. Eksik deger doldurma. NaN'lar train MEDYANI ile doldurulur (ortalama
         degil: tanimlayici dagilimlari carpik). Tamami train'de NaN olan kolonlar
         0 ile doldurulur ve adim 3'te zaten atilir.
      3. Sifir varyansli kolonlari atma. Train'de varyansi olmayan kolon bilgi
         tasimaz ve z-skorlamada 0/0 uretir.
      4. Train z-skoru, ardindan [-clip, clip] kirpmasi (kalan uc degerler icin).

    fp_binary : zaten 0/1 -> sadece sifir varyansli kolonlar atilir
    fp_count  : log1p (sayimlar carpik) -> z-skor -> kirpma
    descriptor: yukaridaki tam sira
    """
    X = np.asarray(X_raw, dtype=np.float64)

    if kind == "fp_count":
        X = np.log1p(X)

    # --- 1. agir kuyruk donusumu (sadece tanimlayicilar) ---
    if kind == "descriptor":
        with np.errstate(invalid="ignore"):
            tr_absmax = np.nanmax(np.abs(X[train_idx]), axis=0)
        tr_absmax = np.nan_to_num(tr_absmax, nan=0.0)
        heavy = tr_absmax > HEAVY_TAIL_THRESHOLD
        if heavy.any():
            X[:, heavy] = np.sign(X[:, heavy]) * np.log1p(np.abs(X[:, heavy]))

    # --- 2. NaN doldurma: train medyani ---
    if np.isnan(X).any():
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(X[train_idx], axis=0)
        med = np.nan_to_num(med, nan=0.0)
        nan_pos = np.isnan(X)
        X[nan_pos] = np.take(med, np.where(nan_pos)[1])

    # --- 3. sifir varyansli kolonlari at (train'e gore) ---
    tr = X[train_idx]
    sd = tr.std(axis=0)
    keep = sd > 1e-12
    if not keep.any():
        raise ValueError("Train bolumunde hicbir kolonda varyans yok.")
    X, tr, sd = X[:, keep], tr[:, keep], sd[keep]

    # --- 4. z-skor + kirpma ---
    if kind in ("fp_count", "descriptor"):
        mu = tr.mean(axis=0)
        X = (X - mu) / sd
        X = np.clip(X, -clip, clip)

    return X.astype(np.float32)
