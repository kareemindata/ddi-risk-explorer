"""Data: DrugBank DDI pairs, molecular graphs, enzyme-mechanism features, warm/cold splits."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from .graph import mol_to_graph

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[2]
CYPS = ["CYP1A2", "CYP2C19", "CYP2C9", "CYP2D6", "CYP3A4"]
SUBCYPS = ["CYP2C9", "CYP2D6", "CYP3A4"]


def _ikey(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.inchi.MolToInchiKey(m)[:14] if m else None


class DDIDataset:
    """Loads DrugBank interacting pairs restricted to drugs with a valid molecular graph AND enzyme data,
    builds positives (interactions) + sampled negatives, molecular graphs, and directional enzyme features."""

    def __init__(self, require_enzyme: bool = True):
        inhib = json.load(open(ROOT / "data/external/tdc_cyp/inhib_by_ikey.json"))
        subs = json.load(open(ROOT / "data/external/tdc_cyp/subs_by_ikey.json"))
        db = pd.read_csv(ROOT / "data/drugbank.tab", sep="\t")
        db["ID1"] = db.ID1.str.strip('"'); db["ID2"] = db.ID2.str.strip('"')
        smi = {}
        for c, s in [("ID1", "X1"), ("ID2", "X2")]:
            for d, x in zip(db[c], db[s]):
                smi.setdefault(d, str(x).strip('"'))
        # keep drugs with graph (+enzyme data if required)
        self.graphs, ik = {}, {}
        for d, s in smi.items():
            g = mol_to_graph(s)
            if g is None:
                continue
            k = _ikey(s)
            if require_enzyme and not (k and any(k in inhib[c] for c in CYPS)):
                continue
            self.graphs[d], ik[d] = g, k
        self.drugs = sorted(self.graphs)
        self.didx = {d: i for i, d in enumerate(self.drugs)}
        n = len(self.drugs)
        self.INH = np.zeros((n, len(CYPS)), np.float32)
        self.SUB = np.zeros((n, len(SUBCYPS)), np.float32)
        for d, i in self.didx.items():
            for j, c in enumerate(CYPS):
                self.INH[i, j] = inhib[c].get(ik[d], 0)
            for j, c in enumerate(SUBCYPS):
                self.SUB[i, j] = subs[c].get(ik[d], 0)
        self._subix = [CYPS.index(c) for c in SUBCYPS]
        # positive interacting pairs (unordered, among kept drugs)
        db = db[db.ID1.isin(self.didx) & db.ID2.isin(self.didx)]
        pos = set()
        for a, b in zip(db.ID1, db.ID2):
            if a != b:
                pos.add(frozenset((self.didx[a], self.didx[b])))
        self.positives = [tuple(p) for p in pos]
        self.interacting = pos
        self.enz_dim = 2 * len(SUBCYPS) + len(CYPS) + 3

    # -- enzyme directional pair features --
    def enzyme_features(self, pairs: np.ndarray) -> np.ndarray:
        a, b = pairs[:, 0], pairs[:, 1]
        ab = self.INH[a][:, self._subix] * self.SUB[b]
        ba = self.INH[b][:, self._subix] * self.SUB[a]
        both = self.INH[a] * self.INH[b]
        tot = np.stack([ab.sum(1), ba.sum(1), np.maximum(ab, ba).sum(1)], 1)
        return np.concatenate([ab, ba, both, tot], 1).astype(np.float32)

    # -- negative sampling among an allowed drug set --
    def _sample_neg(self, allowed: list[int], k: int, rng) -> list[tuple]:
        a = np.array(allowed); have = self.interacting; out = []
        while len(out) < k:                                   # batched sampling for large scale
            aa = a[rng.integers(0, len(a), k)]; bb = a[rng.integers(0, len(a), k)]
            for i, j in zip(aa, bb):
                if i != j and frozenset((int(i), int(j))) not in have:
                    out.append((int(i), int(j)))
                    if len(out) >= k:
                        break
        return out

    def warm_split(self, seed: int, test_frac=0.2, neg_ratio=1):
        """Transductive: split PAIRS; drugs may appear in both train and test."""
        rng = np.random.default_rng(seed)
        pos = list(self.positives); rng.shuffle(pos)
        ncut = int((1 - test_frac) * len(pos))
        trp, tep = pos[:ncut], pos[ncut:]
        alldr = list(range(len(self.drugs)))
        trn = self._sample_neg(alldr, neg_ratio * len(trp), rng)
        ten = self._sample_neg(alldr, neg_ratio * len(tep), rng)
        return self._pack(trp, trn, tep, ten)

    def cold_split(self, seed: int, test_frac=0.3, neg_ratio=1):
        """Inductive: split DRUGS; test pairs use only unseen drugs (both test)."""
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(self.drugs)); cut = int((1 - test_frac) * len(self.drugs))
        trd, ted = set(perm[:cut].tolist()), set(perm[cut:].tolist())
        trp = [p for p in self.positives if p[0] in trd and p[1] in trd]
        tep = [p for p in self.positives if p[0] in ted and p[1] in ted]
        trn = self._sample_neg(list(trd), neg_ratio * len(trp), rng)
        ten = self._sample_neg(list(ted), neg_ratio * len(tep), rng)
        return self._pack(trp, trn, tep, ten)

    def _pack(self, trp, trn, tep, ten):
        Xtr = np.array(trp + trn); ytr = np.array([1] * len(trp) + [0] * len(trn), np.float32)
        Xte = np.array(tep + ten); yte = np.array([1] * len(tep) + [0] * len(ten), np.float32)
        return {"train_pairs": Xtr, "train_y": ytr, "test_pairs": Xte, "test_y": yte}
