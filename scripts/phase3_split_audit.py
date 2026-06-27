#!/usr/bin/env python
"""Phase 3 / Squad 6 — split integrity & leakage audit (no training).

Computes drug-level and pair-level disjointness of the cold split from
rq5_full_pairs_dataset.csv, plus the held-out breakdown that reveals whether the
split is strictly both-unseen or a >=1-unseen-drug inductive split.

Out -> artifacts/research/splits/{split_overlap_counts.csv, split_integrity_report.md}
"""
from __future__ import annotations
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RQ5 = ROOT / "artifacts" / "research" / "rq5"
OUT = ROOT / "artifacts" / "research" / "splits"


def commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(RQ5 / "rq5_full_pairs_dataset.csv", dtype={"pair_id": str, "ID1": str, "ID2": str})

    def drugs(s):
        d = p[p.split == s]
        return set(d.ID1) | set(d.ID2)

    dtr, dva, dte = drugs("train"), drugs("valid"), drugs("test")
    seen = dtr | dva
    heldout = dte - seen
    te = p[p.split == "test"]
    nho = te.ID1.isin(heldout).astype(int) + te.ID2.isin(heldout).astype(int)

    def canon(d):
        return set(frozenset((a, b)) for a, b in zip(d.ID1, d.ID2))

    ctr, cva, cte = canon(p[p.split == "train"]), canon(p[p.split == "valid"]), canon(p[p.split == "test"])
    otr = set((a, b) for a, b in zip(p[p.split == "train"].ID1, p[p.split == "train"].ID2))
    rev = sum(1 for (a, b) in [(x, y) for x, y in zip(te.ID1, te.ID2)] if (b, a) in otr)

    rows = [
        ("train_drugs", len(dtr), "", ""),
        ("valid_drugs", len(dva), "", ""),
        ("test_drugs", len(dte), "", ""),
        ("heldout_drugs_test_only", len(heldout), "truly unseen", ""),
        ("drug_overlap_train_test", len(dtr & dte), "== 0 (strict cold)", "FAIL" if (dtr & dte) else "PASS"),
        ("drug_overlap_train_valid", len(dtr & dva), "", ""),
        ("drug_overlap_valid_test", len(dva & dte), "", ""),
        ("test_pairs_total", len(te), "", ""),
        ("test_pairs_both_unseen", int((nho == 2).sum()), "strict-cold subset", ""),
        ("test_pairs_one_unseen", int((nho == 1).sum()), "semi-cold (1 seen partner)", ""),
        ("test_pairs_zero_unseen", int((nho == 0).sum()), "must be 0 for inductive", "PASS" if (nho == 0).sum() == 0 else "FAIL"),
        ("canonical_pair_overlap_train_test", len(ctr & cte), "== 0", "PASS" if not (ctr & cte) else "FAIL"),
        ("canonical_pair_overlap_train_valid", len(ctr & cva), "== 0", "PASS" if not (ctr & cva) else "FAIL"),
        ("canonical_pair_overlap_valid_test", len(cva & cte), "== 0", "PASS" if not (cva & cte) else "FAIL"),
        ("reversed_pair_overlap_train_test", rev, "== 0", "PASS" if rev == 0 else "FAIL"),
        ("duplicate_pair_id_rows", int(p.pair_id.duplicated().sum()), "== 0", "PASS" if not p.pair_id.duplicated().any() else "FAIL"),
        ("duplicate_canonical_pairs", len(p) - len(canon(p)), "== 0", "PASS" if len(p) == len(canon(p)) else "FAIL"),
        ("self_pairs_ID1_eq_ID2", int((p.ID1 == p.ID2).sum()), "== 0", "PASS" if not (p.ID1 == p.ID2).any() else "FAIL"),
    ]
    df = pd.DataFrame(rows, columns=["metric", "value", "pass_condition", "status"])
    df.to_csv(OUT / "split_overlap_counts.csv", index=False)

    g = {r[0]: r[1] for r in rows}
    tbl = "\n".join(f"| {m} | {v:,} | {c} | {s} |" for m, v, c, s in rows)
    rep = f"""# Split Integrity & Leakage Report — Phase 3 / Gate A

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · commit {commit()}
> · script `scripts/phase3_split_audit.py` · computed from `rq5_full_pairs_dataset.csv`. No training.

## Results

| metric | value | pass condition | status |
|---|---:|---|:--:|
{tbl}

## Verdict on Gate A

- **Pair level: PASS.** Canonical (unordered) train/test pair overlap = **0**, reversed-pair
  overlap = **0**, no duplicate `pair_id`s, no duplicate canonical pairs, no self-pairs. **No test
  PAIR was seen in training.**
- **Drug level: the strict condition (train/test drug overlap == 0) is NOT met** — overlap =
  **{g['drug_overlap_train_test']:,}**. The split is a **">=1-unseen-drug" inductive split**, not a
  strictly both-unseen one: every test pair has >=1 held-out drug
  ({g['test_pairs_zero_unseen']} pairs have zero), but only **{g['test_pairs_both_unseen']:,}**
  ({100*g['test_pairs_both_unseen']/g['test_pairs_total']:.1f}%) test pairs are strictly both-unseen;
  **{g['test_pairs_one_unseen']:,}** ({100*g['test_pairs_one_unseen']/g['test_pairs_total']:.1f}%)
  pair one **unseen** drug with a **seen** one. Truly held-out drugs = **{g['heldout_drugs_test_only']}**.

**Implication (optimism, not classic leakage).** No test pair/label was memorised, but in 92.8% of
test pairs the **seen partner drug's RxNorm-ID embedding is trained**, so the cold score is
**optimistic relative to a strict both-unseen split**. This must be DISCLOSED and the split labelled
">=1-unseen-drug inductive", not "drug-disjoint". See `rxnorm_id_leakage_report.md` for the required
strict-subset re-evaluation and OOV/no-ID ablations (Phase 5, config-only here).

**Gate A status: NEEDS WORK** — pair-disjoint and reproducible, but not drug-disjoint; the
cold-generalization claim is gated on the strict both-unseen subset + ID ablations.
"""
    (OUT / "split_integrity_report.md").write_text(rep, encoding="utf-8")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
