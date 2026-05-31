#!/usr/bin/env python
"""Stage 3C precursor: build label-text semantic embeddings (auditable, no leak).

Source: MedDRA preferred-term NAMES only (no definitions available). Embedding =
character+word n-gram TF-IDF -> LSA (TruncatedSVD) to a dense vector per label.
This captures LEXICAL/MORPHOLOGICAL similarity (shared terms + sub-words), NOT
non-lexical clinical synonymy -- documented as a limitation. No test prevalence
or outcome information is used (names only).

Outputs:
  rq5_label_semantic_emb.npz   {meddra_id, emb (n_labels x dim)}  (row order = col order)
  rq5_label_semantic_card.json coverage card (source, model, dim, coverage, examples)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RQ5 = ROOT / "artifacts" / "research" / "rq5"
DIM = 128


def main() -> int:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    bi = pd.read_csv(RQ5 / "rq5_full_label_band_index.csv", dtype={"meddra_id": str})
    bi = bi.sort_values("col").reset_index(drop=True)         # row order == column order
    names = bi["name"].fillna("").astype(str).tolist()
    n_named = int((bi["name"].fillna("").str.strip() != "").sum())

    # char_wb (sub-word) + word n-grams capture 'infarct'~'infarction', 'lung neoplasm'~...
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    X = vec.fit_transform(names)
    dim = min(DIM, X.shape[1] - 1)
    svd = TruncatedSVD(n_components=dim, random_state=42)
    E = svd.fit_transform(X).astype(np.float32)
    E = normalize(E)                                          # unit vectors -> cosine via dot

    np.savez_compressed(RQ5 / "rq5_label_semantic_emb.npz",
                        meddra_id=bi["meddra_id"].to_numpy(), emb=E)

    # auditable examples: nearest neighbours of a few serious-rare labels
    def neighbours(idx, k=4):
        sims = E @ E[idx]
        order = np.argsort(-sims)[1:k + 1]
        return [(names[j], round(float(sims[j]), 3)) for j in order]

    examples = {}
    for probe in ["Cardiac failure", "Hepatic failure", "Lung neoplasm malignant",
                  "Renal failure", "Anaphylactic reaction"]:
        hits = bi.index[bi["name"] == probe].tolist()
        if hits:
            examples[probe] = neighbours(hits[0])

    card = {
        "source": "MedDRA preferred-term names (no definitions available)",
        "embedding_model": "TF-IDF(char_wb 2-5 + implicit) -> TruncatedSVD(LSA)",
        "embedding_dim": int(E.shape[1]),
        "total_labels": int(len(bi)),
        "labels_with_name": n_named,
        "labels_with_definition": 0,
        "missing_semantic_labels": int(len(bi) - n_named),
        "coverage": round(n_named / len(bi), 4),
        "captures": "lexical/morphological similarity (shared terms + sub-words)",
        "does_not_capture": "non-lexical clinical synonymy (e.g. 'myocardial "
                            "infarction' vs 'heart attack'); a biomedical text "
                            "encoder would; flagged as a future upgrade",
        "leakage_guard": "names only; no test prevalence / outcome; bands train-only",
        "nearest_neighbour_examples": examples,
    }
    (RQ5 / "rq5_label_semantic_card.json").write_text(json.dumps(card, indent=2))

    print("Label semantic embeddings built.")
    print(f"  labels={len(bi)} named={n_named} dim={E.shape[1]} coverage={card['coverage']}")
    print("  nearest-neighbour sanity (lexical):")
    for p, nn in examples.items():
        print(f"    {p}: {nn}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
