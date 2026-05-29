"""Side-effect severity mapping (RQ3, RQ7).

Maps a side-effect NAME to an ordinal severity category. This is a documented,
auditable keyword heuristic — explicitly NOT a clinical gold standard. It is
designed to be:
  * transparent (every rule is visible and testable)
  * replaceable (swap in an expert-curated CUI->severity map via `load_map`)
  * conservative (when unsure, it does NOT downgrade; default is "moderate")

The point for RQ3 is to show, with evidence, that the rare tail contains
clinically serious outcomes (cancer, organ failure, fatal events) — so calling
them "outliers" hides a safety decision. For RQ7 it provides the per-label
severity weight that severity-weighted evaluation consumes.

For a publication, replace the heuristic with a MedDRA-PT -> IME (Important
Medical Event) list or an expert panel mapping; this module's interface stays
the same.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from .config import SEVERITY_CATEGORIES, SEVERITY_WEIGHTS

# Ordered most-serious-first so the first match wins.
_RULES: list[tuple[str, str]] = [
    # fatal / life-threatening
    ("fatal", r"death|fatal|mortalit|cardiac arrest|respiratory arrest|"
              r"anaphyla|asystole|sudden death"),
    # severe / organ failure / oncology / catastrophic
    ("severe", r"cancer|carcinoma|neoplasm|malignan|lymphoma|leukaem|leukem|"
               r"sarcoma|melanoma|metasta|"
               r"blastoma|glioma|myeloma|mesotheli|carcinoid|tumou?r malignant|"
               r"failure|necros|cirrhos|"
               r"haemorrhage|hemorrhage|infarct|embolism|stroke|"
               r"sepsis|septic|coma|toxic epiderm|necrolys|"
               r"perforat|gangrene|agranulocyt|aplas|"
               r"stevens|seizure|status epilepticus"),
    # serious
    ("serious", r"pneumon|respiratory|pulmonary|hypoxia|pleural|"
                r"arrhythm|tachycard|bradycard|cardiac|myocard|"
                r"hepat|liver|renal|kidney|nephro|"
                r"pancreatit|thrombo|embol|ulcer|"
                r"psychos|suicid|hallucinat|delirium|"
                r"anaemia|anemia|thrombocytopen|neutropen|leukopen|"
                r"hypertens|hypotens|syncop|edema|oedema"),
    # moderate
    ("moderate", r"infection|fever|pyrexia|vomit|emesis|diarrh|dehydrat|"
                 r"hyperglyc|hypoglyc|hypokal|hyperkal|hyponatr|"
                 r"rash|urticaria|dermatitis|fracture|vertigo|migraine|"
                 r"depression|anxiety|insomnia|tremor|weight"),
    # mild
    ("mild", r"nausea|dizz|headache|fatigue|asthenia|somnolen|"
             r"constipat|dyspepsia|pruritus|itch|dry mouth|"
             r"pain\b|ache|cough|rhinitis|malaise|flush"),
]

_COMPILED = [(cat, re.compile(pat, re.I)) for cat, pat in _RULES]

_DEFAULT_CATEGORY = "moderate"  # conservative when no rule matches


def severity_of(name: str) -> str:
    """Return the ordinal severity category for a side-effect name."""
    if not name or not isinstance(name, str):
        return _DEFAULT_CATEGORY
    for cat, rx in _COMPILED:
        if rx.search(name):
            return cat
    return _DEFAULT_CATEGORY


def severity_weight_of(name: str) -> float:
    return SEVERITY_WEIGHTS[severity_of(name)]


def build_severity_vectors(label_names: list[str]) -> dict:
    """Given the ordered label vocabulary (names), return parallel arrays:
        categories: list[str]   length L
        weights:    list[float] length L
    plus a category histogram for the RQ3 table.
    """
    cats = [severity_of(n) for n in label_names]
    weights = [SEVERITY_WEIGHTS[c] for c in cats]
    hist = {c: cats.count(c) for c in SEVERITY_CATEGORIES}
    return {"categories": cats, "weights": weights, "histogram": hist}


def load_map(path: Path) -> Optional[dict]:
    """Load an expert-curated {se_id_or_name: severity_category} JSON, if present.
    Lets a publication swap the heuristic for a vetted mapping without code
    changes elsewhere."""
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    # validate categories
    bad = {v for v in raw.values() if v not in SEVERITY_CATEGORIES}
    if bad:
        raise ValueError(f"severity map has unknown categories: {bad}")
    return raw


def serious_mask(label_names: list[str], floor: str = "serious") -> list[bool]:
    """Boolean mask of labels at-or-above a severity floor (default 'serious').
    Used by RQ3 to count how many serious labels a threshold would delete."""
    floor_idx = SEVERITY_CATEGORIES.index(floor)
    return [SEVERITY_CATEGORIES.index(severity_of(n)) >= floor_idx for n in label_names]
