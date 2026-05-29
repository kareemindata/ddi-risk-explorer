"""Reproducibility + experiment configuration for the long-tail DDI research system.

Single source of truth for: random seeds, device, frequency bands, severity
categories, threshold sweep grid, disproportionality cutoffs, and output
directories. Every experiment imports from here so runs are reproducible and
comparable.

Design rule: nothing in this file reads data or trains. It only declares the
knobs. The Phase 0 gate (phase0_data_gate.py) decides whether the data is fit
to feed those knobs.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("research.config")

REPO_ROOT = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------
# Frequency bands — the spine of the long-tail study (RQ5).
# A side effect's band is decided by how many positive (drug-pair) examples
# flag it across the whole dataset. Bands are left-closed, right-open:
#   common : count >= 200
#   mid    : 50 <= count < 200
#   rare   : 10 <= count < 50
#   extreme: 1  <= count < 10
# These edges are deliberately the same family as the legacy >=200 threshold
# so the new system can be compared head-to-head with the deleted-tail baseline.
# --------------------------------------------------------------------------
FREQUENCY_BANDS: dict[str, tuple[int, int]] = {
    "common": (200, 10**12),
    "mid": (50, 200),
    "rare": (10, 50),
    "extreme": (1, 10),
}


def band_of(count: int) -> str:
    """Return the frequency-band name for a side effect with `count` positives."""
    for name, (lo, hi) in FREQUENCY_BANDS.items():
        if lo <= count < hi:
            return name
    return "extreme" if count >= 1 else "absent"


# --------------------------------------------------------------------------
# Severity categories (RQ3, RQ7). Ordinal: higher index = more serious.
# A side effect maps to exactly one category via severity.py's keyword rules
# (a documented, auditable heuristic; replaceable by an expert-curated map).
# The weight is what severity-weighted evaluation multiplies the per-label
# contribution by, so a missed "fatal" costs ~6x a missed "mild".
# --------------------------------------------------------------------------
SEVERITY_CATEGORIES: list[str] = ["mild", "moderate", "serious", "severe", "fatal"]
SEVERITY_WEIGHTS: dict[str, float] = {
    "mild": 1.0,
    "moderate": 2.0,
    "serious": 4.0,
    "severe": 5.0,
    "fatal": 6.0,
}


# --------------------------------------------------------------------------
# Threshold sweep grid (RQ2). The legacy pipeline only swept >=200..2000;
# the honest sensitivity analysis must include the aggressive low cuts where
# the tail actually lives.
# --------------------------------------------------------------------------
THRESHOLD_GRID: tuple[int, ...] = (1, 5, 10, 25, 50, 100, 200)


# --------------------------------------------------------------------------
# Disproportionality decision cutoffs (RQ6). Standard pharmacovigilance bars.
#   PRR >= 2 and a>=3   -> classic signal of disproportionate reporting (Evans 2001)
#   ROR lower 95% > 1   -> signal (Rothman/van Puijenbroek)
#   IC025 > 0           -> Bayesian signal (Bate/Noren)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DisproportionalityCutoffs:
    prr_min: float = 2.0
    prr_min_a: int = 3            # min co-occurrence count to trust the PRR
    ror_lower_ci_min: float = 1.0
    ic025_min: float = 0.0


@dataclass
class ResearchConfig:
    seed: int = 42
    device: str = "cuda"  # resolved to cpu if unavailable at runtime

    # Where every artifact (tables, plots, reports, checkpoints) lands.
    out_root: Path = field(default_factory=lambda: REPO_ROOT / "artifacts" / "research")

    # Data sources. Prefer the ingested version-pinned TWOSIDES (twosides_clean.csv
    # from scripts/fetch_twosides.py); fall back to the legacy PyTDC cache, which
    # the Phase 0 gate will (correctly) reject as degenerate.
    twosides_csv: Path = field(default_factory=lambda: (
        (REPO_ROOT / "data" / "twosides_clean.csv")
        if (REPO_ROOT / "data" / "twosides_clean.csv").exists()
        else (REPO_ROOT / "data" / "twosides.csv")
    ))
    drugbank_checkpoint: Path = field(
        default_factory=lambda: REPO_ROOT / "artifacts" / "checkpoints" / "model.pt"
    )
    # Persisted code->name map (MedDRA condition name). MUST exist for an
    # auditable run; produced by scripts/fetch_twosides.py.
    se_name_map: Path = field(
        default_factory=lambda: REPO_ROOT / "data" / "twosides_se_name_map.json"
    )

    # Modeling
    frequency_bands: dict = field(default_factory=lambda: dict(FREQUENCY_BANDS))
    threshold_grid: tuple = THRESHOLD_GRID
    disproportionality: DisproportionalityCutoffs = field(
        default_factory=DisproportionalityCutoffs
    )

    # Phase 0 minimum bars for a dataset to be declared FIT for long-tail study.
    min_unique_side_effects: int = 1000
    min_drug_pairs: int = 5000
    max_se_freq_for_broken_flag: int = 100   # if the MAX freq is below this, data is degenerate
    max_unnamed_label_fraction: float = 0.0  # zero tolerance: every label must be nameable

    def resolve_device(self):
        import torch

        if self.device == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        return self.device

    @property
    def tables_dir(self) -> Path:
        return self.out_root / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.out_root / "figures"

    @property
    def reports_dir(self) -> Path:
        return self.out_root / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.out_root, self.tables_dir, self.figures_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        # Path -> str for serialization
        return json.dumps(d, default=str, indent=2)


def set_global_seed(seed: int) -> None:
    """Seed python, numpy, and torch (CPU+CUDA) for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Determinism knobs (may slow training; acceptable for a research run).
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def reproducibility_report(cfg: ResearchConfig) -> dict:
    """Capture the environment so a run is auditable (Section 0 of the notebook)."""
    import platform
    import sys

    rep = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "seed": cfg.seed,
        "numpy": np.__version__,
    }
    try:
        import torch

        rep["torch"] = torch.__version__
        rep["cuda_available"] = torch.cuda.is_available()
        rep["device_resolved"] = cfg.resolve_device()
        if torch.cuda.is_available():
            rep["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        rep["torch"] = None
    for mod in ("sklearn", "scipy", "pandas", "torch_geometric", "rdkit"):
        try:
            m = __import__(mod)
            rep[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            rep[mod] = None
    return rep
