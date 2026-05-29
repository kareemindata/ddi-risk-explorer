"""Long-tail DDI side-effect research system.

An evidence-generating framework: every research question (RQ1-RQ7) is answered
by code, data, metrics, and reproducible experiments — not by opinion. See
README.md in this package for the RQ -> module -> evidence map.

Pipeline order (each gated by the previous):
    0. config / reproducibility          -> config.py
    1. data foundation & auditability     -> phase0_data_gate.py   (HARD GATE)
    2. threshold sensitivity (RQ2)        -> metrics.py + driver
    3. outlier-framing evidence (RQ3)     -> severity.py
    4. benchmark vs realistic (RQ4)       -> (uses Layer 1 splits)
    5. long-tail modeling (RQ5)           -> models.py + losses.py
    6. disproportionality (RQ6)           -> disproportionality.py
    7. severity-weighted eval (RQ7)       -> metrics.py + severity.py
    8. evidence report                    -> rq_report.py
"""

from .config import ResearchConfig, set_global_seed, reproducibility_report
from .phase0_data_gate import run_phase0, DataGateError, DataCard

__all__ = [
    "ResearchConfig",
    "set_global_seed",
    "reproducibility_report",
    "run_phase0",
    "DataGateError",
    "DataCard",
]
