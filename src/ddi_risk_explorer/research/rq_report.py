"""Evidence-based research-question report generator (RQ1-RQ7).

Enforces the user's required answer shape for every research question:

    RQ / Hypothesis / Experiment / Metrics / Key Results / Evidence /
    Answer / Limitations / Next Step

A section of the pipeline fills an RQAnswer; this module renders the structured
record to Markdown + JSON so the final thesis-level report is generated FROM
results, not written by hand. An RQAnswer with no `key_results` is rejected —
you cannot "answer" an RQ without computed evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


class UnsupportedAnswer(RuntimeError):
    """Raised when an RQ answer carries no computed evidence."""


@dataclass
class RQAnswer:
    rq_id: str                       # "RQ1"..."RQ7"
    question: str
    hypothesis: str
    experiment: str                  # what code/experiment produced the evidence
    metrics: list[str] = field(default_factory=list)
    key_results: dict = field(default_factory=dict)   # MUST be non-empty
    evidence_artifacts: list[str] = field(default_factory=list)  # csv/png paths
    answer: str = ""
    limitations: str = ""
    next_step: str = ""
    addendum: str = ""   # extra labeled markdown sections (e.g. scope boundary)

    def validate(self) -> None:
        if not self.key_results:
            raise UnsupportedAnswer(
                f"{self.rq_id} has no key_results — an RQ cannot be answered "
                "without computed evidence. Run the experiment first."
            )
        if not self.answer:
            raise UnsupportedAnswer(f"{self.rq_id} has results but no written answer.")

    def to_markdown(self) -> str:
        kr = "\n".join(f"  - {k}: {v}" for k, v in self.key_results.items())
        arts = "\n".join(f"  - `{a}`" for a in self.evidence_artifacts) or "  - (none)"
        return (
            f"### {self.rq_id} — {self.question}\n\n"
            f"**Hypothesis.** {self.hypothesis}\n\n"
            f"**Experiment.** {self.experiment}\n\n"
            f"**Metrics.** {', '.join(self.metrics)}\n\n"
            f"**Key results.**\n{kr}\n\n"
            f"**Evidence artifacts.**\n{arts}\n\n"
            f"**Answer (evidence-based).** {self.answer}\n\n"
            f"**Limitations.** {self.limitations}\n\n"
            f"**Next step.** {self.next_step}\n"
            + (f"\n{self.addendum}\n" if self.addendum else "")
        )


@dataclass
class ThesisReport:
    title: str
    answers: list = field(default_factory=list)  # list[RQAnswer]
    conclusion: str = ""

    def add(self, ans: RQAnswer) -> None:
        ans.validate()
        self.answers.append(ans)

    def to_markdown(self) -> str:
        parts = [f"# {self.title}\n"]
        parts.append("> Every section below is generated from computed results. "
                     "An RQ with no evidence is rejected by `RQAnswer.validate()`.\n")
        for a in self.answers:
            parts.append(a.to_markdown())
            parts.append("\n---\n")
        if self.conclusion:
            parts.append("## Thesis-level conclusion\n")
            parts.append(self.conclusion)
        return "\n".join(parts)

    def save(self, reports_dir: Path) -> tuple[Path, Path]:
        reports_dir.mkdir(parents=True, exist_ok=True)
        md = reports_dir / "thesis_report.md"
        js = reports_dir / "thesis_report.json"
        md.write_text(self.to_markdown(), encoding="utf-8")
        js.write_text(json.dumps(
            {"title": self.title,
             "answers": [asdict(a) for a in self.answers],
             "conclusion": self.conclusion},
            indent=2, default=str), encoding="utf-8")
        return md, js


# A registry of the seven research questions with their fixed wording, so a
# section only has to supply the computed parts (results/answer/limitations).
RQ_CATALOG: dict[str, dict] = {
    "RQ1": {
        "question": "Is the dataset complete, version-pinned, auditable, and "
                    "clinically interpretable?",
        "hypothesis": "The current PyTDC TwoSides cache is degenerate and "
                      "non-auditable, so it must be replaced before modeling.",
    },
    "RQ2": {
        "question": "Is frequency thresholding legitimate for sensitive "
                    "healthcare data?",
        "hypothesis": "Raw-frequency thresholding inflates headline metrics "
                      "while deleting the clinically important tail; it is "
                      "legitimate only as a documented sensitivity analysis.",
    },
    "RQ3": {
        "question": "Should rare side effects be called 'outliers'?",
        "hypothesis": "The rare tail contains real serious ADRs (cancer, organ "
                      "failure, fatal events), so 'outlier' mislabels a clinical "
                      "safety decision as data cleaning.",
    },
    "RQ4": {
        "question": "Is clean benchmark-only research scientifically sufficient?",
        "hypothesis": "Clean-benchmark performance does not transfer to "
                      "cold-drug / temporal / rare-label settings; it is valid "
                      "for methods comparison but insufficient for clinical claims.",
    },
    "RQ5": {
        "question": "Can long-tail learning preserve rare side effects instead "
                    "of removing them?",
        "hypothesis": "Keeping the full label space with band-stratified "
                      "decoupled heads + tail-aware loss beats deletion, "
                      "especially on the mid/rare bands.",
    },
    "RQ6": {
        "question": "Should disproportionality replace raw frequency as the "
                    "filtering criterion?",
        "hypothesis": "Disproportionality (PRR/ROR/IC025) flags rare-but-real "
                      "signals that a frequency cut deletes; it is the stronger "
                      "scientific inclusion rule.",
    },
    "RQ7": {
        "question": "Does severity-weighted evaluation change which model is "
                    "'best'?",
        "hypothesis": "Models that look strong on macro-AUROC miss serious rare "
                      "ADRs; severity-weighted ranking selects a different, "
                      "safer model.",
    },
}


def new_answer(rq_id: str, **computed) -> RQAnswer:
    """Construct an RQAnswer pre-filled with the catalog question/hypothesis."""
    meta = RQ_CATALOG[rq_id]
    return RQAnswer(rq_id=rq_id, question=meta["question"],
                    hypothesis=meta["hypothesis"], **computed)


# --------------------------------------------------------------------------
# Per-RQ answer persistence — so each driver writes its OWN answer file and the
# aggregator (scripts/build_thesis_report.py) composes the cumulative report.
# This is what stops drivers from overwriting one shared thesis_report.md.
# --------------------------------------------------------------------------
ANSWERS_SUBDIR = "answers"


def save_answer(ans: RQAnswer, reports_dir: Path) -> Path:
    """Validate + persist a single RQAnswer to reports_dir/answers/{rq_id}.json."""
    ans.validate()
    d = reports_dir / ANSWERS_SUBDIR
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{ans.rq_id}.json"
    out.write_text(json.dumps(asdict(ans), indent=2, default=str), encoding="utf-8")
    return out


def load_all_answers(reports_dir: Path) -> list[RQAnswer]:
    """Load every persisted RQAnswer, ordered by RQ id (RQ1, RQ2, ...)."""
    d = reports_dir / ANSWERS_SUBDIR
    if not d.exists():
        return []
    answers: list[RQAnswer] = []
    for f in sorted(d.glob("RQ*.json")):
        raw = json.loads(f.read_text(encoding="utf-8"))
        answers.append(RQAnswer(**raw))

    def _key(a: RQAnswer):
        try:
            return int(a.rq_id.replace("RQ", ""))
        except ValueError:
            return 999
    return sorted(answers, key=_key)
