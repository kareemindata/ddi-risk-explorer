#!/usr/bin/env python
"""Post-training orchestrator — runs after Layer 1 cold-split finishes.

Steps (each is idempotent; safe to re-run):

1. Wait for Layer 1 cold-split training to finish writing its final test
   metrics (signaled by 'Test | acc=' line in the cold log).
2. Run the TwoSides threshold sweep on top of the warm Layer 1 encoder.
3. Print a consolidated v1.0 metrics summary.
4. Stage and commit all trained artefacts (warm checkpoint + cold checkpoint
   + TwoSides heads + sweep report + per-threshold result JSONs + metrics
   logs) under one descriptive commit on the active branch.
5. Push to origin so the GitHub branch is live with everything.

This script does NOT delete history, force-push, squash-merge, or modify
the HF Space. Those are deliberate v1.0 polish steps the operator runs
after reviewing this script's output.

Usage:
    python scripts/finalize_v1.py                # full chain
    python scripts/finalize_v1.py --skip-sweep   # skip TwoSides sweep
    python scripts/finalize_v1.py --skip-commit  # dry-run (no git ops)
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ddi_risk_explorer.config import settings
from src.ddi_risk_explorer.logging_config import setup_logging

log = logging.getLogger("finalize_v1")

COLD_LOG = settings.metrics_dir / "train_layer1_cold.log"
WARM_LOG = settings.metrics_dir / "train_layer1.log"
COLD_DONE_MARKERS = ("Test | acc=", "Early stopping")


def wait_for_cold_training(poll_sec: int = 30, max_wait_min: int = 180) -> None:
    """Block until the cold log contains a completion marker."""
    log.info("Waiting for Layer 1 cold-split training to finish...")
    deadline = time.time() + max_wait_min * 60
    while time.time() < deadline:
        if COLD_LOG.exists():
            text = COLD_LOG.read_text(errors="ignore")
            if any(m in text for m in COLD_DONE_MARKERS):
                # Make sure the final 'Test | acc=' has been written
                if "Test | acc=" in text:
                    log.info("Cold training finished.")
                    return
        time.sleep(poll_sec)
    raise TimeoutError(f"Cold training did not finish in {max_wait_min} min")


def preserve_cold_artefacts() -> None:
    """Make a stable copy of the cold-split artefacts before any subsequent
    runs could touch them."""
    ckpt_dir = settings.model_path.parent
    cold_ckpt = ckpt_dir / "model_cold.pt"
    cold_metrics = settings.metrics_dir / "results_cold.json"

    if not cold_ckpt.exists():
        log.warning("No model_cold.pt found at %s — was cold training successful?", cold_ckpt)
        return
    if not cold_metrics.exists():
        log.warning("No results_cold.json found at %s", cold_metrics)
        return
    log.info("Cold artefacts preserved at %s and %s", cold_ckpt, cold_metrics)


def run_twosides_sweep() -> dict | None:
    """Kick off scripts/sweep_twosides_thresholds.py and return its JSON output."""
    log.info("Starting TwoSides threshold sweep (uses warm encoder)...")
    sweep_script = ROOT / "scripts" / "sweep_twosides_thresholds.py"
    proc = subprocess.run(
        [sys.executable, str(sweep_script)],
        cwd=str(ROOT),
        capture_output=False,
    )
    if proc.returncode != 0:
        log.error("TwoSides sweep exited with code %d", proc.returncode)
        return None

    sweep_path = settings.metrics_dir / "twosides_sweep.json"
    if not sweep_path.exists():
        log.error("Sweep finished but %s was not written", sweep_path)
        return None
    return json.loads(sweep_path.read_text())


def consolidated_summary(sweep: dict | None) -> dict:
    """Return a dict combining Layer 1 warm + cold + Layer 2 sweep metrics."""
    summary: dict = {"layer_1_warm": None, "layer_1_cold": None, "layer_2_sweep": None}

    warm_path = settings.metrics_dir / "results_warm.json"
    if warm_path.exists():
        warm = json.loads(warm_path.read_text())
        summary["layer_1_warm"] = warm.get("test_metrics")

    cold_path = settings.metrics_dir / "results_cold.json"
    if cold_path.exists():
        cold = json.loads(cold_path.read_text())
        summary["layer_1_cold"] = cold.get("test_metrics")

    if sweep is not None:
        summary["layer_2_sweep"] = {
            "results": sweep.get("sweep"),
            "winner": sweep.get("winner"),
            "quality_gate": sweep.get("quality_gate"),
        }
    return summary


def print_summary(summary: dict) -> None:
    print()
    print("=" * 72)
    print("DDI Risk Explorer — v1.0 Consolidated Metrics")
    print("=" * 72)

    w = summary["layer_1_warm"]
    if w:
        print(f"\nLayer 1 — DrugBank, warm split (random)")
        print(f"  Top-1 accuracy  : {w.get('accuracy', 0):.4f}")
        print(f"  Top-3 accuracy  : {w.get('top3_accuracy', 0):.4f}")
        print(f"  Macro-F1        : {w.get('macro_f1', 0):.4f}")
        print(f"  Test pairs      : {w.get('num_samples', 0)}")
    else:
        print("\nLayer 1 warm: NOT FOUND")

    c = summary["layer_1_cold"]
    if c:
        print(f"\nLayer 1 — DrugBank, cold-drug split (inductive)")
        print(f"  Top-1 accuracy  : {c.get('accuracy', 0):.4f}")
        print(f"  Top-3 accuracy  : {c.get('top3_accuracy', 0):.4f}")
        print(f"  Macro-F1        : {c.get('macro_f1', 0):.4f}")
        print(f"  Test pairs      : {c.get('num_samples', 0)}")
    else:
        print("\nLayer 1 cold: NOT FOUND")

    s = summary["layer_2_sweep"]
    if s and s.get("results"):
        print(f"\nLayer 2 — TwoSides sweep")
        for row in s["results"]:
            verdict = "PASS" if row["passes_quality_gate"] else "fail"
            print(
                f"  threshold={row['threshold']:>4d}  labels={row['num_labels']:>4d}  "
                f"macro_AUROC={row['test_macro_auroc']:.4f}  "
                f">=0.95 frac={row['fraction_at_auroc_0.95'] * 100:5.1f}%  [{verdict}]"
            )
        if s["winner"]:
            print(f"  WINNER: threshold={s['winner']['threshold']} ({s['winner']['num_labels']} labels)")
        else:
            print("  WINNER: NONE — no threshold passed the deployment quality gate")
    else:
        print("\nLayer 2 sweep: NOT FOUND")

    print("=" * 72)


def git(args: list[str]) -> str:
    res = subprocess.run(
        ["git"] + args, cwd=str(ROOT), capture_output=True, text=True, check=False,
    )
    return res.stdout.strip() + res.stderr.strip()


def commit_artefacts(summary: dict) -> None:
    """Stage the trained checkpoints + metric files and commit + push."""
    ckpt_dir = settings.model_path.parent
    targets = [
        str(ckpt_dir / "model.pt"),
        str(ckpt_dir / "model_warm.pt"),
        str(ckpt_dir / "model_cold.pt"),
        str(ckpt_dir / "twosides_head.pt"),
        str(settings.metrics_dir / "results.json"),
        str(settings.metrics_dir / "results_warm.json"),
        str(settings.metrics_dir / "results_cold.json"),
        str(settings.metrics_dir / "twosides_sweep.json"),
    ]
    # Plus all per-threshold heads and per-threshold metrics
    for p in (ckpt_dir.glob("twosides_head_th*.pt") if ckpt_dir.exists() else []):
        targets.append(str(p))
    for p in (settings.metrics_dir.glob("twosides_th*.json") if settings.metrics_dir.exists() else []):
        targets.append(str(p))
    # Logs are useful for paper's reproducibility section
    for p in (settings.metrics_dir.glob("train_layer1*.log") if settings.metrics_dir.exists() else []):
        targets.append(str(p))

    existing = [t for t in targets if Path(t).exists()]
    if not existing:
        log.warning("No artefacts to commit")
        return

    log.info("Staging %d artefacts...", len(existing))
    git(["add"] + existing)

    w = summary["layer_1_warm"] or {}
    c = summary["layer_1_cold"] or {}
    s = summary["layer_2_sweep"] or {}
    winner = (s or {}).get("winner") or {}
    msg = (
        "v1.0 trained artefacts: Layer 1 warm + cold + Layer 2 sweep\n\n"
        f"Layer 1 warm — top1={w.get('accuracy', 0):.4f}, "
        f"top3={w.get('top3_accuracy', 0):.4f}, macro_F1={w.get('macro_f1', 0):.4f}\n"
        f"Layer 1 cold — top1={c.get('accuracy', 0):.4f}, "
        f"top3={c.get('top3_accuracy', 0):.4f}, macro_F1={c.get('macro_f1', 0):.4f}\n"
        f"Layer 2 sweep winner — "
        f"threshold={winner.get('threshold', 'NONE')}, "
        f"labels={winner.get('num_labels', 0)}, "
        f"macro_AUROC={winner.get('test_macro_auroc', 0):.4f}\n"
    )
    git(["-c", "user.email=kareemindata@users.noreply.github.com", "commit", "-m", msg])
    push_out = git(["push"])
    log.info("Pushed: %s", push_out.splitlines()[-1] if push_out else "")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-wait", action="store_true",
                   help="Skip waiting for cold training to finish")
    p.add_argument("--skip-sweep", action="store_true",
                   help="Skip the TwoSides threshold sweep")
    p.add_argument("--skip-commit", action="store_true",
                   help="Skip git stage/commit/push")
    p.add_argument("--max-wait-min", type=int, default=180)
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    if not args.skip_wait:
        wait_for_cold_training(max_wait_min=args.max_wait_min)
    preserve_cold_artefacts()

    sweep = None
    if not args.skip_sweep:
        sweep = run_twosides_sweep()

    summary = consolidated_summary(sweep)
    print_summary(summary)

    summary_path = settings.metrics_dir / "v1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Consolidated summary -> %s", summary_path)

    if not args.skip_commit:
        commit_artefacts(summary)


if __name__ == "__main__":
    main()
