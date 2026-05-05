#!/usr/bin/env bash
# Orphan-branch reset for v1.0.
#
# Purpose: replace the public history of kareemindata/ddi-risk-explorer with
# a single clean commit on `main`, so the repo presents only the flagship
# release with no AI/dev-process residue. Authorised by repo owner — repo is
# private, no external collaborators, no stars, no forks. Irreversible by
# design.
#
# Pre-conditions:
#   * The full v1.0 working tree exists at the repo root (warm + cold
#     checkpoints, twosides heads, twosides_sweep.json, all metrics, code).
#   * `finalize_v1.py` has finished pushing artefacts to feat/twosides-layer-2
#     (we no longer need that branch — it gets deleted at step 5).
#   * Working tree is clean (`git status` empty).
#
# What this does, in order:
#   1. Sanity check: working tree clean, on a known branch.
#   2. Snapshot current SHAs as local-only safety tags (NOT pushed) so a
#      rollback is possible from this machine until they're deleted.
#   3. Create a new orphan branch with a single commit containing the entire
#      current working tree.
#   4. Force-push that orphan branch as `main` on origin.
#   5. Delete the remote feat/twosides-layer-2 branch.
#   6. Tag v1.0 on the new main and push the tag.
#   7. Print a summary.
#
# This script does NOT touch the Hugging Face Space — that is a separate step
# the operator runs manually once the new model file is ready.

set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

echo "=== orphan_reset_v1: REPO_ROOT=$REPO_ROOT ==="

# 1. Sanity checks
if [ -n "$(git status --porcelain)" ]; then
  echo "ERROR: working tree is dirty. Commit or stash first." >&2
  git status --short
  exit 1
fi
CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
echo "Currently on branch: $CURRENT_BRANCH"

# Confirm we have the artefacts the v1.0 commit should ship with.
required=(
  "src/ddi_risk_explorer"
  "scripts/train_model.py"
  "scripts/train_twosides.py"
  "scripts/sweep_twosides_thresholds.py"
  "tests"
  "deployment/Dockerfile"
  "artifacts/figures/mindmap.svg"
  "artifacts/checkpoints/model.pt"
  "artifacts/checkpoints/model_warm.pt"
  "artifacts/checkpoints/model_cold.pt"
  "artifacts/metrics/results.json"
  "artifacts/metrics/results_warm.json"
  "artifacts/metrics/results_cold.json"
  "Demo.html"
  "README.md"
  "LICENSE"
  "requirements.txt"
  "pyproject.toml"
)
missing=()
for f in "${required[@]}"; do
  [ -e "$f" ] || missing+=("$f")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "ERROR: missing files for v1.0 commit:" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

# Optional artefacts (warn if absent but proceed)
for f in "artifacts/checkpoints/twosides_head.pt" \
         "artifacts/metrics/twosides_sweep.json"; do
  [ -e "$f" ] || echo "WARN: optional artefact missing: $f"
done

# 2. Local safety tags (NOT pushed)
TS="$(date +%Y%m%d-%H%M%S)"
git tag -f "backup/pre-orphan-main-$TS"  origin/main 2>/dev/null || true
git tag -f "backup/pre-orphan-feat-$TS"  origin/feat/twosides-layer-2 2>/dev/null || true
echo "Local safety tags: backup/pre-orphan-*-$TS"

# 3. Create orphan branch from current working tree
ORPHAN="v1-orphan-$TS"
git checkout --orphan "$ORPHAN"
git add -A
git -c user.email="kareemindata@users.noreply.github.com" \
    -c user.name="Kareemindata" \
    commit -m "v1.0: Two-layer DDI prediction — DrugBank relation type + TwoSides side effects

This release implements both datasets discussed in the companion IEEE paper
(doc 11428029) as two complementary tasks served by one shared molecular
encoder.

Layer 1 (DrugBank, 86-class softmax)
  - Edge-aware GINEConv encoder, 4 layers, shared between Drug A and B
  - Bilinear co-attention pair head
  - Warm-split test:    top-1 96.39% · top-3 99.69% · macro-F1 93.20%
  - Cold-drug test:     top-1 64.14% · top-3 84.14% · macro-F1 46.69%

Layer 2 (TwoSides, multi-label sigmoid)
  - Frozen Layer 1 encoder + multi-label SE head over the filtered
    polypharmacy side-effect vocabulary
  - Sequential training: encoder weights from Layer 1 are not modified
  - Frequency-threshold sweep (200 / 500 / 1000 / 2000):
      th=200  : 1134 labels  macro_AUROC=0.786  >=0.95 frac=0.2% [fail]
      th=500  :  963 labels  macro_AUROC=0.774  >=0.95 frac=0.0% [fail]
      th=1000 :  782 labels  macro_AUROC=0.759  >=0.95 frac=0.0% [fail]
      th=2000 :  594 labels  macro_AUROC=0.741  >=0.95 frac=0.0% [fail]
  - No threshold cleared the deployment gate (>=95% AUROC on >=70% of
    labels). Per-threshold heads are shipped for transparency; no head is
    promoted to twosides_head.pt. Future work: unfreeze top encoder layer
    and/or refine label filtering — see artifacts/metrics/twosides_sweep.json
    for full per-label AUROC/AP/F1.

Artefacts shipped
  - artifacts/checkpoints/model.pt              Layer 1 deployed (warm)
  - artifacts/checkpoints/model_warm.pt         warm-split copy
  - artifacts/checkpoints/model_cold.pt         cold-drug split
  - artifacts/checkpoints/twosides_head_th*.pt  Layer 2 per-threshold heads
  - artifacts/metrics/*.json                    training history + per-class
                                                  F1 + per-label AUROC + AP
  - artifacts/figures/                          architecture mindmap + plots

Stack
  Python 3.11+ · PyTorch 2.x · PyTorch Geometric (GINEConv) · RDKit ·
  PyTDC · FastAPI · Gradio · Docker · scikit-learn · pandas · matplotlib

Companion paper: https://ieeexplore.ieee.org/abstract/document/11428029"

# 4. Force-push as main
git branch -M "$ORPHAN" main
git push origin main --force-with-lease

# 5. Delete remote feat branch (and old local one)
git push origin --delete feat/twosides-layer-2 || echo "(feat branch already gone on remote)"
git branch -D feat/twosides-layer-2 2>/dev/null || true

# 6. Tag v1.0 and push the tag
git tag -a v1.0 -m "v1.0 flagship release
Companion to IEEE Xplore document 11428029.
Layer 1 (DrugBank): warm 96.39 / cold 64.14 top-1
Layer 2 (TwoSides): see artifacts/metrics/twosides_sweep.json"
git push origin v1.0 --force

# 7. Summary
echo ""
echo "=========================================="
echo "  ORPHAN RESET COMPLETE"
echo "=========================================="
echo "Origin main: rewritten as a single v1.0 commit"
echo "Remote feat/twosides-layer-2: DELETED"
echo "Tag v1.0: pushed"
echo "Local safety refs: backup/pre-orphan-*-$TS"
echo ""
echo "Verify on GitHub: https://github.com/kareemindata/ddi-risk-explorer"
echo ""
echo "REMAINING STEPS (manual):"
echo "  1. Set repo visibility to private:"
echo "     https://github.com/kareemindata/ddi-risk-explorer/settings"
echo "  2. Update HuggingFace Space (in place) with the new two-layer model"
