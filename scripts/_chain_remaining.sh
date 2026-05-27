#!/usr/bin/env bash
# Sequential orchestrator: runs multi-seed and curated-TwoSides after ablations.
set -u
PY='/c/Users/LENOVO/Projects/ddi-risk-explorer/.venv/Scripts/python.exe'
ABL_LOG='/c/Users/LENOVO/ablation_run.log'
MS_LOG='/c/Users/LENOVO/multiseed_run.log'
CUR_LOG='/c/Users/LENOVO/curated_run.log'
DL_LOG='/c/Users/LENOVO/twosides_download.log'

cd /c/Users/LENOVO/Projects/ddi-risk-explorer

echo "[chain] waiting for ablations to finish..."
until grep -q "Ablation summary" "$ABL_LOG" 2>/dev/null; do sleep 60; done
echo "[chain] ablations DONE -> starting multi-seed warm"

"$PY" scripts/run_multi_seed.py --split warm --seeds 42 123 456 789 1000 --epochs 100 > "$MS_LOG" 2>&1
echo "[chain] multi-seed WARM done -> multi-seed COLD"

"$PY" scripts/run_multi_seed.py --split cold --seeds 42 123 456 789 1000 --epochs 100 >> "$MS_LOG" 2>&1
echo "[chain] multi-seed COLD done"

# wait for TwoSides download to complete before training
echo "[chain] checking TwoSides download status..."
until grep -q "Done. Rows" "$DL_LOG" 2>/dev/null; do
  echo "[chain] TwoSides still downloading..."
  sleep 300
done
echo "[chain] TwoSides downloaded -> curated training"

"$PY" scripts/train_twosides_curated.py --epochs 40 > "$CUR_LOG" 2>&1
echo "[chain] ALL DONE"
