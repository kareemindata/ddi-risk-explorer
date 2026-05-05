# Trained checkpoints

This directory holds the trained model weights that ship with the repo.
After training, commit the resulting `.pt` files so end users (and the
Hugging Face Space) can load the deployed system without retraining.

| File | Source | Size | Purpose |
|---|---|---|---|
| `model.pt` | `python scripts/train_model.py` | ~9.5 MB | Layer 1 — DrugBank 86-class GINE + co-attention model. Holds full encoder + head weights. |
| `twosides_head_th{T}.pt` | `python scripts/train_twosides.py --threshold T` | ~1–3 MB each | Layer 2 — TwoSides multi-label heads, one per frequency threshold tried. Stores the head weights and the label vocabulary at that threshold. **The DrugBank encoder is shared and not duplicated here.** |
| `twosides_head.pt` | `python scripts/sweep_twosides_thresholds.py` | ~1–3 MB | Symlink/copy of the threshold checkpoint that won the sweep — the one the API loads at `/predict_side_effects`. |

## Reproducing

```bash
# Layer 1 — DrugBank (~17 min on RTX 3070, longer on lesser GPUs)
python scripts/train_model.py

# Layer 2 — sweep TwoSides thresholds, pick the winner automatically
python scripts/sweep_twosides_thresholds.py
```

The sweep promotes the densest threshold that meets the deployment quality
gate (≥95% AUROC on ≥70% of labels). If no threshold passes, no `twosides_head.pt`
is written and `artifacts/metrics/twosides_sweep.json` reports the closest
miss for human review.

## Loading

Both layers are loaded automatically by the API. To use them programmatically:

```python
from ddi_risk_explorer.inference.predictor import DDIPredictor
from ddi_risk_explorer.inference.se_predictor import SideEffectPredictor

drugbank = DDIPredictor.from_checkpoint()           # uses artifacts/checkpoints/model.pt
twosides = SideEffectPredictor.from_checkpoint()    # uses twosides_head.pt + model.pt encoder
```
