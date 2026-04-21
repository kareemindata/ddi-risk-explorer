# Evaluation Plan

## Metrics
- Accuracy
- Precision / Recall / F1
- ROC-AUC
- Calibration (optional)

## Data Split
- Train / Validation / Test
- Ensure no leakage between drug pairs

## Validation Strategy
- Cross-validation (optional)
- Hold-out test set

## Performance Targets (MVP)
- Match or approximate paper results
- Stable inference behavior

## System Metrics
- API latency (<500ms target)
- Model load time
- Memory usage

## Demo Readiness Criteria
- Predictions stable
- No runtime errors
- Handles invalid inputs gracefully

## Risks
- Class imbalance
- Dataset mismatch with paper
- Incomplete preprocessing logic
