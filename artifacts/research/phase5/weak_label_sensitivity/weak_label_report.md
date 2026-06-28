# Weak-Label Sensitivity (Phase 5E)

> Provenance: 2026-06-28 · harness `scripts/phase5_strict_train.py --mode weaklabel` · reference strict
> split, single seed, 22 epochs. Results: `weak_label_results.csv` (schema-validated). Observed-signal
> AP; O=0 is UNOBSERVED, never a true negative. **Predeclared:** if M4/M5 land in the same ~0.003–0.005
> serious-rare band as ASL, the conclusion is "loss choice does not rescue serious-rare," reported as-is.

## Variants
| model | unobserved (O=0) treatment | serious_rare macro-AP | serious_rare median | sr labels AP>0.05 (of 478) | common macro-AP |
|---|---|---:|---:|---:|---:|
| M2 train-only popularity | (baseline) | 0.00056 | 0.00045 | 0 | 0.0532 |
| M0 random | (baseline) | 0.00248 | 0.00083 | 4 | 0.0551 |
| **M3 ASL** | full negative (current) | 0.00501 | 0.00084 | 8 | 0.0676 |
| **M4 ASL downweighted** | negative downweighted (w<1) | 0.00430 | 0.00087 | 7 | 0.0674 |
| **M5 ASL sampled** | sampled negatives (~k/pos) | 0.00499 | 0.00081 | 7 | 0.0701 |

## Result (honest)
- **Loss choice does NOT rescue serious-rare.** Downweighting the unobserved entries (M4) and sampling
  them (M5) land in the **same ~0.005 serious-rare band** as full-negative ASL (M3) — no improvement
  (M4 marginally lower; M5 ≈ M3). Median ≈ floor for all; **only ~7–8 of 478 serious-rare labels reach
  AP>0.05** (random gets 4) — essentially no serious-rare label is usefully ranked, under any loss.
- **Common is also unchanged** (~0.067–0.070) — the alternatives neither help nor hurt the frequent
  band materially.
- Loss was **not** selected on macro/micro alone: serious-rare AND stability (the same noise-floor
  median and AP>0.05 counts) are reported; none of the alternatives changes the conclusion.

## Claim-gate effect (claim 9)
**NOT SUPPORTED** — weak-label sensitivity does **not** change conclusions. The "unobserved = negative"
assumption is not what limits serious-rare here; the limit is the **information ceiling** of
ranking observed serious-rare co-reports for genuinely unseen drug pairs. (This is consistent with
Phase-4's finding that strict cold neutralizes the popularity confound — there is simply little
learnable serious-rare signal for unseen drugs.)

## Scope / limitation
Run on the reference split only (single seed). PU/nnPU not run (π≈0 for serious-rare → numerically
unstable, documented in `losses/loss_sensitivity_configs.json`). Repeated weak-label over the 12
splits is a cheap future addition; the reference result already shows no rescue.
