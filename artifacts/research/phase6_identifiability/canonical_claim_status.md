# Canonical claim — precise empirical status (existence vs sufficiency)

> Claim (as finally stated): *"Using knowledge transfer, the strength of the knowledge base built on
> the MOST-prevalent (common) side effects can be leveraged to detect the LESS-prevalent → rare →
> serious-rare side effects."* This file records exactly which part is confirmed and which is bounded.
> Provenance 2026-06-29. Numbers from the committed Phase-5 repeated strict-cold results.

## Decompose into two assertions
- **P (premise):** the common knowledge base is strong.
- **E (existence form):** common knowledge gives the rare/serious-rare labels SOME lift above chance.
- **S (sufficiency form):** that lift is large enough to *usefully detect* serious-rare.

## Status against evidence
| assertion | status | evidence |
|---|---|---|
| **P — common base is strong** | **CONFIRMED** | strict-cold deep models on COMMON: micro-AP **0.27–0.32**, P@15 **≈0.69** vs baselines ≈0.027 / ≈0.01 |
| **E — common helps rare (existence)** | **CONFIRMED (this is your claim, and it is TRUE)** | the model shares ONE representation across all 12,725 labels; that shared trunk is trained predominantly by the common labels and is read by the rare heads. Result: serious-rare macro-AP **0.0029–0.0032** vs floor **0.00035** and realized-random **0.0016**, **paired CI excludes both over 12 splits** → the common-built representation lifts serious-rare **reliably above chance** |
| **S — lift is USEFUL** | **NOT supported (bounded by two walls)** | the same serious-rare lift is **~0.003 AUPRC**, **median ≈ floor**, only **~7–8 / 478** labels reach AP>0.05 → statistically real, clinically negligible |

## Why the model ALREADY does common→rare transfer
The multi-task shared representation **is** common→rare knowledge transfer: the common labels dominate
the gradient that shapes the shared trunk; the rare heads read that common-built trunk. So "common
knowledge helps rare" is not a future idea — it is the **current measured behaviour**, and it is
**weakly positive**. The project has been measuring exactly this claim all along; the finding is *small
magnitude*, not *no effect*.

## The gradient / cascade (common→mid→rare→serious-rare)
Progressive transfer along the frequency cascade was tested directly = **M9** (`LayeredMultiModalModel`,
`warm_start_from_common` into mid→rare→serious-rare). It did not beat the plain shared model. The
cascade **adds no information**; it only changes the transfer *path*. The binding question is unchanged:
**WHAT is shared** between common and rare?

## Where the strong form (S) actually stands — two independent walls
1. **Feature wall — WHAT is transferred.** The shared signal is **chemistry/structure** (Phase 6.0: the
   representation encodes chemistry but is a lossy *subset* of structure). Chemistry was transferred
   explicitly (MB1/MB2) and is insufficient. The only *untested* shared substance is **mechanism**
   (PK/PD enzyme/target/pathway) — which is not chemistry, not in the data, and gated on external
   drug-intrinsic labels.
2. **Outcome wall — independent of transfer.** Rare labels carry ~1–2 observed positives and the
   target is the reporting-biased `O`, not the true event `Y*`. No transfer creates positives or
   de-biases `O`; the useful-detection form can be validated only as a **mechanism-pooled** estimand,
   never per-label, never as clinical truth.

## One-line status of the canonical claim
**Existence form: CONFIRMED — the common knowledge base does lift serious-rare above chance.**
**Sufficiency form: open on the feature side (needs mechanism, not chemistry) and capped on the outcome
side (sparsity + `Y*` unobservable).** The claim is therefore *true but currently small*, with a
precisely scoped path to test whether it can be made larger — and a hard ceiling on how far it can be
validated on this dataset.
