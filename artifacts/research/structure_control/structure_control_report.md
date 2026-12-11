# Structure-derived control targets for the enzyme head

## Question

The enzyme auxiliary head reaches a cold-split AUROC near 0.80 on the binary
"this pair shares a CYP inhibitor/substrate relation" target. Earlier drafts read
that number as evidence that the encoder had learned pharmacokinetic mechanism.

That reading only holds if the number is specific to the enzyme target. If an
arbitrary target of the same shape and the same prevalence scores just as well,
the AUROC measures how learnable a structure-derived label is under this
architecture, not whether the label encodes mechanism.

This experiment tests that directly.

## Design

Three control targets replace the enzyme target and nothing else changes. The
encoder, the pair head, the frequency-band splits, the optimizer, the epoch
budget, the seeds and the evaluation code are the runs' originals; only
`build_enzyme_target` is swapped for `build_control_target`.

Each control builds a per-drug HI/LO channel matrix from five channels and then
applies the identical pair rule used by the enzyme target:

```
positive(d1, d2) = max( HI[d1] . LO[d2], HI[d2] . LO[d1] ) > 0
```

| control | channels | carries mechanism? |
|---|---|---|
| `descriptor` | MolWt, MolLogP, TPSA, NumRotatableBonds, RingCount | no, bulk physicochemistry only |
| `fingerprint` | 5 Morgan fingerprint bits | no, arbitrary substructure presence |
| `hash` | 5 channels hashed from the InChIKey | no, deterministic noise |

Per-channel density is bisected so that the pair-level positive rate matches the
enzyme target's. Prevalence is therefore not a confounder:

| target | pair positive rate | Jaccard with enzyme positives |
|---|---|---|
| enzyme | 0.04351 | 1.000 |
| descriptor | 0.04248 | 0.008 |
| fingerprint | 0.04377 | 0.018 |
| hash | 0.04219 | 0.031 |

The Jaccard figures matter. The controls are matched on prevalence but almost
disjoint from the enzyme target in *which* pairs they call positive, so none of
them is a leaky restatement of the enzyme labels.

Coverage: 1,916 drugs in the universe, 211,989 evaluable pairs. The enzyme target
has CYP evidence for 463 drugs; every control covers the 1,621 drugs for which
RDKit returns descriptors.

## Results

Cold split (both drugs in a test pair unseen in training), trunk transfer `none`,
seeds 42 / 123 / 456, full training runs.

| target | AUROC mean | AUROC std | micro-AP mean |
|---|---|---|---|
| descriptor | **0.8198** | 0.0194 | 0.2455 |
| enzyme | **0.7948** | 0.0354 | 0.1567 |
| fingerprint | 0.6036 | 0.0250 | 0.0416 |
| hash | 0.5659 | 0.0564 | 0.0524 |

Per seed:

| seed | enzyme | descriptor | fingerprint | hash |
|---|---|---|---|---|
| 42 | 0.8121 | 0.8001 | 0.6281 | 0.5481 |
| 123 | 0.8182 | 0.8205 | 0.5781 | 0.6291 |
| 456 | 0.7540 | 0.8389 | 0.6044 | 0.5207 |

Paired differences against the enzyme arm (positive means the control scored
higher):

| control | per-seed difference | mean | Wilcoxon p |
|---|---|---|---|
| descriptor | -0.0120, +0.0023, +0.0848 | **+0.0250** | 0.750 |
| fingerprint | -0.1840, -0.2401, -0.1496 | -0.1912 | 0.250 |
| hash | -0.2640, -0.1891, -0.2334 | -0.2288 | 0.250 |

With three seeds the smallest attainable two-sided Wilcoxon p is 0.250, so no arm
can reach conventional significance here. The p-values are reported for
completeness; the sign pattern and the effect sizes carry the result.

## Reading

**The mechanism claim is not supported.** The descriptor control is built from
five bulk physicochemical properties and encodes no pharmacology whatsoever. It
matches the enzyme target's prevalence, overlaps it by a Jaccard of 0.008, and
scores a cold AUROC of 0.8198 against the enzyme target's 0.7948. The difference
has mixed sign across seeds and a mean that favors the control. There is no
evidence that the enzyme target is learned better than a mechanism-free target of
the same shape, which is what the mechanism reading requires.

**The number is not vacuous either.** The fingerprint and hash controls sit about
0.19 and 0.23 AUROC lower, with the same sign on all three seeds and a gap
roughly five to ten times the seed-level spread. A prevalence-matched target is
therefore not automatically scored near 0.80 by this architecture. What separates
the high arms from the low arms is whether the target is a smooth function of
molecular structure that a graph encoder can read off directly. MolWt, LogP and
TPSA are close to directly readable; a hashed InChIKey is not.

**So the enzyme head measures structural learnability, not mechanistic transfer.**
CYP substrate and inhibitor status correlates with lipophilicity and molecular
size, which is exactly the signal the descriptor control isolates. The enzyme
AUROC is consistent with the encoder recovering that bulk-property signal and
nothing more specific.

## Limitations

- Three seeds per arm. The descriptor-versus-enzyme comparison establishes
  absence of detectable separation, not equality.
- Cold split and the `none` transfer arm only. Warm and S1 splits, and the other
  transfer arms, are untested here.
- The reported figure is a single-target binary AUROC on one auxiliary head. It is
  not comparable to the multi-label macro AUROC reported elsewhere in this
  project and must not be quoted as if it were.
- Enzyme seed 456 drops to 0.7540 and widens the enzyme arm's spread. The arm
  means should be read with that in mind.

## Consequence for the write-up

Any sentence claiming the model learns enzyme-mediated interaction mechanism has
to come out. The defensible claim is narrower and is a negative result: an
auxiliary target derived from molecular structure can be predicted at cold-split
AUROC near 0.80, but that performance is reproduced by a mechanism-free
descriptor control, so auxiliary-head performance on its own does not license a
mechanistic interpretation. Controls of this kind should be run before any such
claim is made.

## Reproducing

```
python scripts/probe_structure_control.py
python scripts/run_structure_control.py \
    --targets enzyme,descriptor,fingerprint,hash \
    --splits cold --seeds 42,123,456 --resume
```

Outputs land in `artifacts/research/structure_control/`: one JSON per run, plus
`structure_control_raw.csv`, `structure_control_agg.csv` and `run.log`.
Target construction and the density calibration live in
`src/ddi_risk_explorer/research/structure_control.py`.
