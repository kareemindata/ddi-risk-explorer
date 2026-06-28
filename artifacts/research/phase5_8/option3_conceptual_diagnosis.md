# Phase 5.8 — Conceptual Diagnosis: Why the System Collapsed to E (Option 3)

> Reasoning, no code. Separates empirical anchors (E) from interpretation (I). Provenance 2026-06-28.

## 1. Why structure dominates the embeddings
- **(E)** Inference-time modality masking: removing the graph modality drops drug-embedding CKA to
  **0.319**; removing id/name/cat leaves it at **0.916–0.972**.
- **(I)** Three compounding causes:
  1. **Information asymmetry of the inputs.** The graph modality is a **128-d frozen, pretrained**
     structural embedding — dense, high-information, and *already meaningful*. The id embedding is
     64-d **randomly initialised** and learned only through the sparse multi-label signal; name (64-d
     bag-of-tokens) and category (16-d) are low-capacity. Gradient descent preserves the input that
     already explains the most variance → structure.
  2. **The loss is dominated by frequent labels**, for which structural similarity is a sufficient
     statistic; there is little gradient pressure to encode anything *beyond* structure.
  3. **The fuse layer is a bottleneck** (273→128) that compresses toward the dominant signal; the
     rarer modalities are squeezed out of the geometry.
- **Consequence:** the model's drug representation is, to first order, a **re-projection of molecular
  structure** — which is exactly the axis Phase 5.5M proved insufficient for serious-rare.

## 2. Why mechanism inference is unidentifiable under current constraints
- **(E)** No in-project mechanism labels; chemistry decodes well (FG bal-acc 0.72), mechanism cannot be
  tested at all.
- **(I)** An **identifiability** argument: pharmacological mechanism (PK shared-enzyme / PD
  shared-target) is a **latent variable** that sits between the inputs and the observed labels. Under
  the current pipeline, the *only* supervision is **observed side-effect endpoints**, and the only
  informative *feature* is **structure**. Mechanism is:
  - **not a function of structure alone** (Phase 5.5M: structurally dissimilar drugs share enzymes;
    similar drugs hit different targets), so it cannot be recovered from the features; and
  - **not separable from confounders in the labels** (reporting bias; indication confounding —
    malignancy = 41% of serious-rare), so it cannot be recovered from the targets.
  With neither a mechanism feature nor a mechanism label, the latent is **unidentified** — no estimator
  (probe or model) can isolate it. This is a property of the measurement model, not of effort.

## 3. Why transductive evaluation inflates apparent performance
- **(E)** Transductive serious-rare: fresh probe 0.0179 / head 0.0145 / floor 0.00024 (≈75× floor);
  identical probe>head margin on common (0.149/0.117).
- **(I)** Two inflation sources:
  1. **Seen-drug memorisation.** The model trained on these exact drugs; the **id embedding can
     memorise per-drug label propensity** and the structural embedding is informative — so a probe on
     seen-drug reps measures *fit*, not *generalisation*. In the inductive (strict-cold) regime the id
     of an unseen drug is untrained noise → the apparent signal would largely vanish (and did, in
     Phases 5/5.5M).
  2. **Tiny-prevalence denominators.** "75× floor" is large only because the floor is ~0.0002; any
     non-trivial ordering looks dramatic. The **probe>head gap is generic** (a per-label specialist
     beats a 12,725-way shared head) and appears equally on common — so it is **head inefficiency, not
     unexploited mechanism**. Reading it as "the info is there, routing is the problem" would be a
     transductive artefact.

## 4. Pipeline assumptions that caused the epistemic blockage
1. **Checkpoints were not persisted** (in-memory training) → the decisive strict-cold models are
   irrecoverable → Team-I analysis impossible. *The single most consequential engineering assumption.*
2. **Labels-as-supervision = endpoints only** → no channel through which mechanism information could
   ever enter the representation.
3. **Structure as the dominant, pretrained modality** → the representation saturates on chemistry.
4. **AUPRC-on-sparse-labels as the success metric** → an information ceiling that no routing can pass.
5. **Cold evaluation without persisted internals** → forces all probing into the transductive (wrong)
   regime.

## 5. What would HAVE to be true for A/B/C to become decidable
| target verdict | necessary conditions (all required) |
|---|---|
| **A (strong YES, latent mechanism present & unexploited)** | (i) a real, drug-intrinsic mechanism label set exists; (ii) an **inductive** (unseen-drug) probe on the representation decodes mechanism **far above chance AND beyond structure**; (iii) the same representation, read by the model's head, does **not** use it (head ≪ probe on serious-rare *specifically*, not on common); (iv) persisted strict-cold checkpoints to test on. |
| **B/C (partial/weak)** | as A but with smaller, structure-residual, or coverage-limited mechanism decodability. |
| **D (NO mechanism encoded)** | mechanism labels exist; an inductive probe on the representation is **at chance** beyond structure → mechanism demonstrably absent. |
| **E (current)** | persists as long as **no mechanism target exists** (cannot build the test) OR **no inductive checkpoint exists** (cannot test generalisation). Both hold now. |

**Bottom line:** the collapse to E is **structural, not incidental** — it follows necessarily from
(a) absence of a mechanism measurement and (b) absence of persisted inductive checkpoints. Remove
either blocker and the question becomes decidable; remove neither and E is the only honest answer.
