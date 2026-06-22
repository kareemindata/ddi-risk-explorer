# The GNN and the Layered Innovations — Architecture Explainer

*What the graph network does, and the two architectural innovations: the multi-modal **no-drop
layered drug representation** and the **frequency-stratified parallel head split**. Grounded in
`src/ddi_risk_explorer/research/multimodal.py`.*

---

## 1. The GNN — the molecular-graph layer

Each small molecule is encoded by a **pretrained GINE** graph network (Graph Isomorphism Network
with **E**dge features; Hu et al., *Strategies for Pre-training GNNs*, ICLR 2020). A drug's SMILES →
atom/bond graph → GINE → a **128-dim pooled graph embedding**, precomputed once and stored
(`rq5_drug_graph_emb.npz`).

Two deliberate choices:

- **It is frozen.** In this stage the GINE weights are not back-propagated through — the graph
  embedding is a *fixed feature*. This is the explicit **Stage-1 scope boundary**: we test
  delete-vs-keep and feasibility with frozen features and simple heads, *not yet* the full proposed
  architecture with encoder fine-tuning. (Unfreezing GINE is the highest-headroom open lever; §5.)
- **Non-graph drugs are handled, not dropped.** Biologics, vaccines, electrolytes and combinations
  have no informative small-molecule graph. Their graph slot is set to a **zero vector** with an
  explicit **`has_graph = 0` flag**, so the model can learn to ignore the graph layer for them and
  fall back on the other layers (below). No drug is dropped for lacking a graph.

---

## 2. Innovation 1 — the multi-modal **no-drop layered** drug representation

Instead of representing a drug by one source (and discarding drugs that source can't encode), each
drug is the **fusion of up to four modality layers**, each with a different generalization behavior:

| Layer | Dim | What it is | What it buys |
|---|---:|---|---|
| **graph** | 128 (+1 flag) | frozen GINE pooled embedding | chemical structure — when a graph exists |
| **id** | 64 | learned RxNorm-id embedding | **memorizes seen drugs** (transductive signal; strong on the warm split) |
| **name** | 64 | learned `EmbeddingBag` over name tokens | **generalizes to unseen drugs** via shared sub-name tokens (the lever on the cold split) |
| **category** | 16 | learned embedding over encodability class | a prior per drug *type* (small-molecule / inorganic / biologic / vaccine / combination / unmapped) |

**Fusion → pairing → head:**
`concat(active layers) → Linear→LayerNorm→ELU→Dropout` gives a **128-dim drug rep** `r`. A drug
*pair* is then `[r₁, r₂, |r₁−r₂|, r₁·r₂]` (512-dim, order-symmetric) → a 2-hidden-layer MLP head over
all **12,725 labels** (`MultiModalDrugModel`).

**Why this is the innovation.** The representation is **missing-modality-aware**: by zeroing+flagging
absent layers it represents *every* drug, so the dataset keeps all 1,916 drugs and all 211,989 pairs
— the **no-drop** property. The same code toggles layers on/off, which *is* the ablation:

| Arm | Layers active | Meaning |
|---|---|---|
| B | id + name + category | non-structural only |
| C | + graph (all four) | full hybrid |
| D | graph only (two-graph pairs) | structural-only ablation (drops ~25% of pairs) |
| E | all four **+ asymmetric loss** | the selected configuration |

---

## 3. Innovation 2 — the **frequency-stratified parallel head split**

The second innovation splits the *classifier*, not the representation. Instead of one head over all
12,725 labels, there are **parallel band-specific heads** — common / mid / rare / extreme — each
reading the **same shared pair representation** (`StratifiedMultiModalModel`).

- **Parallel, not a cascade.** All heads read the shared rep simultaneously (decoupling;
  Kang et al., ICLR 2020), so a rare-band error does **not** compound a common-band one. Each head
  trains only on its band's label columns; at inference the per-band logits are scattered back into
  the full 12,725-column matrix — **no label is hidden**.
- **Transfer initialization (Stage 3B).** Trained from scratch, the rare/extreme heads are starved
  of positive signal. So we **warm-start their shared trunk from the trained common head**, leaving
  each head's *final* classifier fresh and zero-biased (re-balanced, not inheriting head-class bias).
  This recovers the starved tail-head signal ≈4–5× over from-scratch heads (Stage 3A → 3B).
- **Label semantics (Stage 3C).** Optionally, each band logit adds a semantic term
  `(trunk·P) · Eᵇᵃⁿᵈᵀ` so a rare label borrows structure from lexically-similar labels (`P` shared,
  label-name embedding `E` fixed). Tested and found **net-harmful** on the tail — reported as an
  honest negative.

### The 4-layer refinement (`LayeredMultiModalModel`)

The stratified split is refined into the **clinical layer taxonomy** — **common / mid / rare /
serious_rare** — where the rare end is divided into `rare` (rare ∧ *not* serious) and `serious_rare`
(rare ∧ clinically serious), so the clinically critical layer gets its **own head, its own
(up-weighted) loss, and its own evaluation**. Same shared no-drop representation, same parallel
(non-cascade) decoupling, same common→rare transfer. Per-layer loss types/weights are config-driven
and evaluation is AP-gated (AUROC barred from the gate). Full design:
[layered_framework_design.md](layered_framework_design.md); method:
[label_stratification_method.md](label_stratification_method.md); plan:
[experiment_plan_layered_ddi.md](experiment_plan_layered_ddi.md).

---

## 4. What each layer actually contributes (honestly)

From the committed ablations (`rq5_full_metrics.json`, cold + warm):

- **id + name + category alone (B)** already carry most of the *aggregate* discrimination
  (cold micro-AUROC ≈ 0.955; warm ≈ 0.988). The **name** layer is what gives any signal on *unseen*
  drugs; the **id** layer is what makes the *warm* (seen-drug) split strong.
- **Adding the graph layer (C)** barely moves aggregate metrics — its value is **coverage + the
  no-drop property + provenance**, not an accuracy jump at this (frozen) stage.
- **Asymmetric loss (E)** is what lifts the **serious-rare tail** (≈3.4× over BCE) without changing
  the representation.
- **Stratification + transfer (3B)** recovers the tail-head signal that scratch heads (3A) lose.

So the layers are *complementary*: id/name/category → aggregate + unseen-drug generalization;
graph → coverage/integrity; ASL + stratified-transfer → the tail.

---

## 5. Scope boundary and the real headroom

The committed numbers are a **Stage-1 baseline**: **frozen** GINE features and simple heads. The
full proposed long-tail architecture is **not yet** run. The legitimate, documented levers that have
real headroom — each to be run multi-seed and reported honestly, with **no pre-promised number**:

1. **Unfreeze / fine-tune the GINE encoder** (highest headroom; removes the frozen-feature limit).
2. **Richer clinical label semantics** (MedDRA hierarchy / UMLS / biomedical encoder) — lexical names
   failed, real relatedness may not.
3. **Probability calibration** (isotonic / Platt) so scores become usable probabilities.

These can meaningfully raise **average precision** (the honest metric). They will **not** turn the
serious-rare tail on a cold-drug split into a near-saturated metric — that is a genuinely hard
generalization problem, not a tuning target (see `metrics_targets_reality.md`).
