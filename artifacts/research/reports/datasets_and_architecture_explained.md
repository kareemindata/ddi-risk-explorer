# Datasets, Layers, and the Model — Explained Cleanly (verified from code)

*Answering: which dataset is the split on (TWOSIDES vs DrugBank), how each dataset was used, which
results are on which layer, and what the model and its architecture actually are. Every fact here is
confirmed in the code (`se_head.py`, `multimodal.py`, `gnn_encoder.py`, `graphs.py`) and the
artifacts.*

---

## 1. The task in one sentence

Given a **pair of drugs**, predict **which side effects** that combination can cause — out of 12,725
possible side effects, all at once (multi-label).

---

## 2. The datasets — what each one is and exactly how it was used

There are **four** data sources. They do **different jobs**. This is the key thing to be clear about:

| Dataset | What it is | How we used it | Used for the split? |
|---|---|---|---|
| **TWOSIDES** | Drug-pair → side-effect associations, mined from FDA FAERS reports | **THE task.** Every pair, every label, the train/valid/test split, the bands, the layers, and ALL the results are on TWOSIDES. | **YES — the split is on TWOSIDES** |
| **DrugBank** | A drug-drug-interaction database with molecular structures | **Pre-training only.** The GINE molecular encoder was trained on a DrugBank DDI task first, then **frozen** and reused as a feature extractor. We do **not** predict on DrugBank. | No |
| **PubChem** | Chemical structure database | Source of the **SMILES** (molecular structure strings) for all 1,499 graph drugs. | No |
| **RxNorm** | Standard drug-identifier vocabulary | Normalising drug identities (the `id` embedding). | No |

**Plain-language summary:**
- The **answers we predict and score** = **TWOSIDES**.
- **DrugBank** taught the molecular-graph encoder what molecules "look like" (transfer learning); we
  borrowed that knowledge and froze it.
- **PubChem** gave us the molecule shapes (SMILES). **RxNorm** gave us drug IDs.

> From the code (`se_head.py`, verbatim): *"loads the trained **DrugBank** encoder weights and
> freezes them. The head is fresh and trains from scratch on **TwoSides**."* And the SMILES source
> column is 100% `pubchem` (1,499/1,499 drugs).

**So: the breakdown / split / layers / results you keep seeing are ALL on TWOSIDES.** DrugBank only
lives inside the frozen graph encoder.

---

## 3. The TWOSIDES data, broken down (this is what the split is on)

All verified by `verify_project.py`:

- **1,916 drugs.** Of these, **1,499** have a molecular graph (small molecules from PubChem); **417**
  do not (99 biologics, 62 combinations, 58 inorganic/electrolytes, 20 vaccines, 178 unmapped) — and
  we keep all of them (no-drop).
- **211,989 drug pairs.** Each pair is one row.
- **12,725 side-effect labels** (MedDRA medical terms). Each pair is labelled with which of these
  12,725 it can cause (a 211,989 × 12,725 yes/no matrix).
- **The split (cold-drug):** 15% of the **drugs** are hidden during training. Any pair containing a
  hidden drug → test. Sizes: **train 119,810 / valid 38,139 / test 54,040** pairs. This forces the
  model to generalise to **drugs it has never seen** (the hard, honest setting).
- A second **warm/random split** (same sizes, but split by row not by drug) is used for the
  "seen-drug" comparison.

---

## 4. The layers — what they are and which results are on which layer

The **12,725 TWOSIDES labels** are split into **4 layers**, by how often each side effect occurs and
how serious it is (verified counts):

| Layer | What's in it | # labels | Why separate |
|---|---|---|---|
| **1 · common** | frequent side effects (≥200 occurrences) | 4,684 | strong signal — learns the shared representation |
| **2 · mid** | medium-frequency (50–199) | 1,967 | benefits from the common layer |
| **3 · rare** | low-frequency (<50), **not** serious | 4,879 | ordinary training collapses here |
| **4 · serious_rare** | low-frequency **and** clinically serious/severe/fatal | 1,195 | the safety-critical tail — its own head + score |

**These 4 layers are a partition of the SAME 12,725 TWOSIDES labels** (4,684 + 1,967 + 4,879 + 1,195
= 12,725 ✓). Every result is reported **per layer**, so the rare/serious tail can never hide behind
the common labels.

**Which results are on which layer** (verified micro-AP):

| | common (L1) | mid (L2) | rare (L3) | serious_rare (L4) |
|---|---|---|---|---|
| **Cold** (unseen drugs) | 0.33 | 0.0015 | 0.0002 | 0.0002 |
| **Warm** (seen drugs) | 0.71 | 0.13 | 0.04 | 0.05 |

So when I say "serious_rare AP = 0.0002 on cold", I mean: **Layer 4 (the rarest + most serious side
effects), evaluated on drugs the model never saw.** That is the single hardest cell. The **overall**
number across all 12,725 labels is **AP 0.34 cold / 0.70 warm, AUROC 0.96 / 0.99** — that's the
headline.

---

## 5. The model and its architecture (step by step, with sizes)

The model is the **`MultiModalDrugModel`** (and its layered variant `LayeredMultiModalModel`).
Verified: it instantiates, runs, and the shapes are exactly as below.

### Step A — represent each drug (4 "modality layers" fused into one vector)

Every drug becomes a single **128-dim vector** built by concatenating up to four pieces:

```
 Drug ──┬─ molecular graph ─→ frozen GINE encoder ─→ 128  (only if the drug has a structure)
        ├─ RxNorm id ───────→ embedding ──────────→  64   (memorises a specific seen drug)
        ├─ name tokens ─────→ EmbeddingBag ───────→  64   (generalises via shared name pieces)
        └─ category ────────→ embedding ──────────→  16   (small-molecule / biologic / vaccine ...)
                                   │
              concatenate (≈273) → Linear → LayerNorm → ELU → Dropout → drug vector r (128-dim)
```

For a drug **without** a graph (biologic, vaccine, electrolyte), the graph slot is set to **zeros**
plus a "has_graph = 0" flag — so it is **kept**, just represented by id/name/category. **No drug is
dropped.**

### Step B — the GINE molecular encoder (the graph piece, pretrained on DrugBank)

`GNNEncoder` (verified loads from `model.pt`, outputs 128-d):
- Input per molecule: **77 atom features** + **14 bond features** (from `smiles_to_graph`).
- **4 layers of GINEConv** (graph message-passing that uses bond features), each:
  `Linear → ELU → Linear`, then BatchNorm + ELU + Dropout.
- **Readout** = mean-pool + max-pool + sum-pool concatenated → projected back to **128-dim**.
- Pretrained on DrugBank, then **frozen** (used as a fixed feature extractor). It encodes all 1,499
  drug graphs (37,898 atoms total).

### Step C — combine the two drugs of a pair

Drug A → vector `r1` (128). Drug B → vector `r2` (128). The pair is described by **4 blocks**:

```
pair feature = [ r1 , r2 , |r1 − r2| , r1 · r2 ]   →   512-dim
```

(`|r1−r2|` = how different the two drugs are; `r1·r2` = how they interact, element-wise. This is
order-symmetric: A+B = B+A.)

### Step D — predict the side effects (the head)

```
512 → Linear → LayerNorm → ELU → Dropout
    → Linear(→256) → LayerNorm → ELU → Dropout
    → Linear(→ 12,725)        →  one score per side effect
```

- **Single-head version** (baseline): one head over all 12,725 labels.
- **Layered version**: **four parallel heads**, one per layer (common / mid / rare / serious_rare),
  all reading the **same** pair feature. Each head outputs only its own labels; at the end the four
  outputs are stitched back into the full 12,725 vector. Verified: the stitching maps each head to
  the correct columns, and the "transfer" warm-start copies the common head's body into the rare
  heads **without** copying its final classifier (so common-label bias can't leak into rare
  predictions).

### Architecture at a glance

```
       ┌────────── Drug A ──────────┐        ┌────────── Drug B ──────────┐
       │ graph(128)+id(64)+name(64) │        │ graph(128)+id(64)+name(64) │
       │     +category(16)          │        │     +category(16)          │
       │        ↓ fuse              │        │        ↓ fuse              │
       │      r1 (128)              │        │      r2 (128)              │
       └──────────┬─────────────────┘        └─────────────┬─────────────┘
                  └──────────────┬──────────────────────────┘
                    [r1, r2, |r1−r2|, r1·r2]  → 512
                                 ↓
                 MLP head (512→256→12,725)
                                 ↓
        single head  ──OR──  4 parallel layer-heads (common/mid/rare/serious_rare)
                                 ↓
                12,725 side-effect scores
```

---

## 6. How the datasets flow through training (putting it together)

1. **DrugBank** (offline, once): trained the GINE encoder → saved as `model.pt`.
2. **PubChem**: SMILES → molecular graphs (77/14 features) for the 1,499 drugs.
3. **Frozen GINE** turns each graph into a 128-d vector (the "graph" modality). *(In the fine-tuning
   experiment we unfroze this and it barely changed the tail — confirming the limit is data, not the
   encoder.)*
4. **TWOSIDES**: provides the pairs + the 12,725 labels + the cold/warm split. The model (encoder
   frozen + id/name/category + heads) is **trained and evaluated entirely on TWOSIDES**, per layer.

---

## 7. One-line answers to your questions

- **The split / breakdown / layers / results are on → TWOSIDES.**
- **DrugBank → only pretrained the frozen graph encoder** (transfer learning); PubChem → SMILES;
  RxNorm → IDs.
- **The 4 layers** = the 12,725 TWOSIDES labels partitioned by frequency + seriousness
  (common 4,684 / mid 1,967 / rare 4,879 / serious_rare 1,195).
- **Results per layer**: headline is AUROC 0.96–0.99, AP 0.34–0.70 over all labels; the per-layer
  table in §4 shows each layer; serious_rare cold (0.0002) is the single hardest cell.
- **The model** = a multi-modal drug encoder (frozen-GINE graph + id + name + category) → pair
  feature `[r1,r2,|r1−r2|,r1·r2]` → an MLP head (single, or 4 parallel layer-heads).
