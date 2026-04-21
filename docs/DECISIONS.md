# Technical Decisions Log

**Format:** Date — Decision — Reason — Tradeoff

---

## 2026-04-21 — Dataset: DrugBank DDI via PyTDC

**Decision:** Use DrugBank DDI (via `tdc.multi_pred.DDI`) as the primary dataset.

**Reason:** The EDA notebook proves this loads correctly and produces clean SMILES + label data with 191,808 pairs across 86 interaction types. The paper references multiple datasets but does not conclusively specify which was used.

**Tradeoff:** Twosides is the other candidate. DrugBank has more classes (86 vs ~10 major types in Twosides), making it a harder and more impressive task. DrugBank is the citable, reproducible choice via PyTDC.

---

## 2026-04-21 — Model Architecture: GAT Molecular Encoder + Pair Classifier

**Decision:** Graph Attention Network (GAT) applied per-molecule (shared encoder), then pair classification via MLP head.

**Reason:** The paper claims GNN-based DDI prediction using molecular structure. GAT is the most defensible implementation: it directly encodes molecular graph topology, uses attention over atom neighborhoods, and is a standard approach in the literature (Veličković et al., 2018).

**Architecture:**
- Atom features: 60-dim (one-hot atom type, degree, H count, charge, aromaticity)
- 3× GATConv layers with 4 attention heads each
- Global mean pooling → 128-dim drug embedding
- Concatenate pair → 256-dim → MLP → 86 logits

**Tradeoff:** A joint interaction graph (drugs as nodes, interactions as edges) would be more powerful but requires link-prediction formulation. Molecular encoder approach is simpler, interpretable, and defensible for v1.

---

## 2026-04-21 — Loss Function: Weighted Cross-Entropy

**Decision:** Use `CrossEntropyLoss` with class weights inversely proportional to class frequency.

**Reason:** DrugBank DDI has severe class imbalance. Without weighting, the model collapses to predicting the most common label (class 49). Weighted CE is the minimum-viable fix.

**Tradeoff:** Focal loss is an alternative but adds complexity. Weighted CE is sufficient for v1.

---

## 2026-04-21 — Evaluation: Original Metrics Only

**Decision:** Report only metrics computed on the DrugBank test split. Do not claim to replicate or beat any paper result.

**Reason:** The conference draft paper contains zero reported metrics for the authors' model. Any claimed comparison would be fabricated. This is the scientifically honest path.

**Metrics reported:** Top-1 accuracy, top-3 accuracy, macro-F1, majority-class baseline, per-class F1.

---

## 2026-04-21 — Multi-class: 86 classes (not binary)

**Decision:** Predict among all 86 interaction types, not binary (interaction / no interaction).

**Reason:** DrugBank DDI contains only positive pairs (every pair in the dataset has an interaction). The task is to classify the *type* of interaction. A binary classifier would require a curated negative set, which is not in the dataset. Multi-class is the correct formulation for this data.

---

## 2026-04-21 — API Framework: FastAPI

**Decision:** FastAPI with Pydantic v2 schemas.

**Reason:** Industry standard for Python ML APIs. Type-safe, auto-generates OpenAPI docs. Consistent with CLAUDE.md preference.

---

## 2026-04-21 — Demo Framework: Gradio

**Decision:** Gradio for MVP demo.

**Reason:** Fastest path to a usable interactive UI. No frontend build step. Deployable to HuggingFace Spaces trivially. Explicitly listed in CLAUDE.md as preferred for MVP.

**Tradeoff:** React would be more polished but is premature before the backend is proven.

---

## 2026-04-21 — Inference Input: SMILES only (no drug name lookup in v1)

**Decision:** Accept raw SMILES strings as inference input.

**Reason:** Drug name lookup requires either a local database or external API call (PubChem, DrugBank). Adds latency, network dependency, and complexity. SMILES is the ground-truth molecular representation.

**Tradeoff:** Less accessible to non-chemists. Deferred to v2: integrate PubChem lookup by drug name.

---

## 2026-04-21 — Deployment: Docker + docker-compose

**Decision:** Dockerfile for API + Dockerfile for demo, orchestrated via docker-compose.

**Reason:** Standard, portable, portfolio-demonstrable. Consistent with CLAUDE.md.

**Tradeoff:** Kubernetes deferred to v2. Docker-compose is sufficient for demo and portfolio.
