# Model Card: DDI Risk Explorer v1

**Last updated:** 2026-04-21

---

## Model Overview

| Property | Value |
|---|---|
| Name | DDI Risk Explorer v1 |
| Task | Multi-class drug-drug interaction type classification (86 classes) |
| Architecture | Graph Attention Network (GAT) molecular encoder + MLP pair classifier |
| Dataset | DrugBank DDI via PyTDC · 191,808 drug pairs · 86 interaction types |
| Input | Two SMILES strings (one per drug) |
| Output | Ranked list of interaction types with softmax probabilities |
| Framework | PyTorch + PyTorch Geometric |

---

## Intended Use

- **Research demonstration** of GNN-based molecular interaction prediction
- **Educational purposes**: understanding DDI prediction methodology
- **Portfolio demonstration** of research-to-production ML engineering
- **Benchmarking**: baseline for future DDI prediction research

## Not Intended For

- Clinical decision-making of any kind
- Medical prescription guidance or drug safety assessment
- Replacement for pharmacist or physician consultation
- Production pharmaceutical or hospital systems

---

## Training Data

**Dataset:** DrugBank DDI, accessed via Therapeutics Data Commons (PyTDC)

| Split | Pairs |
|---|---|
| Train | 134,265 |
| Validation | 19,181 |
| Test | 38,362 |
| **Total** | **191,808** |

**Interaction classes:** 86 types (e.g., "Drug A may increase the hepatotoxic activities of Drug B")

**Class distribution:** Severely skewed. The most common class (label 49: "risk or severity of adverse effects") accounts for a disproportionate fraction. Many rare classes have few examples.

**Drug representation:** SMILES strings from DrugBank.

**Data limitation:** All pairs in this dataset represent *known positive interactions*. The model was not trained on confirmed non-interacting pairs. The task is interaction *type* classification, not interaction detection (binary).

---

## Model Architecture

```
Drug A SMILES ──→ Molecular graph ──→ GATConv × 3 (256-dim, 4 heads) ──→ mean pool ──→ 128-dim
Drug B SMILES ──→ Molecular graph ──→ GATConv × 3 (256-dim, 4 heads) ──→ mean pool ──→ 128-dim
                                                                     concat [256-dim] ──→ MLP ──→ 86 logits
```

**Encoder:** Shared GAT with 3 layers and 4 attention heads. Global mean pooling produces a 128-dim drug embedding.

**Classifier:** MLP: Linear(256→256) + LayerNorm + ELU + Dropout → Linear(256→128) + LayerNorm + ELU + Dropout → Linear(128→86).

**Loss:** Cross-entropy with class weights inversely proportional to class frequency.

**Atom features (62-dim):**
- Atom type one-hot (44 types + other)
- Degree (0–6)
- Implicit H count (0–4)
- Formal charge (−2 to +2)
- Is aromatic (binary)

**Parameters:** ~1.5M (exact count printed at training time)

---

## Evaluation Metrics

> These will be filled in after running `python scripts/evaluate_model.py`.

| Metric | Value | Notes |
|---|---|---|
| Test Accuracy (top-1) | **39.27%** | On 38,362 held-out pairs |
| Test Accuracy (top-3) | **76.24%** | Whether true label is in top 3 |
| Test Macro-F1 | **42.03%** | Averaged equally across all 86 classes |
| Majority-class baseline (top-1) | 31.72% | Always predict most common class |

**Evaluation note:** The original research paper this repo is based on does not report quantitative performance metrics for any specific GNN model. All metrics above are independently computed on the standard PyTDC DrugBank DDI test split. No comparison to paper-reported numbers is possible or claimed.

---

## Limitations

1. **Class imbalance:** Rare interaction types are systematically underrepresented. Weighted cross-entropy partially compensates but does not eliminate this.

2. **Data quality dependency:** Model accuracy is bounded by DrugBank annotation quality. Errors in the training labels propagate to predictions.

3. **No confirmed negatives:** The dataset contains only positive drug pairs. The model cannot distinguish "no interaction" from rare interaction types.

4. **SMILES coverage:** Some DrugBank SMILES fail to parse with RDKit (~<0.1% of pairs). These are silently dropped.

5. **Generalization:** Performance on novel drug scaffolds not seen during training is unknown. The model has no explicit mechanism to handle distribution shift.

6. **Interpretability:** GNN attention weights are not exposed in v1. The model is a black box from the user's perspective.

7. **No calibration:** Softmax probabilities are not calibrated. The reported probability should not be interpreted as a true confidence estimate.

---

## Ethical Considerations

1. **Risk of misuse:** Interaction predictions could be misinterpreted as clinical guidance. The system must display a prominent disclaimer at all times.

2. **Algorithmic bias:** If certain drug classes or patient populations are underrepresented in DrugBank, the model may perform worse for those groups.

3. **Error consequences:** In a medical context, false negatives (missed interactions) or false positives (predicted interactions that don't exist) could both cause harm. This model is not validated for safety.

4. **Data privacy:** This model was trained on publicly available DrugBank data. No patient data was used.

---

## Disclaimer

**This model is for research and educational purposes only. It has not been clinically validated and must not be used to guide medical, pharmaceutical, or clinical decisions. Drug-drug interaction assessment requires consultation with a qualified healthcare professional.**
