# RxNorm-ID Embedding Leakage Report — Phase 3 / Gate A

> Provenance: 2026-06-26 · branch refactor/risk-stratified-progressive-transfer · author hand-authored
> this session from code reads (`multimodal.py`, `run_layered_experiment.py`) + the split audit. No training.

## Explicit answers

| question | answer (from code + data) |
|---|---|
| Is the RxNorm vocabulary built from all drugs or train drugs only? | **ALL drugs.** `id_vocab = enumerate(rq5_drug_id_vocab.csv)` = **1,916** (`load_everything:53-54`). |
| Are embeddings allocated for held-out test drugs before training? | **Yes.** `self.id_emb = nn.Embedding(n_drugs=1916, id_dim)` (`multimodal.py:43`) — a row exists for all **292** held-out drugs (verified: 292/292 in vocab). |
| Are those held-out rows updated during training? | **No.** Held-out drugs appear in **0** train pairs (split audit: `heldout_drugs_test_only=292`, all test-only), so their `id_emb` rows receive **no gradient**. |
| At test time, what do held-out drug IDs use? | **Random, untrained embeddings** (default `nn.Embedding` ~N(0,1), never updated). For held-out drugs the ID modality is **noise, not signal** → no leakage from the held-out drug itself. |
| Does the model use test-drug identity in a way that weakens cold validity? | **Partially — via the SEEN partner.** 50,134 / 54,040 test pairs (92.8%) pair one unseen drug with a **seen** drug whose `id_emb` IS trained. So 92.8% of test pairs carry a trained identity signal for one endpoint → the cold score is **optimistic** relative to a strict both-unseen split. Only **3,906** (7.2%) test pairs are strictly both-unseen (both IDs random). |
| Would a no-ID / OOV-ID ablation be required before claiming cold generalization? | **Yes — mandatory.** Without it, "cold-drug generalization" is not isolatable from the seen-partner ID signal. |

## Risk classification

**MEDIUM (optimism, not classic leakage).** No test pair/label was memorised (pair-disjoint, verified).
The concern is that the learned identity of seen partner drugs inflates the semi-cold score. This is
inherent to a ">=1-unseen-drug" inductive split and must be **disclosed and labelled**, not hidden.

## Ablation / config plan (NO training here — Phase 5 executes)

Configs prepared in `weak_labels/pu_sensitivity_config.json` are loss-side; the ID ablations below
are model-side and are recorded here as the required Phase-5 matrix (config-only, no run):

| arm | id modality | purpose |
|---|---|---|
| `full` | trained RxNorm-ID for all drugs (current) | reference (semi-cold optimism baseline) |
| `no_id` | drop `id_emb` entirely | isolate non-identity generalization (name+cat+graph+flags) |
| `oov_id` | map every held-out drug to a single shared OOV token | held-out drugs get the same untrained-but-consistent vector; partner ID kept |
| `strict_both_unseen_eval` | full model, **evaluate only the 3,906 both-unseen test pairs** | the genuinely inductive metric |
| `product_type_only` (if feasible) | category + flags only, no id/name/graph | trivial-control lower bound |

**Caveat (carry forward):** the strict both-unseen subset is 7.2% of test pairs; its **serious-rare**
slice is likely too few positives to estimate — the sensitivity may be **underpowered**, which is
itself consistent with the project's serious-rare noise-floor thesis, not a clean win or refutation.

## Required Phase-8 wording (claims gate)

Relabel the split everywhere (snapshot, paper §III, figures) as a **">=1-unseen-drug inductive
split"**, not "drug-disjoint / unseen drugs". Any cold-generalization statement must cite the
both-unseen subset + ID ablation, or be downgraded to "pair-novel inductive (>=1 unseen drug)".
