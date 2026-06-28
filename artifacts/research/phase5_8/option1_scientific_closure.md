# Phase 5.8 — Final Report: Latent-Mechanism Probing of Learned DDI Representations
## (Option 1 — Scientific Closure, publication-grade endpoint)

> Diagnostic study; no retraining, no external data, no architecture change. Source checkpoint:
> `rq5_asl_fulldata.pt` (ASL-trained `MultiModalDrugModel`, full-data / seen-drug / semi-cold regime).
> Provenance 2026-06-28. Raw: `probe_results.json`.

### Abstract
We ask whether an already-trained multimodal DDI model has internally acquired *latent pharmacological
mechanism* structure that downstream prediction fails to exploit. Probing the model's drug and pair
representations, we find the learned drug embedding is **dominated by molecular structure** and that
**chemical** properties (scaffold, functional groups) are strongly linearly decodable, whereas
**pharmacological mechanism cannot be assessed at all** because no mechanism labels exist in the
project and the relevant strict-cold (inductive) checkpoints were never persisted. We therefore report
an **epistemically underdetermined** result (verdict E): the representation demonstrably encodes
*chemistry*, but the presence or absence of latent *mechanism* is **not testable** with the available
information. This is a valid **limit result** that constrains the design of any future mechanism-aware
system.

### 1. Empirical findings (observed signals — facts)
| analysis | metric | value | chance/reference |
|---|---|---|---|
| Modality contribution (inference-time masking, CKA of masked vs full drug embedding) | CKA | **graph 0.319**; id 0.916; name 0.937; cat 0.972 | 1.0 = no effect |
| Chemical scaffold organisation | Murcko 1-NN purity | **0.637** | chance 0.181 |
| Functional-group decodability (held-out 5-fold) | mean balanced-acc | **0.72** | 0.50 |
| Functional-group enrichment | mean AP/prevalence | **8.3×** | 1× |
| product_type (TRIVIAL control — a model input) | 1-NN purity | 0.956 | — |
| Serious-rare discriminability (transductive) | fresh-probe / head / floor macro-AP | **0.0179 / 0.0145 / 0.00024** | floor |
| Common discriminability (control, transductive) | fresh-probe / head / floor | 0.149 / 0.117 / 0.053 | floor |
| Pair vs drug information | macro-AP pair / drug-only | 0.154 / 0.135 | — |

**Interpretation-free reading:** (i) the drug embedding's geometry is driven by the frozen structural
(graph) modality; learned identity/name/category contribute little. (ii) Chemistry is strongly encoded
and decodable. (iii) On seen drugs, a fresh per-label probe slightly outperforms the model's own head
on serious-rare — **but by the same margin on common labels**, indicating a generic shared-head
inefficiency, not a tail-specific phenomenon. (iv) Pair representations carry modestly more
label-relevant information than drug embeddings.

### 2. Separation of observed signals vs untestable claims
- **Observed (supported by data):** structure/chemistry is encoded and decodable; the embedding is
  structure-dominated; the head is mildly sub-optimal vs per-label probes (general, not tail-specific).
- **Untestable (no admissible evidence):** whether the representation encodes pharmacological
  **mechanism** (enzyme/transporter/target/pathway). No in-project mechanism labels exist; external
  annotation is out of scope; the strict-cold (inductive) failure-regime checkpoints were not
  persisted. **No probe can be constructed**, so the claim is neither confirmed nor refuted.

### 3. Why the result is epistemically underdetermined (justification)
Confirming "latent mechanism" requires a **positive decoding test against a mechanism target**.
Such a target is absent by construction (no mechanism labels; external data forbidden). The only
available targets are chemistry (a proxy already shown insufficient for serious-rare in Phase 5.5M) and
observed side-effect endpoints (which conflate mechanism with reporting bias and indication). Because
the *test itself cannot be built*, the question is **undecidable on the available information** — this
is underdetermination by missing measurement, distinct from a null result.

### 4. Framing as a valid negative/limit result
The study yields three durable, publishable conclusions that do **not** depend on a positive:
1. **A structure-saturated representation is insufficient for serious-rare DDI signal** — corroborated
   here (structure-dominated embedding) and in Phase 5.5M (structural transfer failed).
2. **Mechanism is not identifiable from endpoint-only supervision + structural features** — a
   representational-side confirmation of the Phase-5.75 conclusion that mechanism requires external
   drug-intrinsic biology.
3. **Transductive seen-drug evaluation cannot adjudicate inductive (cold) generalisation** — and the
   apparent "probe beats head" signal is a general head inefficiency, not evidence of unexploited
   mechanism.

### 5. Key conclusions
- **Verdict: E — undetermined.** The model encodes chemistry, not (testably) mechanism.
- The bottleneck is **representational content and missing measurement**, not model capacity or routing.
- No architecture is recommended from this phase (the verdict precedes any design).
- Reproducibility lesson, recorded: **future training runs must persist checkpoints + activation
  hooks**, or representation analysis of the decisive (strict-cold) models is impossible.
