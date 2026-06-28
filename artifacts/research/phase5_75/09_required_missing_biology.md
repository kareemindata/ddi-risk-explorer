# Phase 5.75 — Required Missing Biological Knowledge (Deliverable 9)

> No code, no acquisition in this phase — this specifies WHAT is missing, its source, and its leakage
> class. Provenance 2026-06-28.

## What the hypothesis needs but the project does NOT have
The entire mechanism-routing program rests on **drug-intrinsic mechanism annotations** that are absent
from TWOSIDES and not derivable from SMILES:

| missing knowledge | public source | granularity | leakage class | acquisition effort | criticality |
|---|---|---|---|---|---|
| **CYP/UGT enzyme role** (substrate/inhibitor/inducer) | DrugBank (enzymes), FDA/Flockhart CYP table, PharmGKB | per drug × enzyme | **SAFE (drug-intrinsic)** | medium (license/curate) | **CRITICAL (PK)** |
| **Transporters** (P-gp, OATP, BCRP) | DrugBank transporters | per drug × transporter | SAFE | medium | high (PK) |
| **Drug → target (protein)** | ChEMBL, DrugBank targets, DGIdb | per drug × protein | SAFE | medium | **CRITICAL (PD)** |
| **Target → pathway** | Reactome, KEGG (via UniProt) | per protein × pathway | SAFE | medium | high (PD) |
| **ATC / mechanism-of-action class** | WHO ATC, DrugBank categories | per drug | SAFE (but coarse) | low | medium (weak prior) |
| Idiosyncratic/immunologic risk (HLA) | PharmGKB clinical annotations | per drug | SAFE | high | scopes A4 |
| **Curated pair-level DDI mechanisms** | DrugBank DDI, ONC High-Priority DDI list | per **pair** | **LEAKY — answer key** | — | **FORBIDDEN as input**; explainability/validation only |

## Coverage reality (sets the achievable scope)
- ~1,499 small molecules are the only candidates for enzyme/target annotation; the **417 non-graph
  products** (biologics, vaccines, electrolytes, FDC, unresolved) will largely lack targets/enzymes →
  mechanism routing is a **small-molecule-subset** claim, full universe handled by fallback modalities.
- Annotation completeness skews to well-studied drugs → expect a usable annotated core of perhaps a
  few hundred to ~1,000 drugs; the routed evaluation must report annotation coverage honestly.

## Acquisition principle (when authorised — NOT now)
1. Pull **drug-intrinsic** edges only (Drug→Enzyme/Transporter/Target; Target→Pathway).
2. Tag provenance + completeness per drug; never impute missing as "no role" silently.
3. Keep all **pair-level** DDI assertions in a quarantined `audit_only/` store, usable only for post
   hoc mechanism validation, never as a model input on the cold benchmark.
4. Approximated targets (structure→target ML predictors) allowed only if flagged as approximations
   with their own error budget.

## If the data cannot be obtained
Then mechanism routing is **not testable on this project** (verdict E in `12_…`), and the honest
position is: the hypothesis requires biology the dataset and accessible KBs cannot supply at adequate
coverage — a scientific limitation, not a modelling failure.
