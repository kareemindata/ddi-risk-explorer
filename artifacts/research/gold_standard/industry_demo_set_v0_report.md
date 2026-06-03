# DDI Risk Explorer — 10-Case Industry Demo (PV Evidence Review)

**Product claim:** AI-assisted **pharmacovigilance evidence review and DDI risk triage**.
**NOT claimed:** a validated clinical decision system; diagnosis/treatment advice; a calibrated probability. Model scores are uncalibrated ranking signals; FAERS is a statistical signal, not proof.

## The reviewer workflow these cases demonstrate
1. search a **drug pair**; 2. see **ranked serious-rare risks**; 3. open the **evidence drawer** (FAERS PRR/ROR + counts, drug-label/PubMed pointers, internal RQ6 signal, provenance); 4. understand **uncertainty / indication confounding / representation limits**; 5. **export a safety-review report**.

## Cases

### 1. [corroborated_serious_rare] Captopril + atorvastatin -> Reperfusion arrhythmia (serious/rare)
- **Why useful:** Model ranks a serious, rare event for the pair AND it is independently corroborated by FAERS disproportionality + an internal RQ6 signal — the system surfaces a tail risk a frequency-filtered checker would bury, with converging evidence a reviewer can act on.
- **Model:** score 0.1829, rank 433, priority medium (uncalibrated)
- **FAERS:** co-reports 1, PRR 580.137, ROR 581.13, signal True
- **Label/PubMed:** label mention False, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** False
- **Representation:** molecular_graph + molecular_graph
- **Reviewer takeaway:** Strong candidate for expert PV review: multiple independent signals agree. Verify the label/case literature before any clinical interpretation.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 2. [corroborated_serious_rare] Folic Acid + Allopurinol -> Ischaemic nephropathy (serious/rare)
- **Why useful:** Model ranks a serious, rare event for the pair AND it is independently corroborated by FAERS disproportionality + an internal RQ6 signal — the system surfaces a tail risk a frequency-filtered checker would bury, with converging evidence a reviewer can act on.
- **Model:** score 0.1423, rank 369, priority low (uncalibrated)
- **FAERS:** co-reports 2, PRR 59.802, ROR 59.814, signal True
- **Label/PubMed:** label mention False, PubMed 2 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** False
- **Representation:** molecular_graph + molecular_graph
- **Reviewer takeaway:** Strong candidate for expert PV review: multiple independent signals agree. Verify the label/case literature before any clinical interpretation.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 3. [corroborated_serious_rare] Diazepam + Citalopram -> Congenital pulmonary hypertension (serious/rare)
- **Why useful:** Model ranks a serious, rare event for the pair AND it is independently corroborated by FAERS disproportionality + an internal RQ6 signal — the system surfaces a tail risk a frequency-filtered checker would bury, with converging evidence a reviewer can act on.
- **Model:** score 0.1956, rank 585, priority high (uncalibrated)
- **FAERS:** co-reports 3, PRR 58.728, ROR 58.76, signal True
- **Label/PubMed:** label mention False, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** False
- **Representation:** molecular_graph + molecular_graph
- **Reviewer takeaway:** Strong candidate for expert PV review: multiple independent signals agree. Verify the label/case literature before any clinical interpretation.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 4. [flagged_indication_confounding] Doxorubicin + rituximab -> Diffuse large B-cell lymphoma recurrent (severe/rare)
- **Why useful:** A very high FAERS PRR that the system FLAGS as likely indication confounding (a malignancy event with oncology/supportive-care drugs) — showing the product does not blindly trust a big number.
- **Model:** score 0.1675, rank 688, priority medium (uncalibrated)
- **FAERS:** co-reports 1010, PRR 582.175, ROR 599.605, signal True
- **Label/PubMed:** label mention False, PubMed 401 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** True
- **Representation:** molecular_graph + non_graph_biologic
- **Reviewer takeaway:** Do NOT escalate on PRR alone: the signal probably reflects shared indication (disease progression), not a drug-drug interaction. The system makes this risk explicit for the reviewer.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 5. [flagged_indication_confounding] pegfilgrastim + Prednisone -> T-cell lymphoma recurrent (severe/extreme)
- **Why useful:** A very high FAERS PRR that the system FLAGS as likely indication confounding (a malignancy event with oncology/supportive-care drugs) — showing the product does not blindly trust a big number.
- **Model:** score 0.0955, rank 1072, priority low (uncalibrated)
- **FAERS:** co-reports 3, PRR 135.6, ROR 135.731, signal True
- **Label/PubMed:** label mention False, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** True
- **Representation:** non_graph_fallback + molecular_graph
- **Reviewer takeaway:** Do NOT escalate on PRR alone: the signal probably reflects shared indication (disease progression), not a drug-drug interaction. The system makes this risk explicit for the reviewer.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 6. [internal_signal_only] Amlodipine + Mirtazapine -> Gastrointestinal mucosal necrosis (severe/rare)
- **Why useful:** Internal TWOSIDES/RQ6 flag but NO external corroboration (no FAERS signal, no label/PubMed) — the system shows when evidence is thin instead of overstating it.
- **Model:** score 0.172, rank 843, priority high (uncalibrated)
- **FAERS:** co-reports 0, PRR 0.0, ROR 0.0, signal False
- **Label/PubMed:** label mention False, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** False
- **Representation:** molecular_graph + molecular_graph
- **Reviewer takeaway:** Lower-confidence: needs external evidence or expert input before action; honest 'insufficient external corroboration' is itself a useful reviewer output.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 7. [no_drop_non_graph_coverage] Teriparatide + Vitamin D -> Endometrial cancer metastatic (severe/rare)
- **Why useful:** One drug is a non-graph biologic/electrolyte: the no-drop model still scores it via id/name/category (NO fake molecular graph) and labels the result representation-limited.
- **Model:** score 0.2319, rank 159, priority high (uncalibrated)
- **FAERS:** co-reports 0, PRR 0.0, ROR 0.0, signal False
- **Label/PubMed:** label mention True, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** True
- **Representation:** non_graph_biologic + recovered_single_graph
- **Reviewer takeaway:** Coverage win — the pair is not silently dropped — but treat the score as representation-limited; lean on the evidence column, not the model, here.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 8. [recovered_representation] Vitamin D + Atenolol -> Stoma site haemorrhage (severe/rare)
- **Why useful:** Uses a Stage-4 RECOVERED molecular graph for a drug — a representation-integrity improvement whose predictive gain is NOT established (flagged honestly).
- **Model:** score 0.1909, rank 1007, priority high (uncalibrated)
- **FAERS:** co-reports 0, PRR 0.0, ROR 0.0, signal False
- **Label/PubMed:** label mention False, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** False
- **Representation:** recovered_single_graph + molecular_graph
- **Reviewer takeaway:** Representation recovered with provenance; score confidence reduced — the system distinguishes a data-quality improvement from a predictive claim.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 9. [control_purity_surprise] Aspirin + Alendronate -> Tendon necrosis (severe/extreme)
- **Why useful:** A candidate we internally treated as an UNSUPPORTED control turns out to carry an external FAERS signal — the system catches the surprise instead of hiding it.
- **Model:** score 0.2023, rank 764, priority high (uncalibrated)
- **FAERS:** co-reports 1, PRR 84.014, ROR 84.022, signal True
- **Label/PubMed:** label mention False, PubMed 0 (keyword; weak unless read)
- **Known vs predicted:** predicted_only | **confounding risk:** False
- **Representation:** molecular_graph + molecular_graph
- **Reviewer takeaway:** The evidence layer is a safety net: it flags items the internal pipeline mislabeled, preventing a false 'no signal' conclusion.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.

### 10. [common_label_workload] Calcium Chloride + Sodium Chloride -> Weight increased (moderate/common)
- **Why useful:** A common, lower-severity event the model ranks highly for almost every pair — shown to contrast with the serious-rare triage that elevates the tail.
- **Model:** score 0.5737, rank None, priority low (uncalibrated)
- **FAERS:** co-reports 500, PRR 0.977, ROR 0.977, signal False
- **Label/PubMed:** label mention False, PubMed 398 (keyword; weak unless read)
- **Known vs predicted:** known_and_predicted | **confounding risk:** False
- **Representation:** non_graph_electrolyte + non_graph_electrolyte
- **Reviewer takeaway:** Routine/expected; the serious-rare filter exists precisely so reviewers are not buried under common events like this one.
- **Does NOT claim:** Not a diagnosis or treatment recommendation. Not a validated clinical decision system. Model score is an uncalibrated ranking signal, not a probability. FAERS disproportionality is a statistical signal, not proof of causation. Evidence supports a human reviewer; it does not establish truth.
