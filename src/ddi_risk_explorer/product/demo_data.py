"""Curated demo pairs for DDI Risk Explorer (Phase 1).

Artifact-backed only — drug names resolve against the committed TWOSIDES inventory and
representation map. Each pair illustrates a distinct product story; no clinical claim is
invented (the interaction narratives below are illustrative case framings, not assertions).
"""

DEMO_PAIRS = [
    {"drug_1": "Aspirin", "drug_2": "Omeprazole", "case_type": "common",
     "illustrates": "Two validated molecular graphs; common-band side effects; standard model confidence.",
     "explain_note": "Baseline case: both drugs are validated molecular graphs, so the full-data model "
                     "scores at STANDARD confidence. Expect common-band predictions; serious-rare triage is "
                     "quiet here — that is the correct, non-alarming behaviour for a routine pair."},
    {"drug_1": "Aspirin", "drug_2": "Warfarin", "case_type": "serious_rare_signal",
     "illustrates": "Graph pair surfacing serious-band side effects; serious-rare triage + known PV signal column.",
     "explain_note": "Watch the known-PV-signal column (PRR/IC025) and the serious-rare filter: this is where "
                     "the product elevates serious signals a frequency-filtered checker would bury. Predictions "
                     "are uncalibrated triage hints, not probabilities."},
    {"drug_1": "adalimumab", "drug_2": "Methotrexate", "case_type": "non_graph_biologic",
     "illustrates": "adalimumab is a biologic with no molecular graph; the full-data model still scores it via "
                    "id/name/category modalities (graph slot zeroed — NO fake graph), at REDUCED confidence.",
     "explain_note": "The no-drop win: the legacy graph-only model could not score a biologic at all; the "
                     "full-data model predicts it via non-graph modalities and labels the card "
                     "representation-limited. No fake molecular graph is fabricated."},
    {"drug_1": "Aminophylline", "drug_2": "Furosemide", "case_type": "combination_product",
     "illustrates": "Aminophylline is a product-level concept (theophylline + ethylenediamine) recovered as "
                    "COMPONENT graphs; scored via id/name/category at REDUCED confidence.",
     "explain_note": "Combination/product concept: representation status flags the component decomposition. "
                     "End-to-end component-graph pooling is future work; for now it is scored via non-graph "
                     "modalities and flagged representation-limited."},
    {"drug_1": "Vitamin D", "drug_2": "Warfarin", "case_type": "recovered_representation",
     "illustrates": "Vitamin D is a Stage-4 RECOVERED single graph; predictable but flagged REDUCED confidence.",
     "explain_note": "Recovered-representation case: the card explicitly states recovery is a "
                     "representation-quality improvement whose PREDICTIVE gain is NOT established (Stage-4 "
                     "experiment was a statistical null). Confidence is reduced accordingly."},
]
