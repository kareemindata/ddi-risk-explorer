"""Curated demo pairs for DDI Risk Explorer (Phase 1).

Artifact-backed only — drug names resolve against the committed TWOSIDES inventory and
representation map. Each pair illustrates a distinct product story; no clinical claim is
invented (the interaction narratives below are illustrative case framings, not assertions).
"""

DEMO_PAIRS = [
    {"drug_1": "Aspirin", "drug_2": "Omeprazole", "case_type": "common",
     "illustrates": "Two validated molecular graphs; common-band side effects; standard model confidence."},
    {"drug_1": "Aspirin", "drug_2": "Warfarin", "case_type": "serious_rare_signal",
     "illustrates": "Graph pair surfacing serious-band side effects; serious-rare triage + known PV signal column."},
    {"drug_1": "adalimumab", "drug_2": "Methotrexate", "case_type": "non_graph_biologic",
     "illustrates": "Biologic (adalimumab) has no molecular graph -> prediction unavailable; "
                    "no fake graph forced; known evidence + representation status only."},
    {"drug_1": "Aminophylline", "drug_2": "Furosemide", "case_type": "combination_product",
     "illustrates": "Aminophylline is a product-level concept recovered as COMPONENT graphs "
                    "(theophylline + ethylenediamine); representation status flags the decomposition."},
    {"drug_1": "Vitamin D", "drug_2": "Warfarin", "case_type": "recovered_representation",
     "illustrates": "Vitamin D is a Stage-4 RECOVERED single graph; pair is predictable but the card "
                    "flags that recovery is a representation-quality improvement (predictive gain NOT established)."},
]
