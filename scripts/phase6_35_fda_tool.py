#!/usr/bin/env python
"""Phase 6.35 — rebuild the precision-DDI tool on FDA CLINICAL enzyme data (replaces TDC QSAR), + revalidate.

FDA 'Table of Substrates, Inhibitors and Inducers' = the authoritative clinical reference. 86 index drugs
with accurate CYP + transporter (P-gp/BCRP/OATP) roles: inhibitor / substrate / inducer. Weighted by real
GTEx liver expression + documented subgroup multipliers. Also re-runs the clinical spot-check that TDC
failed (1/12), and checks textbook DDI pairs. Out -> subgroup_tool_data_fda.json + validation print.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "research" / "phase6"
fda = json.loads((ROOT / "data/external/fda/fda_drug_enzyme.json").read_text(encoding="utf-8"))
tpm_raw = json.loads((ROOT / "data/external/gtex/enzyme_liver_tpm.json").read_text())


def norm(e):
    e = e.strip()
    return "CYP3A4" if e in ("CYP3A", "CYP3A4/5") else e


# merge enzyme TPM under normalized names (max for 3A4/3A5)
tpm = {}
for k, v in tpm_raw.items():
    if v is None:
        continue
    n = norm(k); tpm[n] = max(tpm.get(n, 0), v)
ENZYMES = [e for e in tpm if tpm[e] and tpm[e] > 2]     # expressed in liver

# documented subgroup capacity multipliers (female/male ratio; elderly/child factors)
SEX_FM = {"CYP1A2": 0.62, "CYP2B6": 1.3, "CYP2C8": 0.95, "CYP2C9": 0.9, "CYP2C19": 1.0,
          "CYP2D6": 1.0, "CYP3A4": 1.5, "P-gp": 0.8, "BCRP": 1.0, "OATP1B1": 1.0, "OATP1B3": 1.0, "MATE1": 1.0}
SUBGROUPS = {
    "man":     {"sex": "m", "vuln": 1.0}, "woman": {"sex": "f", "vuln": 1.0},
    "elderly": {"sex": "m", "vuln": 1.5, "cap": 0.7}, "child": {"sex": "m", "vuln": 1.2, "cap": 0.45},
}


def cap(e, sg):
    c = SUBGROUPS[sg]
    f = SEX_FM.get(e, 1.0) if c["sex"] == "f" else 1.0
    return f * c.get("cap", 1.0)


# build drug records over the expressed enzymes
drugs = []
for name, roles in fda.items():
    inh = sorted({norm(e) for e in roles.get("inhibits", []) if norm(e) in ENZYMES})
    sub = sorted({norm(e) for e in roles.get("substrate_of", []) if norm(e) in ENZYMES})
    ind = sorted({norm(e) for e in roles.get("induces", []) if norm(e) in ENZYMES})
    if inh or sub or ind:
        drugs.append({"name": name, "inh": inh, "sub": sub, "ind": ind})
drugs.sort(key=lambda d: d["name"])
blob = {"enzymes": ENZYMES, "tpm": {e: tpm[e] for e in ENZYMES}, "sex_fm": SEX_FM,
        "subgroups": SUBGROUPS, "drugs": drugs, "source": "FDA clinical table + GTEx expression"}
(OUT / "subgroup_tool_data_fda.json").write_text(json.dumps(blob, ensure_ascii=False), encoding="utf-8")
byn = {d["name"]: d for d in drugs}

# ---- revalidate: clinical spot-check ----
KNOWN = {"ketoconazole": "CYP3A4", "itraconazole": "CYP3A4", "clarithromycin": "CYP3A4",
         "fluconazole": "CYP2C9", "fluvoxamine": "CYP1A2", "quinidine": "CYP2D6"}
nm = nt = 0
print(f"FDA tool: {len(drugs)} drugs | enzymes: {ENZYMES}")
print("--- clinical spot-check (inhibitors) ---")
for d, e in KNOWN.items():
    r = byn.get(d)
    if not r:
        print(f"  {d}: not listed"); continue
    nt += 1; ok = e in r["inh"]; nm += ok
    print(f"  {d}: expected {e} | ours inhibits {r['inh']} -> {'OK' if ok else 'MISS'}")
print(f"  spot-check accuracy: {nm}/{nt}")

# ---- textbook DDI pairs: should flag with correct mechanism ----
print("--- textbook interaction pairs ---")
def mechanism(a, b):
    A, B = byn.get(a), byn.get(b)
    if not A or not B:
        return "one drug not listed"
    hits = []
    for e in ENZYMES:
        if e in A["inh"] and e in B["sub"]:
            hits.append(f"{a} inhibits {e} -> {b} accumulates")
        if e in B["inh"] and e in A["sub"]:
            hits.append(f"{b} inhibits {e} -> {a} accumulates")
        if e in A["ind"] and e in B["sub"]:
            hits.append(f"{a} induces {e} -> {b} less effective")
        if e in B["ind"] and e in A["sub"]:
            hits.append(f"{b} induces {e} -> {a} less effective")
    return hits or "no metabolic interaction found"
for a, b in [("ketoconazole", "midazolam"), ("fluconazole", "warfarin"), ("clarithromycin", "simvastatin"),
             ("rifampin", "midazolam"), ("fluvoxamine", "caffeine"), ("quinidine", "dextromethorphan")]:
    print(f"  {a} + {b}: {mechanism(a, b)}")
