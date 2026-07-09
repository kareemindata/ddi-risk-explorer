#!/usr/bin/env python
"""Build the IEEE-style Word paper (paper/PrecisionDDI_IEEE.docx) from the honest results."""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
OUT = ROOT / "paper" / "PrecisionDDI_IEEE.docx"
POS = RGBColor(0x2E, 0x7D, 0x5B); LIM = RGBColor(0xA3, 0x42, 0x37); GREY = RGBColor(0x55, 0x55, 0x55)
SERIF = "Times New Roman"

doc = Document()
st = doc.styles["Normal"]; st.font.name = SERIF; st.font.size = Pt(9.5)
st.paragraph_format.space_after = Pt(4); st.paragraph_format.line_spacing = 1.0

s0 = doc.sections[0]
for m in ("left_margin", "right_margin"): setattr(s0, m, Inches(0.62))
for m in ("top_margin", "bottom_margin"): setattr(s0, m, Inches(0.7))


def set_cols(section, num, space=360):
    sp = section._sectPr; cols = sp.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); sp.append(cols)
    cols.set(qn("w:num"), str(num)); cols.set(qn("w:space"), str(space))


def para(text="", size=9.5, bold=False, italic=False, align=AL.JUSTIFY, before=0, after=4, color=None):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size); r.font.name = SERIF
    if color: r.font.color.rgb = color
    return p


def heading(n, text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(9); p.paragraph_format.space_after = Pt(3)
    r = p.add_run(f"{n}.  {text}"); r.bold = True; r.font.size = Pt(10.5); r.font.name = SERIF


def subhead(text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text); r.italic = True; r.bold = True; r.font.size = Pt(9.5)


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(2)
        r = p.add_run(it); r.font.size = Pt(9.5); r.font.name = SERIF


def figure(name, cap, width=3.15):
    p = doc.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    c = doc.add_paragraph(); c.alignment = AL.CENTER; c.paragraph_format.space_after = Pt(6)
    r = c.add_run(cap); r.font.size = Pt(8); r.font.name = SERIF


def table(caption, headers, rows, colored=None):
    cp = doc.add_paragraph(); cp.paragraph_format.space_before = Pt(4); cp.paragraph_format.space_after = Pt(2)
    r = cp.add_run(caption); r.font.size = Pt(8); r.italic = True
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]; cell.paragraphs[0].alignment = AL.CENTER
        rr = cell.paragraphs[0].add_run(h); rr.bold = True; rr.font.size = Pt(8); rr.font.name = SERIF
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for j, val in enumerate(row):
            para0 = cells[j].paragraphs[0]; para0.alignment = AL.LEFT if j == 0 else AL.CENTER
            rr = para0.add_run(str(val)); rr.font.size = Pt(8); rr.font.name = SERIF
            if colored and (ri, j) in colored:
                rr.font.color.rgb = colored[(ri, j)]; rr.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---- Title block (single column) ----
tp = doc.add_paragraph(); tp.alignment = AL.CENTER; tp.paragraph_format.space_after = Pt(2)
tr = tp.add_run("Frequency-Stratified Transfer for Drug–Drug Interaction Prediction:")
tr.bold = True; tr.font.size = Pt(17); tr.font.name = SERIF
tr2 = tp.add_run("\nWhat Transfers, What Does Not, and an Honest Baseline")
tr2.bold = True; tr2.font.size = Pt(17); tr2.font.name = SERIF
ap = doc.add_paragraph(); ap.alignment = AL.CENTER; ap.paragraph_format.space_after = Pt(8)
for line, sz in [("Kareem Khaled", 11), ("PrecisionDDI Research · PhD Candidate · Cairo, Egypt", 9),
                 ("kareemuottawaphd@gmail.com", 9)]:
    rr = ap.add_run(line + "\n"); rr.font.size = Pt(sz); rr.font.name = SERIF

abp = doc.add_paragraph(); abp.alignment = AL.JUSTIFY
lead = abp.add_run("Abstract—"); lead.bold = True; lead.italic = True; lead.font.size = Pt(9)
ab = ("Drug–drug interaction (DDI) side-effect prediction is dominated by a long tail: a few common effects "
      "carry abundant signal, while the rare and clinically serious effects—those that matter most—are "
      "data-poor. We test one hypothesis: can knowledge learned from data-rich common effects be transferred to "
      "help the data-poor tail? Using a frequency-stratified architecture—one shared drug representation "
      "feeding parallel per-band heads with a common→tail trunk-transfer step—we show the answer is yes, "
      "for known drugs: transfer lifts rare-effect macro-AUROC from 0.743 to 0.842 and serious-rare from 0.752 to "
      "0.834 (both p=0.002, nine seeds), while leaving the saturated common band unchanged. An ablation attributes "
      "the lift specifically to representation-trunk transfer (p<0.01). The benefit is gated by drug familiarity: "
      "when even one drug is novel, the tail collapses to near chance (~0.52), a limit confirmed across four "
      "independent methods. Finally, we address why prior cold-start work reports ~0.84 AUROC: those figures are on "
      "common effects only and coexist with average precision ~0.11. On the same pooled slice our model reaches "
      "0.879 AUROC / 0.329 AP, and we additionally report the macro and tail metrics the field omits.")
r = abp.add_run(ab); r.italic = True; r.font.size = Pt(9)
kp = doc.add_paragraph(); ka = kp.add_run("Index Terms—"); ka.bold = True; ka.italic = True; ka.font.size = Pt(9)
kt = kp.add_run("drug–drug interactions, long-tailed learning, transfer learning, cold-start, honest evaluation.")
kt.italic = True; kt.font.size = Pt(9)
figure("fig_architecture.png", "Fig. 1.  Frequency-stratified transfer architecture: one shared representation "
       "feeds parallel per-band heads; the common head’s trunk warm-starts the data-poor tail heads.", width=6.9)

# ---- switch to two columns ----
doc.add_section(WD_SECTION.CONTINUOUS)
s1 = doc.sections[-1]
for m in ("left_margin", "right_margin"): setattr(s1, m, Inches(0.62))
set_cols(s1, 2, 360)

heading("I", "Introduction")
para("Polypharmacy—the concurrent use of multiple drugs—exposes patients to drug–drug interactions "
     "(DDIs) whose side effects range from common and mild to rare and life-threatening. Predicting them is an "
     "established task, but its practical value is undercut by a severe class imbalance: side-effect types follow a "
     "steep long tail. In our label space of 12,725 side-effect types over 211,989 drug pairs and 1,916 drugs, a "
     "handful of common effects hold most positive examples, while thousands of rare effects have only a few dozen "
     "each. The serious, rare effects—the clinically decisive ones—sit where data is thinnest.")
subhead("Research idea.")
para("Common and rare interactions frequently share an underlying pharmacological basis. We ask whether a model "
     "that learns from data-rich common effects can transfer that knowledge to the data-poor tail, rather than "
     "treating each rare label as an isolated needle in a haystack.")
subhead("Objective.")
para("We do not aim to top a leaderboard. We establish, rigorously and honestly: (i) whether frequency-band "
     "transfer helps the serious tail; (ii) the exact mechanism of any benefit; (iii) the regime in which it holds "
     "and where it breaks; and (iv) how our numbers relate to published cold-start results under identical honest "
     "metrics.")
subhead("Contributions.")
bullets([
    "A frequency-stratified transfer architecture whose common→tail trunk transfer significantly improves rare "
    "and serious-rare prediction for known drugs, with an ablation isolating the mechanism.",
    "A clear boundary: the benefit is gated by drug familiarity; for novel drugs the tail is near chance, confirmed "
    "across four independent methods.",
    "Honest positioning: the field’s headline cold-start AUROC coexists with low precision; we report the "
    "macro/tail metrics usually omitted.",
    "Full reproducibility: every number is re-derived from raw run artifacts by an automated audit (11/11 checks).",
])

heading("II", "Related Work")
subhead("Polypharmacy side-effect prediction.")
para("Decagon [1] framed the task as multi-relational link prediction over TWOSIDES and remains a standard "
     "benchmark. Later multimodal/attention models (DeepPSE [4], DPSP [5]) improve representations but, like "
     "Decagon, are typically evaluated on common effects with pooled metrics that can mask tail behaviour.")
subhead("Long-tailed learning.")
para("Decoupling representation from classifier is effective for long-tailed recognition [3]; our per-band heads "
     "follow this principle, adding an explicit cross-band transfer step rather than a re-balancing loss alone.")
subhead("Cold-start DDI.")
para("The cold-start problem has a taxonomy of one- and both-novel-drug settings [2]. Reported AUROC reaches ~0.84 "
     "for both-novel drugs, but the accompanying AUPR (~0.11) reveals limited precision, and evaluation is "
     "restricted to common effects. Recent work also questions whether public-data predictions hold on real-world "
     "data [7], echoing our reporting-signal analysis.")
subhead("Mechanism and pharmacology.")
para("Adverse reactions split into dose-dependent Type A and idiosyncratic Type B [8]. Curated databases such as "
     "DDInter [6] provide clinician-assigned severity, which we use to probe the gap between reporting signal and "
     "clinical risk.")

heading("III", "Method")
subhead("Architecture.")
para("Fig. 1 shows the model. A shared, no-drop multi-modal encoder maps each drug to a representation from four "
     "modalities—a frozen molecular-graph embedding, a learned drug-identity embedding, a name-token bag, and a "
     "coarse product category. The two drug representations are combined (concatenation with element-wise "
     "difference and product) into a pair representation feeding four parallel heads, one per frequency band: "
     "common (≥200 training positives), mid (50–199), rare (10–49), and serious-rare (rare ∧ "
     "serious). Each head is a small trunk plus a per-label linear classifier. Heads are trained and scored "
     "independently—decoupling [3], not a cascade.")
subhead("Common→tail transfer.")
para("After a first joint training phase, the trunk (all but the final classifier) of the data-rich common head is "
     "copied to initialise the rare and serious-rare heads’ trunks; the final per-label classifiers are left "
     "fresh (zero bias). Training then continues. This transfers the learned feature transform while structurally "
     "preventing common-label frequency from leaking into rare predictions—verified empirically.")

heading("IV", "Experimental Setup")
para("Labels are from TWOSIDES via the Decagon processing [1]: 211,989 pairs, 1,916 drugs, 12,725 side-effect types "
     "(bands 4,684 / 1,967 / 4,879 / 1,195). A supporting analysis uses DDInter [6] (234,981 curated interactions). "
     "We evaluate three regimes: warm (both drugs seen, pair unseen); S1 (exactly one drug novel); and cold (both "
     "novel, drug-disjoint, cross-partition pairs withheld for zero leakage). We report per-label macro scores, not "
     "pooled micro, and foreground average precision (AP) alongside AUROC because on a ~2%-positive problem AUROC "
     "flatters an imprecise model. Significance is a paired Wilcoxon test over nine seeds.")

heading("V", "Results")
subhead("A.  Transfer works, where data is scarce.")
para("Transfer produces a significant lift on the rare and serious-rare bands and no change on the data-rich common "
     "band (Table I, Fig. 2). That specificity is evidence: a leak or metric artifact would inflate every band; "
     "this lifts only the starved bands.")
table("TABLE I.  Warm regime, macro-AUROC, nine seeds, paired Wilcoxon.",
      ["Band", "Isolation", "Transfer", "Δ", "p"],
      [["common", "0.879", "0.882", "+0.003", "0.15 ns"],
       ["mid", "0.871", "0.881", "+0.010", "0.08"],
       ["rare", "0.743", "0.842", "+0.099", "0.002"],
       ["serious-rare", "0.752", "0.834", "+0.081", "0.002"]],
      colored={(2, 2): POS, (2, 3): POS, (3, 2): POS, (3, 3): POS})
figure("fig_warm_transfer.png", "Fig. 2.  Warm transfer lifts the data-poor tail; the saturated common band is "
       "unchanged.")
subhead("B.  Why it works: ablation.")
para("Separating three candidate mechanisms over the same nine seeds (Table II), the lift is trunk transfer; "
     "classifier bias re-initialisation and shared-representation co-training are not significant. The benefit is "
     "representation-trunk feature reuse.")
table("TABLE II.  Ablation of the warm tail lift (Δ macro-AUROC, paired).",
      ["Contrast (isolates)", "rare", "serious-rare", "verdict"],
      [["trunk transfer", "+0.085", "+0.068", "sig. p<0.01"],
       ["bias re-init alone", "+0.014", "+0.013", "ns"],
       ["representation co-train", "+0.012", "+0.014", "ns"]],
      colored={(0, 1): POS, (0, 2): POS})
subhead("C.  The benefit is gated by drug familiarity.")
para("Across regimes (Table III, Fig. 3), the moment one drug is novel the tail falls to near chance. We treated "
     "this as a possible bug—one known drug ought to help—and traced it to an untrained identity embedding "
     "entering as noise. A fix (identity-dropout in training; zeroing the untrained identity at evaluation) did not "
     "lift the tail and slightly hurt warm; the collapse is not an implementation artifact.")
table("TABLE III.  Tail macro-AUROC (transfer arm) across regimes.",
      ["Regime", "rare", "serious-rare", "reading"],
      [["warm (both known)", "0.842", "0.834", "transfer helps"],
       ["S1 (one new)", "0.519", "0.526", "near chance"],
       ["cold (both new)", "0.516", "0.518", "chance"]],
      colored={(0, 1): POS, (0, 2): POS, (2, 1): LIM, (2, 2): LIM})
figure("fig_boundary.png", "Fig. 3.  The transfer benefit is a warm phenomenon; it does not extend to novel drugs.")
subhead("D.  The novel-drug limit is method-independent.")
para("Predicting the S1 tail four independent ways, including a non-neural similarity method and target/mechanism "
     "features (Table IV, Fig. 4), all converge at ~0.52. Rare interactions for a genuinely novel drug are not "
     "recoverable from any drug feature computable before market.")
table("TABLE IV.  Novel-drug (S1) tail macro-AUROC, four methods.",
      ["Method", "rare", "serious-rare"],
      [["neural embedding", "0.519", "0.526"],
       ["+ identity-noise fix", "0.503", "0.524"],
       ["structural k-NN (ECFP)", "0.521", "0.524"],
       ["target/mechanism k-NN", "0.513", "0.513"],
       ["structure + target", "0.524", "0.526"]])
figure("fig_methods.png", "Fig. 4.  Four independent methods converge at chance on the novel-drug tail.")
subhead("E.  Honest positioning against prior work.")
para("Published cold-start work reports AUROC up to ~0.84 for both-novel drugs [2], measured on common effects, as "
     "AUROC, coexisting with AUPR ~0.11. On the same pooled common-effect slice our model is competitive on both "
     "axes (Table V, Fig. 5). This is not a controlled reproduction (see Limitations); it shows our result is not "
     "below the field. The third row is the point: the gap between our own micro (0.879) and macro (0.562) is the "
     "gap the field hides by never reporting the tail.")
table("TABLE V.  Cold-start, both drugs novel, common effects.",
      ["Both-novel, common effects", "AUROC", "AP/AUPR"],
      [["Published cold-start [2]", "0.843", "0.112"],
       ["This work (micro)", "0.879", "0.329"],
       ["This work (macro, all labels)", "0.562", "0.052"]],
      colored={(1, 1): POS, (1, 2): POS})
figure("fig_compare.png", "Fig. 5.  Cold-start on common effects: competitive on AUROC and AP, with the honest "
       "macro view reported alongside.")
subhead("F.  Reporting signal vs. clinical risk.")
para("TWOSIDES labels are a spontaneous-reporting signal, not observed risk. On the curated DDInter target, the "
     "curated label is more learnable than the reporting label on strictly novel drugs (cold AUROC 0.60 vs. 0.56). "
     "The same analysis sharpened a negative result: tested at scale on 43,896 curated pairs, the CYP "
     "inhibitor→substrate mechanism does not predict serious severity (odds ratio 1.04); serious interactions "
     "are dominated by pharmacodynamic, not metabolic, mechanisms. We make no mechanism-grounding claim.")

heading("VI", "Limitations")
para("We list these in full because the value of this work is its honesty.")
bullets([
    "Not a controlled head-to-head. Table V uses published numbers, not a re-run on identical splits/negatives/"
    "drugs. We claim “competitive,” never “state of the art.”",
    "Warm tail coverage. The warm rare macro-AUROC is over rare labels with enough test positives to score "
    "(~29%); the paired transfer effect (+0.099) is valid regardless, as both arms use the identical label set.",
    "Labels are reporting signal, not incidence; the DDInter check partly, not fully, addresses this.",
    "The novel-drug tail is unsolved—by us and, on the evidence of their AUPR, by the field. We frame it as a "
    "boundary.",
])

heading("VII", "Conclusion")
para("The hypothesis holds where it can: common→rare transfer measurably helps the serious, data-poor tail for "
     "known drugs, and we can say precisely why. It fails where the data forbids it: for novel drugs the rare tail "
     "is not predictable from any feature computable in advance, shown four ways rather than hidden. Against prior "
     "work we are competitive on the slice they report and more complete on the slices they do not.")

heading("VIII", "Demonstration and Code")
para("Interactive paper: https://claude.ai/code/artifact/71ca0fbf-4a32-48d6-a3cd-3dd9c6e875b4")
para("Code and run artifacts: https://github.com/kareemindata/ddi-risk-explorer")

heading("", "References")
refs = [
    "M. Zitnik, M. Agrawal, J. Leskovec, “Modeling polypharmacy side effects with graph convolutional "
    "networks,” Bioinformatics, vol. 34, no. 13, pp. i457–i466, 2018.",
    "“Cold-start problems in data-driven prediction of drug–drug interaction effects,” 2021. "
    "[both-novel: AUROC 0.843, AUPR 0.112; verify bibliographic details before submission].",
    "B. Kang et al., “Decoupling representation and classifier for long-tailed recognition,” ICLR, 2020.",
    "X. Lin et al., “DeepPSE: polypharmacy side effects via deep pair representation and attention,” "
    "Comput. Biol. Med., 2022.",
    "“DPSP: a multimodal deep learning framework for polypharmacy side-effects prediction,” Bioinformatics "
    "Advances, vol. 3, 2023.",
    "G. Xiong et al., “DDInter: an online drug–drug interaction database,” Nucleic Acids Research, vol. "
    "50, no. D1, 2022.",
    "“Are polypharmacy side effects predicted by public data still valid in real-world data?,” 2024.",
    "M. D. Rawlins, J. W. Thompson, “Mechanisms of adverse drug reactions,” 1991.",
]
for i, rr in enumerate(refs, 1):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
    run = p.add_run(f"[{i}]  {rr}"); run.font.size = Pt(8); run.font.name = SERIF

doc.save(str(OUT))
print("wrote", OUT)
