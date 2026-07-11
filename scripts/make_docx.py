#!/usr/bin/env python
"""Build the IEEE-style Word paper (paper/PrecisionDDI_IEEE.docx).
Prose is written plainly: straight punctuation only, no long dashes, no decorative quotes."""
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
POS = RGBColor(0x2E, 0x7D, 0x5B); LIM = RGBColor(0xA3, 0x42, 0x37)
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


def para(text="", size=9.5, italic=False, align=AL.JUSTIFY, before=0, after=4):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_before = Pt(before); p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text); r.italic = italic; r.font.size = Pt(size); r.font.name = SERIF
    return p


def heading(n, text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(9); p.paragraph_format.space_after = Pt(3)
    label = f"{n}.  {text}" if n else text
    r = p.add_run(label); r.bold = True; r.font.size = Pt(10.5); r.font.name = SERIF


def subhead(text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text); r.italic = True; r.font.size = Pt(9.5); r.font.name = SERIF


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
            p0 = cells[j].paragraphs[0]; p0.alignment = AL.LEFT if j == 0 else AL.CENTER
            rr = p0.add_run(str(val)); rr.font.size = Pt(8); rr.font.name = SERIF
            if colored and (ri, j) in colored:
                rr.font.color.rgb = colored[(ri, j)]
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---- Title block ----
tp = doc.add_paragraph(); tp.alignment = AL.CENTER; tp.paragraph_format.space_after = Pt(2)
r = tp.add_run("Frequency-Stratified Transfer for Drug-Drug Interaction Prediction:")
r.bold = True; r.font.size = Pt(17); r.font.name = SERIF
r2 = tp.add_run("\nWhere It Helps and Where It Fails"); r2.bold = True; r2.font.size = Pt(17); r2.font.name = SERIF
ap = doc.add_paragraph(); ap.alignment = AL.CENTER; ap.paragraph_format.space_after = Pt(8)
for line, sz in [("Kareem Waly", 11), ("PrecisionDDI Research, Cairo, Egypt", 9),
                 ("kareemuottawaphd@gmail.com", 9)]:
    rr = ap.add_run(line + "\n"); rr.font.size = Pt(sz); rr.font.name = SERIF

abp = doc.add_paragraph(); abp.alignment = AL.JUSTIFY
lead = abp.add_run("Abstract. "); lead.italic = True; lead.font.size = Pt(9)
ab = ("Predicting the side effects of drug-drug interactions is hard mainly because of imbalance. A few "
      "common effects have many examples, while the rare and clinically serious effects have very few, and the "
      "rare ones are what clinicians care about most. We ask a plain question: can a model learn from the "
      "data-rich common effects and reuse that knowledge on the data-poor tail? We use a frequency-stratified "
      "model, one shared drug representation feeding a separate head for each frequency band, and we copy the "
      "trained trunk of the common head into the tail heads before a second training phase. For known drugs this "
      "works. Transfer raises rare-effect macro-AUROC from 0.743 to 0.842 and serious-rare from 0.752 to 0.834, "
      "both at p = 0.002 over nine seeds, and it leaves the already-strong common band alone. An ablation shows "
      "the gain comes from the transferred trunk (p < 0.01), not from re-initialising the classifier or "
      "co-training the shared representation. The gain vanishes the moment a drug is new: with one or both drugs "
      "unseen the tail sits near 0.52, and four different methods give the same answer. We also look at why "
      "published cold-start numbers reach about 0.84 AUROC. Those scores are measured on common effects only and "
      "come with an average precision near 0.11. On the same slice our model reaches 0.879 AUROC and 0.329 AP, "
      "and we report the macro and tail numbers that are usually left out.")
r = abp.add_run(ab); r.italic = True; r.font.size = Pt(9)
kp = doc.add_paragraph(); ka = kp.add_run("Index Terms. "); ka.italic = True; ka.font.size = Pt(9)
kt = kp.add_run("drug-drug interactions, long-tailed learning, transfer learning, cold-start, evaluation.")
kt.italic = True; kt.font.size = Pt(9)
figure("fig_architecture.png", "Fig. 1. The model. One shared representation feeds a separate head per frequency "
       "band, and the common head trunk is copied into the tail heads before the second training phase.", width=6.9)

# ---- two columns ----
doc.add_section(WD_SECTION.CONTINUOUS)
s1 = doc.sections[-1]
for m in ("left_margin", "right_margin"): setattr(s1, m, Inches(0.62))
set_cols(s1, 2, 360)

heading("I", "Introduction")
para("Patients on several drugs at once are exposed to interactions whose effects range from mild to fatal. "
     "Predicting these interactions from data is a well-studied problem, but the data are badly imbalanced. Across "
     "our label set of 12,725 effect types over 211,989 drug pairs and 1,916 drugs, most positive examples belong "
     "to a small number of common effects, while thousands of rare effects have only a few dozen examples each. "
     "The serious rare effects, which matter most in the clinic, are exactly where the data run out.")
subhead("Research idea.")
para("Common and rare interactions often have the same pharmacological cause. If a model can learn that shared "
     "structure from the common effects, it should be able to reuse it on the rare ones instead of learning every "
     "rare label from scratch.")
subhead("Objective.")
para("We are not chasing a leaderboard entry. We want to know whether frequency-band transfer actually helps the "
     "serious tail, what part of the model is responsible, in which setting the help holds, and how our numbers "
     "compare with published cold-start results once both are measured the same honest way.")
subhead("Contributions.")
para("The paper makes four claims and backs each with an experiment. First, copying the common head trunk into the "
     "tail heads significantly improves rare and serious-rare prediction for known drugs, and an ablation points to "
     "the trunk as the cause. Second, that benefit is limited to known drugs; for new drugs the tail is no better "
     "than chance, and four independent methods agree. Third, the headline cold-start AUROC in the literature hides "
     "low precision, and we report the tail metrics that are normally omitted. Fourth, every number here is "
     "recomputed from the raw run outputs by an automated check.")

heading("II", "Related Work")
subhead("Polypharmacy side-effect prediction.")
para("Decagon [1] framed the task as link prediction over the TWOSIDES resource and is still a standard benchmark. "
     "Later multimodal and attention models such as DeepPSE [4] and DPSP [5] improve the representation, but like "
     "Decagon they are usually scored on common effects with pooled metrics that can hide what happens in the tail.")
subhead("Long-tailed learning.")
para("Separating the representation from the classifier is a known way to handle long-tailed data [3]. Our per-band "
     "heads follow that idea, and we add an explicit step that carries knowledge from one band to another rather "
     "than relying on a re-balancing loss alone.")
subhead("Cold-start drug interactions.")
para("Dewulf et al. [2] set out a taxonomy of settings with one or both drugs unseen. Reported AUROC reaches about "
     "0.84 for two new drugs, but the matching AUPR of about 0.11 shows the precision is low, and the evaluation is "
     "limited to common effects. Other work asks whether predictions trained on public data still hold on "
     "real-world data [7], which lines up with our analysis of the label source.")
subhead("Mechanism and pharmacology.")
para("Adverse reactions are traditionally split into dose-dependent Type A and idiosyncratic Type B [8]. Curated "
     "databases such as DDInter [6] give severity assigned by clinicians, which we use to probe the distance "
     "between a reporting signal and real clinical risk.")

heading("III", "Method")
subhead("Architecture.")
para("Figure 1 shows the model. A shared encoder turns each drug into a vector built from four sources: a frozen "
     "molecular-graph embedding, a learned identity embedding, a bag of name tokens, and a coarse product category. "
     "For a pair we combine the two drug vectors by concatenation together with their element-wise difference and "
     "product, and feed the result to four heads, one per frequency band: common (200 or more training positives), "
     "mid (50 to 199), rare (10 to 49), and serious-rare (rare effects flagged as serious). Each head has a small "
     "two-layer trunk followed by a per-label linear classifier, and each head is trained and scored on its own.")
subhead("Transfer from common to the tail.")
para("After a first joint training phase we copy the trunk of the common head, meaning everything except its final "
     "classifier, into the rare and serious-rare heads, and we reset their final classifier bias to zero. Training "
     "then continues. The tail heads inherit the feature transform learned on abundant data, while their own "
     "classifiers stay free, so the frequency of common labels cannot leak into rare predictions. We verify that "
     "leakage property directly.")

heading("IV", "Experimental Setup")
para("Labels come from TWOSIDES through the Decagon processing [1]: 211,989 pairs, 1,916 drugs, and 12,725 effect "
     "types, with bands of 4,684, 1,967, 4,879 and 1,195 labels. A separate analysis uses DDInter [6], a curated "
     "database of 234,981 interactions with severity assigned by clinicians. We test three settings. In the warm "
     "setting both drugs are seen in training and only the pair is new. In S1 exactly one drug is new. In the cold "
     "setting both drugs are new and drug-disjoint, and every pair that crosses the training and test drug sets is "
     "withheld, so there is no leakage. We report macro scores computed per label rather than pooled micro scores, "
     "because a pooled score can look good by following label frequencies alone. We also report average precision "
     "next to AUROC, since on a problem with about two percent positives AUROC can look high while precision stays "
     "low. Significance is a paired Wilcoxon test over nine seeds.")

heading("V", "Results")
subhead("A. Transfer helps where data is scarce.")
para("Transfer raises the rare and serious-rare bands and does nothing to the common band (Table I, Figure 2). That "
     "pattern is the point. A leak or a metric trick would raise every band; this raises only the bands that were "
     "short of data.")
table("TABLE I. Warm setting, macro-AUROC, nine seeds, paired Wilcoxon.",
      ["Band", "Isolation", "Transfer", "Change", "p"],
      [["common", "0.879", "0.882", "+0.003", "0.15 ns"],
       ["mid", "0.871", "0.881", "+0.010", "0.08"],
       ["rare", "0.743", "0.842", "+0.099", "0.002"],
       ["serious-rare", "0.752", "0.834", "+0.081", "0.002"]],
      colored={(2, 2): POS, (2, 3): POS, (3, 2): POS, (3, 3): POS})
figure("fig_warm_transfer.png", "Fig. 2. Transfer raises the data-poor tail and leaves the common band unchanged.")
subhead("B. Where the gain comes from.")
para("To locate the source of the gain we separate three effects over the same nine seeds (Table II). Copying the "
     "trunk accounts for it. Zeroing the classifier bias on its own does almost nothing, and co-training the shared "
     "representation on common data does not explain it either. The useful thing being carried over is the feature "
     "transform in the trunk.")
table("TABLE II. Ablation of the warm tail gain (change in macro-AUROC, paired).",
      ["Contrast (isolates)", "rare", "serious-rare", "verdict"],
      [["copying the trunk", "+0.085", "+0.068", "sig. p<0.01"],
       ["bias reset only", "+0.014", "+0.013", "ns"],
       ["representation co-train", "+0.012", "+0.014", "ns"]],
      colored={(0, 1): POS, (0, 2): POS})
subhead("C. A new drug breaks the benefit.")
para("Table III and Figure 3 follow the tail across the three settings. As soon as one drug is new, the tail drops "
     "to about chance. This surprised us, so we checked it. A new drug has an identity embedding that was never "
     "trained, and that untrained vector behaves like noise on the sensitive tail heads. We tried the obvious fix, "
     "dropping the identity embedding during training and zeroing it for unseen drugs at test time so the model "
     "leans on structure. It did not help the tail and slightly hurt the warm case, so the drop is real rather than "
     "a coding mistake.")
table("TABLE III. Tail macro-AUROC (transfer arm) across settings.",
      ["Setting", "rare", "serious-rare", "reading"],
      [["warm (both known)", "0.842", "0.834", "transfer helps"],
       ["S1 (one new)", "0.519", "0.526", "near chance"],
       ["cold (both new)", "0.516", "0.518", "chance"]],
      colored={(0, 1): POS, (0, 2): POS, (2, 1): LIM, (2, 2): LIM})
figure("fig_boundary.png", "Fig. 3. The transfer benefit belongs to the warm setting and does not reach new drugs.")
subhead("D. The new-drug limit holds across methods.")
para("We then predicted the S1 tail four different ways, including one method that is not a neural network and a "
     "version that adds target and mechanism features (Table IV, Figure 4). They all land near 0.52. For a genuinely "
     "new drug, the rare interactions are not recoverable from any feature we can compute before the drug reaches "
     "the market.")
table("TABLE IV. New-drug (S1) tail macro-AUROC, four methods.",
      ["Method", "rare", "serious-rare"],
      [["neural embedding", "0.519", "0.526"],
       ["with identity-noise fix", "0.503", "0.524"],
       ["structural k-NN (ECFP)", "0.521", "0.524"],
       ["target and mechanism k-NN", "0.513", "0.513"],
       ["structure and target", "0.524", "0.526"]])
figure("fig_methods.png", "Fig. 4. Four independent methods land at chance on the new-drug tail.")
subhead("E. How our numbers sit against prior work.")
para("Dewulf et al. [2] report AUROC as high as about 0.84 for two new drugs, measured on common effects, with an "
     "average precision near 0.11. On that same common-effect slice, pooled the same way, our model reaches 0.879 "
     "AUROC and 0.329 AP (Table V, Figure 5). We did not rerun their system on identical data, so we only say that "
     "our result is not behind the field. The third row carries the message: the distance between our own pooled "
     "0.879 and our per-label 0.562 is the same distance the field leaves out by never reporting the tail.")
table("TABLE V. Cold setting, both drugs new, common effects.",
      ["Both new, common effects", "AUROC", "AP or AUPR"],
      [["Dewulf et al. [2]", "0.843", "0.112"],
       ["This work (pooled)", "0.879", "0.329"],
       ["This work (per label, all)", "0.562", "0.052"]],
      colored={(1, 1): POS, (1, 2): POS})
figure("fig_compare.png", "Fig. 5. Cold setting on common effects: our pooled AUROC and AP sit with the field, and "
       "the per-label score is shown next to them.")
subhead("F. Reporting signal against clinical risk.")
para("TWOSIDES labels are spontaneous reports, not measured risk. On the curated DDInter target the curated label "
     "is easier to learn than the reporting label for new drugs (cold AUROC 0.60 against 0.56). The same analysis "
     "gave a clear negative result: over 43,896 curated pairs the CYP inhibitor-to-substrate mechanism does not "
     "predict serious severity (odds ratio 1.04). Serious interactions are mostly pharmacodynamic rather than "
     "metabolic, so we make no claim about mechanism grounding.")

heading("VI", "Limitations")
para("We set these out in full, because the honesty is the point. The comparison in Table V uses published numbers "
     "rather than a rerun on the same splits and negatives, so we say competitive and nothing stronger. The warm "
     "rare score is computed over the rare labels that have enough test positives to score, about 29 percent of "
     "them; the paired transfer effect holds either way, since both arms use the same labels. The labels are "
     "reports rather than incidence, and the DDInter check only partly addresses that. And the new-drug tail is "
     "unsolved, by us and, judging from their precision, by the field as well.")

heading("VII", "Conclusion")
para("The idea works where the data allow it. For known drugs, learning from common effects and reusing that "
     "knowledge measurably helps the serious tail, and we can say which part of the model does it. For new drugs "
     "the tail is out of reach, and we show that four ways rather than hide it. Against earlier work we match the "
     "slice they report and add the slices they leave out.")

heading("VIII", "Demonstration and Code")
para("Interactive summary: https://claude.ai/code/artifact/71ca0fbf-4a32-48d6-a3cd-3dd9c6e875b4")
para("Code and run artifacts: https://github.com/kareemindata/ddi-risk-explorer")

heading("", "References")
refs = [
    'M. Zitnik, M. Agrawal, and J. Leskovec, "Modeling polypharmacy side effects with graph convolutional '
    'networks," Bioinformatics, vol. 34, no. 13, pp. i457-i466, 2018.',
    'P. Dewulf, M. Stock, and B. De Baets, "Cold-start problems in data-driven prediction of drug-drug '
    'interaction effects," Pharmaceuticals, vol. 14, no. 5, art. 429, 2021.',
    'B. Kang et al., "Decoupling representation and classifier for long-tailed recognition," ICLR, 2020.',
    'X. Lin et al., "DeepPSE: polypharmacy side effects via deep pair representation and attention," '
    'Computers in Biology and Medicine, 2022.',
    '"DPSP: a multimodal deep learning framework for polypharmacy side-effects prediction," Bioinformatics '
    'Advances, vol. 3, 2023.',
    'G. Xiong et al., "DDInter: an online drug-drug interaction database," Nucleic Acids Research, vol. 50, '
    'no. D1, 2022.',
    '"Are polypharmacy side effects predicted by public data still valid in real-world data?," 2024.',
    'M. D. Rawlins and J. W. Thompson, "Mechanisms of adverse drug reactions," 1991.',
]
for i, rr in enumerate(refs, 1):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
    run = p.add_run(f"[{i}]  {rr}"); run.font.size = Pt(8); run.font.name = SERIF

doc.save(str(OUT))
print("wrote", OUT)
