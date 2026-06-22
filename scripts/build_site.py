#!/usr/bin/env python
"""Build a single self-contained website bundling the whole thesis package.

No external Python deps (compact Markdown->HTML converter inside). Figures are
base64-embedded so the output is one portable file. Mermaid is loaded from CDN
with the committed text-tree as an always-present fallback.

Inputs (committed):
  artifacts/research/reports/paper_ieee_dont_drop_the_tail.md
  artifacts/research/reports/thesis_companion_full.md
  artifacts/research/reports/code_architecture_mindmap.md
  artifacts/research/reports/figures/{fig1,fig2,fig3}.png + tables.md
Output:
  artifacts/research/site/index.html
"""
from __future__ import annotations
import base64, html, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "artifacts" / "research" / "reports"
FIG = REP / "figures"
OUT = ROOT / "artifacts" / "research" / "site"
GREEN_T, RED_T, GOLD_T, BLUE_T, GREY_T = "#3a8a3a", "#b04a4a", "#bf922a", "#3b6fb0", "#6b7280"

# ---------------------------------------------------------------- inline
def _inline(text: str) -> str:
    holds: list[str] = []
    def hold(s: str) -> str:
        holds.append(s); return f"\x00{len(holds)-1}\x00"
    # protect inline code first (escape its content, no further md inside)
    text = re.sub(r"`([^`]+)`", lambda m: hold("<code>" + html.escape(m.group(1)) + "</code>"), text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                  lambda m: hold(f'<a href="{html.escape(m.group(2),quote=True)}">{m.group(1)}</a>'), text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
    for i, s in enumerate(holds):
        text = text.replace(f"\x00{i}\x00", s)
    return text

def _slug(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", text)
    s = re.sub(r"[^a-zA-Z0-9 ]", "", s).strip().lower()
    return re.sub(r"\s+", "-", s)[:60]

# ---------------------------------------------------------------- block
def md_to_html(md: str, toc: list, group: str):
    out: list[str] = []
    lines = md.split("\n")
    i, n = 0, len(lines)
    seen: set[str] = set()

    def uid(base: str) -> str:
        sid, k = base or "s", 1
        while sid in seen:
            sid = f"{base}-{k}"; k += 1
        seen.add(sid); return sid

    while i < n:
        ln = lines[i]
        # fenced code / mermaid
        if ln.strip().startswith("```"):
            lang = ln.strip()[3:].strip()
            buf = []; i += 1
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i]); i += 1
            i += 1
            body = "\n".join(buf)
            if lang == "mermaid":
                out.append('<div class="mermaid">' + html.escape(body) + "</div>")
            else:
                out.append('<pre class="code"><code>' + html.escape(body) + "</code></pre>")
            continue
        # heading
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            lvl = len(m.group(1)); txt = _inline(m.group(2).strip())
            hid = uid(_slug(m.group(2)))
            if lvl <= 2:
                toc.append((group, lvl, m.group(2).strip(), hid))
            out.append(f'<h{lvl} id="{hid}">{txt}</h{lvl}>')
            i += 1; continue
        # hr
        if re.match(r"^-{3,}\s*$", ln) or re.match(r"^\*{3,}\s*$", ln):
            out.append("<hr>"); i += 1; continue
        # table
        if ln.lstrip().startswith("|") and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i+1]) and "-" in lines[i+1]:
            def cells(row):
                r = row.strip().strip("|"); return [c.strip() for c in r.split("|")]
            head = cells(ln); i += 2; rows = []
            while i < n and lines[i].lstrip().startswith("|"):
                rows.append(cells(lines[i])); i += 1
            t = ['<div class="tablewrap"><table><thead><tr>']
            t += [f"<th>{_inline(c)}</th>" for c in head]
            t.append("</tr></thead><tbody>")
            for r in rows:
                t.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>")
            t.append("</tbody></table></div>")
            out.append("".join(t)); continue
        # blockquote
        if ln.lstrip().startswith(">"):
            buf = []
            while i < n and lines[i].lstrip().startswith(">"):
                buf.append(re.sub(r"^\s*>\s?", "", lines[i])); i += 1
            out.append("<blockquote>" + _inline(" ".join(b for b in buf if b.strip())) + "</blockquote>")
            continue
        # list (ul/ol, one nest level)
        if re.match(r"^\s*([-*]|\d+\.)\s+", ln):
            ordered = bool(re.match(r"^\s*\d+\.\s+", ln))
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>"); depth = 0
            while i < n and re.match(r"^\s*([-*]|\d+\.)\s+", lines[i]):
                indent = len(lines[i]) - len(lines[i].lstrip())
                item = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])
                if indent >= 2 and depth == 0:
                    out.append("<ul>"); depth = 1
                elif indent < 2 and depth == 1:
                    out.append("</ul>"); depth = 0
                out.append("<li>" + _inline(item) + "</li>"); i += 1
            if depth == 1: out.append("</ul>")
            out.append(f"</{tag}>"); continue
        # blank
        if not ln.strip():
            i += 1; continue
        # paragraph (join soft-wrapped lines)
        buf = []
        while i < n and lines[i].strip() and not re.match(r"^(#{1,6}\s|```|>|\s*([-*]|\d+\.)\s|-{3,}\s*$)", lines[i]) \
                and not (lines[i].lstrip().startswith("|")):
            buf.append(lines[i].strip()); i += 1
        out.append("<p>" + _inline(" ".join(buf)) + "</p>")
    return "\n".join(out)

# ---------------------------------------------------------------- figures
def img_tag(path: Path, alt: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'

# ordered visual narrative: (file, title, caption, subsection-or-None)
TOUR = [
    ("h", "1 · The problem — why the tail must not be dropped", None),
    ("fig4_longtail.png", "Fig. 4 — The long tail is mostly rare, and the tail is full of serious events",
     "TWOSIDES has 12,725 MedDRA labels; only 4,684 are ‘common’. The rare/extreme tail holds "
     "1,098 serious/severe/fatal labels. A ≥200 frequency cut deletes 63% of all labels — including "
     "every serious-rare one."),
    ("fig7_drug_coverage.png", "Fig. 7 — No-drop drug coverage vs what graph-only silently drops",
     "We keep all 1,916 drugs. A graph-only design drops the 417 non-graph drugs (biologics, "
     "vaccines, electrolytes, combinations) — 21.8% of drugs, ≈25.5% of all pairs."),
    ("h", "2 · The deletion illusion — a higher number that is actually worse", None),
    ("fig5_deletion_illusion.png", "Fig. 5 — Deletion is a safety decision, and its ‘win’ is a denominator artifact",
     "Threshold-delete posts a higher macro-AUPRC (0.0714) than full-data ASL (0.0304) — but only "
     "because it is averaged over 4,684 easy labels with 0 serious-rare evaluated, missing 96.7% of "
     "serious events. The two numbers are not comparable."),
    ("h", "3 · The system, what works, and the central unresolved result", None),
    ("fig1_architecture.png", "Fig. 1 — Full-data no-drop multi-modal architecture",
     "Every drug is fused from a frozen GINE graph + RxNorm-id + name-token + category + modality "
     "flags; non-graph drugs keep the graph slot honestly zeroed (no fake graphs). The pair feature "
     "feeds the Stage-2 ASL single head or the Stage-3B stratified heads, over all 12,725 labels."),
    ("fig6_loss_tail.png", "Fig. 6 — Only asymmetric loss meaningfully lifts the serious-rare tail",
     "Across five losses, ASL raises serious-rare AUPRC 3.4× over BCE and recovers rare labels "
     "(those with AP>0.05) from 1 to 44. Weighted-BCE is rejected (micro collapse)."),
    ("fig2_stage_timeline.png", "Fig. 2 — Per-band AUPRC across Stage 2 → 3C (single-seed, log y)",
     "Stage-3A scratch heads collapse to the noise floor; Stage-3B transfer recovers them ≈4–5× "
     "(relative to 3A); Stage-3C lexical semantics re-collapses the tail. Single-seed development."),
    ("fig3_multiseed_forest.png", "Fig. 3 — Multi-seed ASL vs 3B (mean ± 95% CI) + paired Δ  [AUTHORITATIVE]",
     "Over 5 seeds: 3B wins only on common, macro (marginal), Precision@15 (green). Serious-rare, "
     "rare, extreme, micro, Recall@15 are unresolved (grey, CI crosses 0). The clinical-tail winner "
     "is statistically unresolved."),
    ("h", "4 · Honest limits and the evidence layer", None),
    ("fig9_ranking_reality.png", "Fig. 9 — Scores are uncalibrated ranking signals, not probabilities",
     "The model’s global Top-K is 100% common-band (serious-rare labels rank ≈7,000–12,000 of "
     "12,725); mean predicted 0.22 vs actual 0.015 (ECE 0.14–0.28). Use the serious-rare-restricted "
     "view as a ranking aid, not a detector."),
    ("fig8_faers_signal.png", "Fig. 8 — The external evidence layer discriminates (FAERS, not the model)",
     "Provisional positives carry a FAERS PRR≥2 co-report signal at 0.525 vs 0.095 for unsupported "
     "controls and 0.0 for hard negatives — yet 30/80 positives are malignancy (indication "
     "confounding) and 19/200 controls carry surprise signal. Evidence is reviewer context, not proof."),
    ("fig10_stage4.png", "Fig. 10 — Stage-4 recovery improves coverage but is a predictive null",
     "Recovery raises both-graph pairs 157,889→161,346 with the no-drop invariant intact, but the "
     "controlled 2×2 × 5-seed experiment shows no seed-stable predictive gain — integrity/coverage, "
     "not accuracy."),
]

def visual_tour(toc: list) -> str:
    parts = ['<h1 id="visual-tour">Visual Tour</h1>',
             '<p class="lede">The whole argument in pictures, rendered only from committed numbers by '
             '<code>render_paper_figures.py</code> + <code>render_site_figures.py</code> (figures are '
             'embedded — fully offline-portable).</p>']
    toc.append(("Visual Tour", 1, "Visual Tour", "visual-tour"))
    for item in TOUR:
        if item[0] == "h":
            hid = _slug(item[1])
            toc.append(("Visual Tour", 2, item[1], hid))
            parts.append(f'<h2 id="{hid}">{html.escape(item[1])}</h2>')
            continue
        fn, title, desc = item
        parts.append('<figure>' + img_tag(FIG / fn, title) +
                     f'<figcaption><strong>{html.escape(title)}</strong><br>{html.escape(desc)}</figcaption></figure>')
    hid = "tables"
    toc.append(("Visual Tour", 2, "Tables 1–3 (multi-seed)", hid))
    tb = (FIG / "tables.md").read_text(encoding="utf-8")
    parts.append(f'<h2 id="{hid}">Tables 1–3 — multi-seed summary / paired / stability</h2>')
    parts.append('<div>' + md_to_html(tb, [], "Visual Tour") + "</div>")
    return "\n".join(parts)


# 10-case industry demo (industry_demo_set_v0.json / advisor_investor_demo_script_v0.md)
USECASES = [
    ("Captopril + Atorvastatin", "Reperfusion arrhythmia", "corroborated serious-rare", GREEN_T,
     "Model ranks it LOW, but FAERS PRR ≈ 580 and the internal RQ6 signal agree.",
     "Evidence converges on a tail risk worth review.", "Not causation; not a probability."),
    ("Folic Acid + Allopurinol", "Ischaemic nephropathy", "corroborated serious-rare", GREEN_T,
     "Strong FAERS PRR, clean (non-malignancy).",
     "Independent corroboration of a serious-rare risk.", "Not a verified DDI; needs expert review."),
    ("Diazepam + Citalopram", "Congenital pulmonary hypertension", "corroborated serious-rare", GREEN_T,
     "Serious event with a FAERS signal.",
     "Surfaced and corroborated for triage.", "Not diagnosis or treatment."),
    ("Doxorubicin + Rituximab", "DLBCL recurrent", "confounding flagged", RED_T,
     "FAERS PRR ≈ 582 — but two cancer drugs co-reported with disease progression.",
     "We flag likely indication confounding.", "Not a DDI claim despite the big number."),
    ("Pegfilgrastim + Prednisone", "T-cell lymphoma recurrent", "confounding flagged", RED_T,
     "Oncology / supportive-care pairing with a cancer event.",
     "Transparent about disease/treatment confounding.", "Not causation."),
    ("Amlodipine + Mirtazapine", "GI mucosal necrosis", "thin evidence", GOLD_T,
     "Internal flag only — no FAERS / label / PubMed corroboration.",
     "We show when external evidence is absent.", "Does not overstate a weak signal."),
    ("Teriparatide + Vitamin D", "Endometrial cancer metastatic", "no-drop non-graph", BLUE_T,
     "A biologic scored without a fake graph; representation-limited.",
     "No-drop coverage of non-structural drugs.", "Score is representation-limited here."),
    ("Vitamin D + Atenolol", "Stoma-site haemorrhage", "recovered representation", BLUE_T,
     "Stage-4 recovered graph; reduced confidence.",
     "Representation integrity with provenance.", "Recovery is data-quality, NOT a predictive gain."),
    ("Aspirin + Alendronate", "Tendon necrosis", "control-purity surprise", GOLD_T,
     "An item we had called ‘no signal’ shows FAERS PRR ≈ 84.",
     "The evidence layer catches our own blind spots.", "Not adjudicated; flags for review."),
    ("Calcium Chloride + Sodium Chloride", "Weight increased", "common-label workload", GREY_T,
     "Common, low-severity; ranks high everywhere.",
     "Shows why the serious-rare filter exists.", "Routine; not a priority alert."),
]

def use_cases(toc: list) -> str:
    toc.append(("Use Cases", 1, "Use Cases & Examples", "use-cases"))
    parts = ['<h1 id="use-cases">Use Cases &amp; Worked Examples</h1>',
             '<p class="lede">Ten concrete drug-pair investigations from the industry demo set. The '
             'pattern is the point: the <strong>model is a prefilter</strong>; the value is the '
             '<strong>evidence layer</strong> — corroboration, confounding flags, representation '
             'status, and provenance. Numbers are committed FAERS/RQ6 signals, not causal claims.</p>',
             '<div class="cards">']
    for pair, event, tag, color, notice, claims, notclaims in USECASES:
        parts.append(
            f'<div class="card"><span class="tag" style="background:{color}">{html.escape(tag)}</span>'
            f'<h3>{html.escape(pair)}</h3>'
            f'<div class="evt">→ {html.escape(event)}</div>'
            f'<p class="notice">{_inline(notice)}</p>'
            f'<p class="cl"><span class="ok">Claims:</span> {html.escape(claims)}</p>'
            f'<p class="cl"><span class="no">Does NOT claim:</span> {html.escape(notclaims)}</p></div>')
    parts.append("</div>")
    parts.append('<blockquote>Try it live: <code>python scripts/run_product_demo.py</code> → '
                 '<code>http://127.0.0.1:8077</code> — pick any case, open the evidence drawer, export '
                 'a PV-review report. Honest framing on every card: not a clinical decision system.</blockquote>')
    return "\n".join(parts)

# ---------------------------------------------------------------- glossary
# (term-anchor, display, plain-language, how computed, why it matters here)
GLOSS = [
 ("g-auprc", "AUPRC (area under the precision–recall curve)",
  "How well a model ranks the true side effects above the false ones, for one label.",
  "For a label, sort all test pairs by predicted score and integrate precision over recall "
  "(scikit-learn <code>average_precision_score</code>). Ranges 0–1; the base rate (positives ÷ pairs) "
  "is the no-skill floor.",
  "For events that are positive in a handful of pairs, AUPRC is the honest score — AUROC looks "
  "deceptively high under extreme imbalance."),
 ("g-macro", "macro-AUPRC",
  "The average score across labels where every label counts the same — so a rare event matters as "
  "much as a common one.",
  "Unweighted mean of per-label AUPRC over all evaluated labels (labels with ≥1 positive in the "
  "test set).",
  "This is the tail-sensitive headline metric: a model can’t hide a weak tail behind strong common "
  "labels."),
 ("g-micro", "micro-AUPRC",
  "The average score when every prediction counts equally — so frequent labels dominate.",
  "AUPRC computed over the pooled (flattened) prediction/label matrix.",
  "Reported for completeness; it mostly reflects common-band performance, which is why we never "
  "rely on it alone."),
 ("g-sraup", "serious-rare AUPRC",
  "The same score, but restricted to the events that matter most clinically: serious and rare.",
  "macro-AUPRC over labels that are severity ∈ {serious, severe, fatal} AND frequency-band ∈ {rare, "
  "extreme}. 771 such labels are evaluable.",
  "This is the single number the whole thesis turns on — and the one that comes out statistically "
  "unresolved."),
 ("g-band", "frequency bands (common / mid / rare / extreme / absent)",
  "Buckets that group side-effect labels by how often they occur, from very common to never-seen.",
  "Assigned from <em>training</em> prevalence: common ≥200, mid 50–200, rare 10–50, extreme 1–10, "
  "absent 0 (kept as a separate untrainable band, never folded into extreme).",
  "Per-band reporting is how we keep the rare tail visible instead of averaging it away."),
 ("g-pk15", "Precision@15",
  "Of the 15 side effects the model flags first for a drug pair, how many are real.",
  "Per pair, rank labels by score, take the top 15; precision = correct ÷ 15; averaged over test "
  "pairs.",
  "A reviewer-facing metric: it reflects what a short alert list would actually contain."),
 ("g-rk15", "Recall@15",
  "Of all the real side effects of a drug pair, how many appear in the model’s top 15.",
  "Per pair, correct-in-top-15 ÷ total true labels; averaged over pairs.",
  "Pairs precision@15 to show the coverage/precision trade-off of a short list."),
 ("g-ci", "paired 95% confidence interval",
  "A range that says how sure we are a difference between two models is real, not luck.",
  "Train both models on 5 seeds; per metric take the per-seed difference Δ = 3B − ASL; report "
  "mean Δ ± t₀.₉₇₅,₄ · s/√5 (Student-t). If the interval includes 0, the difference is unresolved.",
  "This is the discipline of the project: no tail ‘win’ is claimed unless its CI excludes zero."),
 ("g-cold", "cold-drug inductive split",
  "Testing on drugs the model has never seen during training — the realistic, hard setting.",
  "Hold out 15% of drugs; any pair containing a held-out drug goes to test (train 119,810 / valid "
  "38,139 / test 54,040 pairs).",
  "It measures generalization to new drugs, not memorization of familiar ones — so absolute scores "
  "are honestly low."),
 ("g-asl", "asymmetric loss (ASL)",
  "A training objective that stops the flood of ‘no-effect’ examples from drowning out the rare "
  "real ones.",
  "Multi-label loss with separate focusing for positives/negatives (γ⁻=4, γ⁺=1) and a probability "
  "margin (clip 0.05); Ridnik et al., ICCV 2021.",
  "It is the one loss that meaningfully lifts the serious-rare tail (3.4× over BCE)."),
 ("g-ece", "ECE (expected calibration error)",
  "How far the model’s confidence is from reality — e.g. it says 22% but the truth is 1.5%.",
  "Bin predictions by confidence; ECE = Σ (nᵦ/N) · |accuracyᵦ − confidenceᵦ|.",
  "Here ECE is 0.14–0.28: the scores are <em>ranking</em> signals, not calibrated probabilities."),
 ("g-brier", "Brier score",
  "The average squared gap between predicted probability and what actually happened.",
  "mean((p − y)²) over predictions; lower is better.",
  "A second calibration check alongside ECE."),
 ("g-prr", "PRR (proportional reporting ratio)",
  "How much more often a drug pair and an event are reported together than you’d expect by chance.",
  "From the FAERS 2×2 table, PRR = [a/(a+b)] ÷ [c/(c+d)]; a signal is usually PRR ≥ 2 with ≥3 "
  "co-reports (Evans et al., 2001).",
  "A pharmacovigilance signal we use as an inclusion rule (RQ6) and as external corroboration — it "
  "is a statistical signal, <strong>not</strong> proof of causation."),
 ("g-ror", "ROR (reporting odds ratio)",
  "Like PRR but expressed as an odds ratio — another disproportionality signal.",
  "ROR = (a/b) ÷ (c/d) from the same 2×2 FAERS table (Rothman et al., 2004).",
  "Reported alongside PRR/IC025 so a signal isn’t an artifact of one estimator."),
 ("g-ic025", "IC025 (information component, lower bound)",
  "A cautious Bayesian signal that stays reliable even when counts are tiny.",
  "IC = log₂(observed ÷ expected) co-reporting; IC025 is its lower 95% credible bound — IC025 > 0 "
  "flags a signal (Bate 1998; Norén 2006).",
  "Chosen because it behaves well for the rare events that frequentist ratios over-react to."),
 ("g-nodrop", "no-drop principle",
  "Keep every drug and every side-effect label — never delete the inconvenient tail.",
  "All 211,989 pairs × 12,725 labels and all 1,916 drugs are modeled; non-graph drugs are "
  "represented by id/name/category features with the molecular-graph slot honestly zeroed (no fake "
  "graphs).",
  "It is the thesis: deletion is treated as the object of study, not a default."),
]

def glossary_section(toc: list) -> str:
    toc.append(("Metrics, explained", 1, "Metrics, explained", "metrics-explained"))
    parts = ['<h1 id="metrics-explained">Metrics, explained — for specialists and non-specialists</h1>',
             '<p class="lede">Two readings of every metric: a plain-language sentence for a clinical '
             'reviewer, and the exact computation for a CS/AI reader. Anything dotted-underlined on '
             'this site links back here.</p>']
    for anchor, term, plain, comp, why in GLOSS:
        parts.append(
            f'<div class="gentry" id="{anchor}"><h3>{html.escape(term)}</h3>'
            f'<p class="plain"><b>In plain terms.</b> {plain}</p>'
            f'<p class="comp"><b>How it’s computed.</b> {comp}</p>'
            f'<p class="whym"><b>Why it matters here.</b> {why}</p></div>')
    return "\n".join(parts)

# auto-link metric terms -> glossary (longest first; one wrap per match, skip code/links/headings)
_TIP = {a: f"{t.split(' (')[0]}: {p}" for a, t, p, c, w in GLOSS}
LINKS = sorted([
    ("serious-rare AUPRC", "g-sraup"), ("macro-AUPRC", "g-macro"), ("micro-AUPRC", "g-micro"),
    ("AUPRC", "g-auprc"), ("Precision@15", "g-pk15"), ("Recall@15", "g-rk15"),
    ("paired 95% CI", "g-ci"), ("95% CI", "g-ci"), ("confidence interval", "g-ci"),
    ("cold-drug", "g-cold"), ("asymmetric loss", "g-asl"), ("ASL", "g-asl"),
    ("ECE", "g-ece"), ("Brier", "g-brier"), ("IC025", "g-ic025"), ("PRR", "g-prr"),
    ("ROR", "g-ror"), ("disproportionality", "g-prr"), ("no-drop", "g-nodrop"),
], key=lambda kv: -len(kv[0]))
_LINK_RE = [(re.compile(r"\b" + re.escape(t) + r"\b", 0 if t.isupper() or "@" in t or t[0].isupper()
            and len(t) <= 4 else re.I), t, a) for t, a in LINKS]

def autolink(section_html: str) -> str:
    pieces = re.split(r"(<[^>]+>)", section_html)
    depth = {"a": 0, "code": 0, "pre": 0, "h": 0}
    out = []
    for p in pieces:
        if p.startswith("<"):
            tag = re.match(r"</?\s*([a-zA-Z0-9]+)", p)
            name = tag.group(1).lower() if tag else ""
            closing = p.startswith("</")
            if name in ("a", "code", "pre"):
                depth[name] += -1 if closing else 1
            elif re.match(r"h[1-6]", name):
                depth["h"] += -1 if closing else 1
            out.append(p); continue
        if any(depth[k] > 0 for k in depth) or not p.strip():
            out.append(p); continue
        # link earliest matches left-to-right; never nest
        res, pos = [], 0
        while pos < len(p):
            best = None
            for rx, term, anchor in _LINK_RE:
                m = rx.search(p, pos)
                if m and (best is None or m.start() < best[0].start()):
                    best = (m, anchor)
            if not best:
                res.append(p[pos:]); break
            m, anchor = best
            res.append(p[pos:m.start()])
            tip = html.escape(_TIP.get(anchor, ""), quote=True)
            res.append(f'<a class="gloss" href="#{anchor}" title="{tip}">{m.group(0)}</a>')
            pos = m.end()
        out.append("".join(res))
    return "".join(out)

# ---------------------------------------------------------------- page
CSS = """
:root{--blue:#3b6fb0;--red:#b04a4a;--green:#3a8a3a;--ink:#1c2430;--mut:#5b6675;--line:#e3e8ef;--bg:#f6f8fb}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;font:16px/1.62 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg)}
a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}
.wrap{display:flex;max-width:1280px;margin:0 auto}
nav.toc{width:288px;flex:0 0 288px;position:sticky;top:0;height:100vh;overflow:auto;padding:18px 14px 60px;border-right:1px solid var(--line);background:#fff}
nav.toc .brand{font-weight:700;font-size:15px;line-height:1.3;color:var(--ink);margin:4px 6px 14px}
nav.toc .brand small{display:block;font-weight:500;color:var(--mut);font-size:12px;margin-top:4px}
nav.toc .grp{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:16px 6px 4px;font-weight:700}
nav.toc a{display:block;padding:4px 8px;border-radius:6px;color:var(--mut);font-size:13.5px}
nav.toc a.l2{padding-left:18px;font-size:13px}
nav.toc a:hover{background:var(--bg);text-decoration:none;color:var(--ink)}
nav.toc a.active{background:#eaf2fd;color:var(--blue);font-weight:600}
main{flex:1;min-width:0;padding:34px 46px 120px;background:#fff;max-width:980px}
.hero{background:linear-gradient(135deg,#1c2430,#34507a);color:#fff;border-radius:14px;padding:30px 34px;margin-bottom:8px}
.hero h1{margin:.1em 0 .25em;font-size:27px;line-height:1.22}
.hero p{margin:.3em 0;color:#d7e0ee;font-size:15px}
.bigq{display:flex;gap:14px;align-items:flex-start;margin:18px 0}
.bigq .qtag{flex:0 0 auto;font-weight:800;font-size:15px;color:#1c2430;background:#ffd666;border-radius:9px;padding:5px 12px;box-shadow:0 2px 10px rgba(0,0,0,.25)}
.qbody .qz{margin:0;color:#fff;font-size:24px;line-height:1.28;font-weight:700;letter-spacing:-.3px}
.qbody .stake{margin:7px 0 0;color:#c4d2e6;font-size:14.5px;line-height:1.45}
.hero mark{background:#ffd666;color:#1c2430;padding:1px 6px;border-radius:4px;font-weight:700;box-decoration-break:clone;-webkit-box-decoration-break:clone}
@media(max-width:880px){.qbody .qz{font-size:20px}}
.banner{border-left:4px solid var(--red);background:#fbeceb;color:#5a2b2b;padding:12px 16px;border-radius:0 8px 8px 0;margin:16px 0;font-size:14.5px}
.pillbar{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 2px}
.pill{font-size:12.5px;border:1px solid var(--line);border-radius:999px;padding:4px 11px;color:var(--mut);background:#fff}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin:18px 0 4px}
.kpi{border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:8px;padding:10px 12px;background:#fff}
.kpi.g{border-left-color:var(--green)}.kpi.r{border-left-color:var(--red)}
.kpi b{display:block;font-size:19px;color:var(--ink);line-height:1.1}
.kpi span{font-size:12px;color:var(--mut);display:block;margin-top:4px;line-height:1.4}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:14px;margin:16px 0}
.card{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:#fff;position:relative}
.card .tag{display:inline-block;color:#fff;font-size:11px;font-weight:700;padding:2px 9px;border-radius:999px;margin-bottom:6px}
.card h3{margin:.2em 0 .1em;font-size:15.5px}
.card .evt{color:var(--red);font-weight:600;font-size:13.5px;margin-bottom:6px}
.card .notice{font-size:13px;margin:6px 0;color:#2c3a52}
.card .cl{font-size:12.5px;margin:4px 0;color:var(--mut)}
.card .ok{color:var(--green);font-weight:700}.card .no{color:var(--red);font-weight:700}
h1{font-size:24px;margin:42px 0 10px;padding-top:8px;border-top:2px solid var(--line)}
h1:first-of-type{border-top:none}
h2{font-size:19px;margin:30px 0 8px;color:#23324a}
h3{font-size:16px;margin:22px 0 6px;color:#2c3a52}
h4{font-size:14.5px;margin:16px 0 4px;color:var(--mut);text-transform:none}
p{margin:.6em 0}.lede{color:var(--mut)}
blockquote{margin:14px 0;border-left:4px solid var(--blue);background:#eef4fb;padding:10px 16px;border-radius:0 8px 8px 0;color:#2b3a52;font-size:14.5px}
code{background:#eef1f6;padding:1px 5px;border-radius:4px;font:13px ui-monospace,Consolas,monospace}
pre.code{background:#0f1722;color:#d6e2f0;padding:14px 16px;border-radius:10px;overflow:auto;font-size:12.5px;line-height:1.5}
pre.code code{background:none;color:inherit;padding:0}
.tablewrap{overflow:auto;margin:14px 0;border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
th{background:#f0f4f9;font-weight:700;color:#23324a;white-space:nowrap}
tbody tr:nth-child(even){background:#fafbfd}
hr{border:none;border-top:1px solid var(--line);margin:22px 0}
ul,ol{margin:.5em 0;padding-left:22px}li{margin:3px 0}
figure{margin:18px 0;text-align:center}
figure img{max-width:100%;border:1px solid var(--line);border-radius:10px;background:#fff;padding:6px}
figcaption{font-size:13px;color:var(--mut);margin-top:8px;text-align:left;line-height:1.5}
.mermaid{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px;margin:14px 0;overflow:auto}
.hero .kicker{color:#9fb6d6;font-size:12.5px;letter-spacing:.05em;text-transform:uppercase;margin:0 0 6px}
.hero .sub{color:#e7eef8;font-size:16px;margin:.5em 0 0}
.qbox{display:grid;gap:12px;margin:14px 0}
.q{display:flex;gap:14px;align-items:flex-start;border:1px solid var(--line);border-left:4px solid var(--blue);border-radius:10px;padding:14px 16px;background:#fbfcfe;font-size:15.5px}
.q .qn{flex:0 0 auto;font-weight:800;color:#fff;background:var(--blue);border-radius:8px;padding:3px 10px;font-size:14px}
.qsub{margin:.4em 0 .2em}.qsub li{margin:5px 0}
.aud{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;margin:12px 0}
.audcard{border:1px solid var(--line);border-radius:12px;padding:16px 18px;background:#fff}
.audcard b{font-size:15px;color:var(--ink)}
.audcard span{display:block;color:var(--mut);font-size:13.5px;margin:7px 0 10px;line-height:1.5}
.audlinks a{display:inline-block;margin-right:14px;font-size:13.5px;font-weight:600}
.diffgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px;margin:14px 0}
.diff{border:1px solid var(--line);border-top:3px solid var(--green);border-radius:10px;padding:12px 15px;background:#fff}
.diff b{font-size:14.5px;color:var(--ink)}
.diff span{display:block;color:var(--mut);font-size:13px;margin-top:6px;line-height:1.5}
.tmut{color:var(--mut);font-weight:400;font-size:12px}
.note{font-size:13px;color:var(--mut);background:#f4f7fb;border-radius:8px;padding:9px 13px;margin:14px 0}
.gloss{color:inherit;text-decoration:none;border-bottom:1px dotted #9aa9bf;cursor:help}
.gloss:hover{border-bottom-style:solid;color:var(--blue);text-decoration:none}
.gloss-demo{border-bottom:1px dotted #9aa9bf;color:var(--blue)}
.gentry{border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin:12px 0;background:#fff}
.gentry h3{margin:.1em 0 .4em;color:#23324a}
.gentry p{margin:5px 0;font-size:14px}
.gentry .plain b{color:var(--green)}.gentry .comp b{color:var(--blue)}.gentry .whym b{color:var(--red)}
.toggle{display:none}
@media(max-width:880px){nav.toc{display:none}main{padding:20px}}
@media print{nav.toc{display:none}main{max-width:none}.hero{background:#1c2430!important;-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""

JS = """
const ids=[...document.querySelectorAll('main h1[id],main h2[id]')];
const links=new Map([...document.querySelectorAll('nav.toc a')].map(a=>[a.getAttribute('href').slice(1),a]));
const obs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){
 links.forEach(a=>a.classList.remove('active'));const l=links.get(e.target.id);if(l)l.classList.add('active');}})},
 {rootMargin:'-10% 0px -80% 0px'});
ids.forEach(h=>obs.observe(h));
"""

MERMAID = ('<script type="module">import m from "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs";'
           'm.initialize({startOnLoad:true,theme:"neutral"});</script>')

def build() -> str:
    toc: list = []
    docs = [
        ("Overview", None),       # custom hero inserted separately
        ("Visual Tour", visual_tour),
        ("Use Cases", use_cases),
        ("Metrics, explained", glossary_section),
        ("IEEE Paper", REP / "paper_ieee_dont_drop_the_tail.md"),
        ("Thesis Companion", REP / "thesis_companion_full.md"),
        ("Code Mind-Map", REP / "code_architecture_mindmap.md"),
    ]
    body = []
    # hero
    toc.append(("Overview", 1, "Overview", "overview"))
    toc.append(("Overview", 2, "Why this work exists", "why"))
    toc.append(("Overview", 2, "Contribution & how it differs", "contribution"))
    toc.append(("Overview", 2, "The seven research questions", "questions"))
    toc.append(("Overview", 2, "Who this is for", "audience"))
    hero_html = """
<section id="overview">
<div class="hero">
<p class="kicker">Drug–drug-interaction safety · TWOSIDES · the research questions</p>
<div class="bigq"><span class="qtag">Q1</span><div class="qbody">
<p class="qz">Is it ethical to delete serious — even fatal — side effects from a model
<mark>just because they’re rare?</mark></p></div></div>
<div class="bigq"><span class="qtag">Q2</span><div class="qbody">
<p class="qz">Is deleting <mark>63% of the labels</mark> “cleaning the data” — or
<mark>hiding the risks that matter most?</mark></p></div></div>
<div class="bigq"><span class="qtag">Q3</span><div class="qbody">
<p class="qz">Why filter by how often a reaction is reported, when <mark>a third of what we delete are
real safety signals?</mark></p></div></div>
<p class="sub"><strong>“Don’t Drop the Tail”</strong> — a full-data, severity-aware study of
long-tailed drug–drug-interaction side effects, every claim gated on multi-seed confidence
intervals.</p>
</div>

<h2 id="why">Why this work exists</h2>
<p>Drug–drug interactions are a leading cause of preventable harm, and the events that matter most —
organ failure, fatal arrhythmias, drug-induced cancers — are precisely the ones that occur
<em>rarely</em>. Yet the standard recipe for a clean DDI benchmark is to <strong>delete the
low-frequency labels</strong>. On TWOSIDES a ≥200 cut removes <strong>63% of all labels (8,041 of
12,725) — including every one of the 1,098 serious, severe, or fatal events in the rare tail</strong>.
That is not a neutral preprocessing step: it is a clinical-safety decision, taken silently, that
discards exactly the interactions a safety reviewer most needs to see. This work refuses that
shortcut — and then holds itself to the rigour of proving whether keeping the tail actually helps.</p>

<h2 id="contribution">What this work contributes — and how it differs from prior work</h2>
<p class="lede">The contribution is a <strong>method and a stance</strong>: treat tail-deletion as a
scientific <em>and ethical</em> decision, keep the entire drug and label space, and refuse to claim
anything the confidence intervals do not support. To our knowledge it is the first DDI side-effect
study to do all three together.</p>
<div class="diffgrid">
<div class="diff"><b>1 · No-drop, on principle</b><span>All 211,989 pairs × 12,725 labels and all
1,916 drugs are kept. Deletion becomes the object of study (RQ2/RQ3), not a silent default.</span></div>
<div class="diff"><b>2 · A layered representation — not a deletion</b><span>Instead of dropping
non-graph drugs, fuse <em>layers</em>: a frozen molecular-graph layer + RxNorm-id + name-token +
drug-category + modality flags. Biologics, vaccines, electrolytes and combinations are all
represented; the graph slot is honestly zeroed, never faked.</span></div>
<div class="diff"><b>3 · Reliability over frequency</b><span>Disproportionality (PRR / IC025) becomes
the inclusion criterion — a third of the labels a frequency cut deletes are strong signals
(RQ6).</span></div>
<div class="diff"><b>4 · Severity-weighted, denominator-honest evaluation</b><span>Per-band and
serious-rare metrics with the evaluation denominator always attached, so the tail can never hide
behind a macro average (RQ7).</span></div>
<div class="diff"><b>5 · Every claim CI-gated</b><span>Superiority is tested across 5 seeds; nothing is
asserted unless its paired confidence interval excludes zero.</span></div>
<div class="diff"><b>6 · Honesty as a deliverable</b><span>Negative and unresolved results, and our own
corrections, are reported rather than buried — and a pharmacist-gated pathway turns triage toward a
validated detector.</span></div>
</div>

<h3 id="prior-vs-ours">Prior work vs. this work</h3>
<div class="tablewrap"><table><thead><tr>
<th>Dimension</th><th>Prior DDI side-effect work<br><span class="tmut">(Decagon, DeepDDI, typical pipelines)</span></th><th>This work — “Don’t Drop the Tail”</th></tr></thead><tbody>
<tr><td>Rare / serious labels</td><td>deleted by a frequency cut → the tail is removed</td><td><b>kept</b> — all 12,725 labels, incl. 1,098 serious-rare</td></tr>
<tr><td>Non-graph drugs (biologics, vaccines, electrolytes, combinations)</td><td>dropped (≈25% of pairs)</td><td><b>kept via a layered multi-modal representation</b>; graph slot zeroed, never faked</td></tr>
<tr><td>Inclusion criterion</td><td>raw frequency</td><td><b>disproportionality</b> (PRR / IC025) — reliability over frequency</td></tr>
<tr><td>Evaluation</td><td>macro / micro averages — the tail hides</td><td><b>per-band + severity-weighted</b>, denominator-honest</td></tr>
<tr><td>Evidence of a gain</td><td>often a single run</td><td><b>multi-seed confidence intervals</b> on every claim</td></tr>
<tr><td>Negative results</td><td>rarely reported</td><td><b>reported as deliverables</b> (3A starvation, 3C harm, Stage-4 null)</td></tr>
<tr><td>Representation gaps</td><td>ignored</td><td><b>audited</b> (5-state taxonomy + intermediate-source recovery)</td></tr>
<tr><td>Path to the clinic</td><td>implied</td><td><b>explicit pharmacist-gated validation pathway</b></td></tr>
</tbody></table></div>

<h2 id="questions">The seven research questions</h2>
<p class="lede">The three questions above are the provocative entry points. Beneath them, the project
is structured around seven formal research questions, each answered with computed evidence rather
than assertion:</p>
<ul class="qsub">
<li><b>RQ1.</b> Is the dataset complete, version-pinned, auditable, and clinically interpretable?</li>
<li><b>RQ2.</b> Is frequency thresholding legitimate for sensitive healthcare data?</li>
<li><b>RQ3.</b> Should rare side effects be called “outliers” at all?</li>
<li><b>RQ4.</b> Is a graph-only, frequent-label benchmark clinically sufficient, when ≈25% of pairs
involve non-graph drugs (biologics, vaccines, electrolytes, combinations)?</li>
<li><b>RQ5.</b> Can long-tail learning preserve the rare side effects instead of removing them?</li>
<li><b>RQ6.</b> Should disproportionality (PRR / IC025) replace raw frequency as the filtering
criterion?</li>
<li><b>RQ7.</b> Should evaluation be severity-weighted — so a missed serious-rare interaction costs
more than a missed common one?</li>
</ul>
<p class="note">(The three headline questions are the provocative form of <b>RQ2</b>, <b>RQ3</b> and
<b>RQ6</b>; <b>RQ5</b> — long-tail preservation — is the modeling core.)</p>

<h2 id="audience">Who this is for</h2>
<div class="aud">
<div class="audcard"><b>The academic collaborator / co-author</b>
<span>Helping publish and reframe the paper. Start with the full manuscript, its
claims-vs-anti-claims discipline, and the verified references.</span>
<div class="audlinks"><a href="#sec-ieee-paper">Full IEEE paper →</a>
<a href="#sec-thesis-companion">What differentiates the work →</a></div></div>
<div class="audcard"><b>The clinical reviewer — pharmacist or biologist</b>
<span>Judging whether the surfaced signals are clinically real. Start with the worked examples and
exactly what needs validating; metrics are explained in plain language.</span>
<div class="audlinks"><a href="#use-cases">Worked examples →</a>
<a href="#metrics-explained">Metrics, explained →</a></div></div>
</div>

<div class="banner"><strong>We refuse to overclaim — that is the point.</strong> Keeping the tail beats
deleting it (deletion predicts <em>none</em> of it). The rest is reported exactly as the confidence
intervals show: serious-rare superiority between our two best models is <strong>statistically
unresolved</strong> (multi-seed paired CIs include zero), representation recovery is a
<strong>predictive null</strong>, lexical label semantics is <strong>net-harmful</strong>, and the
scores are <strong>uncalibrated</strong> ranking signals (ECE 0.14–0.28). Reporting this honestly,
instead of cherry-picking a lucky seed, is the discipline a serious venue rewards — the contribution
is the reproducible, CI-gated, audit-controlled <em>method</em>, not a tail-accuracy headline.</div>

<div class="kpis">
<div class="kpi"><b>63%</b><span>of labels a ≥200 cut deletes — including all 1,098 serious-rare</span></div>
<div class="kpi"><b>3.4×</b><span>serious-rare AUPRC lift from asymmetric loss over BCE (single-seed)</span></div>
<div class="kpi g"><b>UNRESOLVED</b><span>serious-rare ASL-vs-3B winner (multi-seed paired CI ∋ 0)</span></div>
<div class="kpi r"><b>0.14–0.28</b><span>ECE — scores are uncalibrated ranking signals</span></div>
<div class="kpi"><b>0.525 vs 0.095</b><span>FAERS signal: positives vs unsupported controls</span></div>
<div class="kpi"><b>NULL</b><span>recovery predictive effect (coverage gain only)</span></div>
</div>
<p class="note">Throughout this page, every metric is a <span class="gloss-demo">dotted link</span> —
hover for a one-line definition, click for the formula and why it matters. See
<a href="#metrics-explained">Metrics, explained</a>.</p>
</section>"""
    body.append(autolink(hero_html))

    for group, src in docs:
        if src is None:          # overview hero already inserted
            continue
        sid = "sec-" + _slug(group)
        if callable(src):        # custom builders register their own toc + ids
            inner = src(toc)
            inner = inner if src is glossary_section else autolink(inner)
            body.append(f'<section id="{sid}">{inner}</section>')
            continue
        md = src.read_text(encoding="utf-8")
        body.append(f'<section id="{sid}">{autolink(md_to_html(md, toc, group))}</section>')

    # sidebar
    nav = ['<nav class="toc"><div class="brand">Don\'t Drop the Tail'
           '<small>DDI Risk Explorer — thesis package</small></div>']
    cur = None
    for group, lvl, text, hid in toc:
        if group != cur:
            nav.append(f'<div class="grp">{html.escape(group)}</div>'); cur = group
        cls = "l2" if lvl == 2 else ""
        nav.append(f'<a class="{cls}" href="#{hid}">{html.escape(text)}</a>')
    nav.append("</nav>")

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Don't Drop the Tail — DDI Risk Explorer thesis package</title>
<style>{CSS}</style></head><body>
<div class="wrap">{''.join(nav)}<main>{''.join(body)}</main></div>
{MERMAID}<script>{JS}</script></body></html>"""

def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    htmlpage = build()
    (OUT / "index.html").write_text(htmlpage, encoding="utf-8")
    kb = len(htmlpage.encode("utf-8")) // 1024
    print(f"built -> {OUT/'index.html'} ({kb} KB, self-contained)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
