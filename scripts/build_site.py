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
        ("IEEE Paper", REP / "paper_ieee_dont_drop_the_tail.md"),
        ("Thesis Companion", REP / "thesis_companion_full.md"),
        ("Code Mind-Map", REP / "code_architecture_mindmap.md"),
    ]
    body = []
    # hero
    toc.append(("Overview", 1, "Overview", "overview"))
    body.append("""
<section id="overview">
<div class="hero">
<p>PhD flagship · pharmacovigilance × long-tailed learning</p>
<h1>Don't Drop the Tail</h1>
<p>Disproportionality-aware, severity-weighted, full-data learning of long-tailed
drug–drug-interaction side effects on TWOSIDES — with every claim gated on multi-seed
confidence intervals.</p>
</div>
<div class="banner"><strong>Honest headline.</strong> No-drop beats deletion (which predicts none of
the tail), but serious-rare clinical-tail superiority is <strong>statistically unresolved</strong>
(multi-seed paired CIs include zero); Stage-4 representation recovery is a <strong>predictive
null</strong>; lexical label semantics is <strong>net-harmful</strong>; scores are
<strong>uncalibrated</strong> ranking signals (ECE 0.14–0.28). The contribution is a reproducible,
CI-gated, audit-controlled methodology — not a tail-accuracy headline.</div>
<div class="pillbar">
<span class="pill">211,989 pairs × 12,725 labels</span><span class="pill">1,916 drugs (417 non-graph kept)</span>
<span class="pill">cold-drug split 119,810/38,139/54,040</span><span class="pill">5-seed CIs</span>
<span class="pill">ASL vs 3B transfer</span><span class="pill">RTX 3070 Laptop</span>
<span class="pill">25 verified references</span>
</div>
<div class="kpis">
<div class="kpi"><b>63%</b><span>of labels a ≥200 cut deletes — incl. all 1,098 serious-rare</span></div>
<div class="kpi"><b>3.4×</b><span>serious-rare AUPRC lift from ASL over BCE (single-seed)</span></div>
<div class="kpi g"><b>UNRESOLVED</b><span>serious-rare ASL-vs-3B winner (multi-seed paired CI ∋ 0)</span></div>
<div class="kpi r"><b>0.14–0.28</b><span>ECE — scores are uncalibrated ranking signals</span></div>
<div class="kpi"><b>0.525 vs 0.095</b><span>FAERS signal: positives vs unsupported controls</span></div>
<div class="kpi"><b>NULL</b><span>Stage-4 recovery predictive effect (coverage gain only)</span></div>
</div>
<p class="lede">This site bundles the full IEEE paper, the complete metrics &amp; artifact registers,
the stories behind the research questions and the results, what still needs confirming, the
pharmacist-validation gap, what differentiates the research, the rendered figures/tables, and the
code mind-map. Every number traces to a committed artifact.</p>
</section>""")

    for group, src in docs:
        if src is None:          # overview hero already inserted
            continue
        if callable(src):        # custom builders register their own toc + ids
            body.append("<section>" + src(toc) + "</section>")
            continue
        md = src.read_text(encoding="utf-8")
        body.append(f'<section>{md_to_html(md, toc, group)}</section>')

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
