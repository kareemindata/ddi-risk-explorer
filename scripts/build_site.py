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

def figures_section() -> str:
    cap = {
        "fig1_architecture.png": ("Fig. 1 — Full-data no-drop multi-modal architecture",
            "Every drug (any type) is fused from frozen GINE graph + RxNorm-id + name-token + "
            "category + modality flags; non-graph drugs keep the graph slot honestly zeroed. "
            "The pair feature feeds either the Stage-2 ASL single head or the Stage-3B stratified "
            "heads, over the full 12,725-label space — no pair or label dropped."),
        "fig2_stage_timeline.png": ("Fig. 2 — Per-band AUPRC across Stage 2 → 3C (single-seed, log y)",
            "The tail V-shape: Stage-3A scratch heads collapse to the noise floor, Stage-3B transfer "
            "recovers them ≈4–5× (vs 3A), Stage-3C lexical semantics re-collapses the tail. "
            "Single-seed development values."),
        "fig3_multiseed_forest.png": ("Fig. 3 — Multi-seed ASL vs 3B (mean ± 95% CI) + paired Δ",
            "Authoritative result. Left: per-metric mean ± CI over 5 seeds. Right: paired Δ(3B−ASL); "
            "green = significant (common, macro, Precision@15), grey = unresolved including "
            "serious-rare, rare, extreme, micro, Recall@15."),
    }
    parts = ['<h1 id="figures">Figures &amp; Tables</h1>',
             '<p class="lede">Rendered from the committed CSVs by '
             '<code>scripts/render_paper_figures.py</code>. Figures are embedded (offline-portable).</p>']
    for fn, (title, desc) in cap.items():
        parts.append('<figure>' + img_tag(FIG / fn, title) +
                     f'<figcaption><strong>{html.escape(title)}</strong><br>{html.escape(desc)}</figcaption></figure>')
    # tables.md
    tb = (FIG / "tables.md").read_text(encoding="utf-8")
    parts.append('<div id="tables">' + md_to_html(tb, [], "Figures") + "</div>")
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
        ("Overview", None),  # custom hero inserted separately
        ("Figures", figures_section),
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
<p class="lede">This site bundles the full IEEE paper, the complete metrics &amp; artifact registers,
the stories behind the research questions and the results, what still needs confirming, the
pharmacist-validation gap, what differentiates the research, the rendered figures/tables, and the
code mind-map. Every number traces to a committed artifact.</p>
</section>""")

    for group, src in docs:
        if src is None:          # overview hero already inserted
            continue
        if callable(src):        # figures_section builds its own h1 id="figures"
            toc.append((group, 1, "Figures & Tables", "figures"))
            body.append("<section>" + src() + "</section>")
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
