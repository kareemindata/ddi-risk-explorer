#!/usr/bin/env python
"""Render the Arabic project walkthrough markdown into a clean, RTL, styled,
self-contained HTML page. Reuses the markdown converter from build_site.py.

Run: python scripts/build_explainer_html.py
Output: artifacts/research/site/project_explained_ar.html
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_site import md_to_html  # reuse the same MD->HTML converter

SRC = ROOT / "artifacts" / "research" / "reports" / "شرح_المشروع_كامل.md"
OUT = ROOT / "artifacts" / "research" / "site" / "project_explained_ar.html"

CSS = """
:root{--ink:#1f2733;--mut:#5d6b7e;--line:#e6eaf0;--bg:#f4f7fb;--blue:#2f6fb0;--green:#3a8a52;--gold:#bf922a;--red:#b04a4a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);direction:rtl;
 font-family:"Segoe UI","Noto Naskh Arabic",Tahoma,"Geeza Pro",Arial,sans-serif;line-height:1.95;font-size:17px}
.wrap{max-width:900px;margin:0 auto;padding:0 18px 90px}
.hero{background:linear-gradient(135deg,#1f2733,#33507e);color:#fff;border-radius:0 0 18px 18px;
 padding:34px 30px;margin-bottom:8px;box-shadow:0 8px 28px rgba(20,40,80,.18)}
.hero h1{margin:0;font-size:25px;line-height:1.5}
.hero p{margin:.6em 0 0;color:#d8e2f1;font-size:15px}
.card{background:#fff;border:1px solid var(--line);border-radius:14px;padding:8px 26px;margin:18px 0;
 box-shadow:0 2px 10px rgba(30,50,90,.05)}
h1{font-size:22px;margin:34px 0 12px;padding-top:10px;border-top:3px solid var(--line);color:#23324a}
.card>h1:first-child{border-top:none;padding-top:6px}
h2{font-size:19px;margin:24px 0 8px;color:#284067}
h3{font-size:17px;margin:18px 0 6px;color:#33507e}
p{margin:.7em 0}
strong{color:#1a2533}
em{color:var(--blue);font-style:normal;font-weight:600}
a{color:var(--blue)}
hr{border:none;border-top:1px solid var(--line);margin:24px 0}
ul,ol{margin:.5em 0;padding-inline-start:26px}li{margin:6px 0}
blockquote{border-inline-start:5px solid var(--gold);background:#fbf6e9;margin:16px 0;
 padding:10px 18px;border-radius:0 10px 10px 0;color:#5a4a22}
code{background:#eef2f7;padding:2px 7px;border-radius:6px;font-size:14px;
 font-family:Consolas,"Courier New",monospace;direction:ltr;display:inline-block}
pre.code{direction:ltr;text-align:left;background:#0f1722;color:#d7e3f2;padding:16px 18px;
 border-radius:12px;overflow:auto;font-size:13.5px;line-height:1.6;font-family:Consolas,monospace}
pre.code code{background:none;color:inherit;padding:0;display:inline}
.tablewrap{overflow:auto;margin:16px 0;border:1px solid var(--line);border-radius:12px}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{border-bottom:1px solid var(--line);padding:9px 13px;text-align:right;vertical-align:top}
th{background:#eef3f9;font-weight:700;color:#23324a}
tbody tr:nth-child(even){background:#f9fbfd}
/* keep numbers/latin tidy inside RTL cells */
td,th{unicode-bidi:plaintext}
.toc{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 22px;margin:14px 0}
.toc b{color:var(--mut);font-size:13px}
@media(max-width:620px){body{font-size:16px}.card{padding:6px 16px}}
@media print{body{background:#fff}.hero{box-shadow:none}.card{box-shadow:none}}
"""


def main() -> int:
    md = SRC.read_text(encoding="utf-8")
    # drop the first H1 (we render it in the hero) — split on first newline after it
    lines = md.split("\n")
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else "شرح المشروع"
    body_md = "\n".join(lines[1:])
    inner = md_to_html(body_md, [], "ar")
    html = f"""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style></head><body>
<div class="hero"><div class="wrap" style="padding-bottom:0">
<h1>{title}</h1>
<p>شرح كامل من الصفر — كل رقم متأكَّد منه بالكود (verify_project.py · 46/46). DDI Risk Explorer.</p>
</div></div>
<div class="wrap"><div class="card">{inner}</div></div>
</body></html>"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(html.encode('utf-8'))//1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
