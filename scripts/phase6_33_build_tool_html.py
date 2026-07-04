#!/usr/bin/env python
"""Phase 6.33 — generate the interactive precision-DDI HTML tool (data embedded, opens offline)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "artifacts/research/phase6/subgroup_tool_data.json").read_text(encoding="utf-8"))

HTML = r"""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>أداة تقدير خطر تفاعل الأدوية حسب المريض</title>
<style>
:root{--paper:#F5F3EE;--card:#FBFAF6;--ink:#1c2426;--soft:#55615f;--line:#e3dfd5;--accent:#0f7b6c;--accent-soft:#dcebe7;--accent-ink:#0b5a4f;
--ok:#2f7d4f;--ok-soft:#dcecdf;--warn:#b5722a;--warn-soft:#f3e6d5;--crit:#b23b3b;--crit-soft:#f3dede;--shadow:0 1px 2px rgba(20,30,28,.05),0 10px 26px -14px rgba(20,30,28,.16);--r:14px}
@media(prefers-color-scheme:dark){:root{--paper:#111618;--card:#161d1f;--ink:#e7e6e0;--soft:#9aa6a3;--line:#26302f;--accent:#3ec0aa;--accent-soft:#183430;--accent-ink:#7ad8c6;--ok:#63c187;--ok-soft:#16301f;--warn:#d69a5b;--warn-soft:#2c2314;--crit:#e07a7a;--crit-soft:#331a1a;--shadow:0 1px 2px rgba(0,0,0,.3),0 12px 32px -16px rgba(0,0,0,.7)}}
:root[data-theme=dark]{--paper:#111618;--card:#161d1f;--ink:#e7e6e0;--soft:#9aa6a3;--line:#26302f;--accent:#3ec0aa;--accent-soft:#183430;--accent-ink:#7ad8c6;--ok:#63c187;--ok-soft:#16301f;--warn:#d69a5b;--warn-soft:#2c2314;--crit:#e07a7a;--crit-soft:#331a1a}
:root[data-theme=light]{--paper:#F5F3EE;--card:#FBFAF6;--ink:#1c2426;--soft:#55615f;--line:#e3dfd5;--accent:#0f7b6c;--accent-soft:#dcebe7;--accent-ink:#0b5a4f;--ok:#2f7d4f;--ok-soft:#dcecdf;--warn:#b5722a;--warn-soft:#f3e6d5;--crit:#b23b3b;--crit-soft:#f3dede}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:"Segoe UI","Tahoma","Noto Naskh Arabic",system-ui,sans-serif;line-height:1.8;font-size:17px}
.wrap{max-width:820px;margin:0 auto;padding:36px 20px 70px}
header{border-top:3px solid var(--accent);padding-top:22px;margin-bottom:24px}
.eyebrow{font-size:12px;letter-spacing:.14em;color:var(--accent-ink);font-weight:700;text-transform:uppercase;margin:0 0 8px}
h1{font-size:clamp(23px,4vw,32px);margin:0 0 8px;font-weight:800;letter-spacing:-.01em;text-wrap:balance}
.lede{color:var(--soft);margin:0;font-size:17px;max-width:60ch}
.panel{background:var(--card);border:1px solid var(--line);border-radius:var(--r);box-shadow:var(--shadow);padding:20px 22px;margin-bottom:18px}
.picks{display:grid;gap:14px}@media(min-width:560px){.picks{grid-template-columns:1fr auto 1fr;align-items:end}}
.field label{display:block;font-size:13px;font-weight:700;color:var(--soft);margin-bottom:6px}
input{width:100%;padding:11px 13px;border:1px solid var(--line);border-radius:10px;background:var(--paper);color:var(--ink);font-size:16px;font-family:inherit}
input:focus{outline:2px solid var(--accent);outline-offset:1px}
.plus{text-align:center;color:var(--accent-ink);font-weight:800;font-size:22px;padding-bottom:8px}
.result{margin-top:4px}
.mech{background:var(--accent-soft);border-radius:12px;padding:14px 18px;margin-bottom:16px;font-size:16px}
.mech b{color:var(--accent-ink)}
.enzyme-tag{display:inline-block;font-weight:800;background:var(--accent);color:#fff;padding:2px 10px;border-radius:999px;font-size:14px}
:root[data-theme=dark] .enzyme-tag{color:#08201c}@media(prefers-color-scheme:dark){.enzyme-tag{color:#08201c}}
.subs{display:grid;gap:12px}@media(min-width:520px){.subs{grid-template-columns:1fr 1fr}}
.sub{border:1px solid var(--line);border-radius:12px;padding:14px 16px;background:var(--paper);position:relative;overflow:hidden}
.sub.top{border-color:var(--crit);box-shadow:0 0 0 1px var(--crit) inset}
.sub-h{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}
.sub-name{font-weight:800;font-size:16px}
.lvl{font-size:12.5px;font-weight:800;padding:3px 10px;border-radius:999px}
.lvl.none{background:var(--line);color:var(--soft)}.lvl.low{background:var(--ok-soft);color:var(--ok)}
.lvl.mod{background:var(--warn-soft);color:var(--warn)}.lvl.high{background:var(--crit-soft);color:var(--crit)}
.bar{height:9px;border-radius:999px;background:var(--line);overflow:hidden}
.bar>span{display:block;height:100%;border-radius:999px}
.bar>span.low{background:var(--ok)}.bar>span.mod{background:var(--warn)}.bar>span.high{background:var(--crit)}
.verdict{margin-top:16px;font-size:16px;background:var(--warn-soft);border-radius:12px;padding:14px 18px}
.verdict b{color:var(--warn)}
.empty{color:var(--soft);font-size:16px;text-align:center;padding:20px}
.note{font-size:13.5px;color:var(--soft);margin-top:18px;border-top:1px solid var(--line);padding-top:14px}
.note b{color:var(--ink)}
</style></head><body><div class="wrap">
<header><p class="eyebrow">أداة بحثية · تقدير مبدئي</p>
<h1>خطر تفاعل الأدوية — حسب فئة المريض</h1>
<p class="lede">اختار دوايين، والأداة تقولك التفاعل الأيضي المتوقع بينهم وإزاي خطره بيختلف بين الراجل والست وكبار السن والأطفال — وليه (أنهي إنزيم مسؤول). ده اللي تركيب الدواء لوحده مش بيقدر يقوله.</p></header>
<div class="panel"><div class="picks">
<div class="field"><label>الدواء الأول</label><input id="a" list="dl" placeholder="اكتب اسم الدواء…" autocomplete="off"></div>
<div class="plus">+</div>
<div class="field"><label>الدواء الثاني</label><input id="b" list="dl" placeholder="اكتب اسم الدواء…" autocomplete="off"></div>
</div><datalist id="dl"></datalist></div>
<div id="out"></div>
<div class="note"><b>ملاحظات مهمة (أمانة علمية):</b> دي أداة <b>بحثية تقديرية</b>، مش أداة إكلينيكية ولا نصيحة علاجية. بتغطّي فقط التفاعلات الأيضية عبر إنزيمات CYP الخمسة الرئيسية (اللي بتأيض معظم الأدوية) — مش كل أنواع التفاعل. الأرقام مبنية على تعبير الإنزيمات الحقيقي من <b>GTEx</b> ومُعاملات الفرق بين الفئات من الأدبيات المنشورة. النموذج <b>ميكانيزمي</b> (مش متدرّب على نتائج مرضى حقيقية، لأنها غير متاحة مقسّمة حسب الفئة). بيانات الأطفال هي الأكثر تقريبية.</div>
</div>
<script>
const DATA = __DATA__;
const NAMES = {"man":"رجل بالغ","woman":"امرأة بالغة","elderly":"كبار السن","child":"أطفال"};
const byName={}; DATA.drugs.forEach(d=>byName[d.name.toLowerCase()]=d);
const dl=document.getElementById('dl'); DATA.drugs.forEach(d=>{const o=document.createElement('option');o.value=d.name;dl.appendChild(o)});
function lvl(r){if(r<=0)return['none','لا يوجد'];if(r<150)return['low','منخفض'];if(r<450)return['mod','متوسط'];return['high','مرتفع']}
function assess(A,B){
  let out={}, driverTot={};
  for(const sg in DATA.subgroups){const cfg=DATA.subgroups[sg];let r=0;
    DATA.cyps.forEach(c=>{const as=(A.sub&&A.sub[c])||0, bs=(B.sub&&B.sub[c])||0;
      const term=(A.inh[c]*bs)+(B.inh[c]*as);
      if(term>0){const contrib=term*DATA.tpm[c]*cfg.cap[c];r+=contrib;driverTot[c]=(driverTot[c]||0)+contrib;}});
    out[sg]=r*cfg.vuln;}
  const anyx=Object.values(out).some(v=>v>0);
  let driver=null; if(anyx){driver=Object.keys(driverTot).reduce((a,b)=>driverTot[a]>driverTot[b]?a:b);}
  return {out,anyx,driver};
}
function mechText(A,B,driver){
  const as=(A.sub&&A.sub[driver])||0,bs=(B.sub&&B.sub[driver])||0;
  let inhName,subName;
  if(A.inh[driver]&&bs){inhName=A.name;subName=B.name;} else {inhName=B.name;subName=A.name;}
  return `<b>${inhName}</b> بيثبّط إنزيم <span class="enzyme-tag">${driver}</span>، وده الإنزيم اللي بيكسّر <b>${subName}</b> في الجسم — يعني <b>${subName}</b> ممكن يتراكم ويزيد خطره.`;
}
function render(){
  const A=byName[(document.getElementById('a').value||'').toLowerCase()];
  const B=byName[(document.getElementById('b').value||'').toLowerCase()];
  const out=document.getElementById('out');
  if(!A||!B){out.innerHTML='';return;}
  if(A.name===B.name){out.innerHTML='<div class="panel empty">اختار دوايين مختلفين.</div>';return;}
  const {out:risks,anyx,driver}=assess(A,B);
  if(!anyx){out.innerHTML='<div class="panel"><div class="empty">مفيش تفاعل أيضي معروف عبر إنزيمات CYP الرئيسية بين الدوايين دول.<br><span style="font-size:14px">(ممكن يكون فيه تفاعل بآلية تانية مش مغطّاة هنا.)</span></div></div>';return;}
  const maxr=Math.max(...Object.values(risks));
  const topSg=Object.keys(risks).reduce((a,b)=>risks[a]>risks[b]?a:b);
  let cards='';
  for(const sg in risks){const r=risks[sg];const[cls,txt]=lvl(r);const w=maxr>0?Math.round(r/maxr*100):0;
    cards+=`<div class="sub ${sg===topSg&&r>0?'top':''}"><div class="sub-h"><span class="sub-name">${NAMES[sg]}</span><span class="lvl ${cls}">${txt}</span></div><div class="bar"><span class="${cls==='none'?'low':cls}" style="width:${w}%"></span></div></div>`;}
  let why='';
  const ratio=risks[topSg]/(Math.min(...Object.values(risks).filter(v=>v>0))||1);
  if(topSg==='woman')why=`الخطر أعلى في <b>النساء</b> لأن إنزيم ${driver} بيشتغل عندهن بنسبة أعلى.`;
  else if(topSg==='man')why=`الخطر أعلى في <b>الرجال</b> لأن إنزيم ${driver} بيشتغل عندهم بنسبة أعلى.`;
  else if(topSg==='elderly')why=`الخطر أعلى في <b>كبار السن</b> لأن تصفية الدواء بتقل مع السن فبيتراكم أكتر.`;
  else why=`الخطر أعلى في <b>الأطفال</b> (تقديري — نضج الإنزيمات مختلف).`;
  out.innerHTML=`<div class="panel result"><div class="mech">${mechText(A,B,driver)}</div><div class="subs">${cards}</div><div class="verdict">⚠️ ${why}</div></div>`;
}
document.getElementById('a').addEventListener('input',render);
document.getElementById('b').addEventListener('input',render);
</script></body></html>"""

html = HTML.replace("__DATA__", json.dumps(DATA, ensure_ascii=False))
for out in [Path("C:/Users/LENOVO/Downloads/اداة_تفاعل_الادوية.html"),
            ROOT / "precision_ddi_tool.html"]:
    try:
        out.write_text(html, encoding="utf-8"); print("wrote:", out)
    except Exception as e:
        print("skip", out, e)
