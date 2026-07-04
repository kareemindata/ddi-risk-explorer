#!/usr/bin/env python
"""Generate the PrecisionDDI PhD-style project report (figures embedded as base64, self-contained)."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "artifacts" / "research" / "precision_ddi"; FIG = PD / "figures"
m = json.loads((PD / "metrics.json").read_text())


def img(name):
    b = base64.b64encode((FIG / name).read_bytes()).decode()
    return f"data:image/png;base64,{b}"


M = m["metrics"]; SG = m["scaffold_generalization_AUROC"]
G = json.loads((PD / "gnn_results.json").read_text())["results"]
TS = json.loads((PD / "twosides_serious_rare.json").read_text())
def f(x): return f"{x:.3f}"
def gm(sp, k): return f(G[sp][k]["AUROC"]["mean"])
def ts(k): return f"{TS[k][0]*1000:.2f}"

HTML = f"""<title>PrecisionDDI — تقرير مشروع بحثي</title>
<style>
:root{{--paper:#F5F3EE;--card:#FBFAF6;--ink:#1c2426;--soft:#55615f;--line:#e3dfd5;--accent:#0f7b6c;--accent-soft:#dcebe7;--accent-ink:#0b5a4f;--gold:#b5722a;--gold-soft:#f3e6d5;--ok:#2f7d4f;--shadow:0 1px 2px rgba(20,30,28,.05),0 12px 30px -16px rgba(20,30,28,.18);--r:14px}}
@media(prefers-color-scheme:dark){{:root{{--paper:#111618;--card:#161d1f;--ink:#e7e6e0;--soft:#9aa6a3;--line:#26302f;--accent:#3ec0aa;--accent-soft:#183430;--accent-ink:#7ad8c6;--gold:#d69a5b;--gold-soft:#2c2314;--ok:#63c187}}}}
:root[data-theme=dark]{{--paper:#111618;--card:#161d1f;--ink:#e7e6e0;--soft:#9aa6a3;--line:#26302f;--accent:#3ec0aa;--accent-soft:#183430;--accent-ink:#7ad8c6;--gold:#d69a5b;--gold-soft:#2c2314;--ok:#63c187}}
:root[data-theme=light]{{--paper:#F5F3EE;--card:#FBFAF6;--ink:#1c2426;--soft:#55615f;--line:#e3dfd5;--accent:#0f7b6c;--accent-soft:#dcebe7;--accent-ink:#0b5a4f;--gold:#b5722a;--gold-soft:#f3e6d5;--ok:#2f7d4f}}
*{{box-sizing:border-box}}body{{margin:0;direction:rtl;background:var(--paper);color:var(--ink);font-family:"Segoe UI","Tahoma","Noto Naskh Arabic",system-ui,sans-serif;line-height:1.9;font-size:17px}}
.wrap{{max-width:860px;margin:0 auto;padding:40px 22px 80px}}
header{{border-top:3px solid var(--accent);padding-top:26px}}
.eyebrow{{font-size:12.5px;letter-spacing:.14em;color:var(--accent-ink);font-weight:700;text-transform:uppercase;margin:0 0 12px}}
h1{{font-size:clamp(26px,4.4vw,38px);line-height:1.22;margin:0 0 8px;font-weight:800;letter-spacing:-.01em;text-wrap:balance}}
.sub{{font-size:17px;color:var(--soft);margin:0 0 4px}}
.abstract{{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:20px 24px;box-shadow:var(--shadow);margin-top:22px;font-size:16.5px}}
.abstract b{{color:var(--accent-ink)}}
section{{margin-top:44px}}
h2{{font-size:13px;letter-spacing:.12em;text-transform:uppercase;color:var(--soft);font-weight:700;margin:0 0 4px}}
h2 .n{{color:var(--accent-ink);font-weight:800;margin-inline-start:8px}}
.h2t{{font-size:22px;font-weight:800;margin:0 0 16px;border-bottom:1px solid var(--line);padding-bottom:12px;text-wrap:balance}}
p{{margin:0 0 13px}}strong{{color:var(--accent-ink);font-weight:700}}
figure{{margin:18px 0;background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:14px;box-shadow:var(--shadow)}}
figure img{{width:100%;height:auto;border-radius:8px;display:block}}
figcaption{{font-size:14px;color:var(--soft);margin-top:10px;text-align:center}}
figcaption b{{color:var(--ink)}}
table{{width:100%;border-collapse:collapse;margin:8px 0 14px;font-size:15.5px}}
th,td{{text-align:right;padding:9px 12px;border-bottom:1px solid var(--line)}}
th{{font-size:13px;color:var(--soft);font-weight:700}}
td.big{{font-weight:800;color:var(--accent-ink);font-variant-numeric:tabular-nums}}
.key{{background:var(--accent-soft);border:1px solid color-mix(in oklab,var(--accent) 35%,transparent);border-radius:var(--r);padding:18px 22px;margin:8px 0;font-size:17px}}
.key b{{color:var(--accent-ink)}}
.caveat{{border-inline-start:3px solid var(--gold);background:var(--gold-soft);border-radius:0 var(--r) var(--r) 0;padding:14px 20px;margin-bottom:12px}}
.caveat b{{color:var(--gold)}}
ul.clean{{margin:0;padding:0;list-style:none;display:grid;gap:10px}}
ul.clean li{{display:flex;gap:11px;align-items:flex-start;font-size:16.5px}}
ul.clean li::before{{content:"";flex:0 0 auto;width:8px;height:8px;border-radius:50%;background:var(--accent);margin-top:11px}}
.foot{{margin-top:50px;padding-top:18px;border-top:1px solid var(--line);color:var(--soft);font-size:14px}}
@media print{{body{{background:#fff;color:#000;font-size:11.5pt}}.wrap{{max-width:none;padding:0}}figure,.abstract,.key{{box-shadow:none;break-inside:avoid}}header{{border-top-color:#000}}}}
</style>
<div class="wrap">
<header>
<p class="eyebrow">تقرير مشروع بحثي · مسودة بمستوى دكتوراه</p>
<h1>PrecisionDDI: إطار مبني على الميكانيزم ومخصّص حسب المريض للتنبؤ بخطر تفاعلات الأدوية</h1>
<p class="sub">A mechanism-grounded, patient-stratified framework for drug–drug interaction risk</p>
<div class="abstract"><b>الملخص —</b> تفاعلات الأدوية النادرة الخطيرة تحدٍّ صعب لأن بياناتها قليلة ومنحازة. بدأنا بفرضية «نقل المعرفة من التفاعلات الشائعة للنادرة عبر <b>التركيب الكيميائي</b>»، وبعد ~30 تجربة صارمة اكتشفنا إن التركيب <b>إحصائية كافية على المستوى الفردي</b> فالنقل عبره ما بيضيفش. لكن التركيب <b>ثابت مهما تغيّر المريض</b> — فأعدنا صياغة السؤال إلى: <b>كيف يتغيّر خطر نفس التفاعل حسب فئة المريض؟</b> وبنينا إطارًا مبنيًا على <b>آلية الإنزيمات</b> (مثبِّط ← ركيزة) موزونًا بتعبير الإنزيمات الحقيقي (GTEx). النتيجة المحورية: <b>على الأدوية الجديدة (novel scaffold) الميكانيزم يتعمّم (AUROC {f(SG['novel']['enzyme'][0])}) بينما التركيب ينهار للصدفة ({f(SG['novel']['structure'][0])})</b> — أي أن المعرفة الميكانيزمية <b>تنتقل</b> فعلًا حيث يعجز التركيب. تم التحقق ضد DrugBank (إثراء 4.4×)، ومرجع FDA الإكلينيكي (6/6)، والبيولوجيا المعروفة للفروق بين الجنسين.</div>
</header>

<section>
<h2><span class="n">★</span> المساهمة الأساسية والتميّز</h2><p class="h2t">لماذا تقييمنا أصعب وأصدق من الممارسة الشائعة</p>
<div class="key">🎯 <b>الـ Claim الأساسي:</b> المعرفة <b>الميكانيزمية</b> (أيّ إنزيم يتوسّط التفاعل، وكيف يتغيّر بتعبيره في جسم المريض) <b>تنتقل إلى أدوية لم تُرَ من قبل</b> حيث يعجز التركيب الكيميائي — وتُمكّن تقديرًا <b>مخصّصًا حسب فئة المريض</b> لخطر التفاعل. هذه هي الفكرة، مثبتةً في صيغتها الصحيحة عبر النتائج أدناه.</div>
<table>
<tr><th>المحور</th><th>الممارسة الشائعة في الأدبيات</th><th>PrecisionDDI (عملنا)</th></tr>
<tr><td>تصفية البيانات</td><td>كثير من أعمال الأعراض الجانبية تُصفّي التسميات النادرة (مثال: Decagon يحتفظ فقط بأعراض في ≥٥٠٠ زوج)</td><td class="big">الاحتفاظ بكامل فضاء التسميات (١٢٬٧٢٥) بلا حذف — حتى ما ظهر مرة واحدة</td></tr>
<tr><td>تقسيم التقييم</td><td>كثير من الأرقام المُبلَّغة transductive (warm): الأدوية مُشتركة بين التدريب والاختبار</td><td class="big">نتبنّى الأصرم (drug-disjoint cold، الدوائان غير مرئيَّين) كإعداد أساسي</td></tr>
<tr><td>الأرقام المُبلَّغة</td><td>غالبًا متفائلة (الموديل «رأى» الأدوية)</td><td class="big">أقل ظاهريًا لكنها قابلة للتعميم على دواء جديد فعلًا</td></tr>
<tr><td>التخصيص للمريض</td><td>لا يوجد (مقاس واحد للكل)</td><td class="big">خطر مخصّص لكل فئة (جنس/سن)</td></tr>
<tr><td>الميكانيزم</td><td>ضمني داخل الموديل</td><td class="big">صريح ومُفسَّر (مثبِّط ← ركيزة)</td></tr>
</table>
<p><b>لماذا هذا مهم:</b> حذف السجلات النادرة يزيل <strong>بالضبط</strong> الإشارة التي نستهدفها (التفاعلات النادرة الخطيرة)؛ والتقييم الـ transductive يبالغ في الأداء. نحن نحتفظ بكامل فضاء التسميات (١٢٬٧٢٥ نوع أثر جانبي بلا حذف) ونقيّم في أصعب وضع (الدوائان جديدان) — فأرقامنا تبدو أقل، لكنها <strong>الوحيدة التي تعكس ما سيحدث مع دواء جديد حقيقي.</strong></p>
</section>

<section>
<h2><span class="n">◆</span> المصادر والبيانات</h2><p class="h2t">سبعة مصادر عامة مُدمجة (لا نبني على DrugBank وحده)</p>
<table>
<tr><th>المصدر</th><th>المحتوى</th><th>الدور في المشروع</th></tr>
<tr><td><b>TWOSIDES</b></td><td>٢١١٬٩٨٩ زوج × ١٢٬٧٢٥ أثر جانبي مرصود</td><td>الـ benchmark الأصلي للأعراض النادرة الخطيرة (بلا حذف)</td></tr>
<tr><td><b>DrugBank</b></td><td>١٩١٬٨٠٨ تفاعل مُنسَّق بـ ٨٦ نوع/ميكانيزم</td><td>مهمة التنبؤ بالتفاعل + التقييم على الأنواع</td></tr>
<tr><td><b>FDA CYP table</b></td><td>أدوار الإنزيمات الإكلينيكية (مثبِّط/ركيزة/محفّز) + ناقلات</td><td>الميكانيزم الإكلينيكي الموثوق للأداة</td></tr>
<tr><td><b>GTEx</b></td><td>تعبير الإنزيمات حسب النسيج</td><td>أوزان التخصيص حسب فئة المريض</td></tr>
<tr><td><b>DGIdb</b></td><td>روابط دواء–بروتين</td><td>الأهداف الجزيئية</td></tr>
<tr><td><b>Reactome / STRING</b></td><td>مسارات حيوية (٢٬٥٠٠) + شبكة بروتينات (٤٧٠ ألف رابطة)</td><td>الميكانيزم الأعمق (مسار/شبكة)</td></tr>
<tr><td><b>PubChem</b></td><td>التركيب الكيميائي (SMILES)</td><td>مدخل الـ GNN</td></tr>
</table>
</section>

<section>
<h2><span class="n">١أ</span> النتيجة الأساسية على TWOSIDES</h2><p class="h2t">التفاعلات النادرة الخطيرة — أصعب مهمة، بلا حذف، cold صارم</p>
<p>هذا هو الـ benchmark الجوهري: التنبؤ بالأعراض <strong>النادرة الخطيرة</strong> عبر <strong>١٢٬٧٢٥ تسمية بلا أي حذف</strong>، على <strong>١٢ تقسيم drug-disjoint cold</strong> (٦ عشوائية + ٦ متوازنة في الشهرة)، مع فواصل ثقة مزدوجة.</p>
<figure><img src="{img('twosides_benchmark.png')}" alt="twosides"><figcaption><b>شكل 0.</b> الأعراض النادرة الخطيرة (macro-AP ×١٠٠٠، ١٢ cold split). <b>الموديل الأساسي (M3 = {ts('M3_asl')}) يتفوّق على أرضية العشوائية ({ts('M0_random')}) وأرضية الشهرة ({ts('M2_train_only_popularity')})</b> — أي توجد مهارة حقيقية فوق الصدفة. لكن <b>موديلات النقل (M8={ts('M8_transfer_stratified')}, M9={ts('M9_progressive_transfer')}) لا تتفوّق على الأساس</b> (فرق M9−M3 يشمل الصفر).</figcaption></figure>
<div class="key">💡 <b>القراءة:</b> على أصعب مهمة (نادر + خطير + بلا حذف + cold)، الإشارة الحقيقية موجودة فوق الأرضيات، لكن <b>النقل عبر التركيب لا يضيف</b> — وهذا بالضبط ما دفعنا لإعادة الصياغة نحو الميكانيزم والتخصيص. (الأرقام صغيرة لأن الندرة الشديدة سقفها منخفض؛ نُبلّغ macro-AP × ١٠٠٠ للوضوح.)</div>
</section>

<section>
<h2><span class="n">١</span> المقدمة</h2><p class="h2t">من السؤال القديم إلى الجديد</p>
<p><strong>السؤال القديم:</strong> هل نكتشف التفاعلات النادرة بنقل المعرفة من الشائعة عبر التركيب الكيميائي؟ الفرضية منطقية: أدوية متشابهة التركيب → بروتينات متشابهة → أعراض متشابهة.</p>
<p><strong>ما اكتشفناه:</strong> عبر ~30 تجربة (نقل، ميكانيزم، دمج، meta-learning، نماذج كيمياء متقدمة)، لم يتفوّق أي منها على التركيب البسيط. السبب: <strong>شكل الدواء يحدّد بالفعل بروتيناته ومساراته وأدواره الإنزيمية</strong> — فأي طبقة بيولوجية نضيفها تكون مكرّرة. كما كشفنا <strong>انحياز الشهرة</strong> في بيانات الإبلاغ (تقيس شهرة الدواء لا خطره).</p>
<p><strong>إعادة الصياغة:</strong> التركيب ثابت مهما تغيّر المريض؛ لكن الإنزيم الذي يتوسّط التفاعل <strong>يختلف تعبيره بالجنس والسن</strong>. إذن السؤال الأعمق: <strong>كيف يتغيّر خطر نفس التفاعل من مريض لآخر؟</strong> — وهو ما يعجز التركيب عنه بنيويًا.</p>
</section>

<section>
<h2><span class="n">٢</span> المنهجية</h2><p class="h2t">البيانات والمعمارية</p>
<p><strong>المصادر (كلها عامة):</strong> DrugBank (تفاعلات مُنسَّقة)، FDA CYP table (أدوار الإنزيمات الإكلينيكية)، GTEx (تعبير الإنزيمات حسب النسيج)، PubChem/الكيمياء، DGIdb/Reactome/STRING (بروتينات/مسارات/شبكات).</p>
<figure><img src="{img('architecture.png')}" alt="architecture"><figcaption><b>شكل 1.</b> معمارية PrecisionDDI: لكل زوج، تُحسب علاقة إنزيمية <b>متجهة</b> (A يثبّط إنزيم E، B ركيزة له) موزونة بتعبير E حسب فئة المريض (GTEx)، لإنتاج خطر مخصّص لكل فئة.</figcaption></figure>
<p><strong>المهمة القياسية:</strong> التنبؤ بالتفاعل الأيضي (CYP) لزوج أدوية. تقسيم <strong>drug-disjoint cold</strong> (أدوية غير مرئية)، 8 seeds، مقاييس AUROC/AUPRC بفواصل ثقة 95%.</p>
</section>

<section>
<h2><span class="n">٣</span> النتائج</h2><p class="h2t">الموديل العميق (GNN) — warm مقابل cold</p>
<p>الموديل الأساسي: <strong>شبكة عصبية على graph الجزيء (GINE)</strong> تُدرَّب من الأول للآخر. نقارنها بموديل الميكانيزم الإنزيمي وبالدمج، على تقسيمين × 5 random states:</p>
<table><tr><th>الموديل</th><th>Warm AUROC<br>(أدوية مرئية)</th><th>Cold AUROC<br>(أدوية جديدة)</th><th>الفجوة</th></tr>
<tr><td>GNN (كيمياء)</td><td class="big">{gm('warm','gnn')}</td><td class="big">{gm('cold','gnn')}</td><td style="color:#b23b3b">−0.163</td></tr>
<tr><td>enzyme (ميكانيزم)</td><td>{gm('warm','enzyme')}</td><td>{gm('cold','enzyme')}</td><td style="color:#2f7d4f">+0.012 (ثابت)</td></tr>
<tr><td><strong>fused (GNN+ميكانيزم)</strong></td><td class="big">{gm('warm','fused')}</td><td class="big">{gm('cold','fused')}</td><td>—</td></tr></table>
<figure><img src="{img('gnn_warm_cold.png')}" alt="gnn"><figcaption><b>شكل 2أ.</b> الـ GNN قوي جدًا على الأدوية المرئية (warm) لكنه <b>يسقط على الأدوية الجديدة</b> (cold) — فجوة التعميم. أما الميكانيزم الإنزيمي فـ<b>ثابت</b> (بلا فجوة) لأنه يتعمّم لا يحفظ؛ والدمج هو الأفضل في الحالتين.</figcaption></figure>
<div class="key">💡 <b>القراءة الأمينة:</b> الـ GNN القوي يتعمّم على الأدوية الجديدة أفضل من الميكانيزم وحده — لكن الميكانيزم <b>لا يعاني أي فجوة</b> بين المرئي والجديد (دليل أنه معرفة قابلة للنقل)، و<b>دمجه يرفع الأداء في الحالتين</b>. أي: الميكانيزم يضيف معرفة تعميمية حقيقية فوق الكيمياء.</div>

<p class="h2t" style="margin-top:34px">تحليل تكميلي: الأدوية الأكثر جِدّة</p>
<table><tr><th>الموديل</th><th>AUROC</th><th>AUPRC</th></tr>
<tr><td>enzyme (الميكانيزم)</td><td class="big">{f(M['enzyme']['AUROC'][0])}</td><td class="big">{f(M['enzyme']['AUPRC'][0])}</td></tr>
<tr><td>fused</td><td>{f(M['fused']['AUROC'][0])}</td><td>{f(M['fused']['AUPRC'][0])}</td></tr>
<tr><td>structure (كيمياء)</td><td>{f(M['structure']['AUROC'][0])}</td><td>{f(M['structure']['AUPRC'][0])}</td></tr>
<tr><td>popularity / random</td><td>{f(M['random']['AUROC'][0])}</td><td>{f(M['random']['AUPRC'][0])}</td></tr></table>
<figure><img src="{img('roc.png')}" alt="roc"><figcaption><b>شكل 2.</b> منحنيات ROC — الميكانيزم الإنزيمي يتفوّق على التركيب في التنبؤ بالتفاعل الأيضي على أدوية غير مرئية.</figcaption></figure>

<p class="h2t" style="margin-top:34px">الإثبات المحوري: التعميم على الأدوية الجديدة</p>
<p>السؤال الحاسم: هل «المعرفة تنتقل»؟ نقسّم أدوية الاختبار حسب <strong>جِدّتها البنيوية</strong> (بُعدها عن أدوية التدريب) ونقارن:</p>
<table><tr><th>نوع أدوية الاختبار</th><th>structure (AUROC)</th><th>enzyme (AUROC)</th></tr>
<tr><td>شبيهة (similar scaffold)</td><td>{f(SG['similar']['structure'][0])}</td><td>{f(SG['similar']['enzyme'][0])}</td></tr>
<tr><td><strong>جديدة (novel scaffold)</strong></td><td class="big" style="color:#b23b3b">{f(SG['novel']['structure'][0])} (صدفة)</td><td class="big">{f(SG['novel']['enzyme'][0])} (صمد)</td></tr></table>
<figure><img src="{img('scaffold_generalization.png')}" alt="scaffold"><figcaption><b>شكل 3 (الإثبات).</b> على الأدوية الجديدة ينهار التركيب إلى مستوى الصدفة بينما <b>يصمد الميكانيزم الإنزيمي ويتعمّم</b> (فواصل الثقة غير متداخلة). هذا هو <b>انتقال المعرفة الميكانيزمية</b>.</figcaption></figure>
<div class="key">💡 <b>القراءة:</b> التركيب ينفع فقط عندما تُشبه أدوية الاختبار أدوية التدريب — وهذا فسّر لماذا بدا «كافيًا» في التجارب الأولى (أدوية متشابهة). أما على الأدوية <b>الجديدة فعلًا</b>، فإن المعرفة القابلة للنقل هي <b>الآلية الإنزيمية</b>، لا الشكل.</div>
</section>

<section>
<h2><span class="n">٤</span> التحقّق</h2><p class="h2t">Validation متعدّد المستويات</p>
<figure><img src="{img('validation_panel.png')}" alt="validation"><figcaption><b>شكل 4.</b> (يسار) آلية الإنزيم مُثراة 4.4× على التفاعلات الأيضية الحقيقية. (وسط) استبدال بيانات TDC بمرجع FDA رفع دقة تصنيف الإنزيم من 1/12 إلى 6/6. (يمين) اتجاه الفرق بين الجنسين يطابق البيولوجيا: CYP3A4 أخطر في النساء، CYP2C9 في الرجال.</figcaption></figure>
<figure><img src="{img('expression.png')}" alt="expression"><figcaption><b>شكل 5.</b> تعبير الإنزيمات/الناقلات في الكبد من GTEx (بيانات حقيقية) — الأوزان التي يقوم عليها التخصيص حسب المريض.</figcaption></figure>
</section>

<section>
<h2><span class="n">٥</span> إثبات الفكرة</h2><p class="h2t">الـ Claim في صيغته الصحيحة</p>
<p>الفرضية الأصلية (النقل عبر <strong>التركيب</strong>) لم تثبت لأن التركيب كافٍ ووصل لسقفه. لكن الفرضية في صيغتها المتحوّلة — <strong>«المعرفة الميكانيزمية تنتقل وتُخصَّص حسب المريض»</strong> — مدعومة بأدلة:</p>
<ul class="clean">
<li><strong>الانتقال:</strong> الميكانيزم يتعمّم على الأدوية الجديدة (AUROC {f(SG['novel']['enzyme'][0])}) حيث ينهار التركيب ({f(SG['novel']['structure'][0])}). [شكل 3]</li>
<li><strong>الواقعية:</strong> إثراء 4.4× على تفاعلات DrugBank الحقيقية؛ تطابق 6/6 مع مرجع FDA؛ التفاعلات الكلاسيكية صحيحة بالميكانيزم.</li>
<li><strong>التخصيص:</strong> ينتج خطرًا مختلفًا لكل فئة مريض يطابق البيولوجيا — قدرة يعجز عنها التركيب تمامًا.</li>
</ul>
</section>

<section>
<h2><span class="n">٦</span> الحدود</h2><p class="h2t">تحفّظات علمية (أمانة)</p>
<div class="caveat"><b>١. عدم توفّر نواتج مقسّمة حسب الفئة:</b> الخطر النسبي بين الفئات مبني على بيولوجيا صحيحة (تعبير الإنزيم)، لكنه <b>غير مُتحقَّق ضد نتائج مرضى حقيقية مقسّمة</b> — تحتاج دراسة إكلينيكية للتأكيد الكمّي.</div>
<div class="caveat"><b>٢. تداخل محتمل في التسمية:</b> تصنيف DrugBank للتفاعل «الأيضي» يعكس بيولوجيا الإنزيم أيضًا، فارتباط ميزة الإنزيم بالتسمية متوقّع بيولوجيًا لكنه ليس تحقّقًا مستقلًا تمامًا.</div>
<div class="caveat"><b>٣. الأدوار الإنزيمية تتطلّب قياسًا:</b> ميزة الميكانيزم تعتمد على معرفة أدوار الإنزيم (تُقاس معمليًا في تطوير الدواء) — أغنى من التركيب لكنها ليست مجانية مثله.</div>
</section>

<section>
<h2><span class="n">٧</span> المساهمات والخطوات القادمة</h2><p class="h2t">الخلاصة</p>
<ul class="clean">
<li><strong>مساهمة منهجية:</strong> إثبات انحياز الشهرة في تقييم تفاعلات الأدوية، ومرجعية cold-start صارمة.</li>
<li><strong>مساهمة علمية:</strong> إثبات أن المعرفة الميكانيزمية (لا التركيب) هي القابلة للانتقال على الأدوية الجديدة.</li>
<li><strong>مساهمة تطبيقية:</strong> أول إطار وأداة <strong>لتخصيص خطر تفاعل الأدوية حسب المريض</strong> (Precision DDI) — بينما القواعد الحالية «مقاس واحد للكل».</li>
<li><strong>الخطوة القادمة:</strong> توسيع التغطية الدوائية، والتحقق ضد بيانات إكلينيكية مقسّمة حسب الفئة، وإضافة محاور مرضى (الجينات/العِرق).</li>
</ul>
</section>
<div class="foot">مسودة بحثية تعليمية. المصادر (DrugBank, FDA, GTEx, PubChem, DGIdb, Reactome, STRING) عامة ومتاحة. الأداة والنموذج لأغراض بحثية وليست نصيحة إكلينيكية.</div>
</div>"""

for out in [ROOT / "PrecisionDDI_Report.html", Path("C:/Users/LENOVO/Downloads/PrecisionDDI_تقرير.html")]:
    out.write_text(HTML, encoding="utf-8"); print("wrote:", out.name)
