#!/usr/bin/env python3
"""Generate per-paper numerical DATA docx files (Arabic headers, RTL, bordered tables).

Every number is read directly from results/*.json produced by the reference
implementation scripts in numerics/. No value is invented or hand-edited.
"""
import json, os, re
from docx import Document
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

RES = '/workspace/bernoulli-fv/numerics/results'
OUT = '/workspace/bernoulli-fv/datafiles'
DATE = '2026-12-15'
AR_RE = re.compile(r'[\u0600-\u06FF]')

def J(f):
    return json.load(open(os.path.join(RES, f)))

def fmt(v):
    if v is None: return '—'
    if isinstance(v, str): return v
    if isinstance(v, bool): return 'نعم' if v else 'لا'
    if isinstance(v, int): return str(v)
    a = abs(v)
    if a != 0 and (a < 1e-4 or a >= 1e6): return f'{v:.6e}'
    return f'{v:.6g}'

# ---------------- docx helpers ----------------
def set_table_borders(doc):
    for tbl in doc.tables:
        tblPr = tbl._tbl.tblPr
        for old in tblPr.findall(qn('w:tblBorders')):
            tblPr.remove(old)
        borders = OxmlElement('w:tblBorders')
        for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            el = OxmlElement(f'w:{edge}')
            el.set(qn('w:val'), 'single'); el.set(qn('w:sz'), '4')
            el.set(qn('w:space'), '0'); el.set(qn('w:color'), '000000')
            borders.append(el)
        tblPr.append(borders)

def fix_rtl(doc):
    def handle(paragraphs):
        for p in paragraphs:
            if AR_RE.search(p.text or ''):
                pPr = p._p.get_or_add_pPr()
                if pPr.find(qn('w:bidi')) is None:
                    pPr.append(OxmlElement('w:bidi'))
                for run in p.runs:
                    rPr = run._r.get_or_add_rPr()
                    if rPr.find(qn('w:rtl')) is None:
                        rPr.append(OxmlElement('w:rtl'))
    handle(doc.paragraphs)
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                handle(cell.paragraphs)

def base_doc():
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = 'Times New Roman'; st.font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = Cm(2); s.right_margin = Cm(2)
        s.top_margin = Cm(2); s.bottom_margin = Cm(2)
    return doc

def para(doc, text, bold=False, size=11, after=6):
    p = doc.add_paragraph(); r = p.add_run(text)
    r.bold = bold; r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(after)
    return p

def source(doc, txt):
    p = doc.add_paragraph(); r = p.add_run(txt)
    r.font.size = Pt(9); r.italic = True
    p.paragraph_format.space_after = Pt(4)

def table(doc, header, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = 'Table Grid'
    for j, h in enumerate(header):
        c = t.cell(0, j); c.text = ''
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(1 + i, j); c.text = ''
            r = c.paragraphs[0].add_run(fmt(v)); r.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

def rows_from(d, keys):
    out = []
    for r in d['rows']:
        out.append([r.get(k) for k in keys])
    return out

# ============================================================
# Paper 1
# ============================================================
def paper1():
    doc = base_doc()
    para(doc, 'البيانات العددية الكاملة — الورقة الأولى', bold=True, size=15, after=4)
    para(doc, 'Generalized Bernoulli Wavelet Collocation for Non-Separable Fractional '
              'Fredholm–Volterra Integral Equations', size=10.5, after=4)
    para(doc, f'تاريخ الاستخراج: {DATE}. كل قيمة أدناه منقولة حرفياً من ملفات النتائج '
              'الناتجة عن التنفيذ المرجعي (مجلد numerics)، دون أي تعديل يدوي.', size=10, after=12)

    p1 = J('paper1.json')
    for key, ar in [('E1_smooth', 'التجربة E1: حل أملس، الشبكة المنتظمة'),
                    ('E1b_alpha', 'التجربة E1b: حل أملس، قيمة أخرى للرتبة الكسرية'),
                    ('E2_sing_a0.5', 'التجربة E2: حل مفرد u=t^0.5+t^2، الشبكة المنتظمة، α=0.5'),
                    ('E2_sing_a0.3', 'التجربة E2: حل مفرد، الشبكة المنتظمة، α=0.3'),
                    ('E3_graded_a0.5', 'التجربة E3: حل مفرد، الشبكة المتدرجة (γ=6)، α=0.5'),
                    ('E3_graded_a0.3', 'التجربة E3: حل مفرد، الشبكة المتدرجة (γ=10)، α=0.3')]:
        para(doc, ar, bold=True, size=12)
        source(doc, 'المصدر: results/paper1.json ← exp_paper1.mjs (solver.mjs)')
        v = p1[key]
        table(doc, ['M', 'K', 'N', '||e||_L2', '||e||_Linf', 'rate', 'cond'],
              rows_from(v, ['M', 'K', 'N', 'l2', 'linf', 'rate', 'cond']))

    supp = J('paper1_supp.json')
    for key, ar in [('E4_graded_g5', 'التجربة E4: حل مفرد، γ=5، α=0.5'),
                    ('E4_graded_g12', 'التجربة E4: حل مفرد، γ=12، α=0.3')]:
        para(doc, ar, bold=True, size=12)
        source(doc, 'المصدر: results/paper1_supp.json ← exp_paper1_supp.mjs')
        table(doc, ['M', 'K', 'N', '||e||_L2', '||e||_Linf', 'rate', 'cond'],
              rows_from(supp[key], ['M', 'K', 'N', 'l2', 'linf', 'rate', 'cond']))

    cmp_ = J('paper1_cmp.json')
    para(doc, 'التجربة E2c: حل مفرد u=t^0.7+t^2، الشبكة المنتظمة، α=0.7', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_cmp.json ← exp_paper1_cmp.mjs')
    table(doc, ['M', 'K', 'N', '||e||_L2', '||e||_Linf', 'rate', 'cond'],
          rows_from(cmp_['E2c_sing_a07'], ['M', 'K', 'N', 'l2', 'linf', 'rate', 'cond']))
    para(doc, 'التجربة E3c: حل مفرد u=t^0.7+t^2، الشبكة المتدرجة γ=9، α=0.7', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_cmp.json ← exp_paper1_cmp.mjs')
    table(doc, ['M', 'K', 'N', '||e||_L2', '||e||_Linf', 'rate', 'cond'],
          rows_from(cmp_['E3c_graded_a07'], ['M', 'K', 'N', 'l2', 'linf', 'rate', 'cond']))

    para(doc, 'التجربة E5: مقارنات (ليجندر القطعي مقابل مخطط الورقة، ومعالجة غاوس–ليجندر العادية للوزن المفرد مقابل التكامل الجدائي)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_cmp.json ← exp_paper1_cmp.mjs')
    for key in ['E5a_legendre_smooth', 'E5a2_bernoulli_smooth', 'E5b_legendre_sing',
                'E5b2_bernoulli_sing', 'E5c_glquad_sing', 'E5c2_glquad_smooth']:
        v = cmp_[key]
        para(doc, v['label'], size=10.5)
        table(doc, ['K', 'N', '||e||_L2', '||e||_Linf', 'cond'],
              rows_from(v, ['K', 'N', 'l2', 'linf', 'cond']))
    t = cmp_['timing']
    para(doc, 'التوقيت (M=6, K=7, N=768):', size=10.5)
    source(doc, 'المصدر: results/paper1_cmp.json ← exp_paper1_cmp.mjs')
    table(doc, ['fSeconds', 'assembleSolveSeconds', '||e||_L2'],
          [[t['fSeconds'], t['assembleSolveSeconds'], t['l2']]])

    para(doc, 'الدقة الموسعة (40 رقماً معنوياً): القيم قبل تصحيح اللوح الأول', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_hp_prefix.json ← hp_paper1_prefix.py')
    table(doc, ['الحالة', 'K', 'N', '||e||_L2', 'rate', 'seconds'],
          [[r['case'], r['K'], r['N'], r.get('l2s', r['l2']), r['rate'], r['secs']]
           for r in J('paper1_hp_prefix.json')['rows']])
    para(doc, 'الدقة الموسعة: القيم المصححة (تنقية اللوح الأول إلى 8 لوح فرعية)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_hp_e1.json، results/paper1_hp_e3.json، results/paper1_hp_e3b.json ← hp_paper1.py')
    for f, key in [('paper1_hp_e1.json', 'E1_smooth_M5'), ('paper1_hp_e3.json', 'E3_graded_g6_M6'),
                   ('paper1_hp_e3b.json', 'E3_graded_g10_M6_a03')]:
        v = J(f)[key]
        para(doc, v['label'], size=10.5)
        table(doc, ['M', 'K', 'N', '||e||_L2', 'rate', 'seconds'],
              rows_from(v, ['M', 'K', 'N', 'l2s', 'rate', 'secs']))
    para(doc, 'الدقة الموسعة مع تربيع المخطط من الرتبة 40 (تشخيص أثر الرتبة n=40)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_hp_e1_n40.json، results/paper1_hp_e3_n40.json ← hp_paper1_n40.py')
    for f in ['paper1_hp_e1_n40.json', 'paper1_hp_e3_n40.json']:
        v = J(f)
        para(doc, v['label'], size=10.5)
        table(doc, ['K', 'N', '||e||_L2', 'rate', 'seconds'],
              rows_from(v, ['K', 'N', 'l2s', 'rate', 'secs']))
    para(doc, 'نفس الحسابات بدقة مزدوجة مع تربيع رتبة 40 (مطابقة الدقة الموسعة إلى 3 أرقام)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_n40_double.json ← hp_paper1_n40.py')
    nd = J('paper1_n40_double.json')
    for key, v in nd.items():
        para(doc, v['label'], size=10.5)
        table(doc, ['K', 'N', '||e||_L2', 'rate'], rows_from(v, ['K', 'N', 'l2', 'rate']))

    para(doc, 'التشخيص: خطأ بيانات الطرف الأيمن f (خط الإنتاج قبل التصحيح مقابل المرجع عالي الرتبة)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_f_data_prefix.json ← hp_paper1_prefix.py')
    table(doc, ['x', 'خطأ مطلق'], [[r['x'], r['abs_err']] for r in J('paper1_f_data_prefix.json')['rows']])
    para(doc, 'التشخيص: خطأ بيانات f في الحالة الأملسة (خط الإنتاج مقابل المرجع)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_f_data_smooth.json ← hp_paper1_prefix.py')
    table(doc, ['x', 'خطأ مطلق'], [[r['x'], r.get('abs_errs', r['abs_err'])] for r in J('paper1_f_data_smooth.json')['rows']])
    fp = J('paper1_first_panel.json')
    para(doc, 'التشخيص: اقتطاع اللوح الأول في تكامل f المصنّعة (u*=t^0.5+t^2)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_first_panel.json ← hp_paper1_prefix.py')
    table(doc, ['P (تربيع GL)', 'خطأ اللوح الأول المطلق', 'نسبة التناقص'],
          [[r['P'], r['first_panel_abs_err'], r.get('decrement_ratio', '—')] for r in fp['plain']])
    table(doc, ['P', 'gl16 مقابل gl40-8sub', 'gl40-8sub مقابل 12sub'],
          [[r['P'], r['gl16_vs_gl40_8sub'], r['gl40_8_vs_12sub']] for r in fp['refined']])
    para(doc, 'التشخيص: دقة عزوم قواعد غاوس–جاكوبي (α=0.5) مقابل رتبة القاعدة n', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_gj_moments.json ← hp_collocate40.py')
    table(doc, ['n', 'أسوأ خطأ عزوم', 'عقد خارج [0,1]'],
          [[r['n'], r['worst_moment_err'], r['nodes_outside_unit']] for r in J('paper1_gj_moments.json')['rows']])
    gj = J('paper1_gj24_consistency.json')
    para(doc, 'التشخيص: اتساق العناصر القطرية لقاعدة GJ(0.5,24) (أسوأ قيمة على 10 عينات)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_gj24_consistency.json ← hp_collocate40.py')
    table(doc, ['x', 'm', 'الخطأ'], [[r['x'], r['m'], r.get('errs', r['err'])] for r in gj['rows']])
    para(doc, f"أسوأ خطأ إجمالي: {gj['worst']}", size=10)
    sv = J('paper1_sub_verify.json')['verify']
    para(doc, 'التشخيص: مخطط الإنتاج مقابل مسار الإحلال القُطري (تحقق تكافؤ المسارين)', bold=True, size=12)
    source(doc, 'المصدر: results/paper1_sub_verify.json ← hp_collocate40.py')
    table(doc, ['K', 'إنتاج مقابل إحلال n=24', 'إنتاج مقابل إحلال n=40'],
          [[r['K'], r['prod_vs_sub24s'], r['prod_vs_sub40s']] for r in sv])

    fix_rtl(doc); set_table_borders(doc)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'Paper1_Data.docx'); doc.save(p); print('saved', p)

# ============================================================
# Paper 2
# ============================================================
def paper2():
    doc = base_doc()
    para(doc, 'البيانات العددية الكاملة — الورقة الثانية', bold=True, size=15, after=4)
    para(doc, 'Adaptive Bernoulli Wavelet Methods for Nonlinear Fractional Fredholm–Volterra '
              'Integral Equations', size=10.5, after=4)
    para(doc, f'تاريخ الاستخراج: {DATE}. كل قيمة أدناه منقولة حرفياً من ملفات النتائج '
              'الناتجة عن التنفيذ المرجعي (مجلد numerics)، دون أي تعديل يدوي.', size=10, after=12)

    p2 = J('paper2.json')
    for key, ar in [('NL_smooth', 'التجربة NL-smooth: حل أملس u*=e^x cos(2x)+x^3، الشبكة المنتظمة، β=0.1'),
                    ('NL_sing_unif', 'التجربة NL-singular (منتظمة): حل مفرد u*=√t+t^2، الشبكة المنتظمة'),
                    ('NL_sing_graded', 'التجربة NL-singular (متدرجة): حل مفرد، الشبكة المتدرجة γ=6')]:
        para(doc, ar, bold=True, size=12)
        source(doc, 'المصدر: results/paper2.json ← exp_paper2.mjs (solver_nl.mjs)')
        v = p2[key]
        table(doc, ['M', 'K', 'N', '||e||_L2', '||e||_Linf', 'rate', 'η (المقدّر)', 'دليل الفعالية', 'تكرارات نيوتن'],
              rows_from(v, ['M', 'K', 'N', 'l2', 'linf', 'rate', 'eta', 'eff', 'it']))
    para(doc, 'تاريخ بواقي نيوتن (M=3, K=4, الحل الأملس، بداية صفرية):', bold=True, size=12)
    source(doc, 'المصدر: results/paper2.json ← exp_paper2.mjs')
    table(doc, ['التكرار', '||F||_∞'], [[i + 1, h] for i, h in enumerate(p2['NL_newton_hist']['hist'])])

    ad = J('paper2_adaptive.json')
    para(doc, 'الحلقة التكيفية الكاملة (حل ← تقدير ← تعليم دورفلر ← تنقية ثنائية)، M=4، θ=0.5، حل مفرد:', bold=True, size=12)
    source(doc, 'المصدر: results/paper2_adaptive.json ← exp_paper2_adaptive.mjs')
    table(doc, ['الدورة', 'عدد العناصر', 'N', 'η', '||e||_L2', '||e||_Linf', 'دليل الفعالية', 'تكرارات نيوتن', 'تخميدات', 'زمن الحل (ms)'],
          [[r['iter'], r['nel'], r['N'], r['eta'], r['l2'], r['linf'], r['eff'],
            r['newtonIters'], '/'.join(str(h) for h in r['halvings']), r['solveMs']]
           for r in ad['adaptive']])
    para(doc, 'المرجع ذو الشبكة المنتظمة (نفس المسألة، M=4):', bold=True, size=12)
    source(doc, 'المصدر: results/paper2_adaptive.json ← exp_paper2_adaptive.mjs')
    table(doc, ['K', 'عدد العناصر', 'N', '||e||_L2', 'η', 'دليل الفعالية', 'تكرارات نيوتن'],
          rows_from({'rows': ad['uniform']}, ['K', 'nel', 'N', 'l2', 'eta', 'eff', 'it']))
    para(doc, 'تجربة تعدد البدايات لنيوتن (M=3, K=4, الحل الأملس, tol=1e-12):', bold=True, size=12)
    source(doc, 'المصدر: results/paper2_adaptive.json ← exp_paper2_adaptive.mjs')
    table(doc, ['البداية', 'التكرارات', 'تقارب', 'الباقي النهائي'],
          [[m['name'], m['iters'], m['converged'], m['final']] for m in ad['multistart']])
    para(doc, 'معاملات التجارب: ' + ', '.join(f'{k}={v}' for k, v in ad['params'].items()), size=10)

    fix_rtl(doc); set_table_borders(doc)
    p = os.path.join(OUT, 'Paper2_Data.docx'); doc.save(p); print('saved', p)

# ============================================================
# Paper 3
# ============================================================
def paper3():
    doc = base_doc()
    para(doc, 'البيانات العددية الكاملة — الورقة الثالثة', bold=True, size=15, after=4)
    para(doc, 'Multidimensional Bernoulli Wavelet Approximation for Fractional Fredholm–Volterra '
              'Integral Equations', size=10.5, after=4)
    para(doc, f'تاريخ الاستخراج: {DATE}. كل قيمة أدناه منقولة حرفياً من ملفات النتائج '
              'الناتجة عن التنفيذ المرجعي (مجلد numerics)، دون أي تعديل يدوي.', size=10, after=12)

    p3 = J('paper3.json')
    for key, ar in [('E1_smooth', 'التجربة E1: حل أملس، الشبكة المنتظمة، N=(M·2^K)^2'),
                    ('E2_uniform', 'التجربة E2: حل مفرد u=(x1·x2)^0.5، الشبكة المنتظمة'),
                    ('E3_graded', 'التجربة E3: حل مفرد، الشبكة المتدرجة γ=6 في كل متغير')]:
        para(doc, ar, bold=True, size=12)
        source(doc, 'المصدر: results/paper3.json ← exp_paper3.mjs (solver2d.mjs)')
        v = p3[key]
        table(doc, ['M', 'K', 'N', '||e||_L2', '||e||_Linf', 'الزمن (s)', 'rate'],
              rows_from(v, ['M', 'K', 'N', 'l2', 'linf', 'sec', 'p']))
    para(doc, 'التجربة E4: الطيف (القيم المفردة) لمصفوفات المؤثر المتقطع، M=2, K=3, N=256 (القيم الـ12 الأولى المخزنة):', bold=True, size=12)
    source(doc, 'المصدر: results/paper3.json ← exp_paper3_spectra.mjs')
    for key in ['E4a_fred_sep', 'E4a_fred_nonsep', 'E4b_vol_sep', 'E4b_vol_nonsep']:
        v = p3[key]
        para(doc, v['label'], size=10.5)
        table(doc, ['i'] + [f'σ_{j+1}' for j in range(len(v['sigma']))],
              [[i + 1] + v['sigma'] for i in range(1)])
    para(doc, 'أرقام الشرط κ_∞ لمصفوفات التجميع ثنائية الأبعاد (كل مستويات M وK):', bold=True, size=12)
    source(doc, 'المصدر: results/paper3_cond.json ← exp_paper3_cond.mjs')
    cond = J('paper3_cond.json')
    rows = []
    for k, v in cond.items():
        if k == 'meta': continue
        rows.append([k.replace('_', ' '), v['M'], v['K'], v['N'], v['cond']])
    table(doc, ['التجربة', 'M', 'K', 'N', 'κ_∞'], rows)
    para(doc, 'معاملات التجارب: ' + ', '.join(f'{k}={v}' for k, v in p3['meta'].items()), size=10)

    fix_rtl(doc); set_table_borders(doc)
    p = os.path.join(OUT, 'Paper3_Data.docx'); doc.save(p); print('saved', p)

paper1(); paper2(); paper3()
