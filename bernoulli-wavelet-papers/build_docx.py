#!/usr/bin/env python3
"""Build paper2 (and later paper3) docx from LaTeX with expanded macros."""
import subprocess, sys, zipfile, re, os

ROOT = '/workspace/bernoulli-fv'

def build(paper, bib, out):
    src = f'{ROOT}/{paper}'
    bld = f'{ROOT}/build/{paper}'
    os.makedirs(bld, exist_ok=True)
    files = ['main.tex', 'part2.tex', 'part3.tex', 'part4.tex', 'tables.tex']
    for f in files:
        p = f'{src}/{f}'
        if not os.path.exists(p):
            continue
        subprocess.run([sys.executable, f'{ROOT}/expand_macros.py', p, f'{bld}/{f}'], check=True)
    # strip \newcommand definition lines (macros already expanded)
    m = f'{bld}/main.tex'
    txt = open(m).read()
    txt = re.sub(r'^\\newcommand\{.*$', '', txt, flags=re.M)
    open(m, 'w').write(txt)
    import pypandoc
    cwd = os.getcwd()
    os.chdir(bld)
    try:
        pypandoc.convert_file(
            'main.tex', 'docx', outputfile=f'{ROOT}/{out}',
            extra_args=['--citeproc', f'--bibliography={src}/{bib}',
                        f'--resource-path={bld}:{src}'])
    finally:
        os.chdir(cwd)
    # verify OMML count and tables
    z = zipfile.ZipFile(f'{ROOT}/{out}')
    xml = z.read('word/document.xml').decode('utf-8')
    n_omml = len(re.findall(r'<m:oMath[ >]', xml))
    n_disp = len(re.findall(r'<m:oMathPara[ >]', xml))
    n_tbl = xml.count('<w:tbl>')
    print(f'{out}: OMML equations: {n_omml} (display: {n_disp}), tables: {n_tbl}, '
          f'size: {os.path.getsize(f"{ROOT}/{out}")} bytes')

if __name__ == '__main__':
    build('paper2', 'refs2.bib', 'paper2_draft.docx')
    build('paper3', 'refs3.bib', 'paper3_draft.docx')
