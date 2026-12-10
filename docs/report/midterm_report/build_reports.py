"""Build the English ACM submission and its Chinese companions; no network/models."""
from pathlib import Path
import subprocess,sys,json

base=Path(__file__).resolve().parent
logdir=base/'qa'/'rebuild_logs';logdir.mkdir(parents=True,exist_ok=True)
plans={
 'midterm_en':[['pdflatex','-interaction=nonstopmode','-halt-on-error','midterm_en.tex'],['bibtex','midterm_en'],['pdflatex','-interaction=nonstopmode','-halt-on-error','midterm_en.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','midterm_en.tex']],
 'midterm_zh':[['xelatex','-interaction=nonstopmode','-halt-on-error','midterm_zh.tex'],['bibtex','midterm_zh'],['xelatex','-interaction=nonstopmode','-halt-on-error','midterm_zh.tex'],['xelatex','-interaction=nonstopmode','-halt-on-error','midterm_zh.tex']],
 'reader_zh':[['xelatex','-interaction=nonstopmode','-halt-on-error','reader_zh.tex']]*2,
}
stems=sys.argv[1:] or list(plans)
for stem in stems:
    for i,args in enumerate(plans[stem]):
        run=subprocess.run(args,cwd=base,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (logdir/f'{stem}_{i+1}.txt').write_text(run.stdout+'\n'+run.stderr,encoding='utf-8')
        print(stem,i+1,run.returncode,flush=True)
        if run.returncode:
            print(run.stdout[-4000:]);sys.exit(run.returncode)
    print('BUILT',stem+'.pdf',flush=True)

try:
    import pymupdf
except ImportError:
    print('PDFs built. Optional PyMuPDF is unavailable; inspect page counts using your PDF viewer.')
else:
    for stem in stems:
        doc=pymupdf.open(base/(stem+'.pdf'))
        out=base/'qa'/('pages' if stem=='midterm_en' else stem);out.mkdir(parents=True,exist_ok=True)
        for i,page in enumerate(doc):page.get_pixmap(matrix=pymupdf.Matrix(1.25,1.25)).save(out/f'page_{i+1:02d}.png')
        (out/'text.txt').write_text('\n\n'.join(p.get_text() for p in doc),encoding='utf-8')
        print(json.dumps({'document':stem,'pages':len(doc)}),flush=True)
