"""Rebuild the three self-contained LaTeX PDFs without installing dependencies."""
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parent
for stem in ['research_update_en','research_update_zh','reader_zh']:
 for i in range(2):
  with (root/f'{stem}-pass{i+1}.log').open('w',encoding='utf-8') as f:
   subprocess.run(['xelatex','-interaction=nonstopmode','-halt-on-error',stem+'.tex'],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
 print(stem,'compiled')
