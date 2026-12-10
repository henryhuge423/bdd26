from pathlib import Path
import json,re,hashlib,math
d=Path(__file__).resolve().parent
checks=[]
def check(name,value):
 checks.append({'check':name,'passed':bool(value)})
 if not value:raise AssertionError(name)
bib=(d/'references.bib').read_text(encoding='utf-8')
keys=set(re.findall(r'@\w+\{([^,]+),',bib))
expected={'pannuke','hovernet','cellvit','uni','pq','mask2former','conch','pannukemetrics','project','centernet','detr'}
check('eleven unique bibliography keys',keys==expected)
citations={}
for name in ['midterm_en','midterm_zh']:
 text=(d/(name+'.tex')).read_text(encoding='utf-8')
 cited={v for row in re.findall(r'\\cite\{([^}]+)\}',text) for v in row.split(',')}
 check(name+' all entries cited and resolved',cited==keys)
 citations[name]=sorted(cited)
 check(name+' Jax Jian author', 'Jax Jian' in text and 'Zheng Jian' not in text)
check('guide author updated','Jax Jian' in (d/'reader_zh.tex').read_text(encoding='utf-8'))
a=json.loads((d/'source_records/docs/report/stage_report_10/d39_analysis.json').read_text())
for seed,recall,precision,loss in [('19',66.90,86.57,14.97),('1',67.59,86.38,16.97)]:
 row=a['models']['P15_J_s'+seed];o=row['original'];n=row['primary_rules']['marginal_7f_pf80']['counts']
 check('seed '+seed+' original precision',round(100*o['matched']/o['candidates'],2)==precision)
 check('seed '+seed+' final Dead point recall',round(100*n['dead_hit']/n['dead_total'],2)==recall)
 check('seed '+seed+' precision loss',round(100*(o['matched']/o['candidates']-n['matched']/n['candidates']),2)==loss)
 check('seed '+seed+' loss exceeds two points',100*(o['matched']/o['candidates']-n['matched']/n['candidates'])>2)
source=(d/'source_records/docs/report/stage_report_3/stage_report_3.tex').read_text(encoding='utf-8')
for token in ['.000962','.007959','.000534','.003594','.005719','.026246']:
 check('existing split-wise interval source '+token,token in source)
for name in ['midterm_en','midterm_zh','reader_zh']:
 for token in ['66.90','67.59','14.97','16.97']:check(name+' new precision/recall value '+token,token in (d/(name+'.tex')).read_text(encoding='utf-8'))
check('decoder figure implemented solid',r'\node[box,text width=13.2cm' in (d/'figures/figure2.tex').read_text())
check('official metrics immutable snapshot','c00014d766ca1be142b81bea19d9ef4315cde65a' in bib)
old=Path(__file__).resolve().parents[1]/'midterm_report_20261210_revision'
if old.exists():
 qa=json.loads((old/'figures/REVISION_QA.json').read_text())
 for row in qa['png_checks']:
  rel='figures/'+row['file'];check('unchanged source PNG '+rel,hashlib.sha256((d/rel).read_bytes()).digest()==hashlib.sha256((old/rel).read_bytes()).digest())
result={'passed':len(checks),'failed':0,'citations':citations,'checks':checks,'scope':'Bibliography linkage, author names and existing-source comparisons; no model inference or scientific evaluation.'}
(d/'qa/EDITORIAL_CHECKS.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({'passed':len(checks),'failed':0}))
