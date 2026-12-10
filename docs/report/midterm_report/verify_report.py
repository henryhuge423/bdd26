from pathlib import Path
import json,hashlib,math,re
root=Path(__file__).resolve().parent
delivery=root
prior=root/'source_records'
checks=[];sources=[]
def check(label,ok):
    checks.append({'check':label,'passed':bool(ok)})
    if not ok:raise AssertionError(label)
def source(rel):
    p=prior/rel
    sources.append({'path':str(p.relative_to(root)).replace('\\','/'),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    return p
d=json.loads(source('docs/report/stage_report_10/d39_analysis.json').read_text())
numbers={'D39':{},'P40':{},'E7':{},'reference':{}}
for seed,wanted in [('19',(5517,3125,53,97,375.0,71.60,56.64)),('1',(6308,3475,54,98,649.75,69.41,55.09))]:
    o=d['models']['P15_J_s'+seed]['original'];r=d['models']['P15_J_s'+seed]['primary_rules']['marginal_7f_pf80'];c=r['counts']
    for key,value in zip(['added','gained','gained_dead'],wanted[:3]):check(f'D39 {seed} {key}',r[key]==value)
    check('D39 '+seed+' original Dead denominator',o['dead_hit']==44 and c['dead_total']==145)
    check('D39 '+seed+' final Dead',c['dead_hit']==wanted[3])
    check('D39 '+seed+' all retention',r['lost']==0 and r['lost_dead']==0 and c['matched']==o['matched']+r['gained'])
    check('D39 '+seed+' combined precision',round(100*c['matched']/c['candidates'],2)==wanted[5])
    check('D39 '+seed+' added precision',round(100*r['gained']/r['added'],2)==wanted[6])
    check('D39 '+seed+' budget',.75*c['candidates']-c['matched']==wanted[4])
    check('D39 '+seed+' training floor',r['precision_floor']==.8)
    numbers['D39'][seed]={'original':o,'rule':r}
shares=[m['attribution']['original']['shares']['in_unmatched_gt_mask'] for m in d['models'].values()]
check('unmatched in-mask range',round(min(shares)*100,1)==59.7 and round(max(shares)*100,1)==68.3)
for seed,orig,new in [('19',14,594),('1',15,472)]:
    a=d['models']['P22_M_s'+seed]['attribution']
    check('all-layer duplicate original '+seed,a['original']['counts']['in_matched_gt_mask']==orig)
    check('all-layer duplicate replacement '+seed,a['calibrated']['counts']['in_matched_gt_mask']==new)
for seed in ['19','1']:
    c=d['models']['P15_J_s'+seed]['calibration']['development']
    check('development high-bin reliability '+seed,round(c['top_quality_bin']['matched_r3_rate']*100,2)==87.34)
p=json.loads(source('docs/report/stage_report_10/p40_analysis.json').read_text())
for seed,expected in [('19',(-480,202,-2)),('1',(-347,260,6))]:
    delta=p['pairs'][seed]['delta'];check('P40 counts '+seed,tuple(delta[k] for k in ['matched','extra','dead_hit'])==expected)
    rows=p['pairs'][seed]['dead_images'];check('P40 Dead support '+seed,len(rows)==11 and sum(x['dead_total'] for x in rows)==145)
    check('P40 Dead sum '+seed,sum(x['delta'] for x in rows)==expected[2]);numbers['P40'][seed]=delta
q=source('docs/report/stage_report_6/stage_report_6_en.tex').read_text()
check('E7 exact counts',all(x in q for x in ['212 targets','104 remained','84. Seed 1 gave 227, 119, and 97']))
numbers['E7']={'seed19':[212,104,84],'seed1':[227,119,97],'denominator':331,'images':16}
mask=source('docs/report/stage_report_3/stage_report_3.tex').read_text()
for tok in ['.49760','.66530','.17255','.49828','.66529','.17954','+.00068','-.000009','+.00699']:
    check('matched scale source '+tok,tok in mask)
numbers['reference']['EF-P2']={'baseline':[.49760,.66530,.17255],'method':[.49828,.66529,.17954]}
code=source('scripts/proposal_p3_utils.py').read_text()
check('center target sigma1 window7','d=np.arange(-3,4)' in code and 'kernel=np.exp(-(x*x+y*y)/2)' in code)
check('center loss weights','(1-p).square()*(target==1)' in code and '(1-target).pow(4)*(target<1)' in code)
check('max-cardinality center matching','dist<=9' in code and 'linear_sum_assignment(cost)' in code)
check('target concentration80percent',(60+56)/145==.8)
check('point success net objects',math.ceil(.05*145)==8)
check('mask success net objects',math.ceil(.03*741)==23)
for f in ['midterm_en.tex','midterm_zh.tex','reader_zh.tex']:
    text=(delivery/f).read_text()
    check(f+' four members',all(n in text for n in ['Zhiyu Song','Yuchen Ai','Xinhao Jin','Zheng Jian']))
    check(f+' noTA names','Teaching Assistant' not in text)
fig=json.loads((delivery/'figures/figure_numbers.json').read_text())
for r in fig['D39']:
    seed=r['seed'];rr=numbers['D39'][seed]['rule']
    check('figure D39 gained '+seed,r['gained']==rr['gained'] and r['gained_dead']==rr['gained_dead'] and r['lost']==0)
    check('figure D39 precision '+seed,math.isclose(r['combined_precision'],rr['rates']['precision']*100,abs_tol=1e-10))
(delivery/'number_sources.json').write_text(json.dumps({'source_snapshot':'b1a183544c6dcb241efd36b1fdecaa5337baa351','sources':sources,'selected_numbers':numbers},ensure_ascii=False,indent=2),encoding='utf-8')
(delivery/'qa/NUMERICAL_CHECKS.json').write_text(json.dumps({'passed':len(checks),'failed':0,'scope':'Selected counts/precision/targets/source definitions for the report; no model or training rerun','checks':checks},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'checks':len(checks),'passed':len(checks),'sources':len(sources)}))
