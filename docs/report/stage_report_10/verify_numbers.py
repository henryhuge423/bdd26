"""Check report values against preserved analyses and completed P34 evidence."""
from pathlib import Path
import json,math,re,runpy
root=Path(__file__).resolve().parent
runpy.run_path(str(root/'verify_previous_numbers.py'),run_name='__main__')
P=json.loads((root/'p40_analysis.json').read_text());D=json.loads((root/'d39_analysis.json').read_text());checks=0
def check(value):
 global checks
 assert value
 checks+=1
for tag,x in P['runs'].items():
 for role in ['training','development']:
  a=x[role]
  check(a['extra']==a['candidates']-a['matched'])
  for key,num,den in [('precision','matched','candidates'),('recall','matched','total'),('dead_recall','dead_hit','dead_total')]:check(math.isclose(a[key],a[num]/a[den],abs_tol=1e-14))
 check(x['exposure']['20']['updates']==14070)
 check(x['exposure']['0']['updates']==(6700 if tag.startswith('G') else 14070))
for tag,x in D['models'].items():
 for name,r in x['primary_rules'].items():
  check(math.isclose(r['rates']['precision'],r['counts']['matched']/r['counts']['candidates'],abs_tol=1e-14))
  check(math.isclose(r['remaining_matches_to75'],.75*r['counts']['candidates']-r['counts']['matched'],abs_tol=1e-14))
  check(r['lost']==0 and r['lost_dead']==0)
  check(r['added']==r['counts']['candidates']-x['original']['candidates'])
 for name,a in x['attribution'].items():check(sum(a['counts'].values())==a['extra_total'])
 for name,a in x['calibration'].items():check(0<=a['quality_auc']<=1)
check(P['pairs']['19']['delta']['matched']==-480);check(P['pairs']['1']['delta']['matched']==-347)
for tag,target in [('P15_J_s19',375),('P15_J_s1',649.75)]:check(D['models'][tag]['primary_rules']['marginal_7f_pf80']['remaining_matches_to75']==target)
trajectory=json.loads((root/'trajectory_summary.json').read_text())
check(trajectory['False']['first_head_state_divergence']==8)
check(trajectory['True']['first_head_state_divergence'] is None)
check(trajectory['True']['losses_A']==trajectory['True']['losses_B'])
for lang in ['en','zh']:
 text=(root/f'research_update_{lang}.tex').read_text()
 for name in ['P15','P22','D32','D33','P34','P35','P36','D37','P38']:check(name in text)
 for vals in [[.6198367346938776,.6137142857142858],[.5806530612244898,.5853877551020408]]:
  for i,val in enumerate(vals):check(f'({i},{100*val:.6f})' in text)
 t=(root/f'figs/p34_movement_{lang}.tex').read_text()
 for val in ['(3,142.00000000)','(3,166.00000000)']:check(val in t)
for stem in ['research_update_en','research_update_zh','reader_zh']:
 log=(root/f'{stem}.log').read_text(errors='replace')
 check('Overfull' not in log);check('Missing character' not in log)
old=json.loads((root/'previous_number_checks.json').read_text())
result={'earlier_cross_artifact_checks':old['checks'],'current_checks':checks,'total':old['checks']+checks,'status':'PASS'}
(root/'verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)
