"""Analyze frozen P40/D39 results using counts and saved object identities only."""
import json, math, statistics, hashlib, zipfile
from pathlib import Path
from collections import defaultdict
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--p40-root',type=Path,required=True)
parser.add_argument('--d39-root',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
P40=args.p40_root;D39=args.d39_root;O=args.out
O.mkdir(parents=True,exist_ok=False)
def read(p):return json.loads(p.read_text())
def aggregate(rows):
 c={k:sum(r[k] for r in rows) for k in ['matched','total','candidates','dead_hit','dead_total']}
 c.update(recall=c['matched']/c['total'],precision=c['matched']/c['candidates'],dead_recall=c['dead_hit']/c['dead_total'] if c['dead_total'] else None)
 c['extra']=c['candidates']-c['matched'];return c
def compare_coordinates(a,b):
 assert a['gt']==b['gt'] and a['image']==b['image']
 ha={p[0] for p in a['unique_pairs']};hb={p[0] for p in b['unique_pairs']}
 def case(j):
  g=a['gt'][j];xy=g[1]
  return dict(object_index=j,cls=g[0],center_yx=xy,interior=g[2],area=g[3],nearest_C=min((math.dist(xy,p) for p in a['points']),default=None),nearest_G=min((math.dist(xy,p) for p in b['points']),default=None))
 return dict(image=a['image'],tissue=a['tissue'],C=a['score'],G=b['score'],gained=[case(j) for j in sorted(hb-ha)],lost=[case(j) for j in sorted(ha-hb)],missed_both=[case(j) for j in sorted(set(range(len(a['gt'])))-ha-hb)])
p40={'runs':{},'pairs':{},'scope':'Frozen reused fold1 development, 522 images; 11 interior-Dead-positive images/145 objects. Last epoch130; score .5; radius3.'}
for tag in ['C_s19','G_s19','C_s1','G_s1']:
 p=P40/tag;dev=read(p/'evaluation.json');fit=read(p/'fit.json');logs=[json.loads(l) for l in (p/'loss.jsonl').read_text().splitlines()]
 assert len(logs)==130 and [x['epoch'] for x in logs]==list(range(1,131))
 assert len(dev)==522 and len(fit)==2134
 for x in logs:
  epoch=x['epoch'];expected=[] if epoch<=25 else list(range(24)) if tag.startswith('C') or epoch>=81 else list(range(20,24)) if epoch<=50 else list(range(12,24))
  assert x['active_blocks']==expected and x['optimizer_steps']==134 and sum(x['batch_lengths'])==2134
 tissue=defaultdict(list)
 for x in dev:tissue[x['tissue']].append(x)
 exposure={}
 for block in [0,12,20]:
  active=[x for x in logs if block in x['active_blocks']]
  exposure[str(block)]={'epochs':len(active),'updates':sum(x['optimizer_steps'] for x in active),'lr_sum':sum(x['encoder_lr']*x['optimizer_steps'] for x in active),'activation_lr':active[0]['encoder_lr']}
 p40['runs'][tag]=dict(development=aggregate(dev),training=aggregate(fit),training_seconds=sum(x['training_seconds'] for x in logs),last_loss=logs[-1]['train_loss'],exposure=exposure,tissues={k:aggregate(v) for k,v in tissue.items()},status=read(p/'status.json'),complete=read(p/'complete.json'))
for seed in [19,1]:
 a=P40/f'C_s{seed}';b=P40/f'G_s{seed}'
 la=[json.loads(x) for x in (a/'loss.jsonl').read_text().splitlines()];lb=[json.loads(x) for x in (b/'loss.jsonl').read_text().splitlines()]
 warmup_differences=[x['train_loss']-y['train_loss'] for x,y in zip(la[:25],lb[:25])]
 ar={x['image']:x for x in read(a/'evaluation.json')};br={x['image']:x for x in read(b/'evaluation.json')};assert ar.keys()==br.keys()
 images=[]
 for i,x in ar.items():
  y=br[i];assert x['total']==y['total'] and x['dead_total']==y['dead_total'] and x['tissue']==y['tissue']
  if x['dead_total']:images.append(dict(image=i,tissue=x['tissue'],dead_total=x['dead_total'],C=x['dead_hit'],G=y['dead_hit'],delta=y['dead_hit']-x['dead_hit']))
 ac={x['image']:x for x in read(a/'point_examples_audit/coordinates.json')['records']};bc={x['image']:x for x in read(b/'point_examples_audit/coordinates.json')['records']};assert ac.keys()==bc.keys()
 changes=[compare_coordinates(ac[i],bc[i]) for i in ac]
 C=p40['runs'][f'C_s{seed}'];G=p40['runs'][f'G_s{seed}'];d={k:G['development'][k]-C['development'][k] for k in ['matched','candidates','extra','dead_hit','recall','precision','dead_recall']}
 tissue_d={t:{k:G['tissues'][t][k]-C['tissues'][t][k] for k in ['matched','extra','dead_hit','recall','precision']} for t in C['tissues']}
 p40['pairs'][str(seed)]=dict(delta=d,dead_images=images,fixed_examples=changes,tissue_delta=tissue_d,training_time_ratio=G['training_seconds']/C['training_seconds'],early_block_lr_exposure_ratio=G['exposure']['0']['lr_sum']/C['exposure']['0']['lr_sum'],warmup_loss_max_abs_difference=max(map(abs,warmup_differences)),warmup_loss_differences=warmup_differences)
d39=read(D39/'D39_RESULTS.json');summary={'models':{},'decisions_pass':{k:v['pass'] for k,v in d39['decisions'].items()},'scope':'Eight frozen detectors; 120 calibration/120 selection/522 development; no new detector forward passes.'}
for name,x in d39['detectors'].items():
 rules=x['part3_preserve_then_supplement']['4.0']['frozen_rules']
 orig=aggregate(read(D39/name/'development_original.json'))
 rule_summary={}
 for tag,r in rules.items():
  c=r['counts'];a=r['added_points'];t=c['matched']-orig['matched']
  assert c['candidates']==orig['candidates']+a and t==r['gained_vs_original']-r['lost_vs_original']
  rule_summary[tag]=dict(counts=c,rates=r['rates'],added=a,gained=r['gained_vs_original'],lost=r['lost_vs_original'],gained_dead=r['gained_dead_vs_original'],lost_dead=r['lost_dead_vs_original'],incremental_precision=t/a if a else None,precision_floor=r['rule']['precision_floor'],selection_precision=r['rule']['precision'],precision_budget_75=t-.75*a,required_budget_75=.75*orig['candidates']-orig['matched'],remaining_matches_to75=.75*c['candidates']-c['matched'])
 calibration={}
 for role,c in x['part2_calibration_transfer'].items():
  calibration[role]={'groups':c['groups'],'match_rate':c['overall_matched_r3_rate'],'mask_rate':c['overall_in_any_mask_rate'],'quality_auc':c['ranking']['quality']['roc_auc_r3'],'quality_AP':c['ranking']['quality']['ap_r3'],'top_quality_bin':c['by_quality'][-1]}
 summary['models'][name]=dict(original=orig,attribution=x['part1_extra_attribution'],calibration=calibration,primary_rules=rule_summary,pool=x['part3_preserve_then_supplement']['4.0']['dev_supp_pool'],fixed_cases=x['fixed_cases'],radius3_rules={k:{'rates':v['rates'],'gained':v['gained_vs_original'],'lost':v['lost_vs_original']} for k,v in x['part3_preserve_then_supplement']['3.0']['frozen_rules'].items()})
(O/'p40_analysis.json').write_text(json.dumps(p40,indent=2),encoding='utf8');(O/'d39_analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
for tag,x in p40['runs'].items():print(tag,x['development'],'trainR',round(x['training']['recall'],5),'hours',round(x['training_seconds']/3600,3),'exposure',x['exposure'])
for seed,x in p40['pairs'].items():print('P40 PAIR',seed,x['delta'],'early exposure',x['early_block_lr_exposure_ratio'],'DEAD',x['dead_images'])
for name,x in summary['models'].items():
 print('D39',name,'orig',round(x['original']['precision'],4),'in_missed_mask',round(x['attribution']['original']['shares']['in_unmatched_gt_mask'],3),'qualityAUC',x['calibration']['train_select']['quality_auc'],x['calibration']['development']['quality_auc'])
 for tag in ['support_pf80','marginal_7f_pf80']:
  r=x['primary_rules'][tag];print(tag,'R/P/D',*[round(r['rates'][k],4) for k in ['recall','precision','dead_recall']],'gain/lost',r['gained'],r['lost'],'Dead+',r['gained_dead'],'added',r['added'],'incrementalP',r['incremental_precision'])
print('OUTPUT',O)
