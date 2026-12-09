"""Build bilingual LaTeX reports from verified saved-result analyses."""
from pathlib import Path
import json,shutil,hashlib
from PIL import Image
ROOT=Path(__file__).resolve().parent; E=ROOT/'evidence_2314'
OUT=ROOT.parents[1]/'outputs/review_2026-12-09_analysis/report_2330';OUT.mkdir(exist_ok=False)
F=OUT/'figures';F.mkdir()
P=json.loads((ROOT.parents[1]/'outputs/review_2026-12-09_analysis/analysis_2316/p40_analysis.json').read_text())
D=json.loads((ROOT.parents[1]/'outputs/review_2026-12-09_analysis/analysis_2316/d39_analysis.json').read_text())
for name in ['p40_analysis.json','d39_analysis.json']:
 shutil.copy2(ROOT.parents[1]/'outputs/review_2026-12-09_analysis/analysis_2316'/name,OUT/name)
for seed in [19,1]:
 for arm in ['C','G']:
  for i in [776,1025,1037]:
   src=E/'p40'/f'{arm}_s{seed}'/'point_examples_audit'/f'development_final130_{i:04d}.png'
   # The fourth panel is the untouched native image with matched/missed/extra marks.
   im=Image.open(src);im.crop((768,42,1024,298)).save(F/f'p40_{arm}_{seed}_{i}.png')
src=Image.open(E/'d39/results/P15_J_s19/figures/P15_J_s19_1482.png')
for j,label in enumerate(['original','replacement','support','marginal']):
 left=28+(j%2)*676;top=170+(j//2)*760
 src.crop((left+15*2.5,top+50*2.5,left+95*2.5,top+115*2.5)).save(F/f'colon10_{label}.png')
src=Image.open(E/'d39/results/P22_M_s19/figures/P22_M_s19_1037.png')
for j,label in enumerate(['original','replacement','support','marginal']):
 left=28+(j%2)*676;top=170+(j//2)*760
 src.crop((left+100*2.5,top+197*2.5,left+151*2.5,top+247*2.5)).save(F/f'lung78_{label}.png')
def esc(s):
 s=str(s)
 for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(a,b)
 return s
def para(s):return esc(s)+'\n\n'
def table(headers,rows):
 n=len(headers);return '\\begin{center}\\small\\begin{tabular}{'+'l'*n+'}\\toprule\n'+' & '.join(map(esc,headers))+r'\\\midrule'+'\n'+'\n'.join(' & '.join(map(esc,row))+r'\\' for row in rows)+'\n\\bottomrule\\end{tabular}\\end{center}\n'
def title(s):return r'\section*{'+esc(s)+'}\n'
def fig(name,width='.48'):
 return r'\includegraphics[width='+width+r'\linewidth]{figures/'+name+'.png}\n'
def twopics(a,b,labels):
 if a.startswith('p40_'):
  _,arm,seed,i=a.split('_');tissue={'776':'Colon','1025':'Lung','1037':'Lung'}[i]
  chinese=any('\u4e00'<=c<='\u9fff' for c in labels)
  labels=f'图像{i}（'+('结肠' if tissue=='Colon' else '肺组织')+f'）：一次／逐步解冻，种子{seed}' if chinese else f'Image {i} ({tissue}): C/G, seed {seed}'
 return '\\begin{center}\n'+fig(a)+r'\hfill'+fig(b)+r'\\'+esc(labels)+'\n\\end{center}\n'
def plot(series,ylabel,ymin=None,ymax=None):
 opts='width=.94\\linewidth,height=7cm,xlabel={Epoch},ylabel={'+esc(ylabel)+'},legend style={at={(.5,-.25)},anchor=north,legend columns=2},grid=major'
 if ymin is not None:opts+=',ymin='+str(ymin)
 if ymax is not None:opts+=',ymax='+str(ymax)
 out='\\begin{center}\\begin{tikzpicture}\\begin{axis}['+opts+']\n'
 for name,points,color in series:
  out+='\\addplot[color='+color+',thick] coordinates {'+' '.join(f'({x},{y:.7g})' for x,y in points)+'};\\addlegendentry{'+esc(name)+'}\n'
 return out+'\\end{axis}\\end{tikzpicture}\\end{center}\n'
def preamble(chinese):
 return r'''\documentclass[14pt,a4paper]{extarticle}
\usepackage[margin=18mm]{geometry}
\usepackage{fontspec}
\setmainfont{TeX Gyre Pagella}
'''+(r'\usepackage{xeCJK}\setCJKmainfont{Microsoft YaHei}'+'\n' if chinese else '')+r'''
\usepackage{graphicx,booktabs,amsmath,xcolor,pgfplots,hyperref}
\pgfplotsset{compat=1.18}
\hypersetup{colorlinks=true,urlcolor=blue}
\setlength{\parindent}{0pt}\setlength{\parskip}{7pt}
\emergencystretch=3em
\begin{document}
'''
def pct(x):return f'{100*x:.2f}'
def pages(chinese):
 def text(en,zh):return para(zh if chinese else en)
 def heading(en,zh):return title(zh if chinese else en)
 out=[]
 s=heading('Research update: optimization, localization and candidate utility','研究进展：优化日程、中心定位与新增点收益')
 s+=text('December 9, 2026. This report selects the most informative earlier experiments and completes the P40 and D39 analyses. The principal result is a sharper separation of three problems: detecting a nucleus, placing its center within three pixels, and deciding whether an additional candidate improves the existing prediction set.','2026年12月9日。本报告选择此前最有研究价值的对照，并补齐逐步解冻实验及额外点诊断的结果分析。核心进展是把三个问题进一步分开：图像中是否有核、预测中心是否落在标注中心三像素以内，以及一个新增候选能否改善现有预测集合。')
 s+=text('P40 completed four independent 130-epoch runs. Progressive unfreezing lost 480/347 total matches and increased unmatched points by 202/260. Interior Dead matches changed by -2/+6. D39 completed on the CPU allocation, with eight detectors, eight fixed figures and 100 preserved files verified. Its preservation-plus-addition rules lost zero previously matched nuclei, while the added candidates still reduced precision.','逐步解冻的四组独立训练均完成130轮。相对一次解冻，逐步解冻减少480／347个总体匹配，增加202／260个未匹配点；内部死亡核匹配变化为−2／+6。额外点诊断在CPU额度完成，八个检测器、八张固定图及100个保存文件已核验。保留原预测再补点的规则保住了全部已有匹配，但新增候选仍降低精度。')
 s+=text('The frozen point-development scope is fold 1: 2,134 training and 522 development images; 12,250 development nuclei, including 145 interior Dead nuclei in 11 images. Dead includes apoptotic and necrotic nuclei. One-to-one matching uses a three-pixel radius; the P40 decoder threshold is 0.5. All formal outputs use the final epoch-130 model.','固定的点检测开发范围是fold 1：2134张训练图像与522张开发评估图像；评估集共12250个核，其中145个不接触边缘的死亡核分布在11张图像。死亡核包括凋亡与坏死核。唯一匹配要求预测点位于标注中心三像素以内；逐步解冻实验的分数阈值为0.5，正式结果均来自第130轮最后模型。')
 s+=text('The original decision requires both seeds, Dead recall at least 0.60, a gain at least 0.05 with a positive lower bootstrap bound, precision at least 0.75, and recall/precision deterioration no greater than 0.02. P40 and all D39 paired decisions are false. The following analyses retain those rules.','原始判定要求两个种子均满足：死亡核召回至少0.60、提升至少0.05且成对重采样区间下界为正、精度至少0.75，以及总体召回和精度下降均不超过0.02。逐步解冻与全部额外点诊断成对判定均为false。以下分析保持原规则。');out.append(s)
 s=heading('Earlier experiments form the control chain','此前实验构成的对照链')
 rows=[['P15','Translation during training','Dead -28/-13 at threshold .5'],['P22','All 24 vs last 12 blocks','Dead +18/+20; precision 72.84/73.36%'],['P34','Frozen detector + offset readout','Gains 158-172; losses 158-182 (first 3)'],['P35','Sixteen patch-grid alignments','11-14% never; 51-61% some alignments'],['P36','Training-selected low-score rules','Translation Dead 101/99 vs 44/44'],['P38','Six-feature candidate quality','Removes 676/377 extra vs support']]
 if chinese:rows=[['P15','训练时随机平移','阈值0.5下死亡核−28／−13'],['P22','全24层对照后12层','死亡核+18／+20；精度72.84／73.36%'],['P34','冻结检测器加偏移读出','前三组新增158–172；丢失158–182'],['P35','16种图像与分块网格对齐','11%–14%始终未匹配'],['P36','在训练图像选择低分数规则','平移模型死亡核101／99对照44／44'],['P38','六特征候选质量评分','比支持数筛选少676／377个额外点']]
 s+=table(['Experiment','Intervention','Observation'] if not chinese else ['实验','改变','观察'],rows)
 s+=text('P15 asked whether training with random translations would reduce dependence on the 16-pixel token grid. It retained the original 256-pixel input and detection head. At the original 0.5 threshold, interior Dead matches fell by 28/13. Later low-score analysis found a different pattern: the translated detector produced useful weak candidates. This makes it an informative control for representation stability versus score calibration.','随机平移训练实验检验模型是否依赖16像素分块网格，保持原256像素输入和检测头。固定0.5阈值下，内部死亡核匹配减少28／13个；后续低分数分析却发现该模型产生了可用的弱候选。因此，这一对照有助于分开表示稳定性与分数校准。')
 s+=text('P22 varied encoder adaptation depth alone: all 24 blocks versus the final 12, with the original learning rate. It added 18/20 interior Dead matches and 738/753 total matches, while removing 250/211 unmatched points. This consistent paired signal motivated the optimization study, but its absolute Dead recall and precision remained below the fixed requirements. P40 adds a fresh shared-head-warmup comparison rather than treating P22 as an identical control.','全层适配实验只改变编码器可训练层数，在原学习率下比较24层与后12层。内部死亡核增加18／20个，总体匹配增加738／753个，未匹配点减少250／211个。这一稳定成对信号推动优化日程研究，但绝对死亡核召回与精度仍低于固定要求。逐步解冻采用新的共同预测头预热对照，与原全层实验的控制条件分别说明。')
 s+=text('P34 kept the P22 detectors frozen and fitted a 73,986-parameter offset readout. Training localization reached 99.4-99.8% within three pixels, while development localization was 71-81%. Moving points gained and lost similar numbers of matches. The completed seed-1 recovery confirms that a strong training readout alone does not guarantee better retained development points.','偏移读出实验冻结全层实验检测器，只训练73986参数的位置读出。训练图像中99.4%–99.8%的中心位于三像素以内，开发评估图像为71%–81%。移动预测点后，新增与丢失匹配数量相近。已完成的种子1补齐评估确认，训练位置读出准确，仍不能保证开发图像的保留点改善。')
 s+=text('P35 applied sixteen fixed alignments to the same frozen model. Interior training nuclei were matched at 97.4-99.2% in their trained alignment but only 67.1-72.6% at the other fifteen; development values were 61-68% in both conditions. This directly measures alignment sensitivity. Averaging score maps at threshold 0.5 suppressed many peaks, leading P36 to select score and point-group rules on translated training images.','16对齐实验对同一冻结模型使用固定平移。训练图像内部核在训练对齐方式下匹配97.4%–99.2%，其他15种方式下为67.1%–72.6%；评估图像两者均为61%–68%。这一对照直接测量对齐敏感性。0.5阈值下平均分数图压低许多峰，因而后续实验在平移训练图像上选择分数与候选点组规则。')
 s+=text('P36 selected a 0.2 threshold and consensus rules using training images before development evaluation. Translation-trained detectors then matched 101/99 interior Dead nuclei versus 44/44 at 0.5, with precision 66.04/66.50%. The increased recall identifies usable weak responses; its precision cost motivates candidate discrimination. D37 subsequently replayed the same decoders to separate alignment-sensitive and low-score misses.','多对齐候选实验在开发评估之前，用训练图像选择0.2分数阈值与一致性规则。平移训练模型随后匹配101／99个内部死亡核，对照0.5阈值为44／44；精度为66.04%／66.50%。召回提升确认了可用弱响应，精度代价则要求进一步辨别候选。后续逐对象诊断重放相同解码，分开对齐敏感与低分数漏检。')
 s+=text('P38 fitted six-feature candidate quality on 120 training images and selected rules on a separate 120. Quality filtering reduced unmatched points by 676/377 relative to support filtering in translation-trained detectors, improving precision to 71.99/70.17%. Replacing predictions could still remove valid original matches, and all-layer quality filtering added extra points. D39 directly tests retention and marginal utility while attributing extra points to native masks.','候选质量实验在120张训练图像上学习六特征评分，在另120张上选择规则。平移模型比支持数筛选减少676／377个未匹配点，精度改善至71.99%／70.17%。替换预测仍可能删除有效原匹配，全层模型的质量筛选还增加额外点。最新诊断据此直接检验保留策略与新增收益，并追踪额外点在原始掩膜中的位置。')
 s+=text('D32 found that development matches were displaced from annotated centers by a median 1.41 pixels, versus 0 in the selected training images. The loss calculation predicted that position uncertainty can depress an exact-center peak. These two observations motivated offset and alignment controls, but neither identifies a complete causal mechanism.','中间分数图诊断发现，开发评估图像中匹配点与标注中心的距离中位数为1.41像素，所选训练图像中为0。基于损失定义的计算提示，位置不确定性会压低精确中心处的分数。这些观察推动了偏移读出和对齐对照，但尚未形成完整的因果解释。')
 s+=text('P34 all-layer seed 1 has since been fully evaluated: original 7,933 matches and 84 interior Dead, versus moved-and-merged 7,909 matches and 83 Dead; 142 gained and 166 lost. This supersedes the earlier pending status. P35/P36 show that alignment and score selection materially change the retained point set. P38 improves candidate ranking, but leaves the rare-class precision trade-off unresolved.','偏移读出实验的全层种子1已补齐完整评估：原始匹配7933个、内部死亡核84个；移动并合并后为7909个与83个，新增142个、丢失166个。此前待完成状态由此更新。多对齐实验表明，对齐方式与分数选择显著改变预测点集合；候选质量评分改善排序，但死亡核召回与精度的权衡仍待解决。');out.append(s)
 s=heading('P40: completed paired results','逐步解冻：完整成对结果')
 s+=text('C denotes one-step all-layer unfreezing; G denotes progressive unfreezing. Seeds are 19 and 1.','C表示一次解冻全部层，G表示逐步解冻；随机种子为19与1。')
 rows=[]
 for tag,x in P['runs'].items():
  d=x['development'];rows.append([tag.replace('_',' '),f"{d['matched']}",f"{d['extra']}",pct(d['recall']),pct(d['precision']),f"{d['dead_hit']}/145",pct(x['training']['recall'])])
 s+=table(['Run','Match','Extra','Recall %','Prec. %','Dead','Train %'] if not chinese else ['方案','匹配','额外点','召回%','精度%','死亡核','训练%'],rows)
 s+=text('Both progressive runs have lower training recall (94.00/94.42% versus 98.31/98.49%) and lower development recall. The observed deficit is therefore broader than a training-to-development gap. It is consistent with less effective adaptation in this schedule; a claim that staging prevents overfitting is not supported by these endpoints.','两个逐步方案的训练召回也较低：94.00%／94.42%，一次解冻为98.31%／98.49%。开发评估召回同步下降。观察到的差距因此不限于训练与评估之间的迁移；当前日程下适配不足与这些结果相容，“逐步解冻抑制过拟合”的解释尚无端点支持。')
 s+=text('The total matched count falls in all 19 tissues for seed 19; in seed 1 it falls in 17 tissues, is equal in Ovarian tissue and increases by two in Kidney. Breast and Colon account for 244/189 of the lost matches. These are descriptive counts, not separately selected tissue endpoints.','种子19在全部19种组织中总体匹配均下降；种子1在17种组织下降，卵巢组织持平，肾组织增加2个。乳腺与结肠合计贡献244／189个匹配下降。这些是描述性计数，不是另行选择的组织判定端点。')
 rows=[[str(i['image']),i['tissue'],str(i['dead_total']),str(i['delta'])] for i in P['pairs']['1']['dead_images']]
 s+=table(['Image','Tissue','Dead support','Seed1 change'] if not chinese else ['图像','组织','死亡核数','种子1变化'],rows)
 s+=text('Seed 1 adds ten Dead matches in the two Colon images and loses four elsewhere, giving a net gain of six. Seed 19 gains four in Cervix 1756 but loses four in Esophagus 2076. The small number of positive images limits how broadly these rare-class patterns can be generalized.','种子1在两张结肠图像共增加10个死亡核匹配，在其余图像净减少4个，总体增加6个。种子19在宫颈1756增加4个，在食管2076减少4个。阳性图像数量有限，死亡核的组织模式需要在新数据上确认。');out.append(s)
 s=heading('The schedule changes the amount and timing of adaptation','解冻日程同时改变适配时长与学习率')
 s+=table(['Blocks','C epochs/steps','G epochs/steps','G/C LR sum'] if not chinese else ['层','一次解冻轮数／更新','逐步轮数／更新','学习率累积比'],[['0-11','105 / 14070','50 / 6700','21.25%'],['12-19','105 / 14070','80 / 10720','56.25%'],['20-23','105 / 14070','105 / 14070','100%']])
 s+=text('The early twelve blocks are first activated at epoch 81, when their learning rate is 3.84e-6; the one-step control begins at epoch 26 with 9.19e-6. Under the unchanged global cosine schedule, the sum of early-block learning rates over updates is only 21.25% of the control. This sum describes exposure, not actual parameter movement or a causal attribution.','前12层在第81轮才激活，此时学习率为3.84e−6；一次解冻在第26轮激活，学习率为9.19e−6。在相同的全局余弦日程下，逐步方案前层的逐更新学习率累积仅为对照的21.25%。这个量描述更新机会，不等同于实际参数移动量，也不能单独构成因果归因。')
 series=[]
 for arm,color in [('C','blue'),('G','orange')]:
  logs=[json.loads(x) for x in (E/'p40'/f'{arm}_s19'/'loss.jsonl').read_text().splitlines()]
  series.append((arm,[(x['epoch'],x['train_loss']) for x in logs],color))
 s+=plot(series,'Training loss' if not chinese else '训练损失',0,3.2)
 s+=text('Training-only elapsed time was 1.11/1.34 hours for C/G seed 19 and 1.33/1.49 for seed 1. Shared load, checkpoint time and evaluation time differ; these observations do not isolate an intrinsic speed advantage.','纯训练时长：种子19的一次／逐步解冻为1.11／1.34小时，种子1为1.33／1.49小时。共享负载、保存与评估时间各有差异，这组观测尚未隔离算法本身的速度优势。');out.append(s)
 s=heading('Colon 776: gains and losses within one fixed image','结肠776：同一固定图像中的新增与丢失')
 s+=twopics('p40_C_19_776','p40_G_19_776','C seed19 (left); G seed19 (right)' if not chinese else '左：一次解冻种子19；右：逐步解冻种子19')
 s+=text('The panels retain the original annotations: green means matched, red missed and orange an unmatched prediction. All coordinates below are (row, column) in native 256-pixel images.','保留原图中的标记：绿色为匹配，红色为漏检，橙色为未匹配预测点。以下坐标均按原始256像素图像的（行，列）表示。')
 s+=table(['Object','Center','C distance','G distance','Outcome'] if not chinese else ['对象','中心','一次距离','逐步距离','变化'],[['9, Dead','(205,201)','37.01','2.00','Gained'],['11, Dead','(230,19)','64.40','1.41','Gained'],['10, Dead','(231,172)','3.00','40.46','Lost'],['3, Inflammatory','(99,144)','2.24','3.61','Lost']])
 s+=text('The two gained Dead nuclei have no nearby original point under C; G adds a point near each center. Object 10 loses a nearby point entirely, whereas inflammatory object 3 crosses the three-pixel matching boundary. Thus this image includes both response changes and localization changes. Saved point coordinates establish these outcomes; score-map differences were not saved for this experiment.','两个新增死亡核在一次解冻方案中附近没有预测点，逐步方案在中心附近给出点。对象10原有近点消失；炎症核对象3则越过三像素匹配边界。这张图像同时包含预测响应和位置变化。保存的坐标支持这些观察；本实验尚未保存分数图差异。')
 s+=twopics('p40_C_1_776','p40_G_1_776','Colon 776, C/G seed1' if not chinese else '一次／逐步解冻，种子1（图像编号见本节）')
 s+=text('Seed 1 changes this image from zero to four matched interior Dead nuclei. The individual outcomes across seeds differ, which explains why a single attractive image is insufficient for the overall schedule conclusion.','种子1在这张图像的内部死亡核匹配由0增加到4。两个种子的具体对象变化不同，整体日程结论需要结合全部图像与种子。');out.append(s)
 s=heading('Lung 1037: distinguish a displaced point from an absent point','肺组织1037：位置偏移与附近没有预测点')
 s+=twopics('p40_C_19_1037','p40_G_19_1037','Colon 776, C/G seed19' if not chinese else '一次／逐步解冻，种子1（图像编号见本节）9')
 s+=table(['Object','Center','C distance','G distance'] if not chinese else ['对象','中心','一次距离','逐步距离'],[['79, Dead','(244,221)','12.08','2.83'],['63, Dead','(67,158)','1.00','19.80'],['71, Dead','(170,23)','1.41','21.02'],['35, Connective','(24,196)','3.00','4.00']])
 s+=text('Dead object 79 is gained; objects 63 and 71 are lost with the nearest retained point almost twenty pixels away. Connective object 35 instead remains close but falls outside the fixed radius. These measured distances support different follow-up questions for score formation and localization. They do not establish a morphology-based cause.','死亡核79新增匹配；63与71丢失，最近保留点距离已接近20像素。结缔组织核对象35仍有近点，但超过固定半径。这些实测距离提示，预测分数形成与中心定位应分别诊断；具体形态原因仍需额外证据。')
 s+=twopics('p40_C_1_1037','p40_G_1_1037','Lung 1037, C/G seed1' if not chinese else '一次／逐步解冻，种子1（图像编号见本节）')
 s+=text('Seed 1 has the same total of twelve matched interior Dead nuclei under both arms, yet the full image loses matches from other classes. Counts by class and object identity therefore complement the aggregate Dead endpoint.','种子1两个方案的内部死亡核匹配均为12个，但整张图像的其他类别匹配仍有丢失。按类别和具体对象追踪能够补充单一死亡核端点。');out.append(s)
 s=heading('D39: extra predictions occupy several different locations','额外点诊断：未匹配预测点的位置分解')
 s+=text('D39 replays preserved P36 point records. Earlier P22 results use their original saved evaluations; these distinct numerical sources retain separate provenance.','额外点诊断重放保存的多对齐实验点记录；此前全层实验表使用其原始保存评估。这两套数值来源分别保留出处。')
 rows=[]
 for name in ['P22_M_s19','P22_M_s1','P15_J_s19','P15_J_s1']:
  x=D['models'][name]['attribution']['original'];c=x['counts'];rows.append([name.replace('_',' '),str(x['extra_total']),str(c['in_unmatched_gt_mask']),str(c['in_matched_gt_mask']),str(c['outside_mask_near_unmatched']+c['outside_mask_background'])])
 s+=table(['Model','Extra','Unmatched mask','Matched mask','Outside'] if not chinese else ['模型','额外点','未匹配核内','已匹配核内','标注外'],rows)
 s+=text('Across all eight original detectors, 59.7-68.3% of unmatched predictions lie in an annotated nucleus mask with no uniquely matched point. They are nuclear-region responses that fail the three-pixel center criterion. Outside-mask predictions are outside the annotation coverage; without independent annotation, their biological identity remains unresolved.','八个原始检测器的未匹配预测中，59.7%–68.3%落在没有唯一匹配点的标注核掩膜内。这些是核区域响应，但未达到三像素中心匹配条件。标注外预测位于已有标注覆盖范围之外；其生物学身份仍需要独立标注确认。')
 s+=text('Replacing the all-layer model predictions with P38-quality-selected groups increases duplicates: 594/472 extra points lie inside already matched masks, versus 14/15 in the original outputs. This counts a measurable duplication mechanism rather than treating all extra points as background.','全层模型以质量筛选候选替换原预测后，已匹配核内的重复点增加：594／472个，对照原预测为14／15个。这是可量化的重复预测现象，应与标注外响应分别处理。')
 s+=text('The mask attribution uses GT only for diagnosis. No mask-based filter is applied at inference. The analysis preserves original center definitions, one-to-one matching and all eight detector identities.','掩膜归属仅使用真实标注进行诊断；推理时没有应用标注掩膜筛选。分析保持原中心定义、唯一匹配规则和八个检测器的身份。');out.append(s)
 s=heading('Ranking quality persists while reliability changes','排序能力保留，但分数可靠性发生变化')
 rows=[]
 for name in ['P22_M_s19','P22_M_s1','P15_J_s19','P15_J_s1']:
  c=D['models'][name]['calibration'];a=c['train_select'];b=c['development'];rows.append([name.replace('_',' '),f"{a['quality_auc']:.3f}",f"{b['quality_auc']:.3f}",pct(a['top_quality_bin']['matched_r3_rate']),pct(b['top_quality_bin']['matched_r3_rate'])])
 s+=table(['Model','Train AUC','Dev AUC','Top train %','Top dev %'] if not chinese else ['模型','训练AUC','评估AUC','最高箱训练%','最高箱评估%'],rows)
 s+=text('AUC measures whether a matched candidate tends to receive a higher score than an unmatched candidate. In the translation-trained detector it remains about 0.886-0.888 on development images. Yet candidates with quality score 0.9-1.0 match at 98.1-98.3% on selection images and only 87.34% on development images; the mean predicted score stays near 0.954 in both.','AUC衡量匹配候选是否通常排在未匹配候选之前。平移训练模型在开发评估图像仍达到约0.886–0.888。但质量分数在0.9–1.0的候选，训练选择图像中匹配率为98.1%–98.3%，评估图像中为87.34%；两边的平均预测分数均约0.954。')
 s+=text('The same high-score development bin lies inside some GT mask at 96.25-96.36%. This separates nuclear presence from precise center matching: many high-score groups occupy nuclei while their representative positions miss the center criterion. AUC alone cannot certify a transferable precision threshold.','同一个高分数箱在评估图像中位于某个标注核掩膜内的比例为96.25%–96.36%。这进一步分开了核的存在与精确中心匹配：不少高分数组位于核内，其代表位置却不满足中心条件。单靠AUC不能保证精度阈值可以迁移。');out.append(s)
 s=heading('Preserving detections succeeds; additions exceed the precision budget','保住已有匹配，但新增点超过精度预算')
 rows=[]
 for name in ['P15_J_s19','P15_J_s1','P22_M_s19','P22_M_s1']:
  r=D['models'][name]['primary_rules']['marginal_7f_pf80'];rows.append([name.replace('_',' '),str(r['added']),str(r['gained']),str(r['lost']),str(r['gained_dead']),pct(r['rates']['precision'])])
 s+=table(['Model','Added','Gained','Lost','Dead+','Precision %'] if not chinese else ['模型','新增点','新增匹配','丢失','死亡核+','精度%'],rows)
 s+=text('The primary seven-feature marginal-utility rule selects a threshold on training images under an 80% combined-precision constraint. Its development precision is 71.60/69.41% for the translation-trained detectors; 53/54 extra interior Dead nuclei are matched and no original match is lost. The new candidates match only 56.64/55.09%. For all-layer detectors, this rule chooses no additions, leaving the original 72.90/73.43% precision.','主分析采用七特征新增收益评分，在训练图像以组合精度至少80%选择阈值。平移模型在开发评估集的精度为71.60%／69.41%，新增内部死亡核匹配53／54个，已有匹配全部保留。但新增候选本身只有56.64%／55.09%形成有效匹配。全层模型的该规则选择不补点，保留原有72.90%／73.43%精度。')
 s+=r'\[\frac{M+t}{N+a}\ge q\quad\Longleftrightarrow\quad t-qa\ge qN-M.\]'+'\n'
 s+=text('Here M/N is the original precision, a the added points, and t the net new matches. At q=0.75, the translation-trained seed-19 detector starts with a surplus of 637.75 matches. Its additions consume 1,012.75 of that budget, leaving a deficit of 375. Seed 1 leaves a deficit of 649.75. This is an algebraic description of the frozen outputs, not a new threshold selection.','其中M／N为原精度，a是新增点数，t是净新增匹配。取q=0.75，平移模型种子19最初有637.75个匹配的余量；新增候选消耗1012.75，最终缺375个。种子1最终缺649.75个。这个等式描述固定结果，没有重新选择阈值。')
 s+=text('Therefore retention fixes deletion, but does not fix addition quality. For a detector already below 75%, retaining everything and appending candidates with less than 75% precision cannot cross that floor. Coordinate improvement or independent rejection evidence must address the remaining deficit.','因此，保留策略解决了删除损失，但尚未解决新增点质量。原精度已低于75%的模型，在全部保留的情况下再加入精度低于75%的候选，无法跨过这条线。剩余差距需要位置改善或独立的拒绝依据。');out.append(s)
 s=heading('Fixed-object checks explain what retention changes','固定对象对照解释保留策略的作用')
 s+=twopics('colon10_original','colon10_replacement','Colon 1482: original / P38 replacement' if not chinese else '结肠1482局部：原预测／质量筛选替换')
 s+=twopics('colon10_support','colon10_marginal','Preserve + support / preserve + marginal utility' if not chinese else '保留并按支持数补点／保留并按新增收益补点')
 s+=text('Colon object 10 is at (81,44). Its nearest original point is 47.71 pixels away. Replacement leaves it missed (15.87 pixels); preservation plus support finds it at 1.69 pixels; the seven-feature marginal rule still misses it. Object 7 at (141,65) is recovered by all three candidate methods, while object 51 at (145,86) remains missed. These outcomes show both retained valid detections and unrecovered candidate utility.','结肠对象10中心为（81，44），原最近点距离47.71像素；替换后仍漏检，距离15.87像素；保留并按支持数补点在1.69像素处找到它，七特征新增收益规则仍漏检。对象7（141，65）被三个候选方法找回，对象51（145，86）始终漏检。这些结果同时展示了可保留的已有检测与尚未恢复的候选价值。')
 s+=twopics('lung78_original','lung78_replacement','Lung 1037 object78: original / replacement' if not chinese else '肺组织1037对象78：原预测／替换')
 s+=text('For the all-layer detector, Lung object 78 at (222,125) has an original point on its annotated center; replacement moves its nearest retained point to 22.72 pixels. Both preserve-and-add rules retain its original match. The images show point-set changes, not a biological diagnosis.','全层检测器中，肺组织对象78中心为（222，125），原预测点位于标注中心；替换方案的最近保留点距离22.72像素。两种保留并补点规则保住了该匹配。图中展示的是预测集合变化，而非生物学诊断。');out.append(s)
 s=heading('What to resolve before another training comparison','下一次训练对照之前需要解决的问题')
 s+=text('Formal P40 losses differ during the common head-only epochs: maximum absolute epoch-loss differences are 0.1731/0.2234. Image shuffling and geometric/photometric augmentation are indexed by seed, epoch and image; the new probe verified repeated augmented input and target bytes exactly. Both initialized and final-model probes repeated a fixed forward/gradient calculation exactly within each numerical mode, with no optimizer step and unchanged model tensors.','逐步解冻正式训练在共同预测头预热阶段已有损失差异，最大逐轮绝对差为0.1731／0.2234。图像顺序和几何／颜色增强按种子、轮次与图像编号生成；本轮探针确认重复增强输入与目标字节完全相同。在初始化模型和最后模型上，同一数值模式中的固定前向与梯度重复计算也完全一致；没有优化器更新，模型张量保持不变。')
 s+=text('The trained model gives different forward and gradient values after switching deterministic algorithms, showing that the numerical mode matters. A separate four-process trajectory probe reproduced head-state divergence at update 8 under default numerics, with equal initial states and augmented batches. Deterministic algorithms produced identical states for all ten updates. This directly establishes short-trajectory numerical variability; the responsible operator and full-epoch effect still require localization. The formal recipe outcomes remain preserved.','最后模型在切换确定性算法后给出不同前向与梯度值，说明数值模式会影响计算。独立四进程轨迹探针复现了默认模式第8次更新后的预测头状态差异，而初始状态与增强批次相同；确定性算法下10次更新全部一致。这直接证明短轨迹存在数值变异，具体算子与整轮影响仍待定位。正式配方结果保留。')
 s+=text('Priority 1 is a bounded, separate-process trajectory diagnostic: record initial full state, exact augmented batch bytes, model state after each update, numerical flags and shared-GPU resource conditions, and identify the first divergence. The completed ten-update comparison now supplies this first checkpoint; any longer check must retain the same fixed protocol and budget. The completed P40 models are preserved and are not retrained by this report.','首要工作是有界的独立进程轨迹诊断：记录完整初始状态、增强批次字节、每次更新后的模型状态、数值模式与共享GPU资源条件，寻找首次分歧。本轮已完成10次预测头更新对照；更长检查须保持固定协议并设置预算。本报告保留已完成的逐步解冻模型。')
 s+=text('Priority 2 is to separate presence and location on saved candidates. Freeze diagnostic grouping before reading development outcomes; quantify whether a candidate lies in an unmatched nucleus and whether its position crosses the three-pixel radius, then compare training-selected and development marginal accuracy. P34 offset fitting and P38/D39 quality selection remain informative negative controls. Any new trainable method needs a distinct frozen design, resource budget and training-only selection.','第二优先级是在保存候选上分开诊断存在与位置：在读取开发评估结果之前冻结诊断分组，量化候选是否位于未匹配核内部、是否跨过三像素边界，并比较训练选择与评估的新增匹配比例。偏移读出与质量筛选仍保留为有信息量的负对照。新可训练方法需要独立固定设计、资源预算和仅基于训练数据的选择。')
 s+=text('Reproduction: the portable analyzer consumes preserved P40/D39 roots and writes two JSON analyses. All 520 P40 epoch records, eight D39 detector summaries, file hashes and object identities were checked. CPU recomputation and report-number checks accompany the release. Expanse job 56340795 completed 0:0 in 437 seconds; the two numerical probes used LM1 GPU4 with peak allocated memory about 1.30 GiB and no persistent model writes. The separate trajectory diagnostic used four processes with ten head-only updates each and completed in 111.86 seconds.','复现：可移植分析脚本读取保存的逐步解冻与额外点结果，输出两份JSON分析。已核对520条逐轮记录、八个检测器汇总、文件哈希和对象身份，随交付提供CPU重算及报告数验。Expanse作业56340795完成，退出0:0，耗时437秒；两次数值探针使用LM1 GPU4，峰值分配约1.30 GiB，未写入新的模型文件。独立轨迹检查为四进程各10次预测头更新，实际111.86秒。');out.append(s)
 return out
for lang in ['en','zh']:
 content=pages(lang=='zh');name=f'research_update_{lang}.tex'
 (OUT/name).write_text(preamble(lang=='zh')+'\n\\clearpage\n'.join(content)+'\\end{document}\n',encoding='utf8')
# Reader uses complete self-contained pages selected and rewritten for accessibility.
reader=[
 title('模型找到核之后，还需要把点放对')+para('阅读导引，2026年12月9日。当前最有价值的进展是：把“核内有响应”“中心落在三像素以内”和“新增点是否值得保留”分开。逐步解冻实验已经完成，但总体匹配下降；保存结果的额外点诊断则指出，许多未匹配点其实位于核内。')+para('举例：标注中心在（99，144），预测点距离2.24像素时会匹配，距离3.61像素时就会漏检。因此，核附近有预测点与满足当前严格中心评价是两个不同事件。')+twopics('p40_C_19_776','p40_G_19_776','同一结肠图像：一次解冻／逐步解冻')+para('这个固定样例中，有些死亡核被新找到，有些原有近点消失，还有些点只是越过匹配边界。两个种子的全部522张图像合并分析后，逐步解冻总体少匹配480／347个核，精度各下降约2.7个百分点。'),
 title('逐步解冻为什么没有带来稳定提升')+para('这轮前25轮只训练预测头；对照从第26轮解冻全部24层，逐步方案依次解冻最后4层、后12层和全部24层。前12层直到第81轮才开始更新，此时全局学习率已经下降。它们获得的学习率累积只有对照的21.25%。')+para('逐步方案的训练召回也从约98.4%降至约94.2%，评估召回同步下降。适配时长不足是值得验证的解释，但日程同时改变更新次数、学习率与优化器状态，现有结果尚未隔离各因素的贡献。')+para('此外，共同预测头预热阶段的正式损失已有差异。新探针验证了增强输入可重复，并在独立进程中找到默认模式第8次更新后的首次参数分歧；固定确定性算法后，前10次更新完全相同。后续对照先固定数值模式并验证共同预热轨迹。')+table(['种子','死亡核变化','总体匹配变化','额外点变化'],[['19','−2','−480','+202'],['1','+6','−347','+260']])+para('这里的死亡核结果来自11张图像的145个内部死亡核；它是固定开发实验的结论。全部模型、原失败记录和最后检查点均保留。'),
 title('保住原来的点，为何精度仍会下降')+para('“保留原预测，再补候选”已经保住所有已有匹配。平移模型新增死亡核匹配53／54个，但新增点中只有约55%–57%形成有效匹配，整体精度降至71.60%／69.41%。只要新增点质量低于原预测，就可能把整体精度拉低。')+para('同样，候选质量评分虽然能把好候选排前面，分数可靠性仍会变化。评分最高一组在训练选择图像的匹配率约98%，开发评估图像约87%；但其中约96%仍位于某个标注核内。这提示中心位置与核的存在应分别处理。')+twopics('colon10_support','colon10_marginal','结肠对象10：支持数补点找回；新增收益评分仍漏检')+para('对象10中心为（81，44）。支持数方案在1.69像素处给出点；新增收益方案最近点距离15.87像素。应从这样的对象证据设计下一步，而不是只比较总体分数。'),
 title('后续研究按两步推进')+para('第一步已推进：完整回收额外点诊断，重算逐步解冻的逐轮、逐组织与逐对象结果，并检验精度预算。观察证据已经比“指标没达标”更具体：总体适配不足、核内偏移、重复预测以及新增候选有效匹配率不足。')+para('第二步优先定位训练轨迹差异，并在保存候选上区分存在与位置。偏移读出、对齐汇总与质量筛选的已有负对照需要保留；新的方法必须针对尚未被解释的具体差距。')+para('当前未启动新一轮正式训练。Expanse额外点诊断作业已完成；逐步解冻四组均完成130轮且保存通过。报告源文件、JSON数值、原始固定图和构建脚本同时交付。完整英文与中文报告逐项解释此前重要实验、最新结果、对象变化和下一步判据。')]
(OUT/'reader_zh.tex').write_text(preamble(True)+'\n\\clearpage\n'.join(reader)+'\\end{document}\n',encoding='utf8')
shutil.copy2(Path(__file__),OUT/'build_reports.py')
(OUT/'README.md').write_text('''# Research update, December 9, 2026

English: research_update_en.pdf. Chinese: research_update_zh.pdf. Chinese reader: reader_zh.pdf.

Build with XeLaTeX, twice per .tex file. Statistics use PGFPlots. All bitmap figures are unchanged crops of preserved final-result images. Chinese font: Microsoft YaHei; change only the font setting to an installed CJK font on another platform. Python generator requires Pillow and the verified evidence roots recorded in build_reports.py. The .tex files and figures are self-contained for PDF rebuilding.

Portable analysis: scripts/analyze_p40_d39_results.py --p40-root <preserved P40> --d39-root <preserved D39 results> --out <new directory>. Point-development scope: reused fold1, last checkpoint, frozen matching/selection rules. See JSON outputs for all tissues, fixed object identities, schedule checks, D39 rules, and precision-budget arithmetic.
''',encoding='utf8')
print(OUT)
