# 阶段 1–10 证据与正文取舍

源截点：LM1 master `b1a183544c6dcb241efd36b1fdecaa5337baa351`。已通过既有 broker 下载英文阶段报告源文件及相关审计，逐文件 SHA-256 核对。此表综合已有记录，不重新计算科学实验。

| 阶段 | 实际完成的主要研究 | 关键证据与需要保留的限制 | 在 10 页报告中的作用 |
|---|---|---|---|
| 1 | HoVer-Net/CellViT-UNI 复现；CONCH 重分类；loss weighting、copy-paste、context synthesis；外部数据和 counterfactual 基线 | 历史三 split CellViT-UNI mPQ≈.4995，Dead PQ≈.176；fold3 Dead 几何匹配 .470，`missed_bg` .385；copy-paste Dead PQ−.031。`missed_bg` 是 max IoU<.1；counterfactual 只有三架构，不能把六点作独立架构样本。负结果适用于实际测试配方 | 建立动机、基线、原计划变化。合成和外部评价各保留实质一句及出处，不占整页 |
| 2 | KongNet、LKCell-L per-fold 权重统一评估；2× working resolution；decoder 常数缩放；合并与边缘碎片后处理 | KongNet mPQ .346、Dead .053；LKCell-L mPQ .4923、Dead .154。原 x2 mPQ .4791/bPQ .6413，scaled decode .4894/.6583（历史 seed19三 split块）。早期 seed grid 存在重复 seed，由审计修正 | 说明改善实例信号会付出质量代价；像素单位常数是实际技术困难。外部 released best checkpoints 单独注明 |
| 3 | 完整 matched split–seed 控制；保留原实例、补高尺度候选；area-filtered additions EF-P2；typing confidence 与 existence audit | 九 matched pair：相对同 seed x1+M/S，EF-P2 ΔmPQ+.00068、ΔbPQ−.000009、ΔDead PQ+.00699；保留94.3% Dead gain。整体 CI跨零、strict mPQ−.00030；历史 test 输出多次参与研究 | 作为早期有限正结果，关联后期 preserve/supplement，但不声称两个方法机制相同 |
| 4 | HV target support 四臂控制；specialist-branch 梯度检查；two-model 推理成本 | 降低原生尺度 HV area threshold只复现9.59%尺度Dead增益；decoder composite gradient cosine+.749，0/64负；two-model修正成本约6.08447× | 解释为什么不采用 specialist 和双模型部署；分别是目标构建、梯度和成本的实证 |
| 5 | typing oracle；T0–T3 frozen-feature readout；cross-detector共识；候选质量学习和strict risk | GT-assisted oracle mPQ .49951→.66322；T2仅+.0002、CI跨零。共识支持base class72.5%/GT18.2%，是模型一致性。E3 candidate AUC .721/.737但strict Dead规则失败。人工复核未完成 | 交代类别信息与标注风险，避免把oracle当可达到成绩、共识当标注正确性证明 |
| 6 | crop/visibility supervision；fusion/高分辨率adapter；E6/E7 learned queries及机制诊断；P1–P16 point实验，P17当时提交 | E7 Q mPQ .087958 vs baseline .472939；固定331核训练批次 raw best-mask coverage约64–69%，筛选后31–36%，分配后25–29%。P16 Dead75/72 of145、precision70.11/70.50%。后续P17已在阶段7完成 | 实例生成链条的关键转折，重点放query attrition和point train/dev gap。GT辅助probe与正式模型分开 |
| 7 | P17 scratch CNN；P18 RGB；P19 batch；P20 512 input；P21 semantic auxiliary；P22 full depth；P23 EMA；P24高LR；P25 layerwise LR；P26 anchor | P22原BF16结果：Dead67→85/62→82 of145；Δall match+738/+753，extra−250/−211；precision72.84/73.36%。P20约4.3×训练成本；P25总体匹配+741/+512、precision74.44/74.24%，Dead仍不足 | 说明哪些adaptation带来实际收益；其余配置按信息、优化和尺度问题分组，以免逐实验列日志 |
| 8 | P27前12层；P28交替；P29前6+后6；P30中12层；P31 GroupNorm | 每轮 own-control Dead变化+6/+15、+2/−1、+16/+13、+7/+15、+8/+2。P30 all match+648/+516、extra−215/−254，precision71.95/72.00%。对象得失常被净计数遮住 | 纳入编码器适应位置的讨论；优先P29/P30，一句覆盖其余。明确训练更好不必然开发更好 |
| 9 | D32 intermediate maps；D33插值顺序；P34 offset readout；P35 grid alignment；P36 threshold/consensus；D37逐核分类；P38质量筛选 | D32 145×12=1740 observations，matched49.7%、强核内偏移11.0%、弱11.5%、无27.8%。P35开发核51–61%仅部分alignments匹配。P36 translated threshold.2 Dead101/99 vs44/44 at.5，precision66.04/66.50%。P38 control86/85→98/99，precision71.99/70.17；相对support-only减少extra676/377。P34四组现均完成 | 当前方法技术细节和主要图表来源；解释位置、分数、筛选互相独立；P34补保存后的结果替代旧pending |
| 10 | P40 progressive unfreezing完整四跑；D39保存点存在/定位/重复、calibration与增量筛选；数值轨迹诊断 | P40 Dead−2/+6、all matches−480/−347、extra+202/+260；共享warmup默认第8 update分歧，deterministic只验证10 updates。D39 extra中59.7–68.3%落未匹配GT mask；七特征补充Dead+53/+54、total+3125/+3475、lost0/0、combined precision71.60/69.41%，新增precision56.64/55.09 | 最新Aim2状态与下一步precision预算；P40简写作为优化/复现困难，避免挤掉早期证据 |

## 来源索引

- 阶段 1–5：`evidence/docs/report/stage_report_N/stage_report_N.tex`；阶段1/2附 `audit_2026_10_02_en.tex` 优先于被纠正的原文。
- 阶段 6–8：`evidence/docs/report/stage_report_N/stage_report_N_en.tex`。
- 阶段 9：`evidence/docs/report/stage_report_9/stage_report_9_en.md`，当前文件已更新P34四组完成状态。
- 阶段 10：`evidence/docs/report/stage_report_10/research_update_en.tex`、`NUMERICAL_CONTROL.md`；`evidence/docs/results/p40_d39_2026-12-09/README.md`。
- D39方案：`evidence/docs/results/extra_point_diagnosis_d39_2026-12-03/FROZEN_DESIGN.md`。原方案“outside_mask_background”名称是几何分类，最终报告应按“outside annotated masks”写，生物身份尚未独立确认。
- 当前指令与历史修正：`evidence/docs/RESEARCH_PLAN.md`、`evidence/docs/findings.md`、`evidence/README.md`。
- proposal：`source/proposal_final_20261123/proposal.txt`及`outputs/proposal/PanNuke_Project_Proposal_ver02.pdf`；老师原批注`review/proposal_revision/proposal-with_suggestions.pdf`。

## 数字使用规则

1. P22原正式BF16分数、P34/P36保存的FP32回放分数各有自己的来源。原P22 seed1 Dead为82，而相关FP32 baseline为84，均保留原协议，不能替换或混算。
2. D39 retain-and-supplement零丢失是实测结果。候选组排除半径规则本身不提供对任意数据的普遍零丢失保证。
3. 原始Dead point recall、interior Dead mask recall、typed Dead recall、Dead PQ分别表示位置、几何和类别问题。
4. 提交报告前再导出原JSON/CSV数字；本轮完成的是来源核对与内容规划，未独立复算全部历史科学量。
5. stage7–10为开发证据，避免称作“最终test improvement”；早期test结果已影响设计，在未来性能主张中说明开发角色。

## 需要在最终成稿保留的交付差距

完整 point-to-mask、同K learned-query对照、两seed最终mask比较、完整≤2×latency验证尚未完成。已有的外部基线不是新方法的外部验证。人工标注复核与独立大checkpoint外部归档仍是另列的待办；后者作为组内复现交接，不占课程正文主要篇幅。
