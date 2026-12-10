# 引用审核与修订

审核日期：2026-12-10。逐条核对原有九条参考文献，补充 CenterNet 与 DETR 两条方法来源。核查包括作者、标题、年份、期刊/会议、卷页、DOI/网址、正文实际使用位置及论述范围。英文与中文对应版均引用全部十一条文献；导读将读者引向相同正式文献和项目来源。

## 逐条结果

| 键 | 文献与核查来源 | 对应论述及处理 |
|---|---|---|
| `pannuke` | Gamper 等，2020，*PanNuke Dataset Extension, Insights and Baselines*；arXiv:2003.10778 的官方记录及论文全文。 | 五类、19组织、189,744核，以及小型死亡核的困难有数据论文依据。标题保护 PanNuke 大小写；补全前三位作者后采用 et al.。本项目具体队列统计由项目结果记录支持。 |
| `hovernet` | Graham 等，2019，*Medical Image Analysis* 58，101563，DOI 10.1016/j.media.2019.101563；Crossref 与 Europe PMC 摘要。 | 支持水平/垂直核内位置预测图、相邻核分离及实例类别预测。保护 HoVer-Net 大小写。 |
| `cellvit` | Hörst、Rempe、Heine 等，2024，*Medical Image Analysis* 94，103143，DOI 10.1016/j.media.2024.103143；Crossref 与 Europe PMC 摘要。 | 支持 CellViT 的变换器及像素解码设计。正文改为“本项目 CellViT-UNI 组合 CellViT 解码设计与 UNI”，明确 UNI 组合属于项目实现。 |
| `uni` | Chen、Ding、Lu 等，2024，*Nature Medicine* 30，850–862，DOI 10.1038/s41591-024-02857-3；Crossref 与 Europe PMC 摘要。 | 支持病理预训练 UNI 编码器。层数、网格、特征融合和学习率是本文所述实现配置。 |
| `pq` | Kirillov 等，CVPR 2019，9404–9413；CVF 官方论文页面及 Crossref DOI 10.1109/CVPR.2019.00963。 | 支持 PQ、DQ、SQ 和严格 IoU>0.5 匹配。保留 CVF 官方页码；IEEE DOI 元数据为另一分页 9396–9405，同一论文的出版记录存在分页差异。 |
| `mask2former` | Cheng 等，CVPR 2022，1290–1299；CVF 官方页面与论文全文、Crossref DOI 10.1109/CVPR52688.2022.00135。 | 引用限定为掩膜分类思路、查询与像素特征生成掩膜。本文具体解码层、步长八匹配网格和原生掩膜损失均为项目配置。保留 CVF 页码；IEEE 元数据另一分页为1280–1289。 |
| `conch` | Lu、Chen、Williamson 等，2024，*Nature Medicine* 30，863–874，DOI 10.1038/s41591-024-02856-4；Crossref 与 Europe PMC 摘要。 | 支持 CONCH 视觉语言模型身份；重分类无增益是本组实验结论，并在结果章节引用固定项目快照。 |
| `pannukemetrics` | Tissue Image Analytics，2020，官方仓库、`run.py`、`utils.py`及当前提交。 | 代码核实图内存在类别平均、组织内图像平均、组织等权平均，Dead PQ 的阳性图像分母，严格>0.5规则。网址固定到提交 `c00014d766ca1be142b81bea19d9ef4315cde65a`。strict处理明确为项目变体。官方 class_stats.csv 的既有列错误没有用于正文指标定义。 |
| `project` | *bdd26: Evaluation Code and Research Stage Reports 1–10*；GitHub API 确认固定提交 `b1a183544c6dcb241efd36b1fdecaa5337baa351` 存在，包内科学记录提供逐项数值来源。 | 引用放在代码结构与结果章节，支持本组配置、结果和阶段记录；正文继续区别历史基线、掩膜开发与中心开发。此条是代码/技术记录，不宣称期刊论文。 |
| `centernet` | Zhou、Wang、Krähenbühl，2019，*Objects as Points*；arXiv:1904.07850 官方记录及论文全文。 | 新增。论文式(1)确认高斯热图、像素焦点损失、正类与背景项及指数2/4。本项目固定σ=1、七像素窗口、掩膜中心和有效批次归一化明确写出，属于具体适配。 |
| `detr` | Carion 等，ECCV 2020，213–229，DOI 10.1007/978-3-030-58452-8_13；Crossref、arXiv官方记录及论文全文。 | 新增。将查询对象假设、无对象类别及匈牙利一对一分配归于 DETR；本文掩膜代价表达式仍列为项目实现。 |

## 结论与来源保存

十一条来源均可确认存在。修订重点是补齐方法归属、保护模型名称、固定评价代码版本，并使外部方法与本组结果的支持范围清楚。没有将发表论文的数值作为本组结果，没有为中期报告添加新的实验或临床效用结论。

`CITATION_SOURCES.json` 保存查询网址、原始响应摘要及核查资料身份。Crossref 初次批量查询的两次429和 raw GitHub 文件连接失败均已记录；随后顺序查元数据及 GitHub 官方内容API成功取得所需来源。网络读取仅用于文献核查。

作者统一为 Zhiyu Song、Yuchen Ai、Xinhao Jin、Jax Jian；原始阶段记录保留其历史字节。英文、中文源码的引用键与全部书目一一对应，最终 PDF 中十一条参考文献均已渲染。
