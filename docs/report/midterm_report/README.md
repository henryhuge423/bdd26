# 中期技术报告完整交付

课程提交：[midterm_en.pdf](midterm_en.pdf)，**10 页，包含封面和参考文献**，使用指定 ACM journal manuscript 格式。

组内配套：[中文对应报告](midterm_zh.pdf)（8 页）、[中文导读](reader_zh.pdf)（3 页）。Canvas 只需提交英文 PDF；另外两份供组内解释与审阅。

报告综合阶段1--10，以实例恢复为主线：基线与方案演变、空间特征和中心/查询算法、不同协议的结果、具体核的恢复和丢失、精度与成本缺口，以及 proposal 三个目标的完成情况和剩余里程碑。

## 源码与构建

`midterm_en.tex`、`midterm_zh.tex`、`reader_zh.tex` 为完整正文；`figures/` 包含原生 TikZ/PGFPlots 与真实图像裁切。`references.bib` 和官方 `ACM-Reference-Format.bst` 提供参考文献，`acmart.cls` 是已下载官方生产版2.22。英文沿用 Overleaf 的 manuscript/screen/review 样式，nonacm选项去掉出版版权信息；字体、行距和边距沿用class。中文是组内对应版，采用ctexart与Fandol字体。

从本目录运行：

```text
python build_reports.py
python verify_report.py
```

第一项使用已有TeX发行版的pdfLaTeX/BibTeX编译英文、XeLaTeX编译中文；不下载或升级依赖。安装了PyMuPDF时另输出页渲染图；没有它时仍可编译PDF。第二项只依赖Python标准库，核对保存结果、计数、精度和定义，既不训练模型，也不读取GPU。

Overleaf使用时上传完整源码目录，将主文件设为`midterm_en.tex`，采用pdfLaTeX编译。中文文件使用XeLaTeX。图内文字与位置由LaTeX生成；真实图像沿用保存的原图像素，裁切范围和摘要见`figures/provenance.json`。

## 审核与科学来源

- 绘图专门子代理创建四图，22项创建者检查通过。
- 独立图表代理完成69项来源/像素/数值核对和视觉审核，并检查实际英文与中文嵌入。
- 主智能体逐页视觉检查英文10页、中文8页、导读3页，修复图宽、路径换行及中文嵌入字体/行距差异。
- 独立终审代理逐项对照五个作业问题、老师原批注和proposal，见[最终审核](qa/FINAL_REPORT_REVIEW.md)。
- 保存结果的代表性数值和定义检查59项通过，见`qa/NUMERICAL_CHECKS.json`。英文和中文编译无overfull、缺字或未解析引用；中文日志保留Fandol脚本与数学字体的非致命替代提示。

科学截点为LM1 `master` 的`b1a183544c6dcb241efd36b1fdecaa5337baa351`。历史三划分结果、fold1→fold2 mask开发和fold1内部point开发分开报告。`source_records/`保留核查所需的公开科学记录；`number_sources.json`绑定源摘要和选取数值。未新增训练、模型前向或测试折评估。完整point-to-mask和同K对照、端到端成本及进一步验证仍按报告所列计划执行。

`REPORT_MANIFEST.json`核对全部交付字节；`midterm_sources_and_reports.zip`包含PDF、源码、图像、科学核对和审核记录，排除运维/凭据/原始日志及私密指令副本。LM1报告路径为`docs/report/midterm_report/`；本地同步路径为`outputs/midterm_report_20261210/`。
