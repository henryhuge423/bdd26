# 中期报告图文修订版

课程提交文件是 [midterm_en.pdf](midterm_en.pdf)，使用 ACM journal manuscript 模板，包含标题页、四位成员姓名和参考文献，总页数不超过 10 页。组内配套为 [中文对应报告](midterm_zh.pdf) 和 [中文导读](reader_zh.pdf)。Canvas 提交英文 PDF。

本轮重新排版四幅 TikZ/PGFPlots 图，统一字体、面板宽度和标签间距，重新安排空间特征箭头与查询对照。真实病理图像裁切保持原像素。专门语言代理逐句修订英文、中文和图注，保留科学数字、实验条件与完成状态。

## 构建

在本目录运行：

```text
python build_reports.py
python verify_report.py
```

构建使用已安装的 pdfLaTeX/BibTeX 编译英文，XeLaTeX 编译中文。PyMuPDF 可选，用于输出页面预览。验证脚本仅依赖 Python 标准库，核对 59 项选取数值、来源和定义。

Overleaf 上传完整源码目录，将主文件设为 `midterm_en.tex`，选择 pdfLaTeX。中文文件使用 XeLaTeX。官方 `acmart.cls` 2.22 和参考文献样式均随源码提供。

## 来源与审核

科学截点为 `b1a183544c6dcb241efd36b1fdecaa5337baa351`。`source_records/` 保留科学核对记录；`number_sources.json` 绑定原始文件摘要。历史三划分基线、掩膜开发和中心开发分别报告。完整中心到掩膜系统及同查询数对照仍待实现和评价。

本轮审核记录：

- [专门语言审稿](qa/LANGUAGE_REVISION.md)
- [独立图表复审](qa/FIGURE_REVISION_REVIEW.md)
- [五项作业要求独立终审](qa/FINAL_REVISION_REVIEW.md)
- 主智能体实际 PDF 逐页视觉检查：`qa/MAIN_VISUAL_REVISION.json`
- 数值核对：`qa/NUMERICAL_CHECKS.json`

审核记录绑定本轮最终 PDF。上一版的结论保留在原交付目录，不作为本轮验收依据。

`midterm_sources_and_reports.zip` 包含 PDF、LaTeX、图像、科学来源和本轮审核记录。`REPORT_MANIFEST.json` 记录包内文件摘要；归档排除运维日志、私密指令和凭据。远端正式报告目录为 `docs/report/midterm_report/`；本地修订交付目录为 `outputs/midterm_report_20261210_revision/`。