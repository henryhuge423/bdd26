# 中期报告：作者名、引用与一般教授审阅修订

课程提交 [midterm_en.pdf](midterm_en.pdf)：ACM journal manuscript 格式，10页，含封面和十一条参考文献。四位成员为 Zhiyu Song、Yuchen Ai、Xinhao Jin、Jax Jian，无TA姓名。组内配套为 [中文对应报告](midterm_zh.pdf)（10页）与 [中文导读](reader_zh.pdf)（3页）。Canvas提交英文PDF。

本版统一 Jax Jian，逐条核查原有九条文献，补充 CenterNet 热图损失和 DETR 一对一分配来源，固定官方评价代码引用到具体提交。独立子代理以无项目背景、非深度学习专家的一般CS–BME教授视角提出20个读者问题，再复核修订稿。报告补齐生物医学测量目的、初期提案的转向、查询及中心到掩膜的连接逻辑、现有完整系统、指标含义和当前结果对目标的差距。专门语言代理复核三稿；主代理检查全部23页，并重查最终分页。

图2已实现解码器改为实线，计划中的中心接口及同查询数对照仍为虚线。四幅原生TikZ/PGFPlots图保持清晰布局；18张科学来源PNG字节不变。科学截点仍为 `b1a183544c6dcb241efd36b1fdecaa5337baa351`。新增说明和区间均来自已保存结果，未新增模型实验、训练或科研评估。

## 构建与验证

```text
python build_reports.py
python verify_report.py
python verify_editorial.py
```

英文用pdfLaTeX/BibTeX，中文对应版用XeLaTeX/BibTeX，导读用XeLaTeX。官方 `acmart.cls` 和ACM参考样式随源码提供。Overleaf将主文件设为 `midterm_en.tex`，选择pdfLaTeX。数值/来源验证59项；编辑与引用连接验证在有上版PNG副本时52项，独立源码包中34项。最终三份日志无overfull、缺字或未定义引用。

## 本版审核

- [逐条引用审核](qa/CITATION_AUDIT.md)
- [教授初审问题](qa/GENERAL_PROFESSOR_INITIAL_REVIEW.md)
- [教授终审及最终身份](qa/GENERAL_PROFESSOR_FINAL_REVIEW.md)
- [专门语言复审](qa/LANGUAGE_CITATION_REVIEW.md)
- `qa/MAIN_VISUAL_CITATION_REVIEW.json`：主代理逐页视觉检查与最终PDF摘要
- `qa/NUMERICAL_CHECKS.json`、`qa/EDITORIAL_CHECKS.json`：实际验证结果

`midterm_sources_and_reports.zip` 包含三份PDF、完整LaTeX/原生绘图源码、科学来源和本版审核；`REPORT_MANIFEST.json`绑定文件摘要。早版审核留在原交付目录，归档仅纳入本版审核。下载的论文全文与外部原始元数据只作本地引用审核证据；包内记录其网址及摘要。

正式LM1目录仍为 `docs/report/midterm_report/`。本地交付为 `outputs/midterm_report_20261210_citation_review/`；此前两个报告版本保留。
