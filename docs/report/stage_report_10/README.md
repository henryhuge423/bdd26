# Stage report 10: optimization, localization and marginal candidate utility

December 9, 2026. The English and Chinese reports each explain selected earlier experiments (P15/P22/P34-P38), completed P40 progressive-unfreezing results, and the completed D39 saved-point diagnostic. The Chinese reader introduces the findings through fixed nuclei and coordinates.

- [Detailed English report](research_update_en.pdf)
- [详细中文报告](research_update_zh.pdf)
- [中文导读](reader_zh.pdf)
- [P40 analysis](p40_analysis.json): all tissues, 11 Dead-positive images, fixed object gains/losses and 520 phase records.
- [D39 analysis](d39_analysis.json): eight detectors, attribution, calibration, both dedup radii and frozen marginal-utility rules.
- [Numerical trajectory evidence](trajectory_summary.json): default first divergence at update 8; deterministic ten-update identity.
- [Independent number checks](number_checks.json).

Point results use the fixed reused fold1 development cohort (522 images/12,250 nuclei/145 interior Dead), final checkpoint and original matching/selection rules. D39 replays preserved P36 point records; historical P22 results retain their original evaluation provenance.

Rebuild each PDF with `xelatex -interaction=nonstopmode -halt-on-error <name>.tex` twice, from this directory. Statistics use PGFPlots. Chinese font is Microsoft YaHei; another installed CJK font can be substituted. Sources and bitmap crops are self-contained. Crops retain original pixel values from final-result images; the full preserved sources remain in the project run records. Generator `build_reports.py` documents the input layout and requires Pillow.

Reproduce statistics with `python scripts/analyze_p40_d39_results.py --p40-root <preserved P40 root> --d39-root <preserved D39 results> --out <new directory>`. The analyzer verifies stage boundaries and object identity before producing results; it does not change decoding or train a detector.

No new formal training was started. Two fixed forward/gradient probes and four separate ten-update head-only trajectories investigated numerical repeatability, preserving the completed scientific checkpoints. Specific operator-level localization and longer deterministic warmup verification remain next steps.
