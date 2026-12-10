# Language revision review

Reviewed by a dedicated language subagent on 2026-12-10.

Scope: every paragraph, heading, caption and English accessibility description in `midterm_en.tex`, `midterm_zh.tex` and `reader_zh.tex`. Figure-internal text and final PDF layout are reviewed separately after figure integration.

## Editorial outcome

The reports now state findings, experimental scope and remaining work directly. Abstract claims identify recovered nuclei and the measured precision deficit. Development cohorts remain distinct from historical benchmark protocols. Negative findings, limited tissue support, unresolved optimization attribution and the untested point-to-mask connection remain explicit scientific facts.

The review removed generic reassurance and defensive framing, replaced abstract internal language with concrete quantities or tasks, and reduced English technical words embedded in Chinese prose. Technical terms such as UNI, IoU, PQ, AdamW and the exact code paths remain where they convey necessary information.

## Representative changes

| Previous wording | Revised wording | Reason |
|---|---|---|
| “These results support recoverable instance signals while exposing a precision gap.” | “The additional matches show that missed nuclei can be recovered, but supplementary points remain insufficiently precise.” | State the measured recovery and specific gap. |
| “These are same-round contrasts rather than a ranking across retrained controls.” | “Each gain is measured against the matched control trained in that study.” | Explain the comparison positively and precisely. |
| “Additional calibration and localization are proposed responses, not completed repairs.” | “The next experiments will test further calibration and improved localization.” | State the next task without defensive contrast. |
| “These responses require localization rather than automatic rejection as background.” | “This concentration inside reference masks motivates improving peak localization.” | Connect the observed location to the planned intervention. |
| “They are not a power calculation.” | “The proposal specifies practical effect-size targets: five points require eight net matches among 145 nuclei, and three points require 23 among 741.” | Preserve the practical-target meaning through a concrete calculation. |
| “早期点模型接近记忆训练图，却无法充分迁移。” | “早期点模型在训练图像上接近完全匹配，在开发图像上仍有较多漏检。” | Replace an implied memorization mechanism with measured behavior. |
| “原始mask / decoder / 有效batch / 单视图fallback” | “原始掩膜 / 解码器 / 有效批次 / 单视图方案” | Use consistent standard Chinese terminology. |
| “合格集合不保证嵌套” | “各阶段独立选择最佳查询，合格集合可能不同” | Explain why the stage counts are independently assessed. |

## Preservation checks

All four author names, equations, thresholds, result tables, cohort sizes, seeds, proposal milestones, inference budgets and protocol distinctions were retained. A numerical-token multiset comparison against the previous source found identical numbers and occurrence counts in both full reports. The Chinese guide adds one occurrence of `2` when replacing “代价过高” with the already stated proposal budget of twice baseline latency; no number was removed.

Remaining negative statements describe actual failed interventions or measured deficits, rather than generic disclaimers. The reports retain the concrete distinction between geometry and typing, point matching and mask quality, and independent best-query stage sets.

## Source hashes at completion of prose revision

- `midterm_en.tex`: `636bc08b41dc6b0d5fe551136912a672d86dccbd199378f740acd93c7f16723c`
- `midterm_zh.tex`: `dd1c55a058bf170e3d6eac66d47842e1ec3081f4efff6f95dd87e7f5a90517d5`
- `reader_zh.tex`: `fa4b16acce1d639025bb95c0effb8ce56e68f040b3573d3fc5cee75583daece9`

Status: prose revision complete. Final figure-caption alignment, rendered-PDF language inspection and the 10-page limit still require verification after figure integration. These source hashes do not certify later edits or final PDF layout.

## Final rendered-PDF language review — PASS

After the root agent integrated the figures and scientific precision edits, this language subagent reread the complete extracted text of all three compiled PDFs and all four figures' source labels. The reviewed rendered figure pages included English pages 3/4/7/8, Chinese pages 2/4/6/7, and Chinese-guide pages 2/3. The final font/label update was checked again on English page 8, all four Chinese figure pages and guide page 3 using `qa/final_pages_v2/`.

The final prose follows the concrete research sequence: missed instances motivate separate center/mask/class measurements; implemented methods explain how each stage operates; the results motivate preservation and supplementary selection; current precision and mask-quality gaps determine the remaining comparison. English sentences and Chinese explanations are fluent and professional. Remaining negative statements report measured failed interventions or unresolved attribution, rather than defensive reassurance. Limits on cohort role, sparse support and center-versus-mask endpoints remain scientifically necessary and clearly stated.

Final captions match the actual panels and distinguish the support-based recovery of colon nucleus 10 from the learned rule's miss. The small clarity recommendation “53/54 additional Dead” → “53/54 new Dead matches” was adopted and visually checked in all three versions. Its two-line wrapping in the Chinese figures remains clear. The final Heros figure font is legible and consistent with the English figures. No remaining language issue requires revision.

The root agent's final precision edits were reviewed: the English training batch is stated as four images per forward pass; the abstract identifies center matches; “several” qualifies the early-model observation; bPQ aggregation and eligible Dead images are explicit; Chinese query deletion includes the no-object condition; and objects outside annotations require expert assessment of both nuclear presence and class.

This is a dedicated language/clarity review, not a detector of text authorship. The final prose has no repeated generic defensive framing, canned promotional conclusions or unexplained reassurance.

### Final PDF identities

| Document | Pages | SHA-256 |
|---|---:|---|
| `midterm_en.pdf` | 10 | `33c8a28207664f01cab121d3c5d3e2d04a87c3481977078abd85538d14e3f2ef` |
| `midterm_zh.pdf` | 8 | `bdb920ae93a48e50bba259bf3fd55433b40f58121b3f113320ffde86c0e2e74a` |
| `reader_zh.pdf` | 3 | `6e1d0f7f0b3bd05e92b289f90c77f91e7b26cb83b07a14055262aa6993715f2c` |

### Final source identities

- `midterm_en.tex`: `8bbeba2b943abd75928279011afe187054b81e37ad8697ee614c272ff12a1a0b`
- `midterm_zh.tex`: `fea21886aab12bbe9ca42c97e7468ea696cd70b10b6d6c6501b6e794b70bb47d`
- `reader_zh.tex`: `985e1d122c7d579a532d444e183c4487d7f1a3023445b7d18f0b74b04d80c3e0`

Final language-review status: PASS; no unresolved language revision. The English submission is 10 pages including title and references; the Chinese companion and guide are 8 and 3 pages.

## Final label-width correction: identity update

The final correction expands the `Foreground` label text box from 1.6 to 1.7 cm to eliminate the Chinese build's 0.681 pt overfull warning. Words, font sizes and all report prose remain unchanged. Root verification in `FINAL_LABEL_WIDTH_COMPARISON.json` records the tiny placement change on Chinese page 2 and guide page 1; the other 19 page rasters are byte-identical. The language PASS above therefore applies to these final artifacts without further prose revision.

| Final document | Pages | SHA-256 |
|---|---:|---|
| `midterm_en.pdf` | 10 | `33c8a28207664f01cab121d3c5d3e2d04a87c3481977078abd85538d14e3f2ef` |
| `midterm_zh.pdf` | 8 | `d1a442aad5c28b9a623cefac691adcefcda0e8b1abb48d85016c970c53027cd2` |
| `reader_zh.pdf` | 3 | `609180b2255208c149849a274b180891db5ddcae4a2e4dbf1743eaa8635f6f4e` |
