# Independent scientific figure review

Reviewer: `/root/figure_review`. Review started 2026-12-10. Scope: figure sources, scientific provenance and visual legibility. No server connection, model computation or report-body edits.

## Required checks

1. Each figure answers a named technical question and is understandable without internal experiment abbreviations.
2. Labels and legends remain legible at the approximately 160 mm manuscript width. Real H&E crops are large enough to see nuclear boundaries, points and changes; arrow endpoints and component inputs/outputs are unambiguous.
3. Existing measured outputs are visually separated from proposed point-to-mask components. No unmeasured predicted masks or synthetic histology are presented as data.
4. Original/changed predictions identify image, tissue, model, seed and object. Center matching uses three native pixels; mask matching uses IoU strictly greater than 0.5.
5. Numeric panels retain their cohort and denominator. Point precision, point recall, mask recall and PQ are distinct. Paired controls and numerical modes are identified.
6. Figure counts and coordinates agree with preserved sources. GT-assisted raw-query diagnostics are labeled as such; non-nested stage sets are not depicted as an exact flow without per-object identity.
7. Color meaning is explicit and has a text/symbol cue; every panel is identified. Crops preserve scientific pixels and use only justified geometric cropping/resizing.

## Independent source findings

**Query attrition:** `outputs/midterm_plan_20261209/evidence/docs/report/stage_report_6/stage_report_6_en.tex`, lines 154–174: fixed 16 training images, 331 targets; seed 19 counts 212 raw-mask matches, 104 retained-query matches, 84 final matches; seed 1 counts 227, 119, 97. The raw stage selects the best query using reference masks. Qualified sets need not be nested. The net retention count decline is 108 in both seeds; this alone does not establish identical object sets across stages.

**Image 2076:** final proposal text and preserved image: touching Neoplastic nuclei 18 and 20 have baseline IoUs 0.905 and 0.788 and are correctly labeled. Dead nucleus 28 receives two Connective fragments with IoUs 0.374 and 0.288. Detector finds a center near nucleus 18, but none within three pixels of nuclei 20 and 28. Maximum score near nucleus 28 is 0.439. These are measured baseline/detector outputs; proposed point-to-mask outputs must remain schematic.

**Lung object 78:** D39 `P22_M_s19`, image 1037, center (row 222, column 125): original nearest point 0.0 pixels, matched; replacement 22.7191549 pixels, missed; support and marginal preserve/supplement both retain the original match at 0.0. The earlier 0.25-pixel value belongs to another P38/proposal source and must not replace the D39 value.

**Colon object 10:** D39 `P15_J_s19`, image 1482, center (81,44): original 47.7074418 pixels, replacement 15.8735279, both missed; preserve/support 1.69100684, matched; preserve/marginal 15.8735279, missed. Support recovery must not be attributed to the marginal rule.

**D39 seven-feature marginal rule with 80% training-selection floor:** seed 19/1 added points 5517/6308; gained all-nucleus matches 3125/3475; gained interior Dead 53/54; original matches lost 0/0. Original precisions 86.5723099%/86.3849765%; incremental precision 56.6431031%/55.0887762%; combined 71.5995647%/69.4145964%. The 80% constraint is on training-selection images; the proposal evaluation target is 75%. Avoid labeling 80% as the achieved development precision.

Sources: `outputs/midterm_plan_20261209/evidence/docs/report/stage_report_10/d39_analysis.json`; `source/proposal_final_20261123/proposal.txt`; fixed figure crop files in `outputs/report10_20261209_revision/report/figures/`.

## Visual review status

Independent source verification completed: **69 checks passed**, recorded in `FIGURE_SOURCE_CHECKS.json`. This covers source/output SHA values, exact crop pixels, unchanged D39 image bytes and all shown E7/D39 metrics.

Original proposal preview reviewed only as source material; it is not the final report figure. Its full-page composition would make text and crops small when compressed to the report width, so final redesigned panels use larger crops and shortened schematic labels.

First specialist render inspection: Fig. 1 legend overlapped the lower crop; Fig. 2 stacked boxes and bottom legend overlapped; Fig. 3 adjacent count labels touched; Fig. 4 chart incorrectly anchored over the top row. These were flagged to the creator as blocking layout defects.

Second specialist render inspection: Fig. 1 and Fig. 3 were clear after repairs. Fig. 2 central-column boxes still overlapped and made arrow directions misleading; Fig. 4 chart legend overlapped the panel-B heading. Concrete additional spacing and two-line label repairs were sent to the creator. A marker legend was requested for Fig. 4.

Third specialist render inspection: central Fig. 2 labels fit in separated boxes, all process arrows point downward, and Fig. 4 has a correctly located statistical panel, separated labels and an explicit marker legend. Fig. 1 and Fig. 3 remained readable.

A final scientific repair added a direct segmentation-spatial-feature input to the shared decoder in Fig. 2, showing that both query variants receive image features. This input is required in addition to query initialization and directly answers the teacher's concern about spatial memory. The revised arrow and label were rendered and independently inspected. A shorter bottom statement was recommended to identify the contrast specifically as query initialization, avoiding the ambiguous phrase that the full control receives “only K.”

## Final independent verdict

**PASS for the four specialist standalone figures**, subject to the root agent's required integrated-manuscript visual inspection. Final native dimensions are Fig. 1 161.2×96.5 mm, Fig. 2 161.2×69.0 mm, Fig. 3 142.3×46.9 mm and Fig. 4 161.2×105.0 mm. Text, crops, labels and arrow endpoints are clear at these widths; Fig. 3 should be centered without unnecessarily shrinking its native text.

Scientific checks pass: real-image pixels retained, measured and proposed outputs distinguished, numeric sources/denominators consistent, actual image/object/seed provenance retained, support-based and marginal recovery kept separate, and marker meaning explicitly stated. No invented mask or generated histology is used. Caption requirements have been sent to the root: raw-query results are GT-assisted training diagnostics; threshold and candidate results are development measurements with their own controls; the 80% selection floor is a training constraint, while the dashed 75% line is the development target.

The reviewer changed only this QA record and a figure-source verification helper; figure corrections were performed by the creator in response to independent review. Main report text was not edited. No server connection or scientific model run occurred.

## Integrated manuscript review

The root agent found that the manuscript's actual text width was approximately 152 mm, narrower than the 161.2 mm standalone diagrams. Figures 1, 2 and 4 were resized uniformly to `\linewidth` (approximately 0.944 scale); Figure 3 kept its native width. The reviewer then inspected **all four figure pages of the 10-page English PDF**, pages 3, 4, 7 and 8, rendered at 1.8 scale. PDF SHA-256: `b0d6a4e88c1e0b54ee466849fb3fcff07b95855ee25c7c680c13e1cbadd119e1`.

**PASS for integrated figure readability.** Diagram labels remain legible at approximately 8.5-point size; the spatial-feature input is clear; statistical labels are separated; image circles, selected points and missed nuclei remain visible. Fig. 3's caption explicitly states GT assistance and non-nested qualifying sets. The Fig. 4 caption distinguishes its two detector sources and its training-selected precision floor.

The final Fig. 4 callout revision enlarged the colon crops and added native TikZ magenta arrows and an exterior “10” label to identify the same annotated object in all three panels. The source crop coordinates are documented in `source/review_2026-12-09_analysis/build_reports_2330.py`; the bitmap crop bytes remain unchanged. The callouts point toward the target center while stopping before its marker to avoid covering it. This revision passes independent visual inspection in both the standalone and integrated PDF.

Integrated render paths and PDF fingerprint are recorded in `qa/reviewer_integrated_pdf.json`; reviewed images are `qa/reviewer_integrated_page_03.png`, `04.png`, `07.png` and `08.png`. Any subsequent figure or layout change should be checked against the final rendered pages. The root agent's own visual review remains a separate user-required step.

## Chinese companion visual addendum

The root agent identified companion-only font inheritance: some TikZ headings inherited the 11-point Chinese article font and paragraph line stretch, bringing Fig. 1 headings close to column labels and Fig. 4's panel heading close to its legend. The first outer 9-point font fix resolved these requested headings; independent review then found that inherited line stretch still expanded Fig. 2's learned-query control box into the input frame.

The final companion embedding resets `\linespread{1}` and `\fontsize{9}{10.5}\selectfont` locally inside each figure group. English report sources, figure sources and scientific data are unchanged. The reviewer inspected all figure-containing pages in the rebuilt **eight-page Chinese report** (pages 2, 4, 6, 7) and **three-page Chinese reader** (pages 1, 3) at 1.8 rendering scale.

**PASS for both final Chinese companions.** Fig. 1's section/column labels are separated; Fig. 2's input/control boxes and decoder/legend no longer collide; Fig. 4's panel heading, legend and numeric labels have clear gaps. The circles, points, object-10 callouts, source counts and precision comparison remain legible. No clipped figure or fabricated image is present.

Final companion fingerprints:

- `midterm_zh.pdf`: SHA-256 `117d65bcd6eee91a96a0aad4df8a8149f476712ac77682cc6eac100107af04b6`, 8 pages.
- `reader_zh.pdf`: SHA-256 `e205d4a5e765ec30ccd4fef53ee9b125c8cd8f0ef49f658972a52c50596316a4`, 3 pages.

Fingerprints, page lists and independent renders are recorded in `qa/reviewer_companion_pdf.json` and `qa/reviewer_midterm_zh_page_*.png` / `qa/reviewer_reader_zh_page_*.png`. The reviewer changed only QA records and renders; the root implemented the local embedding correction. No English report, figure source, model, server connection or scientific computation was changed by this review.
