# Independent final review of the midterm technical report

Reviewer: `/root/final_report_review`  
Date: 2026-12-10  
Reviewed submission: `outputs/midterm_report_20261210/midterm_en.pdf`  
SHA-256: `0a8933aa6832a562585f1dbc87bcd836317f47b549ec62baa9c2cdc51c910436`  
Length: **10 pages, including the title page and references**  
Verdict: **PASS — all five required questions are substantively answered; no blocking scientific or visual issue remains.**

The reviewer did not author the report, generate figures, edit report prose or run scientific experiments. This review independently compared the final PDF/source with the assignment, the original teacher annotation, the revised proposal and preserved experiment/code records. All ten page appearances were visually inspected. After the final bibliography-only refinement, pages 1–8 were verified raster-identical to the inspected version, and pages 9–10 were re-rendered and visually inspected. The equivalence record is `qa/FINAL_LAYOUT_COMPARISON.json`. Renderings are in `qa/final_review_pages/`; the PDF text snapshot is `qa/final_review_pdf_text.txt`.

## Five-question assessment

| Required question | Verdict | Final PDF location | Assessment |
|---|---|---|---|
| Problem formulation: goals and motivation | **PASS** | pp. 2–3, Section 1 and Figure 1 | Defines individual masks/classes, explains why misses and merges change quantitative counts, motivates sparse Dead recovery, and connects the three revised proposal aims to a measured esophageal example. |
| Current approach: technical details and reasons for choices | **PASS** | pp. 4–5, Section 3 and Figure 2 | Explains spatial UNI grids, RGB/fusion rationale, Gaussian focal objective, candidate extraction, training/selection separation, supplementary union, query/mask model, Hungarian costs/losses and deterministic instance assignment. Existing components and proposed same-K point initialization are clearly distinguished. |
| Challenges: difficulties, responses and change from original plan | **PASS** | pp. 5–6 and 8–9, Sections 4.1 and 5 | Connects the initial language/synthesis routes to actual negative or trade-off results; explains presence/location/duplicates, calibration transfer, numerical warmup and inference cost. Responses are measured or explicitly proposed. |
| Results and deliverables: expectations and remaining gap | **PASS** | pp. 6–8, Tables 1–2 and Figures 3–4; p. 9, Section 6 | Gives baseline, scale/addition, query and center results with separate protocols. Reports concrete gained/lost matches, target precision shortfall and pending complete masks. Aim 1–3 status explicitly identifies completed assets and unverified system-level performance. |
| Future plans: milestones, feasibility and changes/fallback | **PASS** | p. 9, Section 6 | Maps remaining weeks to numerical control, candidate work, single-view prototype and conditional paired mask runs. Retains proposal quality/cost criteria, explains their practical rather than power-derived status, and defines CellViT-UNI/minimum deliverable fallback and optional extensions. |

## Assignment and technical-writing requirements

- **Title page:** page 1 contains the project title and Zhiyu Song, Yuchen Ai, Xinhao Jin and Zheng Jian. No TA names appear.
- **Template/page budget:** the source uses `acmart` manuscript/screen/review format with class typography and margins. The complete submission has ten pages. References start on a separate page 10.
- **Required visual material:** Figure 1 provides the real image and predicted maps/instances; Figure 2 is the conceptual algorithm diagram; Figure 3 presents initial statistical results; Figure 4 links fixed-object changes to aggregate precision.
- **Progression and clarity:** the narrative moves from nucleus-level motivation through evaluation and implementation to measured results, difficulties and remaining proposal work. Internal experiment codes do not dominate the reader-facing argument.
- **Precision:** metric definitions precede the main results tables. Mask geometry, type agreement, point localization, candidate precision and cost remain distinct. Targets, denominators and per-seed comparisons are explicit.
- **Layout:** all pages were visually inspected. Body text, equations, tables, arrows, legends and key image annotations are readable at the final report width. No clipping or overlapping figure components were observed. Cross-references and bibliography render properly.

## Teacher-feedback assessment

| Teacher request | Final evidence | Verdict |
|---|---|---|
| Walk through one image containing touching nuclei before architecture jargon | Figure 1 (p. 3) shows image 2076, measured foreground/position/class maps, watershed instances, the touching Neoplastic pair and fragmented Dead nucleus; Section 1 introduces the example on p. 2. | **PASS** |
| Explain UNI embedding and retained spatial positions | Figure 2 and Section 3.1 (p. 4) specify four 1024×16×16 grids and distinguish the whole-image tissue vector. The segmentation spatial features feed the decoder directly. | **PASS** |
| Connect component choices to specific questions | RGB/fusion rationale, candidate location, query retention and inadequate fragment geometry are explained in Sections 1/3/4. | **PASS** |
| Define PQ, matching, aggregation, bPQ/mPQ/Dead PQ and strict missing-class behavior | Equation 1 (p. 2) and the continuation on p. 3 give matching and aggregation; within-class mislabel errors and absent-GT/predicted-Dead zero are explicit. | **PASS** |
| Define interior recall numerator/denominator and whether it requires a Dead prediction | Section 2 (p. 3) defines border eligibility, class-agnostic interior Dead mask recall and typed recall separately; point recall has its own three-pixel criterion. | **PASS** |

## Scientific and provenance assessment

1. **Evaluation roles:** historical three-split benchmark means, fold1→fold2 mask development and fold1-internal center development remain separate. Repeated development inspection, sparse support and limited seed variation are stated.
2. **Mask scores:** Table 1 uses its own protocol-specific baselines. The matched nine-pair EF-P2 mean is not compared arithmetically with the different seed-19 baseline. Query development uses the matched E7 baseline and final models.
3. **Query diagnostic:** Figure 3 uses 212/227 raw, 104/119 retained and 84/97 final qualifying masks among 331 references. It explicitly labels best-query/GT-assisted diagnostics and non-nested stage sets. It does not present this training batch as complete development performance.
4. **Center outcomes:** Table 2 identifies separately trained quality-selected controls versus the same frozen detector's original output for supplementation. BF16 historical outputs and preserved FP32 selection outputs retain their respective provenance.
5. **Supplementation:** selected D39 JSON independently checked: additions 5517/6308, gained matches 3125/3475, gained Dead 53/54, original matches lost 0/0, supplementary precision 56.64/55.09%, combined precision 71.60/69.41%, and 75% budget deficits 375/649.75. These agree with the final report.
6. **Fixed examples:** Figure 4 distinguishes all-layer lung nucleus 78 (original center 0.00 px, replacement 22.72 px) from translated colon nucleus 10. Support-based supplementation recovers the latter at 1.69 px; the marginal rule leaves it missed at 15.87 px. The report does not assign the support recovery to the marginal rule.
7. **Algorithms:** Gaussian focal target/loss, query cost/loss coefficients, class/no-object decisions and pixel competition were inspected against preserved implementation. “Dice” is identified as loss; the future segmentation schedule includes encoder unfreezing at epoch 25.
8. **Numerical control:** the report restricts the deterministic result to ten updates and leaves longer shared-warmup attribution unresolved. It does not claim the completed progressive-unfreezing effect has been uniquely explained.
9. **Proposed performance:** complete point-to-mask integration, same-K matched experiments and end-to-end profiling remain pending. Current point gains are not reported as completed segmentation gains. Candidate coverage is described as diagnostic starting information, while K bounds output count.
10. **References:** the bibliography uses original method/metric papers and official evaluation/project sources. The questioned PanNuke author-list entry was corrected to verified Gamper et al.; available Crossref metadata agrees for the checked HoVer-Net, CellViT, PQ and Mask2Former identities. This review did not independently repeat an exhaustive external bibliography search.

## Resolution of initial comments

All initial precision comments were addressed and verified: Dice-loss wording, within-class PQ/mislabel consequences, epoch-25 segmentation unfreezing, separately trained versus same-detector references, and the PanNuke author-list correction. Final figure integration also clarifies that the proposed point connection is Figure 2, while Figure 1 shows measured outputs.

## Remaining issues

**No change is required for submission based on this review.** The report's remaining experimental tasks—candidate precision, full mask comparison, longer numerical control and complete cost profiling—are accurately stated project status, not omissions from the required update. The English PDF is the course submission; the Chinese companion and guide are supporting group deliverables and were not the target of this ten-page English submission audit.
