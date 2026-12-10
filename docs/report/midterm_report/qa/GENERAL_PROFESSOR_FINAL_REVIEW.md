# Independent final review: general CS–BME professor

Review date: 2026-12-10. Reviewed the revised English manuscript as a technically literate reader without project background or deep-learning specialization, against the twenty questions in my initial review. Inspected every page of the actual rendered PDF. No manuscript sources were modified; no remote connection or scientific experiment was performed. Experiment numbers and external bibliography metadata were not independently revalidated in this reader review.

## Reviewed version

- PDF: `midterm_en.pdf`
- PDF SHA256: `6a3f979d1f73a63ca986da23191e76770feb43b7e149fc908bf429041e67d111`
- Corresponding TeX SHA256: `deb4d13e0bab3182911188dda7837698f8014dbbf1c37ca3846d05dbf75963b6`
- Page count: **10**, including cover and references.
- Local inspection evidence: `qa/general_professor_final_pages/page_01.png` through `page_10.png`, plus extracted text and `reviewed_identity.json`.

This assessment binds those file versions. Later definition or layout edits require a final identity/delta check; they are not automatically included in this review.

## Decision

**No substantive reader-comprehension blockers remain.** The revised report provides a self-contained problem/motivation, implemented approach and rationale, changes from the initial plan, honest results/deliverables versus targets, and a relative future schedule with gates and fallback. A general CS–BME professor can now explain why the project focuses on Dead nuclei, why the team pivoted, what a query does, how a center could help, what works today, what has failed, and what must still be demonstrated.

The cover lists Zhiyu Song, Yuchen Ai, Xinhao Jin and Jax Jian, with no TA. The ACM manuscript layout and ten-page limit are satisfied in the inspected PDF. The author roster was not independently checked against course records.

## Resolution of the original twenty questions

| Initial question | Status in revised PDF |
|---|---|
| 1. Biomedical reason to prioritize Dead nuclei | Resolved: page 2 connects missing apoptotic/necrotic appearances to underestimating the image's cell-death component; the aim is reliable measurement. |
| 2. Observed difficulty of this class | Adequately addressed: sparse class, small size and fragmented predictions are named; Figure 1 supplies a concrete failure. |
| 3. Original proposal and pivot | Resolved: page 2 gives language/synthesis → limited benefit and object failures → spatial initialization. |
| 4. Why centers could improve masks | Resolved: page 2 explains location/local features and the remaining decoder boundary/class task; the nucleus-20 counterexample makes detector coverage risk explicit. |
| 5. Definition of a query | Resolved before specialist implementation detail: one object hypothesis producing a mask and class/no-object decision. |
| 6. Current usable complete system | Resolved early: CellViT-UNI is usable; center selection and query decoding remain separate research components. |
| 7. Decoder implementation status in Figure 2 | Resolved visually: common decoder now has a solid outline; point interface and matched control remain dashed. |
| 8. Outcomes versus targets | Resolved: Table 3 gives recall, precision, precision loss and integration/cost status. It does not imply all candidate gates have passed. |
| 9. Meaning of PQ | Resolved: 0–1 direction and object/boundary meaning are explained, and the gain is identified as absolute PQ. |
| 10. PQ gain with recall loss | Resolved explicitly on page 7. |
| 11. Comparability of Table 2 rows | Adequately addressed by separate matched-control wording, method/contrast labels and original-versus-added precision discussion; an explicit no-cross-row-ranking sentence remains useful. |
| 12. Paired seed notation | Resolved: page 4 defines seed and pair ordering; the first raw-mask counts are written as separate values rather than a fraction. |
| 13. Translation/alignment terminology | Resolved: training shifts and inference shifted inputs are distinguished, with encoder-tile alignment explained. |
| 14. Three-pixel rule versus nuclear presence | Resolved: page 4 calls it a frozen location criterion and explicitly distinguishes points inside a nucleus but outside that radius. |
| 15. Cohort meaning and limits | Resolved: repeated historical test fold is disclosed; reused/sparse development evidence is distinguished from broad tissue reliability. |
| 16. Headline uncertainty | Adequately addressed: three split-wise paired-image intervals are supplied, including one crossing zero. Explicitly labeling their split order would improve traceability. |
| 17. Cost feasibility | Resolved as pending evidence: the report states profiling is needed and makes single-view latency/memory checks precede full experiments. The reason for independent encoders could be expanded, but feasibility is not claimed. |
| 18. Sufficient mask prototype | Adequately addressed: target handling, capacity, raw masks and retention/assignment losses must be checked; prototype thresholds are explicitly still to be fixed before training. |
| 19. Schedule and fallback | Resolved: schedule is explicitly a relative six-week plan, and the baseline/diagnostics deliverable survives prototype failure. |
| 20. Relevance of side controls | Adequately addressed: page 6 groups controls by scale conventions, conflicting feature learning and classification. Low-level details remain optional reading. |

## Residual issues and precise suggested fixes

There are **no blocking changes required** for this general-professor review. These improvements would make the final document easier to read or audit:

1. **Label the split-wise intervals (page 6, lines 303–304).** The intervals are given consecutively without explicit split labels. If the listed order is verified, add “for configurations 1/2/3, 2/1/3 and 3/2/1, respectively.” This prevents readers from assuming a pooled interval or guessing which configuration crosses zero. Do not label an order without checking it.

2. **Clarify Table 2's separate comparisons (page 8).** Add “Rows use separate matched controls and are not a common leaderboard,” or equivalent plain wording. Existing captions and text already support the correct interpretation, so this is an emphasis improvement rather than a correction of a false claim.

3. **Define F1, BCE and Dice briefly at first use (pages 5–6).** For example, “F1, the harmonic mean of point precision and recall,” and “binary cross-entropy (BCE) penalizes pixel errors; Dice loss penalizes mask-overlap error.” These terms remain the main unnecessary burden for a nonspecialist. BF16/FP32 could also be described as reduced/single-precision inference in Table 2 if space permits. A full tutorial is unnecessary.

4. **Reduce the Aim 1 float interruption (pages 8–9) if it can be done without destabilizing the layout.** The “Aim 1: completed diagnosis” paragraph begins at the bottom of page 8, then Figure 4 and Table 3 occupy most of page 9 before the sentence resumes with “evaluator…”. Prefer placing both floats before the Aim 1 paragraph or keeping that short paragraph together. This is an optional flow improvement; all content is present and legible.

5. **Optional terminology polish.** “Fine-tuned” and “frozen” can be glossed once as updating model weights and then keeping them fixed. The central hypothesis is now understandable without knowing these terms, so this is not a material issue.

## Actual PDF flow and legibility

All four figures remain large enough to inspect the biological examples, outlined objects, point markers and numerical labels. Figure 2's arrows and implemented/planned distinction are clear. Figure 3's axes and seed legend are legible. Figure 4's support/marginal distinction is now explained in its caption, and the precision bars visibly show the tradeoff. All three tables fit the manuscript width; the status table is readable. Equations, citations and the references section render without clipping or overlapping visible text.

Ordinary paragraph continuations around floats occur on pages 3 and 5. The most distracting interruption is the Aim 1 paragraph noted above; it does not prevent comprehension. The introduction now provides the needed conceptual bridge before the technical sections, and the ending gives a concrete outcome even if integration fails.

## Final identity followup

If only short F1/BCE/Dice definitions, interval labels or float placement are added, check the resulting PDF remains at most ten pages and re-inspect changed pages plus the final page. Record new PDF/TeX hashes. If scientific results, target wording or architecture status change, review those deltas explicitly before carrying forward this decision.

## Final rebuilt PDF acceptance — 2026-12-10

The rebuilt English PDF was read directly and pages 4–10 were independently rendered and inspected, covering altered explanations, Figure 2, both results tables, Figure 4, the status table, the complete milestones and bibliography. Identities were calculated from the files and match `qa/FINAL_PDF_IDENTITIES.json`:

- Final PDF SHA256: `9ccbb737c8155cb9c9373c69020b144da37392ca94952595f1b82302f4550d2d`
- Final TeX SHA256: `f1cbf7f38e7931f915f5a174f877815fee8aa3cb5563665a896ad71fefb8e96e`
- Final English page count: **10**.
- Inspection pages: `qa/general_professor_final_delta_pages/page_04.png` through `page_10.png`.

**Accepted for the general CS–BME reader review, with no remaining material blockers.** The final version preserves the resolutions of the original twenty questions and resolves the concrete residual suggestions:

- Page 5 now defines F1 as the harmonic mean of recall and precision, expands BCE, and explains the role of Dice loss.
- Page 6 explicitly ties the three Dead-PQ intervals to the listed train/validation/test assignments.
- Page 8 tells readers to interpret each Table 2 row as its own matched comparison.
- Page 9 places the status section after Figure 4 and keeps the complete Aim 1 paragraph below the status table. The previous interruption is gone.
- Page 10 begins cleanly with Aim 2, continues Aim 3 and the fallback, and includes all eleven bibliography entries. The bibliography and its links remain legible without clipping or collisions.

Figure and table labels, equations and the implemented/planned architecture distinction remain readable on the altered pages. The target/status statements still honestly identify the precision failures and pending integration/cost evaluation. Optional glosses for fine-tuned/frozen or BF16/FP32 are not necessary for acceptance. No source changes, external bibliography validation, remote activity or scientific experiments were performed during this followup.
