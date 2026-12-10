# Independent technical report review — initial source pass

Reviewer: `/root/final_report_review`. Date: 2026-12-10. The reviewer did not author the report, generate its figures, edit report prose, connect to remote machines or run scientific experiments. Final PDF review is pending the main agent's notification.

## Assignment coverage in the initial draft

| Required question | Initial assessment | Evidence in draft |
|---|---|---|
| Problem formulation and motivation | Substantively answered | Separate mask/class per nucleus, effect of merges/misses on counts, PanNuke's Dead class and three proposal aims |
| Current technical approach and choices | Substantively answered | Spatial UNI grids, RGB/fusion rationale, Gaussian focal center objective, local peak decoding, supplementary selection, Hungarian mask costs/losses and same-K proposed comparison |
| Challenges and responses; changes from original plan | Substantively answered | Language/synthesis redirection, presence/location/duplication, calibration transfer, numerical warmup, computational cost |
| Results, deliverables and proposal expectations/gap | Substantively answered | Protocol-separated mask/center tables, measured gains/losses, incomplete precision target, pending point-to-mask experiment |
| Future work and feasibility | Substantively answered | Aim-linked remaining weeks, numerical control, candidate selection, single-view prototype, conditional paired mask experiment, practical targets and fallback |

The source uses the requested ACM manuscript class, names all four group members, and has a separate cover. Page count, actual figure legibility and final layout cannot be certified from source alone.

## Requested precision improvements

1. Hungarian cost term `+5 Dice` should be explicitly named **Dice loss**. The implementation uses one minus smoothed Dice, and positive Dice similarity would have the opposite optimization meaning.
2. Add one explicit statement that class-aware PQ matches within class; mislabeling creates a false negative in the reference class and a false positive in the predicted class. This directly answers the teacher's metric clarification.
3. Retain the proposal's segmentation-encoder unfreezing at epoch 25 in the future full-mask schedule.
4. Clarify the quality-selected paired-control row compares separately trained detector variants after the same calibration; preservation/supplement compares one frozen detector against its original output.
5. Confirm the PanNuke Extension author list rather than borrowing the original 2019 PanNuke authors; a verified first-author-plus-et-al entry is preferable to an unverified full list.

## Scientific checks performed

- Center focal equation and class/mask decoding inspected against preserved `proposal_p3_utils.py` and setmask matching/decode source.
- Hungarian costs and training loss coefficients 2/5/5, no-object weight 0.1, tissue coefficient 0.1 agree with implementation.
- The report distinguishes mask IoU > 0.5, interior Dead geometry recall, typed recall, point radius matching and point precision.
- The report retains historical three-split, fold1-to-fold2 mask development and fold1-internal center-development roles; repeated-development and sparse-label restrictions are stated.
- Preliminary set-query failure is reported separately from proposed same-K point initialization; no completed point-to-mask performance is claimed.
- Stage 1–10 evidence is represented through motivated selected results, with recent D39/P40 findings integrated into the earlier instance-generation story.

Final review will inspect the completed PDF with page-specific five-question coverage, count the cover/references within ten pages, and assess figure/text readability. No final approval is issued yet.

## Follow-up source verification

All five requested precision improvements were checked in the revised source: Dice loss wording, within-class PQ/mislabel errors, epoch-25 unfreezing, separately trained versus same-detector references, and verified Gamper et al. citation. Selected D39 counts/rates and the default/deterministic trajectory summaries agree with the preserved JSON. No remaining source-level scientific blocker was identified in this pass; PDF layout and final figure checks remain pending.
