# D39 Frozen Design: Extra-Point Mask Attribution, Calibration Transfer & Preserve-then-Supplement Diagnostic

Date: 2026-12-03
Status: Frozen before execution
Compute: Expanse CPU (`shared` partition, 4 CPUs, 8 GiB, 2h ceiling, <= 8 CPU SU, 0 GPU SU)
Data scope: Fold 1 only (240 P36 training images split 120/120; 522 fold-1 development images, 12,250 annotated nuclei, 145 interior Dead nuclei). No fold-2/fold-3 test access. Zero detector forward passes.

## 1. Motivation (Directly Following P38)

P38 showed two unresolved gaps when replacing original predictions with calibrated low-score candidate groups across 15 mirrored shifted alignments:
1. In translation-trained detectors (`P15_J`), six-feature logistic quality scoring cut 676/377 extra points versus support-only filtering and raised precision to 71.99%/70.17%, yet remained below the 75% floor (versus 86.31%/85.34% on the training selection split) and deleted valid candidates such as Colon 1482 Dead nucleus 10.
2. In all-layer detectors (`P22_M`), support-only filtering reached 75.86%/73.48% precision with 92/89 interior Dead matches, whereas quality scoring added 984/175 extra points and deleted accurately localized original detections such as Lung 1037 nucleus 78 (0.25 px from annotated center).

D39 reuses the frozen P36 point records, frozen P38 selection models, and native PanNuke fold-1 instance masks (`fold1/inst.npy`, `fold1/type.npy`, `fold1/images.npy`) to measure three concrete mechanisms before any new training or feature engineering.

## 2. Inputs & Integrity Guards

All inputs are SHA-256 verified before any diagnostic calculation:
- P36 preserved results: `p36_20261119_01/results/{model}` for all 8 models (`P22_C/M`, `P15_C/J` x seeds `19/1`).
- P38 preserved selection rules and per-image counts: `p38_20261120_01/results/{model}/selection.json` and per-decoder JSONs.
- PanNuke fold-1 arrays: `images.npy`, `inst.npy`, `type.npy` verified against `DATA_SHA`.
- Exact 1-to-1 verification that `gt_objects(inst[i], typ[i])` reproduces every object `(cls, center_y, center_x, interior, area)` in P36 `objects.csv` on all 240 training and 522 development images, and exact replay of all 5 P38 decoder counts on every image.

## 3. Fixed Measurements

### Part 1: Native-Mask Attribution of Every Extra Point (522 Dev Images, 5 Decoders)
For each unmatched point `(y, x)` (rounded and clipped to `[0, 255]`):
1. `in_unmatched_gt_mask`: falls inside a native GT nucleus mask (`inst[iy, ix] > 0`) that has no matched point under that decoder (displaced in-mask detection; record distance to annotated center and unique unmatched nuclei covered, overall and interior Dead).
2. `in_matched_gt_mask`: falls inside a GT nucleus mask already matched by another point (duplicate in-mask peak).
3. `outside_mask_near_unmatched`: `inst[iy, ix] == 0` and within 6 px Euclidean distance of an unmatched GT nucleus center.
4. `outside_mask_background`: `inst[iy, ix] == 0` and > 6 px from every unmatched GT center (true background false positive).

### Part 2: Train-Select (120 imgs) vs Development (522 imgs) Calibration Transfer
On identical `low_score_groups` (mirror fill, floor 0.1, radius 4 px) and P38's frozen 6-feature logistic model:
- Compute exact ROC-AUC and Average Precision (AP) on `train_select` (120 imgs) vs `development` (522 imgs) for `support_fraction`, `maximum_score_logit`, and `p38_calibrated_quality` against both `matched_r3` and `in_any_gt_mask`.
- Compute binned reliability tables by P38 quality score deciles, support counts `1..15`, and max raw score deciles, reporting train-select vs development match rates and in-mask rates.

### Part 3: Preserve-then-Supplement Diagnostic & Zero-Leakage Marginal-Utility Rules
Always retain 100% of `original` predictions (`score >= 0.5`, white fill, trained alignment). Define the supplementary candidate pool as `low_score_groups` whose Euclidean distance to the nearest `original` point is strictly greater than `dedup_radius` (primary `4.0` px; sensitivity `3.0` px).
- Label each supplementary group `y = 1` iff it wins 3-px 1-to-1 matching against the **originally missed** GT nuclei in that image.
- Fit ridge logistic models (`RIDGE = 1.0`, identical Newton solver) strictly on the 120 `calibration_images` supplementary groups:
  - `marginal_6f`: the exact 6 P38 group features.
  - `marginal_7f`: the 6 P38 features plus `min_dist_to_original_px` (clipped at 32.0 px).
- Select cutoffs strictly on the 120 `selection_images` maximizing combined `original + accepted_supplement` F1 subject to combined precision `>= 0.75` (primary) and `>= 0.80` (conservative transfer guard), plus support-only supplementary selection (`preserve_support_75`, `preserve_support_80`) and P38 quality supplementary selection (`preserve_p38q_75`, `preserve_p38q_80`). All rules are persisted to `selection_complete.json` before opening development records.
- Evaluate all frozen rules unchanged on the 522 development images (including paired `admission()` checks and gained/lost counts vs `original`), and record descriptive Pareto sweeps over supplementary support/quality/marginal-score thresholds.

### Part 4: Fixed-Image Visual Audit (8 PNGs + Case JSON)
Render 4-panel comparisons for `P22_M_s19` and `P15_J_s19` on the 4 fixed images `(178, 776, 1037, 1482)` color-coding extra points by native mask attribution (orange = in unmatched GT mask, magenta = duplicate in matched mask, red = outside all GT masks), and export exact case records for Colon 1482 Dead nuclei `7, 10, 51, 55` and Lung 1037 nucleus `78`.
