> **2026-12-09 — Stage report 10 expanded and verified.** Detailed English and Chinese reports each contain 53 pages, with a seven-page Chinese reader. The report explains translation training, full-depth adaptation, intermediate maps and interpolation, offset readout, sixteen alignments, low-score selection, candidate quality, progressive unfreezing and retention-plus-supplement diagnosis. It includes the completed P34 fourth run, native statistical charts and fixed-object coordinates. P40 four 130-epoch endpoints and D39 eight-detector results are complete. [Reports and reproducible sources](docs/report/stage_report_10/README.md).

> **2026-12-09 — P40 and D39 complete; numerical trajectory control measured.** P40 completed four130epoch last-model runs, all preservation checks and48fixed PNGs. Progressive versus one-step all-layer unfreezing changes interior Dead matches by -2/+6, total matches by -480/-347, and extra points by +202/+260; the frozen paired decision is false. D39 CPU job56340795 completed0:0, with100preserved files/eight detectors/eight fixed figures verified. Mask attribution and marginal-utility analysis separate nuclear presence, center localization and addition quality. A separate numerical control with identical initial states and augmented batches first diverges at update8 under default algorithms; deterministic algorithms preserve10update identity. P34 all-layer seed1 evaluation is complete. [Detailed English/Chinese reports and Chinese reader](docs/report/stage_report_10/README.md); [raw decisions and analyses](docs/results/p40_d39_2026-12-09/README.md). No new formal training or test-fold evaluation.

> **2026-11-21 — Stage-nine report revised:** Detailed English and Chinese reports now explain P15, P22, D32, D33, P34, P35, P36, D37 and P38 separately, with larger text, native statistical charts and enlarged fixed-object comparisons. The Chinese reader explains scores, coordinates, matching and candidate selection through examples. Current progress is P35/P36/P38 complete, with P34 all-layer seed 1 still awaiting full evaluation. [Reports, sources and evidence](docs/report/stage_report_9/README.md).

> **2026-11-20 — P38 completed: candidate quality helps translation-trained detectors, with a remaining precision gap.** After P36/D37 separated alignment-sensitive from low-score misses, P38 fixes a six-input logistic candidate-quality model and a support-only control on the same preserved point groups. The 240 training images are split by image number hash into 120 for calibration and 120 for rule selection; all eight rules are persisted before development records are opened. Two seeds, last checkpoints and the original three-pixel one-to-one decision remain fixed. CPU job **55918618** was submitted once at 2026-11-21T03:16:15Z (November 20, 22:16 EST): four cores/8 GiB/two hours, no GPU or detector forward pass; COMPLETED/0:0 in 291 seconds on exp-1-27. All eight models, eight fixed-image PNGs and 140 outputs passed preservation; 31 node tests and 192 independent analytical checks passed. Quality filtering removes 676/377 extra points versus support-only filtering in the translation-trained detectors, giving precision 71.99%/70.17%. Against calibrated paired controls, Dead recall rises by 0.08276/0.09655 with positive intervals; the original 75% precision condition remains unmet. Full results and coordinates are preserved. [Bilingual analysis, Chinese reader, frozen method, image and receipt](docs/results/calibrated_consensus_p38_2026-11-20/README.md).

> **2026-11-20 — P36 completed; D37 diagnosis and stage-nine reports.** All eight P36 scientific computations completed; preservation-only job 55895127 recovered one failed save. Eight collections, 242 preserved files and all paired decisions were verified. At training-selected threshold 0.2, the translation-trained detectors match 101/99 of 145 interior Dead nuclei versus 44/44 at 0.5, with precision 66.04%/66.50%. All-layer consensus matches 99/89 interior Dead nuclei; the original two-seed criteria remain unmet. D37 replays all three decoders image by image and partitions misses into alignment-sensitive, low-score, competing and absent-near-center records. It adds eight fixed-image figures and measured case scores. [Analysis and evidence](docs/results/alignment_results_2026-11-20/README.md); [English, Chinese and illustrated Chinese stage-nine reports](docs/report/stage_report_9/README.md).

> **2026-11-19 — P34 and P35 results; P36 submitted.** P34 (offset readout on frozen P22 detectors; three of four tasks completed, the fourth stopped at its first-epoch time guard): moving each predicted point gains 158–172 matches and loses 158–182 on the 522 development images of each detector; the readout places the center within three pixels for 99.4%–99.8% of nuclei on training images and for 71%–81% on development images. The frozen detectors match 96.0%–98.2% of nuclei on training images and 56.1%–64.6% on the same images moved by (5, 3) pixels. P35 (four frozen P22 detectors at sixteen alignments to the 16-pixel patch grid, array 55867961, all COMPLETED): nuclei at least 24 pixels from every border of the training images are matched at 97.4%–99.2% at the trained alignment and at 67.1%–72.6% at the fifteen others; on development images both figures are 61%–68%. Of 7,014 development nuclei, 11%–14% are matched at no alignment, 26%–38% at all sixteen and 51%–61% at some. Averaging the sixteen score maps at the threshold 0.5 keeps 9%–15% of nuclei; the primary criteria of P34 and P35 are not met. P36 records eight frozen detectors (P22 and P15, including the translation-trained P15 detector) at sixteen alignments with two fills, selects a score threshold and a consensus rule on shifted training images before any development image is read, and applies them unchanged: array **55892877**, eight tasks, each 32 cores/64 GiB/8 hours on the CPU allocation, submitted once at 2026-11-19T21:51:49Z. The project GPU allocation stood at 1,821 of 1,900 SU. [Bilingual analysis, figures, frozen design and receipt](docs/results/alignment_p34_p36_2026-11-19/README.md).

> **2026-11-18 — Structure analysis of misses; center-offset readout P34 submitted and running.** An exclusive partition of the D32 records assigns each interior Dead nucleus to one of five outcomes. On the development images, 49.7% of 1,740 observations are matched, 11.0% respond above the threshold inside the nucleus with the peak beyond the three-pixel matching radius, 11.5% respond weakly and 27.8% do not respond; on the selected training images 96.1% of 7,872 observations are matched and the displaced pattern occurs 3 times. Matched points lie on the annotated center in training images (median 0.0 px) and 1.41 px away in development images. In every model, about 60–66% of all unmatched points lie inside an annotated nucleus that holds no matched point. A calculation on the implemented loss shows that the loss-optimal peak score falls below 0.5 once the center position is uncertain by more than about 0.95 px. P34 keeps four completed P22 detectors frozen and trains a 73,986-parameter offset readout on their last feature map, with and without random translation; the original, moved and moved-and-merged decoders are compared on identical retained points. The project GPU allocation stood at 1,818 of 1,900 SU with up to 83 SU of queued jobs from other members, so P34 runs on the CPU allocation in single precision: array **55855798**, four tasks, each 32 cores/64 GiB/10 hours, submitted once at 2026-11-18T19:31:05Z and running since 19:31:54Z. All tasks passed 44 node checks and the zero-offset identity check on the real detectors. [Bilingual analysis, theory, frozen design, figures and receipt](docs/results/center_offset_p34_2026-11-18/README.md).

> **2026-11-18 — D32 recovered and D33 completed.** D32 job 55839400 completed twelve-model diagnosis and preservation (880s, 180 PNGs). D33 job 55839942 tested fixed sigmoid/interpolation order on the saved eleven-image development set (237s, CPU only, 180 additional PNGs); 21 node checks and all original count replays passed. It adds 2–13 Dead matches per model with increased extra predictions and lower selected-image precision. Original full-development rules are retained. [Bilingual analysis, object records, figures and actual receipts](docs/results/center_diagnostics_recovery_2026-11-18/README.md).

> **2026-11-17 — P31 completed; intermediate-map diagnostic submitted.** All four P31 tasks completed 130 epochs (COMPLETED/0:0). The latest native-label audit separates within-mask center displacement from weak center response. D32 fixes twelve existing P22/P29/P31 models and the original data roles, decoder and seeds; D32 job **55825240** was submitted once at 21:44 EST, requesting one V100/4 CPU/32 GiB/4 hours; initial state PENDING/Priority. It will retain actual coarse/fine logits, peak decisions and one-pixel shift responses. [Analysis, bilingual plans and preserved result figures](docs/results/center_diagnostics_2026-11-17/README.md).

> **Stage report 8 (2026-11-17):** [English report, detailed Chinese report and Chinese reader](docs/report/stage_report_8/README.md), covering P27–P31 and verified final P31 development results.

> **2026-11-16 — P30 complete; P31 submitted and running.** Four P30 models completed 130 epochs, last-checkpoint evaluation and preservation. Middle-twelve adaptation adds 7/15 interior Dead matches and 648/516 all-nucleus matches, removing 215/254 unmatched points; both original decisions are false. We verified 117 small artifacts including 48 final PNGs. P31 adds eight fixed GroupNorm modules to the original point decoder while retaining last-twelve encoder updates. LM1 and V100 each passed 131 focused checks; actual hardware acceptance 55792375 completed in 369 seconds. Formal array **55792463** was submitted once at 2026-11-17T03:05:58Z: C19/G19/C1/G1, four independent 130-epoch runs, concurrency two, each 1 V100/4 CPU/32 GiB/12 hours. C19/G19 were running and C1/G1 waiting at 03:44 UTC. [P20–P30 detailed bilingual LaTeX reports, Chinese reader, large real-image comparisons and P31 receipt](docs/results/p30_p31_2026-11-16/README.md).

> **2026-11-15–16 — P29 reviewed and preserved; P30 submitted.** Four P29 models completed 130 epochs and development evaluation. First-six plus last-six updates add 16/13 interior Dead matches and 283/165 total matches, removing 65/64 unmatched predictions; both original decisions are false. CPU recovery 55745860 preserved all 23 experimental seed-1 files, including independently verified checkpoints. P30 middle-twelve versus last-twelve passed CPU and V100 acceptance (121 focused checks each plus all hardware gates). Formal array **55746187** was submitted once at 2026-11-16T03:54:47Z: C19/M19/C1/M1, concurrency two, each 1 V100/4 CPU/32 GiB/11:52:00, 130 epochs. All four were PENDING/Priority at 04:22:29 UTC. The combined GPU envelope is 48.049722 hours within 48.5 hours. [Full-stage bilingual LaTeX reports, 61 result/analysis PNGs, four acceptance previews and actual receipt](docs/results/p29_p30_2026-11-15/README.md).

> **2026-11-14 — Complete research progress, 103 slides.** The updated [progress PDF](Presentations/progress/PanNuke_Progress_2026-11-14.pdf) covers baseline reproductions, early research, E1–E19, frozen point probes, P3–P29, and recorded failures and recovery attempts. Each experiment explains its question, tested change, measured result and interpretation. Fixed examples trace gained, lost and missed nuclei. The local editable PPTX contains English speaking notes and Chinese explanations on every slide. [Full slide-to-source index](docs/results/PROGRESS_EXPERIMENT_INDEX_2026-11-14.md). P29 execution state is dated November 14, 16:08 EST.

> **2026-11-14 — P28 reviewed; P29 submitted.** Four P28 runs completed 130 epochs; 500 source files and 98 small payloads, including 48 final PNGs, were verified. Alternating encoder blocks added 528/273 total matches and 2/−1 interior Dead matches; both original decisions failed. P29 compares the first six plus last six blocks with the last twelve at equal capacity. LM1 and V100 acceptance passed 114 focused tests. Formal array **55735733** was submitted once at 14:31 EST: four 12-hour V100 tasks, concurrency two, maximum 48 GPU hours; all were PENDING/Priority at 14:36 EST. [Analysis, figures and receipt](docs/results/p28_p29_2026-11-14/README.md).

> **2026-11-12 — P27 reviewed; P28 prepared.** Early-block adaptation improved paired development coverage and precision in both seeds, with 6/15 additional interior Dead matches. The original two-seed rule did not pass. P28 keeps the 12-block budget and distributes updates across depth. LM1 passed 107 focused tests. Expanse GPU accounting stopped the attempt before submission. [Analysis, figures and status](docs/results/p27_p28_2026-11-12/README.md).

> **2026-11-12 — P26 reviewed and P27 submitted.** P26 completed four 130-epoch runs. The fixed weight anchor added two interior Dead matches per seed and reduced overall recall and precision. P27 compares the first and last 12 UNI blocks at equal trainable parameter counts. Expanse accepted formal array **55702167** (four 12-hour V100 tasks, concurrency two) after 102 focused CPU checks and V100 smoke 55702061. [Analysis, figures and receipt](docs/results/p26_p27_2026-11-12/README.md).

> **2026-11-10 — P25 reviewed; P26 submitted:** P25 completed four 130-epoch runs. Overall recall and precision improved, while Dead recall of .524138/.517241 and precision of .744371/.742446 fell below the original criteria. The 114 verified small files include 48 final PNGs; 485 source files also matched. P26 tests a fixed constraint toward pretrained parameters on the original last-12-layer control. The full CPU suite (1,096 passed, 3 skipped) and V100 validation 55661530 passed. Formal array **55663583** was submitted once at 13:14 EST: four 12-hour tasks, concurrency 2, at most 48 GPU hours, initially pending. [Analysis, figures and receipt](docs/results/p25_p26_2026-11-10/README.md). These are repeated fold-1 point-development comparisons.

> **2026-11-09 — P24 closed; P25 submitted:** P24 four130epoch runs completed; original two-seed gate failed despite consistent precision gain.126smallfiles/48finalPNG/479source verified. P25 fixed full24 layerwise adaptation passedCPU1086/3 andV10055635543(422s);formal **55635726** submitted once03:59EST,four12h tasks,concurrency2,max48GPUh. Tasks0/1RUNNING,2/3PENDING at firstcheck; submission is not completion. [EN/ZH/reader,rawresults and receipt](docs/results/p24_p25_2026-11-09/README.md). Reusedfold1 point development,notPQ/test.

> **2026-11-06 — P23 closed; P24 prepared:** Final raw P23 results reproduce EMA Dead gains+.006897/+.020690; both original gates fail. D24 partial object diagnosis shows weak local response dominates misses. Higher encoder-rate P24 retains last12 and the original gate; CPU1055passed/3skipped plus71 focused checks. Expanse source sealing is in progress; no job receipt yet at this checkpoint. [EN/ZH analysis, final examples and current submission state](docs/results/p23_p24_2026-11-06/README.md). Reused fold1 point development, not PQ/test.

> **2026-11-04 — P22 closed;P23 submitted:** P22 all24 improves Dead recall by+.124138/+.137931 (positive paired intervals),but finalDead.586207/.565517 andprecision.728448/.733636 fail the original gates. Exact recipe closed. P23 tests fixed.999EMA on the original last12 shared trajectories,seeds19/1. CPU1029passed/3skipped plus17 storage checks;V10055536183PASS;formal **55538967**,0-1%2,1V100/4CPU/32GiB/12h each,24GPUh. Submission is not completion;reusedfold1 development,notPQ/test. [Analysis, figures, validation and receipt](docs/results/p22_p23_2026-11-04/README.md).

> **2026-11-01 — P21 closed; P22 submitted:** P21 four 130-epoch runs completed (COMPLETED/0:0) after the Lustre recovery; 70 small payloads and 438 sealed-source hashes verified. Original two-seed gate failed: Dead A−C +.006897/−.034483, absolute Dead .448276/.448276, precision .699284/.696585; close the fixed five-class auxiliary recipe. P22 tests full-depth UNI adaptation (arm M: all 24 blocks trainable at the original rates) against the original last-12 control C, C/M × seeds 19/1, original cohort/loss/decoder/last checkpoint/gate. Full CPU 1002 passed, 3 skipped, 19073 warnings in 412.12s (0:06:52); V100 validation 55468892 COMPLETED/0:0 in 991 s with C/P3 parity, M depth witnesses, AMP, reload and strict readiness; 1.5x safety 7.0662/9.6372 h. Formal array **55469245** submitted once at 2026-11-01T14:19:48.884174Z: 0=C19/1=M19/2=C1/3=M1, concurrency 2, 1 V100/4 CPU/32 GiB/16 h each, 64 GPUh hard envelope (C self-limits at 12 h). Submission is not completion. [EN/ZH/reader](docs/results/p21_p22_2026-11-01/README.md), [validation/receipt](docs/results/p21_p22_2026-11-01/P22_SUBMISSION.md). Reused fold1 point development, not PQ/test; no masks/PhaseB/menu.

> **2026-10-31 — P21 storage recovery:** Three tasks failed before training during Lustre quota RPC timeouts; A19 continues. CPU admission55450367 gates new array55450368 (C19/C1/A1 only, concurrency1, 10h/16GiB each), preserving frozen science and running A19. Underlying storage instability remains external; submission is not completion. [Investigation, resource sizing and limits](docs/results/p20_p21_2026-10-30/P21_STORAGE_RECOVERY_2026-10-31.md).

> **2026-10-30 — P21 startup recovery:** Original C19 failed before training after a transient Lustre quota query error (37s, exit5); three unstarted tasks were held and replaced. Bounded fail-closed quota checks passed 28 focused tests and live storage/admission checks. Replacement array **55440148** preserves the frozen scientific snapshot, four 130-epoch runs and fixed point examples; concurrency2. Submission is not training completion. [Recovery evidence](docs/results/p20_p21_2026-10-30/P21_RECOVERY_2026-10-30.md).

> **2026-10-30 — P20 closed; P21 submitted:** P20 four130epoch runs completed with42small payload/source checks and426sealed-source checks. Original two-seed gate failed despite Dead gains+.089655/+.041379; close fixed512recipe. P21 training-only semantic-center auxiliary C/A×19/1,original256/cohort/loss denominator/last checkpoint/gate. V10055416052COMPLETED0:0/746s,actual control/learning/AMP/reload/visual checks passed; fullCPU 968 passed, 3 skipped, 19073 warnings in 1426.74s (0:23:46). Formal array **55416129**,four130epoch tasks,concurrency2,max48GPUh,submitted once. Submission is not completion. [EN/ZH/reader](docs/results/p20_p21_2026-10-30/README.md),[validation/receipt](docs/results/p20_p21_2026-10-30/P21_SUBMISSION.md). Point examples auto-save at final checkpoint; smoke previews are one-epoch fit-only. Reused fold1 point development,notPQ/test; no masks/PhaseB/menu.

> **2026-10-28 — P19 closed; P20 submitted:** P19 four130epoch runs completed; original Dead B−C gate failed both seeds (−.062069/0). Close fixed effective32 recipe. P20 input256/512, effective16/physical4: fullCPU 950 passed, 3 skipped, 19073 warnings in 646.58s (0:10:46); original smoke55343640 failed the U24hour timing guard, followed by resource-only C12/U36 redistribution with unchanged96GPUhour total. Third validation55357273 passed after the separately frozen1GPUhour validation budget amendment;55356965 TIMEOUT remains preserved. Formal arrays **C55357457 / U55357476**, combined concurrency2, four fresh130epoch runs. Validation actual acceptance increased from.5 to1GPUhour after the recorded849second TIMEOUT; formal96GPUhours unchanged. Submission is not completion. [EN/ZH reader](docs/results/p19_p20_2026-10-27/README.md), [actual validation/resource amendment/receipts](docs/results/p19_p20_2026-10-27/P20_SUBMISSION.md). Reused fold1 point development, notPQ/test; no automatic PhaseB/masks/menu.

> **2026-10-27 — P18 closed; larger-batch P19 submitted:** All four P18 130-epoch runs completed; both original gates failed (Dead H−C −.006897/+.020690). Fitting coverage improved without qualified rare-class transfer. V100 validation55326654 passed; fitting-only microbatch16 improved measured throughput12.27% over4. Formal effective16/32 ×seeds19/1 array55326699 submitted once, concurrency2, max48GPUh; submission is not completion. [Detailed EN/ZH/Chinese reader](docs/results/p18_p19_2026-10-27/README.md), [P19 protocol](docs/results/p18_p19_2026-10-27/P19_SUBMISSION.md). Reused fold1 point metrics, not PQ/test; no automatic PhaseB/masks/menu.

> **2026-10-26 evening — P17 closed; P18 submitted:** Four P17 130-epoch runs completed/0:0; original admission failed in both seeds. The fixed scratch CNN has low fit/audit coverage despite high precision. Independently frozen RGB residual P18 passed V100 smoke 55310632 and formal array 55311007 was submitted once (C/H x19/1,concurrency2,max48GPUh). Submission is not completion. Reused fold1 point metrics are not PQ/test evidence; no automatic masks/PhaseB/menu. [P17 results](docs/results/PROPOSAL_P17_RESULTS_2026-10-26.md), [P18 protocol](docs/results/PROPOSAL_P18_SUBMISSION_2026-10-26.md), [中文分析](docs/results/RESEARCH_REVIEW_2026-10-26_EVENING_ZH.md), [中文导读](docs/results/RESEARCH_READER_2026-10-26_EVENING_ZH.md).

> **2026-10-26, 11:29 EDT — P16 completed; P17 running:** All four P16 runs completed 130 epochs with exit 0:0. Original admission failed in both seeds: internal Dead recall gains +.034483/+.062069 did not satisfy the full recall/precision conjunction. Close the fixed Gaussian-regression recipe. P17 C19/K19 reached epochs 44/59; C1/K1 remained pending. These are reused fold-1 development point metrics, not PQ or test results. See [verified P16 closeout](docs/results/PROPOSAL_P16_RESULTS_2026-10-26.md). Earlier dated entries retain their historical scope.

> **Stage report 6, completed bilingual edition (2026-10-26):** [Detailed English report](docs/report/stage_report_6/stage_report_6_en.pdf), [详细中文报告](docs/report/stage_report_6/stage_report_6_zh.pdf), and [中文导读](docs/report/stage_report_6/summary_plain_zh.pdf). All three are compiled from LaTeX; charts and illustrations are drawn with TikZ/PGFPlots. Sources and build instructions are included.

# bdd26 — PanNuke Nuclei Instance Segmentation (course project 5)

> **2026-10-26 — P16 partial results, P17 submitted, stage report 6:** P16 seed 19 C/R completed 130 epochs and passed preservation/source checks. Dead matches changed from 70/145 to 75/145, with original CI [-.034091,+.131144]; this seed failed admission. Seed 1 remains running. Independent P17 passed V100 smoke 55297045, 291 node checks and strict readiness. Formal array 55297061 was submitted once at 09:08:19 EDT: four 130-epoch tasks, concurrency 2, maximum 48 GPU-hours. Submission is not completion or admission. These are reused fold-1 point metrics, not PQ/test results. No automatic Phase B, masks or menus. See [P16 partial results](docs/results/PROPOSAL_P16_PROGRESS_2026-10-26.md), [P17 submission](docs/results/PROPOSAL_P17_SUBMISSION_2026-10-26.md), and [Stage report 6: English, Chinese and Chinese reader](docs/report/stage_report_6/README.md).

Start with the [documentation and evidence audit](docs/audits/DOCUMENTATION_RESULTS_GIT_AUDIT_2026-10-26.md)
and [current results index](docs/results/README.md). The dated entries below preserve historical
execution states. The newer P16 partial result and P17 submission above supersede the documentation-only audit snapshot.

> **2026-10-26 — P15 closed; P16 submitted:** All four P15 runs completed 130 epochs (SLURM `COMPLETED/0:0`). We verified 45 files, 40 payloads, all 395 deployed-source hashes, and 520 translation records. Both original gates failed: internal Dead recall changed by −.193103/−.089655; precision rose while fit/audit coverage fell. See [P15 results](docs/results/PROPOSAL_P15_RESULTS_2026-10-26.md) and the [P3–P15 synthesis](docs/results/PROPOSAL_PROGRESS_2026-10-26.md). P16 tests direct Gaussian regression with C/R × seeds 19/1, preserving the original cohort, model, learning rate, 130 epochs, decoding, and admission gate. V100 smoke job 55287339 completed/0:0; all 258 node checks and strict readiness passed. Formal array 55287551 was submitted once at 2026-10-26T05:29:54.529735Z, with concurrency 2 and a 48 GPU-hour maximum. Submission does not mean training is complete. See the [submission protocol](docs/results/PROPOSAL_P16_SUBMISSION_2026-10-26.md). Reused fold-1 development point metrics are not PQ or test results. No automatic Phase B, masks, or menus. Earlier dated entries are historical.

> **2026-10-25 — P15 submitted:** Fixed training translation C/J × seeds 19/1; four fresh 130-epoch runs. V100 smoke job 55278688 reported COMPLETED/0:0. Strict readiness and real-control, geometry, AMP, reload, frozen-parameter, and timing checks passed. Formal array 55278753 was submitted once with concurrency 2 and a 48 GPU-hour maximum; submission is not training completion. See the [protocol](docs/results/PROPOSAL_P15_SUBMISSION_2026-10-25.md). P14 closed both gates; earlier recipes remain closed. Reused fold-1 development point metrics are not PQ or test results.

> **2026-10-25 — P14 closed; P15 validation:** All four P14 runs in array 55270432 completed 130 epochs (COMPLETED/0:0). The original gate failed for both seeds. Encoder learning rate 1e-6 raised precision, but internal Dead recall changed by −.068966/−.089655 and overall recall by −.088327/−.120082. Close this exact low-learning-rate recipe. See the [detailed results](docs/results/PROPOSAL_P14_RESULTS_2026-10-25.md). P15 independently freezes training translation at ±16 with white fill and retained-object target/count; the original encoder learning rate 1e-5, model, loss, decoding, and admission rule remain fixed. Four fresh C/J × seeds 19/1 runs were specified. The LM1 focused checks (227) passed; V100 smoke validation for job 55278688 was pending at this entry. Reused fold-1 development data are not PQ or test results. No automatic Phase B, masks, or extra menus. Earlier dated statuses are historical.

> **2026-10-25 — P14 submitted:** Fixed encoder learning rate 1e-6 versus the original 1e-5, C/L × seeds 19/1, four fresh 130-epoch runs. V100 smoke job 55270073 reported COMPLETED/0:0; all 214 node checks, exact-control parity, actual learning rate, AMP, reload, frozen-parameter, timing, and strict-readiness checks passed. Formal array 55270432 was submitted once at 2026-10-25T04:16:21.488338-04:00, with concurrency 2 and a 48 GPU-hour maximum. Submission is not training completion. See the [protocol](docs/results/PROPOSAL_P14_SUBMISSION_2026-10-25.md) and [P3–P13 synthesis](docs/results/PROPOSAL_PROGRESS_2026-10-25.md). Reused fold-1 development data are not PQ or test results.

> **2026-10-25 — P13 closed:** All four 130-epoch runs reported COMPLETED/0:0. Fixed 25% rare-positive replacement worsened audit Dead recall by .137931/.048276 despite fit recall .998476/1; both original gates failed. See the [final results](docs/results/PROPOSAL_P13_RESULTS_2026-10-25.md). P14 independently freezes encoder learning rate 1e-6 versus the original 1e-5, using the same last 12 blocks; validation/submission was pending at this entry. Reused fold-1 development data are not PQ or test results.

> **2026-10-24 evening — P12 closed; P13 submitted:** All four P12 runs completed 130 epochs, and both original gates failed (Dead recall changes −.034483/−.027586); close the fixed-dropout recipe. P13 fixed 25% position replacement from rare-positive fit images, C/S × seeds 19/1, passed real V100 smoke job 55262502. Array 55262695 was submitted once at 2026-10-24T18:41:22.310662-04:00, with concurrency 2 and a 48 GPU-hour maximum. Submission is not training completion. The original cohort, loss, model, last-checkpoint rule, decoding, and admission rule are unchanged. Reused fold-1 development data are not PQ or test results. See [P12 results](docs/results/PROPOSAL_P12_RESULTS_2026-10-24.md) and the [P13 protocol and submission](docs/results/PROPOSAL_P13_SUBMISSION_2026-10-24.md).

> **2026-10-23 evening — P11 submitted:** Fixed positive focal-mass redistribution, C/G × seeds 19/1, four fresh 130-epoch runs. Array 55244166 was submitted with concurrency 2 and a 48 GPU-hour maximum. V100 smoke job 55243478 reported COMPLETED/0:0; all 139 focused checks, original-C parity, G analytic gradients, AMP, reload, frozen-tensor, timing, and strict-readiness checks passed. Submission is not training completion. See the [protocol and limits](docs/results/PROPOSAL_P11_SUBMISSION_2026-10-23.md). P10 closed under the original gate. Reused fold-1 development data are not PQ or test results.

> **2026-10-23 evening — P10 closed:** All four 130-epoch runs completed, and preservation hashes were verified. Original admission was false for both seeds. S (last 4) − C (last 12) changed internal Dead recall by +.027586/−.013793; both 95% confidence intervals included 0, and overall recall fell by about .041. Close the last 4-block recipe; do not expand it. See the [final results](docs/results/PROPOSAL_P10_RESULTS_2026-10-23.md). Reused fold-1 development data are not PQ or test results.

> **2026-10-23 — P10 submitted:** Restricted encoder adaptation, C (last 12 blocks)/S (last 4 blocks), seeds 19/1, four fresh 130-epoch runs. Formal array 55227144 was submitted with concurrency 2. V100 smoke job 55226781 reported COMPLETED/0:0; 119 focused tests, parity, frozen parameters, reload, AMP, timing, and strict readiness were verified. Submission is not training completion. See the [submission and protocol](docs/results/PROPOSAL_P10_SUBMISSION_2026-10-23.md). P9 closed under the original gate. Reused fold-1 development data are not PQ or test results.

> **2026-10-23 — P9 closed:** All four 130-epoch runs completed; original admission was false for both seeds. Dead-positive weight 4 changed audit recall by +.006897/+.048276, but the recipe failed the absolute Dead, precision, and confidence-interval gates. See the [audited results](docs/results/PROPOSAL_P9_RESULTS_2026-10-23.md). P10's restricted encoder adaptation was independently frozen and submitted; see the latest entry. Reused fold-1 development data are not PQ or test results.

> **2026-10-22 evening:** All eight P7/P8 130-epoch runs completed; both original two-seed gates failed. See the [final results](docs/results/PROPOSAL_P7_P8_RESULTS_2026-10-22.md). The P9 fixed Dead-center positive-weight-4 control passed 98 focused checks and real V100 smoke job 55208331. Formal array 55208619 was submitted once at 19:55:04 EDT for four fresh 130-epoch runs. See the [Submission and limits](docs/results/PROPOSAL_P9_SUBMISSION_2026-10-22.md). Training completion is not claimed. No automatic Phase B, masks, or confirmation.

> **2026-10-22 — P7 partial; P8 submitted:** P7 seed 19 C/J completed 130 epochs. J−C internal Dead recall changed by +.034483, with CI [+.005435,+.079646], but Dead recall .524138, precision .714244, and gain remained below the original gates. Seed 1 was still running; full closeout was pending. Independently frozen P8 image/object-loss normalization, C/I × seeds 19/1, passed real V100 smoke job 55191831. Formal array 55191961 was submitted once with concurrency 2 and a 48 GPU-hour maximum. Submission is not completion. No Phase B, masks, or fold-2/fold-3 model evaluation. See [P7 partial results](docs/results/PROPOSAL_P7_PROGRESS_2026-10-22.md) and the [P8 submission](docs/results/PROPOSAL_P8_SUBMISSION_2026-10-22.md).

> **2026-10-21 — P6 closed / P7 submitted:** All four P6 130-epoch runs completed; original bandwidth admission failed in both seeds (Dead +.02069 each, absolute .48966 and precision .66035/.67345). Independent P7 training-only RGB gains, C/J × seeds 19/1, preserve the original cohort, targets, model, decode and gate. V100 smoke 55175430 passed; formal array 55176183 was submitted once: four tasks, concurrency 2, maximum 48 GPU-hours. Submission is not completion. No Phase B, masks or fold2/fold3 model evaluation. [P6 results](docs/results/PROPOSAL_P6_RESULTS_2026-10-21.md), [P7 submission](docs/results/PROPOSAL_P7_SUBMISSION_2026-10-21.md).

> **2026-10-21 — P5 closeout:** All four 130-epoch L/R runs for seeds 19/1 completed. Original admission was false for both seeds: R−L internal Dead recall changed by 0.000000/−.006897, with paired 95% CIs [−.032680,+.053846]/[−.031579,+.013514]; R unique precision was .685397/.691238. Fit recall >.98 and precision >.998 did not transfer. Close this matched-capacity native-grid refinement recipe. See [P5 results](docs/results/PROPOSAL_P5_RESULTS_2026-10-21.md). The independent P6 center-target bandwidth control passed real V100 smoke job 55148203 and was submitted once as array 55148533 at 09:56:52 EDT, C/W × seeds 19/1, four 130-epoch runs, concurrency 2. It was initially PENDING; results were pending. No Phase B or fold-2/fold-3 model evaluation.

> **2026-10-20 — P5 submitted:** Array 55128210, L/R × seeds 19/1, four fresh 130-epoch fold-1 development runs; the original admission rule was unchanged, and no automatic Phase B was authorized. Initial state: all PENDING. V100 smoke job 55128179 reported COMPLETED/0:0; 40 focused tests, real gradients/reloads/precision, cohort, and source bindings were verified. Runtime safety estimates were 7.31/8.43 hours, below the 12-hour limit. P4 foreground-BCE recipe remains closed (both seeds failed). See [P4 results](docs/results/PROPOSAL_P4_PHASE_A_2026-10-20.md) and the [P5 submission and operational limits](docs/results/PROPOSAL_P5_SUBMISSION_2026-10-20.md).

## Project and historical evidence

> **2026-10-18 E19 closed (dev, negative):** adding a high-resolution CNN adapter to the finest decoder skip of the CellViT-UNI baseline (`skip0(x) + hires(x)`, zero-init) did not improve internal-Dead recall. Four matched runs (B0/H x seeds 19/1, fold1->fold2, last checkpoint, no TTA) on LM2: interior-Dead max-IoU>.5 matched change mean -0.0081 (per seed -0.0229/+0.0067; 95% CI [-0.0226, +0.0074]), official Dead PQ change mean -0.0018 (both seeds lower), and strict mPQ fell -0.00242 in seed 19 (below the -0.002 floor). Clause-4 cost passed (forward-only ratio 0.76). Verdict `dev_admission=false`; per the frozen rule the recipe closes. Secondary: merge rate fell slightly (mean -0.0011) and strict Dead PQ rose (mean +0.0081). Result `docs/results/HIRES_ADAPTER_E19_DEV_2026-10-18.md`. fold3 never read; LM1 GPU2 unused.


**Historical research status (as of 2026-10-17):** E17's sparse point detector emitted zero candidates; E18's dense votes overproduced proposals and failed precision/A0 gates. GT-point mask fitting passed on fit images but did not solve proposal generation. No large training or independent E18 validation/test was run. See the [E7–E18 closeout](docs/results/QUERY_POINT_CLOSEOUT_E7_E18_2026-10-17.md), [E17](docs/results/PREDICTED_POINTS_E17_DIAGNOSTIC_2026-10-17.md), and [E18](docs/results/DENSE_VOTES_E18_DIAGNOSTIC_2026-10-17.md).

2026-10-17 E12/E13: The GT-assisted fixed-feature fitting witness passed, with Dead recall of 86.32%/87.37%; this did not constitute method admission. Freezing the mask projection failed both quality gates. E14 exact-native matching was completed later, but did not pass the allocation or A0 guard. No large training. [E12](docs/results/FREE_MASK_E12_DIAGNOSTIC_2026-10-17.md), [E13](docs/results/STABLE_MASK_E13_DEV_2026-10-17.md).

E11 (2026-10-17): Four-stage auxiliary supervision failed both original allocation and A0 guards (two seeds, 300 steps). The full CPU suite reported 512 passed and 3 skipped. No large training. [Results](docs/results/AUX_QUERY_E11_DEV_2026-10-17.md).

 > **2026-10-17 E10:** Predicted-mask constrained attention failed both train-only allocation gates and the separate A0 guard. Audit Dead recall M−G changes were −.067511/+.008439; overall recall changes were −.095944/−.056694. A0 was reproduced exactly in both seeds before reusing E9 G. Stop this 300-step recipe; no expanded training. Full regression: 507 passed, 3 skipped. See [E10 results and mechanism limits](docs/results/MASKED_QUERY_E10_DEV_2026-10-17.md).

 > **2026-10-17 E9:** Local-content initialization failed the frozen train-only allocation gate in both seeds. L−G audit Dead recall gains were +.004219/+.018987, with precision losses of −.027199/−.023349; fit recall was .134321/.168889. Both adapted arms also underperformed frozen A0 on audit geometry. Stop this recipe; no full train/validation or large training. Current-source regression: 501 passed, 3 skipped. See the [full E9 review](docs/results/LOCAL_QUERY_E9_DEV_2026-10-17.md).

> **2026-10-17 E8a/E8b:** The frozen classifier-only probe fails allocation: fit foreground accuracy 95.17%/97.58%, audit foreground changes of -7.69/-6.87 pp, and final geometric recall gains of +2.20/+2.47 pp. Stop this balanced-head recipe. Separate original-model audit of all 65 Dead-positive fold-1 images (967 objects) finds raw-mask matches of 35.57%/36.40% and final typed matches of 2.79%/12.20%. These are train-only diagnostics, not validation/test performance. [Full mechanism review](docs/results/QUERY_MECHANISM_2026-10-17.md).


> **2026-10-17 E7 review:** All four 130-epoch runs and final-checkpoint fold2 evaluations are complete. Slower decay does not rescue Q (two-seed mPQ .087958 vs matched B .472939). A new fixed-train-batch audit localizes substantial loss between assigned raw masks and query retention/overlap resolution; this is diagnostic, not method performance. The independent clean-GPU closeout is complete (exit 0): all quality gates fail, interior-Dead matching change -.528340 [95%CI -.589426,-.468664]; cost passes (Q/B .738576/.764427). Preserve the failed recipe; no expansion. [Detailed E7 review](docs/results/SET_MASK_E7_DEV_2026-10-17.md).


 > **2026-10-16 E6 closeout:** All four fold-2 runs and frozen analyses using the final checkpoints are complete. Q failed every quality gate (mean interior-Dead matching change −.507422, 95% CI [−.563164,−.451449]) while passing the latency gate. A train-only learning-rate restoration probe supports assigning a separate E7 gamma .99 schedule control; it does not support a generalization or causal claim. See [results and next decisions](docs/results/SET_MASK_E6_DEV_2026-10-16.md).

 > **2026-10-15 E5 closeout:** Both fusion-gating runs and fold-2 evaluations are complete. Interior Dead matching changes were −.032389/+.025641, with mean −.003374 (95% CI [−.014273,+.007486]); the frozen primary gate failed despite mean Dead PQ +.017897 and passing quality floors. Stop this recipe; no adapter controls, extra seeds, or confirmation. See [results](docs/results/FUSION_GATING_DEV_2026-10-15.md) and the [new train-only point-grid audit](docs/results/PMNET_POINT_GRID_AUDIT_2026-10-15.md). PM-Net remains proposed.

> **2026-10-15 tissue/class audit:** [Frozen-prediction analysis](docs/results/TISSUE_CLASS_AUDIT_2026-10-15.md) finds persistent differences across represented tissues. Lung, Skin and Colon rank in the bottom five across all three split-level seed means. Dead detection remains a valid targeted case, but 59.5% of Dead labels occur in Lung and seven tissues have none. Keep tissue/class reliability in scope; unseen-tissue transfer is untested and is not established as the dominant bottleneck. PM-Net remains proposed and subject to existing quality/cost gates. No new training or inference.


[Mechanism closeout](docs/results/VISIBILITY_SUPERVISION_MECHANISM_2026-10-15.md).

 > **2026-10-15 update (America/New_York):** All eight visibility-supervision runs and original-image fold-2 evaluations are complete. Frozen development admission failed original-image clauses 2 and 3: A2−A0 mPQ/bPQ losses exceeded .002 in both seeds; seed 1 strict Dead fell .004372; mean A2−A1 strict Dead fell .009781. All eight fixed-C2 mechanism evaluations are complete. Mean A1−A2 miss-rate improvement was −.008621 (95% CI [−.040918,+.017699]); the frozen mechanism clause also failed. No added seeds or confirmation, and no three-split confirmation; PM-Net remains a proposal. See the [full results](docs/results/VISIBILITY_SUPERVISION_DEV_2026-10-15.md). Earlier dated execution statements are historical snapshots.


Nuclei instance segmentation + classification on **PanNuke** (~7,900 H&E patches, 19 tissues,
5 nucleus classes), evaluated under the **official 3-fold protocol**. On PanNuke, swapping
backbones moves mPQ by only 1–2 points (CellViT-HIPT .485 → SAM-H .498 → SOTA ~.51); the
persistent shortfalls are (1) the rare **Dead** class (apoptotic and necrotic) — PQ .14–.19, worst of all
classes — and (2) **merge/split errors on touching nuclei**. This project builds a strict,
leak-free evaluation pipeline, reproduces the standard baselines on it, and attacks the two
shortfalls along three "new-paradigm" pillars:

| pillar | paradigm | targets | verdict |
|---|---|---|---|
| **A. language-anchored typing** | pathology VLM (CONCH text space + LLM morphology prompts) | rare-class typing (Dead) | tested re-typing methods were null; substantial detection deficit remains |
| **B. failure-driven synthesis** | PixCell + Cell-ControlNet as a controllable tissue simulator | touching nuclei + rare-class examples | closed for the tested augmentation recipes |
| **C. counterfactual stress test** | same generator as an evaluation simulator | cross-tissue/stain robustness | a *typing* stress test, not a transfer proxy |

Research plan + full progress log: [docs/RESEARCH_PLAN.md](docs/RESEARCH_PLAN.md). Every
experiment number: [docs/findings.md](docs/findings.md). Course brief:
`docs/reference/our_project5_nuclei_segmentation.pdf`.

## Historical status (as of 2026-10-15)

The four-arm × two-seed visibility-supervision dev round and fixed-C2 closeout
are complete, using final checkpoints and validation fold2 only. Original-image
quality guards and the crop-mechanism criterion fail; no extra seeds, menu changes
or three-split confirmation. [Original-image results](docs/results/VISIBILITY_SUPERVISION_DEV_2026-10-15.md),
[mechanism report](docs/results/VISIBILITY_SUPERVISION_MECHANISM_2026-10-15.md).

Train-only [PM-Net geometry auditing](docs/results/PMNET_TRAIN_GEOMETRY_AUDIT_2026-10-15.md)
found a maximum of 276 instances per image, 23 rounded centers outside masks, and 116 empty
images. PM-Net remains a proposal; no new training. Current mechanism runner
passed 52 focused checks; the prior 403-test full regression belongs to the training implementation.

Latest complete [progress PDF](Presentations/progress/PanNuke_Progress_2026-11-14.pdf)
and [project proposal PDF](docs/report/project_proposal/PanNuke_Project_Proposal_ver02.pdf).
Only current PDFs are tracked in these delivery directories; the complete PPTX is
available locally and ignored. Generators/QA/provenance build files live in ignored ops.

[Research closeout checklist and final-report analysis frame](docs/audits/RESEARCH_STATUS_2026-10-14.md).

E4's corrected full run is complete in `runs/analysis/visibility_probe_20261014/`
(code `988c0cd`); its code/input hashes, 2,523 windows per crop size and frozen gate
arithmetic were independently rechecked. All gates still pass: area-standardized
H1 +.1738 [.1060,.2528], H2 +.1474 [.1392,.1557] (interpolation −.0006), H3
+.8175 [.7968,.8393]. The prior train-mode run and crude H1 gate are superseded.
See [corrected results and limits](docs/results/E4_VISIBILITY_PROBE_2026-10-13.md).
The E4 gate originally permitted a [visibility-supervision design](docs/superpowers/specs/2026-10-14-visibility-supervision-design.md),
while training authorization is recorded separately above; it is not a method-performance claim. M's merged-class diagnostic
supports descriptive metric analysis (+.0519 for Inf/Conn); it leaves five-class
scores unchanged. Human E1 review remains unavailable; closed research lines stay closed.

## Prior status (2026-10-13)

**Stage report V is out** (experiments of October 9–12): see
[Chinese report](docs/report/stage_report_5/stage_report_5_zh.pdf),
[plain-language Chinese digest](docs/report/stage_report_5/summary_plain_zh.pdf),
[English report](docs/report/stage_report_5/stage_report_5.pdf) and
[sources and reproduction](docs/report/stage_report_5/README.md). In brief: the
typing-oracle ceiling (.4995→.6632 GT-assisted) is not cashable by post-hoc read-outs
(T0–T3 gate failed; Dead −.0053 tripped the guard-rail); E1-T's cross-detector jury
sides with the base label on 72.5% of base mistypes vs 18.2% for GT (intrinsic flip
rate 1.9%), meeting the pre-registered key for Inf/Conn label-boundary ambiguity as
detector-resonance evidence; E1-C finds the same resonance on the existence axis
(66–73% of zero-overlap candidates carry ≥3 cross-fold/cross-architecture support;
synthetic null 0.75%); E3 shows candidate utility is learnable (CV AUC .721/.737) yet
every learned row fails the frozen strict-Dead floor, closing the quality-learning
line by stop rule. Next: write label ambiguity into the final report's analysis
frame; an image-level class-absence-risk spec if that line is ever reopened; joint
training stays deferred; the E1 human-review obligation stands. No training this
stage; only the read-only oracle diagnostic touched historical test artifacts; the
suite passes 335 tests.

## Prior status (2026-10-12)

**Human expert review is confirmed unavailable for the foreseeable future (no resources,
user 2026-10-11).** E1's blinded two-stage human path therefore closes *unexecuted* —
the packet and protocol remain on disk and the obligation is recorded — and E1's record
of evidence stands on the executed no-expert amendment: E1-C cross-detector consensus
(null-controlled detector-resonance evidence, no biological claims) plus the E1-M model
pilot (process validation only; model review unusable). Two pre-registered follow-ups
were approved 2026-10-11 and run under frozen specs
(`docs/superpowers/specs/2026-10-11-*.md`): the **E3 candidate-quality dev round**
(five-arm menu replay over the frozen split1_seed1 fold2 candidates, gates frozen
before the run) and the **E1-T typing-consensus audit** (jury typing votes on base
mistypes, testing the Inf/Conn label-ambiguity explanation). Execution note: the
HoVer-Net split2 checkpoint was lost to disk cleanup on both machines, so E3's fold1
jury runs with six CellViT seats (disclosed in the round's provenance). No test fold
was read by either round. **Verdicts (2026-10-12, pre-registered keys):** E1-T finds
the 12-seat jury sides with the base model's label on 72.5% of base mistypes
(CI-separated) vs an intrinsic flip rate of 1.9% — detector-resonance evidence for
Inf/Conn label-boundary ambiguity (not a biological claim); the typing direction
closes with that explanation. E3 finds candidate utility is cheaply predictable
(CV AUC .721 low-dim / .737 with jury support) but every learned/area row fails the
frozen selection rule's strict-Dead gate, so all arms fall back to identity and both
pre-registered gates fail — the candidate-quality line closes at the dev stage;
official-metric gains exist descriptively only at a strict-Dead cost. See
`docs/findings.md` 2026-10-12 entries.

## Prior status (2026-10-09)

The [October 9 audit](docs/audits/RESEARCH_AUDIT_2026-10-09.md) rechecked frozen results,
corrected stale status text and hardened the remaining dev-fold/cost paths.
**E2a is complete; DSB is closed by its pre-registered Gate B stop rule**, and its
code was merged into `master` as tested tooling, not as a trained method.
**Reduced E0 is complete:** the two-model pipeline costs approximately **6.1× x1**
(image-weighted correction: 6.08447×; historical chunk-mean estimate: 6.08687×).
EF-P2 remains mechanism evidence / a teacher candidate, not a deployment win.
See [stage report IV](docs/report/stage_report_4/README.md) and its audit addendum.
The [October 9 research update](docs/proposals/RESEARCH_NEXT_2026-10-09.md) proposes a small
fixed-geometry instance-typing probe alongside E1 independent candidate annotation.
The typing oracle is GT-assisted and does not establish an achievable gain; its Inf/Conn
subset corrects all matched objects with those GT classes, not just pairwise swaps.
Utility learning remains conditional on candidate evidence. No new training is authorized.

## Research review (2026-10-06)

[Evidence audit and next-stage proposals](docs/proposals/RESEARCH_NEXT_2026-10-06.md) recheck all
108 frozen endpoint deltas, review recent primary literature, and propose controlled
crop/scale experiments and incremental-instance utility learning. The proposal includes
independent annotation/validation requirements and staged compute requests. The first
[HV target-threshold control round](docs/superpowers/plans/2026-10-06-hv-threshold-controls.md)
is approved: four arms × two seeds, split1 training/validation only. `--hv-min-size`
controls working-pixel target support; `--train-only` prevents automatic test inference.
Broader architecture proposals remain unapproved, and no new performance result is claimed.

## HV threshold controls complete (2026-10-07)

**The E2a HV target-threshold controls are complete** — 8/8 runs (x1/x2 × working cutoffs
30/8/120, seeds 19/1, split1, validation fold2 only), each with a hash-bound audit re-inference
whose endpoint differences from the original evaluation are exactly zero. Full tables,
diagnostics and limitations: [results document](docs/results/HV_CONTROLS_RESULTS_2026-10-07.md);
headline (2-seed means): lowering the cutoff at x1 does nothing stable; at x2 it raises
official Dead PQ in both seeds (+.0098, bootstrap CI crossing zero); at matched native support
x2 keeps the bPQ tax (CI below zero) and most of the Dead gain, while **strict Dead drops in
all four x2−x1 seed pairs**. Interior-Dead matched rate rises 61.3%→71.0% through scale, not
through the cutoff. Consequences: default `hv_min_size=30` stays; the pre-frozen DSB Gate A
arithmetic (x1 cutoff change reproduces 9.59% of the x2 Dead gain — below both the 50% and 90%
lines) keeps the planned dead-specialist experiments on an `x1_hv30` base without demoting the
line at that time. Subsequent Gates B/C/D are complete: Gate B closed the DSB line
before any expert-branch training; the code has since been merged into `master`.
The E2a and DSB experiments used train/validation folds only.

## Status (2026-10-05)

**The matched-seed and existence-filtered P2 rounds are complete.** The missing
runs were trained, giving nine distinct `(split, seed)` pairs across seeds
`{19,1,2}`. Plain P2 improves Dead PQ but fails its pre-registered bPQ guard.
EF-P2 adds a validation-selected area filter to the frozen P2 additions and passes
the same decision rule. Current three-split means, averaging three seeds per split:

| configuration | mPQ | bPQ | Dead PQ | strict Dead PQ |
|---|---:|---:|---:|---:|
| matched x1+M/S baseline | .49760 | .66530 | .17255 | .13073 |
| P2 | .49769 | .66443 | .17997 | .13363 |
| EF-P2 | .49828 | .66529 | .17954 | .13406 |

EF-P2 retains 94.3% of the P2 Dead gain: **ΔDead PQ +.00699**, with eight positive
pairs and one identity pair. Mean **ΔbPQ is −.000009**, versus −.000869 for P2.
This is a Dead-centred candidate improvement, **not proof of non-inferiority**:
mPQ/bPQ image-bootstrap intervals span zero, strict mPQ remains slightly lower,
test folds were reused across rounds, and dual-scale cost was unmeasured at this
October 5 milestone (E0 has since measured approximately 6.1× x1; see above).
Split1 and split2 share test fold3; the nine pairs are not independent patient cohorts.

**Stage report III:** [Chinese report](docs/report/stage_report_3/stage_report_3_zh.pdf),
[English report](docs/report/stage_report_3/stage_report_3.pdf),
[plain-language Chinese digest](docs/report/stage_report_3/summary_plain_zh.pdf).
[Sources and reproduction](docs/report/stage_report_3/README.md) include raw-summary
checks of all 108 endpoint deltas and the corrected validation border audit.

### Earlier audited standing (2026-10-02; seed19 only)

> **P0–P3 v2, after the pre-merge review (2026-10-02):** In addition to the class-index and
> perimeter repairs, review found overwritten shared contacts across directions and lossy
> reconstruction of validation GT channels. Both were fixed; P0–P2 and bootstrap were rerun
> under the same validation-only menus. v1 artifacts/reports remain archived, not current results.
> The historical nine-run x2 grid is not nine distinct split/seed pairs: split2 used `{19,1,1}`;
> base coverage is 3/1/1. [Current results and limitations](docs/results/P0_P3_RESULTS_2026-10-02.md).
>
> Corrected x1+M/S reaches **.4998 mPQ / .6656 bPQ**. Validation-gated additions reach
> **.4999 / .6652**, with Dead PQ **.1767 → .1835** and strict Dead PQ **.1340 → .1371**.
> This is a seed19 candidate, not a demonstrated overall or multi-seed win: split1 falls back
> to identity, only split3's Dead gain excludes zero in the paired image bootstrap, and bPQ
> and strict mPQ decline slightly. P3 reuses the unchanged 128-image validation probe, not a test benchmark.

Infrastructure and baselines are complete; both research stages ran to pre-registered
verdicts and are written up in stage reports I & II (PDFs in `docs/report/`).

- **Baselines reproduced under the official protocol** — HoVer-Net .4564 mPQ (paper .463),
  CellViT-UNI .4995 (CellViT++ reports .492); evaluation tested bit-exact against the official
  PanNuke-metrics code.
- **Stage 1 (three pillars)** — all closed with informative negatives, plus the key diagnosis:
  the baseline has a substantial Dead detection deficit (38.5% of Dead nuclei have maximum
  IoU < .1 in the original diagnosis), which survives the tested typing and augmentation
  configurations.
- **Stage 2 (Dead detection deficit)** — the tested detection-first recipe does not transfer
  (KongNet .346 mPQ with our evaluator); 2× working resolution improves interior Dead matching
  at a priced mPQ/bPQ cost, with official and strict Dead metrics giving different conclusions.

### Reproductions and released-weight re-evaluations (3-split mean)

Own models use final checkpoints and validation-only tuning. Released HoVer-NeXt/LKCell
validation-selected weights are reported separately by provenance; sharing the evaluator
does not make their training and checkpoint-selection protocols identical.

| model | mPQ | bPQ | reference |
|---|---|---|---|
| HoVer-Net (official fast mode, our training) | .4564 (.4666 TTA) | .6613 (.6714) | paper .463/.660 |
| CellViT-UNI (our training) | .4995 (.5047) | .6653 (.6706) | CellViT++ reports .492/.664 |
| HoVer-NeXt-T (ported, val-tuned flat decode) | .4579 | — | paper .477 |
| LKCell-L (released per-fold val-selected weights) | .4923 | — | paper .508/.685; cause of the gap is not isolated |
| KongNet (released per-fold weights, strict re-eval) | .3460 | .4706 | paper Dead F_c .59 → .34 |

Protocol rules used throughout: official splits (train/val/test = 1/2/3, 2/1/3, 3/2/1),
**last checkpoint for our training runs** (no test-fold early stopping), validation-only
parameter selection, and per-image bootstrap CI. Seed spread provides a cautionary scale
(mPQ std .0021, Dead PQ .0074 in the original split1 baseline), not a universal significance
threshold. Released checkpoint-selection differences are disclosed above. Released "all-data"
checkpoints are never evaluated as test results — they saw every fold.

### Stage 1 (09-25 → 09-28): three pillars, three verdicts

**A — language-anchored typing (CONCH): null, but it located the real bottleneck.**
CONCH radius-restricted attention pooling (R = 32 px, single forward pass) reaches .695
zero-shot balanced accuracy with Dead recall .88, yet every fusion into CellViT-UNI
(zero-shot / linear head / bias calibration, val-tuned) leaves test mPQ unchanged
(.4951 → ≤.4953); loss re-weighting, class-balanced sampling, and training-free recovery are
all null. **Diagnosis**: 38.5% of Dead GT nuclei have maximum IoU < .1 (other classes
8–15%), while 69% of *matched* Dead are typed correctly — detection is a major baseline deficit.

**B — failure-driven synthesis (PixCell + Cell-ControlNet): closed.**
Failure mining showed missed Dead are almost all isolated small nuclei and merges concentrate
in same-class clusters (karyorrhexis fragments). Copy-pasting real Dead nuclei *hurts* typing
(test ΔDead −.031); full in-context synthesis (base model + paired context + Reinhard stain
transfer, visually verified, 1,146 images) lands inside the seed-noise range (mPQ .4900), with
a structural blocker: the binary-mask ControlNet cannot condition appearance by class.
Neither tested recipe repaired the deficit; this does not exclude other data interventions.

**C — counterfactual stress testing: a typing stress test, not a transfer proxy.**
On real cross-domain zero-shot (CoNIC / MoNuSAC / PUMA), architecture differences sit almost
entirely on the detection axis (HoVer-Net F_d −.15–.18 on MoNuSAC vs CellViT −.007); the
domain drop orders CellViT .152 < HoVer-NeXt-T .199 < HoVer-Net .246. The current renderer
does not reproduce those between-architecture detection differences. CF-vs-real mPQ ranking
inverts (six-point ρ −.89), while the architecture-mean typing rank agrees (ρ +1.00).
There are only **three independent architectures** (exact architecture-mean p=.333);
these observations do not establish that label-fixed tests inherently cannot stress detection.

### Stage 2 (09-28 → 10-01): two attacks on the Dead detection deficit

**Line A — detection-first architectures: negative.**
KongNet (six-head CenterNet-style, released per-fold weights, fold mapping resolved
empirically, val-tuned decode) scores .346 mPQ — 11 points below the *weakest* dense decoder:
same-class touching nuclei fuse (merged rate .12–.18 vs .044–.049), interior-Dead miss is
*worse* (.50 vs .35), and the paper's Dead F_c .59 falls to .34. LKCell-L is a better
segmenter but a worse typer than our CellViT-UNI baseline (bPQ +.008, mPQ+ +.006, but mPQ
−.007, Dead PQ −.022). The evaluated released-weight recipes do not resolve the Dead deficit;
this does not exclude all detection-first designs or establish identical training protocols.

**Line B — 2× working resolution (512), with the October 2 audit.**
Scaled decode recovers much of the original bPQ tax, but the historical M/S and 3×3-grid
claims required correction. P0 reselected the repaired M/S on validation folds and added a
fair x1+M/S control. P1 found both usable scale complementarity and substantial false positives;
P2 tested a small, frozen menu of non-overlapping candidate additions. Current seed19,
three-split test means are:

| configuration | mPQ | bPQ | mPQ+ | Dead PQ | strict Dead PQ |
|---|---|---|---|---|---|
| CellViT-UNI baseline | .4995 | .6653 | .5178 | .1760 | .1330 |
| baseline + corrected M/S v2 | .4998 | .6656 | .5175 | .1767 | .1340 |
| x2 + scaled decode + corrected M/S v2 | .4906 | .6601 | .5150 | .1850 | .1249 |
| validation-gated additions (P2 v2) | .4999 | .6652 | .5200 | .1835 | .1371 |

P2 was a seed19 candidate with small costs and fold-dependent gains, **not a proven
overall win**. The subsequent matched-seed and EF-P2 rounds are now complete; see the
October 5 status and stage report III above. P3's separate fixed-subset scale crossing
shows strong training-scale dependence; its numbers are not mixed into this test table.
Full methods, uncertainty and provenance: [P0–P3 results](docs/results/P0_P3_RESULTS_2026-10-02.md).

### Reports

- `docs/report/stage_report_9/` — current stage IX: English/Chinese reports, Chinese reader, P34–P36 results and the completed D37 diagnostic.
- `docs/report/stage_report_8/` — prior stage VIII: English/Chinese reports, Chinese reader and verified P27–P31 results. D32/D33 follow-up measurements are linked in the November 18 update.
- `docs/report/stage_report_7/` — prior stage VII: English and Chinese detailed reports, a Chinese reader, LaTeX sources and verified P17–P26 evidence.
- `docs/report/stage_report_6/` — prior stage VI: detailed English/Chinese reports and illustrated Chinese reader: visibility, query/point diagnostics, E19 and P3–P17 progress.
- `docs/report/stage_report_5/` — prior stage V (EN, ZH and plain-language ZH):
  typing-oracle ceiling, T0–T3 probe closure, E1 no-expert revision (E1-C/E1-M),
  E1-T label-ambiguity resonance, E3 utility-learning stop; verified numbers included.
- `docs/report/stage_report_4/` — stage IV (EN, ZH and plain-language ZH),
  E2a controls, DSB gate closure and E0 cost; the README links October 9 corrections.
- `docs/report/stage_report_3/` — stage III (EN, ZH and plain-language ZH;
  PDF/TeX, figures, numerical tables and verification snapshot). Covers October 2–5
  audits, matched-seed validation and EF-P2; see its README for reproduction.

- `docs/results/P0_P3_RESULTS_2026-10-02.md` — current audited results, inference limits, uncertainty,
  artifact paths and reproduction commands (`scripts/p0p3_numbers.py`).
- `docs/report/stage_report_1/` — Stage report I (EN, ZH and plain-language ZH digest).
- `docs/report/stage_report_2/` — Stage report II (EN, ZH and plain-language ZH digest).
  Both report sets retain historical bodies and include prominent October 2 v2 audit addenda;
  old M/S/grid claims and the superseded first-repair numbers are not relabelled as v2 experiments.

## Layout
```
src/nucseg/            our package (pip install -e .)
  constants.py         class / tissue names, official 3-split protocol
  data/prepare.py      stream-convert official float64 zips -> compact uint8/uint16 (37 GB -> 3 GB)
  data/pannuke.py      memory-mapped fold access (PANNUKE_ROOT overrides the location)
  data/external.py     CoNIC / MoNuSAC / PUMA as PanNuke-style folds (cross-domain zero-shot)
  hovernet/            official HoVer-Net (third_party) + our full-patch PanNuke plumbing, TTA
  hovernext/           HoVer-NeXt-T port (third evaluator / rank pool)
  cellvit/             CellViT-UNI (UNI ViT-L/16 + CellViT decoder), CellViT PanNuke recipe
  lkcell/              vendored LKCell network (UniRepLKNet-S + RepLK decoder; monai==1.3.2,
                       pip --no-deps) for strict re-evaluation of released per-fold weights
  kongnet/             KongNet decode for strict-protocol re-evaluation of released checkpoints
  augment/copy_paste.py   failure-driven copy-paste (pillar-B control)
  pixcell.py           PixCell + Cell-ControlNet sampling, Reinhard stain post-process (B/C)
  postproc/recovery.py training-free missed-nucleus recovery (du2 decode rescale + orphan blobs);
                       the M/S lever (merge + border-fragment drop) lives in scripts/lever_postproc.py
  text/                CONCH prompt prototypes, radius-restricted nucleus embeddings, re-typing
  metrics/instance.py  fast PQ / AJI / AJI+ / centroid pairing (tested == official)
  metrics/errors.py    merge / split / missed / FP taxonomy, touching-neighbour counts
  metrics/pannuke_eval.py  official mPQ/bPQ + strict mPQ, mPQ+, per tissue/class, F_d/F_c, errors
  metrics/fast_retype.py   exact fast mPQ when only instance classes change (tuning on val)
configs/text/          nucleus prompt bank (LLM-written morphology descriptions)
docs/                  RESEARCH_PLAN.md (plan + progress log), findings.md (experiment log with
                       all numbers), report/ (stage reports EN+ZH + digests, PDFs),
                       literature/ (survey), reference/ (course brief), results/, audits/,
                       proposals/, background/, superpowers/ (specs/plans) — index: docs/
scripts/               portable data, training, inference, evaluation and analysis CLIs
tests/                 pytest: metrics vs official code, decode scaling, copy-paste, recovery
third_party/           pinned upstream repos (scripts/fetch_third_party.sh)
data/ weights/ runs/ logs/   large local inputs and outputs, git-ignored
```

## Common commands

Run from the repository root in a Python 3.10 environment with the dependencies in
`env/requirements.txt` and this package installed (`pip install --no-deps -e .`).
The validated stack uses PyTorch 2.5.1+cu124 and NumPy 1.23.5; no machine-specific
bootstrap script is required by these commands.
```bash
python scripts/prepare_pannuke.py                       # data/raw/fold_{1,2,3}.zip -> data/pannuke
python -m pytest -q                                     # metric + plumbing tests
python scripts/train_hovernet.py --split 1 --out runs/hovernet/split1 --tta
python scripts/eval_pannuke.py --pred X.npz --fold 3 --out runs/.../eval
python scripts/train_cellvit.py --split 1 --out runs/cellvit_uni/split1 --tta          # ~2-4 h / A100
python scripts/predict_cellvit.py --run runs/cellvit_uni/split1 --fold 2 [--tta] [--upscale 2 --decode-u 2]
python scripts/encode_text_prototypes.py [--probe-fold 1 --crop 256 --calibrate]      # CONCH prototypes
python scripts/probe_conch_dense.py --fold 1                                        # radius-restricted pooling probe
python scripts/retype_conch.py --run runs/cellvit_uni/split1 --split 1 [--tta]       # pillar-A re-typing
python scripts/synth_pannuke.py ...                                                  # pillar-B/C synthesis (locked recipe)
python scripts/predict_external.py --run RUN --data conic [--tta]                    # cross-domain zero-shot
```
CONCH (text/image towers) is installed with `pip install --no-deps -e third_party/CONCH`
after fetching the upstream repositories with `scripts/fetch_third_party.sh`.
Official splits (train/val/test): 1 = 1/2/3, 2 = 2/1/3, 3 = 3/2/1. Always test the LAST checkpoint.

## Local-only workspace content

Git tracks portable project code, configuration, tests, research documentation and reports.
Machine configuration, SSH/sync/job orchestration and operational notes belong in local
`ops/`; machine-specific assistant instructions belong in `CLAUDE.local.md`. Both are ignored
and are not part of a GitHub checkout. Credentials, datasets, checkpoints and run outputs
also remain untracked. Keep portable experiment commands in `scripts/`, not in `ops/`.

This separation applies to the current tree and future commits; it does not remove files
from existing Git history.


P12 closeout (2026-10-24): all four 130-epoch runs completed; original admission failed for both seeds (Dead recall R−C −0.034483 / −0.027586). This fixed decoder-dropout recipe is closed. See `docs/results/PROPOSAL_P12_RESULTS_2026-10-24.md`. Development point metrics only; no test claim.
