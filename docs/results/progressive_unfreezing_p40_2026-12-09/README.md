# Progressive unfreezing experiment P40

Update, December 9, 09:05 EST: C19, G19 and C1 have completed all 130 epochs and final development evaluation. C1's completed results have been saved after a storage-only recovery; raw checkpoints are retained and its compressed backup restores the original model bytes exactly. The remaining G1 run has started from the original initialization and completed its first three epochs. Full paired analysis will follow its final evaluation.

| Completed model | All-nucleus recall | Precision | Interior Dead recall |
|---|---:|---:|---:|
| C19, one-step control | 61.98% | 72.16% | 48.28% |
| G19, progressive | 58.07% | 69.43% | 46.90% |
| C1, one-step control | 61.37% | 72.46% | 44.14% |

These summaries use the unchanged 522-image fold-1 development cohort and145interior Dead nuclei. The first-seed progressive model has lower recall and precision than its paired control; both-seed analysis awaits G1. The schedule remains fixed.

The four-run paired experiment is running on LM1 from a dedicated worktree. Both arms train the original prediction head for 25 epochs. The control then activates every encoder block; the progressive arm activates the last four, last twelve and all twenty-four blocks at fixed epochs. The image cohort, augmentation, loss, learning-rate curve, optimizer state and final evaluation rule are fixed before computation.

| Training epochs, one-based | One-step control C | Progressive G |
|---|---|---|
| 1–25 | Head only | Head only |
| 26–50 | All 24 blocks + head | Last 4 blocks + head |
| 51–80 | All 24 blocks + head | Last 12 blocks + head |
| 81–130 | All 24 blocks + head | All 24 blocks + head |

Two seeds, 19 and 1, create four fresh models. The original fold-1 split is 2,134 training and 522 development images. Final results use epoch 130, the original point decoder and unchanged two-seed decision rule. These are repeated fold-1 point-development comparisons. The experiment tests the complete activation schedule, including cumulative optimization and decay exposure.

Validation: 57 focused CPU checks passed. Four real A100 acceptance runs completed in 404.45 seconds total. Every inactive tensor remained unchanged at each acceptance stage; active blocks received gradients and updated, head Adam steps persisted, and last/final model tensors and reloaded predictions agreed exactly. Initial model hashes and common warmup endpoint hashes/losses matched across both paired seeds. Observed training peak was 6.194 GiB. Conservative 1.5× runtime projections were 4.97/4.06/4.25/4.06 hours for C19/G19/C1/G1, below the fixed 12-hour limit per run.

Formal launch: 2026-12-09 00:57:53 EST, single-GPU serial C19/G19/C1/G1 queue, 130 epochs each, combined formal ceiling 48 GPU-hours. C19 completed its first three epochs when the launch was verified. The queue saves stage/learning-rate/optimizer records, final development metrics, 8 development and 4 training examples per model, then automatically applies the unchanged paired rule. Results will be added after all four runs complete.

Current research context: P34's recovered all-layer seed-1 evaluation is complete; the moved-and-merged readout gained 142 and lost 166 matches, changing total matches 7,933→7,909 and interior Dead 84→83. P38's calibrated translation models improved Dead matching but achieved 71.99%/70.17% precision, below the original 75% condition. D39's original attempt failed on an aggregate-key mismatch; its corrected CPU-only job 56340795 remains queued with Priority at the latest check. The P40 queue is independent of that pending diagnostic.

Reproduction and full protocol: [FROZEN_DESIGN.md](FROZEN_DESIGN.md). Portable entries are `scripts/train_proposal_p40.py` and `scripts/summarize_proposal_p40.py`. Environment versions remain Python 3.10, torch 2.5.1+cu124 and numpy 1.23.5. Machine paths, PIDs, resource snapshots and recovery instructions stay in ignored ops notes.
