# Numerical repeatability diagnostic and next control

The formal P40 C/G runs share a head-only epoch1-25 schedule, indexed data order and indexed augmentation. Their full-epoch losses differ by up to .1731139889/.2233842215 (seeds19/1). The actual source and complete scientific artifacts remain unchanged.

New bounded diagnostic: four independent processes, seed19, the first160 shuffled training images at epoch0, ten effective batches of16/microbatches4, original focal loss/AdamW/global clipping and head-only encoder state. Two processes use default numerical algorithms; two use `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Each process records initial full-state hashes, exact augmented image/target bytes, gradients and head state after every update. No model is saved. Initial states and all batches match in each pair. The default pair first differs in head state after update8; the deterministic pair remains identical through update10. Runtime111.8562714seconds. Both original and final-model repeated-gradient probes were also retained.

This establishes numerical variability in the short default trajectory and successful repeatability under the tested deterministic mode. It does not identify the responsible operator or quantify how much of the full130epoch treatment difference follows from that variability.

Before a future optimization experiment, fix numerical flags before CUDA initialization, record them in manifests/checkpoints, verify a longer identical common head-only trajectory, and preserve a shared warmup state plus optimizer/RNG state before comparing activation schedules. Original P40 endpoints and stop rule remain fixed. No new formal GPU budget, schedule search or closed-recipe restart is introduced here.
