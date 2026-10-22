# Source and preservation register

All 302 original Pass5 payload files are authentic, byte-identical recovered originals. They remain immutable. The original complete ZIP container byte stream did not survive; its historical digest is not assigned to the newly created container.

The new hybrid implementation parameterizes the training seed only. The exact diff against the original is supplied as `provenance/hybrid_seed_parameterization.diff`. Default-seed initial weights and historical restored outputs were checked against Pass5. No architecture or hyperparameter search occurred.

New executable components implement matched branch fitting, gradient/freeze checks, compact checkpoints, paired recovery, the five locked additional seed replicates, statistical analysis, independent sklearn/model readbacks, costs, figures and packaging. The nine original training/core source files were hashed before full fits. The statistical implementation was separately hashed before aggregate new outer-test metrics. Reporting, export layout and packaging were added without changing any fit.

Compact checkpoints store the exact authenticated CNN once per pair and ordered trainable branch tensors for H1/A1. Tensor order, shape and full model hashes are checked at restore. This is a new lossless serialization of newly trained weights, not a reconstructed historical checkpoint. Optimizer slots are not delivered; interrupted fits restart from the original seed.

The seven original Pass5 figure sets are preserved byte-identically. Four new Pass6 figure sets derive only from independently verified complete results. Recovered originals, newly executed results and derived packaging are identified in `FINAL_Preservation_Change_Manifest.csv`. No unexecuted output is assigned an invented score or hash.
