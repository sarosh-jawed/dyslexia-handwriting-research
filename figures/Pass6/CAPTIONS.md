## P6_01_all_paired_seed_fold_differences
Every within-fold H1-minus-trained-A1 macro-F1 difference across the five predefined seed replicates and five fixed folds. Colored points identify folds; white diamonds give the mean over five correlated folds within each replicate. No best seed was selected. Fold values are not treated as independent subject-level confirmations.

## P6_02_attention_ablation_and_uncertainty
Left: saved CNN, original verified Pass5 H1/A1 and means of five new seed-replicate fold-mean macro-F1 scores; horizontal lines for Pass6 show observed seed ranges only. Right: the primary mean H1-A1 difference with an approximate Student-t interval over five seed-level fold means (df = 4, fixed data/CNN) and a separate 4000-draw recorded-component interval conditional on all 50 fitted models. The component draw is shared across all seed models. The two intervals must not be interpreted as one unconditional population interval. Reused folds, unknown writers and frozen-CNN seed uncertainty remain outside their scope.

## P6_03_class_recall_tradeoffs
Pooled recalls for all three operational visual classes. Pass6 bars average the five replicate-specific pooled recalls; error bars are one standard deviation across branch-training seed replicates, not subject-level confidence limits. Right: all five paired H1-minus-trained-A1 recall differences and their means. Regressions are shown. These classes are not dyslexia diagnoses.

## P6_04_efficiency
Stored parameter counts retain inactive attention weights in A1 for matched initialization and storage. Active branch counts are separately recorded. New five-fold branch-fitting time is summarized across five replicates with observed ranges. Inherited CNN training is not repeated and is excluded from these training bars. Latency uses matched current hardware and the first predeclared seed 1042 for all five folds: tf.function, preprocessed tensors, 10 warmups and 150 measured calls per fold and batch size. Bars show medians of fold medians and vertical lines their range. No claim of a pruned or faster A1 is inferred from inactive parameter count alone.
