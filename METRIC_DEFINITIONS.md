# Metric and row definitions

Scores and differences in CSV are fractions on 0–1 scales; multiply by 100 for percentage points. Macro-F1 equally averages Corrected, Normal, Reversal F1. Accuracy is correct/row count. Recalls use true-class denominators; precision uses predicted-class denominators. support columns count true-class rows.

`fold`: one arm, one actual base+fold seed, exact saved test rows. `replicate_unweighted_fold_mean`: arithmetic mean of five outer-fold metrics, not pooled F1. `replicate_pooled`: metric on 6,563 OOF predictions for one arm/replicate. `mean_of_five_seed_replicates`: primary macro-F1 averages the five replicate fold means; accuracy and class statistics average five replicate-pooled values. It does not pool repeated observations as independent images. `paired_fold`, `replicate_paired_mean`, and `mean_of_five_replicate_differences` store H1-A1 differences in separate `_difference` columns.

Phase `Pass5_verified` preserves original verified single-seed/sensitivity arms. It is not part of the five additional replicates. Scope `unweighted_fold_mean` and `pooled` retain the original definitions. N is 6,563 unique images for aggregate rows; Pass6 has 32,815 repeated predictions per arm but no increase in unique study size. Fold counts are 1,313, 1,312, 1,312, 1,312, 1,314. Class order and full denominators are preserved.

Confidence intervals are conditional as described in protocol.json and the final report. No independent-subject standard error is estimated from 25 fold values or repeated row counts. Source-class strata use the saved source key, not independently verified writers.
