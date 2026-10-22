## 01_architecture
Frozen CNN retains its fourth block, spatial flattening and original classifier. The attention branch receives third-block spatial tokens and adds gated residual logits. The gate-off output recovers the saved CNN. A1 has an identically initialized branch with self-attention updates zeroed throughout training.

## 02_paired_fold_performance
All three fitted configurations use the same 6,563 held-out rows and five grouped folds. One fixed seed per fold; zoomed 80–100% axes. Fold variation combines split and seed effects.

## 03_confusion_matrices
Pooled out-of-fold confusion matrices on identical 6,563 images. Each cell displays count and percentage of its true-label row. Fill encodes 0–100% using a common scale. Visual labels are not diagnoses.

## 04_class_recall
Pooled recall and hybrid-minus-CNN changes for all three visual classes. No class is omitted. The change panel has a separate percentage-point scale.

## 05_attention_ablation
Mean of five fold macro-F1 values, distinguishing saved CNN, zero gate, trained attention-disabled branch, inference-only attention disabling and hardware-paired hybrid sensitivity. Original H1 remains primary. Hardware pairing uses the original AMD pair at fold 0, completed Intel H1 reruns with Intel A1 at folds 1–2, and original AMD H1 with AMD A1 reruns at folds 3–4 after a second reset. Both paired arms are shown. The recovery amendment preceded test inference. Inference disabling measures perturbation sensitivity; trained A1 controls adaptation.

## 06_conditional_uncertainty
4,000 paired whole-component resamples within saved folds; percentile 95% intervals conditional on fitted models, selected epochs, observed data and recorded groups. The attention-specific contrast pairs CPU hardware within fold. The final contrast measures runtime numerical sensitivity, not independent training seeds. Intervals do not cover retraining or independent-writer uncertainty; multiple comparisons are exploratory without multiplicity adjustment.

## 07_costs
Stored parameter count, inherited-plus-new five-fold fit time, and same-hardware CPU inference. Latency is measured with preprocessed tensors and tf.function, ten warm-ups and 150 timed calls per fold per batch size. Bars show median across fold medians and lines their range. A1 retains inactive attention tensors for matched storage; full costs and active counts are in costs.json. Inherited training time was measured in the earlier runtime; it is a recorded cost, not a new same-hardware training benchmark.
