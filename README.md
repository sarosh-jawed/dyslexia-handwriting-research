# Handwriting classification under duplicate and source controls

**ICREST 2027, Paper 514**

*Leakage-Controlled Classification of Reversed and Corrected Handwriting Images: An Attention Ablation in Dyslexia-Related Research*

Taufique Sayeed, Md Nasim Fardous Zim and Sarosh Jawed

The study asks whether self-attention improves the classification of handwritten letters when related images stay together during evaluation. The labels describe the appearance of individual images. They cannot establish whether a writer has dyslexia.

## Materials for Section IV-D

| Material | Where to find it |
| --- | --- |
| File-level index | [6,563 images](index/subset.csv) and [column definitions](index/README.md) |
| Model code | [Reference CNN](src/cnn_reference.py), [correction branch](src/hybrid.py) and [matched training](src/pair_train.py) |
| Experiment settings | [Branch training](protocol.json), [source and reference comparisons](revisions/icrest2027_r2_r3/config/protocol.json) and [dependencies](revisions/icrest2027_r2_r3/config/requirements.txt) |
| Evaluation | [Experiment code](revisions/icrest2027_r2_r3/code/), [split counts](revisions/icrest2027_r2_r3/tables/partition_audit.csv) and [results tables](revisions/icrest2027_r2_r3/tables/) |

## What changed when attention was removed?

The five test folds keep all images in each of 5,568 duplicate groups together. H1 adds a gated correction to the scores of a frozen CNN. A1 trains the same branch with the attention update disabled from the start.

| Model | Mean accuracy | Mean macro-F1 |
| --- | ---: | ---: |
| Reference CNN | 89.44% | 0.8941 |
| H1, with attention | 91.27% | 0.9127 |
| A1, without attention | 91.57% | 0.9156 |

For each seed, accuracy pools the test images and macro-F1 averages the five fold scores. The table averages over five seeds. A1 had slightly higher macro-F1 in [all five comparisons](revisions/icrest2027_r2_r3/tables/R3_seed_metrics.csv). H1 and A1 share the same frozen CNN within each fold. The reference CNN was trained afresh for each seed and fold, so the full difference from the reference cannot be attributed to the branch alone.

Performance fell when the test images came from a [source excluded from training](revisions/icrest2027_r2_r3/tables/R2_source_results.csv). Giving each source equal weight, mean accuracy was 26.5% for H1 and 22.4% for A1. Sources were inferred from filename patterns and differ in class composition. Neither evaluation establishes performance on unseen writers.

## Check the results

From the repository root, run the following with Python 3.12. The first command needs only the standard library.

```sh
python -B tools/verify_index.py
python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0
python -B tests/verify_public.py
```

The [reconstruction instructions](index/README.md) explain how to recover the study inputs from a local copy of the original release. The [model description](ALGORITHM.md), [figure instructions](FIGURE_REPRODUCTION.md) and [experiment guide](revisions/icrest2027_r2_r3/README.md) cover the analyses. The original images, fitted weights and individual predictions are excluded. Replaying historical fits requires the corresponding research archives.

See [implementation history and acknowledgments](SOURCE_CHANGE_REGISTER.md) for the original runs, later comparisons and tool use.
