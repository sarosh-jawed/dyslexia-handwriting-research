# Handwriting image classification and attention ablation

This research with Dr. Taufique Sayeed at Emporia State University compares a reference convolutional neural network (CNN) with two variants for classifying handwriting images as Corrected, Normal or Reversal. It includes the experiments for reviewer points 2 and 3 of ICREST 2027 paper 514.

## Method

The curated set contains 6,563 images. The fixed five-fold evaluation kept operational duplicate and mirror groups together. H1 adds a gated correction to the frozen CNN logits using spatial features and self-attention. A1 uses the same spatial branch with the attention update disabled during training and evaluation. See the [algorithm and architecture](ALGORITHM.md) for the original design.

## Results

The reviewer comparison matched the original five folds and five seeds. It used 25 reference CNN fits and 50 archived H1/A1 evaluations on the same test rows.

| Model | Mean accuracy | Mean fold macro-F1 |
| --- | ---: | ---: |
| Reference CNN | 89.44% | 0.8941 |
| H1, attention enabled | 91.27% | 0.9127 |
| A1, attention disabled | 91.57% | 0.9156 |

Both variants exceeded the reference on every seed. A1 scored slightly higher than H1, so the comparison gives no evidence that attention improved performance. In the leave-one-source-out evaluation, a new backbone was trained for each held-out source and shared by H1 and A1. Duplicate and mirror groups touching that source were excluded from fitting and validation. Accuracy ranged from 3.66% to 46.86% for H1 and 3.66% to 50.17% for A1.

The source labels come from filenames and differ in class composition. The findings apply to the recorded images, folds and fits. The image labels do not establish diagnoses, and the study does not establish performance on unseen writers or in clinical settings.

## Reproduction

- [Reviewer experiments](revisions/icrest2027_r2_r3/README.md) has the aggregate tables, pinned environment and exact reproduction commands.
- [Earlier experiments](REPRODUCTION_GUIDE.md), [recorded results](FINAL_Results_and_Ablations.csv) and [figures](figures/) document the original work.
- The [public verification instructions](revisions/icrest2027_r2_r3/README.md#verify-without-study-data) check the published tables and run the existing synthetic statistics check without study data or training.

## Attribution and access

The data, architecture, prior analyses and manuscript are credited to their original contributors. The [source and preservation register](SOURCE_CHANGE_REGISTER.md) documents the historical implementation. Sarosh Jawed used OpenAI ChatGPT/Codex for reviewer-experiment implementation, execution, computational checks and drafting. The authors retain responsibility for the findings, dataset citation, authorship and venue disclosures.

Full reproduction requires restricted inputs held by the research team. Dataset, grouping index and checkpoint redistribution require separate authorization. No open-source license has been assigned.
