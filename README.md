# Handwriting image classification: CNN, hybrid and attention ablation

Research project with Dr. Taufique Sayeed (Emporia State University), October 2026. This repository contains the code, evaluation results and figures from our handwriting classification experiments.

## What we tried

The starting point was a convolutional neural network (CNN) trained to distinguish three **image labels**: Corrected, Normal and Reversal. We wanted to know whether a CNN–Transformer hybrid could improve on it, and whether the Transformer attention itself helped.

We kept the original CNN weights fixed. The new branch works with an 8 × 8 spatial feature map from an intermediate CNN layer and adds a small gated correction to the CNN output. We compared:

- **CNN:** the previously verified standalone model.
- **H1:** a CNN plus a compact self-attention branch with positional information and a spatial readout.
- **A1:** the matched branch trained with its attention update disabled. This tests whether attention, rather than the rest of the spatial branch, makes a difference.

The evaluation used 6,563 images, five previously fixed folds and five predefined training seeds for H1 and A1. Both branches were trained and compared on the same fold assignments. We did not choose a winning seed after looking at test results.

## Results

| Model | Accuracy | Mean fold macro-F1 |
| --- | ---: | ---: |
| Verified CNN | 90.1569% | 0.901142 |
| Pass 5 H1 (single recorded experiment) | 91.4978% | 0.914773 |
| Pass 6 H1 (five-seed mean) | 91.2692% | 0.912651 |
| Pass 6 A1 without attention (five-seed mean) | **91.5709%** | **0.915581** |

**What the results say:** both new branches beat the saved CNN on these fixed folds. But A1 did better than H1 across all five seed-level averages. That means the improvement **cannot be credited to self-attention**. The spatial correction branch, not the Transformer attention, was the stronger explanation in this experiment.

There are trade-offs. Normal-class recall fell by about 1.6 percentage points versus the CNN, and the new branches used more parameters and roughly doubled CPU inference time. The images are *not* clinical diagnoses; these results do not establish performance on new writers or hospitals, and the fixed folds are not independent datasets.

## Figures

All 11 figures are here in editable **SVG**, vector **PDF** and lossless **600-DPI PNG** versions. They are not screenshots.

- [Pass 5 figures (7 sets)](figures/Pass5/): architecture, fold results, confusion matrices, recall, early ablations, uncertainty and cost.
- [Pass 6 figures (4 sets)](figures/Pass6/): all seed/fold differences, attention results, recall trade-offs and efficiency.

![Attention test and uncertainty](figures/Pass6/P6_02_attention_ablation_and_uncertainty.png)

![Class recall trade-offs](figures/Pass6/P6_03_class_recall_tradeoffs.png)

## Files in this repository

- `src/` and `tests/`: experiment, model restoration, analysis and QC code.
- `protocol.json`: fixed training and evaluation settings.
- `FINAL_Results_and_Ablations.csv` and `Pass6_Attention_Replication_Results.csv`: detailed recorded comparisons.
- `figures/`: all final vector and raster figure files and captions.
- `figure_generation/Pass5/`: preserved source and summary inputs for the earlier figures.
- `REPRODUCTION_GUIDE.md`: original step-by-step environment and reproduction instructions.
- `METRIC_DEFINITIONS.md` and `MODEL_CHECKPOINT_FORMAT.md`: metric meanings and model-format notes.

## Running the code

The code was developed and tested on Linux with Python 3.12 and the pinned packages in `requirements.txt` and `requirements-analysis.txt`. Start with [REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md) before running anything. The recorded experiment uses the original CNN checkpoints and data; these **are not included here**. The full paired model bundles and recovery archive are held separately for the researchers because source/dataset sharing permissions need to be checked before a public release.

To regenerate the Pass 6 plots from the saved aggregate data and QC inputs, install the plotting packages and run:

```bash
python -m pip install -r requirements.txt -r requirements-analysis.txt pillow
python src/figures_pass6.py
```

Full training and model replay require the original 6,563-image private reference archive and the paired trained-model checkpoints. We have not included the image dataset, private audit archive, manuscript drafts or model weights in this GitHub package.

## Research status

Experiment and five-seed attention comparison completed. The numerical results and figures were independently checked against saved records; the fixed-fold study has not been externally validated on unseen writers. This is a research release, not a medical screening tool.

Repository access should remain **private until the data, code and figure sharing permissions have been confirmed with the research supervisor**. No open-source license has been assigned yet.
