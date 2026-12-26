# ICREST 2027 Paper 514 experiments

The [public subset index](../../index/README.md) identifies the input files and the exact assignments for all ten experiments.

## Recorded results

- [Per-seed results](tables/R3_seed_metrics.csv) and [partition counts](tables/partition_audit.csv).

- [Held-out source accuracy and macro-F1](tables/R2_source_results.csv). Macro-F1 is reported for both the full three-label set and the labels observed in each source.
- [Five-seed matched model summaries](tables/R3_model_summary.csv). Each seed pools accuracy across test images and averages macro-F1 across its five folds.
- [Paired differences and intervals](tables/R3_effects.csv). The bootstrap resamples whole duplicate groups within each fold and uses the same draws across seeds and models. Its intervals are conditional on the fitted models, folds and observed groups.

The [frozen protocol](config/protocol.json) records the input and code hashes, five source partitions, exact seeds and training settings. The reviewer experiments used the CNN and hybrid implementations in the authenticated original source bundle. They used the archived branch predictions for the matched comparison. Independent checks reproduced every predicted label from the 40 new fits and found zero operational group overlap across all ten partition configurations.

## Verify without study data

Run from the repository root in a Python 3.12 environment. This is the same check used in GitHub Actions.

```sh
python -m pip install --only-binary=:all: numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0
python -B tests/verify_public.py
```

## Reproduce with authorized inputs

Use 64-bit Linux and Python 3.12. Make a separate copy of this directory outside the Git checkout. From that copy, point `ICREST_INPUT_DIR` at a separate private working directory and supply the original authenticated input packet. Do not combine these requirements with the historical experiment environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r config/requirements.txt
export ICREST_INPUT_DIR="/absolute/path/to/private-work"
python code/prepare.py --packet "/absolute/path/to/original_private_packet.zip"
python code/run.py
OPENBLAS_NUM_THREADS=1 python code/analyze.py
OPENBLAS_NUM_THREADS=1 python code/verify.py
python code/replay.py
```

Preparation authenticates the original packet and the archived input order. The controller skips completed jobs only after verifying their recorded hashes. To resume, rerun the same controller in the same directory with the same inputs. Run one controller per directory. The analysis, verification and replay commands can use the preserved completed outputs when mounted in their original layout. Retain private splits, weights, predictions and intermediate outputs outside the checkout.
