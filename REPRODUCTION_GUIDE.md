# Reproducing the original branch comparison

For the [public index and reconstruction steps](index/README.md), no archived model is needed. The [later paper experiments](revisions/icrest2027_r2_r3/README.md) have separate instructions. This guide covers the original 25 paired runs of H1 and A1 using the saved CNN for each fold.

## Original CNN controls

Researchers with access to the 12 private archive parts can place them alongside the [parts manifest](recovered_pass5/Pass5_Recovery_Parts_Manifest.json) and run

```sh
python src/reassemble_verified_parts.py --manifest /path/Pass5_Recovery_Parts_Manifest.json
```

Extract the verified ZIP outside the repository. The recovered directory contains the original data and CNN controls.

## Fresh reproduction without overwriting accepted work

Install `requirements.txt` and `requirements-analysis.txt` in a Linux Python 3.12 environment. CPU execution uses eight TensorFlow threads and deterministic operations. The exact observed environment is recorded in the private QC package.

```bash
python -m pip install -r requirements.txt -r requirements-analysis.txt
python src/prepare_workspace.py --reference /absolute/path/Dyslexia_Pass5_Recovered_Verified --output /absolute/path/new_pass6_run
cd /absolute/path/new_pass6_run
python src/audit_pass5.py
python src/run_smoke.py
python src/lock_protocol.py
python src/run_replication.py
python src/analyze_replication.py
python src/independent_replication_qc.py
python src/measure_costs.py
python src/figures_pass6.py
```

`prepare_workspace.py` checks all original payload hashes, copies the fixed data/controls and creates an empty results directory. `run_smoke.py` runs five targeted unit tests and both two-epoch smoke arms using only fit/inner-validation rows. Smoke weights are discarded. `lock_protocol.py` rejects changed training sources or data. No newly predicted test score is used to choose settings.

The controller trains H1 then A1 for each base/fold pair. Both arms get the same seeds, fixed memberships, optimizer and stopping opportunities. The predeclared per-fit limit is 600 seconds; the controller wall-time limit is four hours per invocation. A budget failure is recorded as incomplete, never completed. Each completed pair has an independently usable model ZIP under 8 MiB. The public controller saves each pair locally.

To resume after interruption:

```bash
python src/resume_safely.py
```

Complete pairs are checked and skipped. Incomplete pair directories and their logs are retained; both arms of an interrupted pair rerun from the original fixed seed on the current runtime. Never choose a new seed or use a partial optimizer state. Keep the exact protocol. Source or hardware changes must be recorded, and no test-driven architecture change is allowed.

## Inspect a single paired checkpoint

Extract a `Pass6_Pair_S1042_F0.zip` or another indexed pair. It contains its exact CNN fold checkpoint, both compact branch arrays, original indices, saved probabilities, histories, complete tensor hashes and inference source. It does not need any other trained checkpoint. For an external normalized float array with shape `(N,64,64,1)` (values 0–1):

```bash
python src/replay_pair.py --arm H1 --input64 normalized_input.npy --output H1_probabilities.npy
python src/replay_pair.py --arm A1 --input64 normalized_input.npy --output A1_probabilities.npy
```

The frozen CNN state is restored first; ordered branch tensors are then restored and the full model hash checked. There are no pickle objects or external pretrained assets. Optimizer slots are intentionally not supplied for interrupted fitting; rerun from the locked seed. The original 28×28 study tensor must be resized with the documented OpenCV INTER_LINEAR rule and divided by 255; do not preprocess already-normalized 64×64 inputs twice.

## Scientific interpretation

`FINAL_Results_and_Ablations.csv` separates verified Pass5 results from all five new replicates. The primary effect averages paired fold differences within each replicate, then averages the five replicate means. Seed variability and component-conditional uncertainty are distinct. Folds and repeated predictions are not new independent subjects. The original CNN stays frozen, including BatchNorm statistics; A1 cancels self-attention during fitting. Inference-only masking is a different perturbation and is not the primary attention control.

The saved visual labels are Corrected, Normal and Reversal, not clinical diagnoses. Writer independence, source-generalization and a population-level benefit are not established.
