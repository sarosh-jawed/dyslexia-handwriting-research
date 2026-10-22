# Final locked CNN–Transformer attention replication

This is executable Linux/Python 3.12 CPU research code for the frozen 6,563-image study. The five additional base seeds are 1042, 2042, 3042, 4042 and 5042. Each uses all five original folds and paired H1/A1 arms: 50 full branch fits. No best-seed model is selected. Read the final advisor summary and separate private QC for the actual completed results.

## Recover the original data and trained CNN controls

Download the twelve `Pass5_Recovered_Verified.zip.partNNN` files and `Pass5_Recovery_Parts_Manifest.json` into one folder. Keep the exact names. Use the standard-library helper (Windows/macOS/Linux):

```bash
python src/reassemble_verified_parts.py --manifest /path/Pass5_Recovery_Parts_Manifest.json
```

It checks every part, joined SHA-256 and ZIP CRC. Extract the resulting ZIP. Its root is `Dyslexia_Pass5_Recovered_Verified`. All 302 original payload sizes and hashes match; the ZIP container itself is newly repacked and has a new digest. Never use the old truncated 71,157,213-byte archive. The authoritative raw inputs and original CNNs are supplied privately; no external download or new CNN training is required.

## Fresh reproduction without overwriting accepted work

Install `requirements.txt` and `requirements-analysis.txt` in a Linux Python 3.12 environment. CPU execution uses eight TensorFlow threads and deterministic operations. The exact observed environment is recorded in the private QC package.

```bash
python -m pip install -r requirements.txt -r requirements-analysis.txt
python src/prepare_workspace.py --reference /absolute/path/Dyslexia_Pass5_Recovered_Verified --output /absolute/path/new_pass6_run
cd /absolute/path/new_pass6_run
python src/audit_pass5.py
python src/run_smoke.py
python src/lock_protocol.py
python src/run_replication.py --no-persistent-save
python src/analyze_replication.py
python src/independent_replication_qc.py
python src/measure_costs.py
python src/figures_pass6.py
python src/write_final_reports.py
```

`prepare_workspace.py` checks all original payload hashes, copies the fixed data/controls and creates an empty results directory. `run_smoke.py` runs five targeted unit tests and both two-epoch smoke arms using only fit/inner-validation rows. Smoke weights are discarded. `lock_protocol.py` rejects changed training sources or data. No newly predicted test score is used to choose settings.

The controller trains H1 then A1 for each base/fold pair. Both arms get the same seeds, fixed memberships, optimizer and stopping opportunities. The predeclared per-fit limit is 600 seconds; the controller wall-time limit is four hours per invocation. A budget failure is recorded as incomplete, never completed. Each completed pair has an independently usable model ZIP under 8 MiB. The Work execution additionally saved each pair persistently; ordinary reproductions use `--no-persistent-save` and do not require connected services.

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

The saved visual labels are Corrected, Normal and Reversal, not clinical diagnoses. Writer independence, source-generalization and a population-level benefit are not established. No manuscript, public repository, professor communication, MP1 or MP2 changes are part of this code.
