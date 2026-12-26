# Study subset

Each row in [subset.csv](subset.csv) identifies one original PNG. The row order matches the arrays used in Paper 514. Use the whole relative path because some filenames occur in more than one directory.

| Column | Meaning |
| --- | --- |
| row_id | Zero-based position in the study arrays |
| relative_path | Original Gambo directory, release split, class and filename. Train and Test here describe the original release only. |
| sha256 | SHA-256 of the original PNG bytes before decoding |
| source | Filename family from the [protocol](../revisions/icrest2027_r2_r3/config/protocol.json). S1 upper-case hyphen, S2 lower-case underscore, S3 named, S4 numeric, S5 other. |
| label | Corrected (0), Normal (1) or Reversal (2) |
| group_id | Group used to keep related images together. This is not a writer identifier. |
| fold | Outer test fold, numbered 0 through 4 |
| F0 to F4 | Row assignment in each grouped experiment |
| S1 to S5 | Row assignment when each source is held out |

The assignment codes are **F** for fitting, **V** for validation, **T** for testing and **P** for exclusion. When testing a held-out source, a row from another source is excluded if its group touches the test set. See the [partition counts](../revisions/icrest2027_r2_r3/tables/partition_audit.csv).

## Rebuild the inputs

Use Python 3.12 on Linux. Run these commands from the repository root. Pick a new output directory outside the checkout for each run.

```sh
python -m pip install numpy==2.3.5 Pillow==12.3.0
python -B tools/rebuild.py --output ../study-splits
```

This recreates y.npy, fold.npy and ten split archives. To also recover X28.npy, supply the original letter images used in the paper (Isa, Rahimi, Ramlan and Sulaiman, 2019, doi:10.1016/j.procs.2019.12.127). The Gambo folder must contain Train and Test. Keep the original filenames and PNG bytes.

```sh
python -B tools/rebuild.py --images /path/to/Gambo --output ../study-inputs
```

The script checks each PNG, converts it to grayscale, resizes it to 28 by 28 with bilinear interpolation if needed and inverts the pixels if their mean exceeds 127. It compares the resulting arrays and compressed split files with the checksums recorded in the protocol before saving them. Different compression libraries can change archive bytes.

The original internal subset and identity manifests had additional columns. Their historical checksums in the protocol refer to those files. The compact CSV has its own checksum in [verify_index.py](../tools/verify_index.py). The reconstructed inputs do not include pretrained weights or the original experiment packet.
