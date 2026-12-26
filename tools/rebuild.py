"""Recreate and verify study arrays from a local copy of the original PNGs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from verify_index import LABELS, REV, ROOT, SPLITS, read_index, require


def image(row, folder):
    path = folder.joinpath(*row["relative_path"].split("/")[1:])
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row["sha256"], f"Image differs at row {row['row_id']}")
    with Image.open(io.BytesIO(raw)) as original:
        im = original.convert("L")
        if im.size != (28, 28):
            im = im.resize((28, 28), Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.uint8)
    return 255 - a if a.mean() > 127 else a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Gambo directory containing Train and Test")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside this repository")
    args = parser.parse_args()
    out = args.output.resolve()
    require(not out.is_relative_to(ROOT) and not out.exists(), "Choose a new directory outside the repository")
    rows = read_index()
    protocol = json.loads((REV / "config/protocol.json").read_text())
    arrays = {"y": np.array([LABELS.index(r["label"]) for r in rows], dtype="<i8"),
              "fold": np.array([int(r["fold"]) for r in rows], dtype="<i8")}
    if args.images:
        arrays["X28"] = np.stack([image(r, args.images) for r in rows])
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        for key, value in arrays.items():
            path = stage / (key + ".npy")
            np.save(path, value, allow_pickle=False)
            require(hashlib.sha256(path.read_bytes()).hexdigest() == protocol["input_hashes"][path.name], key)
        for key in SPLITS:
            parts = {name: np.array([i for i, r in enumerate(rows) if r[key] == code], dtype="<i8")
                     for name, code in zip(("fit", "validation", "test", "purged_source_rows"), "FVTP")}
            path = stage / (key + ".npz")
            np.savez_compressed(path, **parts)
            require(hashlib.sha256(path.read_bytes()).hexdigest() == protocol["split_hashes"][key],
                    f"{key} archive differs. Check NumPy and zlib versions.")
        stage.rename(out)
    print(f"Verified {len(arrays)} arrays and 10 split archives in {out}")


if __name__ == "__main__":
    main()
