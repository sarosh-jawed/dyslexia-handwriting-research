"""Validate the published image index without downloading any handwriting."""
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "revisions/icrest2027_r2_r3"
INDEX = ROOT / "index/subset.csv"
DIGEST = "69b8c81f1320ab175426121730c485fa061023799694dd91e458a73545797367"
LABELS = ("Corrected", "Normal", "Reversal")
SOURCES = {
    "S1": r"[A-Z]-[0-9]+",
    "S2": r"[a-z]_[0-9]+",
    "S3": r"(?:Normal|Reversal)[0-9]+(?: \([0-9]+\))?",
    "S4": r"[0-9]+_[0-9]+",
    "S5": r"[a-zA-Z]-[0-9]+\.[a-zA-Z0-9]{5}",
}
SPLITS = [f"F{i}" for i in range(5)] + list(SOURCES)
FIELDS = ["row_id", "relative_path", "sha256", "source", "label", "group_id", "fold", *SPLITS]


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_index():
    raw = INDEX.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == DIGEST, "Unexpected index checksum")
    reader = csv.DictReader(raw.decode("ascii").splitlines())
    require(reader.fieldnames == FIELDS, "Unexpected index columns")
    rows = list(reader)
    require(len(rows) == 6563, "Wrong row count")
    for field, count in (("relative_path", 6563), ("sha256", 6563), ("group_id", 5568)):
        require(len({r[field] for r in rows}) == count, field)
    groups = {}
    for i, r in enumerate(rows):
        folder, original, label, name = r["relative_path"].split("/")
        require(folder == "Gambo" and original in ("Train", "Test"), i)
        require(label == r["label"] and label in LABELS, i)
        require(re.fullmatch(SOURCES[r["source"]] + r"\.png", name), i)
        require(re.fullmatch("[0-9a-f]{64}", r["sha256"]), i)
        require(r["row_id"] == str(i) and r["group_id"].isdigit(), i)
        require(r["fold"] in "01234" and len(r["fold"]) == 1, i)
        require(groups.setdefault(r["group_id"], r["fold"]) == r["fold"], i)
    require(Counter(r["label"] for r in rows) == dict(zip(LABELS, (2063, 2600, 1900))), "Class sizes")
    with (REV / "tables/partition_audit.csv").open(encoding="utf-8") as f:
        audit = list(csv.DictReader(f))
    require(sorted(a["split"] for a in audit) == SPLITS, "Missing partition")
    for a in audit:
        key = a["split"]
        test_groups = {r["group_id"] for r in rows if r[key] == "T"}
        partitions = {}
        totals = Counter()
        for r in rows:
            role, group = r[key], r["group_id"]
            is_test = key in ("F" + r["fold"], r["source"])
            require((role == "T") == is_test, key)
            require((role == "P") == (not is_test and group in test_groups), key)
            require(role in ("F", "V", "T", "P"), key)
            if role != "P":
                require(partitions.setdefault(group, role) == role, key)
            totals[role, r["label"]] += 1
        for role, field in zip("FVTP", ("fit", "validation", "test", "purged")):
            require(sum(totals[role, c] for c in LABELS) == int(a[field]), key)
            if role != "P":
                for c in LABELS:
                    require(totals[role, c] == int(a[field + "_" + c.lower()]), key)
        require(len({r["group_id"] for r in rows if r[key] == "P"}) == int(a["purged_groups"]), key)
        require(int(a["overlap_groups"]) == 0, key)
    return rows


if __name__ == "__main__":
    read_index()
    print("Verified 6,563 images, 5,568 groups and 10 partitions. No group overlap.")
