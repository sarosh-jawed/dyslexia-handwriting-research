"""Verify public files without accessing study data or fitting models."""

import csv
import math
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = ROOT / "revisions" / "icrest2027_r2_r3"


def rows(name):
    with (REVISION / "tables" / name).open(encoding="utf-8", newline="") as table:
        return list(csv.DictReader(table))


def check_tables():
    source_rows = rows("R2_source_results.csv")
    assert len(source_rows) == 10
    assert {(row["source"], row["model"]) for row in source_rows} == {
        (f"S{source}", model) for source in range(1, 6) for model in ("H1", "A1")
    }
    for row in source_rows:
        assert row["seed"] == "42"
        assert math.isclose(float(row["accuracy"]), int(row["correct"]) / int(row["n"]))
    for model in ("H1", "A1"):
        assert sum(int(row["n"]) for row in source_rows if row["model"] == model) == 6563

    model_rows = rows("R3_model_summary.csv")
    models = {row["model"]: row for row in model_rows}
    assert len(model_rows) == 3 and set(models) == {"CNN", "H1", "A1"}
    assert all(
        (row["seeds"], row["n_unique"], row["fold_seed_jobs"]) == ("5", "6563", "25")
        for row in models.values()
    )
    effects = rows("R3_effects.csv")
    assert len(effects) == 6
    assert {(row["contrast"], row["metric"]) for row in effects} == {
        (contrast, metric)
        for contrast in ("H1 minus CNN", "A1 minus CNN", "H1 minus A1")
        for metric in ("accuracy", "macro_f1")
    }
    for row in effects:
        left, right = row["contrast"].split(" minus ")
        metric = row["metric"]
        difference = float(models[left][metric]) - float(models[right][metric])
        assert math.isclose(float(row["effect"]), difference, abs_tol=1e-12), row


def check_files():
    for path in (ROOT / "README.md", REVISION / "README.md"):
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            destination, _, anchor = link.partition("#")
            target = path.parent / destination
            assert target.exists(), (path, link)
            if anchor:
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                assert anchor in {heading.lower().replace(" ", "-") for heading in headings}
    for directory in (ROOT / "src", REVISION / "code"):
        for source in directory.glob("*.py"):
            compile(source.read_bytes(), str(source), "exec")


def check_synthetic_statistics():
    sys.path.insert(0, str(ROOT / "src"))
    import verify_statistics_synthetic

    with tempfile.TemporaryDirectory() as temporary:
        verify_statistics_synthetic.ROOT = Path(temporary)
        (verify_statistics_synthetic.ROOT / "provenance").mkdir()
        verify_statistics_synthetic.main()


if __name__ == "__main__":
    check_files()
    check_tables()
    check_synthetic_statistics()
    print("Public repository checks passed.")
