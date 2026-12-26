"""Verify public files without accessing study data or fitting models."""

import csv
import math
import json
import statistics
import hashlib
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
    seeds = rows("R3_seed_metrics.csv")
    assert len(seeds) == 15
    by_seed = {(r["model"], int(r["base_seed"])): r for r in seeds}
    base = (1042, 2042, 3042, 4042, 5042)
    for model in models:
        for metric in ("accuracy", "macro_f1", "recall_Normal", "recall_Corrected", "recall_Reversal"):
            values = [float(by_seed[model, seed][metric]) for seed in base]
            for key, value in [(metric, statistics.mean(values)), (metric + "_seed_sd", statistics.stdev(values))]:
                assert math.isclose(value, float(models[model][key]), abs_tol=1e-12)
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
        d = [float(by_seed[left, seed][metric]) - float(by_seed[right, seed][metric]) for seed in base]
        assert sum(v < 0 for v in d) == int(row["seeds_negative"])
        assert sum(v > 0 for v in d) == int(row["seeds_positive"])
        assert math.isclose(statistics.stdev(d), float(row["seed_sd"]), abs_tol=1e-12)
        margin = 2.7764451051977987 * statistics.stdev(d) / math.sqrt(5)
        for side, sign in (("low", -1), ("high", 1)):
            value = float(row["conditional_seed_t_" + side])
            assert math.isclose(statistics.mean(d) + sign * margin, value, abs_tol=1e-11)
        difference = float(models[left][metric]) - float(models[right][metric])
        assert math.isclose(float(row["effect"]), difference, abs_tol=1e-12), row


def check_files():
    sys.path.insert(0, str(ROOT / "tools"))
    import verify_index
    index = verify_index.read_index()
    for row in rows("R2_source_results.csv"):
        assert sum(r["source"] == row["source"] for r in index) == int(row["n"])
    config = json.loads((REVISION / "config/protocol.json").read_text())
    lock = json.loads((ROOT / "provenance/replication_lock.json").read_text())
    assert config["pass6_source_sha256"] == lock["source_sha256"]
    expected = dict(lock["source_sha256"])
    expected["src/run_replication.py"] = "d21913e7b22c2b0187a6c62e6a4c3b47ceebe076727d48ba70651ae325ba0713"
    expected["protocol.json"] = config["pass6_protocol_sha256"]
    expected.update(json.loads((ROOT / "provenance/analysis_lock.json").read_text())["analysis_source_sha256"])
    for name, digest in expected.items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == digest, name
    for path in [*ROOT.glob("*.md"), REVISION / "README.md", ROOT / "index/README.md"]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            destination, _, anchor = link.partition("#")
            target = path.parent / destination
            assert target.exists(), (path, link)
            if anchor:
                headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                assert anchor in {heading.lower().replace(" ", "-") for heading in headings}
    for directory in (ROOT / "src", REVISION / "code", ROOT / "tools"):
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
    if not __debug__:
        sys.exit("Run without Python optimization to enable checks.")
    check_files()
    check_tables()
    check_synthetic_statistics()
    print("Public repository checks passed.")
