"""Check the public replay and metrics against the original local NASA FD001 files."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import zipfile


def group(data):
    engines = defaultdict(list)
    for line in data.splitlines():
        row = [float(item) for item in line.split()]
        engines[int(row[0])].append(row)
    return engines


def check(archive_path, folder):
    evidence = json.loads((folder / "evaluation.json").read_bytes())
    model = json.loads((folder / "model.json").read_bytes())
    script = (folder / "demo-data.js").read_text(encoding="utf-8").strip()
    demo = json.loads(script.removeprefix("window.FD001 = ").removesuffix(";"))
    assert set(demo) == {"engines", "model", "scores"}
    assert demo["model"] == model and demo["scores"] == evidence["scores"]
    with zipfile.ZipFile(archive_path) as archive:
        inputs = {name: archive.read(name) for name in evidence["sourceSHA256"]}
    assert {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()} == evidence["sourceSHA256"]
    training = group(inputs["train_FD001.txt"])
    testing = group(inputs["test_FD001.txt"])
    truth = [int(value) for value in inputs["RUL_FD001.txt"].split()]
    fitting, validation = set(evidence["fittingIDs"]), set(evidence["validationIDs"])
    assert len(fitting) == 80 and len(validation) == 20 and fitting.isdisjoint(validation)
    assert fitting | validation == set(training)
    assert median(len(training[i]) for i in fitting) == model["medianLifetime"]
    assert set(map(int, demo["engines"])) == set(testing) == set(range(1, 101))

    def prediction(row):
        values = [(row[i] - mean) / scale for i, mean, scale in zip(model["columns"], model["mean"], model["scale"], strict=True)]
        return max(0.0, model["intercept"] + math.sumprod(values, model["coefficients"]))

    count = 0
    for i, rows in testing.items():
        for row, replay in zip(rows, demo["engines"][str(i)], strict=True):
            assert isinstance(replay, (float, int))
            assert math.isclose(replay, prediction(row), abs_tol=1e-9)
            count += 1
    assert count == 13096
    for key in ("100", "20", "official"):
        if key == "official":
            cutoffs = [(rows[-1], truth[i-1]) for i, rows in testing.items()]
        else:
            horizon = int(key)
            cutoffs = [(training[i][-horizon-1], horizon) for i in validation]
        scores = evidence["scores"][key]
        assert scores["engines"] == len(cutoffs)
        for method in ("sensor", "age"):
            estimates = [prediction(row) if method == "sensor" else max(0, model["medianLifetime"] - row[1]) for row, _ in cutoffs]
            errors = [est - target for est, (_, target) in zip(estimates, cutoffs)]
            assert math.isclose(scores[method]["mae"], fmean(map(abs, errors)), abs_tol=1e-9)
            assert math.isclose(scores[method]["rmse"], math.sqrt(fmean(e**2 for e in errors)), abs_tol=1e-9)
            assert scores[method]["late"] == sum(e > 0 for e in errors)
    print(f"PASS: {count:,} model predictions, 140 scoring cutoffs, source hashes and all aggregate metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    args = parser.parse_args()
    check(args.archive, args.artifacts)
