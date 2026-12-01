"""Fit and evaluate the fixed FD001 experiment, then build the offline demo data."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parent
SEED = 20261201
FILES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
# NASA columns are engine ID, cycle, three operating settings, and 21 sensor readings.
FEATURE_COLUMNS = [1, *range(5, 26)]
FEATURE_NAMES = ["cycle", *[f"s{i}" for i in range(1, 22)]]


def read_member(archive, name):
    data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected FD001 file revision: {name}")
    return np.loadtxt(io.BytesIO(data))


def trajectories(rows):
    engines = {}
    for engine_id in sorted(set(rows[:, 0].astype(int))):
        engine = rows[rows[:, 0] == engine_id]
        if not np.array_equal(engine[:, 1], np.arange(1, len(engine) + 1)):
            raise ValueError(f"Cycles out of sequence in engine {engine_id}")
        engines[int(engine_id)] = engine
    return engines


def fit(engines):
    ids = sorted(engines)
    random.Random(SEED).shuffle(ids)
    fitting, held_out = sorted(ids[:80]), sorted(ids[80:])
    rows = np.concatenate([engines[i] for i in fitting])
    labels = np.concatenate([len(engines[i]) - engines[i][:, 1] for i in fitting])
    # Test exact constancy before scaling; tiny floating-point variance can be spurious.
    candidates = rows[:, FEATURE_COLUMNS]
    selected = np.flatnonzero(np.ptp(candidates, axis=0) > 0)
    x = candidates[:, selected]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    bias = float(labels.mean())
    coefficients, _, rank, _ = np.linalg.lstsq((x - mean) / scale, labels - bias, rcond=None)
    model = {
        "method": "Standardized ordinary least squares with a zero floor and no upper cap",
        "features": [FEATURE_NAMES[i] for i in selected],
        "columns": [FEATURE_COLUMNS[i] for i in selected],
        "mean": mean.tolist(), "scale": scale.tolist(), "coefficients": coefficients.tolist(),
        "intercept": bias, "matrixRank": int(rank),
        "medianLifetime": float(np.median([len(engines[i]) for i in fitting])),
    }
    return model, fitting, held_out


def estimates(model, row):
    values = row[model["columns"]]
    z = (values - model["mean"]) / model["scale"]
    predicted = model["intercept"] + float(z @ model["coefficients"])
    age_only = model["medianLifetime"] - row[1]
    return {"sensor": max(0.0, predicted), "age": max(0.0, float(age_only))}


def score(observations):
    result = {"engines": len(observations)}
    for method in ("sensor", "age"):
        errors = np.array([row[method] - row["truth"] for row in observations])
        result[method] = {
            "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.mean(errors**2))),
            "late": int(np.sum(errors > 0)),
        }
    return result


def observation(model, row, truth):
    return {"engine": int(row[0]), "cycle": int(row[1]), "truth": int(truth), **estimates(model, row)}


def validation(model, training, held_out):
    results = {}
    for horizon in (100, 20):
        observations = []
        for engine_id in held_out:
            engine = training[engine_id]
            cycle = len(engine) - horizon
            if cycle < 1:
                raise ValueError(f"Engine {engine_id} is too short for the preselected horizon")
            observations.append(observation(model, engine[cycle - 1], horizon))
        results[str(horizon)] = {"scores": score(observations), "predictions": observations}
    return results


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build(archive_path, destination):
    with zipfile.ZipFile(archive_path) as archive:
        training = trajectories(read_member(archive, "train_FD001.txt"))
        model, fitting, held_out = fit(training)
        comparison = validation(model, training, held_out)
        # Keep the fit fixed. The official data enter here after all model decisions.
        testing = trajectories(read_member(archive, "test_FD001.txt"))
        targets = read_member(archive, "RUL_FD001.txt")
    if sorted(testing) != list(range(1, len(targets) + 1)):
        raise ValueError("Endpoint truth cannot be aligned by official engine ID")
    endpoints = [observation(model, engine[-1], targets[i - 1]) for i, engine in testing.items()]
    scores = {key: value["scores"] for key, value in comparison.items()} | {"official": score(endpoints)}
    evidence = {
        "dataset": "NASA C-MAPSS FD001", "sourceSHA256": FILES, "seed": SEED,
        "fittingIDs": fitting, "validationIDs": held_out,
        "trainingRows": sum(map(len, training.values())), "fitRows": sum(len(training[i]) for i in fitting),
        "testRows": sum(map(len, testing.values())), "scores": scores,
    }
    display = {
        "model": model,
        "scores": scores,
        # Publish computed estimates only. Array index zero denotes observed cycle one.
        "engines": {i: [estimates(model, row)["sensor"] for row in engine] for i, engine in testing.items()},
    }
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "model.json", model)
    write_json(destination / "evaluation.json", evidence)
    payload = json.dumps(display, separators=(",", ":"), allow_nan=False)
    (destination / "demo-data.js").write_text(f"window.FD001 = {payload};\n", encoding="utf-8")
    print(json.dumps(display["scores"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original CMAPSSData.zip containing the FD001 files")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    build(args.archive, args.output)
