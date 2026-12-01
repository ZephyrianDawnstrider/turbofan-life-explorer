"""Independently replay the three FD001 models from the original NASA ZIP."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import zipfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASHES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
CHANNELS = {"s2": 6, "s4": 8, "s7": 11, "s11": 15}
METHODS = ("age", "sensor", "lstm")
SEED = 20261201


def close(actual, expected):
    assert np.shape(actual) == np.shape(expected), (np.shape(actual), np.shape(expected))
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-11, equal_nan=False)


def keys(value, *expected):
    assert set(value) == set(expected), (set(value) - set(expected), set(expected) - set(value))


def load_source(archive_path):
    tables = []
    with zipfile.ZipFile(archive_path) as archive:
        for name, expected_hash in SOURCE_HASHES.items():
            member = archive.read(name)
            assert hashlib.sha256(member).hexdigest() == expected_hash, name
            tables.append(np.loadtxt(io.BytesIO(member)))
    train, test, targets = tables
    assert train.shape == (20631, 26) and test.shape == (13096, 26) and targets.shape == (100,)
    fleets = []
    for table in (train, test):
        engines = {i: table[table[:, 0] == i] for i in range(1, 101)}
        for rows in engines.values():
            assert len(rows) and np.array_equal(rows[:, 1], np.arange(1, len(rows) + 1))
        fleets.append(engines)
    return *fleets, targets


def verify_fit(model, evidence, train):
    ids = list(range(1, 101))
    random.Random(SEED).shuffle(ids)
    fitting, validation = sorted(ids[:80]), sorted(ids[80:])
    assert evidence["seed"] == SEED == model["lstm"]["seed"]
    assert evidence["fittingIDs"] == fitting and evidence["validationIDs"] == validation
    fit = np.concatenate([train[i] for i in fitting])
    y = np.concatenate([len(train[i]) - train[i][:, 1] for i in fitting])
    assert (evidence["trainingRows"], evidence["testRows"], evidence["fitRows"]) == (20631, 13096, len(fit))
    columns = [c for c in (1, *range(5, 26)) if np.ptp(fit[:, c]) > 0]
    names = ["cycle" if c == 1 else f"s{c - 4}" for c in columns]
    assert model["columns"] == columns and model["features"] == names
    close(model["mean"], [fit[:, c].mean() for c in columns])
    close(model["scale"], [fit[:, c].std() for c in columns])
    close(model["medianLifetime"], np.median([len(train[i]) for i in fitting]))
    close(model["intercept"], y.mean())
    # Confirm a full-rank least-squares solution without fitting another model.
    x = (fit[:, columns] - model["mean"]) / model["scale"]
    assert np.linalg.matrix_rank(x) == model["matrixRank"] == len(columns)
    residual = x @ model["coefficients"] + model["intercept"] - y
    close(x.T @ residual / len(x), np.zeros(len(columns)))
    return validation


def recurrent_weights(model):
    network = model["lstm"]
    assert network["features"] == ["cycle", *CHANNELS]
    assert (network["window"], network["hiddenSize"], network["targetScale"]) == (20, 16, 100)
    assert network["gateOrder"] == ["i", "f", "g", "o"]
    assert network["firstWindowPadding"] == "repeat first observation"
    shapes = {"kernel": (21, 64), "bias": (64,), "output": (16,), "outputBias": (1,)}
    keys(network["weights"], *shapes)
    weights = {name: np.asarray(value) for name, value in network["weights"].items()}
    for name, shape in shapes.items():
        assert weights[name].shape == shape and np.isfinite(weights[name]).all(), name
    return weights


def history_from_source(rows, model):
    # Each mean uses one to ten observations, stopping at the displayed cycle.
    lengths = np.minimum(np.arange(1, len(rows) + 1), 10)
    history = {}
    for name, column in CHANNELS.items():
        index = model["features"].index(name)
        z = (rows[:, column] - model["mean"][index]) / model["scale"][index]
        trailing_sum = np.convolve(z, np.ones(10), mode="full")[:len(rows)]
        history[name] = np.round(trailing_sum / lengths, 1)
    return history


def sequence_predictions(ages, history, ends, weights):
    # Precompute the observed inputs' gate contributions separately from the
    # recurrent contributions. Each requested endpoint starts from zero state.
    features = np.column_stack((ages, *history.values()))
    observations = features @ weights["kernel"][:5] + weights["bias"]
    recurrent = weights["kernel"][5:]
    hidden = np.zeros((len(ends), 16))
    cell = np.zeros_like(hidden)
    def sigmoid(value):
        return (1 + np.tanh(value / 2)) / 2

    for lookback in range(19, -1, -1):
        observed = observations[np.maximum(0, ends - lookback)]
        write, retain, candidate, expose = np.hsplit(observed + hidden @ recurrent, 4)
        cell = sigmoid(retain) * cell + sigmoid(write) * np.tanh(candidate)
        hidden = sigmoid(expose) * np.tanh(cell)
    return np.maximum(0, 100 * (hidden @ weights["output"] + weights["outputBias"][0]))


def replay(rows, ends, model, weights):
    z = (rows[:, model["columns"]] - model["mean"]) / model["scale"]
    history = history_from_source(rows, model)
    predictions = {
        "age": np.maximum(0, model["medianLifetime"] - rows[ends, 1]),
        "sensor": np.maximum(0, model["intercept"] + z[ends] @ model["coefficients"]),
        "lstm": sequence_predictions(z[:, 0], history, ends, weights),
    }
    return history, predictions


def cutoff(engine, cycle, truth, predictions):
    return {"engine": engine, "cycle": int(cycle), "truth": int(truth),
            **{method: float(values[-1]) for method, values in predictions.items()}}


def verify_group(group, observations, public):
    keys(group, "scores", *([] if public else ["predictions"]))
    if not public:
        recorded = {r["engine"]: r for r in group["predictions"]}
        assert len(recorded) == len(group["predictions"]) == len(observations)
        for expected in observations:
            actual = recorded[expected["engine"]]
            keys(actual, *expected)
            for name in expected:
                close(actual[name], expected[name])
    scores = group["scores"]
    keys(scores, "engines", *METHODS)
    assert scores["engines"] == len(observations)
    maes = {}
    for method in METHODS:
        errors = np.array([r[method] - r["truth"] for r in observations])
        metric = scores[method]
        keys(metric, "mae", "rmse", "late")
        maes[method] = np.abs(errors).mean()
        close(metric["mae"], maes[method])
        close(metric["rmse"], np.sqrt(np.mean(errors ** 2)))
        assert metric["late"] == int(np.sum(errors > 0))
    return maes


def check(archive_path, artifacts, require_public=False):
    evidence = json.loads((artifacts / "evaluation.json").read_bytes())
    model = json.loads((artifacts / "model.json").read_bytes())
    script = (artifacts / "demo-data.js").read_text(encoding="utf-8").strip()
    assert script.startswith("window.FD001 = ") and script.endswith(";")
    demo = json.loads(script.removeprefix("window.FD001 = ")[:-1])
    keys(demo, "engines", "model", "scores", "selected", "history")
    assert demo["model"] == model and demo["scores"] == evidence["scores"]
    assert evidence["sourceSHA256"] == SOURCE_HASHES
    public = "predictions" not in evidence["official"]
    assert public or not require_public, "Public verification found per-engine evaluation rows"
    if public:
        keys(evidence, "dataset", "sourceSHA256", "seed", "fittingIDs", "validationIDs", "trainingRows",
             "fitRows", "testRows", "validation", "official", "selected", "selection", "scores")
        keys([p.name for p in artifacts.iterdir()], "demo-data.js", "evaluation.json", "model.json")
        keys(model, "method", "features", "columns", "mean", "scale", "coefficients", "intercept",
             "matrixRank", "medianLifetime", "lstm", "selection", "selected")
        keys(model["lstm"], "method", "features", "window", "hiddenSize", "firstWindowPadding", "gateOrder",
             "targetScale", "targetCap", "seed", "training", "weights")
        keys(model["lstm"]["training"], "epochs", "batchSize", "stride", "includeFinalCycle", "windows",
             "updates", "loss", "huberDeltaCycles", "optimizer", "learningRate")
    keys(demo["history"], "channels", "window", "decimals", "method")
    assert demo["history"]["channels"] == list(CHANNELS)
    assert (demo["history"]["window"], demo["history"]["decimals"]) == (10, 1)
    train, test, labels = load_source(archive_path)
    validation = verify_fit(model, evidence, train)
    weights = recurrent_weights(model)
    assert set(demo["engines"]) == {str(i) for i in test}
    groups = {"100": [], "20": [], "official": []}
    for i, rows in test.items():
        record = demo["engines"][str(i)]
        keys(record, "history", "predictions", *([] if public else ["readings", "endpointTruth"]))
        if not public:
            np.testing.assert_array_equal(record["readings"], rows[:, model["columns"]])
            assert record["endpointTruth"] == labels[i - 1]
        history, predictions = replay(rows, np.arange(len(rows)), model, weights)
        keys(record["predictions"], *METHODS)
        keys(record["history"], *CHANNELS)
        for name, values in history.items():
            np.testing.assert_array_equal(record["history"][name], values, err_msg=f"Engine {i} {name}")
        for method, values in predictions.items():
            close(record["predictions"][method], values)
        groups["official"].append(cutoff(i, rows[-1, 1], labels[i - 1], predictions))
    for horizon in (100, 20):
        for i in validation:
            rows = train[i][:-horizon]
            assert len(rows) > 0
            _, predictions = replay(rows, np.array([len(rows) - 1]), model, weights)
            groups[str(horizon)].append(cutoff(i, rows[-1, 1], horizon, predictions))
    keys(evidence["scores"], *groups)
    keys(evidence["validation"], "20", "100")
    maes = {}
    for key, observations in groups.items():
        group = evidence["official"] if key == "official" else evidence["validation"][key]
        assert group["scores"] == evidence["scores"][key]
        maes[key] = verify_group(group, observations, public)
    selection = model["selection"]
    keys(selection, "tieOrder", "winner", "meanValidationMAE", "criterion")
    assert selection == evidence["selection"] and selection["tieOrder"] == list(METHODS)
    keys(selection["meanValidationMAE"], *METHODS)
    average = {m: (maes["100"][m] + maes["20"][m]) / 2 for m in METHODS}
    for method in METHODS:
        close(selection["meanValidationMAE"][method], average[method])
    winner = min(average, key=average.get)
    assert winner == selection["winner"] == model["selected"] == evidence["selected"] == demo["selected"]
    export = "derived-only public" if public else "local"
    print(f"PASS ({export}): NASA hashes, 80/20 split, fit-only scales and baselines; "
          f"all 13,096 cycles' four causal histories and three predictions; "
          f"140 cutoff scores and validation-only selection ({winner}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--public", action="store_true", help="Require derived-only export")
    args = parser.parse_args()
    check(args.archive, args.artifacts, require_public=args.public or Path(__file__).name == "verify.py")
