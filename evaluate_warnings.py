"""Replay the released FD001 model and score the first three-reading warning per engine."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import zipfile

import train
import lstm
import numpy as np


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def warning_cycles(estimates):
    """Return one-based onset cycles. A reading above 30 clears the warning."""
    streak = 0
    onsets = []
    for cycle, estimate in enumerate(estimates, start=1):
        streak = streak + 1 if estimate <= 30 else 0
        if streak == 3:
            onsets.append(cycle)
    return onsets


def replay(fleet, model):
    predictions = {}
    for engine_id, rows in fleet.items():
        features = lstm.inputs(rows, model)
        predictions[engine_id] = lstm.predict(features, np.arange(len(rows)), model["lstm"])
    return predictions


def outcome(lead, remaining_at_cutoff):
    if lead is None:
        if remaining_at_cutoff > 30:
            return "unwarned_before_window"
        if remaining_at_cutoff > 0:
            return "unwarned_partial_window"
        return "missed_through_failure"
    if lead > 30:
        return "too_early"
    if lead > 0:
        return "in_window"
    return "at_failure"


def score(predictions, endpoint_truth):
    counts = Counter()
    episode_counts = Counter()
    leads = []
    for engine_id, estimates in predictions.items():
        onsets = warning_cycles(estimates)
        episode_counts[len(onsets)] += 1
        remaining = endpoint_truth[engine_id]
        lead = None
        if onsets:
            lead = len(estimates) - onsets[0] + remaining
            leads.append(lead)
        counts[outcome(lead, remaining)] += 1
    return {
        "engines": len(predictions), "observations": sum(map(len, predictions.values())),
        "first_warning_outcomes": dict(sorted(counts.items())),
        "engines_by_number_of_warning_episodes": dict(sorted(episode_counts.items())),
        "first_warning_lead_cycles": (
            {"minimum": min(leads), "median": median(leads), "maximum": max(leads)}
            if leads else None
        ),
    }


def evaluate(archive_path):
    model = json.loads((ARTIFACTS / "model.json").read_bytes())
    split = json.loads((ARTIFACTS / "evaluation.json").read_bytes())
    validation = split["validationIDs"]
    assert len(set(validation)) == 20 and len(set(split["fittingIDs"])) == 80
    assert set(validation).isdisjoint(split["fittingIDs"])

    with zipfile.ZipFile(archive_path) as archive:
        training = train.trajectories(train.read_member(archive, "train_FD001.txt"))
        testing = train.trajectories(train.read_member(archive, "test_FD001.txt"))
        held_out = replay({i: training[i] for i in validation}, model)
        official = replay(testing, model)
        targets = train.read_member(archive, "RUL_FD001.txt")
    assert sorted(testing) == list(range(1, len(targets) + 1))
    official_truth = {i: int(targets[i - 1]) for i in testing}
    estimates = official[42]
    onset = warning_cycles(estimates)[0]
    return {
        "validation": score(held_out, dict.fromkeys(validation, 0)),
        "official_observed_histories": score(official, official_truth),
        "official_042": {
            "first_warning_cycle": onset,
            "three_triggering_estimates": estimates[onset - 3:onset].tolist(),
            "lead_at_first_warning": len(estimates) - onset + official_truth[42],
            "last_observed_cycle": len(estimates), "last_estimate": float(estimates[-1]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original NASA CMAPSSData.zip")
    args = parser.parse_args()
    assert warning_cycles([30, 30, 30.01, 30, 30, 30, 29, 31, 30, 30, 30]) == [6, 11]
    assert [outcome(lead, 0) for lead in (31, 30, 1, 0, None)] == [
        "too_early", "in_window", "in_window", "at_failure", "missed_through_failure"]
    assert [outcome(None, left) for left in (31, 30, 1)] == [
        "unwarned_before_window", "unwarned_partial_window", "unwarned_partial_window"]
    print(json.dumps(evaluate(args.archive), indent=2, allow_nan=False))
