"""Single-layer NumPy LSTM, trained end to end on causal FD001 windows."""

import numpy as np


CHANNELS = ("s2", "s4", "s7", "s11")
HISTORY_LENGTH = 10
WINDOW = 20
HIDDEN = 16
TARGET_SCALE = 100.0
TARGET_CAP = 130
STRIDE = 4
EPOCHS = 24
BATCH_SIZE = 64
LEARNING_RATE = 0.002
HUBER_DELTA = 0.2


def inputs(engine, model):
    """Return age z-score and four public, one-decimal trailing sensor summaries."""
    indices = [model["features"].index(name) for name in CHANNELS]
    columns = np.array(model["columns"])[indices]
    mean = np.array(model["mean"])[indices]
    scale = np.array(model["scale"])[indices]
    standardized = (engine[:, columns] - mean) / scale
    prefix = np.vstack((np.zeros(len(CHANNELS)), np.cumsum(standardized, axis=0)))
    stop = np.arange(1, len(engine) + 1)
    start = np.maximum(0, stop - HISTORY_LENGTH)
    trailing = (prefix[stop] - prefix[start]) / (stop - start)[:, None]
    age = (engine[:, 1] - model["mean"][0]) / model["scale"][0]
    return np.column_stack((age, np.round(trailing, 1)))


def windows(features, ends, window=WINDOW):
    """Each zero-based end index sees the current row and up to 19 past rows."""
    indices = np.maximum(ends[:, None] - np.arange(window - 1, -1, -1), 0)
    return features[indices]


def forward(x, weights, keep_states=False):
    hidden_size = weights["output"].size
    hidden = np.zeros((len(x), hidden_size))
    cell = np.zeros_like(hidden)
    history = []
    for step in range(x.shape[1]):
        combined = np.concatenate((x[:, step], hidden), axis=1)
        affine = combined @ weights["kernel"] + weights["bias"]
        input_gate, forget_gate, candidate, output_gate = np.split(affine, 4, axis=1)
        input_gate = 1.0 / (1.0 + np.exp(-input_gate))
        forget_gate = 1.0 / (1.0 + np.exp(-forget_gate))
        candidate = np.tanh(candidate)
        output_gate = 1.0 / (1.0 + np.exp(-output_gate))
        previous_cell = cell
        cell = forget_gate * previous_cell + input_gate * candidate
        tanh_cell = np.tanh(cell)
        hidden = output_gate * tanh_cell
        if keep_states:
            history.append((combined, previous_cell, input_gate, forget_gate,
                            candidate, output_gate, tanh_cell))
    prediction = hidden @ weights["output"] + weights["outputBias"][0]
    return prediction, hidden, history


def gradients(x, target, weights):
    prediction, hidden, states = forward(x, weights, keep_states=True)
    # Derivative of mean Huber loss in units of 100 cycles.
    residual = np.clip(prediction - target, -HUBER_DELTA, HUBER_DELTA) / len(x)
    grad = {key: np.zeros_like(value) for key, value in weights.items()}
    grad["output"] = hidden.T @ residual
    grad["outputBias"][0] = residual.sum()
    d_hidden = residual[:, None] * weights["output"]
    d_cell = np.zeros_like(d_hidden)
    for combined, previous_cell, i, f, g, o, tanh_cell in reversed(states):
        d_cell += d_hidden * o * (1 - tanh_cell ** 2)
        preactivation = np.concatenate((
            d_cell * g * i * (1 - i), d_cell * previous_cell * f * (1 - f),
            d_cell * i * (1 - g ** 2), d_hidden * tanh_cell * o * (1 - o),
        ), axis=1)
        grad["kernel"] += combined.T @ preactivation
        grad["bias"] += preactivation.sum(axis=0)
        d_hidden = preactivation @ weights["kernel"][x.shape[2]:].T
        d_cell = d_cell * f
    return grad


def fit(fitting_engines, baseline, seed):
    """Uses fitting engines only. All architecture and optimizer choices are fixed."""
    rng = np.random.default_rng(seed)
    sequences, labels = [], []
    for engine in fitting_engines:
        # Include the last observed cycle/failure even when it is off-stride.
        ends = np.unique(np.r_[np.arange(0, len(engine), STRIDE), len(engine) - 1])
        sequences.append(windows(inputs(engine, baseline), ends))
        labels.append(np.minimum(len(engine) - 1 - ends, TARGET_CAP) / TARGET_SCALE)
    x = np.concatenate(sequences)
    y = np.concatenate(labels)
    fan_in = x.shape[2] + HIDDEN
    limit = np.sqrt(6 / (fan_in + HIDDEN))
    weights = {
        "kernel": rng.uniform(-limit, limit, (fan_in, 4 * HIDDEN)),
        "bias": np.zeros(4 * HIDDEN),
        "output": rng.normal(0, 1 / np.sqrt(HIDDEN), HIDDEN),
        "outputBias": np.array([y.mean()]),
    }
    weights["bias"][HIDDEN:2 * HIDDEN] = 1.0
    first = {key: np.zeros_like(value) for key, value in weights.items()}
    second = {key: np.zeros_like(value) for key, value in weights.items()}
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for start in range(0, len(y), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            grad = gradients(x[batch], y[batch], weights)
            step += 1
            for key, derivative in grad.items():
                first[key] = 0.9 * first[key] + 0.1 * derivative
                second[key] = 0.999 * second[key] + 0.001 * derivative ** 2
                m = first[key] / (1 - 0.9 ** step)
                v = second[key] / (1 - 0.999 ** step)
                weights[key] -= LEARNING_RATE * m / (np.sqrt(v) + 1e-8)
    return {
        "method": "Single-layer LSTM regression with an uncapped output and zero floor",
        "features": ["cycle", *CHANNELS], "window": WINDOW, "hiddenSize": HIDDEN,
        "firstWindowPadding": "repeat first observation", "gateOrder": ["i", "f", "g", "o"],
        "targetScale": TARGET_SCALE, "targetCap": TARGET_CAP, "seed": seed,
        "training": {"epochs": EPOCHS, "batchSize": BATCH_SIZE, "stride": STRIDE,
                     "includeFinalCycle": True, "windows": len(y), "updates": step,
                     "loss": "Huber", "huberDeltaCycles": HUBER_DELTA * TARGET_SCALE,
                     "optimizer": "Adam", "learningRate": LEARNING_RATE},
        "weights": {key: value.tolist() for key, value in weights.items()},
    }


def predict(features, ends, model):
    weights = {key: np.asarray(value) for key, value in model["weights"].items()}
    prediction, _, _ = forward(windows(features, ends, model["window"]), weights)
    return np.maximum(0.0, model["targetScale"] * prediction)
