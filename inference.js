/* Causal inference shared by the offline and public FD001 explorers. */
(() => {
  "use strict";

  function sigmoid(value) {
    return 1 / (1 + Math.exp(-value));
  }

  function sequenceEstimate(model, engine, cycle) {
    const network = model.lstm;
    const {kernel, bias, output, outputBias} = network.weights;
    const width = network.hiddenSize;
    const features = network.features;
    const hidden = new Float64Array(width);
    const cell = new Float64Array(width);
    const gates = new Float64Array(width * 4);
    const input = new Float64Array(features.length + width);
    for (let step = cycle - network.window + 1; step <= cycle; step++) {
      const observedCycle = Math.max(1, step);
      input[0] = (observedCycle - model.mean[0]) / model.scale[0];
      for (let k = 1; k < features.length; k++) {
        input[k] = engine.history[features[k]][observedCycle - 1];
      }
      input.set(hidden, features.length);
      gates.set(bias);
      for (let i = 0; i < input.length; i++) {
        const weightRow = kernel[i];
        for (let j = 0; j < gates.length; j++) gates[j] += input[i] * weightRow[j];
      }
      for (let k = 0; k < width; k++) {
        const update = sigmoid(gates[k]) * Math.tanh(gates[2 * width + k]);
        cell[k] = sigmoid(gates[width + k]) * cell[k] + update;
        hidden[k] = sigmoid(gates[3 * width + k]) * Math.tanh(cell[k]);
      }
    }
    let result = outputBias[0];
    for (let i = 0; i < width; i++) result += hidden[i] * output[i];
    return Math.max(0, network.targetScale * result);
  }

  function predict(model, engine, cycle, method = model.selected) {
    if (!Number.isInteger(cycle) || cycle < 1 || cycle > engine.predictions.age.length) {
      throw new RangeError("Select an observed cycle for this engine.");
    }
    if (method === "lstm") return sequenceEstimate(model, engine, cycle);
    if (method === "age") return Math.max(0, model.medianLifetime - cycle);
    if (method !== "sensor") throw new RangeError("Unknown model.");
    // The public bundle stores only the fitted linear model's historical outputs.
    if (!engine.readings) return engine.predictions.sensor[cycle - 1];
    const row = engine.readings[cycle - 1];
    let estimate = model.intercept;
    for (let i = 0; i < row.length; i++) {
      estimate += (row[i] - model.mean[i]) / model.scale[i] * model.coefficients[i];
    }
    return Math.max(0, estimate);
  }

  window.FD001Inference = Object.freeze({predict});
})();
