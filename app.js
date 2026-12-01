"use strict";

(() => {
  const { model, engines, scores } = window.FD001;
  const selected = model.selected;
  const names = { lstm: "LSTM", sensor: "Linear", age: "Age only" };
  const colors = { lstm: "#087a73", sensor: "#a64b19", age: "#645986", reference: "#334853" };
  const el = (id) => document.getElementById(id);
  const engineSelect = el("engine"), modelSelect = el("model"), signalSelect = el("signal");
  const number = el("cycle-number"), slider = el("cycle"), truthToggle = el("truth-toggle");
  let currentCycle = 1;
  const calculatedHistory = new WeakMap();

  function lstmThrough(record, cycle) {
    if (!calculatedHistory.has(record)) calculatedHistory.set(record, []);
    const estimates = calculatedHistory.get(record);
    while (estimates.length < cycle) {
      estimates.push(window.FD001Inference.predict(model, record, estimates.length + 1, "lstm"));
    }
    return estimates.slice(0, cycle);
  }

  function engine() { return engines[engineSelect.value]; }
  function sensorName(key) { return "Sensor " + Number(key.slice(1)); }
  function option(value, label) {
    const node = document.createElement("option");
    node.value = value;
    node.textContent = label;
    return node;
  }
  function svgElement(tag, attributes, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }
  function axisStep(span) {
    const rough = span / 4;
    const magnitude = 10 ** Math.floor(Math.log10(rough));
    return magnitude * [1, 2, 2.5, 5, 10].find((factor) => factor >= rough / magnitude);
  }
  function drawPlot(svg, series, title, description, signed) {
    const width = Math.max(210, Math.round(svg.clientWidth || 380));
    const height = Math.round(svg.clientHeight || 175);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const left = 34, right = width - 13, top = 10, bottom = height - 24;
    const points = series.flatMap((line) => line.values);
    let min = signed ? Math.min(0, ...points) : 0;
    let max = Math.max(0, ...points);
    if (min === max) { min = signed ? -1 : 0; max = 1; }
    const step = axisStep(max - min);
    const lower = Math.floor(min / step) * step, upper = Math.ceil(max / step) * step;
    const x = (index) => left + (right - left) * index / Math.max(1, currentCycle - 1);
    const y = (value) => bottom - (bottom - top) * (value - lower) / (upper - lower);
    const label = { fill: "#506a69", "font-size": 10, "font-family": "Consolas, monospace" };
    const fragment = document.createDocumentFragment();
    const add = (tag, attributes, text) => fragment.append(svgElement(tag, attributes, text));
    add("title", {id: svg.id + "-title"}, title);
    add("desc", {id: svg.id + "-desc"}, description);
    for (let i = 0; i <= Math.round((upper - lower) / step); i++) {
      const value = Number((lower + i * step).toFixed(3)), row = y(value);
      const zero = signed && value === 0;
      add("line", {x1: left, x2: right, y1: row, y2: row, stroke: zero ? "#9cb5a9" : "#dce6e0", "stroke-dasharray": zero ? "4 3" : "none"});
      add("text", {...label, x: left - 5, y: row + 3, "text-anchor": "end"}, value);
    }
    const ticks = Math.min(currentCycle, width < 350 ? 4 : 6);
    for (let t = 0; t < ticks; t++) {
      const index = Math.round(t * (currentCycle - 1) / Math.max(1, ticks - 1));
      add("text", {...label, x: x(index), y: height - 6, "text-anchor": "middle"}, index + 1);
    }
    for (const line of series) {
      const coordinates = line.values.map((value, i) => `${x(i).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
      if (signed) add("polygon", {points: `${left},${y(0)} ${coordinates} ${x(currentCycle - 1)},${y(0)}`, fill: "#67bba0", "fill-opacity": .15});
      add("polyline", {id: line.id, points: coordinates, fill: "none", stroke: line.color, "stroke-width": line.width || 2, "stroke-dasharray": line.dash || "none", "stroke-linejoin": "round", "stroke-linecap": "round"});
      add("circle", {cx: x(currentCycle - 1), cy: y(line.values.at(-1)), r: 3.2, fill: line.color, stroke: "white", "stroke-width": 1});
    }
    svg.replaceChildren(fragment);
  }
  function drawHistories() {
    const record = engine(), channel = signalSelect.value;
    const values = record.history[channel].slice(0, currentCycle), value = values.at(-1);
    const context = `Engine ${engineSelect.value.padStart(3, "0")} · Cycles 1–${currentCycle}`;
    el("signal-subtitle").textContent = el("trace-subtitle").textContent = context;
    el("signal-value").value = `${value > 0 ? "+" : ""}${value.toFixed(1)} SD`;
    el("signal-note").textContent = `Each point averages up to 10 observed cycles of ${sensorName(channel).toLowerCase()}, ending at that cycle. Values use the training mean and standard deviation and are rounded to one decimal.`;
    drawPlot(el("signal-chart"), [{id: "signal-trace", values, color: colors.lstm, width: 2.4}], "Observed sensor history", `${context}. ${sensorName(channel)} ends at ${value} standard deviations from the training mean.`, true);
    const lines = [
      {id: "age-trace", values: record.predictions.age.slice(0, currentCycle), color: colors.age, dash: "2 4"},
      {id: "sensor-trace", values: record.predictions.sensor.slice(0, currentCycle), color: colors.sensor, dash: "6 4"},
      {id: "lstm-trace", values: lstmThrough(record, currentCycle), color: colors.lstm, width: 2.4},
    ];
    const hasTruth = Number.isFinite(record.endpointTruth), showTruth = hasTruth && truthToggle.checked;
    el("ref-control").hidden = !hasTruth;
    el("reference").hidden = el("ref-legend").hidden = !showTruth;
    if (showTruth) {
      const finalCycle = record.predictions.age.length, truth = finalCycle + record.endpointTruth - currentCycle;
      const error = Number(el("predicted").dataset.cycles) - truth;
      const miss = Math.abs(error) < .05 ? "within 0.05 cycles" : `${Math.abs(error).toFixed(1)} cycles ${error > 0 ? "late" : "early"}`;
      const source = currentCycle === finalCycle ? "NASA supplied this endpoint label." : "This reference uses NASA’s endpoint label and the cycles between this point and the endpoint.";
      el("reference").textContent = `Actual remaining life: ${truth} cycles. The ${names[modelSelect.value]} estimate is ${miss}. ${source}`;
      lines.push({id: "reference-trace", values: Array.from({length: currentCycle}, (_, i) => finalCycle + record.endpointTruth - i - 1), color: colors.reference, dash: "7 3 2 3"});
    }
    drawPlot(el("chart"), lines, "Prediction history", `${context}. Lines show recorded predictions from the LSTM, linear and age-only models.`, false);
  }
  function displayInputs(record) {
    el("readings-panel").hidden = !record.readings;
    if (!record.readings) return;
    const values = model.features.map((key, i) => {
      const group = document.createElement("div"), name = document.createElement("dt"), value = document.createElement("dd");
      name.textContent = i === 0 ? "Cycle" : sensorName(key);
      value.textContent = record.readings[currentCycle - 1][i];
      group.append(name, value);
      return group;
    });
    el("channels").replaceChildren(...values);
  }
  function displayWarning(record, predictions) {
    const episodes = [];
    let run = 0;
    for (let i = 0; i < currentCycle; i++) {
      if (predictions[i] <= 30) {
        run++;
        if (run === 3) episodes.push({start: i + 1, clear: null});
      } else {
        if (run >= 3) episodes.at(-1).clear = i + 1;
        run = 0;
      }
    }
    const active = run >= 3;
    const state = el("warning-state");
    state.textContent = active ? "Warning active" : run ? "Awaiting confirmation" : episodes.length ? "Warning cleared" : "No warning";
    state.dataset.active = String(active);
    el("warning-jump").hidden = !active;
    const engineId = engineSelect.value.padStart(3, "0");
    const estimate = predictions[currentCycle - 1].toFixed(1);
    const projectedEndpoint = Math.round(currentCycle + predictions[currentCycle - 1]);
    el("warning-current").textContent = `Engine ${engineId} · Cycle ${currentCycle} · LSTM estimate ${estimate} cycles remaining. Projected simulated endpoint around cycle ${projectedEndpoint}.`;
    const recent = predictions.slice(Math.max(0, currentCycle - 3), currentCycle).map(value => value.toFixed(1));
    const reason = active ? `Active since cycle ${episodes.at(-1).start}.`
      : run ? `${run} of 3 consecutive qualifying estimates.`
      : episodes.length ? `Most recent warning cleared at cycle ${episodes.at(-1).clear}.` : "The trigger has not been reached.";
    el("warning-reason").textContent = `${reason} Recent estimates in order were ${recent.join(" → ")} cycles.`;
    el("warning-empty").hidden = episodes.length > 0;
    el("warning-episodes").replaceChildren(...episodes.map(({start, clear}) => {
      const item = document.createElement("li");
      item.textContent = clear === null ? `Triggered at cycle ${start} and remains active.` : `Triggered at cycle ${start} and cleared at cycle ${clear}.`;
      return item;
    }));
    const inspect = el("inspect-trigger");
    inspect.hidden = episodes.length === 0;
    inspect.value = episodes.length ? episodes[0].start : "";
    inspect.textContent = episodes.length ? `Inspect first trigger · cycle ${inspect.value}` : "Inspect first trigger";
    el("warning-briefs").hidden = !active;
    // Clear the previous selection's evidence when the cursor moves before its warning.
    el("warning-evidence").replaceChildren();
    el("warning-evidence-period").textContent = "";
    el("pilot-brief").textContent = "";
    if (!active) return;
    const from = Math.max(1, currentCycle - 9);
    el("warning-evidence-period").textContent = `Cycles ${from} to ${currentCycle}. Each pair shows the observed channel’s trailing mean at those two cycles, in standard deviations from its training mean.`;
    for (const [channel, values] of Object.entries(record.history)) {
      const group = document.createElement("div"), label = document.createElement("dt"), pair = document.createElement("dd");
      label.textContent = sensorName(channel);
      pair.textContent = `${values[from - 1].toFixed(1)} → ${values[currentCycle - 1].toFixed(1)} SD`;
      group.append(label, pair);
      el("warning-evidence").append(group);
    }
    el("pilot-brief").textContent = `Engine ${engineId} has an active simulator warning at cycle ${currentCycle}. The model projects about ${estimate} cycles remaining, placing the simulated endpoint around cycle ${projectedEndpoint}. Actual damage and flight effects are unknown.`;
  }
  function display(cycle) {
    const record = engine(), last = record.predictions.age.length;
    currentCycle = Math.max(1, Math.min(last, Math.round(cycle)));
    number.max = slider.max = last;
    number.value = slider.value = currentCycle;
    el("available").textContent = `of ${last}`;
    el("previous").disabled = currentCycle === 1;
    el("next").disabled = currentCycle === last;
    const method = modelSelect.value;
    const recorded = method === "sensor" && !record.readings;
    const recurrent = lstmThrough(record, currentCycle);
    const estimate = method === "lstm" ? recurrent.at(-1) : window.FD001Inference.predict(model, record, currentCycle, method);
    el("predicted").value = estimate.toFixed(1);
    el("predicted").dataset.cycles = estimate;
    el("predicted").dataset.mode = recorded ? "replay" : "inference";
    el("baseline").value = record.predictions.age[currentCycle - 1].toFixed(1);
    const descriptions = {
      lstm: "Calculated here from age and four sensor histories.",
      age: "Calculated here from age and the training median lifetime.",
      sensor: recorded ? "Saved estimate from the original test readings." : "Calculated here from age and current sensor readings.",
    };
    el("estimate-method").textContent = descriptions[method];
    displayInputs(record);
    displayWarning(record, recurrent);
    drawHistories();
  }
  function scoreTable() {
    const metric = el("metric").value;
    const explanations = {
      mae: "Mean absolute error is the average miss in cycles. Lower values indicate closer predictions.",
      rmse: "Root mean squared error is measured in cycles and gives larger misses more weight. Lower is better.",
      late: "A late estimate gives the engine more cycles than it actually had. Each cell counts engines with a late estimate.",
    };
    el("metric-detail").textContent = explanations[metric];
    const rows = [];
    for (const [horizon, label] of [["100", "Validation · 100 cycles left"], ["20", "Validation · 20 cycles left"], ["official", "Official test · final observation"]]) {
      const score = scores[horizon], row = document.createElement("tr");
      const name = document.createElement("th");
      name.scope = "row";
      name.textContent = label;
      row.append(name);
      const count = document.createElement("td");
      count.textContent = score.engines;
      row.append(count);
      const best = Math.min(...Object.keys(names).map((id) => score[id][metric]));
      for (const id of Object.keys(names)) {
        const cell = document.createElement("td"), value = score[id][metric];
        cell.dataset.model = id;
        cell.textContent = metric === "late" ? value : value.toFixed(2);
        if (metric !== "late" && value === best) cell.className = "best";
        row.append(cell);
      }
      rows.push(row);
    }
    el("score-rows").replaceChildren(...rows);
  }
  function showTab(id) {
    for (const key of ["signal", "prediction"]) {
      const tab = el(key + "-tab"), active = id === key;
      tab.setAttribute("aria-selected", active);
      tab.tabIndex = active ? 0 : -1;
      el(key + "-panel").hidden = !active;
    }
    drawHistories();
  }
  const scenarioSensor = el("scenario-sensor"), scenarioShift = el("scenario-shift"), scenarioAge = el("scenario-age");
  const offsets = model.features.map(() => 0);
  for (let i = 1; i < model.features.length; i++) scenarioSensor.append(option(i, sensorName(model.features[i])));
  function updateScenario() {
    const i = Number(scenarioSensor.value), age = scenarioAge.valueAsNumber;
    scenarioShift.value = offsets[i];
    el("scenario-offset").value = `${offsets[i].toFixed(1)} SD`;
    const result = el("scenario-result");
    if (!Number.isSafeInteger(age) || age < 1) {
      result.value = "—";
      result.dataset.cycles = "";
      el("scenario-detail").textContent = "Enter a positive whole number for engine age.";
      return;
    }
    offsets[0] = (age - model.mean[0]) / model.scale[0];
    const estimate = Math.max(0, offsets.reduce((sum, z, j) => sum + z * model.coefficients[j], model.intercept));
    result.value = estimate.toFixed(1);
    result.dataset.cycles = estimate;
    const sensorValue = model.mean[i] + offsets[i] * model.scale[i];
    el("scenario-detail").textContent = `Synthetic ${sensorName(model.features[i]).toLowerCase()} reading ${Number(sensorValue.toPrecision(7))}. The age-only baseline at cycle ${age} is ${Math.max(0, model.medianLifetime - age).toFixed(1)} cycles.`;
  }
  for (const id of Object.keys(engines)) engineSelect.append(option(id, `Engine ${id.padStart(3, "0")}`));
  for (const [id, name] of Object.entries(names)) modelSelect.append(option(id, name + (id === selected ? " · selected" : "")));
  engineSelect.value = "42";
  modelSelect.value = selected;
  for (const channel of Object.keys(engine().history)) signalSelect.append(option(channel, sensorName(channel)));
  el("fleet-count").textContent = Object.keys(engines).length;
  const validationMean = (scores["100"][selected].mae + scores["20"][selected].mae) / 2;
  el("finding").textContent = `${names[selected]} had the lowest average validation error across the two horizons (${validationMean.toFixed(2)} cycles) and is the default model in the explorer.`;
  engineSelect.addEventListener("change", () => display(engine().predictions.age.length));
  modelSelect.addEventListener("change", () => display(currentCycle));
  slider.addEventListener("input", () => display(Number(slider.value)));
  number.addEventListener("change", () => display(Number.isFinite(number.valueAsNumber) ? number.valueAsNumber : currentCycle));
  el("previous").addEventListener("click", () => display(currentCycle - 1));
  el("next").addEventListener("click", () => display(currentCycle + 1));
  signalSelect.addEventListener("change", drawHistories);
  truthToggle.addEventListener("change", drawHistories);
  el("inspect-trigger").addEventListener("click", () => {
    display(Number(el("inspect-trigger").value));
    showTab("prediction");
    el("prediction-tab").focus();
  });
  el("metric").addEventListener("change", scoreTable);
  for (const id of ["signal", "prediction"]) {
    const tab = el(id + "-tab");
    tab.addEventListener("click", () => showTab(id));
    tab.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const target = event.key === "Home" ? "signal" : event.key === "End" ? "prediction" : id === "signal" ? "prediction" : "signal";
      showTab(target);
      el(target + "-tab").focus();
    });
  }
  scenarioSensor.addEventListener("change", updateScenario);
  scenarioShift.addEventListener("input", () => {
    offsets[Number(scenarioSensor.value)] = Number(scenarioShift.value);
    updateScenario();
  });
  scenarioAge.addEventListener("input", updateScenario);
  el("reset").addEventListener("click", () => {
    offsets.fill(0);
    scenarioAge.value = 100;
    scenarioSensor.selectedIndex = 0;
    updateScenario();
  });
  updateScenario();
  scoreTable();
  display(engine().predictions.age.length);
  new ResizeObserver(drawHistories).observe(el("signal-chart"));
  new ResizeObserver(drawHistories).observe(el("chart"));
})();
