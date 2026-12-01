"use strict";

const { model, engines, scores } = window.FD001;
const byId = (id) => document.getElementById(id);
const chart = byId("chart");
const selector = byId("engine");
const number = byId("cycle-number");
const slider = byId("cycle");
const svgNamespace = "http://www.w3.org/2000/svg";
const palette = { sensor: "#0a7774", age: "#b25421", reference: "#635484", grid: "#dce4df", label: "#526765" };
let currentCycle = 1;

function predict(reading) {
  let estimate = model.intercept;
  for (let i = 0; i < model.features.length; i++) {
    estimate += model.coefficients[i] * ((reading[i] - model.mean[i]) / model.scale[i]);
  }
  return Math.max(0, estimate);
}

function ageOnly(cycle) {
  return Math.max(0, model.medianLifetime - cycle);
}

function draw(tag, attributes, content) {
  const element = document.createElementNS(svgNamespace, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (content !== undefined) element.textContent = content;
  chart.append(element);
}

function plot(history) {
  chart.replaceChildren();
  const width = Math.max(250, Math.round(chart.clientWidth));
  const height = Math.max(150, Math.round(chart.clientHeight));
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const left = 33, right = width - 16, top = 10, bottom = height - 23;
  const maxValue = Math.max(25, ...history.map((d) => Math.max(d.sensor, d.age)));
  const tick = Math.max(10, Math.ceil(maxValue / 4 / 10) * 10);
  const yMax = tick * 4;
  const x = (index) => left + (right - left) * index / Math.max(1, history.length - 1);
  const y = (value) => bottom - (bottom - top) * value / yMax;
  const label = { fill: palette.label, "font-family": "Consolas, monospace", "font-size": 10 };
  draw("title", {id: "plot-title"}, "Estimated remaining life across observed cycles");
  draw("desc", {id: "plot-desc"}, `Estimates for engine ${selector.value} from cycle 1 through ${currentCycle}. The selected sensor estimate is ${history.at(-1).sensor.toFixed(1)} cycles.`);
  for (let i = 0; i <= 4; i++) {
    const value = i * tick, row = y(value);
    draw("line", {x1: left, x2: right, y1: row, y2: row, stroke: palette.grid});
    draw("text", {...label, x: left - 5, y: row + 3, "text-anchor": "end"}, value);
  }
  const tickCount = Math.min(history.length, width < 420 ? 4 : 6);
  for (let i = 0; i < tickCount; i++) {
    const index = Math.round(i * (history.length - 1) / Math.max(1, tickCount - 1));
    draw("text", {...label, x: x(index), y: height - 6, "text-anchor": "middle"}, index + 1);
  }
  function trace(values, color, dash, id) {
    const points = values.map((value, index) => `${x(index).toFixed(2)},${y(value).toFixed(2)}`).join(" ");
    draw("polyline", {id, fill: "none", stroke: color, "stroke-width": 2,
      "stroke-dasharray": dash, "stroke-linecap": "round", "stroke-linejoin": "round", points});
    draw("circle", {cx: x(values.length - 1), cy: y(values.at(-1)), r: 3.4, fill: color, stroke: "white", "stroke-width": 1});
  }
  trace(history.map((d) => d.age), palette.age, "6 5", "age-trace");
  trace(history.map((d) => d.sensor), palette.sensor, "none", "sensor-trace");
}

function display(cycle) {
  const engine = engines[selector.value];
  const last = engine.length;
  currentCycle = Math.max(1, Math.min(last, Math.round(cycle)));
  const prediction = engine[currentCycle - 1];
  slider.max = number.max = last;
  slider.value = number.value = currentCycle;
  byId("previous").disabled = currentCycle === 1;
  byId("next").disabled = currentCycle === last;
  byId("available").textContent = `of ${last}`;
  byId("predicted").value = prediction.toFixed(1);
  byId("predicted").dataset.cycles = prediction;
  byId("baseline").value = ageOnly(currentCycle).toFixed(1);
  byId("trace-subtitle").textContent = `Engine ${selector.value.padStart(3, "0")} · Observations through cycle ${currentCycle}`;
  plot(engine.slice(0, currentCycle).map((sensor, i) => ({sensor, age: ageOnly(i + 1)})));
}

const sensorSelect = byId("scenario-sensor");
const sensorShift = byId("scenario-shift");
const scenarioAge = byId("scenario-age");
const offsets = model.features.map(() => 0);
for (let i = 1; i < model.features.length; i++) {
  const option = document.createElement("option");
  option.value = i;
  option.textContent = `Sensor ${model.features[i].slice(1)}`;
  sensorSelect.append(option);
}
function updateScenario() {
  const i = Number(sensorSelect.value), age = scenarioAge.valueAsNumber;
  const readings = model.mean.map((mean, j) => mean + offsets[j] * model.scale[j]);
  readings[0] = age;
  sensorShift.value = offsets[i];
  byId("scenario-offset").value = `${offsets[i].toFixed(1)} SD`;
  const result = byId("scenario-result");
  const valid = Number.isSafeInteger(age) && age >= 1;
  const estimate = valid ? predict(readings) : NaN;
  result.value = valid ? estimate.toFixed(1) : "—";
  result.dataset.cycles = valid ? estimate : "";
  byId("scenario-detail").textContent = valid
    ? `Synthetic sensor ${model.features[i].slice(1)} reading ${Number(readings[i].toPrecision(7))}. The age-only estimate is ${ageOnly(age).toFixed(1)} cycles.`
    : "Enter a positive whole number for engine age.";
}
sensorSelect.addEventListener("change", updateScenario);
sensorShift.addEventListener("input", () => { offsets[Number(sensorSelect.value)] = Number(sensorShift.value); updateScenario(); });
scenarioAge.addEventListener("input", updateScenario);
byId("reset").addEventListener("click", () => { offsets.fill(0); scenarioAge.value = 100; sensorSelect.selectedIndex = 0; updateScenario(); });
updateScenario();

for (const id of Object.keys(engines)) {
  const option = document.createElement("option");
  option.value = id;
  option.textContent = `Engine ${id.padStart(3, "0")}`;
  selector.append(option);
}
for (const [key, label] of [["100","Validation · 100 cycles left"],["20","Validation · 20 cycles left"],["official","Official test · final observation"]]) {
  const result = scores[key];
  const row = document.createElement("tr");
  const cells = [label, result.engines, result.sensor.mae.toFixed(2), result.age.mae.toFixed(2), result.sensor.late, result.age.late];
  const mobileLabels = ["", "Engines", "Age + sensors · MAE", "Age only · MAE", "Age + sensors · late", "Age only · late"];
  cells.forEach((value, i) => {
    const cell = document.createElement(i === 0 ? "th" : "td");
    if (i === 0) cell.scope = "row";
    else cell.dataset.label = mobileLabels[i];
    cell.textContent = value;
    row.append(cell);
  });
  byId("score-rows").append(row);
}
selector.addEventListener("change", () => display(engines[selector.value].length));
slider.addEventListener("input", () => display(Number(slider.value)));
number.addEventListener("change", () => display(number.value !== "" && Number.isFinite(number.valueAsNumber) ? number.valueAsNumber : currentCycle));
byId("previous").addEventListener("click", () => display(currentCycle - 1));
byId("next").addEventListener("click", () => display(currentCycle + 1));
selector.value = "42";
display(engines[selector.value].length);
new ResizeObserver(() => display(currentCycle)).observe(chart);
