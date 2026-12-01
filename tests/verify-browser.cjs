// Set FD001_URL to exercise the hosted app in a fresh, signed-out browser.
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

async function verifyWarning(context, address) {
  const page = await context.newPage();
  await page.addInitScript(() => {
    Object.defineProperty(window, "FD001", {configurable: true, set(data) {
      for (const record of Object.values(data.engines)) record.predictions.lstm.fill(999);
      Object.defineProperty(window, "FD001", {value: data});
    }});
    // Engine 042 retains real inference. Engine 001 supplies boundary cases for the state machine.
    Object.defineProperty(window, "FD001Inference", {configurable: true, set(api) {
      const inputs = [30.00004, 30, 30, 30, 30.00004, 30, 29, 30, 31, 28];
      const predict = (model, engine, cycle, method = model.selected) =>
        engine === FD001.engines["1"] && method === "lstm" && cycle <= inputs.length
          ? inputs[cycle - 1] : api.predict(model, engine, cycle, method);
      Object.defineProperty(window, "FD001Inference", {value: {predict}});
    }});
  });
  await page.goto(address, {waitUntil: "load"});
  const engine = page.locator("#engine"), cycle = page.locator("#cycle-number");
  const setCycle = async n => { await cycle.fill(String(n)); await cycle.press("Tab"); };
  const state = page.locator("#warning-state"), rows = page.locator("#warning-episodes li");
  await engine.selectOption("42");
  assert.match(await page.locator("#warning-current").textContent(), /156.*10\.2.*around cycle 166/);
  await setCycle(149);
  assert.equal(await state.textContent(), "Awaiting confirmation");
  assert.ok(await page.locator("#warning-jump").isHidden());
  assert.match(await page.locator("#warning-reason").textContent(), /2 of 3/);
  assert.equal(await rows.count(), 0);
  await setCycle(150);
  assert.equal(await page.evaluate(() => FD001.engines["42"].predictions.lstm[149]), 999);
  assert.equal(await state.textContent(), "Warning active");
  await page.locator("#warning-jump").click();
  assert.equal(new URL(page.url()).hash, "#warning");
  assert.match(await page.locator("#warning-current").textContent(), /042.*150.*22\.7 cycles.*around cycle 173/);
  assert.match(await rows.first().textContent(), /150.*active/);
  assert.equal(await page.locator("#warning-evidence dt").count(), 4);
  const pairs = await page.evaluate(() => Object.values(FD001.engines[42].history)
    .map(values => `${values[140].toFixed(1)} → ${values[149].toFixed(1)} SD`));
  assert.deepEqual(await page.locator("#warning-evidence dd").allTextContents(), pairs);
  assert.ok(await page.locator("#maintenance-title").isVisible());
  assert.match(await page.locator("#pilot-brief").textContent(), /042.*150.*22.7/);
  const alert = page.locator("#warning");
  const original = await alert.textContent();
  for (const method of ["age", "sensor", "lstm"]) {
    await page.locator("#model").selectOption(method);
    assert.equal(await alert.textContent(), original);
  }
  await page.evaluate(() => {
    const r = FD001.engines[42];
    r.endpointTruth = 999;
    r.predictions.lstm.fill(999, 150);
    for (const series of Object.values(r.history)) series.fill(-999, 150);
  });
  await setCycle(149);
  await setCycle(150);
  assert.equal(await alert.textContent(), original);
  await setCycle(152);
  await page.locator(".warning-log summary").click();
  await page.locator("#inspect-trigger").click();
  assert.equal(await cycle.inputValue(), "150");
  assert.ok(await page.locator("#prediction-panel").isVisible());

  await engine.selectOption("1");
  await setCycle(3);
  assert.equal(await state.textContent(), "Awaiting confirmation");
  assert.equal(await rows.count(), 0);
  await setCycle(4);
  assert.equal(await state.textContent(), "Warning active");
  await setCycle(5);
  assert.equal(await state.textContent(), "Warning cleared");
  assert.ok(await page.locator("#warning-jump").isHidden());
  assert.match(await rows.first().textContent(), /4.*cleared at cycle 5/);
  assert.ok(await page.locator("#warning-briefs").isHidden());
  await setCycle(7);
  assert.equal(await state.textContent(), "Awaiting confirmation");
  await setCycle(8);
  assert.equal(await state.textContent(), "Warning active");
  assert.equal(await rows.count(), 2);
  assert.equal(await page.locator("#inspect-trigger").getAttribute("value"), "4");
  assert.match(await rows.last().textContent(), /8.*active/);
  await setCycle(1);
  assert.equal(await state.textContent(), "No warning");
  assert.equal(await rows.count(), 0);
  assert.equal(await page.locator("#inspect-trigger").getAttribute("value"), "");
  await engine.selectOption("42");
  await setCycle(1);
  assert.ok(await page.locator("#warning-briefs").isHidden());
  assert.equal(await page.locator("#warning-evidence dd").count(), 0);
  assert.match(await page.locator("#warning-current").textContent(), /Engine 042/);
  await page.locator("#warning-validation summary").click();
  assert.match(await page.locator("#warning-validation").innerText(), /median of 29/);
  await page.close();
}

async function verify() {
  const address = process.env.FD001_URL || pathToFileURL(path.join(__dirname, "..", "index.html")).href;
  const offline = address.startsWith("file:");
  const browser = await chromium.launch({
    ...(process.env.CHROME_EXECUTABLE ? {executablePath: process.env.CHROME_EXECUTABLE} : {}),
    headless: true,
  });
  try {
    const context = await browser.newContext({offline, viewport: {width: 1440, height: 1000}});
    const page = await context.newPage();
    const errors = [], badResponses = [], transfers = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("response", response => {
      if (response.status() >= 400) badResponses.push([response.status(), response.url()]);
    });
    page.on("request", request => { if (/^https?:/.test(request.url())) transfers.push(request.url()); });
    await page.goto(address, {waitUntil: "load"});
    const engine = page.locator("#engine"), cycle = page.locator("#cycle-number");
    const model = page.locator("#model"), estimated = page.locator("#predicted");
    await estimated.waitFor();
    assert.equal(await engine.locator("option").count(), 100);
    const state = await page.evaluate(() => ({
      selected: FD001.model.selected,
      hasRaw: Object.hasOwn(FD001.engines["42"], "readings"),
      endpoints: Object.entries(FD001.engines).map(([id, e]) => ({
        id, cycle: e.predictions.age.length, estimate: e.predictions[FD001.model.selected].at(-1),
      })),
    }));
    if (process.env.FD001_PUBLIC === "1") assert.equal(state.hasRaw, false);
    assert.equal(state.selected, "lstm");
    assert.equal(await model.inputValue(), state.selected);
    await verifyWarning(context, address);
    const checkEstimate = async expected => {
      const value = await estimated.getAttribute("data-cycles");
      assert.ok(value !== null && Math.abs(Number(value) - expected) < 1e-8, [value, expected]);
    };

    for (const endpoint of state.endpoints) {
      await engine.selectOption(endpoint.id);
      assert.equal(Number(await cycle.inputValue()), endpoint.cycle);
      await checkEstimate(endpoint.estimate);
    }

    await engine.selectOption("42");
    for (const t of [1, 2, 19, 20, 71, 156]) {
      await cycle.fill(String(t));
      await cycle.press("Tab");
      await checkEstimate(await page.evaluate(n => FD001.engines[42].predictions.lstm[n-1], t));
    }
    const signal = page.locator("#signal");
    assert.equal(await signal.locator("option").count(), 4);
    await signal.selectOption("s11");
    const originalTrace = await page.locator("#signal-trace").getAttribute("points");
    await cycle.fill("71");
    await cycle.press("Tab");
    assert.notEqual(await page.locator("#signal-trace").getAttribute("points"), originalTrace);
    assert.equal((await page.locator("#signal-trace").getAttribute("points")).trim().split(/\s+/).length, 71);
    for (const key of ["sensor", "age", "lstm"]) {
      await model.selectOption(key);
      await checkEstimate(await page.evaluate(k => FD001.engines["42"].predictions[k][70], key));
    }
    // The recurrent estimate must depend on observed sensor values, independent of stored predictions.
    const proof = await page.evaluate(() => {
      const engine = structuredClone(FD001.engines["42"]);
      engine.predictions.lstm.fill(-999);
      const original = FD001Inference.predict(FD001.model, engine, 71);
      for (const channel of Object.values(engine.history)) channel.fill(999, 71);
      const future = FD001Inference.predict(FD001.model, engine, 71);
      engine.history.s2[70] += 2;
      return {original, future, changed: FD001Inference.predict(FD001.model, engine, 71)};
    });
    assert.equal(proof.original, proof.future);
    assert.ok(Math.abs(proof.changed - proof.original) > 1e-6);
    await checkEstimate(proof.original);

    await page.locator("#previous").click();
    assert.equal(await cycle.inputValue(), "70");
    await page.locator("#next").click();
    await page.locator("#cycle").focus();
    await page.keyboard.press("End");
    assert.equal(await cycle.inputValue(), "156");
    assert.ok(await page.locator("#next").isDisabled());
    await page.locator("#prediction-tab").click();
    if (state.hasRaw) {
      await page.getByLabel("Show reference").check();
      assert.match(await page.locator("#reference").textContent(), /\b10\b/);
      await page.getByLabel("Show reference").uncheck();
    }
    await page.locator("#signal-tab").click();
    assert.equal(await page.locator("#score-rows tr").count(), 3);
    for (const metric of ["rmse", "late", "mae"]) {
      await page.locator("#metric").selectOption(metric);
    }
    const calculator = page.locator("#scenario-age");
    const initial = await page.locator("#scenario-result").textContent();
    await calculator.fill("280");
    await calculator.press("Tab");
    assert.notEqual(await page.locator("#scenario-result").textContent(), initial);
    for (const width of [390, 768, 1440]) {
      await page.setViewportSize({width, height: 940});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    if (process.env.FD001_SCREENSHOT) {
      await page.reload({waitUntil: "load"});
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.screenshot({path: process.env.FD001_SCREENSHOT});
    }
    if (offline) assert.deepEqual(transfers, []);
    assert.deepEqual(errors, []);
    assert.deepEqual(badResponses, []);
    console.log("PASS: 100 endpoints, live inference, controls, responsive layout, causal warning states, engine isolation, observed evidence and role briefs.");
  } finally {
    await browser.close();
  }
}

verify().catch(error => { console.error(error); process.exitCode = 1; });
