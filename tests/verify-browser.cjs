// Set FD001_URL to exercise the hosted app in a fresh, signed-out browser.
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require("playwright");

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
    console.log("PASS: signed-out browser, 100 engine endpoints, early/padded windows, independent live inference, cutoff-only sensors, three predictors, metric and cycle controls, calculator, responsive layout.");
  } finally {
    await browser.close();
  }
}

verify().catch(error => { console.error(error); process.exitCode = 1; });
