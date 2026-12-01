# Turbofan Life Explorer

Predict how many operating cycles a simulated turbofan has left. Choose one of 100 unseen NASA FD001 test engines, inspect its sensor history and move the cycle control. The browser runs the trained LSTM on the history available at that point. [Open the interactive demo](https://zephyriandawnstrider.github.io/turbofan-life-explorer/)

![The explorer displays a test engine’s sensor history alongside its remaining-life prediction.](docs/engine-life-explorer.png)

## Try engine 042

At cycle 71 the LSTM estimates **121.7 cycles left**. At the last observation, cycle 156, it estimates **10.2**. The linear model estimates **42.5** and age alone gives **43.0**. Use **Sensor history** to switch among four measured channels. Use **Prediction history** to see how all three estimates evolved. The synthetic-input calculator below the chart runs the linear model.

[![Watch the Turbofan Life Explorer demo](https://raw.githubusercontent.com/ZephyrianDawnstrider/ZephyrianDawnstrider/main/assets/portfolio/demos/jet-failure.jpg)](https://zephyriandawnstrider.github.io/turbofan-life-explorer/demos/#jet-failure)

### Replay the first warning

Engine 042 first warns at cycle **150** after three consecutive LSTM estimates at or below 30 cycles. The latest estimate is **22.7 cycles left**, placing the simulated endpoint around cycle **173**. NASA’s retrospective reference puts that endpoint at cycle **166**. The warning uses only the readings available at the selected cycle. Open **Warning history through this cycle** and choose **Inspect first trigger** to see the four sensor trends and the on-screen maintenance-control and pilot briefs. [Open the warning](https://zephyriandawnstrider.github.io/turbofan-life-explorer/#warning) · [Read the warning evaluation](docs/2026-12-01-warning-evaluation.md)

NASA specifies high-pressure compressor degradation for every FD001 engine. The records contain no individual part inspection, damage assessment, repair or post-repair outcome. Evaluating an actual preventive action would require those records and a comparison that measures how the intervention changes outcomes.

## How well did it work?

Mean absolute error measures how far a prediction misses in cycles. Each engine counts once at each evaluation point.

| Evaluation point | Engines | LSTM | Linear | Age only |
| --- | ---: | ---: | ---: | ---: |
| Validation, 100 cycles before failure | 20 | **12.07** | 25.54 | 31.25 |
| Validation, 20 cycles before failure | 20 | **6.18** | 21.05 | 18.60 |
| Official test, last observation | 100 | **14.63** | 25.32 | 31.05 |

The 100 training engines were split by engine ID. Eighty supplied every fitted parameter. Twenty supplied the two validation horizons. We selected the model with the lowest average of those two errors before scoring the frozen models on NASA’s separate test fleet. The earlier linear-model release had already reported baseline scores on that official fleet. The LSTM’s official root mean squared error was **19.23 cycles**. It overestimated remaining life on **46 of 100** official engines and on **11 of 20** validation engines at the near-failure cutoff. [Full results and split](artifacts/evaluation.json)

## What the models see

- **LSTM.** At each cycle, it sees engine age and four sensor channels (2, 4, 7 and 11). Each channel is standardized using the 80 fitting engines, averaged over up to ten past and current cycles, then rounded to one decimal place. The network processes the latest 20 of these observations. For a shorter history, it repeats the engine’s first observation on the left.
- **Linear.** Ordinary least squares uses age and all 15 sensor channels that vary in the fitting set at the current cycle.
- **Age only.** The estimated life is the median fitting-engine lifetime (199 cycles) minus the observed age, floored at zero.

The LSTM uses 16 hidden units and 4,193 training windows. Training targets were capped at 130 cycles, which can compress early-life estimates. All three models were scored against uncapped truth. The comparison measures the full training recipe, including preprocessing and target choice. FD001 covers a single simulated sea-level condition and one high-pressure compressor degradation mode. Results do not establish accuracy on physical aircraft. [LSTM implementation](lstm.py) · [Fitted model](artifacts/model.json) · [NASA dataset description](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

## Run and reproduce

For an offline demo, extract the project and open `index.html` in Chrome or Edge. Its adjacent files contain everything the browser needs. The public bundle contains rounded sensor summaries and model outputs. The recurrent prediction runs in your browser. The historical linear estimates were computed from the original readings before export.

To reproduce the fit, obtain NASA’s original `CMAPSSData.zip`. The trainer verifies the three input hashes, uses seed 20261201 and writes the rebuilt artifacts to the directory you specify. The commands below use Python 3.12 and NumPy 2.3.5. [NASA download](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) · [Training code](train.py)

```sh
python -m pip install numpy==2.3.5
python train.py ../CMAPSSData.zip --output reproduced
python tests/verify.py ../CMAPSSData.zip --artifacts reproduced
```

The verifier reconstructs all 13,096 cycle histories and predictions and the 140 validation and test cutoffs from the NASA archive. For the browser acceptance check, run `node tests/verify-browser.cjs` in an environment with Playwright and Chromium available. Set `CHROME_EXECUTABLE` to use an installed Chrome. [Browser test](tests/verify-browser.cjs)
