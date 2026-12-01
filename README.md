# Turbofan life explorer

[Open the interactive demo](https://zephyriandawnstrider.github.io/turbofan-life-explorer/)

How many cycles does a simulated turbofan have left? On 100 NASA FD001 test engines, adding sensor measurements to engine age reduced mean absolute error from **31.05 to 25.32 cycles**. At 20 cycles before failure, age alone did better on a separate validation group.

![The public explorer shows a recorded prediction history and a live calculator for synthetic sensor inputs.](docs/engine-life-explorer.png)

## Try it

- **Replay a test engine.** Choose engine 042 and move the slider from cycle 71 to 156. Its recorded model estimate drops from 158.6 to 42.5 cycles left. The teal trace replays estimates computed from NASA observations. The dashed trace shows the age-only baseline.
- **Run the model yourself.** In the live calculator, change the engine age and adjust any of the 15 sensor channels. The browser applies the fitted coefficients to your synthetic inputs immediately. Each channel starts at its training mean, and your changes persist when you switch channels.
- **Run offline.** Download the project, extract it, and open `index.html` in Chrome or Edge. The static files work together without a server.

## Results

Mean absolute error (MAE) measures the average miss in operating cycles. A late estimate predicts more remaining life than the engine had.

| Scoring point | Engines | Age + sensors MAE | Age-only MAE | Late estimates, sensors / age |
| --- | ---: | ---: | ---: | ---: |
| Official final observations | 100 | **25.32** | 31.05 | 73 / 49 |
| Validation at 100 cycles remaining | 20 | **25.54** | 31.25 | 14 / 10 |
| Validation at 20 cycles remaining | 20 | 21.05 | **18.60** | 14 / 10 |

The study uses one deterministic whole-engine split. Eighty training engines supply the scaling, linear regression coefficients and median lifetime of 199 cycles for the age baseline. Twenty other engines supply both validation horizons. The same fit scores the separate official test fleet against NASA’s uncapped endpoint labels. Each engine counts once per scoring point. FD001 simulates one operating condition and one compressor degradation mode. [Fitted parameters](artifacts/model.json) · [Evaluation and split](artifacts/evaluation.json)

## Reproduce

The public bundle contains model parameters, aggregate evaluation results and model-generated histories. Obtain the original measurements and endpoint labels from A. Saxena and K. Goebel’s 2008 *Turbofan Engine Degradation Simulation Data Set*, item 6 in the NASA Ames repository. Extract the nested `CMAPSSData.zip` and place it beside the project folder. [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

From the project root, with a Python 3.12 virtual environment active, run the following commands.

```sh
python -m pip install numpy==2.3.5
python train.py ../CMAPSSData.zip --output reproduced
python tests/verify.py ../CMAPSSData.zip --artifacts reproduced
```

The verifier checks all 13,096 recorded estimates, 140 scored cutoffs and aggregate metrics against the original local inputs. [Training code](train.py) · [Verification code](tests/verify.py)
