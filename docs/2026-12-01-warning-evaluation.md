# How early did the FD001 warning fire?

Across 20 complete simulated engine histories, the warning first fired **13 to 47 cycles before failure**, with a median of **29 cycles**. Ten engines first warned inside the intended final 30 cycles. The other ten warned earlier, so the first signal landed inside the intended window for **10 of 20 engines**.

## What counted as a warning

We replayed the released LSTM at each observed cycle. Three consecutive unrounded estimates of 30 cycles or fewer trigger a warning on the third reading. The first estimate above 30 clears it. A fresh run of three qualifying estimates can trigger another episode. The replay uses age and sensor readings through the current cycle. The scoring step uses the known remaining life to judge the first warning on each engine.

Lead is the number of cycles from that first warning to failure. A lead of 1 through 30 cycles is inside the target window. A lead above 30 is early. A lead of zero is a warning at failure. A complete trajectory with no warning is a miss.

| First warning outcome | Complete validation histories | Official histories ending before failure |
| --- | ---: | ---: |
| Inside the target window | 10 | 12 |
| Earlier than the window | 10 | 9 |
| At failure | 0 | Unobserved |
| No warning through failure | 0 | Unobserved |
| No warning by cutoff, ended before the window | 0 | 74 |
| No warning by cutoff, ended inside the window | 0 | 5 |
| **Total engines** | **20** | **100** |

**Complete histories.** These 20 engines contributed 4,220 observations and were held out of fitting. Sixteen warned once. Four cleared and warned a second time. The table counts only each engine’s first warning.

**Truncated histories.** The official fleet contributed 13,096 observations. Twenty-one engines warned by their last observation. Among those 21, the first-warning lead ranged from 16 to 56 cycles, with a median of 28. Four of the 21 warned a second time. The 79 engines with no observed warning could still have warned after their records ended, so their eventual outcomes remain unknown.

**Try official engine 042.** At cycles 148, 149 and 150 its displayed estimates are 29.3, 27.6 and 22.7. The first warning appears at **cycle 150**. At the last observation, cycle 156, the estimate is 10.2. The reproduction script also calculates the actual lead using the original NASA archive.

## Scope and reproduction

The three-reading rule and its threshold were specified before this replay. We used the frozen model trained on 80 engines. The same 20 validation engines had previously helped select the LSTM at two fixed prediction horizons, so they provide a retrospective check on the selected model. FD001 simulates one operating condition and one compressor degradation mode. The 30-cycle window is an educational choice. Applying a warning to physical equipment would require operational definitions and independent validation.

With Python 3.12 and NumPy 2.3.5, run this from the project root, substituting your copy of NASA’s original archive. The evaluator verifies the three FD001 source hashes and prints the per-fleet counts, lead summaries and engine 042 example. [Evaluation script](../evaluate_warnings.py) · [Model and split](../artifacts/evaluation.json)

```sh
python evaluate_warnings.py /path/to/CMAPSSData.zip
```
