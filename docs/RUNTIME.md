# Run time

Target: **the five milestone notebooks together in about 30 minutes on a free Colab T4**, run in order in one session.
**Measured** means a timer ran. **Planned** means a cap enforced by the code, not yet timed on a T4.

## How the 30 minutes are kept

1. **Time budget per training run** (`BUDGET_S` in the setup cell). A `TimeBudget` callback stops training when the next epoch would end past the budget; early stopping still restores the best epoch. Every stopped run is marked in the experiment log (`stopped by time budget`) and in the studies table (`budget_hit`).
2. **Mixed precision for VGG16 on the GPU** (float16 maths on the T4 tensor cores, float32 weights and float32 output). The small CNN stays float32.
3. **Images decoded once.** Train and validation images are decoded, resized to 224x224 and kept as uint8 (about 700 MB) in RAM and in `work/cache/`; notebooks 4 and 5 load them in under a second instead of decoding the JPEGs again.
4. **Download and inventory reused** from notebook 1 inside the same session.
5. Optional heavy paths stay off by default: `FULL_REPRODUCTION` (adds about 3 h 45 min) and `RUN_TEST_EVAL`. The reported test results are the frozen ones.

## Plan per notebook (Colab T4, one session)

| Notebook | Cap / plan | Where the time goes |
|---|---|---|
| 1 Topic settled | 3 to 4 min | download about 1 to 2, inventory and hashing about 1 to 2 |
| 2 Baselines ready | 5 to 7 min | EDA 1, 64x64 baseline arrays and logistic regression and MLP about 3, train and validation images decoded once 1 to 3 (cached for notebooks 3 to 5) |
| 3 Models training | about 10 min | images from the cache, CNN at most 3 (180 s), VGG16 frozen at most 2.5 (150 s), VGG16 block5 at most 4 (240 s), plots and saving |
| 4 Results frozen | 10 to 11 min | section 8b: 9 runs x 60 s budget plus building and predicting; frozen test results, baselines on test, leakage and error analysis about 1 |
| 5 Final discussion | about 1 min (5 if it must retrain) | load weights, inference timing |
| **Total** | **about 30 to 33 min** | |

A new Colab session between notebooks adds the download again (1 to 2 min) and the image decoding (1 to 3 min).

## Measured here (sandbox: 2 CPU cores, no GPU)

| What | Result |
|---|---|
| JPEG decode + resize to 224, 475 KB X-ray-sized files | 253 images/s, so train + val (4,901) in about 0.3 min (Colab's CPU is slower: plan 1 to 3 min) |
| uint8 image cache, 4,901 images | 704 MB, saved in 0.4 s, loaded in 0.4 s |
| one training step, batch 32, 224x224, CPU | CNN width 8 / 16 / 32: 0.10 / 0.22 / 0.59 s; VGG16 frozen 4.39 s; VGG16 block5 4.50 s |
| time budget callback | stops training as designed (unit test) |
| mixed-precision VGG16 | 14,715,201 parameters, 7,079,937 trainable after unfreezing, Adam wrapped in a loss-scale optimizer, weights reload into a float32 model with a maximum probability difference of 0.0001 |
| all five notebooks on a synthetic dataset | 0 failed cells |

On CPU one VGG16 epoch takes about 9.5 minutes, so **the 30 minutes need the T4**.

## Trade-off to state in the report

The budgets can stop a run earlier than the reported recipe (8 + 8 VGG16 epochs, 15 CNN epochs). The live validation numbers of notebook 3 can then be slightly lower than the earlier runs. The reported test results do not change: they come from the frozen predictions in `experiments/`.

## Replace the plan with measurements

The last cell of every notebook prints its minutes and appends them to `experiments/runtimes.csv`. After the first T4 run, copy the real numbers into the table above.
