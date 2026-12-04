# M3 - Baselines

*Spec section 3.3, plus the baseline rows of 3.6 · **Status: met on validation; the test rows are open** · Owner role: Baseline and Analysis Engineer*

## What the spec asks

> 3.3 Baseline models
> Build the benchmark before any deep network. You need two:
> 1. A trivial baseline: majority-class prediction for classification, or "tomorrow = today" for forecasting.
> 2. A simple learned baseline: logistic or linear regression, or a single-hidden-layer MLP.
> Every later model is reported as an improvement over these numbers. A deep model that does not beat the baseline is a finding to explain, not a failure to hide.

> 3.6: "On the held-out test set, for the final model **and the baselines**: accuracy, confusion matrix, per-class precision, recall and F1-score, macro-F1, and ROC curve with AUC."

## Bullet by bullet

| # | What the spec asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | Build the benchmark before any deep network | `notebooks/03_baselines.ipynb` runs before `04_models.ipynb`; log rows R001-R003 are dated 2026-11-25 09:54, before every model row | **covered** |
| 2 | A trivial baseline: majority class | R001: always "pneumonia" | **covered** |
| 3 | A simple learned baseline: logistic regression or a one-hidden-layer MLP | both: R002 logistic regression, R003 MLP with one hidden layer | **covered** |
| 4 | Every later model reported as an improvement over these numbers | report table 2 puts the three baseline rows next to the three neural models | **covered** |
| 5 | A deep model that does not beat the baseline is a finding to explain | the CNN trained from scratch is **worse** than the MLP baseline; reported in the report and in the ablation table (M6) | **covered, as a finding** |
| 6 | Baselines on the held-out test set (3.6) | not run yet: the three rows come from the GPU run | **open** |

## 1. The two baselines, as run

Both are fitted on the training split and scored on validation only. Features are 64x64 grey pixels flattened to 4,096 values, standardised with a scaler fitted on train. Threshold 0.5, seed 42.

| Run | Model | Params | Train time | Accuracy | Recall pneumonia | Recall normal | Precision pneumonia | Macro-F1 | AUC |
|---|---|---|---|---|---|---|---|---|---|
| R001 | majority class | 0 | 0 s | 0.7299 | 1.000 | 0.000 | 0.7299 | 0.4219 | - |
| R002 | logistic regression, C=0.01 | 4,097 | 5.9 s | 0.9483 | 0.9654 | 0.9021 | 0.9638 | 0.9343 | 0.9842 |
| R003 | MLP, one hidden layer | 262,273 | 9.2 s | 0.9529 | 0.9685 | 0.9106 | 0.9670 | 0.9402 | 0.9871 |

Every number in that table is a row of `experiments/experiment_log.csv` (R001, R002, R003); nothing is recomputed by hand.

**The parameter count by hand**, as the spec requires for models: Dense = inputs x units + units, so the hidden layer is 4,096 x 64 + 64 = 262,208 and the output unit is 64 + 1 = 65. Total 262,273, which is what `count_params()` reports for R003.

**Why these two.** The majority baseline is the floor, and it is also the argument for the metric: 0.7299 accuracy with recall on normal 0.000 is what "accuracy" hides. Logistic regression is the simplest learned model (one sigmoid unit on the pixels), and the one-hidden-layer MLP is the spec's second option, so both are run rather than picking one.

## 2. What the baselines are used for

They are the reference line every later model is measured against, and they produced the most uncomfortable finding in the project: **a cheap model on 4,096 pixels beats the CNN we trained from scratch.** The MLP reaches AUC 0.9871 and macro-F1 0.9402 on validation, while the small CNN from scratch reaches AUC 0.912. The report states that plainly instead of leaving the CNN in the table without comment, and the ablation table shows the same direction: "no pretraining" is 0.917 macro-F1 against 0.951 for the full recipe.

It also sets what "improvement" means here. The fine-tuned VGG16 improves on the baselines on every reported metric, but the gap is smaller than the gap between the baselines and the majority class, which is the honest way to read the results.

## 3. The open part: baselines on the test set

Spec 3.6 asks for the baselines on the held-out test set with the full metric set. That has **not been run**, and the sheet does not claim it. Two reasons, both stated in the report:

1. The test set is single-use (3.2). Scoring the baselines on it is a second look at it, so the team decided to do it once, after every model choice was frozen, and to say so in one sentence in the report.
2. The dataset is not in the repository, so the run has to happen where the images are: part 3 of `AIE231_extra_runs.ipynb`, on the user's Colab GPU.

Until that run comes back, report section 6 carries one red TODO where the baseline rows belong. The notebook, the settings and the metrics function are already in place; only the numbers are missing.

## What we deliver

| File | What it contains |
|---|---|
| `notebooks/03_baselines.ipynb` | the two baselines (plus the majority floor), fitted on train, scored on validation, logged live |
| `experiments/experiment_log.csv` rows R001-R003 | the three runs with hyperparameters, seed, training time, parameter count and metrics |
| `src/evaluate.py` | `binary_metrics`, used by every model, so baselines and networks are scored by the same function |
| report table 2 | the baseline rows next to the three neural models |

## Open gaps

- **Baselines on the test set (3.6):** not run. Filled by part 3 of `AIE231_extra_runs.ipynb`, which scores the three baselines once on the same 923 test images the final model used, and by the sentence in the report that explains the single use.
