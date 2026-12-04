# M7 - Final model and test evaluation

*Spec sections 3.5 (three seeds) and 3.6 (classification metrics) · **Status: met for the final model; the baseline rows of 3.6 are open** · Owner role: Tech Lead and Evaluation Engineer*

## What the spec asks

> 3.5: "Run the final configuration with at least 3 seeds and report mean +- standard deviation. Select models on the validation set only."

> 3.6: "On the held-out test set, for the final model **and the baselines**: accuracy, confusion matrix, per-class precision, recall and F1-score, macro-F1, and ROC curve with AUC."

> 3.2: "The test set is used once, at the end."

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | Accuracy on the held-out test set | table below, three thresholds | **covered** |
| 2 | Confusion matrix | report figure 5 (mean counts at 0.15) and the seed-42 matrix inside figure 6 | **covered** |
| 3 | Per-class precision, recall and F1 | table below, both classes | **covered** |
| 4 | Macro-F1 | table below | **covered** |
| 5 | ROC curve with AUC | report figure 6; AUC 0.9889 / 0.9892 / 0.9893 per seed | **covered** |
| 6 | The same for the baselines | not run; see M3 | **open** |
| 7 | Three seeds, mean +- standard deviation | seeds 42, 7, 123 | **covered** |
| 8 | Selected on validation only, test used once | every model selected on validation; one test pass per model | **covered** |

## The test results

923 test images (688 pneumonia, 235 normal), one prediction per model per image, mean +- standard deviation over the three seeds.

| | threshold 0.5 | threshold 0.15 | per-seed validation rule |
|---|---|---|---|
| Accuracy | 0.935 +- 0.018 | 0.956 +- 0.006 | 0.955 +- 0.006 |
| Precision, pneumonia | 0.993 +- 0.003 | **0.974 +- 0.013** | 0.959 +- 0.012 |
| Precision, normal | 0.810 +- 0.052 | 0.909 +- 0.042 | 0.941 +- 0.013 |
| Recall, pneumonia | 0.920 +- 0.027 | **0.968 +- 0.018** | 0.981 +- 0.005 |
| Recall, normal | 0.980 +- 0.009 | 0.923 +- 0.041 | 0.878 +- 0.038 |
| F1, pneumonia | 0.955 +- 0.013 | 0.971 +- 0.004 | 0.970 +- 0.004 |
| Macro-F1 | 0.921 +- 0.020 | 0.943 +- 0.007 | 0.939 +- 0.009 |
| Missed (FN) | 55.0 | 22.3 | 13.0 |
| False alarms (FP) | 4.7 | 18.0 | 28.7 |
| AUC | 0.989 | 0.989 | 0.989 |

Every figure above is reproducible from `experiments/m7_predictions.csv` (the 923 test probabilities per seed) with one command:

`python -m src.evaluate --predictions experiments/m7_predictions.csv --threshold 0.15`

I ran it and it matches the report, including the per-class precision and the macro-F1.

## Per-seed behaviour, which the mean hides

| Seed | Recall pneumonia | Recall normal | FN | FP |
|---|---|---|---|---|
| 42 | 0.984 | 0.877 | 11 | 29 |
| 7 | 0.970 | 0.940 | 21 | 14 |
| 123 | 0.949 | 0.953 | 35 | 11 |

The AUC is essentially identical for all three seeds, so the ranking of images is stable; what moves is where each model puts its probabilities, and therefore how many images fall on either side of a fixed cut. At 0.15 the recall spread is 3.5 points, which is why every threshold result is reported as a mean with its standard deviation rather than as a single number.

The three-seed ensemble (the average of the three probabilities) is a separate predictor and is reported separately: 16 misses, 20 false alarms, accuracy 0.961, precision 0.971 on pneumonia and 0.931 on normal, macro-F1 0.948. It is an observation made on the test set and would need fresh data before anyone relied on it.

**Threshold provenance.** 0.15 is the fixed operating point recorded in `configs/m7_final.yaml` before the test set was touched, and it is the default in `src/predict.py`. The per-seed validation rule (highest threshold with validation recall on pneumonia at least 0.98) returns 0.22, 0.07 and 0.01, a factor of 20 apart, and is reported only to show that it is unstable.

## What we deliver

| File | What it contains |
|---|---|
| `notebooks/07_final_evaluation.ipynb` | the three final models trained with seeds 42, 7, 123, each predicting the test set once |
| `experiments/m7_test_results.csv` | 3 seeds x 3 thresholds with accuracy, both recalls, F1, macro-F1, AUC and tn/fp/fn/tp |
| `experiments/m7_predictions.csv` | the 923 test probabilities per seed, so every number can be recomputed without a GPU |
| `src/evaluate.py` | the metric function and the CLI that reproduces the table |
| report tables 5 and 6, figures 5 and 6 | mean +- std, per-seed behaviour, confusion matrix, ROC curves |

## Open gaps

- **Baselines on the test set (3.6):** not run, and this sheet does not present them. They come from part 3 of `AIE231_extra_runs.ipynb`, after which report section 6 loses its last red TODO.
- **Correction made in this revision:** an earlier draft of this sheet quoted 58.0 misses at threshold 0.5. The saved predictions give 36, 56 and 73 per seed, a mean of 55.0, and the report has been corrected to match.
