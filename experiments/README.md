# Experiment results

| File | What it is |
|---|---|
| `frozen_m7_test_probabilities.csv` | the frozen test evaluation: 923 test images (688 pneumonia, 235 normal), probabilities of three seeds (42, 7, 123); the test set was predicted once |
| `ablations_val_saved.csv` | ablations on the validation set, seeds 42 and 7 |
| `tuning_val_saved.csv` | the earlier VGG16 and CNN tuning runs on the validation set (seed 42) |

Operating threshold 0.15 was fixed on validation before the test evaluation. `tests/test_experiments_tables.py` recomputes the report's final numbers from these files.

**Provenance.** The tuning and ablation rows were produced on 25 November, before the freezing-order and Dropout fixes (see `docs/BUGS_FIXED.md`). Re-run them if the experiment log shows `trainable=14715201`.
`experiments/studies_val.csv`, `baselines_test.csv` and `runtimes.csv` are written by the notebooks when they run (they are not committed until someone has run them).
