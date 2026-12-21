# Experiments

**In the repository now (saved results of the reported runs):**

- `frozen_test_predictions.csv`: test-set probabilities of the 3 final models (seeds 42, 7, 123), 923 images, predicted once (M4b)
- `tuning_val.csv`: VGG16 fine-tuning learning rate x dropout and CNN + BatchNorm runs (M4a section 8, validation)
- `ablations_val.csv`: the 5 ablations x 2 seeds (M4a section 9, validation)
- `test_results_per_seed.csv`, `test_results_summary.csv`, `error_analysis.csv`, `figures/test_roc_confusion.png`: written by `python -m src.evaluate` from the frozen predictions

**Copy here the files the notebooks download:**

- `experiment_log.csv`: every run (id, date, author, model, hyperparameters, seed, time, parameters, metrics)
- `studies_val.csv` (M4a section 8b, validation only)
- `baselines_test.csv` (M4b section 10b, test set once)
- `bonus_size_speed.csv` (Bonus B1, or `python -m src.optimize`)
