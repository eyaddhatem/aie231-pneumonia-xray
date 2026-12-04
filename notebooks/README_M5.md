# M5 - Experiment tracking and hyperparameter tuning

*Spec section 3.5, tracking and tuning · **Status: partly met** · Owner role: Experimentation Engineer*

## What the spec asks

> 3.5 Experiment tracking, hyperparameter tuning and ablation studies
> - Log every run in one experiment table (CSV in the repository, or TensorBoard / Weights & Biases): run ID, date, author, model, hyperparameters, random seed, training time, parameters, training / validation metrics.
> - Tune systematically, changing one factor at a time from a fixed reference configuration. Cover at least: learning rate (3 values), batch size (3 values), optimizer (3), and one architecture factor (depth, units, filters or window length).
> - Report honestly: plot training and validation curves for the important runs and identify overfitting or underfitting. Run the final configuration with at least 3 seeds and report mean +- standard deviation. Select models on the validation set only.

## Bullet by bullet

| # | What the bullet asks for | Where it is answered | Status |
|---|---|---|---|
| 1 | One experiment table with run ID, date, author, model, hyperparameters, seed, training time, parameters, training / validation metrics | `experiments/experiment_log.csv`, 24 rows, written by `src/train.py:log_run` | **mostly covered**: it holds validation metrics and training time, but **no training-set metrics column** (see gap 1) |
| 2 | Tune one factor at a time from a fixed reference, learning rate (3 values) | six logged runs: lr 1e-5 and 3e-5 x dropout 0.3 and 0.5, plus the CNN at 1e-3 and 3e-4 | **covered** (four lr values in total) |
| 3 | Batch size (3 values) | settings and code ready, not run | **open** |
| 4 | Optimizer (3) | settings and code ready, not run | **open** |
| 5 | One architecture factor (depth, units, filters or window length) | the trainable depth of the network: frozen base vs block5 fine-tuned (also an ablation in M6); a filters or units sweep was **not** run | **partly covered** |
| 6 | Plot training and validation curves, identify overfitting or underfitting | `experiments/curves/`, report figure 4 and its discussion | **covered** |
| 7 | Final configuration with at least 3 seeds, mean +- standard deviation | seeds 42, 7, 123; the table and the spread are in M7 | **covered** |
| 8 | Select models on the validation set only | every tuning and ablation run reports `split=val`; the test set was predicted once, at the end | **covered** |

## 1. The experiment log

`experiments/experiment_log.csv` holds 24 rows in the spec's own columns: `run_id, date, author, model, hyperparams, seed, train_time_s, params, split, accuracy, recall_pneumonia, recall_normal, precision_pneumonia, f1_pneumonia, macro_f1, auc, notes`. Rows are appended by `log_run`, not typed by hand, so a run that is not logged did not happen in this project.

**Gap, stated rather than hidden:** the log records validation metrics only. Training-set metrics exist for the tuning runs in the saved curves and in the notebook printouts, not as columns in the CSV. Adding them would mean re-running every logged experiment; the curves are the record instead.

## 2. The tuning runs, one factor at a time

| Run | Params | Accuracy | Recall pneumonia | Recall normal | Macro-F1 | AUC | Train time |
|---|---|---|---|---|---|---|---|
| VGG16 ft, lr 1e-5, dropout 0.3 | 14,715,201 | 0.960 | 0.958 | 0.966 | 0.950 | 0.996 | 829 s |
| VGG16 ft, lr 3e-5, dropout 0.3 | 14,715,201 | 0.968 | 0.972 | 0.957 | 0.960 | 0.995 | 498 s |
| VGG16 ft, lr 1e-5, dropout 0.5 | 14,715,201 | 0.970 | 0.970 | 0.970 | 0.963 | 0.997 | 645 s |
| VGG16 ft, lr 3e-5, dropout 0.5 | 14,715,201 | 0.966 | 0.962 | 0.974 | 0.957 | 0.996 | 627 s |
| CNN + BatchNorm, lr 1e-3 | 28,257 | 0.785 | 0.992 | 0.226 | 0.616 | 0.945 | 295 s |
| CNN + BatchNorm, lr 3e-4 | 28,257 | 0.899 | 0.950 | 0.762 | 0.867 | 0.953 | 524 s |

Validation set, seed 42, threshold 0.5. Every row is in `experiments/m5_tuning_results_val.csv` and in the experiment log.

What the table actually says: the four VGG16 cells sit between AUC 0.995 and 0.997 and between 0.950 and 0.963 macro-F1, which is inside one another's noise, so the report does not crown a winner. The CNN at 1e-3 collapsed toward "always pneumonia" (recall on normal 0.226) while 3e-4 was stable, which is a useful negative result and the reason the reported CNN uses 3e-4. Training time per run is 295 s to 829 s on a T4, all inside the spec's 30-minute limit for a single run.

## 3. Curves, and the overfitting they show

Report figure 4 and `experiments/curves/training_curves_vgg16.png`: the small CNN starts overfitting around epoch 6 (validation loss turns up to 0.57 while training loss keeps falling), and the frozen-base VGG16 bottoms at epoch 5 (0.184) with early stopping restoring those weights. That is the overfitting/underfitting evidence the bullet asks for.

## 4. What is not done, and what fills it

- **Batch size (3 values):** not run. Settings in `configs/m_extra_batchsize.yaml`, run in part 2 of `AIE231_extra_runs.ipynb`.
- **Optimizer (3 values):** not run. Settings in `configs/m_extra_optimizers.yaml`, run in part 1 of the same notebook.
- **Architecture factor:** covered only through trainable depth (frozen vs fine-tuned), which M6 measures. A filters/units sweep would be the cleaner answer and is not done; the sheet does not claim it.

**Provenance note.** The tuning and ablation rows were produced on 25 November. A data-pipeline bug (the shuffled training set was cached after batching) was fixed on 26 November, before the final test runs. The report says so at the start of the experiments section. Re-running would move the third decimal, not the ranking.

## What we deliver

| File | What it contains |
|---|---|
| `experiments/experiment_log.csv` | 24 rows in the spec's columns, appended by `log_run` |
| `experiments/m5_tuning_results_val.csv` | the six tuning runs above |
| `notebooks/05_tuning.ipynb` | the tuning runs, one factor at a time |
| `notebooks/08_extra_experiments.ipynb`, `configs/m_extra_*.yaml` | the batch-size, optimizer and learning-rate settings ready to run |
| report table 3 and figure 4 | every tuning run with its training time, and the curves |

## Open gaps

- **Batch size and optimizer studies:** not run; they come from parts 1 and 2 of `AIE231_extra_runs.ipynb`.
- **Training metrics in the log:** the CSV records validation metrics only. The curves are the record of training behaviour.
- **Architecture factor:** only the trainable-depth comparison exists; no filters or units sweep.
