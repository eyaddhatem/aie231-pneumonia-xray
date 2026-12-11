# Bugs found and fixed in the notebook code

Found by running the code, not by reading it. Each one has a regression check in `tests/test_helpers.py`.

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | Models compiled without an accuracy metric, but the curves plot `val_accuracy` | `KeyError`, "Run all" stopped before sections 8 to 12 | `metrics=['accuracy']` in `fit_eval` |
| 2 | Per-layer freeze flags set, then `base.trainable = True` re-enabled every layer | the "block5 only" runs trained all 14,715,201 weights, not 7,079,937 | `unfreeze_last_block` sets the base on first and then freezes, and asserts 7,079,937 |
| 3 | `base(x, training=True)` kept Dropout after it active at prediction time | the same image gave different probabilities (up to 0.20) in the `pretrained=False` model used by the "no pretraining" ablation and the demo | `base(x)` with no flag, plus `assert_deterministic` |
| 4 | Saved weights included Adam state | 115.6 MB file | ship `vgg16_inference.weights.h5` (58.9 MB) |

**Check old results.** If a saved `experiment_log.csv` shows `trainable=14715201` for a VGG16 fine-tuning row, that row came from the buggy order and must be re-run. The "no pretraining" ablation must be re-run if it used the old builder.
