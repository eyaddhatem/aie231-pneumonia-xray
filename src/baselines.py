"""The two required baselines (spec 3.3), the same recipe as notebook M2.

1. Trivial: always predict the majority class of the TRAINING set.
2. Simple learned: logistic regression (C = 0.01) and a one-hidden-layer MLP (64 ReLU units, dropout 0.3, Adam 1e-3,
   early stopping on validation loss), both on 64x64 grey pixels flattened to 4,096 numbers and scaled with a
   StandardScaler fitted on the TRAINING set only.

Model choices are made on validation; the test set is scored once, at the end, and nothing is selected from it.
Run from the repository root (downloads the dataset):   python -m src.baselines
"""
import os
import time

import numpy as np
import pandas as pd

from .data import SEED, load_flat_arrays
from .explog import log_run
from .metrics import binary_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "experiments", "experiment_log.csv")
REPORT = ("accuracy", "recall_pneumonia", "recall_normal", "precision_pneumonia", "f1_pneumonia", "macro_f1", "auc",
          "tn", "fp", "fn", "tp")


def build_mlp(n_features: int = 4096):
    """One hidden layer of 64 ReLU units, dropout 0.3, sigmoid output: 4096*64+64 + 64+1 = 262,273 parameters."""
    from tensorflow import keras
    from tensorflow.keras import layers
    m = keras.Sequential([layers.Input((n_features,)), layers.Dense(64, activation="relu"), layers.Dropout(0.3),
                          layers.Dense(1, activation="sigmoid")])
    assert m.count_params() == n_features * 64 + 64 + 64 + 1
    return m


def fit_baselines(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, seed: int = SEED) -> dict:
    """Fit the scaler and the three baselines on TRAIN (validation only for MLP early stopping). Returns predictors."""
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from tensorflow import keras

    scaler = StandardScaler().fit(Xtr)                                  # train only: no leakage
    Xtr_s, Xva_s = scaler.transform(Xtr), scaler.transform(Xva)
    majority = int(pd.Series(ytr).mode()[0])
    t0 = time.time()
    lr = LogisticRegression(C=0.01, max_iter=2000, random_state=seed).fit(Xtr_s, ytr)
    t_lr = time.time() - t0
    tf.keras.utils.set_random_seed(seed)
    mlp = build_mlp(Xtr_s.shape[1])
    mlp.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    t0 = time.time()
    mlp.fit(Xtr_s, ytr, validation_data=(Xva_s, yva), epochs=50, batch_size=64, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])
    t_mlp = time.time() - t0
    return {
        "majority": (lambda X: np.full(len(X), float(majority)), 0.0, 0),
        "logreg": (lambda X: lr.predict_proba(scaler.transform(X))[:, 1], t_lr, Xtr.shape[1] + 1),
        "mlp_1hidden": (lambda X: mlp.predict(scaler.transform(X), verbose=0).ravel(), t_mlp, mlp.count_params()),
    }


def score(predictors: dict, X: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Metrics of every baseline on one split at `threshold`."""
    return pd.DataFrame({n: {k: binary_metrics(y, f(X), threshold)[k] for k in REPORT}
                         for n, (f, _, _) in predictors.items()}).T


def main():
    from .train import prepare_splits
    df = prepare_splits(os.path.join(ROOT, "experiments", "inventory.csv"))
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    Xtr, Xva, Xte = (load_flat_arrays(d, 64) for d in (tr, va, te))
    preds = fit_baselines(Xtr, tr.label.values, Xva, va.label.values)
    val = score(preds, Xva, va.label.values)
    for n, (f, secs, params) in preds.items():
        log_run(LOG, os.environ.get("AIE231_AUTHOR", "team"), "baseline_" + n, {"features": "64x64 grey"}, SEED, secs,
                params, "val", binary_metrics(va.label.values, f(Xva)), notes="src.baselines")
    test = score(preds, Xte, te.label.values)                          # scored once; nothing is chosen from it
    out = pd.concat({"val": val, "test": test}, names=["split", "baseline"]).round(4)
    out.to_csv(os.path.join(ROOT, "experiments", "baselines.csv"))
    pd.set_option("display.width", 160)
    print(out[["accuracy", "recall_pneumonia", "recall_normal", "macro_f1", "auc"]].to_string())


if __name__ == "__main__":
    main()
